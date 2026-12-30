//! Fixed-60fps adaptive resolution controller.
//!
//! The renderer always targets 60 fps and only resolution changes. Tiers are
//! ordered by increasing pixel count. The controller holds the highest
//! resolution that keeps presented frame pacing at or above ~50 fps.
//!
//! - Startup uses a median of several GPU samples to jump once (conservatively)
//!   to a fitting resolution instead of probing every tier.
//! - During steady-state monitoring, resolution changes are one tier at a time.
//!   Downgrades are driven by a rolling presented-frame load window (so one or
//!   two dropped frames cannot trigger a change) plus a severe-overrun shortcut.
//!   Upgrades require a sustained healthy window and either predicted GPU
//!   headroom or a trial when GPU timestamps are unavailable. Failed upgrades
//!   back off exponentially to prevent sawtooth oscillation.

/// Target presentation rate. Every quality tier renders at this rate.
pub const TARGET_FPS: u32 = 60;
/// Target frame budget in milliseconds (60 fps).
pub const TARGET_FRAME_MS: f32 = 1000.0 / TARGET_FPS as f32;
/// Minimum acceptable delivered frame rate. Falling below this counts as a
/// performance failure.
pub const MIN_GOOD_FPS: f32 = 50.0;
/// Maximum frame interval corresponding to `MIN_GOOD_FPS`.
pub const MAX_GOOD_FRAME_MS: f32 = 1000.0 / MIN_GOOD_FPS;

/// One render quality tier. All tiers target 60 fps; only resolution changes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tier {
    pub index: usize,
    pub label: &'static str,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub throughput_mps: f32,
}

const fn make_tier(index: usize, label: &'static str, width: u32, height: u32) -> Tier {
    Tier {
        index,
        label,
        width,
        height,
        fps: TARGET_FPS,
        throughput_mps: (width as f32 * height as f32 * TARGET_FPS as f32) / 1_000_000.0,
    }
}

/// Resolution ladder sorted by increasing pixel count. Every tier targets 60 fps.
pub const TIERS: [Tier; 8] = [
    make_tier(0, "144p", 256, 144),
    make_tier(1, "240p", 426, 240),
    make_tier(2, "360p", 640, 360),
    make_tier(3, "480p", 854, 480),
    make_tier(4, "540p", 960, 540),
    make_tier(5, "720p", 1280, 720),
    make_tier(6, "1080p", 1920, 1080),
    make_tier(7, "4K", 3840, 2160),
];

/// Start at the absolute bottom resolution so even slow devices display immediately.
pub const DEFAULT_TIER: usize = 0;
pub const MAX_TIER: usize = 7;

impl Tier {
    /// Number of pixels rendered for one frame at this tier.
    pub fn pixels(&self) -> u32 {
        self.width * self.height
    }

    /// Target frame time in milliseconds (always the fixed 60 fps budget).
    pub fn budget_ms(&self) -> f32 {
        TARGET_FRAME_MS
    }

    /// True for the 4K tier.
    pub fn is_4k(&self) -> bool {
        self.width >= 3840 && self.height >= 2160
    }
}

/// EMA alpha for GPU timestamp durations.
pub const EMA_ALPHA: f32 = 0.20;
/// Tolerance used by the app's rAF pacing gate.
pub const PACE_TOLERANCE_MS: f32 = 3.0;
/// Rolling window of normalized presented-frame load samples.
pub const LOAD_WINDOW: usize = 8;
/// A single frame sample is clamped to this multiple of the expected paced
/// frame interval so one transient hitch cannot dominate the rolling average.
pub const LOAD_SPIKE_CLAMP: f32 = 1.35;
/// Average normalized frame pacing above this counts as over budget.
pub const DOWNGRADE_LOAD_THRESHOLD: f32 = 1.15;
/// Average normalized frame pacing below this counts as healthy. The gap to
/// the downgrade threshold absorbs rAF timestamp jitter and display-period
/// estimation noise.
pub const UPGRADE_LOAD_THRESHOLD: f32 = 1.08;
/// Consecutive over-budget samples before stepping resolution down one tier.
pub const DOWNGRADE_FRAMES: u32 = 3;
/// A raw frame above this multiple of the 50 fps interval is a severe overrun.
pub const SEVERE_OVERRUN_RATIO: f32 = 2.0;
/// Consecutive severe frame samples before an immediate one-tier downgrade.
pub const SEVERE_DOWNGRADE_FRAMES: u32 = 2;
/// Upgrades use the next tier's predicted GPU time relative to the 60 fps
/// budget. 85% leaves headroom so an upgrade does not immediately bounce back.
pub const UPGRADE_TARGET_HEADROOM: f32 = 0.85;
/// Consecutive healthy frames required before an upgrade when GPU timing is
/// available (multiplied by trial backoff after failed upgrades).
pub const UPGRADE_FRAMES: u32 = 45;
/// Consecutive healthy frames required before a trial upgrade when GPU timing
/// is unavailable or stalled.
pub const TRIAL_UPGRADE_FRAMES: u32 = 18;
/// Frames after an upgrade during which a downgrade counts as a failed upgrade.
pub const UPGRADE_PROBATION_FRAMES: u32 = 180;
/// Minimum monitored frames after any downgrade before another upgrade may be
/// attempted. This prevents resolution thrashing while orbiting/zooming.
pub const UPGRADE_COOLDOWN_FRAMES: u32 = 90;
/// Maximum doublings of the upgrade retry interval after failed upgrades.
pub const TRIAL_BACKOFF_MAX_SHIFT: u32 = 3;
/// Failed upgrades before automatic upgrading stops until the user toggles
/// adaptive mode or selects a tier. One failure is enough to stop sawtooth
/// climbing/bouncing; manual mode or toggling adaptive re-runs discovery.
pub const GPU_UPGRADE_FAILURE_LOCK: u32 = 1;
/// Default display refresh period assumed before rAF deltas are observed.
pub const DEFAULT_DISPLAY_PERIOD_MS: f32 = 1000.0 / 60.0;
/// Consecutive frames without a GPU timestamp sample after which timestamp
/// timing is treated as stalled and upgrades fall back to trial stepping.
pub const GPU_STALL_FRAMES: u32 = 60;
/// GPU samples collected during startup before choosing the initial resolution.
pub const SEARCH_GPU_SAMPLES: u32 = 4;
/// Maximum frames to wait for GPU samples during the startup resolution jump.
pub const SWEEP_GPU_WAIT_FRAMES: u32 = 10;
/// Frames ignored for pacing decisions after a resolution transition while the
/// GPU queue/present pipeline drains frames from the old tier.
pub const SETTLE_FRAMES: u32 = 6;

fn paced_interval_for_period(display_period_ms: f32, max_period_ms: f32) -> f32 {
    let period = if display_period_ms.is_finite() {
        display_period_ms.clamp(1.0, max_period_ms)
    } else {
        DEFAULT_DISPLAY_PERIOD_MS
    };
    let mut ticks = (TARGET_FRAME_MS / period).round().max(1.0);
    while ticks > 1.0 && ticks * period > MAX_GOOD_FRAME_MS {
        ticks -= 1.0;
    }
    (ticks * period).max(period)
}

/// Pick the paced presentation interval for the app's rAF gate. The goal is
/// ~60 fps, but a non-integer display rate never paces below 50 fps when a
/// faster cadence is available (for example 75 Hz renders every tick at 75 fps
/// instead of every other tick at 37.5 fps).
///
/// Overestimated display periods (for example a 33 ms first-frame hitch) are
/// capped at the 60 fps target so the app cannot accidentally pace itself down
/// to 30 fps. Slow displays are limited by the browser's own rAF cadence.
pub fn paced_frame_interval_ms(display_period_ms: f32) -> f32 {
    paced_interval_for_period(display_period_ms, TARGET_FRAME_MS)
}

/// Best estimate of the actual presented frame interval for load/GPU-budget
/// calculations. Unlike the app gate this allows true 50 Hz displays (20 ms),
/// but still caps bogus larger overestimates at 20 ms so a 30 fps hitch cannot
/// masquerade as a healthy cadence.
pub fn display_frame_interval_ms(display_period_ms: f32) -> f32 {
    paced_interval_for_period(display_period_ms, MAX_GOOD_FRAME_MS)
}

/// Frame-time driven adaptive resolution controller.
#[derive(Clone, Debug)]
pub struct AdaptiveController {
    current_index: usize,
    adaptive_performance: bool,
    display_period_ms: f32,
    gpu_timing_available: bool,
    gpu_ema_ms: Option<f32>,
    load_window: [f32; LOAD_WINDOW],
    load_window_len: usize,
    load_window_pos: usize,
    load_window_sum: f32,
    over_frames: u32,
    healthy_frames: u32,
    severe_frames: u32,
    settle_frames: u32,
    upgrade_cooldown_frames: u32,
    frames_without_gpu_sample: u32,
    gpu_samples_seen: bool,
    trial_failures: u32,
    upgrades_locked: bool,
    frames_since_upgrade: Option<u32>,
    search_active: bool,
    search_frames: u32,
    search_gpu_samples: u32,
    search_gpu_values: [f32; SEARCH_GPU_SAMPLES as usize],
}

impl AdaptiveController {
    pub fn new() -> Self {
        Self {
            current_index: DEFAULT_TIER,
            adaptive_performance: true,
            display_period_ms: DEFAULT_DISPLAY_PERIOD_MS,
            gpu_timing_available: false,
            gpu_ema_ms: None,
            load_window: [0.0; LOAD_WINDOW],
            load_window_len: 0,
            load_window_pos: 0,
            load_window_sum: 0.0,
            over_frames: 0,
            healthy_frames: 0,
            severe_frames: 0,
            settle_frames: 0,
            upgrade_cooldown_frames: 0,
            frames_without_gpu_sample: 0,
            gpu_samples_seen: false,
            trial_failures: 0,
            upgrades_locked: false,
            frames_since_upgrade: None,
            search_active: false,
            search_frames: 0,
            search_gpu_samples: 0,
            search_gpu_values: [0.0; SEARCH_GPU_SAMPLES as usize],
        }
    }

    pub fn current_index(&self) -> usize {
        self.current_index
    }

    pub fn current(&self) -> &'static Tier {
        &TIERS[self.current_index]
    }

    pub fn adaptive_performance(&self) -> bool {
        self.adaptive_performance
    }

    /// Toggle adaptive performance. The current tier is kept, while metrics
    /// and search state are cleared.
    pub fn set_adaptive_performance(&mut self, enabled: bool) {
        self.adaptive_performance = enabled;
        self.trial_failures = 0;
        self.upgrades_locked = false;
        self.frames_since_upgrade = None;
        self.settle_frames = SETTLE_FRAMES;
        self.upgrade_cooldown_frames = 0;
        self.reset_metrics();
        self.cancel_search();
    }

    /// Jump directly to a tier, clamping the index to the valid range.
    pub fn select_manual_tier(&mut self, index: usize) {
        self.current_index = index.min(MAX_TIER);
        self.trial_failures = 0;
        self.upgrades_locked = false;
        self.frames_since_upgrade = None;
        self.settle_frames = SETTLE_FRAMES;
        self.upgrade_cooldown_frames = 0;
        self.reset_metrics();
        self.cancel_search();
    }

    /// Update the estimated display refresh period in milliseconds.
    pub fn set_display_period_ms(&mut self, period_ms: f32) {
        if period_ms.is_finite() && period_ms > 0.0 {
            self.display_period_ms = period_ms.clamp(1.0, 250.0);
        }
    }

    /// Tell the controller whether GPU timestamp samples are available.
    pub fn set_gpu_timing_available(&mut self, available: bool) {
        if self.gpu_timing_available != available {
            self.gpu_timing_available = available;
            self.frames_without_gpu_sample = 0;
            self.gpu_samples_seen = false;
            self.gpu_ema_ms = None;
        }
    }

    /// True when timestamps were advertised but no valid sample has arrived
    /// for `GPU_STALL_FRAMES` consecutive frames.
    pub fn gpu_timing_stalled(&self) -> bool {
        self.gpu_timing_available && self.frames_without_gpu_sample >= GPU_STALL_FRAMES
    }

    fn gpu_timing_usable(&self) -> bool {
        self.gpu_timing_available && self.gpu_samples_seen && !self.gpu_timing_stalled()
    }

    fn gpu_measurement_available(&self) -> bool {
        self.gpu_timing_usable() && self.gpu_ema_ms.is_some()
    }

    fn backoff_shift(&self) -> u32 {
        self.trial_failures.min(TRIAL_BACKOFF_MAX_SHIFT)
    }

    fn upgrade_frames(&self) -> u32 {
        UPGRADE_FRAMES.saturating_mul(1u32 << self.backoff_shift())
    }

    fn trial_upgrade_frames(&self) -> u32 {
        TRIAL_UPGRADE_FRAMES.saturating_mul(1u32 << self.backoff_shift())
    }

    fn observe_gpu_sample(&mut self, gpu_ms: Option<f32>) {
        if let Some(ms) = gpu_ms {
            let was_stalled = self.gpu_timing_stalled();
            let first_sample = !self.gpu_samples_seen;
            self.frames_without_gpu_sample = 0;
            self.gpu_samples_seen = true;
            if was_stalled || first_sample {
                // First/recovered timestamp gives us a fresh measurement
                // channel; allow discovery again instead of staying locked.
                self.trial_failures = 0;
                self.upgrades_locked = false;
            }
            self.gpu_ema_ms = Some(match self.gpu_ema_ms {
                None => ms,
                Some(prev) => prev * (1.0 - EMA_ALPHA) + ms * EMA_ALPHA,
            });
        } else if self.gpu_timing_available {
            self.frames_without_gpu_sample = self.frames_without_gpu_sample.saturating_add(1);
            if self.gpu_timing_stalled() {
                self.gpu_ema_ms = None;
            }
        }
    }

    fn display_interval_ms(&self) -> f32 {
        display_frame_interval_ms(self.display_period_ms)
    }

    fn gpu_budget_ms(&self) -> f32 {
        TARGET_FRAME_MS.min(self.display_interval_ms())
    }

    fn observe_load(&mut self, frame_ms: f32) {
        let expected = self.display_interval_ms().max(1.0);
        let frame_ratio = (frame_ms / expected).clamp(0.0, LOAD_SPIKE_CLAMP);
        let gpu_ratio = if self.gpu_measurement_available() {
            self.gpu_ema_ms
                .map(|ms| (ms / self.gpu_budget_ms().max(1.0)).clamp(0.0, LOAD_SPIKE_CLAMP))
                .unwrap_or(0.0)
        } else {
            0.0
        };
        self.push_load_ratio(frame_ratio.max(gpu_ratio));
    }

    fn best_fit_index(&self, gpu_estimate_ms: f32, headroom: f32, max_index: usize) -> usize {
        let current_pixels = self.current().pixels() as f32;
        if !gpu_estimate_ms.is_finite() || gpu_estimate_ms <= 0.0 || current_pixels <= 0.0 {
            return 0;
        }
        let cost_per_pixel = gpu_estimate_ms / current_pixels;
        let max_gpu_ms = self.gpu_budget_ms() * headroom;
        for index in (0..=max_index.min(MAX_TIER)).rev() {
            let predicted = TIERS[index].pixels() as f32 * cost_per_pixel;
            if predicted <= max_gpu_ms {
                return index;
            }
        }
        0
    }

    fn downgrade(&mut self) -> Option<usize> {
        if self.at_floor() {
            self.over_frames = 0;
            self.severe_frames = 0;
            self.healthy_frames = 0;
            return None;
        }
        let failed_upgrade = self.frames_since_upgrade.is_some();
        // Base the failure policy on actual measurements, not just on whether
        // timestamp queries were advertised. Safari can advertise timestamps
        // while delivering no usable samples.
        let no_gpu_timing = !self.gpu_measurement_available();
        if no_gpu_timing || failed_upgrade {
            self.trial_failures = self.trial_failures.saturating_add(1);
            // Without usable GPU measurements a single failed trial locks the
            // ceiling: frame pacing alone cannot distinguish spare headroom, so
            // retrying would climb and drop again on a timer. With measurements
            // allow a few backed-off retries before locking.
            let lock_limit = if no_gpu_timing {
                1
            } else {
                GPU_UPGRADE_FAILURE_LOCK
            };
            if self.trial_failures >= lock_limit {
                self.upgrades_locked = true;
            }
        }
        self.current_index -= 1;
        let new_index = self.current_index;
        self.frames_since_upgrade = None;
        self.settle_frames = SETTLE_FRAMES;
        // Require a calm cooldown before any upward attempt so camera-motion
        // load fluctuations cannot bounce between adjacent resolutions.
        self.upgrade_cooldown_frames = UPGRADE_COOLDOWN_FRAMES;
        self.reset_metrics();
        Some(new_index)
    }

    fn at_floor(&self) -> bool {
        self.current_index == 0
    }

    fn can_step_up(&self) -> bool {
        self.current_index < MAX_TIER
    }

    /// Expected wall-clock interval between presented frames for the current
    /// display, mirroring the app's rAF pacing gate.
    pub fn expected_frame_interval_ms(&self) -> f32 {
        paced_frame_interval_ms(self.display_period_ms)
    }

    /// Begin startup discovery from the lowest resolution. With usable GPU
    /// timing the controller takes a robust median of several samples and
    /// jumps once to a conservative fitting resolution; without timestamps it
    /// enters monitoring and discovers higher resolutions through trial steps.
    pub fn start_sweep(&mut self) {
        self.trial_failures = 0;
        self.upgrades_locked = false;
        self.frames_since_upgrade = None;
        self.frames_without_gpu_sample = 0;
        self.reset_metrics();
        self.search_active = true;
        self.search_frames = 0;
        self.search_gpu_samples = 0;
        self.search_gpu_values = [0.0; SEARCH_GPU_SAMPLES as usize];
        self.current_index = DEFAULT_TIER;
        self.settle_frames = 0;
        self.upgrade_cooldown_frames = 0;
    }

    pub fn sweep_active(&self) -> bool {
        self.search_active
    }

    fn reset_metrics(&mut self) {
        self.gpu_ema_ms = None;
        self.clear_load_window();
        self.over_frames = 0;
        self.healthy_frames = 0;
        self.severe_frames = 0;
    }

    fn clear_load_window(&mut self) {
        // Start from a full healthy baseline so one or two dropped frames right
        // after a transition cannot dominate a short window and force a drop.
        self.load_window = [1.0; LOAD_WINDOW];
        self.load_window_len = LOAD_WINDOW;
        self.load_window_pos = 0;
        self.load_window_sum = LOAD_WINDOW as f32;
    }

    fn push_load_ratio(&mut self, ratio: f32) {
        if self.load_window_len < LOAD_WINDOW {
            self.load_window[self.load_window_len] = ratio;
            self.load_window_len += 1;
            self.load_window_sum += ratio;
        } else {
            let old = self.load_window[self.load_window_pos];
            self.load_window[self.load_window_pos] = ratio;
            self.load_window_sum += ratio - old;
            self.load_window_pos = (self.load_window_pos + 1) % LOAD_WINDOW;
        }
    }

    fn load_average(&self) -> f32 {
        if self.load_window_len == 0 {
            return 1.0;
        }
        self.load_window_sum / self.load_window_len as f32
    }

    fn cancel_search(&mut self) {
        self.search_active = false;
        self.search_frames = 0;
        self.search_gpu_samples = 0;
    }

    fn finish_search(&mut self) {
        self.cancel_search();
        self.reset_metrics();
    }

    fn search_gpu_median(&self) -> Option<f32> {
        let count = self.search_gpu_samples.min(SEARCH_GPU_SAMPLES) as usize;
        if count == 0 {
            return None;
        }
        let mut values = [0.0f32; SEARCH_GPU_SAMPLES as usize];
        values[..count].copy_from_slice(&self.search_gpu_values[..count]);
        values[..count].sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if count % 2 == 1 {
            Some(values[count / 2])
        } else {
            Some((values[count / 2 - 1] + values[count / 2]) * 0.5)
        }
    }

    /// Discard transient timing state after a pause/background gap.
    pub fn on_pause(&mut self) {
        self.reset_metrics();
        if self.search_active {
            self.search_frames = 0;
            self.search_gpu_samples = 0;
        }
    }

    /// Feed one presented frame. `frame_ms` is the wall-clock interval between
    /// presented frames; `gpu_ms` is an optional GPU timestamp duration.
    /// Returns the new tier index when a transition happened on this sample.
    pub fn on_frame_sample(&mut self, frame_ms: f32, gpu_ms: Option<f32>) -> Option<usize> {
        if !frame_ms.is_finite() || frame_ms <= 0.0 {
            return None;
        }
        let gpu_valid = gpu_ms.filter(|ms| ms.is_finite() && *ms > 0.0);
        self.observe_gpu_sample(gpu_valid);

        if !self.adaptive_performance {
            self.cancel_search();
            self.observe_load(frame_ms);
            return None;
        }
        if self.settle_frames > 0 {
            self.settle_frames -= 1;
            return None;
        }
        if self.search_active {
            return self.on_search_sample(gpu_valid);
        }
        self.observe_load(frame_ms);
        self.on_monitor_sample(frame_ms)
    }

    fn on_search_sample(&mut self, gpu_ms: Option<f32>) -> Option<usize> {
        self.search_frames = self.search_frames.saturating_add(1);
        if let Some(ms) = gpu_ms {
            if self.search_gpu_samples < SEARCH_GPU_SAMPLES {
                self.search_gpu_values[self.search_gpu_samples as usize] = ms;
                self.search_gpu_samples += 1;
            }
        }

        let gpu_usable = self.gpu_timing_usable();
        let ready = if gpu_usable {
            self.search_frames >= SWEEP_GPU_WAIT_FRAMES
                || self.search_gpu_samples >= SEARCH_GPU_SAMPLES
        } else if self.gpu_timing_available {
            // Stalled or no samples yet: fall back after the wait budget.
            self.search_frames >= SWEEP_GPU_WAIT_FRAMES
        } else {
            self.search_frames >= 2
        };
        if !ready {
            return None;
        }

        let target_index = if gpu_usable {
            match self.search_gpu_median() {
                Some(estimate) => self.best_fit_index(estimate, UPGRADE_TARGET_HEADROOM, MAX_TIER),
                None => self.current_index,
            }
        } else {
            self.current_index
        };
        let new_index = target_index.max(self.current_index);
        self.finish_search();
        if new_index != self.current_index {
            self.current_index = new_index;
            self.frames_since_upgrade = Some(0);
            self.settle_frames = SETTLE_FRAMES;
            self.reset_metrics();
            return Some(new_index);
        }
        if self.current_index == DEFAULT_TIER {
            self.frames_since_upgrade = None;
        }
        None
    }

    fn on_monitor_sample(&mut self, frame_ms: f32) -> Option<usize> {
        // Age the post-upgrade probation window. Surviving it treats the
        // upgrade as successful and resets failed-upgrade backoff.
        if let Some(frames) = self.frames_since_upgrade {
            let next = frames.saturating_add(1);
            if next >= UPGRADE_PROBATION_FRAMES {
                self.trial_failures = 0;
                self.frames_since_upgrade = None;
            } else {
                self.frames_since_upgrade = Some(next);
            }
        }

        let avg_load = self.load_average();
        let severe = frame_ms > MAX_GOOD_FRAME_MS * SEVERE_OVERRUN_RATIO;
        if severe {
            self.severe_frames = self.severe_frames.saturating_add(1);
        } else {
            self.severe_frames = 0;
        }
        if avg_load > DOWNGRADE_LOAD_THRESHOLD {
            self.over_frames = self.over_frames.saturating_add(1);
        } else {
            self.over_frames = 0;
        }

        if self.severe_frames >= SEVERE_DOWNGRADE_FRAMES || self.over_frames >= DOWNGRADE_FRAMES {
            return self.downgrade();
        }

        if avg_load <= UPGRADE_LOAD_THRESHOLD && self.severe_frames == 0 {
            self.healthy_frames = self.healthy_frames.saturating_add(1);
        } else {
            self.healthy_frames = 0;
        }

        if !self.can_step_up() || self.upgrades_locked {
            return None;
        }
        if self.upgrade_cooldown_frames > 0 {
            self.upgrade_cooldown_frames -= 1;
            self.healthy_frames = 0;
            return None;
        }

        let gpu_usable = self.gpu_timing_usable();
        if gpu_usable && self.gpu_ema_ms.is_some() {
            if self.healthy_frames < self.upgrade_frames() {
                return None;
            }
            let ema = self.gpu_ema_ms.unwrap_or(f32::INFINITY);
            let next = &TIERS[self.current_index + 1];
            let predicted_ms = ema * next.pixels() as f32 / self.current().pixels() as f32;
            if predicted_ms <= self.gpu_budget_ms() * UPGRADE_TARGET_HEADROOM {
                // Runtime transitions move exactly one tier so scene-load noise
                // never causes large visual resolution pops.
                self.current_index += 1;
                let new_index = self.current_index;
                self.frames_since_upgrade = Some(0);
                self.settle_frames = SETTLE_FRAMES;
                self.reset_metrics();
                return Some(new_index);
            }
        } else if !gpu_usable {
            // No usable GPU timing (unavailable or stalled): trial one level
            // up after a stable interval that backs off after failed trials.
            if self.healthy_frames >= self.trial_upgrade_frames() {
                self.current_index += 1;
                let new_index = self.current_index;
                self.frames_since_upgrade = Some(0);
                self.settle_frames = SETTLE_FRAMES;
                self.reset_metrics();
                return Some(new_index);
            }
        }
        None
    }

    pub fn ema_gpu_ms(&self) -> Option<f32> {
        self.gpu_ema_ms
    }

    /// Rolling average normalized presented-frame load (`1.0` is exactly the
    /// 50 fps frame interval).
    pub fn average_load_ratio(&self) -> f32 {
        self.load_average()
    }

    pub fn capacity_mps(&self) -> Option<f32> {
        let ema = self.gpu_ema_ms?;
        let tier = self.current();
        Some((tier.width * tier.height) as f32 / (ema * 1000.0))
    }

    pub fn over_frames(&self) -> u32 {
        self.over_frames
    }

    pub fn budget_ms(&self) -> f32 {
        self.current().budget_ms()
    }
}

impl Default for AdaptiveController {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(actual: f32, expected: f32, epsilon: f32) {
        assert!(
            (actual - expected).abs() <= epsilon,
            "expected {}, got {}",
            expected,
            actual
        );
    }

    fn gpu_for(tier: &Tier, pixels_per_ms: f32) -> f32 {
        tier.pixels() as f32 / pixels_per_ms
    }

    fn run_startup(
        ctrl: &mut AdaptiveController,
        pixels_per_ms: Option<f32>,
        gpu_timing: bool,
    ) -> Vec<usize> {
        ctrl.set_gpu_timing_available(gpu_timing);
        ctrl.start_sweep();
        let mut steps = Vec::new();
        for _ in 0..200 {
            if !ctrl.sweep_active() {
                break;
            }
            let tier = *ctrl.current();
            let gpu_ms = if gpu_timing {
                pixels_per_ms.map(|rate| gpu_for(&tier, rate))
            } else {
                None
            };
            if let Some(index) = ctrl.on_frame_sample(TARGET_FRAME_MS, gpu_ms) {
                steps.push(index);
            }
        }
        assert!(!ctrl.sweep_active());
        steps
    }

    #[test]
    fn tiers_are_resolution_ladder_at_60fps() {
        let expected = [
            ("144p", 256, 144, 2.212),
            ("240p", 426, 240, 6.134),
            ("360p", 640, 360, 13.824),
            ("480p", 854, 480, 24.595),
            ("540p", 960, 540, 31.104),
            ("720p", 1280, 720, 55.296),
            ("1080p", 1920, 1080, 124.416),
            ("4K", 3840, 2160, 497.664),
        ];

        assert_eq!(TIERS.len(), 8);
        for (i, tier) in TIERS.iter().enumerate() {
            let (label, width, height, throughput) = expected[i];
            assert_eq!(tier.index, i);
            assert_eq!(tier.label, label);
            assert_eq!(tier.width, width);
            assert_eq!(tier.height, height);
            assert_eq!(tier.fps, 60);
            assert_close(tier.throughput_mps, throughput, 0.01);
            assert_eq!(tier.pixels(), tier.width * tier.height);
            assert_close(tier.budget_ms(), TARGET_FRAME_MS, 1e-4);
            if i > 0 {
                assert!(tier.pixels() > TIERS[i - 1].pixels());
                assert!(tier.throughput_mps > TIERS[i - 1].throughput_mps);
            }
        }
    }

    #[test]
    fn starts_at_bottom_tier_with_adaptive_enabled() {
        let ctrl = AdaptiveController::new();
        assert_eq!(ctrl.current_index(), 0);
        assert_eq!(ctrl.current().label, "144p");
        assert!(ctrl.adaptive_performance());
        assert_eq!(ctrl.ema_gpu_ms(), None);
        assert_eq!(ctrl.over_frames(), 0);
        assert!(!ctrl.sweep_active());
    }

    #[test]
    fn paced_interval_keeps_non_60hz_displays_at_least_50fps() {
        assert_close(paced_frame_interval_ms(1000.0 / 60.0), 16.667, 0.01);
        assert_close(paced_frame_interval_ms(1000.0 / 120.0), 16.667, 0.01);
        assert_close(paced_frame_interval_ms(1000.0 / 75.0), 13.333, 0.01);
        assert_close(paced_frame_interval_ms(1000.0 / 90.0), 11.111, 0.01);
        assert_close(paced_frame_interval_ms(1000.0 / 100.0), 20.0, 0.01);
        assert_close(paced_frame_interval_ms(1000.0 / 144.0), 13.889, 0.01);
        assert_close(paced_frame_interval_ms(1000.0 / 240.0), 16.667, 0.01);

        // A bogus overestimated display period (e.g. 30 ms first-frame hitch)
        // must not pace the app down to 33 ms.
        assert_close(paced_frame_interval_ms(33.333), TARGET_FRAME_MS, 0.01);
        assert_close(paced_frame_interval_ms(250.0), TARGET_FRAME_MS, 0.01);

        // Display/timebase interval used by health and GPU budgets allows a
        // real 50 Hz display but caps bogus larger periods.
        assert_close(display_frame_interval_ms(20.0), 20.0, 0.01);
        assert_close(display_frame_interval_ms(33.333), 20.0, 0.01);
        assert_close(display_frame_interval_ms(13.333), 13.333, 0.01);
    }

    #[test]
    fn high_refresh_display_uses_actual_paced_budget() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_display_period_ms(1000.0 / 75.0);
        // At 75 Hz (13.33 ms), 72 k px/ms lands on 540p at ~7.2 ms. The next
        // tier (720p) would cost ~12.8 ms: it fits a 60 Hz budget but NOT a
        // 75 Hz budget (85% of 13.33 ms = 11.33 ms), so it must not upgrade.
        let rate = TIERS[4].pixels() as f32 / 7.0;
        let _ = run_startup(&mut ctrl, Some(rate), true);
        assert_eq!(ctrl.current_index(), 4);
        let gpu_ms = gpu_for(ctrl.current(), rate);
        for _ in 0..(SETTLE_FRAMES + 200) {
            assert_eq!(ctrl.on_frame_sample(13.333, Some(gpu_ms)), None);
        }
        assert_eq!(ctrl.current_index(), 4);
    }

    #[test]
    fn slightly_underestimated_display_period_does_not_block_upgrades() {
        let mut ctrl = AdaptiveController::new();
        // A 60 Hz display estimator can report ~15.5 ms due to rAF jitter.
        ctrl.set_display_period_ms(15.5);
        let _ = run_startup(&mut ctrl, Some(20_000.0), true);
        assert_eq!(ctrl.current_index(), 2);
        let mut transition = None;
        for _ in 0..(SETTLE_FRAMES + UPGRADE_FRAMES + 10) {
            let gpu_ms = gpu_for(ctrl.current(), 80_000.0);
            transition = ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms));
            if transition.is_some() {
                break;
            }
        }
        assert_eq!(transition, Some(3));
    }

    #[test]
    fn startup_jumps_once_to_best_gpu_fit() {
        let mut ctrl = AdaptiveController::new();
        // 60k px/ms -> 85% of 16.67 ms fits up to 540p, not 720p.
        let steps = run_startup(&mut ctrl, Some(60_000.0), true);
        assert_eq!(steps, vec![4]);
        assert_eq!(ctrl.current_index(), 4);
        assert_eq!(ctrl.current().label, "540p");
    }

    #[test]
    fn startup_ignores_warmup_spike_via_median() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_gpu_timing_available(true);
        ctrl.start_sweep();

        // Four samples at 60k px/ms would fit 540p, but the first frame
        // includes a huge warmup spike. Median of the four stays at 540p.
        let gm = gpu_for(&TIERS[0], 60_000.0);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(100.0)), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gm)), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gm)), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gm)), Some(4));
        assert_eq!(ctrl.current_index(), 4);
    }

    #[test]
    fn startup_can_jump_straight_to_4k() {
        let mut ctrl = AdaptiveController::new();
        let steps = run_startup(&mut ctrl, Some(600_000.0), true);
        assert_eq!(steps, vec![MAX_TIER]);
        assert_eq!(ctrl.current_index(), MAX_TIER);
        assert_eq!(ctrl.current().label, "4K");
    }

    #[test]
    fn startup_waits_for_gpu_samples_before_jumping() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_gpu_timing_available(true);
        ctrl.start_sweep();

        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, None), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), None);
        assert!(ctrl.sweep_active());
        // Fourth GPU sample completes discovery; floor cost 1 ms -> ~540p fits.
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), Some(4));
        assert!(!ctrl.sweep_active());
    }

    #[test]
    fn stable_tier_does_not_upgrade_without_headroom() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 4);
        let gpu_ms = gpu_for(ctrl.current(), 60_000.0);
        for _ in 0..400 {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms)), None);
            assert_eq!(ctrl.current_index(), 4);
        }
    }

    #[test]
    fn performance_increase_steps_one_tier_at_a_time() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(20_000.0), true);
        assert_eq!(ctrl.current_index(), 2); // 360p

        // GPU becomes faster (80k px/ms): walks up one tier per healthy holdoff.
        let mut steps = Vec::new();
        for _ in 0..600 {
            let tier = *ctrl.current();
            let gpu_ms = gpu_for(&tier, 80_000.0);
            if let Some(index) = ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms)) {
                steps.push(index);
            }
        }
        assert_eq!(steps, vec![3, 4, 5]);
        assert_eq!(ctrl.current_index(), 5);
        assert_eq!(ctrl.current().label, "720p");
    }

    #[test]
    fn performance_decrease_steps_down_one_tier_on_sustained_overrun() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 4);

        // GPU slows to 10k px/ms; presented frames cannot hit 60 fps, so
        // resolution walks down one tier at a time until 240p fits.
        let mut steps = Vec::new();
        for _ in 0..400 {
            let tier = *ctrl.current();
            let gpu_ms = gpu_for(&tier, 10_000.0);
            let frame_ms = if gpu_ms > TARGET_FRAME_MS {
                2.0 * TARGET_FRAME_MS
            } else {
                TARGET_FRAME_MS
            };
            if let Some(index) = ctrl.on_frame_sample(frame_ms, Some(gpu_ms)) {
                steps.push(index);
            }
        }
        assert_eq!(steps, vec![3, 2, 1]);
        assert_eq!(ctrl.current_index(), 1);
        assert_eq!(ctrl.current().label, "240p");
    }

    #[test]
    fn frame_pacing_loss_steps_down_even_with_low_gpu_time() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 4);
        let gpu_ms = gpu_for(ctrl.current(), 60_000.0);
        let mut transition = None;
        for _ in 0..(SETTLE_FRAMES + LOAD_WINDOW as u32 + DOWNGRADE_FRAMES) {
            transition = ctrl.on_frame_sample(33.3, Some(gpu_ms));
            if transition.is_some() {
                break;
            }
        }
        assert_eq!(transition, Some(3));
        assert_eq!(ctrl.current_index(), 3);
    }

    #[test]
    fn severe_frame_overrun_fast_downgrades_one_tier() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 4);
        let gpu_ms = gpu_for(ctrl.current(), 60_000.0);

        for _ in 0..SETTLE_FRAMES {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms)), None);
        }
        // One severe frame is ignored; two consecutive severe frames drop one tier.
        assert_eq!(ctrl.on_frame_sample(50.0, Some(gpu_ms)), None);
        assert_eq!(ctrl.current_index(), 4);
        assert_eq!(ctrl.on_frame_sample(50.0, Some(gpu_ms)), Some(3));
        assert_eq!(ctrl.current_index(), 3);
    }

    #[test]
    fn sustained_gpu_workload_downgrades_even_when_submission_pacing_is_healthy() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 4);
        let over_gpu = ctrl.gpu_budget_ms() * 1.30;
        for _ in 0..SETTLE_FRAMES {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(over_gpu)), None);
        }
        let mut transition = None;
        for _ in 0..40 {
            transition = ctrl.on_frame_sample(TARGET_FRAME_MS, Some(over_gpu));
            if transition.is_some() {
                break;
            }
        }
        assert_eq!(transition, Some(3));
        assert_eq!(ctrl.current_index(), 3);
    }

    #[test]
    fn single_noisy_gpu_sample_does_not_downgrade_healthy_pacing() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 4);
        let gpu_ms = gpu_for(ctrl.current(), 60_000.0);
        let spike_gpu = TARGET_FRAME_MS * 6.0;
        for _ in 0..SETTLE_FRAMES {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms)), None);
        }
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(spike_gpu)), None);
        for _ in 0..60 {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms)), None);
        }
        assert_eq!(ctrl.current_index(), 4);
    }

    #[test]
    fn single_frame_spike_does_not_adapt() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 4);
        let gpu_ms = gpu_for(ctrl.current(), 60_000.0);
        assert_eq!(ctrl.on_frame_sample(120.0, Some(gpu_ms * 10.0)), None);
        for _ in 0..60 {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms)), None);
            assert_eq!(ctrl.current_index(), 4);
        }
        assert_eq!(ctrl.over_frames(), 0);
    }

    #[test]
    fn alternating_dropped_frames_eventually_downgrade() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 4);
        let gpu_ms = gpu_for(ctrl.current(), 60_000.0);

        let mut transition = None;
        for i in 0..20 {
            let frame_ms = if i % 2 == 0 {
                TARGET_FRAME_MS
            } else {
                2.0 * TARGET_FRAME_MS
            };
            transition = ctrl.on_frame_sample(frame_ms, Some(gpu_ms));
            if transition.is_some() {
                break;
            }
        }
        assert_eq!(transition, Some(3));
    }

    #[test]
    fn trial_upgrade_without_gpu_timing_locks_after_failure() {
        let mut ctrl = AdaptiveController::new();
        let steps = run_startup(&mut ctrl, None, false);
        assert!(steps.is_empty());
        assert_eq!(ctrl.current_index(), 0);

        let mut transition = None;
        for _ in 0..TRIAL_UPGRADE_FRAMES {
            transition = ctrl.on_frame_sample(TARGET_FRAME_MS, None);
        }
        assert_eq!(transition, Some(1));

        // Tier 1 overruns and settles back at the floor.
        let mut down = None;
        for _ in 0..(SETTLE_FRAMES + LOAD_WINDOW as u32 + DOWNGRADE_FRAMES) {
            down = ctrl.on_frame_sample(33.3, None);
            if down.is_some() {
                break;
            }
        }
        assert_eq!(down, Some(0));
        assert_eq!(ctrl.current_index(), 0);

        // Without GPU timing, one failed trial locks the ceiling instead of
        // periodically re-climbing and dropping forever.
        for _ in 0..500 {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, None), None);
        }
        assert_eq!(ctrl.current_index(), 0);

        // Toggling adaptive mode resets the circuit breaker for a fresh start.
        ctrl.set_adaptive_performance(true);
        let mut transition = None;
        for _ in 0..(SETTLE_FRAMES + TRIAL_UPGRADE_FRAMES) {
            transition = ctrl.on_frame_sample(TARGET_FRAME_MS, None);
            if transition.is_some() {
                break;
            }
        }
        assert_eq!(transition, Some(1));
    }

    #[test]
    fn failed_gpu_upgrade_locks_until_toggle_reset() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(20_000.0), true);
        assert_eq!(ctrl.current_index(), 2);

        // Pretend capacity briefly looks good enough for the next tier.
        let mut jumped = None;
        for _ in 0..(SETTLE_FRAMES + UPGRADE_FRAMES) {
            let gpu_ms = gpu_for(ctrl.current(), 80_000.0);
            jumped = ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms));
            if jumped.is_some() {
                break;
            }
        }
        assert_eq!(jumped, Some(3));

        // New tier overruns: downgrade within probation locks upgrades.
        let mut down = None;
        for _ in 0..(SETTLE_FRAMES + LOAD_WINDOW as u32 + DOWNGRADE_FRAMES) {
            down = ctrl.on_frame_sample(33.3, Some(50.0));
            if down.is_some() {
                break;
            }
        }
        assert_eq!(down, Some(2));
        assert_eq!(ctrl.current_index(), 2);

        // Even with apparently healthy GPU capacity, no bounce-back occurs.
        for _ in 0..600 {
            let gpu_ms = gpu_for(ctrl.current(), 80_000.0);
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms)), None);
        }
        assert_eq!(ctrl.current_index(), 2);

        // Toggling adaptive resets the lock and requires the full healthy holdoff.
        ctrl.set_adaptive_performance(true);
        let mut retried = None;
        for _ in 0..(SETTLE_FRAMES + UPGRADE_FRAMES) {
            let gpu_ms = gpu_for(ctrl.current(), 80_000.0);
            retried = ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms));
            if retried.is_some() {
                break;
            }
        }
        assert_eq!(retried, Some(3));
    }

    #[test]
    fn floor_failure_stays_stable_at_144p() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(1_000.0), true);
        assert_eq!(ctrl.current_index(), 0);
        for _ in 0..100 {
            assert_eq!(ctrl.on_frame_sample(33.3, Some(36.0)), None);
            assert_eq!(ctrl.current_index(), 0);
        }
        assert!(!ctrl.sweep_active());
        assert_close(ctrl.budget_ms(), TARGET_FRAME_MS, 1e-4);
    }

    #[test]
    fn manual_mode_never_adapts_but_updates_telemetry() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_adaptive_performance(false);
        assert!(!ctrl.adaptive_performance());

        for _ in 0..200 {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1000.0)), None);
            assert_eq!(ctrl.current_index(), 0);
        }
        match ctrl.ema_gpu_ms() {
            Some(ema) => assert_close(ema, 1000.0, 1e-3),
            None => panic!("GPU EMA should be updated in manual mode"),
        }
        assert!(!ctrl.sweep_active());

        ctrl.set_adaptive_performance(true);
        assert!(ctrl.adaptive_performance());
        assert_eq!(ctrl.current_index(), 0);
        assert_eq!(ctrl.ema_gpu_ms(), None);

        ctrl.select_manual_tier(999);
        assert_eq!(ctrl.current_index(), MAX_TIER);
        assert_eq!(ctrl.ema_gpu_ms(), None);
        ctrl.select_manual_tier(4);
        assert_eq!(ctrl.current_index(), 4);
    }

    #[test]
    fn sweep_cancels_on_manual_selection() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_gpu_timing_available(true);
        ctrl.start_sweep();
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), None);
        assert!(ctrl.sweep_active());

        ctrl.select_manual_tier(5);
        assert!(!ctrl.sweep_active());
        assert_eq!(ctrl.current_index(), 5);
        let gpu_ms = gpu_for(&TIERS[5], 60_000.0);
        for _ in 0..(SETTLE_FRAMES + 20) {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms)), None);
        }
        assert_eq!(ctrl.current_index(), 5);
    }

    #[test]
    fn pause_discards_partial_sweep_measurement() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_gpu_timing_available(true);
        ctrl.start_sweep();
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), None);
        ctrl.on_pause();
        assert!(ctrl.sweep_active());
        assert_eq!(ctrl.ema_gpu_ms(), None);

        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), None);
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(1.0)), Some(4));
    }

    #[test]
    fn invalid_samples_are_ignored() {
        let mut ctrl = AdaptiveController::new();
        let invalid = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            0.0,
            -0.0,
            -1.0,
            -500.0,
        ];
        for sample in invalid {
            assert_eq!(ctrl.on_frame_sample(sample, Some(10.0)), None);
            assert_eq!(ctrl.ema_gpu_ms(), None);
            assert_eq!(ctrl.current_index(), 0);
            assert_eq!(ctrl.over_frames(), 0);
        }

        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(10.0)), None);
        assert_close(ctrl.ema_gpu_ms().unwrap(), 10.0, 1e-6);
        for sample in invalid {
            assert_eq!(ctrl.on_frame_sample(sample, Some(999.0)), None);
            assert_close(ctrl.ema_gpu_ms().unwrap(), 10.0, 1e-6);
        }
        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(f32::NAN)), None);
        assert_close(ctrl.ema_gpu_ms().unwrap(), 10.0, 1e-6);
    }

    #[test]
    fn high_end_capacity_jumps_to_4k_and_stays() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(600_000.0), true);
        assert_eq!(ctrl.current_index(), MAX_TIER);
        let gpu_ms = gpu_for(ctrl.current(), 600_000.0);
        for _ in 0..100 {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(gpu_ms)), None);
        }
        assert_eq!(ctrl.current_index(), MAX_TIER);
        assert_eq!(ctrl.current().label, "4K");
    }

    #[test]
    fn stalled_gpu_timestamps_fall_back_to_trial_upgrades() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_startup(&mut ctrl, Some(20_000.0), true);
        assert_eq!(ctrl.current_index(), 2);
        assert!(!ctrl.gpu_timing_stalled());

        let mut transition = None;
        let mut frames = 0;
        for i in 0..400 {
            transition = ctrl.on_frame_sample(TARGET_FRAME_MS, None);
            if transition.is_some() {
                frames = i + 1;
                break;
            }
        }
        assert_eq!(transition, Some(3));
        assert_eq!(frames, GPU_STALL_FRAMES as usize);
    }

    #[test]
    fn valid_gpu_sample_clears_stall_state() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_gpu_timing_available(true);
        ctrl.select_manual_tier(MAX_TIER);
        for _ in 0..GPU_STALL_FRAMES {
            assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, None), None);
        }
        assert!(ctrl.gpu_timing_stalled());
        assert_eq!(ctrl.ema_gpu_ms(), None);

        assert_eq!(ctrl.on_frame_sample(TARGET_FRAME_MS, Some(100.0)), None);
        assert!(!ctrl.gpu_timing_stalled());
        assert_eq!(ctrl.ema_gpu_ms(), Some(100.0));
    }
}
