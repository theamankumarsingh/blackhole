//! Continuous frame-time adaptive quality controller.
//!
//! Tiers are sorted by increasing pixel throughput (MP/s). Adaptive
//! performance walks this tier list directly:
//! - Startup/enabling starts at tier 0 (144p30) and linearly steps up one tier
//!   at a time until a tier fails, settling on the last tier that fit.
//! - Once monitoring, a rolling window of normalized frame-time load (actual
//!   presented frame interval plus GPU timestamp work time when available)
//!   drives continuous adaptation in both directions. Sustained overrun steps
//!   down one tier until stable; sustained frame-time headroom steps up one
//!   tier until the next tier no longer fits, with hysteresis preventing
//!   oscillation.
//! - Without GPU timestamps, upward discovery is trial-based after a longer
//!   stable interval; a failed trial steps back down immediately.

/// One render quality tier. `throughput_mps` is megapixels per second.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tier {
    pub index: usize,
    pub label: &'static str,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub throughput_mps: f32,
}

const fn make_tier(index: usize, label: &'static str, width: u32, height: u32, fps: u32) -> Tier {
    Tier {
        index,
        label,
        width,
        height,
        fps,
        throughput_mps: (width as f32 * height as f32 * fps as f32) / 1_000_000.0,
    }
}

/// All quality tiers sorted by increasing pixel throughput (MP/s).
pub const TIERS: [Tier; 16] = [
    make_tier(0, "144p @ 30", 256, 144, 30),
    make_tier(1, "144p @ 60", 256, 144, 60),
    make_tier(2, "240p @ 30", 426, 240, 30),
    make_tier(3, "240p @ 60", 426, 240, 60),
    make_tier(4, "360p @ 30", 640, 360, 30),
    make_tier(5, "480p @ 30", 854, 480, 30),
    make_tier(6, "360p @ 60", 640, 360, 60),
    make_tier(7, "540p @ 30", 960, 540, 30),
    make_tier(8, "480p @ 60", 854, 480, 60),
    make_tier(9, "720p @ 30", 1280, 720, 30),
    make_tier(10, "540p @ 60", 960, 540, 60),
    make_tier(11, "720p @ 60", 1280, 720, 60),
    make_tier(12, "1080p @ 30", 1920, 1080, 30),
    make_tier(13, "1080p @ 60", 1920, 1080, 60),
    make_tier(14, "4K @ 30", 3840, 2160, 30),
    make_tier(15, "4K @ 60", 3840, 2160, 60),
];

/// Start at the absolute bottom tier so even slow devices display immediately.
pub const DEFAULT_TIER: usize = 0;
pub const MAX_TIER: usize = 15;

impl Tier {
    /// Number of pixels rendered for one frame at this tier.
    pub fn pixels(&self) -> u32 {
        self.width * self.height
    }

    /// Target frame time in milliseconds.
    pub fn budget_ms(&self) -> f32 {
        1000.0 / self.fps as f32
    }

    /// True for the 4K tiers.
    pub fn is_4k(&self) -> bool {
        self.width >= 3840 && self.height >= 2160
    }
}

/// EMA alpha for GPU timestamp durations.
pub const EMA_ALPHA: f32 = 0.15;
/// Tolerance used by the app's rAF pacing gate. The expected presented frame
/// interval accounts for this so display refresh quantization is not mistaken
/// for a performance loss.
pub const PACE_TOLERANCE_MS: f32 = 3.0;
/// Rolling window of normalized frame-load samples used for adaptation.
pub const LOAD_WINDOW: usize = 8;
/// A single frame sample is clamped to this multiple of the expected load so
/// one transient hitch cannot trigger adaptation by itself.
pub const LOAD_SPIKE_CLAMP: f32 = 1.35;
/// Average normalized load above this multiple of target means the tier can no
/// longer hold its target frame rate.
pub const DOWNGRADE_HEADROOM: f32 = 1.08;
/// Consecutive over-budget health samples before stepping resolution down.
pub const DOWNGRADE_FRAMES: u32 = 6;
/// Upward steps require the rolling load to be at or below this multiple of
/// target (healthy frame pacing / GPU work).
pub const UPGRADE_FRAME_HEADROOM: f32 = 1.05;
/// The next resolution level must have GPU time predicted at or below this
/// fraction of its budget before stepping up. The gap to
/// `DOWNGRADE_HEADROOM` (>1.0) provides hysteresis.
pub const UPGRADE_TARGET_HEADROOM: f32 = 0.85;
/// Consecutive healthy frames with predicted GPU headroom before stepping up.
pub const UPGRADE_FRAMES: u32 = 20;
/// When GPU timestamps are unavailable, upward discovery is trial-based and
/// runs after this many healthy frames.
pub const TRIAL_UPGRADE_FRAMES: u32 = 120;
/// Number of frames measured per probe during the initial linear climb.
pub const SWEEP_MEASURE_SAMPLES: u32 = 2;
/// Number of frame-pacing overruns in one probe measurement that reject it.
pub const SWEEP_OVER_SAMPLES: u32 = 2;
/// A probe fits when its average GPU time is at or below its budget.
pub const SWEEP_FIT_HEADROOM: f32 = 1.0;
/// A probe rejects when a frame interval exceeds this multiple of expected.
pub const SWEEP_FRAME_HEADROOM: f32 = 1.15;
/// Maximum number of frame samples to wait for GPU timing during a probe.
pub const SWEEP_GPU_WAIT_FRAMES: u32 = 8;
/// Default display refresh period assumed before rAF deltas are observed.
pub const DEFAULT_DISPLAY_PERIOD_MS: f32 = 1000.0 / 60.0;

/// Frame-time driven adaptive quality controller.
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
    search_active: bool,
    search_samples: u32,
    search_frame_over: u32,
    search_gpu_total: f32,
    search_gpu_count: u32,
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
            search_active: false,
            search_samples: 0,
            search_frame_over: 0,
            search_gpu_total: 0.0,
            search_gpu_count: 0,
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
        self.reset_metrics();
        self.cancel_search();
    }

    /// Jump directly to a tier, clamping the index to the valid range.
    pub fn select_manual_tier(&mut self, index: usize) {
        self.current_index = index.min(MAX_TIER);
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
        self.gpu_timing_available = available;
    }

    fn at_floor(&self) -> bool {
        self.current_index == 0
    }

    fn can_step_up(&self) -> bool {
        self.current_index < MAX_TIER
    }

    /// Expected wall-clock interval between presented frames for the current
    /// tier on the current display, mirroring the app's rAF pacing gate.
    pub fn expected_frame_interval_ms(&self) -> f32 {
        let budget = self.current().budget_ms();
        let period = self.display_period_ms.clamp(1.0, 250.0);
        let gate = (budget - PACE_TOLERANCE_MS).max(0.0);
        let ticks = (gate / period).ceil().max(1.0);
        (ticks * period).max(period)
    }

    /// Begin the initial linear climb from tier 0 (144p @ 30). Steps up one
    /// tier at a time in MP/s order until a tier fails, settling on the
    /// previous good tier, then enters continuous monitoring.
    pub fn start_sweep(&mut self) {
        self.reset_metrics();
        self.search_active = true;
        self.clear_search_measurement();
        self.current_index = DEFAULT_TIER;
    }

    pub fn sweep_active(&self) -> bool {
        self.search_active
    }

    fn reset_metrics(&mut self) {
        self.gpu_ema_ms = None;
        self.clear_load_window();
        self.over_frames = 0;
        self.healthy_frames = 0;
    }

    fn clear_load_window(&mut self) {
        self.load_window = [0.0; LOAD_WINDOW];
        self.load_window_len = 0;
        self.load_window_pos = 0;
        self.load_window_sum = 0.0;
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

    fn clear_search_measurement(&mut self) {
        self.search_samples = 0;
        self.search_frame_over = 0;
        self.search_gpu_total = 0.0;
        self.search_gpu_count = 0;
    }

    fn cancel_search(&mut self) {
        self.search_active = false;
        self.clear_search_measurement();
    }

    fn finish_search(&mut self) {
        self.cancel_search();
        self.reset_metrics();
    }

    /// Discard transient timing state after a pause/background gap.
    pub fn on_pause(&mut self) {
        self.reset_metrics();
        if self.search_active {
            self.clear_search_measurement();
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
        if self.search_active {
            return self.on_search_sample(frame_ms, gpu_valid);
        }
        self.on_monitor_sample(frame_ms, gpu_valid)
    }

    fn on_search_sample(&mut self, frame_ms: f32, gpu_ms: Option<f32>) -> Option<usize> {
        let expected = self.expected_frame_interval_ms();
        let budget = self.current().budget_ms();
        if let Some(ms) = gpu_ms {
            self.gpu_ema_ms = Some(match self.gpu_ema_ms {
                None => ms,
                Some(prev) => prev * (1.0 - EMA_ALPHA) + ms * EMA_ALPHA,
            });
        }
        if !self.adaptive_performance {
            self.cancel_search();
            return None;
        }

        self.search_samples = self.search_samples.saturating_add(1);
        if frame_ms > expected * SWEEP_FRAME_HEADROOM {
            self.search_frame_over = self.search_frame_over.saturating_add(1);
        }
        if let Some(ms) = gpu_ms {
            self.search_gpu_total += ms;
            self.search_gpu_count = self.search_gpu_count.saturating_add(1);
        }

        let frames_ready = self.search_samples >= SWEEP_MEASURE_SAMPLES;
        let gpu_ready = !self.gpu_timing_available
            || self.search_gpu_count >= SWEEP_MEASURE_SAMPLES
            || self.search_samples >= SWEEP_GPU_WAIT_FRAMES;
        if !frames_ready || !gpu_ready {
            return None;
        }

        let frame_failed = self.search_frame_over >= SWEEP_OVER_SAMPLES;
        let gpu_avg = if self.search_gpu_count > 0 {
            Some(self.search_gpu_total / self.search_gpu_count as f32)
        } else {
            None
        };
        let gpu_failed = gpu_avg.is_some_and(|ms| ms > budget * SWEEP_FIT_HEADROOM);
        let fits = !frame_failed && !gpu_failed;
        let probed = self.current_index;
        self.clear_search_measurement();

        if fits {
            if probed < MAX_TIER {
                let next = probed + 1;
                self.current_index = next;
                self.gpu_ema_ms = None;
                self.clear_load_window();
                return Some(next);
            }
            self.finish_search();
            return None;
        }

        if probed == 0 {
            // Even the lowest tier failed; stay at the floor.
            self.current_index = 0;
            self.finish_search();
            return None;
        }

        // Previous tier in the MP/s ladder is known to fit; settle there.
        let previous = probed - 1;
        self.current_index = previous;
        self.finish_search();
        Some(previous)
    }

    fn on_monitor_sample(&mut self, frame_ms: f32, gpu_ms: Option<f32>) -> Option<usize> {
        let expected = self.expected_frame_interval_ms();
        let budget = self.current().budget_ms();
        if let Some(ms) = gpu_ms {
            self.gpu_ema_ms = Some(match self.gpu_ema_ms {
                None => ms,
                Some(prev) => prev * (1.0 - EMA_ALPHA) + ms * EMA_ALPHA,
            });
        }

        let frame_ratio = frame_ms.min(expected * LOAD_SPIKE_CLAMP) / expected;
        let gpu_ratio = gpu_ms
            .map(|ms| ms.min(budget * LOAD_SPIKE_CLAMP) / budget)
            .unwrap_or(0.0);
        let load_ratio = frame_ratio.max(gpu_ratio);
        self.push_load_ratio(load_ratio);

        if !self.adaptive_performance {
            return None;
        }

        let avg_load = self.load_average();

        // Performance decrease: step down one resolution level until stable.
        if avg_load > DOWNGRADE_HEADROOM {
            self.over_frames = self.over_frames.saturating_add(1);
            self.healthy_frames = 0;
        } else {
            self.over_frames = 0;
        }
        if self.over_frames >= DOWNGRADE_FRAMES {
            if self.at_floor() {
                self.reset_metrics();
                return None;
            }
            self.current_index -= 1;
            let new_index = self.current_index;
            self.reset_metrics();
            return Some(new_index);
        }

        // Performance increase: step up one resolution level when healthy and
        // frame-time/GPU headroom predicts the next level will fit.
        if avg_load <= UPGRADE_FRAME_HEADROOM {
            self.healthy_frames = self.healthy_frames.saturating_add(1);
        } else {
            self.healthy_frames = 0;
        }

        if self.can_step_up() {
            let step_up = if self.gpu_ema_ms.is_some() {
                if self.healthy_frames < UPGRADE_FRAMES {
                    false
                } else {
                    let next = &TIERS[self.current_index + 1];
                    let predicted_ms = self.gpu_ema_ms.unwrap_or(f32::INFINITY)
                        * next.pixels() as f32
                        / self.current().pixels() as f32;
                    predicted_ms <= next.budget_ms() * UPGRADE_TARGET_HEADROOM
                }
            } else if !self.gpu_timing_available {
                // No GPU timing: trial one level up after a stable interval.
                self.healthy_frames >= TRIAL_UPGRADE_FRAMES
            } else {
                // GPU timing is enabled but no sample is available yet.
                false
            };

            if step_up {
                self.current_index += 1;
                let new_index = self.current_index;
                self.reset_metrics();
                return Some(new_index);
            }
        }

        None
    }

    pub fn ema_gpu_ms(&self) -> Option<f32> {
        self.gpu_ema_ms
    }

    /// Rolling average normalized load ratio (`1.0` is exactly on target).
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

    fn expected_at(ctrl: &AdaptiveController, tier: &Tier) -> f32 {
        let period = ctrl.display_period_ms.clamp(1.0, 250.0);
        let gate = (tier.budget_ms() - PACE_TOLERANCE_MS).max(0.0);
        let ticks = (gate / period).ceil().max(1.0);
        (ticks * period).max(period)
    }

    fn run_initial_search(
        ctrl: &mut AdaptiveController,
        pixels_per_ms: Option<f32>,
        gpu_timing: bool,
    ) -> Vec<usize> {
        ctrl.set_gpu_timing_available(gpu_timing);
        ctrl.start_sweep();
        let mut steps = Vec::new();
        let mut frames = 0;
        for _ in 0..500 {
            if !ctrl.sweep_active() {
                break;
            }
            let tier = *ctrl.current();
            let frame_ms = match pixels_per_ms {
                Some(rate) => {
                    let gpu_cost = tier.pixels() as f32 / rate;
                    if gpu_cost <= tier.budget_ms() {
                        expected_at(ctrl, &tier)
                    } else {
                        expected_at(ctrl, &tier) * 2.0
                    }
                }
                None => expected_at(ctrl, &tier),
            };
            let gpu_ms = if gpu_timing && pixels_per_ms.is_some() {
                Some(tier.pixels() as f32 / pixels_per_ms.unwrap())
            } else {
                None
            };
            if let Some(index) = ctrl.on_frame_sample(frame_ms, gpu_ms) {
                steps.push(index);
            }
            frames += 1;
        }
        assert!(!ctrl.sweep_active());
        steps.push(frames);
        steps
    }

    #[test]
    fn tiers_are_sorted_by_increasing_mp_s() {
        let expected = [
            ("144p @ 30", 256, 144, 30, 1.106),
            ("144p @ 60", 256, 144, 60, 2.212),
            ("240p @ 30", 426, 240, 30, 3.067),
            ("240p @ 60", 426, 240, 60, 6.134),
            ("360p @ 30", 640, 360, 30, 6.912),
            ("480p @ 30", 854, 480, 30, 12.298),
            ("360p @ 60", 640, 360, 60, 13.824),
            ("540p @ 30", 960, 540, 30, 15.552),
            ("480p @ 60", 854, 480, 60, 24.595),
            ("720p @ 30", 1280, 720, 30, 27.648),
            ("540p @ 60", 960, 540, 60, 31.104),
            ("720p @ 60", 1280, 720, 60, 55.296),
            ("1080p @ 30", 1920, 1080, 30, 62.208),
            ("1080p @ 60", 1920, 1080, 60, 124.416),
            ("4K @ 30", 3840, 2160, 30, 248.832),
            ("4K @ 60", 3840, 2160, 60, 497.664),
        ];

        assert_eq!(TIERS.len(), 16);
        for (i, tier) in TIERS.iter().enumerate() {
            let (label, width, height, fps, throughput) = expected[i];
            assert_eq!(tier.index, i);
            assert_eq!(tier.label, label);
            assert_eq!(tier.width, width);
            assert_eq!(tier.height, height);
            assert_eq!(tier.fps, fps);
            assert_close(tier.throughput_mps, throughput, 0.01);
            assert_eq!(tier.pixels(), tier.width * tier.height);
            if i > 0 {
                assert!(tier.throughput_mps > TIERS[i - 1].throughput_mps);
            }
        }
    }

    #[test]
    fn starts_at_bottom_tier_with_adaptive_enabled() {
        let ctrl = AdaptiveController::new();
        assert_eq!(ctrl.current_index(), 0);
        assert_eq!(ctrl.current().label, "144p @ 30");
        assert!(ctrl.adaptive_performance());
        assert_eq!(ctrl.ema_gpu_ms(), None);
        assert_eq!(ctrl.over_frames(), 0);
        assert!(!ctrl.sweep_active());
    }

    #[test]
    fn expected_interval_accounts_for_display_quantization() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_display_period_ms(1000.0 / 60.0);
        assert_close(ctrl.expected_frame_interval_ms(), 33.333, 0.01);

        ctrl.set_adaptive_performance(false);
        ctrl.select_manual_tier(12);
        ctrl.set_display_period_ms(1000.0 / 75.0);
        let expected = ctrl.expected_frame_interval_ms();
        assert_close(expected, 40.0, 0.01);
        for _ in 0..20 {
            assert_eq!(ctrl.on_frame_sample(expected, None), None);
            assert_eq!(ctrl.current_index(), 12);
        }
        assert_eq!(ctrl.over_frames(), 0);
        assert_close(ctrl.average_load_ratio(), 1.0, 0.001);

        ctrl.select_manual_tier(13);
        ctrl.set_display_period_ms(1000.0 / 144.0);
        let expected = ctrl.expected_frame_interval_ms();
        assert_close(expected, 13.889, 0.01);
        for _ in 0..20 {
            assert_eq!(ctrl.on_frame_sample(expected, None), None);
            assert_eq!(ctrl.current_index(), 13);
        }
        assert_eq!(ctrl.over_frames(), 0);
    }

    #[test]
    fn initial_climb_steps_from_144p_to_best_fit() {
        let mut ctrl = AdaptiveController::new();
        // Default target 30 fps. 60 MP/s fits 720p30 (27.6) but not 1080p30.
        let result = run_initial_search(&mut ctrl, Some(60_000.0), true);
        let frames = *result.last().unwrap();
        let steps = &result[..result.len() - 1];
        assert_eq!(ctrl.current_index(), 11);
        assert_eq!(ctrl.current().label, "720p @ 60");
        let mut expected_steps: Vec<usize> = (1..=12).collect();
        expected_steps.push(11);
        assert_eq!(steps, expected_steps);
        assert!(frames <= 32, "climb took {frames} frames");
    }

    #[test]
    fn initial_climb_without_gpu_timing_uses_frame_pacing() {
        let mut ctrl = AdaptiveController::new();
        let result = run_initial_search(&mut ctrl, Some(20_000.0), false);
        let frames = *result.last().unwrap();
        let steps = &result[..result.len() - 1];
        assert_eq!(ctrl.current_index(), 7);
        assert_eq!(ctrl.current().label, "540p @ 30");
        let mut expected_steps: Vec<usize> = (1..=8).collect();
        expected_steps.push(7);
        assert_eq!(steps, expected_steps);
        assert!(frames <= 24, "climb took {frames} frames");
    }

    #[test]
    fn initial_climb_settles_at_floor_if_everything_fails() {
        let mut ctrl = AdaptiveController::new();
        ctrl.select_manual_tier(13);
        let _ = run_initial_search(&mut ctrl, Some(1_000.0), false).last();
        assert_eq!(ctrl.current_index(), 0);
        assert_eq!(ctrl.current().label, "144p @ 30");
        assert!(!ctrl.sweep_active());
    }

    #[test]
    fn climb_waits_for_gpu_timing_samples_before_deciding() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_gpu_timing_available(true);
        ctrl.start_sweep();
        let expected = ctrl.expected_frame_interval_ms();

        assert_eq!(ctrl.on_frame_sample(expected, None), None);
        assert_eq!(ctrl.on_frame_sample(expected, None), None);
        assert_eq!(ctrl.on_frame_sample(expected, Some(1.0)), None);
        // 144p30 fits -> next tier in the MP/s ladder is 144p60 (index 1).
        assert_eq!(ctrl.on_frame_sample(expected, Some(1.0)), Some(1));
    }

    #[test]
    fn stable_tier_does_not_upgrade_without_headroom() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_initial_search(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 11);
        let expected = expected_at(&ctrl, ctrl.current());
        let gpu_ms = TIERS[11].pixels() as f32 / 60_000.0;
        for _ in 0..500 {
            assert_eq!(ctrl.on_frame_sample(expected, Some(gpu_ms)), None);
            assert_eq!(ctrl.current_index(), 11);
        }
    }

    #[test]
    fn performance_increase_steps_resolution_up_until_stable() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_initial_search(&mut ctrl, Some(20_000.0), true);
        assert_eq!(ctrl.current_index(), 7); // 540p30

        // GPU becomes faster (80 MP/s): climbs through tier 12 (1080p30),
        // then stops before tier 13 (1080p60).
        let mut steps = Vec::new();
        for _ in 0..1000 {
            let tier = *ctrl.current();
            let expected = expected_at(&ctrl, &tier);
            let gpu_ms = tier.pixels() as f32 / 80_000.0;
            if let Some(index) = ctrl.on_frame_sample(expected, Some(gpu_ms)) {
                steps.push(index);
            }
        }
        assert_eq!(steps, vec![8, 9, 10, 11, 12]);
        assert_eq!(ctrl.current_index(), 12);
        assert_eq!(ctrl.current().label, "1080p @ 30");
    }

    #[test]
    fn performance_decrease_steps_resolution_down_until_stable() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_initial_search(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 11); // 720p60

        // GPU slows to 10 MP/s: steps down one tier at a time until 360p30.
        let mut steps = Vec::new();
        for _ in 0..300 {
            let tier = *ctrl.current();
            let expected = expected_at(&ctrl, &tier);
            let gpu_ms = tier.pixels() as f32 / 10_000.0;
            if let Some(index) = ctrl.on_frame_sample(expected, Some(gpu_ms)) {
                steps.push(index);
            }
        }
        assert_eq!(steps, vec![10, 9, 8, 7, 6, 5, 4]);
        assert_eq!(ctrl.current_index(), 4);
        assert_eq!(ctrl.current().label, "360p @ 30");
    }

    #[test]
    fn frame_pacing_loss_steps_down_even_when_gpu_timestamp_is_low() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_initial_search(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 11);
        let expected = expected_at(&ctrl, ctrl.current());
        let over_frame = expected * 1.5;
        for _ in 0..(DOWNGRADE_FRAMES - 1) {
            assert_eq!(ctrl.on_frame_sample(over_frame, Some(1.0)), None);
            assert_eq!(ctrl.current_index(), 11);
        }
        assert_eq!(ctrl.on_frame_sample(over_frame, Some(1.0)), Some(10));
        assert_eq!(ctrl.current_index(), 10);
    }

    #[test]
    fn trial_upgrade_without_gpu_timing() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_initial_search(&mut ctrl, Some(20_000.0), false);
        assert_eq!(ctrl.current_index(), 7);

        let expected = expected_at(&ctrl, ctrl.current());
        let mut transition = None;
        for _ in 0..TRIAL_UPGRADE_FRAMES {
            transition = ctrl.on_frame_sample(expected, None);
        }
        assert_eq!(transition, Some(8));
        assert_eq!(ctrl.current_index(), 8);
    }

    #[test]
    fn single_frame_spike_does_not_adapt() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_initial_search(&mut ctrl, Some(60_000.0), true);
        assert_eq!(ctrl.current_index(), 11);
        let expected = expected_at(&ctrl, ctrl.current());
        let gpu_ms = TIERS[11].pixels() as f32 / 60_000.0;
        assert_eq!(ctrl.on_frame_sample(expected * 8.0, Some(gpu_ms)), None);
        for _ in 0..40 {
            assert_eq!(ctrl.on_frame_sample(expected, Some(gpu_ms)), None);
            assert_eq!(ctrl.current_index(), 11);
        }
        assert_eq!(ctrl.over_frames(), 0);
    }

    #[test]
    fn floor_failure_stays_stable_at_144p30() {
        let mut ctrl = AdaptiveController::new();
        ctrl.select_manual_tier(0);
        for _ in 0..100 {
            assert_eq!(ctrl.on_frame_sample(100000.0, Some(100000.0)), None);
            assert_eq!(ctrl.current_index(), 0);
        }
        assert!(!ctrl.sweep_active());
        assert_eq!(ctrl.budget_ms(), 1000.0 / 30.0);
    }

    #[test]
    fn manual_mode_never_adapts_but_updates_telemetry() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_adaptive_performance(false);
        assert!(!ctrl.adaptive_performance());

        let expected = ctrl.expected_frame_interval_ms();
        for _ in 0..200 {
            assert_eq!(ctrl.on_frame_sample(expected, Some(1000.0)), None);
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
        ctrl.select_manual_tier(0);
        ctrl.start_sweep();
        let expected = expected_at(&ctrl, ctrl.current());
        assert_eq!(ctrl.on_frame_sample(expected, None), None);
        // Probe 144p30 fits; next MP/s tier is 144p60 (index 1).
        assert_eq!(ctrl.on_frame_sample(expected, None), Some(1));
        assert!(ctrl.sweep_active());

        ctrl.select_manual_tier(5);
        assert!(!ctrl.sweep_active());
        assert_eq!(ctrl.current_index(), 5);
        for _ in 0..10 {
            let expected = expected_at(&ctrl, ctrl.current());
            assert_eq!(ctrl.on_frame_sample(expected, Some(1.0)), None);
        }
        assert_eq!(ctrl.current_index(), 5);
    }

    #[test]
    fn pause_discards_partial_climb_measurement() {
        let mut ctrl = AdaptiveController::new();
        ctrl.start_sweep();
        let expected = expected_at(&ctrl, ctrl.current());
        assert_eq!(ctrl.on_frame_sample(expected, None), None);
        ctrl.on_pause();
        assert!(ctrl.sweep_active());
        assert_eq!(ctrl.ema_gpu_ms(), None);

        assert_eq!(ctrl.on_frame_sample(expected, None), None);
        assert_eq!(ctrl.on_frame_sample(expected, None), Some(1));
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

        let expected = expected_at(&ctrl, ctrl.current());
        assert_eq!(ctrl.on_frame_sample(expected, Some(10.0)), None);
        assert_close(ctrl.ema_gpu_ms().unwrap(), 10.0, 1e-6);
        for sample in invalid {
            assert_eq!(ctrl.on_frame_sample(sample, Some(999.0)), None);
            assert_close(ctrl.ema_gpu_ms().unwrap(), 10.0, 1e-6);
        }
        assert_eq!(ctrl.on_frame_sample(expected, Some(f32::NAN)), None);
        assert_close(ctrl.ema_gpu_ms().unwrap(), 10.0, 1e-6);
    }

    #[test]
    fn high_end_capacity_climbs_to_4k60() {
        let mut ctrl = AdaptiveController::new();
        let _ = run_initial_search(&mut ctrl, Some(600_000.0), true);
        assert_eq!(ctrl.current_index(), 15);
        assert_eq!(ctrl.current().label, "4K @ 60");
    }
}
