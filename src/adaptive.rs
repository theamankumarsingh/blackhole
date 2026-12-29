//! Throughput-sorted adaptive quality tiers and the frame-time controller.
//!
//! Tiers are ordered by pixel throughput (width * height * fps) so stepping
//! one index up or down always moves to the next workload. The controller
//! smooths measured GPU frame time with an EMA, downgrades quickly when the
//! current tier overruns its frame budget, and upgrades slowly only after a
//! cooldown and sustained spare capacity.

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

/// All quality tiers sorted strictly by increasing throughput.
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

pub const DEFAULT_TIER: usize = 12;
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

pub const EMA_ALPHA: f32 = 0.15;
pub const DOWNGRADE_FRAMES: u32 = 8;
pub const UPGRADE_FRAMES: u32 = 50;
pub const DOWNGRADE_COOLDOWN_FRAMES: u32 = 20;
pub const UPGRADE_COOLDOWN_FRAMES: u32 = 90;
pub const DOWNGRADE_HEADROOM: f32 = 1.10;
pub const UPGRADE_HEADROOM: f32 = 0.80;

/// Frame-time driven adaptive quality controller.
#[derive(Clone, Debug)]
pub struct AdaptiveController {
    current_index: usize,
    auto_optimize: bool,
    ema_gpu_ms: Option<f32>,
    over_frames: u32,
    under_frames: u32,
    cooldown_frames: u32,
}

impl AdaptiveController {
    pub fn new() -> Self {
        Self {
            current_index: DEFAULT_TIER,
            auto_optimize: true,
            ema_gpu_ms: None,
            over_frames: 0,
            under_frames: 0,
            cooldown_frames: 0,
        }
    }

    pub fn current_index(&self) -> usize {
        self.current_index
    }

    pub fn current(&self) -> &'static Tier {
        &TIERS[self.current_index]
    }

    pub fn auto_optimize(&self) -> bool {
        self.auto_optimize
    }

    /// Toggle automatic transitions. The current tier is kept, while EMA and
    /// transition state are cleared so fresh samples decide from scratch.
    pub fn set_auto_optimize(&mut self, enabled: bool) {
        self.auto_optimize = enabled;
        self.ema_gpu_ms = None;
        self.over_frames = 0;
        self.under_frames = 0;
        self.cooldown_frames = 0;
    }

    /// Jump directly to a tier, clamping the index to the valid range.
    pub fn select_manual_tier(&mut self, index: usize) {
        self.current_index = index.min(MAX_TIER);
        self.ema_gpu_ms = None;
        self.over_frames = 0;
        self.under_frames = 0;
        self.cooldown_frames = 0;
    }

    /// Feed one measured GPU frame time in milliseconds. Returns the new tier
    /// index when a transition happened on this sample.
    pub fn on_gpu_sample(&mut self, gpu_ms: f32) -> Option<usize> {
        if !gpu_ms.is_finite() || gpu_ms <= 0.0 {
            return None;
        }

        self.ema_gpu_ms = Some(match self.ema_gpu_ms {
            None => gpu_ms,
            Some(prev) => prev * (1.0 - EMA_ALPHA) + gpu_ms * EMA_ALPHA,
        });

        if !self.auto_optimize {
            return None;
        }

        let ema = self.ema_gpu_ms?;
        let budget = self.current().budget_ms();

        // Downgrade detection. The floor never steps below tier zero.
        if ema > budget * DOWNGRADE_HEADROOM {
            self.over_frames = self.over_frames.saturating_add(1);
        } else {
            self.over_frames = 0;
        }

        if self.over_frames >= DOWNGRADE_FRAMES && self.current_index > 0 {
            self.current_index -= 1;
            self.ema_gpu_ms = None;
            self.over_frames = 0;
            self.under_frames = 0;
            self.cooldown_frames = DOWNGRADE_COOLDOWN_FRAMES;
            return Some(self.current_index);
        }

        // Cooldowns only block upgrades. A sample that started inside a
        // cooldown never accumulates upgrade evidence, even if it decrements
        // the cooldown to zero.
        let was_cooling = self.cooldown_frames > 0;
        if was_cooling {
            self.cooldown_frames -= 1;
        }

        let can_upgrade = if self.current_index < MAX_TIER && ema <= budget * DOWNGRADE_HEADROOM {
            let capacity = self.capacity_mps().unwrap_or(0.0);
            let next = &TIERS[self.current_index + 1];
            capacity * UPGRADE_HEADROOM > next.throughput_mps
        } else {
            false
        };

        if can_upgrade && !was_cooling && self.cooldown_frames == 0 {
            self.under_frames = self.under_frames.saturating_add(1);
        } else {
            self.under_frames = 0;
        }

        if self.under_frames >= UPGRADE_FRAMES && self.current_index < MAX_TIER {
            self.current_index += 1;
            self.ema_gpu_ms = None;
            self.over_frames = 0;
            self.under_frames = 0;
            self.cooldown_frames = UPGRADE_COOLDOWN_FRAMES;
            return Some(self.current_index);
        }

        None
    }

    pub fn ema_gpu_ms(&self) -> Option<f32> {
        self.ema_gpu_ms
    }

    pub fn capacity_mps(&self) -> Option<f32> {
        let ema = self.ema_gpu_ms?;
        let tier = self.current();
        Some((tier.width * tier.height) as f32 / (ema * 1000.0))
    }

    pub fn cooldown_frames(&self) -> u32 {
        self.cooldown_frames
    }

    /// Alias for the frames remaining before upgrades may accumulate.
    pub fn cooldown_remaining(&self) -> u32 {
        self.cooldown_frames
    }

    pub fn over_frames(&self) -> u32 {
        self.over_frames
    }

    pub fn under_frames(&self) -> u32 {
        self.under_frames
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

    /// Drive an upgrade from the current tier and return the new index.
    fn upgrade_once(ctrl: &mut AdaptiveController, gpu_ms: f32) -> Option<usize> {
        let mut transition = None;
        for _ in 0..UPGRADE_FRAMES {
            transition = ctrl.on_gpu_sample(gpu_ms);
        }
        transition
    }

    #[test]
    fn tiers_are_strictly_sorted_by_throughput() {
        let expected = [
            1.106, 2.212, 3.067, 6.134, 6.912, 12.298, 13.824, 15.552, 24.595, 27.648, 31.104,
            55.296, 62.208, 124.416, 248.832, 497.664,
        ];
        let labels = [
            "144p @ 30",
            "144p @ 60",
            "240p @ 30",
            "240p @ 60",
            "360p @ 30",
            "480p @ 30",
            "360p @ 60",
            "540p @ 30",
            "480p @ 60",
            "720p @ 30",
            "540p @ 60",
            "720p @ 60",
            "1080p @ 30",
            "1080p @ 60",
            "4K @ 30",
            "4K @ 60",
        ];

        assert_eq!(TIERS.len(), 16);
        for (i, tier) in TIERS.iter().enumerate() {
            assert_eq!(tier.index, i);
            assert_eq!(tier.label, labels[i]);
            assert_close(tier.throughput_mps, expected[i], 0.01);
            assert_eq!(tier.pixels(), tier.width * tier.height);
            assert_close(tier.budget_ms(), 1000.0 / tier.fps as f32, 1e-6);
            if i > 0 {
                assert!(tier.throughput_mps > TIERS[i - 1].throughput_mps);
            }
        }

        assert_eq!(DEFAULT_TIER, 12);
        assert_eq!(MAX_TIER, 15);
        assert_eq!(TIERS[DEFAULT_TIER].label, "1080p @ 30");
        assert_eq!(TIERS[DEFAULT_TIER].width, 1920);
        assert_eq!(TIERS[DEFAULT_TIER].height, 1080);
        assert_eq!(TIERS[DEFAULT_TIER].fps, 30);
        assert!(!TIERS[DEFAULT_TIER].is_4k());
        assert_eq!(TIERS[MAX_TIER].label, "4K @ 60");
        assert_eq!(TIERS[MAX_TIER].width, 3840);
        assert_eq!(TIERS[MAX_TIER].height, 2160);
        assert_eq!(TIERS[MAX_TIER].fps, 60);
        assert!(TIERS[MAX_TIER].is_4k());
        assert!(TIERS[14].is_4k());
    }

    #[test]
    fn downgrade_from_1080p30() {
        let mut ctrl = AdaptiveController::new();
        assert_eq!(ctrl.current_index(), 12);
        assert_eq!(ctrl.current().label, "1080p @ 30");
        assert_eq!(ctrl.auto_optimize(), true);

        for i in 0..7 {
            assert_eq!(ctrl.on_gpu_sample(45.0), None);
            assert_eq!(ctrl.current_index(), 12);
            assert_eq!(ctrl.over_frames(), (i + 1) as u32);
        }
        assert_eq!(ctrl.over_frames(), 7);
        assert_eq!(ctrl.on_gpu_sample(45.0), Some(11));
        assert_eq!(ctrl.current_index(), 11);
        assert_eq!(ctrl.current().label, "720p @ 60");
        assert_eq!(ctrl.ema_gpu_ms(), None);
        assert_eq!(ctrl.over_frames(), 0);
        assert_eq!(ctrl.under_frames(), 0);
        assert_eq!(ctrl.cooldown_frames(), DOWNGRADE_COOLDOWN_FRAMES);
    }

    #[test]
    fn floor_clamp_at_144p30() {
        let mut ctrl = AdaptiveController::new();
        ctrl.select_manual_tier(0);
        assert_eq!(ctrl.current_index(), 0);
        assert_eq!(ctrl.ema_gpu_ms(), None);
        assert_eq!(ctrl.cooldown_frames(), 0);

        for _ in 0..100 {
            assert_eq!(ctrl.on_gpu_sample(100000.0), None);
            assert_eq!(ctrl.current_index(), 0);
        }
        assert_eq!(ctrl.budget_ms(), 1000.0 / 30.0);
    }

    #[test]
    fn upgrade_to_1080p60() {
        let mut ctrl = AdaptiveController::new();
        assert_eq!(ctrl.current_index(), 12);

        for i in 0..49 {
            assert_eq!(ctrl.on_gpu_sample(1.0), None);
            assert_eq!(ctrl.current_index(), 12);
            assert_eq!(ctrl.under_frames(), (i + 1) as u32);
        }
        assert_eq!(ctrl.under_frames(), 49);
        assert_close(
            ctrl.capacity_mps().unwrap(),
            TIERS[12].pixels() as f32 / 1000.0,
            1e-3,
        );
        assert_eq!(ctrl.on_gpu_sample(1.0), Some(13));
        assert_eq!(ctrl.current_index(), 13);
        assert_eq!(ctrl.current().label, "1080p @ 60");
        assert_eq!(ctrl.ema_gpu_ms(), None);
        assert_eq!(ctrl.over_frames(), 0);
        assert_eq!(ctrl.under_frames(), 0);
        assert_eq!(ctrl.cooldown_frames(), UPGRADE_COOLDOWN_FRAMES);
    }

    #[test]
    fn upgrade_to_4k30_and_4k60() {
        let mut ctrl = AdaptiveController::new();
        ctrl.select_manual_tier(13);
        assert_eq!(ctrl.current_index(), 13);

        assert_eq!(upgrade_once(&mut ctrl, 1.0), Some(14));
        assert_eq!(ctrl.current_index(), 14);
        assert_eq!(ctrl.cooldown_frames(), UPGRADE_COOLDOWN_FRAMES);

        // Burn the full upgrade cooldown without accumulating evidence.
        for _ in 0..UPGRADE_COOLDOWN_FRAMES {
            assert_eq!(ctrl.on_gpu_sample(1.0), None);
        }
        assert_eq!(ctrl.current_index(), 14);
        assert_eq!(ctrl.cooldown_frames(), 0);
        assert_eq!(ctrl.under_frames(), 0);

        for _ in 0..49 {
            assert_eq!(ctrl.on_gpu_sample(1.0), None);
            assert_eq!(ctrl.current_index(), 14);
        }
        assert_eq!(ctrl.under_frames(), 49);
        assert_eq!(ctrl.on_gpu_sample(1.0), Some(15));
        assert_eq!(ctrl.current_index(), 15);
        assert_eq!(ctrl.current().label, "4K @ 60");

        // A fresh controller starting at 4K30 upgrades on the 50th sample.
        let mut fresh = AdaptiveController::new();
        fresh.select_manual_tier(14);
        assert_eq!(fresh.current_index(), 14);
        for _ in 0..(UPGRADE_FRAMES - 1) {
            assert_eq!(fresh.on_gpu_sample(1.0), None);
            assert_eq!(fresh.current_index(), 14);
        }
        assert_eq!(fresh.under_frames(), UPGRADE_FRAMES - 1);
        assert_eq!(fresh.on_gpu_sample(1.0), Some(15));
        assert_eq!(fresh.current_index(), 15);
    }

    #[test]
    fn ceiling_clamp_at_4k60() {
        let mut ctrl = AdaptiveController::new();
        ctrl.select_manual_tier(MAX_TIER);
        assert_eq!(ctrl.current_index(), 15);
        assert_eq!(ctrl.current().label, "4K @ 60");

        for _ in 0..500 {
            assert_eq!(ctrl.on_gpu_sample(1.0), None);
            assert_eq!(ctrl.current_index(), 15);
        }
        assert_eq!(ctrl.over_frames(), 0);
        assert_eq!(ctrl.under_frames(), 0);
    }

    #[test]
    fn hysteresis_band() {
        // Inside the 1.0 to 1.10 budget band neither downgrade nor upgrade.
        let mut ctrl = AdaptiveController::new();
        let gpu_ms = ctrl.budget_ms() * 1.05;
        for _ in 0..200 {
            assert_eq!(ctrl.on_gpu_sample(gpu_ms), None);
            assert_eq!(ctrl.current_index(), 12);
        }
        assert_eq!(ctrl.over_frames(), 0);
        assert_eq!(ctrl.under_frames(), 0);

        // Spare capacity just below the upgrade threshold never upgrades.
        let mut ctrl = AdaptiveController::new();
        let below_capacity_ms = TIERS[12].pixels() as f32 / (150.0 * 1000.0);
        let capacity = TIERS[12].pixels() as f32 / (below_capacity_ms * 1000.0);
        assert!(capacity * UPGRADE_HEADROOM <= TIERS[13].throughput_mps);
        for _ in 0..200 {
            assert_eq!(ctrl.on_gpu_sample(below_capacity_ms), None);
            assert_eq!(ctrl.current_index(), 12);
        }
        assert_eq!(ctrl.under_frames(), 0);

        // Alternating samples straddle the downgrade threshold. The EMA rises
        // above the threshold on high samples and dips below it on low ones,
        // resetting over_frames so it never reaches DOWNGRADE_FRAMES.
        let mut ctrl = AdaptiveController::new();
        let mut saw_over = false;
        let mut saw_reset = false;
        let mut was_over = false;
        for i in 0..200 {
            let sample = if i % 2 == 0 { 10.0 } else { 60.0 };
            assert_eq!(ctrl.on_gpu_sample(sample), None);
            assert_eq!(ctrl.current_index(), 12);
            let over = ctrl.over_frames();
            assert!(over < DOWNGRADE_FRAMES);
            if over > 0 {
                saw_over = true;
                was_over = true;
            } else if was_over {
                saw_reset = true;
                was_over = false;
            }
        }
        assert!(saw_over);
        assert!(saw_reset);
        assert!(ctrl.over_frames() < DOWNGRADE_FRAMES);
    }

    #[test]
    fn cooldown_after_upgrade() {
        let mut ctrl = AdaptiveController::new();
        assert_eq!(upgrade_once(&mut ctrl, 1.0), Some(13));
        assert_eq!(ctrl.current_index(), 13);
        assert_eq!(ctrl.cooldown_frames(), UPGRADE_COOLDOWN_FRAMES);
        assert_eq!(ctrl.cooldown_remaining(), UPGRADE_COOLDOWN_FRAMES);

        // 89 samples leave one cooldown frame. under_frames stays zero.
        for _ in 0..89 {
            assert_eq!(ctrl.on_gpu_sample(1.0), None);
            assert_eq!(ctrl.current_index(), 13);
            assert_eq!(ctrl.under_frames(), 0);
        }
        assert_eq!(ctrl.cooldown_frames(), 1);
        assert_eq!(ctrl.cooldown_remaining(), 1);

        // The next sample expires the cooldown but does not accumulate.
        assert_eq!(ctrl.on_gpu_sample(1.0), None);
        assert_eq!(ctrl.cooldown_frames(), 0);
        assert_eq!(ctrl.under_frames(), 0);

        // Fresh run of UPGRADE_FRAMES samples upgrades to 1080p60 to 4K30.
        for _ in 0..(UPGRADE_FRAMES - 1) {
            assert_eq!(ctrl.on_gpu_sample(1.0), None);
            assert_eq!(ctrl.current_index(), 13);
        }
        assert_eq!(ctrl.under_frames(), UPGRADE_FRAMES - 1);
        assert_eq!(ctrl.on_gpu_sample(1.0), Some(14));
        assert_eq!(ctrl.current_index(), 14);
        assert_eq!(ctrl.cooldown_frames(), UPGRADE_COOLDOWN_FRAMES);
    }

    #[test]
    fn manual_mode_never_transitions_but_updates_ema() {
        let mut ctrl = AdaptiveController::new();
        ctrl.set_auto_optimize(false);
        assert_eq!(ctrl.auto_optimize(), false);

        for _ in 0..200 {
            assert_eq!(ctrl.on_gpu_sample(1000.0), None);
            assert_eq!(ctrl.current_index(), 12);
        }
        match ctrl.ema_gpu_ms() {
            Some(ema) => assert_close(ema, 1000.0, 1e-3),
            None => panic!("EMA should be updated in manual mode"),
        }
        assert_eq!(ctrl.over_frames(), 0);
        assert_eq!(ctrl.under_frames(), 0);
        assert_eq!(ctrl.cooldown_frames(), 0);

        // Re-enabling clears EMA and counters but keeps the current tier.
        ctrl.on_gpu_sample(1000.0);
        assert!(ctrl.ema_gpu_ms().is_some());
        ctrl.set_auto_optimize(true);
        assert_eq!(ctrl.auto_optimize(), true);
        assert_eq!(ctrl.current_index(), 12);
        assert_eq!(ctrl.ema_gpu_ms(), None);
        assert_eq!(ctrl.over_frames(), 0);
        assert_eq!(ctrl.under_frames(), 0);
        assert_eq!(ctrl.cooldown_frames(), 0);

        // select_manual_tier clamps and resets state as well.
        ctrl.select_manual_tier(999);
        assert_eq!(ctrl.current_index(), MAX_TIER);
        assert_eq!(ctrl.ema_gpu_ms(), None);
        ctrl.on_gpu_sample(1.0);
        ctrl.select_manual_tier(4);
        assert_eq!(ctrl.current_index(), 4);
        assert_eq!(ctrl.ema_gpu_ms(), None);
        assert_eq!(ctrl.cooldown_frames(), 0);
    }

    #[test]
    fn invalid_samples_ignored() {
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
            assert_eq!(ctrl.on_gpu_sample(sample), None);
            assert_eq!(ctrl.ema_gpu_ms(), None);
            assert_eq!(ctrl.current_index(), 12);
            assert_eq!(ctrl.over_frames(), 0);
            assert_eq!(ctrl.under_frames(), 0);
        }

        assert_eq!(ctrl.on_gpu_sample(10.0), None);
        assert_close(ctrl.ema_gpu_ms().unwrap(), 10.0, 1e-6);
        for sample in invalid {
            assert_eq!(ctrl.on_gpu_sample(sample), None);
            assert_close(ctrl.ema_gpu_ms().unwrap(), 10.0, 1e-6);
        }
    }

    #[test]
    fn downgrade_fast_during_cooldown() {
        let mut ctrl = AdaptiveController::new();
        assert_eq!(upgrade_once(&mut ctrl, 1.0), Some(13));
        assert_eq!(ctrl.current_index(), 13);
        assert!(ctrl.cooldown_frames() > 0);

        for _ in 0..7 {
            assert_eq!(ctrl.on_gpu_sample(400.0), None);
            assert_eq!(ctrl.current_index(), 13);
            assert!(ctrl.cooldown_frames() > 0);
        }
        assert_eq!(ctrl.over_frames(), 7);
        assert_eq!(ctrl.on_gpu_sample(400.0), Some(12));
        assert_eq!(ctrl.current_index(), 12);
        assert_eq!(ctrl.cooldown_frames(), DOWNGRADE_COOLDOWN_FRAMES);
    }
}
