//! Physical parameters for the simulator, packed directly into a uniform buffer.
//!
//! Switching presets only requires writing a new `BlackHolePreset` to the GPU.
//! The WGSL struct in `shaders/common.wgsl` must stay byte-identical.

use bytemuck::{Pod, Zeroable};

/// Size: 64 bytes (sixteen 4-byte scalars).
///
/// All lengths are in units of `r_s`. `spin_a` is reserved for a future Kerr
/// pipeline. The current Schwarzschild shaders ignore it.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct BlackHolePreset {
    pub rs: f32,
    pub r_isco: f32,
    pub r_out: f32,
    pub disk_thickness: f32,
    pub t_peak: f32,
    pub doppler_exp: f32,
    pub bloom_intensity: f32,
    pub bloom_threshold: f32,
    pub exposure: f32,
    pub spin_a: f32,
    pub disk_density: f32,
    pub inner_fade: f32,
    pub camera_distance: f32,
    pub star_density: f32,
    pub pad0: f32,
    pub pad1: f32,
}

impl BlackHolePreset {
    /// Default Schwarzschild thin-disk preset.
    pub const fn default_preset() -> Self {
        Self {
            rs: 1.0,
            r_isco: 3.0,
            r_out: 12.0,
            disk_thickness: 0.0,
            t_peak: 11000.0,
            doppler_exp: 4.0,
            bloom_intensity: 0.65,
            bloom_threshold: 0.8,
            exposure: 1.1,
            spin_a: 0.0,
            disk_density: 0.9,
            inner_fade: 0.35,
            camera_distance: 20.0,
            star_density: 1.0,
            pad0: 0.0,
            pad1: 0.0,
        }
    }

    /// Clamp experimental values to shader-safe ranges.
    pub fn sanitize(&mut self) {
        self.rs = self.rs.clamp(0.25, 4.0);
        self.r_isco = self.r_isco.max(1.51 * self.rs);
        self.r_out = self.r_out.max(self.r_isco + 0.5 * self.rs);
        self.t_peak = self.t_peak.clamp(1000.0, 40000.0);
        self.doppler_exp = self.doppler_exp.clamp(0.0, 6.0);
        self.bloom_intensity = self.bloom_intensity.clamp(0.0, 2.0);
        self.bloom_threshold = self.bloom_threshold.clamp(0.0, 10.0);
        self.exposure = self.exposure.clamp(0.05, 8.0);
        self.disk_density = self.disk_density.clamp(0.0, 2.0);
        self.inner_fade = self.inner_fade.clamp(0.01, 4.0);
        self.camera_distance = self.camera_distance.max(2.5 * self.rs);
        self.star_density = self.star_density.clamp(0.0, 2.0);
        // Kerr spin is reserved and must stay zero for the Schwarzschild path.
        self.spin_a = 0.0;
    }
}

impl Default for BlackHolePreset {
    fn default() -> Self {
        Self::default_preset()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn preset_layout_is_64_bytes() {
        assert_eq!(size_of::<BlackHolePreset>(), 64);
        assert_eq!(std::mem::offset_of!(BlackHolePreset, rs), 0);
        assert_eq!(std::mem::offset_of!(BlackHolePreset, spin_a), 36);
        assert_eq!(std::mem::offset_of!(BlackHolePreset, camera_distance), 48);
        assert_eq!(std::mem::offset_of!(BlackHolePreset, pad1), 60);
    }

    #[test]
    fn default_preset_matches_required_baseline() {
        let p = BlackHolePreset::default();
        assert_eq!(p.rs, 1.0);
        assert_eq!(p.r_isco, 3.0 * p.rs);
        assert!(p.r_out > p.r_isco);
        assert_eq!(p.doppler_exp, 4.0);
        assert_eq!(p.spin_a, 0.0);
        assert!(p.bloom_intensity > 0.0);
        assert_eq!(p.camera_distance, 20.0);
    }

    #[test]
    fn sanitize_keeps_spin_reserved_and_disk_ordered() {
        let mut p = BlackHolePreset::default();
        p.spin_a = 0.9;
        p.t_peak = 1.0;
        p.doppler_exp = 99.0;
        p.r_isco = 0.1;
        p.r_out = 0.2;
        p.sanitize();
        assert_eq!(p.spin_a, 0.0);
        assert_eq!(p.t_peak, 1000.0);
        assert_eq!(p.doppler_exp, 6.0);
        assert!(p.r_isco >= 1.51 * p.rs);
        assert!(p.r_out > p.r_isco);
    }
}
