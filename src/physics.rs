//! Pure-Rust physics helpers mirroring the WGSL shader equations.
//!
//! No GPU dependencies live here so the formulas can be unit-tested directly.
//! All lengths are in units of the Schwarzschild radius unless noted otherwise.

pub const BLACKBODY_LUT_SIZE: usize = 64;
pub const BLACKBODY_T_MIN: f32 = 1000.0;
pub const BLACKBODY_T_MAX: f32 = 40000.0;

/// Linear sRGB chromaticity table mirrored from shaders/common.wgsl.
pub const BLACKBODY_LUT: [[f32; 3]; BLACKBODY_LUT_SIZE] = [
    [1.0000, 0.0286, 0.0000],
    [1.0000, 0.0415, 0.0000],
    [1.0000, 0.0557, 0.0000],
    [1.0000, 0.0712, 0.0000],
    [1.0000, 0.0881, 0.0000],
    [1.0000, 0.1063, 0.0000],
    [1.0000, 0.1259, 0.0000],
    [1.0000, 0.1468, 0.0000],
    [1.0000, 0.1690, 0.0000],
    [1.0000, 0.1925, 0.0000],
    [1.0000, 0.2173, 0.0000],
    [1.0000, 0.2434, 0.0000],
    [1.0000, 0.2708, 0.0094],
    [1.0000, 0.2993, 0.0215],
    [1.0000, 0.3290, 0.0364],
    [1.0000, 0.3598, 0.0543],
    [1.0000, 0.3915, 0.0756],
    [1.0000, 0.4243, 0.1006],
    [1.0000, 0.4578, 0.1296],
    [1.0000, 0.4922, 0.1628],
    [1.0000, 0.5271, 0.2004],
    [1.0000, 0.5626, 0.2426],
    [1.0000, 0.5984, 0.2895],
    [1.0000, 0.6345, 0.3412],
    [1.0000, 0.6707, 0.3977],
    [1.0000, 0.7068, 0.4588],
    [1.0000, 0.7427, 0.5244],
    [1.0000, 0.7782, 0.5944],
    [1.0000, 0.8133, 0.6683],
    [1.0000, 0.8476, 0.7458],
    [1.0000, 0.8811, 0.8265],
    [1.0000, 0.9137, 0.9099],
    [1.0000, 0.9453, 0.9955],
    [0.9236, 0.9012, 1.0000],
    [0.8540, 0.8582, 1.0000],
    [0.7938, 0.8199, 1.0000],
    [0.7415, 0.7857, 1.0000],
    [0.6959, 0.7550, 1.0000],
    [0.6561, 0.7275, 1.0000],
    [0.6211, 0.7027, 1.0000],
    [0.5902, 0.6804, 1.0000],
    [0.5629, 0.6602, 1.0000],
    [0.5388, 0.6420, 1.0000],
    [0.5173, 0.6255, 1.0000],
    [0.4981, 0.6106, 1.0000],
    [0.4810, 0.5970, 1.0000],
    [0.4656, 0.5846, 1.0000],
    [0.4518, 0.5733, 1.0000],
    [0.4394, 0.5631, 1.0000],
    [0.4282, 0.5537, 1.0000],
    [0.4180, 0.5451, 1.0000],
    [0.4088, 0.5372, 1.0000],
    [0.4005, 0.5300, 1.0000],
    [0.3929, 0.5234, 1.0000],
    [0.3859, 0.5173, 1.0000],
    [0.3796, 0.5117, 1.0000],
    [0.3738, 0.5066, 1.0000],
    [0.3685, 0.5018, 1.0000],
    [0.3637, 0.4975, 1.0000],
    [0.3592, 0.4934, 1.0000],
    [0.3551, 0.4897, 1.0000],
    [0.3513, 0.4862, 1.0000],
    [0.3478, 0.4830, 1.0000],
    [0.3445, 0.4800, 1.0000],
];

pub fn photon_sphere(rs: f32) -> f32 {
    1.5 * rs
}

pub fn critical_impact_parameter(rs: f32) -> f32 {
    1.5 * 3.0_f32.sqrt() * rs
}

pub fn adaptive_step(r: f32, rs: f32, k: f32, step_min: f32, step_max: f32) -> f32 {
    (k * (r - 0.8 * rs)).clamp(step_min, step_max)
}

pub fn disk_crossing(y_prev: f32, y_curr: f32) -> Option<f32> {
    if y_prev * y_curr <= 0.0 && y_prev != y_curr {
        let t = -y_prev / (y_curr - y_prev);
        Some(t)
    } else {
        None
    }
}

pub fn interpolate_hit(prev: [f32; 3], curr: [f32; 3], t: f32) -> [f32; 3] {
    [
        prev[0] + (curr[0] - prev[0]) * t,
        prev[1] + (curr[1] - prev[1]) * t,
        prev[2] + (curr[2] - prev[2]) * t,
    ]
}

pub fn keplerian_beta(rs: f32, r: f32) -> f32 {
    (rs / (2.0 * (r - rs).max(1.0e-4))).sqrt().clamp(0.0, 0.99)
}

pub fn gravitational_alpha(rs: f32, r: f32) -> f32 {
    (1.0 - rs / r.max(1.0e-4)).max(0.0).sqrt()
}

pub fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn doppler_factor(rs: f32, r: f32, beta_vec: [f32; 3], ray_dir: [f32; 3]) -> f32 {
    let beta = keplerian_beta(rs, r);
    let alpha = gravitational_alpha(rs, r);
    let numerator = alpha * (1.0 - beta * beta).max(0.0).sqrt();
    let denominator = (1.0 + dot3(beta_vec, ray_dir)).max(0.05);
    numerator / denominator
}

fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub fn disk_temperature(rs: f32, risco: f32, t_peak: f32, r: f32, inner_fade: f32) -> f32 {
    let _ = rs;
    let r_safe = r.max(1.0e-4);
    let ratio = (risco / r_safe).max(0.0);
    let profile = ratio.powf(0.75) * (1.0 - ratio.sqrt()).max(0.0).powf(0.25);
    let edge = smoothstep(0.0, inner_fade.max(0.001), r_safe - risco);
    (t_peak * profile * edge).max(1.0)
}

pub fn bolometric_intensity(t_emit: f32, t_peak: f32) -> f32 {
    (t_emit.max(0.0) / t_peak.max(1.0e-4)).powi(4)
}

pub fn blackbody_lut_position(temperature: f32) -> (usize, usize, f32) {
    let t = temperature.clamp(BLACKBODY_T_MIN, BLACKBODY_T_MAX);
    let u = (t / BLACKBODY_T_MIN).ln() / (BLACKBODY_T_MAX / BLACKBODY_T_MIN).ln();
    let f = u.clamp(0.0, 1.0) * (BLACKBODY_LUT_SIZE - 1) as f32;
    let i0 = f.floor() as usize;
    let i1 = (i0 + 1).min(BLACKBODY_LUT_SIZE - 1);
    let w = f - i0 as f32;
    (i0, i1, w)
}

pub fn blackbody_lut_sample(lut: &[[f32; 3]; BLACKBODY_LUT_SIZE], temperature: f32) -> [f32; 3] {
    let (i0, i1, w) = blackbody_lut_position(temperature);
    let a = lut[i0];
    let b = lut[i1];
    [
        a[0] + (b[0] - a[0]) * w,
        a[1] + (b[1] - a[1]) * w,
        a[2] + (b[2] - a[2]) * w,
    ]
}

pub fn blackbody_lut(temperature: f32) -> [f32; 3] {
    blackbody_lut_sample(&BLACKBODY_LUT, temperature)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn approx(a: f32, b: f32, eps: f32) {
        assert!((a - b).abs() <= eps, "expected {b}, got {a}");
    }

    #[test]
    fn photon_sphere_radius() {
        approx(photon_sphere(1.0), 1.5, 1.0e-6);
        approx(photon_sphere(2.5), 3.75, 1.0e-6);
    }

    #[test]
    fn critical_impact_parameter_matches_formula() {
        let expected = 1.5 * 3.0_f32.sqrt();
        approx(critical_impact_parameter(1.0), expected, 1.0e-6);
        approx(critical_impact_parameter(2.0), 2.0 * expected, 1.0e-6);
        assert!(critical_impact_parameter(1.0) > photon_sphere(1.0));
    }

    #[test]
    fn adaptive_step_clamps_and_scales() {
        approx(adaptive_step(0.85, 1.0, 0.045, 0.004, 1.25), 0.004, 1.0e-7);
        approx(adaptive_step(100.0, 1.0, 0.045, 0.004, 1.25), 1.25, 1.0e-7);
        let a = adaptive_step(10.0, 1.0, 0.05, 0.001, 100.0);
        let b = adaptive_step(10.0, 1.0, 0.10, 0.001, 100.0);
        approx(b, 2.0 * a, 1.0e-5);
        assert!(adaptive_step(10.0, 1.0, 0.05, 0.001, 100.0) > 0.0);
    }

    #[test]
    fn disk_crossing_detection() {
        approx(disk_crossing(1.0, -1.0).unwrap(), 0.5, 1.0e-6);
        approx(disk_crossing(-2.0, 1.0).unwrap(), 2.0 / 3.0, 1.0e-6);
        assert!(disk_crossing(1.0, 2.0).is_none());
        assert!(disk_crossing(-1.0, -2.0).is_none());
        assert!(disk_crossing(0.0, 0.0).is_none());
        assert!(disk_crossing(1.0, 1.0).is_none());
        approx(disk_crossing(0.0, 1.0).unwrap(), 0.0, 1.0e-6);
        approx(disk_crossing(0.0, -1.0).unwrap(), 0.0, 1.0e-6);
        approx(disk_crossing(-1.0, 0.0).unwrap(), 1.0, 1.0e-6);
    }

    #[test]
    fn interpolate_hit_is_exact() {
        let prev = [1.0, 0.5, -3.0];
        let curr = [5.0, -0.5, 1.0];
        let hit = interpolate_hit(prev, curr, 0.5);
        assert_eq!(hit, [3.0, 0.0, -1.0]);
        assert_eq!(interpolate_hit(prev, curr, 0.0), prev);
        assert_eq!(interpolate_hit(prev, curr, 1.0), curr);
    }

    #[test]
    fn keplerian_beta_at_isco_and_near_horizon() {
        approx(keplerian_beta(1.0, 3.0), 0.5, 1.0e-6);
        approx(keplerian_beta(1.0, 1.0001), 0.99, 1.0e-6);
        assert!(keplerian_beta(1.0, 0.5) <= 0.99);
        assert!(keplerian_beta(1.0, 10.0) < 0.5);
        assert!(keplerian_beta(1.0, 10.0) >= 0.0);
    }

    #[test]
    fn gravitational_alpha_at_2rs() {
        approx(gravitational_alpha(1.0, 2.0), 0.5_f32.sqrt(), 1.0e-6);
        approx(gravitational_alpha(1.0, 1.0), 0.0, 1.0e-6);
        approx(gravitational_alpha(1.0, 100.0), (0.99_f32).sqrt(), 1.0e-6);
    }

    #[test]
    fn doppler_beaming_approaching_and_receding() {
        let rs = 1.0;
        let r = 3.0;
        let beta = keplerian_beta(rs, r);
        let alpha = gravitational_alpha(rs, r);
        let ray_dir = [0.0, 0.0, 1.0];

        let g_approach = doppler_factor(rs, r, [0.0, 0.0, -beta], ray_dir);
        let g_recede = doppler_factor(rs, r, [0.0, 0.0, beta], ray_dir);
        let g_static = doppler_factor(rs, r, [0.0, 0.0, 0.0], ray_dir);
        assert!(g_approach > 1.0);
        assert!(g_approach > g_static);
        assert!(g_recede < 1.0);
        approx(g_approach / g_recede, (1.0 + beta) / (1.0 - beta), 1.0e-5);
        approx(g_approach * g_recede, alpha * alpha, 1.0e-5);

        // The shader denominator is clamped near 0.05 for extreme beta_vec.
        let g_clamped = doppler_factor(rs, r, [0.0, 0.0, -1.0], ray_dir);
        assert!(g_clamped > 1.0);
        assert!(g_clamped > g_static);
        let expected = alpha * (1.0 - beta * beta).sqrt() / 0.05;
        approx(g_clamped, expected, 1.0e-5);
    }

    #[test]
    fn doppler_factor_finite_near_horizon() {
        let g = doppler_factor(1.0, 1.0001, [0.0, 0.0, -0.99], [0.0, 0.0, 1.0]);
        assert!(g.is_finite());
        assert!(g >= 0.0);
    }

    #[test]
    fn temperature_profile_edge_and_peak() {
        let rs = 1.0;
        let risco = 3.0;
        let t_peak = 6500.0;
        let inner_fade = 0.35;

        let t_edge = disk_temperature(rs, risco, t_peak, risco, inner_fade);
        approx(t_edge, 1.0, 1.0e-5);
        let t_near = disk_temperature(rs, risco, t_peak, risco + 0.01, inner_fade);
        assert!(t_near < 0.1 * t_peak);

        let t_peak_r = disk_temperature(rs, risco, t_peak, 1.36 * risco, inner_fade);
        assert!(t_peak_r > 0.3 * t_peak);

        let mut best_r = risco;
        let mut best_t = 0.0_f32;
        let mut r = risco;
        while r <= 5.0 * risco {
            let t = disk_temperature(rs, risco, t_peak, r, inner_fade);
            if t > best_t {
                best_t = t;
                best_r = r;
            }
            r += 0.005 * risco;
        }
        assert!(
            (best_r / risco - 1.36).abs() < 0.04,
            "peak at {} r_isco",
            best_r / risco
        );

        let t_inner = disk_temperature(rs, risco, t_peak, 2.0 * risco, inner_fade);
        let t_outer = disk_temperature(rs, risco, t_peak, 4.0 * risco, inner_fade);
        assert!(t_inner > t_outer);
        assert!(disk_temperature(rs, risco, t_peak, 100.0, inner_fade) > 1.0);
        assert!(disk_temperature(rs, risco, t_peak, 0.0, inner_fade).is_finite());
    }

    #[test]
    fn bolometric_scaling_is_fourth_power() {
        let t_peak = 6500.0;
        let i0 = bolometric_intensity(t_peak, t_peak);
        approx(i0, 1.0, 1.0e-6);
        let i1 = bolometric_intensity(2.0 * t_peak, t_peak);
        approx(i1 / i0, 16.0, 1.0e-5);
        approx(bolometric_intensity(0.0, t_peak), 0.0, 1.0e-7);
    }

    #[test]
    fn blackbody_lut_sampling_is_finite_and_clamped() {
        let hot = blackbody_lut(50000.0);
        let top = BLACKBODY_LUT[BLACKBODY_LUT_SIZE - 1];
        approx(hot[0], top[0], 1.0e-5);
        let cold = blackbody_lut(10.0);
        let bottom = BLACKBODY_LUT[0];
        approx(cold[0], bottom[0], 1.0e-5);
        let mid = blackbody_lut(6500.0);
        assert!(mid.iter().all(|c| c.is_finite() && *c >= 0.0));
        assert!(mid.iter().any(|c| *c > 0.5));
        for k in 0..BLACKBODY_LUT_SIZE {
            let t = BLACKBODY_T_MIN
                * (BLACKBODY_T_MAX / BLACKBODY_T_MIN)
                    .powf(k as f32 / (BLACKBODY_LUT_SIZE - 1) as f32);
            let (i0, _, _) = blackbody_lut_position(t);
            assert!(i0 < BLACKBODY_LUT_SIZE);
        }
    }

    #[test]
    fn wgsl_common_lut_and_constants_match() {
        let wgsl = include_str!("../shaders/common.wgsl");
        assert!(wgsl.contains("const BLACKBODY_LUT_SIZE: i32 = 64;"));
        assert!(wgsl.contains("const BLACKBODY_T_MIN: f32 = 1000.0;"));
        assert!(wgsl.contains("const BLACKBODY_T_MAX: f32 = 40000.0;"));

        let start = wgsl
            .find("const BLACKBODY_LUT: array")
            .expect("blackbody table declaration missing");
        let rest = &wgsl[start..];
        let open = rest.find('(').expect("table constructor missing");
        let close = rest[open..].find(");").expect("table terminator missing") + open;
        let table = &rest[open + 1..close];

        let mut entries = 0usize;
        for line in table.lines() {
            let l = line.trim();
            if !l.starts_with("vec3<f32>(") {
                continue;
            }
            let inner = l
                .strip_prefix("vec3<f32>(")
                .unwrap()
                .trim_end_matches(',')
                .trim_end_matches(')');
            let vals: Vec<f32> = inner
                .split(',')
                .map(|s| s.trim().parse::<f32>().unwrap())
                .collect();
            assert_eq!(vals.len(), 3, "bad LUT row: {l}");
            let expected = BLACKBODY_LUT[entries];
            for c in 0..3 {
                approx(vals[c], expected[c], 1.0e-4);
            }
            entries += 1;
        }
        assert_eq!(entries, BLACKBODY_LUT_SIZE);
        assert_eq!(entries, 64);
    }
}
