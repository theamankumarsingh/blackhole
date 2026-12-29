// Bindings and shared helpers for the ray-marching shaders.
// Prepended after common.wgsl to compact.wgsl and geodesic.wgsl.

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> preset: BlackHolePreset;

// Binding 2 (dispatch_args) lives only in compact.wgsl. The geodesic pass
// must not bind the indirect args buffer as storage while using it for an
// indirect dispatch. WebGPU forbids that usage overlap in one dispatch.
@group(1) @binding(0) var<storage, read_write> compact_indices: array<u32>;
@group(1) @binding(1) var<storage, read_write> counters: array<atomic<u32>>;
@group(1) @binding(3) var hdr_out: texture_storage_2d<rgba16float, write>;

// Camera basis in frame:
//   cam_right.w = tan(vertical_fov / 2)
//   cam_up.w    = aspect ratio (width / height)
fn camera_ray(pixel: vec2<f32>) -> vec3<f32> {
    let dims = frame.viewport.xy;
    let ndc = (pixel + vec2<f32>(0.5, 0.5)) / dims * 2.0 - vec2<f32>(1.0, 1.0);
    // WebGPU texture rows start at the top, so flip Y for the camera basis.
    let sx = ndc.x * frame.cam_right.w * frame.cam_up.w;
    let sy = -ndc.y * frame.cam_right.w;
    let dir = frame.cam_forward.xyz + frame.cam_right.xyz * sx + frame.cam_up.xyz * sy;
    return normalize(dir);
}

// Kerr hook: a future spin-dependent force can replace acceleration and
// rk4_step while compact.wgsl, geodesic.wgsl and the dispatch pipeline stay
// unchanged. preset.spin_a is already available in the shared uniform block.
fn acceleration(x: vec3<f32>, h2: f32, rs: f32) -> vec3<f32> {
    let r2 = max(dot(x, x), 1.0e-12);
    let inv_r = inverseSqrt(r2);
    let inv_r2 = inv_r * inv_r;
    let inv_r5 = inv_r2 * inv_r2 * inv_r;
    return x * (-1.5 * rs * h2 * inv_r5);
}

struct RayState {
    x: vec3<f32>,
    v: vec3<f32>,
}

// One classical RK4 step of the Cartesian Binet equations:
//   dx/dlambda = v
//   dv/dlambda = -1.5 * r_s * (h^2 / r^5) * x
fn rk4_step(state: RayState, h2: f32, rs: f32, dt: f32) -> RayState {
    let x0 = state.x;
    let v0 = state.v;

    let k1x = v0;
    let k1v = acceleration(x0, h2, rs);

    let k2x = v0 + k1v * (0.5 * dt);
    let k2v = acceleration(x0 + k1x * (0.5 * dt), h2, rs);

    let k3x = v0 + k2v * (0.5 * dt);
    let k3v = acceleration(x0 + k2x * (0.5 * dt), h2, rs);

    let k4x = v0 + k3v * dt;
    let k4v = acceleration(x0 + k3x * dt, h2, rs);

    var next: RayState;
    next.x = x0 + (k1x + 2.0 * k2x + 2.0 * k3x + k4x) * (dt / 6.0);
    next.v = v0 + (k1v + 2.0 * k2v + 2.0 * k3v + k4v) * (dt / 6.0);
    return next;
}

// Adaptive step rule from the numerical spec.
fn adaptive_step(r: f32, rs: f32, k: f32, step_min: f32, step_max: f32) -> f32 {
    return clamp(k * (r - 0.8 * rs), step_min, step_max);
}

// ---------------------------------------------------------------------------
// Shared procedural helpers used by the coarse and fine ray passes.
// ---------------------------------------------------------------------------

// Cheap 3D hash returning three values in [0, 1).
fn hash33(p: vec3<f32>) -> vec3<f32> {
    var p3 = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    p3 = p3 + dot(p3, p3.yxz + vec3<f32>(33.33, 33.33, 33.33));
    return fract((p3.xxy + p3.yxx) * p3.zyx);
}

// Smooth 3D value noise with trilinear smoothstep interpolation.
fn value_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec3<f32>(3.0, 3.0, 3.0) - 2.0 * f);

    let c000 = vec3<f32>(i.x, i.y, i.z);
    let c100 = vec3<f32>(i.x + 1.0, i.y, i.z);
    let c010 = vec3<f32>(i.x, i.y + 1.0, i.z);
    let c110 = vec3<f32>(i.x + 1.0, i.y + 1.0, i.z);
    let c001 = vec3<f32>(i.x, i.y, i.z + 1.0);
    let c101 = vec3<f32>(i.x + 1.0, i.y, i.z + 1.0);
    let c011 = vec3<f32>(i.x, i.y + 1.0, i.z + 1.0);
    let c111 = vec3<f32>(i.x + 1.0, i.y + 1.0, i.z + 1.0);

    let n000 = hash33(c000).x;
    let n100 = hash33(c100).x;
    let n010 = hash33(c010).x;
    let n110 = hash33(c110).x;
    let n001 = hash33(c001).x;
    let n101 = hash33(c101).x;
    let n011 = hash33(c011).x;
    let n111 = hash33(c111).x;

    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    let nxy0 = mix(nx00, nx10, u.y);
    let nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

fn keplerian_beta(rs: f32, r: f32) -> f32 {
    return clamp(sqrt(rs / (2.0 * max(r - rs, 1.0e-4))), 0.0, 0.99);
}

fn gravitational_alpha(rs: f32, r: f32) -> f32 {
    return sqrt(max(1.0 - rs / max(r, 1.0e-4), 0.0));
}

// Cheap piecewise-cubic approximation of the blackbody LUT over the star
// temperature range 2500..12000 K. Matches the 64-entry table to <0.5% while
// avoiding a dynamically indexed constant array inside the star loop (which
// is extremely slow on some drivers).
fn star_color(temp: f32) -> vec3<f32> {
    if (temp < 6500.0) {
        let x = clamp((temp - 2500.0) / 4000.0, 0.0, 1.0);
        let r = 1.0;
        let g = 0.38007303 + x * (0.88030288 + x * (-0.394023 + x * 0.07772833));
        let b = 0.0656427 + x * (0.64952547 + x * (0.62383104 + x * -0.34944403));
        return vec3<f32>(r, g, b);
    }
    let x = clamp((temp - 6500.0) / 5500.0, 0.0, 1.0);
    let r = 0.99991214 + x * (-1.10268676 + x * (1.02425894 + x * -0.3963523));
    let g = 0.94662823 + x * (-0.66180722 + x * (0.54376195 + x * -0.19555179));
    let b = 0.99748087 + x * (0.01842835 + x * (-0.03661149 + x * 0.02132232));
    return vec3<f32>(r, g, b);
}

fn star_cell(p: vec2<f32>, c: vec2<f32>, cells_x: f32, prob: f32, brightness: f32, star_gain: f32, seed: f32) -> vec3<f32> {
    let cx = c.x - floor(c.x / cells_x) * cells_x;
    let h = hash33(vec3<f32>(cx, c.y, seed));
    if (h.x >= prob) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let h2 = hash33(vec3<f32>(cx, c.y, seed + 19.19));
    let jitter = (h2.xy - vec2<f32>(0.5, 0.5)) * vec2<f32>(0.56, 0.56);
    let center = c + vec2<f32>(0.5, 0.5) + jitter;
    let delta = p - center;
    let r2 = dot(delta, delta);
    let falloff = exp(-r2 * 140.0);
    let temp = mix(2500.0, 12000.0, h.y);
    let mag = (0.25 + 0.75 * h.z * h.z * h.z) * brightness * star_gain;
    return star_color(temp) * (falloff * mag);
}

// One layer of procedural point stars on the equirectangular sky grid.
fn star_layer(uv: vec2<f32>, cells_x: f32, cells_y: f32, probability: f32, brightness: f32, seed: f32) -> vec3<f32> {
    let star_gain = clamp(preset.star_density, 0.0, 2.0);
    if (star_gain <= 0.0) {
        return vec3<f32>(0.0, 0.0, 0.0);
    }
    let prob = clamp(probability, 0.0, 1.0);
    let p = vec2<f32>(uv.x * cells_x, uv.y * cells_y);
    let cell = floor(p);
    let f = p - cell;
    // Star jitter is <= 0.28 cells and the Gaussian tail is negligible beyond
    // ~0.26 cells, so only the current cell and an edge neighbor when the
    // sample sits within 0.04 cells of that edge can contribute.
    var acc = star_cell(p, cell, cells_x, prob, brightness, star_gain, seed);
    if (f.x > 0.96) {
        acc = acc + star_cell(p, cell + vec2<f32>(1.0, 0.0), cells_x, prob, brightness, star_gain, seed);
    } else if (f.x < 0.04) {
        acc = acc + star_cell(p, cell - vec2<f32>(1.0, 0.0), cells_x, prob, brightness, star_gain, seed);
    }
    if (f.y > 0.96) {
        acc = acc + star_cell(p, cell + vec2<f32>(0.0, 1.0), cells_x, prob, brightness, star_gain, seed);
    } else if (f.y < 0.04) {
        acc = acc + star_cell(p, cell - vec2<f32>(0.0, 1.0), cells_x, prob, brightness, star_gain, seed);
    }
    return acc;
}

// Procedural sky: two star layers plus a faint tilted band.
fn sky_color(dir: vec3<f32>) -> vec3<f32> {
    let d = normalize(dir);
    let u = atan2(d.z, d.x + 1.0e-8) / TAU + 0.5;
    let v = acos(clamp(d.y, -1.0, 1.0)) / PI;
    let uv = vec2<f32>(u, v);

    let layer_a = star_layer(uv, 140.0, 70.0, 0.30, 1.0, 3.17);
    let layer_b = star_layer(uv, 280.0, 140.0, 0.22, 0.45, 71.3);

    let band_normal = normalize(vec3<f32>(0.42, 0.78, -0.46));
    let lat = dot(d, band_normal);
    let band = exp(-(lat * lat) / 0.055);
    let cloud = value_noise3(d * 3.1 + vec3<f32>(4.2, 1.7, 9.3));
    let fine = value_noise3(d * 8.3 + vec3<f32>(11.1, 23.4, 5.6));
    let mw_shape = band * (0.35 + 0.65 * cloud) * (0.45 + 0.55 * fine);
    let mw_tint = mix(vec3<f32>(0.009, 0.011, 0.018), vec3<f32>(0.016, 0.011, 0.007), cloud);
    let mw = mw_tint * mw_shape;

    let sky = layer_a + layer_b + mw;
    return clamp(sky, vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.5, 1.5, 1.5));
}

// Procedural equatorial disk density, periodic in azimuth.
fn disk_pattern_density(x_hit: vec3<f32>, r_hit: f32) -> f32 {
    let rs = max(preset.rs, 1.0e-4);
    let r_isco = max(preset.r_isco, 0.5 * rs);
    let r_safe = max(r_hit, 1.0e-4);
    let time = frame.params.x;
    let phi = atan2(x_hit.z, x_hit.x + 1.0e-8);
    let omega = sqrt(0.5 * rs / max(r_safe * r_safe * r_safe, 1.0e-6));
    let r_ratio = max(r_safe / r_isco, 1.0e-3);
    let log_r = log(r_ratio);
    let r_coord = r_safe / rs;

    // Sheared layer A: slower pattern, larger features.
    let phase_a = phi - omega * time * 1.0 + 2.6 * log_r;
    let ang_a = vec3<f32>(cos(phase_a), sin(phase_a), 0.0) * 2.4;
    let qa = ang_a + vec3<f32>(0.0, 0.0, r_coord * 1.9);
    let a1 = value_noise3(qa);
    let a2 = value_noise3(qa * 2.07 + vec3<f32>(13.1, 7.3, 4.9));
    let a3 = value_noise3(qa * 4.11 + vec3<f32>(5.7, 19.3, 11.1));
    let na = 0.55 * a1 + 0.30 * a2 + 0.15 * a3;

    // Sheared layer B: faster pattern, finer radial streaks.
    let phase_b = phi - omega * time * 2.35 + 4.9 * log_r;
    let ang_b = vec3<f32>(cos(phase_b), sin(phase_b), 0.0) * 4.1;
    let qb = ang_b + vec3<f32>(0.0, 0.0, r_coord * 3.7 + 7.0);
    let b1 = value_noise3(qb);
    let b2 = value_noise3(qb * 2.11 + vec3<f32>(3.7, 9.1, 15.3));
    let nb = 0.65 * b1 + 0.35 * b2;

    let f_a = smoothstep(0.42, 0.78, na);
    let f_b = smoothstep(0.48, 0.80, nb);
    let filaments = clamp(0.62 * f_a + 0.48 * f_b, 0.0, 1.0);

    let fade_start = max(preset.r_out - 0.8 * rs, r_isco);
    let fade_end = max(preset.r_out, fade_start + 1.0e-3);
    let outer_fade = 1.0 - smoothstep(fade_start, fade_end, r_safe);
    let inner_edge = smoothstep(0.0, max(preset.inner_fade, 0.001), r_safe - r_isco);
    let radial_env = outer_fade * (0.35 + 0.65 * inner_edge);
    let density = filaments * radial_env * clamp(preset.disk_density, 0.0, 2.0);
    return clamp(density, 0.0, 1.0);
}

struct DiskShade {
    emission: vec3<f32>,
    alpha: f32,
}

// Disk emission including opacity. `emission` is radiance * opacity so the
// caller accumulates color += transmittance * emission and then multiplies
// transmittance by (1 - alpha). Density is evaluated once per crossing.
fn disk_shade(x_hit: vec3<f32>, v: vec3<f32>, r_hit: f32) -> DiskShade {
    let rs = max(preset.rs, 1.0e-4);
    let r_safe = max(r_hit, 1.0e-4);
    let ray_dir = normalize(v);
    let xz_len = length(vec2<f32>(x_hit.x, x_hit.z));
    let r_hat = vec3<f32>(x_hit.x / max(xz_len, 1.0e-5), 0.0, x_hit.z / max(xz_len, 1.0e-5));
    let tangent_raw = cross(WORLD_UP, r_hat);
    let tangent_dir = tangent_raw / max(length(tangent_raw), 1.0e-5);
    let beta = keplerian_beta(rs, r_safe);
    let alpha_grav = gravitational_alpha(rs, r_safe);
    let beta_vec = tangent_dir * beta;
    let g = (alpha_grav * sqrt(max(1.0 - beta * beta, 0.0))) / max(1.0 + dot(beta_vec, ray_dir), 0.05);

    let r_ratio = max(preset.r_isco / r_safe, 0.0);
    let profile = pow(r_ratio, 0.75) * pow(max(1.0 - sqrt(r_ratio), 0.0), 0.25);
    let edge = smoothstep(0.0, max(preset.inner_fade, 0.001), r_safe - preset.r_isco);
    let t_emit = max(preset.t_peak * profile * edge, 1.0);
    let t_obs = g * t_emit;
    let rgb = blackbody_linear(t_obs);

    let density = disk_pattern_density(x_hit, r_safe);
    let alpha = clamp(density * 0.85, 0.0, 1.0);
    let t_peak_safe = max(preset.t_peak, 1.0);
    let bol = pow(max(t_emit / t_peak_safe, 0.0), 4.0);
    let doppler = pow(max(g, 1.0e-5), preset.doppler_exp);
    let gain = 3.5;
    let radiance = rgb * (bol * doppler * gain);
    var result: DiskShade;
    result.emission = radiance * alpha;
    result.alpha = alpha;
    return result;
}
