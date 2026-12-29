// Shared definitions for every blackhole shader module.
// This file has no resource bindings and no entry points. It is prepended to
// each WGSL module by the Rust shader builder.

const PI: f32 = 3.141592653589793;
const TAU: f32 = 6.283185307179586;
const HALF_PI: f32 = 1.5707963267948966;

const BLACKBODY_LUT_SIZE: i32 = 64;
const BLACKBODY_T_MIN: f32 = 1000.0;
const BLACKBODY_T_MAX: f32 = 40000.0;

const WORLD_UP: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);
const DISK_NORMAL: vec3<f32> = vec3<f32>(0.0, 1.0, 0.0);

// Mirrors src/layout.rs FrameUniforms. Size: 144 bytes.
struct FrameUniforms {
    cam_pos: vec4<f32>,
    cam_right: vec4<f32>,
    cam_up: vec4<f32>,
    cam_forward: vec4<f32>,
    viewport: vec4<f32>,
    hdr_target: vec4<f32>,
    params: vec4<f32>,
    flags: vec4<u32>,
    extra: vec4<f32>,
}

// Mirrors src/preset.rs BlackHolePreset. Size: 64 bytes.
struct BlackHolePreset {
    rs: f32,
    r_isco: f32,
    r_out: f32,
    disk_thickness: f32,
    t_peak: f32,
    doppler_exp: f32,
    bloom_intensity: f32,
    bloom_threshold: f32,
    exposure: f32,
    spin_a: f32,
    disk_density: f32,
    inner_fade: f32,
    camera_distance: f32,
    star_density: f32,
    pad0: f32,
    pad1: f32,
}

// Mirrors src/layout.rs DispatchArgs. Size: 16 bytes.
struct DispatchArgs {
    x: u32,
    y: u32,
    z: u32,
    pad: u32,
}

// Linear sRGB chromaticity of a Planck blackbody, normalized so the brightest
// linear channel is 1. Temperatures are log-spaced from 1000 K to 40000 K.
// Generated from CIE 1931 2-degree color matching functions and a 5 nm
// spectral integration of Planck's law, then converted to linear sRGB (D65).
const BLACKBODY_LUT: array<vec3<f32>, 64> = array<vec3<f32>, 64>(
    vec3<f32>(1.0000, 0.0286, 0.0000),
    vec3<f32>(1.0000, 0.0415, 0.0000),
    vec3<f32>(1.0000, 0.0557, 0.0000),
    vec3<f32>(1.0000, 0.0712, 0.0000),
    vec3<f32>(1.0000, 0.0881, 0.0000),
    vec3<f32>(1.0000, 0.1063, 0.0000),
    vec3<f32>(1.0000, 0.1259, 0.0000),
    vec3<f32>(1.0000, 0.1468, 0.0000),
    vec3<f32>(1.0000, 0.1690, 0.0000),
    vec3<f32>(1.0000, 0.1925, 0.0000),
    vec3<f32>(1.0000, 0.2173, 0.0000),
    vec3<f32>(1.0000, 0.2434, 0.0000),
    vec3<f32>(1.0000, 0.2708, 0.0094),
    vec3<f32>(1.0000, 0.2993, 0.0215),
    vec3<f32>(1.0000, 0.3290, 0.0364),
    vec3<f32>(1.0000, 0.3598, 0.0543),
    vec3<f32>(1.0000, 0.3915, 0.0756),
    vec3<f32>(1.0000, 0.4243, 0.1006),
    vec3<f32>(1.0000, 0.4578, 0.1296),
    vec3<f32>(1.0000, 0.4922, 0.1628),
    vec3<f32>(1.0000, 0.5271, 0.2004),
    vec3<f32>(1.0000, 0.5626, 0.2426),
    vec3<f32>(1.0000, 0.5984, 0.2895),
    vec3<f32>(1.0000, 0.6345, 0.3412),
    vec3<f32>(1.0000, 0.6707, 0.3977),
    vec3<f32>(1.0000, 0.7068, 0.4588),
    vec3<f32>(1.0000, 0.7427, 0.5244),
    vec3<f32>(1.0000, 0.7782, 0.5944),
    vec3<f32>(1.0000, 0.8133, 0.6683),
    vec3<f32>(1.0000, 0.8476, 0.7458),
    vec3<f32>(1.0000, 0.8811, 0.8265),
    vec3<f32>(1.0000, 0.9137, 0.9099),
    vec3<f32>(1.0000, 0.9453, 0.9955),
    vec3<f32>(0.9236, 0.9012, 1.0000),
    vec3<f32>(0.8540, 0.8582, 1.0000),
    vec3<f32>(0.7938, 0.8199, 1.0000),
    vec3<f32>(0.7415, 0.7857, 1.0000),
    vec3<f32>(0.6959, 0.7550, 1.0000),
    vec3<f32>(0.6561, 0.7275, 1.0000),
    vec3<f32>(0.6211, 0.7027, 1.0000),
    vec3<f32>(0.5902, 0.6804, 1.0000),
    vec3<f32>(0.5629, 0.6602, 1.0000),
    vec3<f32>(0.5388, 0.6420, 1.0000),
    vec3<f32>(0.5173, 0.6255, 1.0000),
    vec3<f32>(0.4981, 0.6106, 1.0000),
    vec3<f32>(0.4810, 0.5970, 1.0000),
    vec3<f32>(0.4656, 0.5846, 1.0000),
    vec3<f32>(0.4518, 0.5733, 1.0000),
    vec3<f32>(0.4394, 0.5631, 1.0000),
    vec3<f32>(0.4282, 0.5537, 1.0000),
    vec3<f32>(0.4180, 0.5451, 1.0000),
    vec3<f32>(0.4088, 0.5372, 1.0000),
    vec3<f32>(0.4005, 0.5300, 1.0000),
    vec3<f32>(0.3929, 0.5234, 1.0000),
    vec3<f32>(0.3859, 0.5173, 1.0000),
    vec3<f32>(0.3796, 0.5117, 1.0000),
    vec3<f32>(0.3738, 0.5066, 1.0000),
    vec3<f32>(0.3685, 0.5018, 1.0000),
    vec3<f32>(0.3637, 0.4975, 1.0000),
    vec3<f32>(0.3592, 0.4934, 1.0000),
    vec3<f32>(0.3551, 0.4897, 1.0000),
    vec3<f32>(0.3513, 0.4862, 1.0000),
    vec3<f32>(0.3478, 0.4830, 1.0000),
    vec3<f32>(0.3445, 0.4800, 1.0000),
);

fn blackbody_linear(temperature: f32) -> vec3<f32> {
    let t = clamp(temperature, BLACKBODY_T_MIN, BLACKBODY_T_MAX);
    let u = log(t / BLACKBODY_T_MIN) / log(BLACKBODY_T_MAX / BLACKBODY_T_MIN);
    let f = clamp(u, 0.0, 1.0) * f32(BLACKBODY_LUT_SIZE - 1);
    let i0 = i32(floor(f));
    let i1 = min(i0 + 1, BLACKBODY_LUT_SIZE - 1);
    let w = f - f32(i0);
    return mix(BLACKBODY_LUT[i0], BLACKBODY_LUT[i1], w);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}
