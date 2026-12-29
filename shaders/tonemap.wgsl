// Fullscreen triangle tonemap: combine HDR and bloom, apply exposure and ACES,
// then optionally convert linear to sRGB when the swapchain is not sRGB.

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> preset: BlackHolePreset;
@group(1) @binding(0) var hdr_tex: texture_2d<f32>;
@group(1) @binding(1) var bloom_tex: texture_2d<f32>;
@group(1) @binding(2) var linear_sampler: sampler;

const BLOOM_TARGET: vec2<f32> = vec2<f32>(1920.0, 1080.0);

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0)
    );
    let p = positions[vid];
    return vec4<f32>(p.x, p.y, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let canvas_size = max(frame.extra.xy, vec2<f32>(1.0, 1.0));
    let uv = pos.xy / canvas_size;

    let render_dims = max(frame.viewport.xy, vec2<f32>(1.0, 1.0));
    let target_dims = max(frame.hdr_target.xy, vec2<f32>(1.0, 1.0));
    let scene_aspect = render_dims.x / render_dims.y;
    let canvas_aspect = max(frame.extra.z, 1.0e-4);

    var u = uv.x;
    var v = uv.y;
    if (canvas_aspect < scene_aspect) {
        u = 0.5 + (u - 0.5) * (canvas_aspect / scene_aspect);
    } else {
        v = 0.5 + (v - 0.5) * (scene_aspect / canvas_aspect);
    }
    let scene_uv = vec2<f32>(u, v);

    let px = scene_uv * render_dims - vec2<f32>(0.5, 0.5);
    let cpx = clamp(px, vec2<f32>(0.0, 0.0), render_dims - vec2<f32>(1.0, 1.0));
    let uv_target = (cpx + vec2<f32>(0.5, 0.5)) / target_dims;
    let hdr = textureSampleLevel(hdr_tex, linear_sampler, uv_target, 0.0).rgb;

    let bloom_dims = max(floor(render_dims * 0.5), vec2<f32>(1.0, 1.0));
    let bpx = scene_uv * bloom_dims - vec2<f32>(0.5, 0.5);
    let cbpx = clamp(bpx, vec2<f32>(0.0, 0.0), bloom_dims - vec2<f32>(1.0, 1.0));
    let buv = (cbpx + vec2<f32>(0.5, 0.5)) / BLOOM_TARGET;
    let bloom = textureSampleLevel(bloom_tex, linear_sampler, buv, 0.0).rgb;

    let combined = hdr + bloom * preset.bloom_intensity;
    let exposed = max(combined * preset.exposure, vec3<f32>(0.0, 0.0, 0.0));

    let numerator = exposed * (2.51 * exposed + vec3<f32>(0.03, 0.03, 0.03));
    let denominator = exposed * (2.43 * exposed + vec3<f32>(0.59, 0.59, 0.59)) + vec3<f32>(0.14, 0.14, 0.14);
    var color = clamp(numerator / max(denominator, vec3<f32>(1.0e-5, 1.0e-5, 1.0e-5)), vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));

    if (frame.extra.w < 0.5) {
        let c = max(color, vec3<f32>(0.0, 0.0, 0.0));
        let lo = c * 12.92;
        let hi = 1.055 * pow(c, vec3<f32>(1.0 / 2.4, 1.0 / 2.4, 1.0 / 2.4)) - vec3<f32>(0.055, 0.055, 0.055);
        let t = step(vec3<f32>(0.0031308, 0.0031308, 0.0031308), c);
        color = clamp(mix(lo, hi, t), vec3<f32>(0.0, 0.0, 0.0), vec3<f32>(1.0, 1.0, 1.0));
    }

    return vec4<f32>(color, 1.0);
}
