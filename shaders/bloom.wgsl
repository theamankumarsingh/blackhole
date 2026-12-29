// Separable Gaussian bloom: horizontal and vertical compute passes over a
// half-resolution target. Workgroup tiles share a halo of RADIUS texels.

@group(0) @binding(0) var<uniform> frame: FrameUniforms;
@group(0) @binding(1) var<uniform> preset: BlackHolePreset;
@group(1) @binding(0) var src_tex: texture_2d<f32>;
@group(1) @binding(1) var dst_tex: texture_storage_2d<rgba16float, write>;

const BW: u32 = 8u;
const BH: u32 = 8u;
const RADIUS: i32 = 6;
const RADIUS_U: u32 = 6u;
const SIGMA: f32 = 3.0;
const H_SW: u32 = BW + 2u * RADIUS_U;
const SH: u32 = 8u;
const V_SW: u32 = BW;
const V_SH: u32 = BH + 2u * RADIUS_U;
const TILE_LEN: u32 = 160u;

var<workgroup> tile: array<vec4<f32>, TILE_LEN>;

@compute @workgroup_size(8, 8)
fn bloom_horizontal(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let scene_dims = vec2<u32>(u32(frame.viewport.x), u32(frame.viewport.y));
    let rw = max(scene_dims.x, 1u);
    let rh = max(scene_dims.y, 1u);
    let bw = max(1u, (rw + 1u) / 2u);
    let bh = max(1u, (rh + 1u) / 2u);
    let origin_x = wid.x * BW;
    let origin_y = wid.y * BH;
    let max_x = i32(rw) - 1;
    let max_y = i32(rh) - 1;
    let max_bx = i32(bw) - 1;
    let max_by = i32(bh) - 1;
    let threshold = preset.bloom_threshold;

    let t = lid.y * BW + lid.x;
    for (var i = t; i < TILE_LEN; i += 64u) {
        let tx = i % H_SW;
        let ty = i / H_SW;
        let hx = i32(origin_x) + i32(tx) - RADIUS;
        let hy = i32(origin_y) + i32(ty);
        let cx = clamp(hx, 0, max_bx);
        let cy = clamp(hy, 0, max_by);
        let fx0 = clamp(2 * cx, 0, max_x);
        let fy0 = clamp(2 * cy, 0, max_y);
        let fx1 = clamp(2 * cx + 1, 0, max_x);
        let fy1 = clamp(2 * cy + 1, 0, max_y);

        let c00 = textureLoad(src_tex, vec2<i32>(fx0, fy0), 0).rgb;
        let c10 = textureLoad(src_tex, vec2<i32>(fx1, fy0), 0).rgb;
        let c01 = textureLoad(src_tex, vec2<i32>(fx0, fy1), 0).rgb;
        let c11 = textureLoad(src_tex, vec2<i32>(fx1, fy1), 0).rgb;
        var c = (c00 + c10 + c01 + c11) * 0.25;

        if (threshold > 0.0) {
            let cpos = max(c, vec3<f32>(0.0, 0.0, 0.0));
            let luma = dot(cpos, vec3<f32>(0.2126, 0.7152, 0.0722));
            let k = max(luma - threshold, 0.0) / max(luma, 1.0e-4);
            c = cpos * k;
        }
        tile[ty * H_SW + tx] = vec4<f32>(c, 1.0);
    }

    workgroupBarrier();

    let out_x = gid.x;
    let out_y = gid.y;
    if (out_x < bw && out_y < bh) {
        var sum = vec3<f32>(0.0, 0.0, 0.0);
        var wsum = 0.0;
        let row_base = lid.y * H_SW;
        for (var k: i32 = -RADIUS; k <= RADIUS; k = k + 1) {
            let kf = f32(k);
            let w = exp(-0.5 * (kf / SIGMA) * (kf / SIGMA));
            let sx = i32(lid.x) + RADIUS + k;
            sum = sum + tile[row_base + u32(sx)].rgb * w;
            wsum = wsum + w;
        }
        let blurred = sum / max(wsum, 1.0e-4);
        textureStore(dst_tex, vec2<i32>(i32(out_x), i32(out_y)), vec4<f32>(blurred, 1.0));
    }
}

@compute @workgroup_size(8, 8)
fn bloom_vertical(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let scene_dims = vec2<u32>(u32(frame.viewport.x), u32(frame.viewport.y));
    let rw = max(scene_dims.x, 1u);
    let rh = max(scene_dims.y, 1u);
    let bw = max(1u, (rw + 1u) / 2u);
    let bh = max(1u, (rh + 1u) / 2u);
    let origin_x = wid.x * BW;
    let origin_y = wid.y * BH;
    let max_bx = i32(bw) - 1;
    let max_by = i32(bh) - 1;

    let t = lid.y * BW + lid.x;
    for (var i = t; i < TILE_LEN; i += 64u) {
        let tx = i % V_SW;
        let ty = i / V_SW;
        let hx = i32(origin_x) + i32(tx);
        let hy = i32(origin_y) + i32(ty) - RADIUS;
        let cx = clamp(hx, 0, max_bx);
        let cy = clamp(hy, 0, max_by);
        let c = textureLoad(src_tex, vec2<i32>(cx, cy), 0);
        tile[ty * V_SW + tx] = c;
    }

    workgroupBarrier();

    let out_x = gid.x;
    let out_y = gid.y;
    if (out_x < bw && out_y < bh) {
        var sum = vec3<f32>(0.0, 0.0, 0.0);
        var wsum = 0.0;
        for (var k: i32 = -RADIUS; k <= RADIUS; k = k + 1) {
            let kf = f32(k);
            let w = exp(-0.5 * (kf / SIGMA) * (kf / SIGMA));
            let sy = i32(lid.y) + RADIUS + k;
            sum = sum + tile[u32(sy) * V_SW + lid.x].rgb * w;
            wsum = wsum + w;
        }
        let blurred = sum / max(wsum, 1.0e-4);
        textureStore(dst_tex, vec2<i32>(i32(out_x), i32(out_y)), vec4<f32>(blurred, 1.0));
    }
}
