// Coarse classification pass with active-pixel compaction.
// Rays resolved as captured or escaped write HDR directly. Everything that may
// interact with the disk or the strong-field region is appended to the active
// list. The coarse test is intentionally conservative: false positives are
// harmless, false negatives are not.

@group(1) @binding(2) var<storage, read_write> dispatch_args: DispatchArgs;

@compute @workgroup_size({{WG_X}}, {{WG_Y}})
fn compact_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = vec2<u32>(u32(frame.viewport.x), u32(frame.viewport.y));
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }

    let pixel = vec2<f32>(f32(gid.x), f32(gid.y));
    let dir = camera_ray(pixel);

    var state: RayState;
    state.x = frame.cam_pos.xyz;
    state.v = dir;
    let h_vec = cross(state.x, state.v);
    let h2 = dot(h_vec, h_vec);

    let rs = preset.rs;
    let escape_r = frame.params.w;
    let coarse_k = frame.params.z;
    let max_steps = frame.flags.y;
    let disk_lo = preset.r_isco * 0.97;
    let disk_hi = preset.r_out * 1.03;

    var is_active = false;
    var step_idx = 0u;

    loop {
        if (step_idx >= max_steps) {
            is_active = true;
            break;
        }

        let r_curr = length(state.x);
        let dt = adaptive_step(r_curr, rs, coarse_k, 0.02, 2.5);
        let next_state = rk4_step(state, h2, rs, dt);

        let x_prev = state.x;
        let y_prev = x_prev.y;
        let y_curr = next_state.x.y;
        let r_next = length(next_state.x);

        if (r_next < 1.01 * rs) {
            atomicAdd(&counters[1], 1u);
            textureStore(hdr_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(0.0, 0.0, 0.0, 1.0));
            return;
        }

        if (r_next > escape_r) {
            atomicAdd(&counters[2], 1u);
            let sky = sky_color(normalize(next_state.v));
            textureStore(hdr_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(sky, 1.0));
            return;
        }

        // Near the photon sphere: keep active for strong-field deflection.
        if (r_curr < 2.4 * rs || r_next < 2.4 * rs) {
            is_active = true;
            break;
        }

        // Equatorial plane crossing inside the disk radial band.
        if (y_prev * y_curr <= 0.0 && y_prev != y_curr) {
            let t = -y_prev / (y_curr - y_prev);
            let x_hit = mix(x_prev, next_state.x, t);
            let r_hit = length(x_hit);
            if (r_hit >= disk_lo && r_hit <= disk_hi) {
                is_active = true;
                break;
            }
        }

        // Segment close to the plane while radially over the disk band.
        let speed = length(state.v);
        let margin = max(0.3 * rs, 0.5 * speed * dt);
        let near_plane = (abs(y_prev) < margin) || (abs(y_curr) < margin);
        if (near_plane) {
            let r_prev_plane = length(vec2<f32>(x_prev.x, x_prev.z));
            let r_curr_plane = length(vec2<f32>(next_state.x.x, next_state.x.z));
            let in_band_prev = (r_prev_plane >= disk_lo && r_prev_plane <= disk_hi);
            let in_band_curr = (r_curr_plane >= disk_lo && r_curr_plane <= disk_hi);
            if (in_band_prev || in_band_curr) {
                is_active = true;
                break;
            }
        }

        state = next_state;
        step_idx = step_idx + 1u;
    }

    if (is_active) {
        let slot = atomicAdd(&counters[0], 1u);
        compact_indices[slot] = gid.y * dims.x + gid.x;
    }
}

@compute @workgroup_size(1)
fn finalize_main() {
    let active_count = atomicLoad(&counters[0]);
    let area = max(frame.flags.w, 1u);
    dispatch_args.x = max(1u, (active_count + area - 1u) / area);
    dispatch_args.y = 1u;
    dispatch_args.z = 1u;
    dispatch_args.pad = 0u;
}
