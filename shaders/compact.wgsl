// Coarse classification pass with active-pixel compaction.
// Rays resolved as captured or escaped write HDR directly. Everything that may
// interact with the disk or the strong-field region is appended to the active
// list. The coarse test is intentionally conservative: false positives are
// harmless, false negatives are not.
//
// Global atomic traffic is aggregated per workgroup: each workgroup reserves a
// single contiguous range in the active index list and adds its local counter
// totals once, avoiding millions of contended device-wide atomics per frame.

@group(1) @binding(2) var<storage, read_write> dispatch_args: DispatchArgs;

var<workgroup> local_active: atomic<u32>;
var<workgroup> local_absorbed: atomic<u32>;
var<workgroup> local_escaped: atomic<u32>;
var<workgroup> base_active: u32;

@compute @workgroup_size({{WG_X}}, {{WG_Y}})
fn compact_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32
) {
    if (lid == 0u) {
        atomicStore(&local_active, 0u);
        atomicStore(&local_absorbed, 0u);
        atomicStore(&local_escaped, 0u);
        base_active = 0u;
    }
    workgroupBarrier();

    let dims = vec2<u32>(u32(frame.viewport.x), u32(frame.viewport.y));
    let in_bounds = gid.x < dims.x && gid.y < dims.y;

    // 0 = tail/out of bounds, 1 = active, 2 = absorbed, 3 = escaped.
    var kind = 0u;
    var index_slot = 0u;

    if (in_bounds) {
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

        var step_idx = 0u;
        var r_curr = length(state.x);

        loop {
            if (step_idx >= max_steps) {
                kind = 1u;
                break;
            }

            let dt = adaptive_step(r_curr, rs, coarse_k, 0.02, 2.5);
            let next_state = rk4_step(state, h2, rs, dt);

            let x_prev = state.x;
            let y_prev = x_prev.y;
            let y_curr = next_state.x.y;
            let r_next = length(next_state.x);

            if (r_next < 1.01 * rs) {
                kind = 2u;
                textureStore(hdr_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(0.0, 0.0, 0.0, 1.0));
                break;
            }

            if (r_next > escape_r) {
                kind = 3u;
                let sky = sky_color(normalize(next_state.v));
                textureStore(hdr_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(sky, 1.0));
                break;
            }

            // Near the photon sphere: keep active for strong-field deflection.
            if (r_curr < 2.4 * rs || r_next < 2.4 * rs) {
                kind = 1u;
                break;
            }

            // Equatorial plane crossing inside the disk radial band.
            if (y_prev * y_curr <= 0.0 && y_prev != y_curr) {
                let t = -y_prev / (y_curr - y_prev);
                let x_hit = mix(x_prev, next_state.x, t);
                let r_hit = length(x_hit);
                if (r_hit >= disk_lo && r_hit <= disk_hi) {
                    kind = 1u;
                    break;
                }
            }

            // Segment close to the plane while radially over the disk band.
            // A curved path can cross the plane while both endpoints share a
            // sign only by bowing at most ~|a|*dt^2/2. Bound that deflection
            // from the local acceleration instead of the whole step length;
            // far from the hole this margin is tiny, avoiding false-positive
            // active rays while staying conservative.
            let speed = length(state.v);
            let r_min = max(min(r_curr, r_next) - 0.5 * speed * dt, 2.4 * rs);
            let r_min2 = r_min * r_min;
            let accel = 1.5 * rs * h2 / max(r_min2 * r_min2 * r_min, 1.0e-12);
            let margin = max(0.02 * rs, 2.0 * accel * dt * dt);
            let near_plane = (abs(y_prev) < margin) || (abs(y_curr) < margin);
            if (near_plane) {
                let r_prev_plane = length(vec2<f32>(x_prev.x, x_prev.z));
                let r_curr_plane = length(vec2<f32>(next_state.x.x, next_state.x.z));
                let in_band_prev = (r_prev_plane >= disk_lo && r_prev_plane <= disk_hi);
                let in_band_curr = (r_curr_plane >= disk_lo && r_curr_plane <= disk_hi);
                if (in_band_prev || in_band_curr) {
                    kind = 1u;
                    break;
                }
            }

            state = next_state;
            r_curr = r_next;
            step_idx = step_idx + 1u;
        }
    }

    if (kind == 1u) {
        index_slot = atomicAdd(&local_active, 1u);
    } else if (kind == 2u) {
        atomicAdd(&local_absorbed, 1u);
    } else if (kind == 3u) {
        atomicAdd(&local_escaped, 1u);
    }

    workgroupBarrier();

    if (lid == 0u) {
        let active_count = atomicLoad(&local_active);
        let absorbed_count = atomicLoad(&local_absorbed);
        let escaped_count = atomicLoad(&local_escaped);
        if (active_count > 0u) {
            base_active = atomicAdd(&counters[0], active_count);
        }
        if (absorbed_count > 0u) {
            atomicAdd(&counters[1], absorbed_count);
        }
        if (escaped_count > 0u) {
            atomicAdd(&counters[2], escaped_count);
        }
    }

    workgroupBarrier();

    if (kind == 1u) {
        compact_indices[base_active + index_slot] = gid.y * dims.x + gid.x;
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
