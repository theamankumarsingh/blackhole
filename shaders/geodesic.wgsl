// Fine geodesic integration pass. Runs over the compacted active-pixel list
// when compaction is enabled, otherwise over the full 2D viewport.

// Adaptive fine step: keep the original high-accuracy k in the strong field
// near the photon sphere, and coarsen the step on the long approach/escape
// legs where the spacetime is nearly flat.
fn fine_step(r: f32, rs: f32) -> f32 {
    let blend = smoothstep(2.0 * rs, 6.0 * rs, r);
    let k = mix(0.045, 0.16, blend);
    return clamp(k * (r - 0.8 * rs), 0.004, 3.0);
}

@compute @workgroup_size({{WG_X}}, {{WG_Y}})
fn geodesic_main(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32
) {
    let dims_u = vec2<u32>(u32(frame.viewport.x), u32(frame.viewport.y));
    let dims = vec2<f32>(f32(dims_u.x), f32(dims_u.y));
    var px: u32;
    var py: u32;
    var pixel: vec2<f32>;

    if (frame.flags.x == 1u) {
        let linear = wid.x * frame.flags.w + lid;
        let active_count = atomicLoad(&counters[0]);
        if (linear >= active_count) {
            return;
        }
        let pixel_index = compact_indices[linear];
        px = pixel_index % dims_u.x;
        py = pixel_index / dims_u.x;
        if (px >= dims_u.x || py >= dims_u.y) {
            return;
        }
        pixel = clamp(vec2<f32>(f32(px), f32(py)), vec2<f32>(0.0, 0.0), dims - vec2<f32>(1.0, 1.0));
    } else {
        if (gid.x >= dims_u.x || gid.y >= dims_u.y) {
            return;
        }
        px = gid.x;
        py = gid.y;
        pixel = vec2<f32>(f32(px), f32(py));
    }

    let dir = camera_ray(pixel);
    var state: RayState;
    state.x = frame.cam_pos.xyz;
    state.v = dir;
    let h_vec = cross(state.x, state.v);
    let h2 = dot(h_vec, h_vec);

    let rs = preset.rs;
    let escape_r = frame.params.w;
    let max_steps = frame.flags.z;

    var color = vec3<f32>(0.0, 0.0, 0.0);
    var transmittance = 1.0;
    var step_idx = 0u;
    var r_curr = length(state.x);

    loop {
        if (step_idx >= max_steps) {
            // Loop exhausted without capture, escape, or opaque disk hit.
            // Deliberately add no sky term so unresolved rays stay dark.
            break;
        }

        let dt = fine_step(r_curr, rs);
        let next_state = rk4_step(state, h2, rs, dt);

        let y_prev = state.x.y;
        let y_curr = next_state.x.y;
        if (y_prev * y_curr <= 0.0 && y_prev != y_curr) {
            let t = -y_prev / (y_curr - y_prev);
            let x_hit = mix(state.x, next_state.x, t);
            let r_hit = length(x_hit);
            if (r_hit >= preset.r_isco && r_hit <= preset.r_out) {
                let ray_dir = normalize(next_state.v);
                let shade = disk_shade(x_hit, ray_dir, r_hit);
                color = color + transmittance * shade.emission;
                transmittance = transmittance * (1.0 - shade.alpha);
                if (1.0 - transmittance > 0.985) {
                    break;
                }
            }
        }

        let r_next = length(next_state.x);
        if (r_next < 1.01 * rs) {
            // Captured: leave accumulated disk color, add no sky.
            break;
        }
        if (r_next > escape_r) {
            let sky = sky_color(normalize(next_state.v));
            color = color + transmittance * sky;
            break;
        }

        state = next_state;
        r_curr = r_next;
        step_idx = step_idx + 1u;
    }

    textureStore(hdr_out, vec2<i32>(i32(px), i32(py)), vec4<f32>(color, 1.0));
}
