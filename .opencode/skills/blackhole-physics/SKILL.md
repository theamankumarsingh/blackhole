---
name: blackhole-physics
description: Use when modifying the black hole simulation's physics, geodesic integration, accretion disk shading, blackbody color, procedural texture/starfield, or rendering math in Rust/WGSL. Covers Schwarzschild Binet equations, RK4, adaptive stepping, Doppler/gravitational factors, disk temperature/pattern, sky, bloom, and ACES tonemap.
---

# Black Hole Physics Skill

Read first:
- `AGENTS.md` §8 (all equations and constants)
- `docs/agents/PHYSICS.md` (detailed math writeup)
- `src/physics.rs` (host reference formulas + parity tests)
- `shaders/common.wgsl`, `shaders/ray_common.wgsl`, `shaders/compact.wgsl`, `shaders/geodesic.wgsl`, `shaders/bloom.wgsl`, `shaders/tonemap.wgsl`

## Core contracts

- Units `G = c = 1`, lengths in `r_s`; Schwarzschild only. `spin_a` is reserved
  and forced to 0 by `BlackHolePreset::sanitize()`.
- Geodesic state `(x, v)`, `h2 = |cross(x, v)|²` computed once at ray start.
  Equations:
  `dx/dλ = v`,
  `dv/dλ = -1.5 * rs * h2 / r^5 * x`.
- RK4 in `ray_common.wgsl::rk4_step`; adaptive step
  `clamp(k*(r - 0.8*rs), step_min, step_max)`.
  - Coarse pass: `k = frame.params.z` (= `COARSE_STEP_K = 0.11`), range
    `[0.02, 2.5]`, max `frame.flags.y = 96`.
  - Fine pass: `k = mix(0.045, 0.16, smoothstep(2*rs, 6*rs, r))`, range
    `[0.004, 3.0]`, max `frame.flags.z = 256` (strong-field k stays 0.045).
- Absorption `r_next < 1.01*rs`; escape `r_next > escape_r` where
  `escape_r = max(cam_dist*1.6, r_out*2.5, 12*rs)`. Photon sphere `1.5*rs`;
  critical impact parameter `1.5*sqrt(3)*rs`.
- Disk crossing condition exactly `y_prev*y_curr <= 0 && y_prev != y_curr`,
  `t = -y_prev/(y_curr-y_prev)`, `x_hit = mix(prev, curr, t)`. Coarse uses
  expanded band `[0.97*r_isco, 1.03*r_out]` plus near-plane margin
  curvature-bounded `margin = max(0.02*rs, 2.0*accel*dt^2)` with
  `r_min = max(min(r_curr,r_next) - 0.5*|v|*dt, 2.4*rs)`,
  `accel = 1.5*rs*h2/r_min^5`; fine uses exact `[r_isco, r_out]`.
- Disk factors:
  - `beta = clamp(sqrt(rs/(2*max(r-rs,1e-4))), 0, .99)` (0.5 at ISCO r=3rs,
    rs=1)
  - `alpha = sqrt(max(1 - rs/max(r,1e-4), 0))`
  - `g = alpha*sqrt(max(1-beta²,0)) / max(1 + dot(beta_vec, ray_dir), 0.05)`
  - intensity scaling `pow(max(g,1e-5), preset.doppler_exp)`; default p=4
    bolometric, p=3 specific intensity.
  - `T_emit = max(t_peak * r_ratio^.75 * max(1-sqrt(r_ratio),0)^.25 *
    smoothstep(0, max(inner_fade,.001), r - r_isco), 1.0)`;
    `r_ratio = max(r_isco/r, 0)`; `T_obs = g * T_emit`.
  - `bol = pow(max(t_emit/max(t_peak,1),0), 4)`;
    `radiance = blackbody(T_obs) * (bol * doppler * 3.5)`;
    `alpha_disk = clamp(density * .85, 0, 1)`;
    `emission = radiance * alpha_disk`.
  - Geodesic composites `color += transmittance*emission`,
    `transmittance *= (1-alpha)`; stop if `1-transmittance > .985`.
- Blackbody LUT: 64 entries, log-spaced 1000–40000 K, mirrored exactly in
  `src/physics.rs::BLACKBODY_LUT` and `shaders/common.wgsl`; parity test enforces
  values and constants (`64`, `1000.0`, `40000.0`). Sampling:
  `u=ln(clamp(T,1000,40000)/1000)/ln(40)`, `f=clamp(u,0,1)*63`, linear mix.
- Disk procedural pattern and sky starfield/Milky Way constants are in
  `shaders/ray_common.wgsl`; exact layer frequencies/seeds/thresholds documented
  in `docs/agents/PHYSICS.md`. They are deterministic/procedural, no assets.
- Star colors use `star_color(temp)`, a piecewise-cubic fit of the blackbody LUT
  over 2500–12000 K (split at 6500 K, error <0.5%) instead of `blackbody_linear`
  inside the star loop; dynamically indexing the const LUT in that loop is
  pathologically slow on some drivers. Star layers evaluate only the current
  cell plus edge neighbors when the sample is within 0.04 cell of a boundary.
  Disk shading still uses the exact `blackbody_linear` LUT.
- Bloom: 8×8 workgroup, tile 20×8, RADIUS=6 (13 taps), SIGMA=3.0, horizontal
  downsample 2×2 + threshold, vertical no downsample; normalize by sum of
  Gaussian weights. Preallocated 1920×1080 targets; active region half of tier.
- Tonemap: aspect-cover UV, sample active region top-left of 4K HDR and
  1080p bloom targets, combine `hdr + bloom*bloom_intensity`, exposure, ACES
  `(x*(2.51x+.03))/(x*(2.43x+.59)+.14)` clamp [0,1], manual sRGB only when
  `frame.extra.w < 0.5` (non-sRGB swapchain).

## Procedure for changes

1. Identify whether the equation has a Rust reference counterpart in
   `src/physics.rs`; update both Rust and WGSL (and tests).
2. Preserve exact numeric constants unless intentionally changing behavior; if
   behavior/spec changes, update `README.md`, `AGENTS.md`, and
   `docs/agents/PHYSICS.md`.
3. Keep uniform field contracts intact: `FrameUniforms` 144 B (`target` in Rust
   vs `hdr_target` in WGSL), `BlackHolePreset` 64 B, `DispatchArgs` 16 B.
4. Never change `spin_a` behavior to pretend Kerr exists.
5. Run `cargo test --lib` (Naga validates shaders + LUT parity + physics tests).
6. If GPU reachable, run `cargo test --test native_render -- --nocapture`
   (requires `/tmp/opencode` for PPM output; skips cleanly without Vulkan).

## Pitfalls

- Coarse pass must be conservative: false positives harmless, false negatives
  are bugs. Do not shrink coarse band/near-plane margins without checking
  counter conservation (`c0+c1+c2 == width*height`) and image coverage; verify
  direct-vs-compact image parity across camera poses when changing the margin.
- Fine loop exhaustion adds no sky; unresolved rays remain dark (disk color
  accumulated before break is retained).
- `disk_temperature` in Rust ignores its `rs` parameter intentionally; keep
  signature parity.
- Do not tighten or reorder termination checks carelessly: coarse checks
  horizon/escape before strong-field/disk; fine checks disk crossing before
  horizon/escape.
- `frame.params.z` is coarse k (0.11); fine k blends 0.045 → 0.16 via
  `fine_step` (new max step 3.0). Native test duplicates frame flag max steps
  (96/256) but not the k values.
