# blackhole

A browser-only relativistic black hole simulator built with Rust, WebAssembly, `wgpu` (WebGPU), and WGSL. It ray-marches Schwarzschild null geodesics on the GPU, renders a thin Keplerian accretion disk with Doppler beaming and gravitational redshift, and applies HDR bloom and ACES tone mapping. The static site is designed for GitHub Pages.

## Quick start

Requirements:

- Rust stable with the `wasm32-unknown-unknown` target
- Trunk (`cargo install trunk --locked`)
- A browser with WebGPU enabled

Run locally:

```sh
rustup target add wasm32-unknown-unknown
trunk serve
```

Build a static bundle in `dist/` with relative asset paths:

```sh
trunk build --release --public-url ./
```

Run the host test suite:

```sh
cargo test
```

The native offscreen pipeline test uses Vulkan when an adapter is available and skips cleanly when none exists.

## Controls

- Drag with a mouse or one finger to orbit the camera.
- Scroll or pinch with two fingers to zoom.
- Use the footer: left side toggles telemetry; right side toggles Adaptive/Manual Performance. Adaptive walks the MP/s-sorted tier list automatically; Manual exposes the tier selector. The top-right link opens the GitHub repository.
- The simulation starts at `144p @ 30` with Adaptive Performance enabled and continuously adapts through the tier list with frame-time hysteresis.

## Physics

Units use `G = c = 1` and `r_s = 2M`.

- Null geodesics integrate the Cartesian Binet equations with RK4:
  `dx/dlambda = v` and `dv/dlambda = -1.5 * r_s * (h^2 / r^5) * x`, where `h = length(cross(x, v))`.
- Adaptive step size is `clamp(k * (r - 0.8 * r_s), step_min, step_max)`.
- Rays stop at `r < 1.01 * r_s` (absorbed) or `r > r_escape` (sky).
- The photon sphere sits at `1.5 * r_s` and the critical impact parameter is `(3 * sqrt(3) / 2) * r_s`.
- The thin disk spans `r_isco = 3 * r_s` to `r_out`. Equatorial crossings use the
  `y_prev * y_curr <= 0` test with linear interpolation `x_hit = mix(x_prev, x_curr, t)`.
- Orbital speed is `beta = clamp(sqrt(r_s / (2 * (r - r_s))), 0, 0.99)`, which is `0.5c` at the ISCO.
- Gravitational redshift is `alpha = sqrt(max(1 - r_s / r, 0))`.
- With `ray_dir = normalize(v)` pointing from the camera toward the disk, the combined
  redshift factor is `g = alpha * sqrt(1 - beta^2) / (1 + dot(beta_vec, ray_dir))`.
- Observed intensity scales as `pow(g, p) * I_emit`. The default `p = 4.0` is bolometric
  intensity. `p = 3.0` gives specific intensity at fixed frequency.
- Disk temperature follows `T_emit(r) = T_peak * (r_isco / r)^0.75 * (1 - sqrt(r_isco / r))^0.25`
  with a smooth inner edge. Observed temperature is `T_obs = g * T_emit` and maps to linear
  RGB through an embedded 64-entry Planck blackbody LUT.
- The disk pattern uses Keplerian shear and layered procedural noise periodic in azimuth.
- Escaped rays sample a procedural equirectangular starfield.
- Linear HDR output is written to an `Rgba16Float` target, blurred with separable Gaussian
  bloom using workgroup shared memory, and tone mapped with ACES.

`BlackHolePreset` in `src/preset.rs` is a `#[repr(C)]` `bytemuck` struct that maps directly
to the WGSL `BlackHolePreset` uniform. Switching physical presets only requires writing new
uniform data. `spin_a` is reserved for a future Kerr implementation. The current build
integrates Schwarzschild geodesics only.

## Runtime architecture

- `shaders/common.wgsl`: shared structs, constants, blackbody LUT, and helpers.
- `shaders/ray_common.wgsl`: ray bindings, camera ray generation, RK4 stepping, sky, and disk.
- `shaders/compact.wgsl`: coarse conservative classification and active-pixel compaction.
- `shaders/geodesic.wgsl`: fine RK4 integration and disk compositing over active rays.
- `shaders/bloom.wgsl`: horizontal and vertical tiled Gaussian bloom with `workgroupBarrier`.
- `shaders/tonemap.wgsl`: fullscreen compose, exposure, ACES, and optional sRGB encoding.
- `src/layout.rs`: `FrameUniforms`, `DispatchArgs`, binding constants, and target sizes.
- `src/preset.rs`: `BlackHolePreset` and its default.
- `src/physics.rs`: pure Rust reference formulas and invariant tests.
- `src/adaptive.rs`: 16-tier MP/s-sorted quality list and continuous frame-time adaptive controller.
- `src/camera.rs`: orbit camera state with smooth zoom and orbit easing.
- `src/workgroup.rs`: workgroup selection and dispatch math.
- `src/shaders.rs`: `include_str!` source assembly and Naga validation tests.
- `src/engine.rs`, `src/gpu_telemetry.rs`, `src/app.rs`: wasm32 WebGPU runtime.
- `src/ui.rs`, `src/input.rs`, `src/platform.rs`: footer DOM refreshed at the simulation tier cadence before simulation pacing, Pointer Events camera, cached resize helpers. The render loop publishes a small snapshot and never touches DOM nodes or queries layout each frame; footer surfaces avoid `backdrop-filter` over the live canvas.

## Performance engineering

- The swapchain canvas stays sharp through a `ResizeObserver` and a capped device pixel ratio.
  The internal ray-march resolution is independent and adapts separately.
- The HDR target is allocated once at `3840x2160` (`Rgba16Float`). Tier changes only alter the
  active viewport and UV region, so transitions do not reallocate textures.
- Bloom targets are pre-allocated at `1920x1080` and bloom runs at half of the active tier.
- Ray-march shaders use tiled compute workgroups. The default is `8x8`. When device limits
  allow and `TIMESTAMP_QUERY` is available, a one-shot startup probe times a coarse dispatch
  at `8x8` and `16x16` and switches only if `16x16` is at least 3 percent faster.
- The fine geodesic step adapts to radius: it keeps the original high-accuracy `k = 0.045`
  near the photon sphere and coarsens smoothly toward `k = 0.16` on the weak-field approach
  and escape legs, cutting step counts substantially without changing the physics.
- The starfield approximates the blackbody LUT with a cheap piecewise cubic over the star
  temperature range and avoids dynamically indexing the constant LUT in the star loop, which
  is very slow on some drivers. Star neighborhoods are pruned conservatively from 3×3 cells
  to the current cell plus edge neighbors only near a cell boundary.
- Two-stage compaction runs a coarse classification pass, aggregates active indices per
  workgroup to avoid contended global atomics, and dispatches the fine geodesic pass
  indirectly. With the adaptive fine step, the direct 2D geodesic dispatch is faster and
  more accurate at every supported tier through 4K, so all tiers currently bypass compaction
  (`COMPACTION_BYPASS_PIXELS = MAX_PIXELS`); the compaction pipeline remains built and
  validated by native tests. The bypass threshold is kept as a single constant in
  `src/engine.rs` and is not runtime-adapted in this build.
- Optional features are probed and requested only when the adapter reports them:
  `TIMESTAMP_QUERY`, `SHADER_F16`, and `SUBGROUP`. The current shaders use f32 math, so
  `SHADER_F16` and subgroups are feature-gated and reported but do not drive a separate
  shader fast path.
- Timestamp results resolve into a ring of mapped readback buffers. Counter telemetry uses a
  second ring and is sampled every 15 frames. No frame blocks on a synchronous readback.
  Runtime adaptation is driven by actual presented frame pacing (frames per second the user
  actually sees) combined with GPU timestamp durations when available. If timestamps are
  unavailable the same frame-pacing monitor still downgrades on lost frame rate and the visible
  sweep trial-tests higher tiers.

## Adaptive quality ladder

| Tier | Label | Resolution | FPS | MP/s |
| ---: | --- | --- | ---: | ---: |
| 0 | 144p @ 30 | 256x144 | 30 | 1.106 |
| 1 | 144p @ 60 | 256x144 | 60 | 2.212 |
| 2 | 240p @ 30 | 426x240 | 30 | 3.067 |
| 3 | 240p @ 60 | 426x240 | 60 | 6.134 |
| 4 | 360p @ 30 | 640x360 | 30 | 6.912 |
| 5 | 480p @ 30 | 854x480 | 30 | 12.298 |
| 6 | 360p @ 60 | 640x360 | 60 | 13.824 |
| 7 | 540p @ 30 | 960x540 | 30 | 15.552 |
| 8 | 480p @ 60 | 854x480 | 60 | 24.595 |
| 9 | 720p @ 30 | 1280x720 | 30 | 27.648 |
| 10 | 540p @ 60 | 960x540 | 60 | 31.104 |
| 11 | 720p @ 60 | 1280x720 | 60 | 55.296 |
| 12 | 1080p @ 30 | 1920x1080 | 30 | 62.208 |
| 13 | 1080p @ 60 | 1920x1080 | 60 | 124.416 |
| 14 | 4K @ 30 | 3840x2160 | 30 | 248.832 |
| 15 | 4K @ 60 | 3840x2160 | 60 | 497.664 |

Adaptive performance walks the tier list sorted by increasing MP/s. On startup/enable it
starts at `144p @ 30` and linearly climbs tiers (2 frames per probe, plus brief GPU-sample
waits) until a tier fails, settling on the last tier that fit.

After that it stays continuously adaptive using frame time:

- A rolling 8-sample normalized load window combines actual presented frame pacing and GPU
  timestamp work time (clamped per sample so one hitch cannot trigger a change).
- If average load exceeds `1.08` for 6 consecutive samples, it steps down one tier in the MP/s
  list and keeps stepping down until stable.
- If the window is healthy (`<= 1.05`) for 20 consecutive samples and extrapolated GPU time for
  the next MP/s tier fits within 85% of its budget, it steps up one tier and keeps going until
  it no longer fits. The 0.85 upgrade threshold vs 1.08 downgrade threshold gives hysteresis so
  it settles without oscillating.
- Without GPU timestamps it uses trial upgrades after 120 healthy frames; a failing trial steps
  back down.
- Manual mode exposes the full tier selector. UI cadence matches the current tier's fps.

UI priority: UI is the highest priority and runs first in the rAF callback at the simulation
tier cadence. Event handlers update controls immediately, DOM writes use cached references and
changed-only updates, and simulation is never throttled by UI activity.

## Compatibility and deployment

At startup the app checks for `navigator.gpu`, requests an adapter and device, and creates the
pipelines. If WebGPU is missing, no adapter is available, initialization fails, or the device
is lost, the app shows the message "WebGPU not supported in this browser" with a short detail
line and stops the frame loop.

`.github/workflows/deploy.yml` installs Rust and Trunk, builds with
`trunk build --release --public-url ./`, adds `.nojekyll`, and deploys `dist/` to GitHub Pages.
All shader sources are embedded with `include_str!`, and the blackbody LUT and starfield are
procedural or embedded in WGSL, so the site makes no external asset requests.

## Agent documentation

- `AGENTS.md` is the canonical operating manual for coding agents: architecture,
  exact data layouts, physics/rendering math, WebGPU pipeline rules, performance
  controller behavior, testing, deployment, and change recipes.
- `docs/agents/ARCHITECTURE.md`, `docs/agents/PHYSICS.md`,
  `docs/agents/GPU_PIPELINE.md`, and `docs/agents/OPERATIONS.md` provide focused
  subsystem writeups.
- `.opencode/skills/blackhole-physics/SKILL.md`,
  `.opencode/skills/blackhole-wgpu-pipeline/SKILL.md`, and
  `.opencode/skills/blackhole-performance/SKILL.md` are reusable agent skills
  for physics, GPU pipeline, and adaptive-performance work.

## Known limitations

- Schwarzschild only. Kerr spin is a reserved uniform field and interface hook.
- Thin disk with no vertical thickness, no self-shadowing, and no radiative transfer beyond
  the local blackbody and Doppler/gravitational factors.
- Geodesic state is `f32` to avoid precision drift near the photon sphere. This bounds
  accuracy very close to the horizon and after long integrations.
- The thin photon ring aliases at the lowest tiers (`144p` to `360p`). The adaptive ladder is
  intended to move most devices above those tiers when GPU headroom allows.
- Without GPU timestamps the linear search uses actual presented frame pacing; it cannot
  measure spare GPU capacity directly, so fit decisions depend on paced frame timing.
- `SHADER_F16` and subgroups are probed and enabled when available but are not used by shader
  fast paths in this build.
- Bloom uses a fixed half-resolution target and one separable radius. It is tuned for a clean
  core glow rather than physically accurate lens bloom.
- Star colors use a piecewise-cubic approximation of the blackbody LUT (<0.5% error over
  2500–12000 K) to avoid slow dynamic LUT indexing inside the star loop; disk shading uses
  the exact 64-entry LUT.
- Coarse compaction is retained and validated by native tests, but all supported tiers
  currently bypass it because the direct adaptive fine path is faster and more accurate.
