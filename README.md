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
- Use the footer: left side toggles telemetry; right side toggles Adaptive/Manual Performance. Adaptive picks the highest resolution that holds 50–60+ fps; Manual exposes the resolution selector. The top-right link opens the GitHub repository.
- The simulation is locked to a 60 fps target, starts at `144p` with Adaptive Performance enabled, and jumps directly to the best resolution its GPU timing supports. The footer value shows white when stable, flashes green when resolution increases, flashes yellow when it decreases, and stays red when the lowest resolution cannot reach 50 fps. In Manual mode it stays green when the selected resolution reaches 50–60+ fps, yellow when it falls short, and red at the lowest resolution below 50 fps.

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
- `src/adaptive.rs`: 8-tier resolution ladder (fixed 60 fps target) and stabilized adaptive resolution controller.
- `src/camera.rs`: orbit camera state with smooth zoom and orbit easing.
- `src/workgroup.rs`: workgroup selection and dispatch math.
- `src/shaders.rs`: `include_str!` source assembly and Naga validation tests.
- `src/engine.rs`, `src/gpu_telemetry.rs`, `src/app.rs`: wasm32 WebGPU runtime.
- `src/ui.rs`, `src/input.rs`, `src/platform.rs`: footer DOM refreshed at the paced 60 fps cadence before simulation pacing, Pointer Events camera, cached resize helpers. The render loop publishes a small snapshot and never touches DOM nodes or queries layout each frame; footer surfaces avoid `backdrop-filter` over the live canvas. Reported FPS is capped by live GPU throughput (`1000 / gpu_ms`) when GPU timestamps are available, so telemetry/status color reflect actual work completion instead of queued submissions; swapchain frame latency is 1 for lower mobile input lag and prompt backpressure.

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
  Runtime adaptation is driven by actual presented frame pacing combined with GPU timestamp
  durations when available. If timestamps are unavailable the same frame-pacing monitor still
  downgrades on lost frame rate and trial-tests higher resolutions.

## Adaptive quality ladder

The engine is locked to a 60 fps target; only resolution changes. Every tier is
`@ 60 fps` and the ladder is ordered by increasing pixel count.

| Tier | Label | Resolution | Target FPS | MP/s |
| ---: | --- | --- | ---: | ---: |
| 0 | 144p | 256x144 | 60 | 2.212 |
| 1 | 240p | 426x240 | 60 | 6.134 |
| 2 | 360p | 640x360 | 60 | 13.824 |
| 3 | 480p | 854x480 | 60 | 24.595 |
| 4 | 540p | 960x540 | 60 | 31.104 |
| 5 | 720p | 1280x720 | 60 | 55.296 |
| 6 | 1080p | 1920x1080 | 60 | 124.416 |
| 7 | 4K | 3840x2160 | 60 | 497.664 |

The rAF pacing gate chooses an integer number of display refreshes closest to the
60 fps target while never pacing below 50 fps when a faster cadence exists (for
example 75 Hz renders every tick at 75 fps instead of 37.5 fps). Overestimated
display periods (such as a first-frame hitch) are capped at the 60 fps target so
the app cannot throttle itself down to 30 fps. Presented-frame load and GPU
budgets are normalized against the actual paced display interval (so 75/90/144 Hz
displays budget against their real shorter frame time, while a true 50 Hz
display is still allowed).

Adaptive performance starts at `144p`, takes a robust median of four GPU timestamp
samples, and jumps conservatively to a resolution predicted to fit within 85% of
the 60 fps budget. After that, transitions are deliberately one tier at a time to
avoid visual resolution pops:

- Downgrades are driven by an 8-sample rolling load window initialized to a
  healthy baseline combining presented-frame pacing and smoothed GPU work:
  three consecutive over-budget samples or two consecutive severe frames
  (> 40 ms) step down exactly one tier. Single dropped frames and single noisy
  GPU timestamp spikes do not trigger changes. Six settle frames after every
  resolution transition ignore stale queued frames from the old tier so a slow
  higher tier cannot cascade all the way back down.
- Upgrades require 45 consecutive healthy frames (rolling average within 8% of
  the paced interval) and predicted GPU time for the next tier within 85% of the
  paced GPU budget. After any downgrade, a 90-frame calm cooldown must pass
  before healthy counting starts, preventing resolution thrashing while orbiting
  the camera. Any failed upgrade within a 180-frame probation window locks
  upgrades until adaptive mode is toggled or a tier is selected.
- Without usable GPU timing (timestamps unavailable or stalled for 60 consecutive
  missing samples), trial upgrades step up one tier after 18 healthy frames.
  A failed trial immediately locks the ceiling instead of retrying forever,
  preventing periodic climbing/dropping on browsers without reliable GPU timing
  (for example some iOS Safari/WebGPU configurations).
- Manual mode exposes the full resolution selector; it updates telemetry/status
  but never transitions. The footer status color is white when adaptive and
  stable, flashes green/yellow on resolution up/down, red on the lowest
  resolution below 50 fps, and in manual mode is green/yellow/red based on
  whether the selected resolution meets 50–60+ fps.

UI priority: UI is the highest priority and runs first in the rAF callback at the
paced cadence. Event handlers update controls immediately, DOM writes use cached
references and changed-only updates, and simulation is never throttled by UI
activity.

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
- Without GPU timestamps the controller cannot measure spare GPU capacity directly; it
  discovers higher resolutions through trial upgrades with backoff based on frame pacing.
- `SHADER_F16` and subgroups are probed and enabled when available but are not used by shader
  fast paths in this build.
- Bloom uses a fixed half-resolution target and one separable radius. It is tuned for a clean
  core glow rather than physically accurate lens bloom.
- Star colors use a piecewise-cubic approximation of the blackbody LUT (<0.5% error over
  2500–12000 K) to avoid slow dynamic LUT indexing inside the star loop; disk shading uses
  the exact 64-entry LUT.
- Coarse compaction is retained and validated by native tests, but all supported tiers
  currently bypass it because the direct adaptive fine path is faster and more accurate.
