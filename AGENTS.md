# AGENTS.md — Black Hole Simulator Repository Guide

This is the canonical operating manual for agents working in this repository.
It contains the end-to-end architecture, exact numerical/data contracts, shader
mathematics, runtime behavior, testing, deployment, and change recipes.

Related writeups (read them before touching the corresponding subsystem):

- [`docs/agents/ARCHITECTURE.md`](docs/agents/ARCHITECTURE.md) — runtime, wiring, DOM, frame graph
- [`docs/agents/PHYSICS.md`](docs/agents/PHYSICS.md) — geodesics, disk, radiation, blackbody, sky, post
- [`docs/agents/GPU_PIPELINE.md`](docs/agents/GPU_PIPELINE.md) — WebGPU resources, bindings, compaction, telemetry
- [`docs/agents/OPERATIONS.md`](docs/agents/OPERATIONS.md) — build, test, deploy, debugging, known limitations

Reusable OpenCode skills live in `.opencode/skills/`:

- `.opencode/skills/blackhole-physics/SKILL.md`
- `.opencode/skills/blackhole-wgpu-pipeline/SKILL.md`
- `.opencode/skills/blackhole-performance/SKILL.md`

---

## 1. What this repository is

A browser-only relativistic black hole simulator:

- Rust compiled to WebAssembly (`wasm32-unknown-unknown`)
- WebGPU via `wgpu` 24.0.5 (WebGPU backend only) and WGSL shaders
- Static site built with Trunk and deployed to GitHub Pages
- Ray-marches **Schwarzschild null geodesics** in Cartesian form with RK4
- Renders a thin Keplerian accretion disk with Doppler beaming, gravitational
  redshift, blackbody color, procedural sheared texture, procedural sky
- HDR linear output in `Rgba16Float` -> separable Gaussian bloom -> ACES tone map
- Fixed 60 fps target with an 8-tier resolution-only ladder starting at 144p,
  using predictive GPU timestamp cost-per-pixel jumps plus frame-pacing/GPU
  hysteresis to hold 50–60+ fps; workgroup-size probe (8x8 vs 16x16) and
  two-stage coarse classification + active-pixel compaction

License: MIT, Copyright (c) 2026 Aman Kumar Singh.

Core invariants to preserve:

1. **Host-testable pure modules** (`adaptive`, `camera`, `layout`, `physics`,
   `preset`, `shaders`, `workgroup`) must build and test on native targets.
   WebGPU runtime modules are `#[cfg(target_arch = "wasm32")]` only.
2. **Single source of truth parity** between Rust and WGSL for the blackbody
   LUT, uniform layouts, binding indices, tier table, and formulas. Tests guard
   several of these; do not break them.
3. **No external runtime assets**: all shaders are embedded with
   `include_str!`; CSS/JS/WASM are bundled by Trunk; the blackbody LUT and
   starfield are embedded/procedural.
4. **Never block the render frame on GPU readback.** Telemetry uses mapped
   staging rings and asynchronous callbacks.
5. **Schwarzschild only.** `spin_a` is reserved and forced to `0.0` by
   `BlackHolePreset::sanitize()`. Do not pretend Kerr is implemented.

---

## 2. Commands

Prerequisites: Rust stable, `wasm32-unknown-unknown` target, Trunk, a WebGPU
browser for runtime testing.

```sh
# One-time setup
rustup target add wasm32-unknown-unknown
cargo install trunk --locked

# Local development server (http://127.0.0.1:8080)
trunk serve

# Release static bundle in dist/ with relative URLs
trunk build --release --public-url ./

# Host unit tests (pure modules + Naga shader validation)
cargo test

# Faster focused run of the pure library suite
cargo test --lib

# Native offscreen render test (Vulkan; skips cleanly if no Vulkan adapter)
cargo test --test native_render -- --nocapture
```

The native pipeline test writes inspection images to `/tmp/opencode/`:
`blackhole_854x480.ppm`, `blackhole_426x240.ppm`, `blackhole_1920x1080.ppm`.
Ensure `/tmp/opencode` exists before running it (it is the approved temp dir).

Release profile: `opt-level = "s"`, `lto = true`, `codegen-units = 1`,
`panic = "abort"`. Dev profile: `opt-level = 1`.

---

## 3. Repository map (every tracked file)

### Rust library (`src/`)

| File | Target | Role |
| --- | --- | --- |
| `src/lib.rs` | all | Public module declarations; wasm-only `wasm_bindgen(start)` entry that spawns `app::run()` and logs/shows unsupported on error. |
| `src/layout.rs` | all | Shared Rust/WGSL uniform layouts, bind-group indices, render-target ceilings, counter slots, timestamp/readback constants. Layout tests verify sizes/offsets. |
| `src/preset.rs` | all | `#[repr(C)]` 64-byte `BlackHolePreset` physical preset, default, `sanitize()`, layout/default/sanitize tests. |
| `src/physics.rs` | all | Pure-Rust reference formulas mirroring WGSL + embedded 64-entry blackbody LUT + unit tests, including WGSL/Rust LUT parity test. |
| `src/adaptive.rs` | all | 8 resolution tiers (fixed 60 fps target) and predictive `AdaptiveController` state machine with frame-pacing/GPU hysteresis, backoff, and unit tests. |
| `src/camera.rs` | all | `OrbitCamera` yaw/pitch/distance orbit camera with target/live easing, zoom, pinch, reset, pose basis; tests for framing, orthonormality, clamps. |
| `src/workgroup.rs` | all | `WorkgroupSize` (`8x8`, `16x16`), capability check, ceil division, 2D/compact dispatch math, pixel/linear-id helpers; tests. |
| `src/shaders.rs` | all | WGSL assembly with `include_str!`, `{{WG_X}}`/`{{WG_Y}}` token substitution, Naga validation tests for all variants. |
| `src/engine.rs` | wasm32 | WebGPU setup, pipelines, bind groups, buffers/textures, probe scheduling, full frame encoding. `COMPACTION_BYPASS_PIXELS`, render constants. |
| `src/gpu_telemetry.rs` | wasm32 | Async timestamp ring, counter ring, one-shot workgroup probe readback, shared GPU state/feature report. |
| `src/app.rs` | wasm32 | Startup, rAF loop, pacing gate, UI/controller glue, simulation time, fps measurement, telemetry text formatting. |
| `src/ui.rs` | wasm32 | Footer DOM bindings; maps DOM events into `UiState` dirty flags; syncs controls/telemetry text. |
| `src/input.rs` | wasm32 | Pointer Events orbit/pinch and wheel zoom input binding. |
| `src/platform.rs` | wasm32 | DOM helpers, WebGPU availability check, unsupported/device-lost overlay, canvas resize/DPR cap, ResizeObserver/window resize, halt flag. |

### Shaders (`shaders/`)

| File | Role |
| --- | --- |
| `shaders/common.wgsl` | Shared constants, WGSL structs (`FrameUniforms`, `BlackHolePreset`, `DispatchArgs`), 64-entry blackbody LUT, `blackbody_linear()`, `luminance()`. No bindings/entry points. Prepended to all modules. |
| `shaders/ray_common.wgsl` | Bindings for ray passes, `camera_ray`, `acceleration`, `RayState`, RK4, adaptive step, `hash33`, `value_noise3`, Keplerian beta, gravitational alpha, starfield/sky, disk pattern, disk shading. Prepended to compact/geodesic only. |
| `shaders/compact.wgsl` | `compact_main` coarse conservative classifier + active index append; `finalize_main` writes indirect dispatch args. |
| `shaders/geodesic.wgsl` | `geodesic_main` fine integration over either compacted 1D list or direct 2D grid; disk compositing and sky. |
| `shaders/bloom.wgsl` | `bloom_horizontal` / `bloom_vertical` tiled separable Gaussian with shared-memory halo. |
| `shaders/tonemap.wgsl` | Fullscreen triangle vertex + fragment: aspect-cover UV, HDR+bloom combine, exposure, ACES, optional manual sRGB encoding. |

### Site / project / tests

| File | Role |
| --- | --- |
| `index.html` | Trunk HTML shell: canvas, HUD with GitHub link, footer with telemetry and performance controls, unsupported overlay, noscript. |
| `style.css` | Static shell styling: full-viewport canvas, HUD, footer controls/telemetry, unsupported overlay, responsive footer, reduced motion, safe-area insets. |
| `Trunk.toml` | Trunk: target `index.html`, dist `dist`, public URL `./`, serve `127.0.0.1:8080` no auto-open, watch ignores `dist`/`pkg`. |
| `Cargo.toml` | Package metadata, bytemuck, wasm-only `wgpu`/`web-sys`/`wasm-bindgen*`, dev `naga`/`pollster`/`wgpu`, profiles. |
| `Cargo.lock` | Pinned dependency graph. Do not hand-edit. |
| `.gitignore` | Ignores `/target/`, `**/*.rs.bk`, `pkg/`, `/dist/`, editor/OS files. |
| `LICENSE` | MIT license, 2026 Aman Kumar Singh. |
| `.github/workflows/deploy.yml` | GitHub Pages build/deploy workflow (`main` push or manual dispatch). |
| `tests/native_render.rs` | Native Vulkan offscreen pipeline test mirroring engine layout; checks output/stats/counter conservation and writes PPMs. |
| `README.md` | Human-facing overview. Keep major behavior changes in sync. |
| `AGENTS.md` | This guide. |

Generated/untracked (ignored): `target/` (Cargo build artifacts), `dist/`
(Trunk output: hashed JS/WASM/CSS, HTML, `.nojekyll` in deploy). Do not edit
generated files by hand; rebuild with Trunk.

---

## 4. Runtime architecture

### 4.1 Startup (`src/lib.rs`, `src/app.rs`)

1. `app::run()` installs `console_error_panic_hook::set_once()`.
2. `platform::webgpu_available()` checks `navigator.gpu` via
   `js_sys::Reflect` (not a `web-sys` binding). If missing, show unsupported
   overlay (`None` detail uses HTML default text) and return `Ok(())`.
3. Find `#viewport` canvas (`"missing viewport canvas"` error if absent).
   Pre-resize with max dimension `8192`.
4. Construct `BlackHolePreset::default()`.
5. `Engine::new(canvas, &preset).await`; on error log a console warning
   (`blackhole init failed: {error}`), show unsupported overlay with
   `init_error_detail(&error)`, and return `Ok(())`.
6. Log GPU info to console:
   `blackhole gpu: adapter=... backend=... timestamp_query=... shader_f16=... subgroups=... workgroup16_capable=...`
7. Create shared `OrbitCamera` with `preset.camera_distance` (20), bind camera
   input, install resize handlers backed by a shared canvas-size `Rc<Cell>`,
   resize canvas again using the device's `max_texture_dimension_2d`, create
   `Ui` (shared `UiState` + `UiSnapshot` handles), share GPU state.
8. Build `Rc<RefCell<App>>`, register a `requestAnimationFrame` closure, request
   the first frame, then `mem::forget(holder)` to keep a deliberate page-lifetime
   closure cycle.
9. If `app::run()` itself errors, `lib.rs` logs console error and calls
   `platform::show_unsupported(None)`.

`init_error_detail`: if the lowercased error contains `"adapter"`, return the
adapter/hardware-acceleration guidance; otherwise
`"WebGPU could not start on this device. {error}"`.

### 4.2 DOM shell (`index.html`, `style.css`)

Element IDs expected by Rust:

- Canvas: `viewport`
- HUD: brand + GitHub link (no Settings button)
- Footer left: `telemetry-toggle` (button, `aria-expanded`,
  `aria-controls="telemetry"`), `telemetry` panel (hidden by default) with rows
  `telemetry-tier`, `telemetry-workgroup`, `telemetry-compaction`,
  `telemetry-gpu`, `telemetry-fps`
- Footer right: `performance-mode` button (`ADAPTIVE PERFORMANCE` /
  `MANUAL PERFORMANCE`), `performance-config` value showing `<tier label>`
  in adaptive mode, `tier-select` native select with 8 options `0..7`
  (`144p` through `4K`, visible only in manual mode), default selected `0` = `144p`
- Unsupported overlay: `unsupported` (hidden, `role="alert"`),
  `unsupported-detail`

CSS details: `[hidden] { display: none !important; }`; fixed canvas with
`touch-action: none`; HUD pointer-events none except GitHub link; footer fixed
at bottom with pointer-events none except controls; telemetry panel grows above
the left toggle; footer surfaces use opaque backgrounds with no
`backdrop-filter`; responsive stacking under 720px; reduced-motion disables
transitions; safe-area insets honored.

### 4.3 UI (`src/ui.rs`)

`UiState` defaults:

- `adaptive_performance = true`
- `manual_tier = DEFAULT_TIER = 0` (`144p`)
- `telemetry_enabled = false`
- dirty flags `adaptive_dirty`, `tier_dirty = false`

Bindings (footer DOM events):

- `telemetry-toggle` click toggles `telemetry_enabled`, hidden state of
  `#telemetry`, and `aria-expanded`.
- `performance-mode` click toggles `adaptive_performance` and sets
  `adaptive_dirty = true`.
- `tier-select` change parses `usize`; if `< TIERS.len()` sets `manual_tier` and
  `tier_dirty`.

UI DOM updates are decoupled from the render tick and from simulation pacing.
The app only writes a small copyable `UiSnapshot` (`tier_index`, adaptive flag,
target FPS, workgroup, probe, counters, GPU EMA, timestamps-working flag,
measured FPS) to a shared `Rc<RefCell<_>>`. `Ui::refresh(interval_ms, now_ms)`
is called at the start of every rAF tick before the simulation pacing gate,
after display-period estimation, and is gated to the paced 60 fps cadence with
the same 3 ms jitter tolerance as simulation pacing. Footer status colors
(`data-fps` on `performance-config`/`tier-select`): adaptive is white when
stable, flashes green on an upward resolution jump, flashes yellow on a
downward jump, and stays red at tier 0 below 50 fps; manual is green when the
selected resolution reaches 50–60+ fps, yellow when it falls short, and red at
tier 0 below 50 fps. `TelemetryView` caches all element references at startup,
syncs footer controls/telemetry only when values change, and toggles
`performance-config` vs `tier-select` visibility based on adaptive mode.

### 4.4 Input (`src/input.rs`)

- Pointer Events on canvas; track active pointers in
  `HashMap<pointer_id, (client_x, client_y)>` as `f64`.
- `pointerdown`: ignore non-primary mouse buttons (`pointer_type == "mouse" &&
  button != 0`), `preventDefault`, record position, `setPointerCapture`.
- `pointermove`: unknown pointer ignored. One tracked pointer -> orbit by
  delta `(dx, dy)` in CSS pixels. Two+ tracked pointers -> pick the other
  tracked pointer, compute old/new distance and pinch with
  `(old_distance, new_distance)`. Orbit/pinch call `preventDefault`.
- `pointerup`, `pointercancel`, `lostpointercapture`: remove pointer.
- `wheel`: `preventDefault`; normalize `delta_mode`: 1 (lines) -> x16,
  2 (pages) -> x400, otherwise x1; pass to `wheel_delta`.
- Closure handles stored in `CameraInput` to keep listeners alive.

### 4.5 Camera (`src/camera.rs`)

Constants:

| Constant | Value |
| --- | --- |
| `VERTICAL_FOV_RAD` | 45° = `PI / 4` rad |
| `MIN_PITCH` / `MAX_PITCH` | -1.35 / +1.35 rad |
| `MIN_DISTANCE` / `MAX_DISTANCE` | 4.0 / 80.0 `r_s` |
| `ORBIT_SENSITIVITY` | 0.0055 rad/CSS px |
| `WHEEL_ZOOM_SENSITIVITY` | 0.0012 per normalized wheel unit |
| `SMOOTHING_RATE` | 14.0 (exponential easing) |

State: live `yaw, pitch, distance`; target `target_yaw, target_pitch,
target_distance`; `default_distance` (clamped initial distance). Initial pose:
`yaw = 0`, `pitch = 0.2`, `distance = target = default` (default preset gives
20).

Behavior:

- `orbit_delta(dx, dy)`: ignore non-finite; `target_yaw -= dx * .0055`;
  `target_pitch = clamp(target_pitch + dy * .0055, -1.35, 1.35)`; if
  `|target_yaw| > TAU`, wrap target and live yaw with `rem_euclid(TAU)`.
- `zoom_factor(f)`: ignore non-finite or `f <= 0`; multiply target distance and
  clamp to `[4, 80]`.
- `wheel_delta(dy)`: ignore non-finite; clamp `dy` to `[-600, 600]`;
  `zoom_factor(exp(delta * 0.0012))` (positive `delta_y` zooms out).
- `pinch_delta(prev, curr)`: require finite and both `> 1.0`;
  `zoom_factor(prev / curr)` (spread apart zooms in).
- `update(dt)`: clamp `dt` to `[0, 0.1]`; `t = 1 - exp(-14 * dt)`; linear ease
  yaw/pitch; **log-space** distance ease
  `exp(ln(d) + (ln(target_d) - ln(d)) * t)` then clamp.
- `reset()` resets targets only (yaw 0, pitch 0.2, default distance); live pose
  eases there.
- `pose()`:
  - `cp = cos(pitch)`, `sp = sin(pitch)`, `cy = cos(yaw)`, `sy = sin(yaw)`
  - `position = [d*cp*sy, d*sp, d*cp*cy]` (camera orbits around origin, +Y up,
    yaw 0 on +Z)
  - `forward = -position / d`
  - `right = normalize(cross(forward, WORLD_UP))` implemented as
    `rx = -forward.z`, `rz = forward.x`, `right = [rx/len, 0, rz/len]`
    (`len = max(sqrt(rx²+rz²), 1e-6)`)
  - `up = cross(right, forward)`
  - `tan_half_fov_y = tan(22.5°)` = `0.41421356`

### 4.6 App loop (`src/app.rs`)

Present/pacing telemetry note: the swapchain uses
`desired_maximum_frame_latency = 1` to reduce mobile input lag and reflect GPU
backpressure promptly. `UiSnapshot.measured_fps` is submission FPS, capped by
GPU throughput `1000 / gpu_ema_ms` when live timestamp samples are available,
so displayed FPS/status reflect actual responsiveness rather than just accepted
frame submissions.

Constants:

| Constant | Value | Meaning |
| --- | --- | --- |
| `TIME_SCALE` | 2.0 | Simulation seconds per wall second |
| `FPS_WINDOW_MS` | 500.0 | FPS measurement window |
| `PAUSE_GAP_MS` | 200.0 | Gaps larger than this are treated as pause/background stall |

`App::frame(now_ms)` is the rAF pacing gate:

- Return immediately if `platform::is_halted()`.
- Estimate the display refresh period from rAF deltas (minimum delta over a
  rolling 60-rAF window; immediate adoption on first tick or a higher-refresh
  display) and pass it to `controller.set_display_period_ms()`.
- Call `ui.refresh(expected_frame_interval_ms, now)` at the paced cadence,
  before the simulation pacing gate, so UI updates stay prioritized.
- Initialize `start_ms`, `window_start_ms` on first call.
- Compute `interval_ms = controller.expected_frame_interval_ms()` (display-aware
  ticks closest to 60 fps, never below 50 fps when available); `gate =
  max(interval_ms - 3, 0)`.
- Skip tick if `last_render_ms >= 0 && now_ms - last_render_ms < gate`.
  This locks the engine near 60 fps with 3 ms jitter tolerance.
- Otherwise `tick(now_ms)`, then outer closure requests next rAF only if not
  halted.

`App::tick(now_ms)` order matters:

1. Compute `raw_dt_ms`: `max(now - last_render, 0.001)` or 60 fps target
   interval on first frame. `paused_gap = raw_dt_ms > 200`. Update `last_render_ms`.
2. **Apply UI dirty flags before sampling** (takes and clears flags):
   - `adaptive_dirty`: `controller.set_adaptive_performance(enabled)`,
     `pending_sweep = enabled`.
   - `tier_dirty`: `controller.select_manual_tier(manual_tier)`,
     `pending_sweep = false`.
3. Read shared GPU state snapshot `(gpu_sample_seq, gpu_ms, gpu_is_timestamp,
   gpu_tier_index)`. `timestamps_working = timestamps_enabled && gpu_is_timestamp
   && seq > 0`.
4. Sampling:
   - If `paused_gap`: `controller.on_pause()`, resync `last_gpu_seq`.
   - Else, if `adaptive_performance && pending_sweep`, call
     `controller.start_sweep()` and clear `pending_sweep`. `pending_sweep`
     starts true (startup discovery from tier 0) and is set when adaptive
     performance is enabled. With usable GPU timing, discovery jumps directly to
     the best predicted resolution; without timestamps it enters trial upgrades.
   - Consume a fresh GPU timestamp only when `seq != last_gpu_seq` AND
     `gpu_tier_index == current_index` (timestamps are tagged with the tier
     that produced them, so stale old-tier samples are discarded). Feed
     `controller.on_frame_sample(raw_dt_ms, gpu_sample)` every tick: frame
     pacing always, GPU time when a fresh same-tier timestamp landed. No
     settle-frame skipping is needed after transitions.
   - `controller.set_gpu_timing_available(engine.timestamps_enabled())` is set
     at startup so sweep probes wait briefly for GPU samples when available.
5. `dt_seconds = paused_gap ? 0.016 : clamp(raw_dt_ms/1000, 0.001, 0.1)`;
   update camera and get pose.
6. Read the cached canvas size published by `ResizeObserver`/window resize
   handlers. There is no layout query (`clientWidth/Height`) in the render
   tick.
7. `time_seconds = max((now_ms - start_ms) / 1000 * 2.0, 0.0)`.
8. `engine.render(pose, preset, tier, canvas_w, canvas_h, time_seconds)`:
   - `Skipped` -> publish snapshot and return (no frame count/FPS update).
   - `Err` -> show unsupported with `init_error_detail`, return.
9. On `Presented`: increment `rendered_frames` (wrapping), increment
   `frames_in_window`; every `>=500 ms` compute
   `measured_fps = frames * 1000 / max(elapsed, 1.0)` and reset window.
10. Publish the copyable `UiSnapshot`; `ui.refresh()` on the next rAF at the
    paced 60 fps cadence syncs controls and telemetry only when values changed.
    The render tick never touches DOM nodes.

Telemetry text formats (formatted by `Ui::refresh`):

- Tier: `"{label}  ({ADAPTIVE|MANUAL})"`
- Workgroup: `"{wg}  ({area} threads, probed)"` or without `, probed`
- Compaction: `"Bypassed at this tier"` if pixels <=
  `COMPACTION_BYPASS_PIXELS`; else if counters available and
  `total = c0+c1+c2 > 0`:
  `"{active*100/total:.1}% active  ({active} of {total} rays)"`; else
  `"Sampling"`
- GPU time: `"{ms:.2} ms  (GPU timestamp)"`, `"{ms:.2} ms  (EMA estimate)"`,
  or `"Waiting for sample"`
- FPS: `"{measured_fps:.0}"`

### 4.7 Platform (`src/platform.rs`)

- Thread-local `HALTED` flag (initially false). `show_unsupported(detail)`
  sets halted, optionally sets `#unsupported-detail`, unhides `#unsupported`.
  `show_device_lost()` shows: `"The graphics device was lost. Reload the page
  to try again."` `is_halted()` is checked by app/rAF.
- DOM getters/setters by ID: `set_hidden`, `set_text`, `set_class`,
  `set_attribute`; `by_id::<T>` with `JsCast`.
- `resize_canvas(canvas, max_dimension)`:
  - `dpr = clamp(window.device_pixel_ratio, 1.0, 2.0)` if finite else 1.0
  - CSS size from `canvas.client_width/height` if both `>= 1`, else window
    inner width/height fallback 960x540, min 1
  - `w = round(css_w * dpr).clamp(1, max_dimension)`, same for height
  - sets canvas backing width/height if changed; returns `(w, h)`
- `install_resize_handlers`: `ResizeObserver` on canvas + window `resize`
  listener, both call `resize_canvas` with shared `Rc<Cell<u32>>` max dimension
  and publish the resulting `(w, h)` into a shared `Rc<Cell<(u32, u32)>>`;
  returned handles keep observer/closures alive. The app reads this cached size
  every tick instead of forcing layout with per-frame `clientWidth/Height`.

---

## 5. Data contracts

### 5.1 `FrameUniforms` — 144 bytes, 9 × 16-byte rows (`src/layout.rs` / `shaders/common.wgsl`)

Rust field `target` maps to WGSL field name **`hdr_target`**. Every member is a
`vec4` row; test asserts size 144, align 4, offsets `0,16,32,...,128`.

| Offset | Rust / WGSL | Contents |
| ---: | --- | --- |
| 0 | `cam_pos` | `xyz` camera position in `r_s`; `w` time in seconds |
| 16 | `cam_right` | `xyz` unit camera right; `w = tan(vertical FOV / 2)` |
| 32 | `cam_up` | `xyz` unit camera up; `w` aspect ratio `width / height` |
| 48 | `cam_forward` | `xyz` unit camera forward; `w` reserved (0) |
| 64 | `viewport` | active ray width, active ray height, `1/width`, `1/height` |
| 80 | `target` / `hdr_target` | HDR target width, height, reserved, reserved |
| 96 | `params` | time seconds, frame index, coarse step constant `k`, escape radius (`r_s`) |
| 112 | `flags` (`vec4<u32>`) | compaction enabled (`0/1`), max coarse steps, max fine steps, workgroup area |
| 128 | `extra` | canvas width, canvas height, canvas aspect, `output-is-sRGB` flag (`1.0` if swapchain format is sRGB) |

`FrameUniforms::default()` value:

```text
cam_pos     = [0.0, 0.0, 20.0, 0.0]
cam_right   = [1.0, 0.0, 0.0, 0.41421356]  # tan(22.5 deg)
cam_up      = [0.0, 1.0, 0.0, 16.0/9.0]
cam_forward = [0.0, 0.0, -1.0, 0.0]
viewport    = [1920.0, 1080.0, 1/1920, 1/1080]
target      = [3840.0, 2160.0, 0.0, 0.0]
params      = [0.0, 0.0, 0.045, 44.0]
flags       = [1, 96, 256, 64]
extra       = [1.0, 1.0, 1.0, 1.0]
```

### 5.2 `BlackHolePreset` — 64 bytes, 16 f32 scalars (`src/preset.rs` / `shaders/common.wgsl`)

| Offset | Field | Default | `sanitize()` rule | Used by shader? |
| ---: | --- | ---: | --- | --- |
| 0 | `rs` | 1.0 | clamp `[0.25, 4.0]` | yes |
| 4 | `r_isco` | 3.0 | `max(1.51 * rs)` | yes |
| 8 | `r_out` | 12.0 | `max(r_isco + 0.5 * rs)` | yes |
| 12 | `disk_thickness` | 0.0 | untouched | reserved (unused) |
| 16 | `t_peak` | 11000.0 | clamp `[1000, 40000]` | yes |
| 20 | `doppler_exp` | 4.0 | clamp `[0, 6]` | yes |
| 24 | `bloom_intensity` | 0.65 | clamp `[0, 2]` | yes |
| 28 | `bloom_threshold` | 0.8 | clamp `[0, 10]` | yes |
| 32 | `exposure` | 1.1 | clamp `[0.05, 8]` | yes |
| 36 | `spin_a` | 0.0 | forced `0.0` | reserved Kerr hook (ignored) |
| 40 | `disk_density` | 0.9 | clamp `[0, 2]` | yes |
| 44 | `inner_fade` | 0.35 | clamp `[0.01, 4]` | yes |
| 48 | `camera_distance` | 20.0 | `max(2.5 * rs)` | initial camera distance only |
| 52 | `star_density` | 1.0 | clamp `[0, 2]` | yes |
| 56 | `pad0` | 0.0 | untouched | reserved |
| 60 | `pad1` | 0.0 | untouched | reserved |

`sanitize()` is called after UI Doppler edits. Tests assert offsets `rs=0`,
`spin_a=36`, `camera_distance=48`, `pad1=60`.

### 5.3 `DispatchArgs` — 16 bytes

`x` offset 0, `y` offset 4, `z` offset 8, `pad` offset 12. WebGPU indirect
dispatch reads the first 12 bytes. Buffer usage includes `STORAGE | INDIRECT |
COPY_DST`.

### 5.4 Render target and readback constants (`src/layout.rs`)

| Constant | Value |
| --- | --- |
| `HDR_TARGET_WIDTH` × `HDR_TARGET_HEIGHT` | 3840 × 2160 (`Rgba16Float`, storage+sampled) |
| `BLOOM_TARGET_WIDTH` × `BLOOM_TARGET_HEIGHT` | 1920 × 1080 (two `Rgba16Float` ping-pong targets, half res of 4K) |
| `MAX_PIXELS` | 8,294,400 (`3840 * 2160`) |
| `COUNTER_COUNT` | 4 |
| `COUNTER_ACTIVE` / `COUNTER_ABSORBED` / `COUNTER_ESCAPED` | 0 / 1 / 2 (slot 3 reserved, must remain 0) |
| `TIMESTAMP_QUERY_COUNT` | 2 |
| `READBACK_RING_SIZE` | 4 |

Also `GROUP_GLOBALS = 0`, `GROUP_PASS = 1`.

### 5.5 Bind groups and bindings (`src/layout.rs`, `src/engine.rs`)

Group 0 (shared by all pipelines):

| Binding | Constant | Resource | Visibility |
| ---: | --- | --- | --- |
| 0 | `GLOBAL_FRAME` | `FrameUniforms` uniform (144 B) | all stages |
| 1 | `GLOBAL_PRESET` | `BlackHolePreset` uniform (64 B) | all stages |

Group 1 per pipeline:

| Pipeline | Bindings |
| --- | --- |
| compact + finalize (`ray_layout`) | 0 `RAY_COMPACT_INDICES` storage RW array u32; 1 `RAY_COUNTERS` storage RW atomic u32 min 16 B; 2 `RAY_DISPATCH_ARGS` storage RW min 16 B; 3 `RAY_HDR_OUT` write-only storage texture `rgba16float` D2 |
| geodesic (`geodesic_layout`) | 0 `RAY_COMPACT_INDICES`; 1 `RAY_COUNTERS`; 3 `RAY_HDR_OUT` — **deliberately omits binding 2** |
| bloom (`bloom_layout`) | 0 `BLOOM_SRC_TEXTURE` sampled float texture (compute); 1 `BLOOM_DST_TEXTURE` write-only storage texture `rgba16float` |
| tonemap (`tonemap_layout`) | 0 `TONEMAP_HDR_TEXTURE` sampled float texture (fragment); 1 `TONEMAP_BLOOM_TEXTURE` sampled float texture (fragment); 2 `TONEMAP_SAMPLER` filtering sampler (fragment) |

Critical WebGPU rule: the geodesic bind group must NOT bind `dispatch_args` as
storage because the same dispatch uses that buffer as `INDIRECT`. The shader
binding for `dispatch_args` lives only in `compact.wgsl`, not in
`ray_common.wgsl`. Do not add binding 2 to the geodesic layout/shader.

Storage buffers: `compact_indices` = `MAX_PIXELS * 4` bytes = 33,177,600 B;
`counters` = 16 B; `dispatch` = 16 B. Sampler: linear min/mag, nearest mipmap,
ClampToEdge on U/V/W.

### 5.6 Workgroups and dispatch math (`src/workgroup.rs`)

- `WG_8X8` = 8×8 = 64 threads (default)
- `WG_16X16` = 16×16 = 256 threads
- `allow_16x16(max_invocations, max_x, max_y)` requires all three:
  `max_invocations >= 256 && max_x >= 16 && max_y >= 16`
- `ceil_div(v, 0) = 0`, `ceil_div(0, d) = 0`, else `1 + (v - 1) / d`
- `dispatch_2d(w, h, wg) = [ceil_div(w, wg.x), ceil_div(h, wg.y), 1]`
- `compact_dispatch(active, wg)`: `area = max(wg.area(), 1)`,
  `groups = max(ceil_div(active, area), 1)`, Y=1, Z=1, pad=0 (always at least
  one workgroup)
- `pixel_index(x, y, width) = y * width + x` (saturating helpers)
- `linear_invocation(workgroup_x, local_index, wg) = workgroup_x * area +
  local_index`
- `pixels(w, h) = w * h` (saturating)

Tested resolutions: 256×144, 426×240, 640×360, 854×480, 960×540, 1280×720,
1920×1080, 3840×2160. Specifically 426×240 @ 8×8 -> `[54, 30, 1]`, 854×480 @
8×8 -> `[107, 60, 1]`, 426×240 @ 16×16 -> `[27, 15, 1]`, 360×240 @ 16×16 ->
`[23, 15, 1]`. Every tier pixel count `<= MAX_PIXELS`; 4K equals `MAX_PIXELS`.

### 5.7 Adaptive quality ladder (`src/adaptive.rs`)

The engine is locked to a 60 fps target; every tier renders at 60 fps and only
resolution changes. `throughput_mps = width * height * 60 / 1_000_000`. Tiers
are sorted strictly by increasing pixel count:

| Tier | Label | Resolution | FPS | MP/s | Compaction? |
| ---: | --- | --- | ---: | ---: | --- |
| 0 | 144p | 256×144 | 60 | 2.212 | bypass (default start) |
| 1 | 240p | 426×240 | 60 | 6.134 | bypass |
| 2 | 360p | 640×360 | 60 | 13.824 | bypass |
| 3 | 480p | 854×480 | 60 | 24.595 | bypass |
| 4 | 540p | 960×540 | 60 | 31.104 | bypass |
| 5 | 720p | 1280×720 | 60 | 55.296 | bypass |
| 6 | 1080p | 1920×1080 | 60 | 124.416 | bypass |
| 7 | 4K | 3840×2160 | 60 | 497.664 | bypass (max) |

Compaction condition is strict `pixels(tw, th) > COMPACTION_BYPASS_PIXELS`
where `COMPACTION_BYPASS_PIXELS = MAX_PIXELS = 8,294,400`; all supported tiers
bypass and use the direct 2D geodesic dispatch.

Controller constants:

| Constant | Value |
| --- | --- |
| `DEFAULT_TIER` | 0 (`144p`) |
| `MAX_TIER` | 7 (`4K`) |
| `TARGET_FPS` / `TARGET_FRAME_MS` | 60 / 16.667 ms |
| `MIN_GOOD_FPS` / `MAX_GOOD_FRAME_MS` | 50 / 20 ms |
| `EMA_ALPHA` | 0.20 (GPU timestamp EMA) |
| `PACE_TOLERANCE_MS` | 3.0 |
| `DEFAULT_DISPLAY_PERIOD_MS` | 1000/60 ≈ 16.67 |
| `LOAD_WINDOW` / `LOAD_SPIKE_CLAMP` | 8 normalized samples / 1.35 |
| `DOWNGRADE_LOAD_THRESHOLD` / `UPGRADE_LOAD_THRESHOLD` | 1.15 / 1.08 (normalized to paced/display interval) |
| `UPGRADE_TARGET_HEADROOM` | 0.85 (predicted next GPU time vs budget) |
| `DOWNGRADE_FRAMES` | 3 consecutive over-budget samples |
| `SEVERE_OVERRUN_RATIO` / `SEVERE_DOWNGRADE_FRAMES` | 2.0 / 2 consecutive frame > 40 ms |
| `UPGRADE_FRAMES` | 45 consecutive healthy frames with GPU timing |
| `TRIAL_UPGRADE_FRAMES` | 18 healthy frames without usable GPU timing |
| `UPGRADE_PROBATION_FRAMES` | 180 frames; downgrade inside it counts as failed upgrade |
| `UPGRADE_COOLDOWN_FRAMES` | 90 monitored frames after a downgrade before upgrades |
| `TRIAL_BACKOFF_MAX_SHIFT` | 3 (retry interval doubles up to 8×) |
| `GPU_STALL_FRAMES` | 60 consecutive missing GPU samples before stalled |
| `SEARCH_GPU_SAMPLES` / `SWEEP_GPU_WAIT_FRAMES` | 4 samples median / max 10 frames for startup jump |
| `SETTLE_FRAMES` | 6 frames ignored for pacing decisions after a transition |
| `GPU_UPGRADE_FAILURE_LOCK` | 1 failed upgrade locks upgrades until reset |

`AdaptiveController` starts at tier 0, `adaptive_performance = true`, no GPU
EMA, empty load window, zero over/healthy counters, search inactive,
`display_period_ms = 16.67`.

`paced_frame_interval_ms(display_period_ms)` caps the period at the 60 fps
target (so bogus 33 ms first-frame estimates cannot self-throttle the app), then
picks integer display ticks nearest 60 fps, decrementing ticks when the result
would exceed 20 ms (50 fps). `expected_frame_interval_ms()` returns this value
and mirrors the app pacing gate.

`on_frame_sample(frame_ms, gpu_ms: Option<f32>)` behavior:

**Startup discovery (`search_active`, started by `start_sweep()`):**

- Resets `current_index` to `DEFAULT_TIER = 0` (`144p`) and clears metrics.
- Collects 4 GPU samples (or waits up to 10 frames), takes their median to
  ignore warmup spikes, and jumps once to the highest tier predicted to fit
  within `budget * 0.85`. If GPU timestamps are unavailable or stalled, finishes
  after 2 frames and enters monitoring/trial upgrades.
- Finishing clears metrics and enters continuous monitoring; a jump sets the
  90-frame probation window.

**Continuous monitoring (`!search_active`):**

- Every frame updates the GPU EMA (alpha 0.20, when a valid sample arrives).
  GPU timing is considered usable only after a real sample has been seen and
  while samples are not stalled (`GPU_STALL_FRAMES = 60`; `reset_metrics`
  preserves the missing-sample count so a stall survives transitions).
  Each monitored frame pushes into an 8-sample rolling window initialized to a
  full healthy baseline: `load = max(frame_ratio, gpu_ratio)` where
  `frame_ratio = clamp(frame_ms / display_interval_ms, 0, 1.35)` and (when
  measured) `gpu_ratio = clamp(gpu_ema_ms / gpu_budget_ms, 0, 1.35)`. This
  catches GPU backlog on browsers like Safari where frames are still accepted
  at 60 Hz while the GPU falls behind.
- `SETTLE_FRAMES = 6` frames after every transition (upgrade, downgrade,
  startup jump, manual selection, adaptive toggle) ignore pacing/load decisions
  and only collect GPU samples, so stale queued frames from the old resolution
  cannot cause a downgrade cascade.
- Downgrade: average load > 1.15 for 3 consecutive monitored samples, or 2
  consecutive severe frames > 40 ms, steps down **exactly one tier**. Noisy
  single GPU spikes are absorbed by the EMA/window. At tier 0 reset counters and
  stay; the UI shows red if fps < 50.
- Healthy samples (average load `<= 1.08` and no severe frame) increment
  `healthy_frames`. With usable GPU EMA and `healthy_frames >= upgrade_frames`
  (45 shifted by failed-upgrade backoff up to 8×), step up **exactly one tier**
  if the next tier's predicted GPU time is `<= gpu_budget_ms * 0.85`, where
  `gpu_budget_ms = min(16.67 ms, display_interval_ms)` so high-refresh displays
  budget against their actual paced frame interval. Without usable GPU timing,
  trial-step up one tier after 18 healthy frames shifted by the same backoff.
  After a downgrade, `UPGRADE_COOLDOWN_FRAMES = 90` monitored frames must pass
  with healthy frames reset before any upgrade can begin, preventing resolution
  thrashing during camera motion. Runtime transitions are always one tier.
- A downgrade within `UPGRADE_PROBATION_FRAMES` (180) frames after an upgrade, or
  any downgrade without an actual GPU measurement, increments the failed-trial
  count. The first failed upgrade (or first failed unmeasured trial) locks
  upgrades (`upgrades_locked`) so the build cannot climb/drop or bounce on a
  timer on browsers such as Safari. A survived probation resets the failure
  count; manual tier selection, adaptive toggle, or new discovery clears the
  lock; first/recovered timestamp samples also clear it.
- Manual mode updates GPU EMA/load telemetry but never transitions.
- Footer status color: adaptive is white when stable, flashes green on an
  upward resolution jump, flashes yellow on a downward jump, and stays red at
  tier 0 below 50 fps; manual is green when meeting 50–60+ fps, yellow when
  short at a higher tier, and red at tier 0 below 50 fps.

Other methods: `set_adaptive_performance(enabled)` keeps tier, clears metrics,
cancels search; `select_manual_tier(index)` clamps, clears metrics, cancels
search; `set_gpu_timing_available` (resets stall tracking/EMA when availability
changes), `gpu_timing_stalled`, `set_display_period_ms`, `on_pause` (clears
metrics and partial startup discovery), `start_sweep`, `sweep_active`,
`expected_frame_interval_ms`, `paced_frame_interval_ms`, `average_load_ratio`,
`capacity_mps`, `over_frames`, `budget_ms`.

UI priority: UI refresh executes first in rAF at the paced 60 fps cadence after
display-period estimation; event handlers update immediately; DOM work uses
cached refs and changed-only writes; simulation is never throttled by UI
activity. Combined UI + simulation frame pacing shows up in overrun detection
and triggers adaptive resolution changes.

### 5.8 Engine render constants (`src/engine.rs`)

| Constant | Value |
| --- | --- |
| `COMPACTION_BYPASS_PIXELS` | `MAX_PIXELS` = 8,294,400 |
| `COARSE_MAX_STEPS` | 96 |
| `FINE_MAX_STEPS` | 256 |
| `COARSE_STEP_K` | 0.11 |
| `COUNTER_SAMPLE_INTERVAL` | 15 |
| `PROBE_FRAME_INDEX` | 3 |

`RenderStatus`: `Presented`, `Skipped`.

Escape radius per frame:
`max(camera_distance * 1.6, preset.r_out * 2.5, 12.0 * preset.rs)`, where
`camera_distance = length(pose.position)` in engine (native test uses
`preset.camera_distance` with default pose which equals its distance).

Surface/config: prefer first sRGB format from capabilities, else first format.
Present mode `Fifo`, `desired_maximum_frame_latency = 2`, usage
`RENDER_ATTACHMENT`, alpha mode first capability. `wgpu::Limits::default()`,
`MemoryHints::Performance`. Adapter: `PowerPreference::HighPerformance`,
compatible surface, no fallback adapter. Device requests `TIMESTAMP_QUERY`,
`SHADER_F16`, `SUBGROUP` only if adapter reports them; if that request fails,
it retries with `TIMESTAMP_QUERY` alone (when supported), then with
`Features::empty()`.

Optional features semantics: `TIMESTAMP_QUERY` drives real GPU timing;
`SHADER_F16` and `SUBGROUP` are requested when available and reported in
`FeatureReport`/console but **not used by any shader fast path** (all shaders
use f32). `compact_16`/`geodesic_16` pipelines are built only when
`supports_16x16 && timestamps_enabled` (the probe needs timestamps).

---

## 6. Runtime frame graph (`src/engine.rs`)

1. `poll_probe()`: adopts async probe decision if ready; sets `active_wg` to
   16×16 only if probe preferred it and 16×16 pipelines exist, else 8×8; marks
   `shared.features.probe_ran = true`.
2. `resize_surface(canvas_w, canvas_h)`: clamp to `[1, max_texture_dimension_2d]`;
   reconfigure surface only on dimension change.
3. Build `FrameUniforms` (exact fields from §5.1); increment `frame_counter`
   (wrapping). Note `frame_counter` increments even if surface acquisition later
   returns `Skipped`.
4. Write frame and preset uniform buffers.
5. Acquire current surface texture. `Lost`/`Outdated` -> reconfigure and return
   `Ok(Skipped)`; `Timeout`/`Other` -> `Ok(Skipped)`; `OutOfMemory` -> `Err("The
   GPU ran out of memory while acquiring a swapchain texture.")`.
6. Acquire timestamp slot from ring; acquire counter slot only if
   `compact && frame_index % 15 == 0`.
7. Encode:

   **If compaction enabled** (`pixels > MAX_PIXELS`; never for supported tiers):
   - Clear counters buffer.
   - Compact compute pass (timestamp start index 0): pipeline compact 8/16,
     bind group 0 globals, group 1 ray, dispatch
     `dispatch_2d(tw, th, active_wg)`.
   - Finalize compute pass: pipeline `finalize`, globals + ray, dispatch
     `(1,1,1)`.
   - Geodesic indirect compute pass: pipeline geodesic 8/16, globals +
     geodesic bind group (no dispatch args!), `dispatch_workgroups_indirect`
     at offset 0.

   **Else direct path**:
   - Geodesic direct compute pass (timestamp start index 0): pipeline geodesic
     8/16, globals + geodesic bind group, `dispatch_2d(tw, th, active_wg)`.
   - Counters are not cleared/copied in this path; telemetry shows bypassed.

8. Bloom passes (always workgroup 8×8 regardless of ray workgroup):
   - `bw = ceil(tw/2)`, `bh = ceil(th/2)`.
   - Horizontal: bloom_h, globals + bloom_h bind group, dispatch
     `dispatch_2d(bw, bh, WG_8X8)`.
   - Vertical: bloom_v, globals + bloom_v bind group, dispatch same.
9. Tonemap render pass to swapchain output view, clear black/store:
   tonemap pipeline, globals + tonemap bind group, draw 3 vertices, 1 instance.
   Timestamp end index 1 attached to this pass.
10. If counter slot acquired: copy 16 B counters buffer -> ring staging slot.
11. If timestamp slot acquired: resolve query set 0..2 into resolve buffer, copy
    16 B into staging slot.
12. If `frame_index == PROBE_FRAME_INDEX` (3) and probe exists: append probe
    encoding (§7.3). Requires surface acquisition succeeded for that frame.
13. Submit encoder, present output.
14. Map timestamp slot/counter slot asynchronously; map probe on frame 3 with
    `queue.get_timestamp_period()`.

Pipelines: `compact_8`, `finalize`, `geodesic_8`, optional `compact_16`,
`geodesic_16`, bloom H/V compute, tonemap render pipeline (triangle list, no
vertex buffers, no cull, no depth, color target surface format, no blend).
Init validation uses `device.push_error_scope(Validation)` before resource
creation and `pop_error_scope().await` afterwards; any validation error returns
`Err("WebGPU validation failed during init: {error}")`.

`resize_surface`/`render` never reallocate HDR/bloom textures on tier changes;
tier changes only alter active viewport/UV region inside preallocated 4K/1080p
targets.

---

## 7. Shader assembly, compaction, and telemetry

### 7.1 Shader assembly (`src/shaders.rs`)

- Tokens: `{{WG_X}}`, `{{WG_Y}}`.
- `common_source()` = `shaders/common.wgsl`
- `ray_common_source()` = `shaders/ray_common.wgsl`
- `compact_source(wg)` = `common + "\n" + ray_common + "\n" + compact.wgsl`
  with tokens replaced
- `geodesic_source(wg)` = same with `geodesic.wgsl`
- `bloom_source()` = `common + "\n" + bloom.wgsl`
- `tonemap_source()` = `common + "\n" + tonemap.wgsl`

Naga validation tests parse/validate every `compact` and `geodesic` variant for
both 8×8 and 16×16 plus bloom and tonemap, using `ValidationFlags::all()` and
`Capabilities::empty()`. Another test asserts no `{{WG_X}}` token remains in
compact/geodesic sources. All sources are compile-time embedded via
`include_str!`.

### 7.2 Coarse compaction pass (`shaders/compact.wgsl`)

Bindings: group 0 frame/preset; group 1 binding 0 compact indices, 1 counters,
2 dispatch args (declared here only), 3 HDR output storage.

`compact_main(@builtin(global_invocation_id) gid, @builtin(local_invocation_index) lid)`:

- Workgroup-local atomic counters (`local_active`, `local_absorbed`,
  `local_escaped`) are zeroed by `lid == 0` followed by `workgroupBarrier()`;
  all invocations (including out-of-bounds tail threads) reach every barrier.
- Bounds check against `u32(frame.viewport.xy)`.
- `dir = camera_ray(pixel)`, state `x = cam_pos.xyz`, `v = dir`,
  `h = cross(x, v)`, `h2 = dot(h, h)`.
- `rs = preset.rs`, `escape_r = frame.params.w`, `coarse_k =
  frame.params.z` (= 0.11), `max_steps = frame.flags.y` (= 96).
- Coarse disk band: `disk_lo = r_isco * 0.97`, `disk_hi = r_out * 1.03`.
- Loop up to `max_steps`:
  - If `step_idx >= max_steps`: mark active and break.
  - `r_curr = length(state.x)`;
    `dt = adaptive_step(r_curr, rs, coarse_k, 0.02, 2.5)`;
    `next = rk4_step(state, h2, rs, dt)`.
  - `r_next = length(next.x)`.
  - If `r_next < 1.01 * rs`: mark absorbed and store `vec4(0,0,0,1)` to HDR.
  - If `r_next > escape_r`: mark escaped and store
    `vec4(sky_color(normalize(next.v)), 1)` to HDR.
  - If `r_curr < 2.4*rs || r_next < 2.4*rs`: mark active, break (strong
    field needs fine integration).
  - Plane crossing: if `y_prev * y_curr <= 0 && y_prev != y_curr`, compute
    `t = -y_prev / (y_curr - y_prev)`, `x_hit = mix(x_prev, next.x, t)`,
    `r_hit = length(x_hit)`; if `disk_lo <= r_hit <= disk_hi`, mark active,
    break.
  - Near-plane safety: `speed = length(state.v)`;
    `r_min = max(min(r_curr, r_next) - 0.5*speed*dt, 2.4*rs)`;
    `accel = 1.5*rs*h2 / r_min^5`;
    `margin = max(0.02*rs, 2.0*accel*dt*dt)` (bounds the curvature bow of
    the segment); `near_plane = abs(y_prev) < margin || abs(y_curr) < margin`;
    compute cylindrical radii `length(xz)` for prev/next and test coarse band
    `disk_lo..disk_hi`; if any in band, mark active, break.
  - `state = next`, `r_curr = r_next`, `step_idx += 1`.
- After the loop each invocation records its outcome locally; active
  invocations take a slot via `atomicAdd(&local_active, 1)` (absorbed/escaped
  add to their local counters). Barrier; `lid == 0` reserves one contiguous
  range with a single global `base_active = atomicAdd(&counters[0], active_count)`
  and adds the local absorbed/escaped totals to `counters[1]` / `counters[2]`
  only when nonzero. Barrier; active invocations write
  `compact_indices[base_active + slot] = gid.y * dims.x + gid.x`.
  This aggregates global atomics per workgroup (one reservation per
  workgroup instead of one per pixel), eliminating millions of contended
  device-wide atomics per frame.

Conservativeness: coarse pass writes final colors only for definitely
absorbed/escaped rays; false positives (extra active rays) are harmless, false
negatives are not. It deliberately uses a wider disk band and near-plane margin
to avoid missing disk intersections between coarse steps. Total classification
counters satisfy `counters[0] + counters[1] + counters[2] == total_pixels`
when compaction is used; `counters[3]` remains 0 (asserted by native test).

`finalize_main` (`@workgroup_size(1)`): reads `active_count =
atomicLoad(&counters[0])`, `area = max(frame.flags.w, 1)`;
writes `dispatch_args.x = max(1, (active_count + area - 1) / area)`, `y=1`,
`z=1`, `pad=0`. At least one workgroup even when active list is empty.

### 7.3 Fine geodesic pass (`shaders/geodesic.wgsl`)

Workgroup size tokens; builtins `global_invocation_id`, `workgroup_id`,
`local_invocation_index`. Bindings: group 0 frame/preset; group 1 binding 0
compact indices, 1 counters, 3 HDR output (no binding 2).

Pixel selection:

- If `frame.flags.x == 1` (compaction):
  `linear = wid.x * frame.flags.w + lid`;
  `active_count = atomicLoad(&counters[0])`; return if `linear >=
  active_count`; `pixel_index = compact_indices[linear]`;
  `px = pixel_index % dims_u.x`, `py = pixel_index / dims_u.x`; bounds check;
  `pixel = clamp(vec2(px,py), 0, dims-1)`.
- Else (direct): bounds check `gid.x < dims_u.x && gid.y < dims_u.y`;
  `px = gid.x`, `py = gid.y`.

Integration:

- `dir = camera_ray(pixel)`; state x=cam_pos, v=dir; h2 from cross as above.
- `rs = preset.rs`, `escape_r = frame.params.w`, `max_steps = frame.flags.z`
  (= 256).
- `color = (0,0,0)`, `transmittance = 1`, `step_idx = 0`.
- Loop up to 256:
  - `r_curr` is carried across iterations (initialized to `length(state.x)`);
    `dt = fine_step(r_curr, rs)` where
    `blend = smoothstep(2*rs, 6*rs, r)`, `k = mix(0.045, 0.16, blend)`,
    `dt = clamp(k*(r - 0.8*rs), 0.004, 3.0)`. The strong-field k stays 0.045
    near the photon sphere; the long weak-field approach/escape legs use the
    larger k and step ceiling to cut step counts.
  - `next = rk4_step(state, h2, rs, dt)`.
  - Disk crossing test `y_prev * y_curr <= 0 && y_prev != y_curr`:
    `t = -y_prev/(y_curr-y_prev)`, `x_hit = mix(state.x, next.x, t)`,
    `r_hit = length(x_hit)`. If `r_isco <= r_hit <= r_out` (exact band, not
    expanded):
    `ray_dir = normalize(next.v)`; `shade = disk_shade(x_hit, ray_dir, r_hit)`;
    `color += transmittance * shade.emission`;
    `transmittance *= (1 - shade.alpha)`;
    if `1 - transmittance > 0.985`: break (opaque enough).
  - `r_next = length(next.x)`:
    - `< 1.01*rs`: captured; break leaving accumulated disk color, no sky.
    - `> escape_r`: `color += transmittance * sky_color(normalize(next.v))`;
      break.
  - `state = next; step_idx += 1`.
- Loop exhaustion: break without adding sky; if no disk was hit the pixel stays
  dark (accumulated disk color before exhaustion is retained).
- Final `textureStore(hdr_out, vec2<i32>(px,py), vec4(color, 1))`.

### 7.4 Asynchronous GPU telemetry (`src/gpu_telemetry.rs`)

`FeatureReport`: `timestamp_query`, `shader_f16`, `subgroups`,
`supports_16x16`, `probe_ran`, `adapter_name`, `backend`.

`SharedGpuState`: `gpu_ms: Option<f32>`, `gpu_is_timestamp: bool`,
`gpu_sample_seq: u64` (incremented on each fresh timestamp sample),
`counters: Option<[u32;4]>`, `features`. Type `SharedGpu =
Rc<RefCell<SharedGpuState>>`.

Ring slots (`ReadbackSlot`): buffer (`MAP_READ | COPY_DST`) + `pending:
Rc<Cell<bool>>`. `take_slot` scans cyclically from `next_slot` for first
non-pending, marks pending, advances `next_slot = (idx+1) % len`; if all slots
are in flight, returns `None` and that sample is skipped (ring size 4).

`TimestampRing`:

- Disabled: no query set/buffers, `period_ns = 1.0`, `enabled() = false`.
- `acquire(tier_index)` records the tier for that staging slot; `map_slot`
  publishes it into `SharedGpuState.gpu_tier_index`.
- Enabled: query set type Timestamp count 2; resolve buffer 16 B
  (`QUERY_RESOLVE | COPY_DST | COPY_SRC`); 4 staging slots of 16 B
  (`MAP_READ | COPY_DST`); `period_ns = queue.get_timestamp_period()`.
- `encode_resolve`: resolve queries `0..2` into resolve buffer, copy 16 B to
  staging slot.
- `map_slot`: async map read 16 B; on success read two LE u64 timestamps,
  `ms = (end.saturating_sub(start) as f32) * period_ns / 1_000_000`; if finite
  set `gpu_ms`, `gpu_is_timestamp = true`, increment `gpu_sample_seq`; always
  unmap and clear pending.

`CounterRing`: 4 slots of 16 B. `encode_copy` copies counters buffer 0..16 to
staging; `map_slot` reads four LE u32 into `shared.counters`.

`ProbeReadback`:

- Query set Timestamp count 4; resolve buffer 32 B; staging buffer 32 B;
  `ProbeState { started, resolved, prefer_16x16: Option<bool> }`.
- `encode_begin` returns false if pending or already started; else marks
  started and returns true.
- `encode_resolve` resolves queries `0..4` and copies 32 B to staging.
- `map(period_ns)`: async map 32 B; on success reads stamps `[s0,s1,s2,s3]`,
  computes `ms8 = (s1-s0)*period/1e6`, `ms16 = (s3-s2)*period/1e6`; sets
  `resolved = true`; if both finite and >0 sets
  `prefer_16x16 = Some(ms16 < ms8 * 0.97)` (16×16 must be **at least 3% faster**
  than 8×8); otherwise `Some(false)`. On map failure sets `Some(false)`.

Probe encoding (`Engine::encode_probe`): on frame index 3, if `probe.encode_begin()`
returns true, runs 4 compact passes: passes 0–1 with compact 8×8 dispatch, passes
2–3 with compact 16×16 dispatch. Each pass clears `counters_buffer`, binds
globals + ray bind group, dispatches. Timestamp query indices: pass 0 beginning
0, pass 1 end 1, pass 2 beginning 2, pass 3 end 3. Thus each pair brackets two
coarse dispatches and includes launch latency consistently. Then resolves
queries. The probe runs after the main frame passes in the same encoder and
temporarily overwrites HDR/counters, but the next frame's compact pass clears
counters and rewrites all active pixels. `poll_probe` runs at the beginning of
a later `render()` when the async decision is ready and switches `active_wg`.

Counter sampling: in engine, only acquired when compaction is enabled and
`frame_index % 15 == 0` (frame index before increment, so frame 0 is sampled).
A counter readback is copied after tonemap/geodesic in the same encoder.

---

## 8. Physics and shader mathematics

Units: `G = c = 1`, lengths in Schwarzschild radius `r_s = 2M` unless a
function takes explicit `rs`. The simulation integrates null geodesics in
Cartesian form. State is `(x, v)` with `v = dx/dlambda`; initial `v = camera
ray direction` (unit length). Conserved specific angular momentum squared:
`h2 = dot(cross(x, v), cross(x, v))` computed once at ray start and held
constant.

### 8.1 Geodesic equations and RK4 (`shaders/ray_common.wgsl`)

Acceleration:

```text
dv/dlambda = -1.5 * r_s * (h^2 / r^5) * x
dx/dlambda = v
```

Shader `acceleration(x, h2, rs)`:

```text
r2 = dot(x, x)
r  = sqrt(r2)
inv_r5 = 1 / max(r2 * r2 * r, 1e-12)
return x * (-1.5 * rs * h2 * inv_r5)
```

This is the Cartesian Binet equation with impact-parameter/angular-momentum
information entering only through `h2`; `h2` is not recomputed during the
step sequence. Comments note the Kerr hook: a future spin-dependent force can
replace `acceleration`/`rk4_step` without changing the compaction/geodesic
pipeline, and `preset.spin_a` is already in the shared uniform.

Classical RK4 step (`rk4_step(state, h2, rs, dt)`) with `x' = v`,
`v' = acceleration(x, h2, rs)`:

```text
k1x = v0                           k1v = a(x0)
k2x = v0 + k1v*(dt/2)              k2v = a(x0 + k1x*(dt/2))
k3x = v0 + k2v*(dt/2)              k3v = a(x0 + k2x*(dt/2))
k4x = v0 + k3v*dt                  k4v = a(x0 + k3x*dt)
next.x = x0 + (k1x + 2k2x + 2k3x + k4x) * (dt/6)
next.v = v0 + (k1v + 2k2v + 2k3v + k4v) * (dt/6)
```

Adaptive step: `dt = clamp(k * (r - 0.8 * r_s), step_min, step_max)`.

- Coarse pass: `k = frame.params.z = COARSE_STEP_K = 0.11`, `step_min = 0.02`,
  `step_max = 2.5`.
- Fine pass: `k = mix(0.045, 0.16, smoothstep(2*rs, 6*rs, r))`,
  `step_min = 0.004`, `step_max = 3.0` (strong-field k remains 0.045;
  weak-field legs coarsen for fewer steps).

Termination thresholds:

- Absorbed / captured: `r_next < 1.01 * r_s`
- Escaped: `r_next > escape_r`, with
  `escape_r = max(camera_dist*1.6, r_out*2.5, 12*r_s)`
- Photon sphere: `1.5 * r_s`
- Critical impact parameter: `1.5 * sqrt(3) * r_s ≈ 2.598076 * r_s`
- Also in Rust: `photon_sphere(rs) = 1.5*rs`,
  `critical_impact_parameter(rs) = 1.5*sqrt(3)*rs`.

Disk crossing (both coarse and fine): detect sign change with
`y_prev * y_curr <= 0.0 && y_prev != y_curr`; linear crossing parameter
`t = -y_prev / (y_curr - y_prev)`; hit position `x_hit = mix(x_prev, x_curr, t)`
(component-wise `prev + (curr - prev)*t`); hit radius `r_hit = length(x_hit)`.
Pure Rust `disk_crossing` returns `Option<f32>` with exact same condition
(returns `None` for both zero or equal values; `t=0` if `y_prev=0`, `t=1` if
`y_curr=0`). `interpolate_hit(prev, curr, t)` mirrors `mix`.

### 8.2 Disk orbital/relativistic factors

- Keplerian orbital speed:
  `beta = clamp(sqrt(rs / (2 * max(r - rs, 1e-4))), 0.0, 0.99)`.
  At `r = 3*rs` (ISCO for rs=1): `beta = 0.5` (0.5c).
- Gravitational redshift factor:
  `alpha = sqrt(max(1 - rs / max(r, 1e-4), 0))`.
- Disk tangent direction in shader: `xz_len = length(x_hit.xz)`;
  `r_hat = normalize(x_hit.x, 0, x_hit.z)` (guarded by `max(xz_len, 1e-5)`);
  `tangent_dir = normalize(cross(WORLD_UP, r_hat))` with guard
  `max(length, 1e-5)`; `beta_vec = tangent_dir * beta`.
- Doppler/combined redshift factor with `ray_dir = normalize(v)` (ray direction
  from camera toward the disk at the hit):
  `g = alpha * sqrt(max(1 - beta^2, 0)) / max(1 + dot(beta_vec, ray_dir), 0.05)`.
  Pure Rust `doppler_factor(rs, r, beta_vec, ray_dir)` uses the same formula
  with denominator clamp `0.05`, numerator `alpha * sqrt(max(1-beta^2,0))`.
  Tests verify approaching `g > static > receding`, ratio
  `(1+beta)/(1-beta)`, product `g_approach * g_recede = alpha^2`, and clamping
  near extreme `beta_vec`.
- Observed disk intensity scaling: `pow(max(g, 1e-5), preset.doppler_exp)`.
  Default `doppler_exp = 4.0` = bolometric intensity (`I_obs = g^4 I_emit`);
  `3.0` = specific intensity at fixed frequency (`I_obs = g^3 I_emit`).
  (UI range 0..6, step 0.1.)
- Emitted temperature profile:
  `r_ratio = max(r_isco / r_safe, 0)`;
  `profile = r_ratio^0.75 * max(1 - sqrt(r_ratio), 0)^0.25`;
  `edge = smoothstep(0, max(inner_fade, 0.001), r_safe - r_isco)`;
  `T_emit = max(t_peak * profile * edge, 1.0)`.
  Peak of the profile is near `(49/36) * r_isco ≈ 1.361 * r_isco` (tested
  within `±0.04 * r_isco` around 1.36 and checks inner edge smoothstep).
  Observed temperature: `T_obs = g * T_emit`.
  Rust `disk_temperature(rs, risco, t_peak, r, inner_fade)` ignores `rs`
  (`let _ = rs;`) and returns the same max(...,1.0).
- Bolometric emitted intensity factor in shader:
  `bol = pow(max(t_emit / max(t_peak, 1.0), 0.0), 4.0)`.
  Rust `bolometric_intensity(t_emit, t_peak) = powi(max(t_emit,0) /
  max(t_peak, 1e-4), 4)` (tests fourth-power scaling, 0 at 0).
- Shader disk radiance:
  `rgb = blackbody_linear(T_obs)`,
  `density = disk_pattern_density(...)`,
  `alpha = clamp(density * 0.85, 0, 1)`,
  `doppler = pow(max(g, 1e-5), doppler_exp)`,
  `gain = 3.5`,
  `radiance = rgb * (bol * doppler * gain)`,
  `DiskShade.emission = radiance * alpha`, `DiskShade.alpha = alpha`.
  Note `emission` already includes opacity; geodesic does
  `color += transmittance * emission` then `transmittance *= (1 - alpha)`.

### 8.3 Blackbody LUT

- `BLACKBODY_LUT_SIZE = 64`, `BLACKBODY_T_MIN = 1000.0`,
  `BLACKBODY_T_MAX = 40000.0`.
- Log-spaced interpolation: `u = ln(clamp(T,1000,40000)/1000) /
  ln(40000/1000)`; `f = clamp(u,0,1)*63`; `i0 = floor(f)`,
  `i1 = min(i0+1, 63)`, `w = f - i0`; linear interpolation between LUT entries.
- Each LUT entry is linear sRGB chromaticity of a Planck blackbody normalized
  so the brightest linear channel is 1; generated from CIE 1931 2° color
  matching functions, 5 nm spectral integration of Planck's law, converted to
  linear sRGB (D65). Table exists byte-for-value in both
  `src/physics.rs::BLACKBODY_LUT` and `shaders/common.wgsl::BLACKBODY_LUT`.
  The parity test parses the WGSL table and asserts all 64×3 entries match
  within `1e-4` and also checks the three constant declarations.
- Endpoints: 1000 K -> `(1.0000, 0.0286, 0.0000)` (deep red); 40000 K ->
  `(0.3445, 0.4800, 1.0000)` (blue-white). Colors transition from deep
  red/orange at low temperatures through warm white near mid-table to blue-white
  at the top. The LUT is log-spaced, so index `i` corresponds to
  `T = 1000 * (40000/1000)^(i/63)` K; e.g. index 31 (≈ 6142 K) is
  `(1.0000, 0.9137, 0.9099)` and index 32 (≈ 6512 K) is
  `(1.0000, 0.9453, 0.9955)`.
- WGSL `blackbody_linear` and Rust `blackbody_lut_position`/`blackbody_lut_sample`/
  `blackbody_lut` mirror each other. `luminance` in WGSL uses Rec.709 weights
  `(0.2126, 0.7152, 0.0722)`.

### 8.4 Procedural disk pattern (`shaders/ray_common.wgsl`)

Goal: Keplerian shear, layered procedural noise periodic in azimuth.

- Clamps: `rs = max(preset.rs, 1e-4)`;
  `r_isco = max(preset.r_isco, 0.5*rs)`; `r_safe = max(r_hit, 1e-4)`;
  `time = frame.params.x`; `phi = atan2(x_hit.z, x_hit.x + 1e-8)` (azimuth);
  `omega = sqrt(0.5 * rs / max(r_safe^3, 1e-6))`;
  `r_ratio = max(r_safe / r_isco, 1e-3)`; `log_r = log(r_ratio)`;
  `r_coord = r_safe / rs`.
- Layer A (slower, larger features):
  `phase_a = phi - omega*time*1.0 + 2.6*log_r`;
  `ang_a = vec3(cos(phase_a), sin(phase_a), 0) * 2.4`;
  `qa = ang_a + vec3(0, 0, r_coord*1.9)`;
  `a1 = value_noise3(qa)`;
  `a2 = value_noise3(qa*2.07 + (13.1,7.3,4.9))`;
  `a3 = value_noise3(qa*4.11 + (5.7,19.3,11.1))`;
  `na = 0.55*a1 + 0.30*a2 + 0.15*a3`.
- Layer B (faster, finer radial streaks):
  `phase_b = phi - omega*time*2.35 + 4.9*log_r`;
  `ang_b = vec3(cos(phase_b), sin(phase_b), 0) * 4.1`;
  `qb = ang_b + vec3(0, 0, r_coord*3.7 + 7.0)`;
  `b1 = value_noise3(qb)`;
  `b2 = value_noise3(qb*2.11 + (3.7,9.1,15.3))`;
  `nb = 0.65*b1 + 0.35*b2`.
- Filaments: `f_a = smoothstep(0.42, 0.78, na)`;
  `f_b = smoothstep(0.48, 0.80, nb)`;
  `filaments = clamp(0.62*f_a + 0.48*f_b, 0, 1)`.
- Radial envelope: `fade_start = max(r_out - 0.8*rs, r_isco)`;
  `fade_end = max(r_out, fade_start + 1e-3)`;
  `outer_fade = 1 - smoothstep(fade_start, fade_end, r_safe)`;
  `inner_edge = smoothstep(0, max(inner_fade, 0.001), r_safe - r_isco)`;
  `radial_env = outer_fade * (0.35 + 0.65*inner_edge)`.
- `density = filaments * radial_env * clamp(preset.disk_density, 0, 2)`,
  then `clamp(density, 0, 1)`.
- Noise primitives: `hash33(p)` fract-based 3D hash; `value_noise3(p)` with
  integer floor corners and smoothstep interpolation `u = f*f*(3-2f)`.

### 8.5 Procedural sky (`shaders/ray_common.wgsl`)

`sky_color(dir)`:

- Normalize direction. Equirectangular grid:
  `u = atan2(d.z, d.x + 1e-8) / TAU + 0.5`;
  `v = acos(clamp(d.y, -1, 1)) / PI`; `uv = (u,v)`.
- Two star layers via `star_layer(uv, cells_x, cells_y, probability,
  brightness, seed)`:
  - Layer A: cells `140 x 70`, probability `0.30`, brightness `1.0`, seed `3.17`
  - Layer B: cells `280 x 140`, probability `0.22`, brightness `0.45`, seed `71.3`
- `star_layer`:
  - `star_gain = clamp(preset.star_density, 0, 2)`; returns black if `<= 0`.
  - `p = uv * (cells_x, cells_y)`; `cell = floor(p)`; evaluates the current
    cell plus an adjacent x/y edge cell only when the fractional coordinate is
    within 0.04 of that edge (jitter <= 0.28 and Gaussian falloff make other
    neighbors negligible).
  - Cell x wrapped: `cx = c.x - floor(c.x / cells_x)*cells_x`;
    `h = hash33(vec3(cx, c.y, seed))`; star exists if `h.x < clamp(prob,0,1)`.
  - `h2 = hash33(vec3(cx, c.y, seed + 19.19))`;
    `jitter = (h2.xy - 0.5) * 0.56`; `center = c + 0.5 + jitter`;
    `delta = p - center`; `falloff = exp(-dot(delta,delta) * 140.0)`;
    `temp = mix(2500.0, 12000.0, h.y)`;
    `mag = (0.25 + 0.75 * h.z^3) * brightness * star_gain`;
    accumulates `star_color(temp) * (falloff * mag)`. `star_color` is a
    piecewise cubic approximation of the blackbody LUT over 2500–12000 K
    (split at 6500 K, max error <0.5%). It avoids dynamically indexing the
    constant LUT inside the star loop, which is pathologically slow on some
    drivers; the disk still uses the exact LUT.
- Milky Way band: `band_normal = normalize((0.42, 0.78, -0.46))`;
  `lat = dot(d, band_normal)`; `band = exp(-(lat*lat)/0.055)`;
  `cloud = value_noise3(d*3.1 + (4.2,1.7,9.3))`;
  `fine = value_noise3(d*8.3 + (11.1,23.4,5.6))`;
  `mw_shape = band * (0.35 + 0.65*cloud) * (0.45 + 0.55*fine)`;
  `mw_tint = mix((0.009,0.011,0.018), (0.016,0.011,0.007), cloud)`;
  `mw = mw_tint * mw_shape`.
- `sky = layer_a + layer_b + mw`, clamped to `[0, 1.5]` per channel.

### 8.6 Bloom (`shaders/bloom.wgsl`)

Separable Gaussian on a half-resolution active region of preallocated
1920×1080 targets.

Constants: `BW = 8`, `BH = 8`, `RADIUS = 6` (7 taps each side, 13-tap kernel),
`RADIUS_U = 6`, `SIGMA = 3.0`, `H_SW = BW + 2*RADIUS_U = 20`, `SH = 8`,
`V_SW = BW = 8`, `V_SH = BH + 2*RADIUS_U = 20`, `TILE_LEN = 160` (20×8).
`var<workgroup> tile: array<vec4<f32>, 160>`.

Both passes use `@workgroup_size(8, 8)`, compute active dims from
`frame.viewport.xy`: `rw,rh = max(dims,1)`, `bw = max(1,(rw+1)/2)`,
`bh = max(1,(rh+1)/2)` (ceil half). Origin = `wid.xy * (8,8)`. Output guard:
`gid.x < bw && gid.y < bh`.

Horizontal:

- Shared-memory fill loop: each of 64 threads handles indices `i = lid.y*8 +
  lid.x; i < 160; i += 64`: `tx = i % 20`, `ty = i / 20`;
  source half-res coordinate `(hx, hy) = (origin_x + tx - 6, origin_y + ty)`,
  clamped to `(max_bx, max_by) = (bw-1, bh-1)`.
- Downsample from full-res HDR source: `fx0 = clamp(2*cx,0,max_x)`,
  `fx1 = clamp(2*cx+1,0,max_x)`, same y (`max_x = rw-1`, `max_y = rh-1`);
  average four texels `(c00+c10+c01+c11)*0.25`.
- Threshold (if `preset.bloom_threshold > 0`):
  `cpos = max(c,0)`, `luma = dot(cpos, (0.2126,0.7152,0.0722))`,
  `k = max(luma - threshold, 0) / max(luma, 1e-4)`, `c = cpos * k`.
- Store `vec4(c,1)` into tile; `workgroupBarrier()`.
- For each output pixel (`out_x = gid.x`, `out_y = gid.y`), sum taps
  `k = -6..6`: weight `w = exp(-0.5*(k/3)^2)`; sample
  `tile[lid.y*20 + (lid.x + 6 + k)]`; `blurred = sum / max(wsum, 1e-4)`
  (wsum is sum of weights, not clamped to 1); store to `dst_tex`.

Vertical:

- Fill loop over 160: `tx = i % 8`, `ty = i / 8`; source coordinate
  `(origin_x + tx, origin_y + ty - 6)` clamped to active half-res
  `(max_bx,max_by)`; loads already-horizontal-blurred source texture
  (`bloom_a`) without downsampling/threshold; stores `tile[ty*8+tx]`.
- Barrier; for output sum `k=-6..6`, sample `tile[(lid.y + 6 + k)*8 + lid.x]`
  with same Gaussian weights/sigma; normalize by `wsum`; store to `dst_tex`
  (`bloom_b`).

Engine dispatches horizontal `hdr_view -> bloom_a` and vertical
`bloom_a -> bloom_b`; bloom workgroup is always `8x8`; active dispatch
`bw = ceil(tw/2)`, `bh = ceil(th/2)`.

### 8.7 Tonemap (`shaders/tonemap.wgsl`)

Bindings: group 0 frame/preset; group 1 hdr texture, bloom texture, linear
sampler. `BLOOM_TARGET = vec2(1920, 1080)`.

Vertex `vs_main`: fullscreen triangle positions `(-1,-1), (3,-1), (-1,3)`
(indexed by vertex index), returns clip position.

Fragment `fs_main(@builtin(position) pos)`:

1. `canvas_size = max(frame.extra.xy, 1)`; `uv = pos.xy / canvas_size`.
2. `render_dims = max(frame.viewport.xy, 1)`;
   `target_dims = max(frame.hdr_target.xy, 1)` (4K);
   `scene_aspect = render_dims.x / render_dims.y`;
   `canvas_aspect = max(frame.extra.z, 1e-4)`.
3. Aspect **cover** mapping (crops scene to fill canvas without stretching):
   - if `canvas_aspect < scene_aspect`:
     `u = 0.5 + (u - 0.5) * (canvas_aspect / scene_aspect)`
   - else:
     `v = 0.5 + (v - 0.5) * (scene_aspect / canvas_aspect)`
   - `scene_uv = (u, v)`.
4. HDR sample: `px = scene_uv * render_dims - (0.5,0.5)`;
   `cpx = clamp(px, 0, render_dims - 1)`;
   `uv_target = (cpx + 0.5) / target_dims`;
   `hdr = textureSampleLevel(hdr_tex, linear_sampler, uv_target, 0).rgb`.
   This maps the active tier region to the top-left `render_dims` of the
   preallocated 4K target.
5. Bloom sample: `bloom_dims = max(floor(render_dims * 0.5), 1)`;
   `bpx = scene_uv * bloom_dims - 0.5`; `cbpx = clamp(bpx, 0, bloom_dims-1)`;
   `buv = (cbpx + 0.5) / BLOOM_TARGET`;
   `bloom = textureSampleLevel(bloom_tex, linear_sampler, buv, 0).rgb`.
6. Combine: `combined = hdr + bloom * preset.bloom_intensity`;
   `exposed = max(combined * preset.exposure, 0)`.
7. ACES fitted curve:
   `numerator = exposed * (2.51*exposed + 0.03)`;
   `denominator = exposed * (2.43*exposed + 0.59) + 0.14`;
   `color = clamp(numerator / max(denominator, 1e-5), 0, 1)`.
8. If `frame.extra.w < 0.5` (swapchain is **not** sRGB), manually encode
   linear -> sRGB:
   `lo = c * 12.92`;
   `hi = 1.055 * pow(c, 1/2.4) - 0.055`;
   `t = step(0.0031308, c)`;
   `color = clamp(mix(lo, hi, t), 0, 1)`.
   If swapchain is sRGB (`extra.w = 1.0`), skip manual conversion because the
   hardware target performs linear-to-sRGB encoding.
9. Return `vec4(color, 1)`.

### 8.8 Camera ray generation (`shaders/ray_common.wgsl`)

For pixel coordinate `pixel` (pixel centers at `gid + 0.5`):

```text
dims = frame.viewport.xy
ndc = (pixel + 0.5) / dims * 2 - 1
sx = ndc.x * cam_right.w * cam_up.w       # tan_half_fov * aspect
sy = -ndc.y * cam_right.w                 # flip to match top-left texture rows
dir = normalize(cam_forward.xyz + cam_right.xyz*sx + cam_up.xyz*sy)
```

`cam_up.w` carries aspect ratio; `cam_right.w` carries `tan(vertical FOV/2)`.
The negative `sy` flips NDC Y because WebGPU texture rows start at the top.

---

## 9. Tests and validation

### 9.1 Host unit tests (`cargo test --lib` — 60 tests currently)

- `physics`: photon sphere, critical impact parameter, adaptive step scaling and
  clamping, disk crossing edge cases (including zero y), interpolation exactness,
  Keplerian beta at ISCO/near horizon, gravitational alpha, Doppler beaming
  approach/recede/clamping/finite near horizon, temperature profile/edge/peak
  (peak around 1.36 r_isco), fourth-power bolometric intensity, LUT sampling
  finite/clamped, and **WGSL common LUT/constants parity** (parses
  `shaders/common.wgsl`).
- `adaptive`: 8-tier resolution ordering/labels/60 fps targets, default tier 0,
  paced interval quantization keeping non-60 Hz displays ≥50 fps and capping
  bogus overestimates, high-refresh paced GPU-budget budgeting, display-period
  jitter tolerance, startup median-robust GPU fit jump (including straight to
  4K and warmup-spike rejection), GPU-sample waiting, floor clamp, one-tier
  upward stepping with headroom, one-tier downward stepping on sustained
  presented-frame load, frame-pacing downgrade with low GPU time, severe frame
  fast downgrade, noisy GPU spike rejection with healthy pacing, single-frame
  spike rejection, alternating dropped-frame detection, hysteresis/stable
  no-upgrade, trial upgrade without GPU timing, failed-upgrade backoff, GPU
  timestamp stall fallback and recovery, floor stability, manual mode
  telemetry/reset, search cancellation, pause handling, and invalid-sample
  ignoring.
- `camera`: default pose frames origin, orthonormal basis after orbits, pitch
  clamps, zoom clamps and pinch direction/invalid inputs, reset returns to
  default pose.
- `preset`: 64-byte layout and offsets, default baseline values, sanitize keeps
  spin reserved and disk ordered.
- `layout`: FrameUniforms 144 B/offsets; DispatchArgs 16 B/offsets; 4K target
  ceiling and bloom half-resolution relation.
- `workgroup`: dispatch coverage for non-divisible resolutions, exact expected
  dispatch tuples, bounds/tail pixel guard, compact dispatch args, dense linear
  IDs, tier pixel count <= MAX_PIXELS, workgroup limit probe requires all
  dimensions.
- `shaders`: Naga validation of compact/geodesic 8×8 and 16×16, bloom, tonemap;
  no unreplaced `{{WG_X}}` tokens.

### 9.2 Native offscreen pipeline test (`tests/native_render.rs`)

Mirrors engine resource layout with both 8×8 and 16×16 pipelines always built
and an offscreen `Rgba8UnormSrgb` output target. Uses Vulkan backend only;
requests a high-performance adapter with no surface and `force_fallback_adapter
= false`. If no adapter, prints `skipping native pipeline test: no Vulkan
adapter available` and returns successfully. Request device with
`Features::empty()`, default limits.

`render_frame` builds `FrameUniforms` with default `OrbitCamera` pose at
`preset.camera_distance`, `extra = [tw, th, aspect, 1.0]` (1.0 means no manual
sRGB because output target is sRGB), `params = [time, 0, 0.11, escape]`,
`flags = [use_compaction, 96, 256, wg.area()]`. Encodes the same pass sequence
(compaction with clear/finalize/indirect, or direct with clear), bloom, tonemap,
copies output texture and 16-byte counters to mapped buffers, waits via
`device.poll(Maintain::Wait)`. Note GPU readback blocking is test-only; engine
never blocks.

Image stats use average RGB `(r+g+b)/3` per pixel: `nonblack` = lum > 8,
`bright` = lum > 128, `max` = max channel, `mean` = average lum. PPMs written to
`/tmp/opencode/`.

Assertions:

- 480p (`TIERS[3]`, 854×480) compaction 8×8, time 1.5:
  `max > 32`, `nonblack > 1000`,
  `counters[0]+counters[1]+counters[2] == 854*480 = 409,920`,
  `counters[3] == 0`; writes `blackhole_854x480.ppm`.
- Same tier compaction 16×16: `max > 32` and counter conservation.
- 240p (`TIERS[1]`, 426×240) direct 8×8, time 1.5: `max > 32`,
  `nonblack > 500`; writes `blackhole_426x240.ppm`.
- 1080p (`TIERS[6]`, 1920×1080) compaction 8×8 (test calls the compaction
  path explicitly even though the runtime bypasses it): `max > 32`; writes
  `blackhole_1920x1080.ppm`.

The test can be slow on software Vulkan because it allocates 4K HDR + 1080p
bloom targets and renders several tiers including 1080p. Keep `/tmp/opencode`
available.

---

## 10. Deployment (`.github/workflows/deploy.yml`)

Triggers: push to `main`, or `workflow_dispatch`. Permissions: `contents:
read`, `pages: write`, `id-token: write`. Concurrency group `pages`,
`cancel-in-progress: false`.

Build job (`ubuntu-latest`):

1. `actions/checkout@v7` (comment notes v6.0.3+ required for SHA-256 Git object
   format repositories).
2. `dtolnay/rust-toolchain@stable` with target `wasm32-unknown-unknown`.
3. `Swatinem/rust-cache@v2` workspaces `. -> target`.
4. `taiki-e/install-action@v2` with `tool: trunk`.
5. `trunk build --release --public-url ./`.
6. `touch dist/.nojekyll`.
7. `actions/configure-pages@v5`.
8. `actions/upload-pages-artifact@v3` path `dist`.

Deploy job needs build, environment `github-pages`, `actions/deploy-pages@v4`.

No external network asset requests at runtime: all shader sources embedded via
`include_str!`, LUT/stars procedural/embedded, JS/WASM/CSS hashed and bundled by
Trunk with relative public URL.

---

## 11. Known limitations and pitfalls

Known limitations (also in README):

- Schwarzschild only; Kerr spin (`spin_a`) is a reserved uniform/interface hook
  and forced zero. No rotating frame dragging.
- Thin disk with no vertical thickness, no self-shadowing, no full radiative
  transfer beyond local blackbody + Doppler/gravitational factors.
- Geodesic state is `f32` (precision drift near photon sphere; accuracy bounded
  near horizon and after long integration).
- Photon ring aliases at lowest tiers (`144p`–`360p`); adaptive ladder intended
  to move capable devices higher.
- Without GPU timestamp support upward discovery uses trial resolution steps
  after a stable interval because paced frame intervals cannot reveal spare GPU
  headroom directly; frame pacing and GPU overruns still trigger downward steps.
- `SHADER_F16` and `SUBGROUP` are probed/requested/reported but unused by
  shader fast paths.
- Bloom fixed half-resolution target and one separable radius; tuned for clean
  core glow, not physical lens bloom.
- The procedural sky uses a piecewise-cubic approximation of the blackbody LUT
  for star colors (2500–12000 K, split at 6500 K, max error <0.5%) and prunes
  star-cell neighbors to the current cell plus edge cells within 0.04 cell.
  Disk colors still use the exact LUT.
- Coarse compaction is retained and validated by native tests, but all
  supported tiers currently bypass it because direct adaptive fine integration
  is faster and more accurate; threshold is `MAX_PIXELS`.
- Coarse classification is conservative by design; false positives cost work,
  false negatives are correctness bugs. Never tighten disk margins or
  near-plane margins without validating counter conservation/image coverage.
- Probe only times the compact classification pass (two compact dispatches per
  workgroup variant), not geodesic or full frame. It requires frame index 3 to
  be actually presented; if that frame is skipped due to surface error, probe
  may not run.
- `disk_thickness`, `pad0`, `pad1`, `spin_a`, `cam_forward.w`, `target.zw`,
  `HALF_PI`, `DISK_NORMAL` are reserved/defined but not used in current math.

Common pitfalls / rules:

1. **Never bind `dispatch_args` to the geodesic pipeline.** WebGPU forbids a
   buffer being both storage and the source of `dispatch_workgroups_indirect`
   in the same dispatch. Keep binding 2 only in compact/finalize.
2. **Keep Rust/WGSL uniform layouts byte-identical.** `FrameUniforms` 144 B,
   `BlackHolePreset` 64 B, `DispatchArgs` 16 B. If you add/change a field,
   update `src/layout.rs` or `src/preset.rs`, `shaders/common.wgsl`, the
   `FrameUniforms` construction in `src/engine.rs` (and `tests/native_render.rs`
   if fields change), and layout tests.
3. **Rust `FrameUniforms.target` corresponds to WGSL `hdr_target`.** Do not
   rename one side alone.
4. **Blackbody LUT must stay in sync** between `src/physics.rs` and
   `shaders/common.wgsl`; the parity test catches drift. Keep constants
   `BLACKBODY_LUT_SIZE = 64`, `T_MIN = 1000.0`, `T_MAX = 40000.0` exact
   declarations the test greps for.
5. **Tier table is duplicated intentionally**: `src/adaptive.rs::TIERS` and
   the `<option>` list in `index.html` must stay aligned in order/labels/values;
   tests assert labels/throughput/indices. If you change tiers, update tests,
   README table, and `DEFAULT_TIER`/`MAX_TIER` if needed.
6. **`index.html` element IDs and `index.html`/`style.css` class names are
   part of the Rust DOM contract** (`ui.rs`, `platform.rs`). Renaming an ID or
   removing an element makes startup fail with a `missing ...` JS error or
   silently breaks controls.
7. **Shader `{{WG_X}}`/`{{WG_Y}}` tokens** must remain in compact/geodesic
   workgroup_size declarations so both 8×8 and 16×16 modules generate and Naga
   validates.
8. **Only alter `COMPACTION_BYPASS_PIXELS` in `src/engine.rs`** to change the
   crossover; do not hardcode a second threshold in shaders/UI. Current value
   `MAX_PIXELS` (4K); comparison is strict `>`, so every supported tier
   bypasses compaction and only resolutions above 4K would compact.
9. **Coarse vs fine constants differ** (coarse k .11 from uniforms with step
   range .02–2.5; fine k blends .045 → .16 via `smoothstep(2rs, 6rs, r)` in
   geodesic with range .004–3.0; coarse max steps 96, fine max 256). Keep Rust
   constants (`engine.rs`) and shader behavior aligned; `tests/native_render.rs`
   duplicates the hardcoded 0.11/96/256 frame values and pass sequencing.
10. **`doppler_exp` changes require `preset.sanitize()`** (app does this); UI
    clamps 0..6, shader reads preset value. `spin_a` must stay zero.
11. **Color encoding condition is inverted from intuition**: `frame.extra.w =
    1.0` for sRGB swapchain (shader skips manual sRGB; GPU encodes), `0.0` for
    non-sRGB swapchain (shader manually encodes). Preserve this when changing
    surface format selection or tonemap.
12. **Timestamps/counters/rings are lock-free-style async**: never introduce
    synchronous `map_async`/wait in `src/engine.rs` or `app.rs`; ring slots
    skipped when still pending is intentional. `SharedGpu` is single-threaded
    `Rc<RefCell<_>>` (wasm).
13. **Feature requesting**: if a device request with optional features fails,
    engine retries with `TIMESTAMP_QUERY` alone (when available) and then
    `Features::empty()`; keep this fallback so browsers without optional
    f16/subgroup still run while preserving GPU timestamps when possible. 16×16 pipelines require both
    hardware limits and timestamp support.
14. **Selected surface format**: prefer sRGB; keep `config.present_mode = Fifo`
    and latency 2 for the pacing/telemetry assumptions.
15. **`ctx`/wasm-only files** (`engine`, `app`, `gpu_telemetry`, `ui`, `input`,
    `platform`) are not compiled on host; keep host tests from referencing them.
16. **Time and UI timing**: simulation time is wall time × `TIME_SCALE` 2.0;
    app pause gap >200 ms calls `controller.on_pause()` and discards transient
    timing; UI changes are applied before sampling in `tick()` so manual tier
    takes effect immediately. DOM updates run at the start of every rAF from
    `UiSnapshot` at the paced 60 fps cadence before simulation pacing, never
    inside the render tick, and canvas size is read from the resize-published
    cell (no per-frame layout queries).
17. **Test output dir**: native test writes `/tmp/opencode/*.ppm`; ensure it
    exists and do not commit those artifacts.

---

## 12. Change recipes

- **Change mechanical/physics constants**: update `shaders/ray_common.wgsl`
  (and/or `compact.wgsl`/`geodesic.wgsl`), update matching Rust formula in
  `src/physics.rs` + tests, update `README.md` if behavior/spec changes, run
  `cargo test` and if possible native render test.
- **Add/change a preset uniform field**: update `BlackHolePreset` in both
  `src/preset.rs` and `shaders/common.wgsl` (same order/size 64 B or update
  layout tests if size changes), update `default_preset()`/`sanitize()` tests,
  and use it in shader. Remember `engine.rs` uploads `bytes_of(preset)`.
- **Add/change frame uniform / pass metadata**: update `FrameUniforms` struct
  + default in `src/layout.rs`, WGSL struct in `common.wgsl`, construction in
  `engine.rs::render` (and native test if needed), layout tests, and shader
  reads. Keep 16-byte rows.
- **Change adaptive ladder/controller**: update `TIERS`/constants in
  `src/adaptive.rs`, `index.html` options/labels and selected default,
  `src/ui.rs`/`src/app.rs` snapshot/timer wiring as needed, tests, README and
  docs tables. Preserve the single `on_frame_sample(frame_ms, gpu_ms)` API and
  the UI/controller separation (`UiSnapshot` + paced 60 fps `Ui::refresh` before simulation pacing).
- **Add a pass/binding**: update `src/layout.rs` constants, `src/engine.rs`
  layouts/bind groups/pipelines/dispatch, `tests/native_render.rs` mirror,
  WGSL bindings, Naga tests pass automatically, verify native validation.
- **Change workgroup sizing/probe**: update `src/workgroup.rs`,
  `src/shaders.rs` token use, `engine.rs` probe and pipeline creation,
  native test if resource build changes. Preserve 3% threshold and
  capability + timestamp gating.
- **Change DOM/control behavior**: update `index.html`, `style.css` if
  visual, `src/ui.rs` bindings/state/sync, `src/app.rs` handling, and any
  telemetry text formatting.
- **Change deployment/build**: `Trunk.toml`, `Cargo.toml`, workflow,
  `index.html` assets, verify `trunk build --release --public-url ./` and
  relative asset paths; keep no external runtime fetches.
