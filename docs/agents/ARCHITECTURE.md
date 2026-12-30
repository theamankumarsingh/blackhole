# Architecture Writeup

This document is the runtime/wiring companion to [`../../AGENTS.md`](../../AGENTS.md).
Read it before changing `src/app.rs`, `src/engine.rs`, `src/ui.rs`,
`src/input.rs`, `src/platform.rs`, `index.html`, or `style.css`.

## 1. Module boundaries

The crate is split into two compilation surfaces:

- **Host-testable pure modules** (`src/lib.rs` unconditional `pub mod`):
  `adaptive`, `camera`, `layout`, `physics`, `preset`, `shaders`, `workgroup`.
  They have no WebGPU/DOM dependency (except `shaders::tests` uses Naga as a
  dev-dependency). `cargo test --lib` compiles and tests these on the host.
- **WebAssembly-only runtime** (`#[cfg(target_arch = "wasm32")] mod`): `app`,
  `engine`, `gpu_telemetry`, `input`, `platform`, `ui`. These bind the DOM,
  request the GPU device, and drive the `requestAnimationFrame` loop.

`src/lib.rs` exports a `wasm_bindgen(start)` function that spawns
`app::run()` on the wasm local task queue. If `run()` returns an error, it logs
the error with `web_sys::console::error_1` and calls
`platform::show_unsupported(None)`.

Because host modules are part of the public library, `tests/native_render.rs`
can reuse `layout`, `preset`, `shaders`, `adaptive`, `camera`, and `workgroup`
to reproduce the engine's GPU pipeline on a native Vulkan adapter.

## 2. Startup and failure paths

Normal startup (`app::run`):

1. `console_error_panic_hook::set_once()`.
2. Check `navigator.gpu` via `platform::webgpu_available()` (using
   `js_sys::Reflect` so it does not rely on unstable `web-sys` bindings). If
   missing: show the default unsupported overlay and return `Ok(())`.
3. Look up `#viewport` canvas; missing canvas returns a JS error string.
   Pre-resize the canvas with max dimension 8192 (before the device limit is
   known).
4. Build `BlackHolePreset::default()` (rs=1, r_isco=3, r_out=12, t_peak=11000,
   doppler_exp=4, camera_distance=20, etc.).
5. Await `Engine::new(canvas, &preset)`. On error: console-warn
   `blackhole init failed: {error}`, show unsupported overlay with
   `init_error_detail(&error)`, return `Ok(())`.
6. Log one console info line containing adapter/backend feature report.
7. Create `Rc<RefCell<OrbitCamera>>` from `preset.camera_distance`, bind pointer
   and wheel input, install `ResizeObserver` + window resize handlers publishing
   canvas size into a shared `Rc<Cell<(u32, u32)>>`, resize canvas using the
   actual device `max_texture_dimension_2d`, build `Ui` and its shared
   `UiState`/`UiSnapshot` handles, clone `SharedGpu`.
8. Construct `App`, wrap in `Rc<RefCell<_>>`, create the rAF closure, request the
   first frame, and `mem::forget(holder)` (intentional page-lifetime event-loop
   closure cycle).

Failure UI:

- `platform::show_unsupported(detail)` sets the thread-local `HALTED` flag,
  optionally updates `#unsupported-detail`, and removes `hidden` from
  `#unsupported`.
- The rAF closure stops scheduling future frames once `is_halted()` is true,
  and `App::frame` also early-returns when halted.
- Device lost has a dedicated callback installed in `Engine::new`:
  `show_device_lost()` shows `"The graphics device was lost. Reload the page to
  try again."`
- `init_error_detail(error)` returns adapter/hardware-acceleration guidance when
  the lowercased error contains `"adapter"`, otherwise
  `"WebGPU could not start on this device. {error}"`.

`Engine::new` init failures can come from surface creation, missing adapter,
device request failure, missing surface formats, incompatible surface config,
or `pop_error_scope().await` reporting a validation error. Optional feature
request failure is not fatal: it retries with `Features::empty()`.

## 3. DOM/UI contract

`index.html` owns all IDs the Rust code looks up. Keep IDs and expected element
types in sync with `src/ui.rs`.

- Canvas: `#viewport` (`HtmlCanvasElement`)
- HUD: brand + GitHub link (`https://github.com/theamankumarsingh/blackhole`)
- Footer left: `#telemetry-toggle` button (`aria-expanded`,
  `aria-controls="telemetry"`), `#telemetry` panel hidden by default with
  text nodes `#telemetry-tier`, `#telemetry-workgroup`,
  `#telemetry-compaction`, `#telemetry-gpu`, `#telemetry-fps`
- Footer right: `#performance-mode` button (`ADAPTIVE PERFORMANCE` /
  `MANUAL PERFORMANCE`), `#performance-config` value showing `<tier label>` in
  adaptive mode, `#tier-select` select with 8 resolution options values `0..7`
  matching `TIERS`, selected `0`, hidden in adaptive and visible in manual mode
- Overlay: `#unsupported` hidden `role="alert"`, text `#unsupported-detail`
- `<noscript>` fallback

`Ui::new` binds plain DOM listeners through closures stored in `Ui._closures`.
`UiState` carries desired values plus one-shot dirty flags:

| Field | Default | Meaning |
| --- | --- | --- |
| `adaptive_performance` | true | Adaptive quality controller enabled |
| `manual_tier` | 0 | Selected tier for manual mode |
| `telemetry_enabled` | false | Show telemetry rows/update them |
| `adaptive_dirty` / `tier_dirty` | false | One-shot change flags |

The game loop consumes dirty flags at the start of `App::tick` and clears them,
so the app loop remains the single writer of controller/preset/camera state.
DOM updates are decoupled from the render tick: the app writes a copyable
`UiSnapshot` (tier index, adaptive flag, workgroup/probe, counters, GPU EMA,
live-timestamp flag, measured FPS) into a shared cell. `Ui::refresh`
runs at the start of every rAF after display-period estimation and before
simulation pacing, refreshing at the paced 60 fps cadence using the same 3 ms
jitter tolerance as the simulation gate. Its `TelemetryView` caches all element
references at startup, syncs footer controls and telemetry only when values
change, and switches `performance-config` vs `tier-select` visibility with
adaptive mode. Footer status color (`data-fps`) is white when adaptive/stable,
flashes green/yellow on resolution up/down jumps, red at the 144p floor below
50 fps, and green/yellow/red in manual mode based on meeting 50–60+ fps.

## 4. Input and camera data flow

`input::bind_camera(canvas, Rc<RefCell<OrbitCamera>>)` installs:

- `pointerdown`: ignore non-left mouse, prevent default, record
  `(pointer_id -> client_x/client_y)`, call `setPointerCapture`.
- `pointermove`: if one tracked pointer, orbit by delta in CSS px; if two (or
  more), compute pinch distance relative to the other tracked pointer; both
  prevent default.
- `pointerup`, `pointercancel`, `lostpointercapture`: remove pointer.
- `wheel`: prevent default; normalize delta mode (1 -> ×16, 2 -> ×400, else ×1)
  before calling `OrbitCamera::wheel_delta`.

`OrbitCamera` keeps target and live pose separate:

- Target changed by input immediately.
- Live pose eased each tick with `t = 1 - exp(-14*dt)`; distance eased in log
  space; `dt` clamped to `[0, 0.1]`.
- Pitch clamped ±1.35 rad; distance clamped [4, 80] `r_s`; yaw wrapped into
  `[-TAU, TAU]` to preserve f32 precision on long sessions.
- Pose basis: position
  `[d*cos(pitch)*sin(yaw), d*sin(pitch), d*cos(pitch)*cos(yaw)]`; forward
  points to origin; right = normalize(cross(forward, +Y)); up = cross(right,
  forward); FOV is vertical 45°, `tan_half_fov_y = tan(22.5°) = 0.41421356`.
- Camera reset resets targets, not the live pose; the render loop eases back.

`FrameUniforms` receives camera position in `cam_pos.xyz`, camera basis in
`cam_right/up/forward`, `tan_half_fov_y` in `cam_right.w`, aspect in `cam_up.w`.
Camera update happens before render each presented tick.

## 5. App loop and pacing

`App` owns `Engine`, shared camera, `AdaptiveController`, `BlackHolePreset`,
`Ui`/`UiState`, canvas/shared GPU/max canvas dimension, input/resize closures
(keep-alive), and timing/telemetry counters.

Timing fields: `start_ms`, `last_render_ms`, `last_raf_ms`, display-refresh
estimator fields (`display_period_ms`, `display_min_ms`, `display_samples`,
`has_display_period`), `last_gpu_seq`, `frames_in_window`, `window_start_ms`,
`measured_fps`, `pending_sweep`, plus `canvas_size: Rc<Cell<(u32, u32)>>`
shared with resize handlers. `AdaptiveController` is created with
`set_gpu_timing_available(engine.timestamps_enabled())`.

`frame(now_ms)`:

- If halted, return.
- Estimate display refresh period from rAF deltas (minimum over a 60-rAF
  window; first delta/higher-refresh change adopted immediately) and pass it to
  `controller.set_display_period_ms()`.
- Call `ui.refresh(controller.expected_frame_interval_ms(), now_ms)` at the
  paced 60 fps cadence before simulation pacing, so UI updates are prioritized.
- Initialize timing anchors on first call.
- `interval = controller.expected_frame_interval_ms()`; `gate = max(interval - 3, 0)`.
  Display-aware tick selection keeps the engine near 60 fps and never paces
  below 50 fps when a faster cadence exists.
- Skip tick until `now - last_render >= gate`, absorbing timestamp jitter up to 3 ms.
- `tick(now_ms)` does the work; outer closure reschedules rAF if not halted.

`tick(now_ms)` sequence:

1. Compute `raw_dt_ms` and `paused_gap` (> 200 ms). Update `last_render_ms`.
2. Apply UI dirty flags to controller/preset/camera before sampling:
   `adaptive_dirty` sets adaptive performance and `pending_sweep = enabled`;
   `tier_dirty` selects manual tier and clears pending sweep; Doppler and reset
   are applied as before.
3. Snapshot shared GPU telemetry: `(seq, gpu_ms, gpu_is_timestamp,
   gpu_tier_index)`. `timestamps_working` = timestamp feature enabled &&
   `gpu_is_timestamp` && sequence > 0.
4. Sampling:
   - Pause gap: `controller.on_pause()`, resync last GPU seq.
   - If adaptive performance and `pending_sweep`, call `controller.start_sweep()`
     and clear pending. Startup discovery begins at 144p; with usable GPU
     timestamps it takes a median of several samples and jumps once to a
     conservative fitting resolution, otherwise it enters trial upgrades.
     Continuous monitoring uses rolling presented-frame load detection and
     one-tier transitions with health holdoffs and backoff.
   - Consume a fresh GPU sample only when `gpu_sample_seq` advanced AND
     `gpu_tier_index == current_index` (stale old-tier timestamps after tier
     transitions are filtered). Feed `controller.on_frame_sample(raw_dt_ms,
     gpu_sample)` every tick; no transition skip frames are needed.
5. Camera `update(dt_seconds)` where `dt_seconds` is 0.016 on pause gap else
   clamp raw dt to [0.001, 0.1] s; extract pose.
6. Read cached `(canvas_w, canvas_h)` from the resize handlers. No per-frame
   layout queries or canvas backing writes occur in the render loop.
7. Simulation `time_seconds = max((now - start_ms)/1000 * 2.0, 0.0)`.
8. `engine.render(pose, &preset, tier, canvas_w, canvas_h, time_seconds)`.
   `Skipped` publishes snapshot and returns before frame counters; hard error
   shows unsupported overlay and returns.
9. Presented frame counters + FPS window (500 ms).
10. Publish `UiSnapshot`; the next paced-cadence `ui.refresh()` syncs controls
    and telemetry only on changes. The render tick never touches DOM nodes.

Telemetry labels are built in `ui.rs::TelemetryView::sync`:
`"<label>  (ADAPTIVE|MANUAL)"`, workgroup with thread count and `, probed`
after probe ran, compaction percentage/total or bypass/sampling, GPU time with
timestamp/estimate source, integer FPS.

## 6. Engine frame graph

`Engine` owns all GPU resources and bind groups; it pre-allocates:

- HDR `3840x2160 Rgba16Float` texture/view, `STORAGE_BINDING | TEXTURE_BINDING`
- Two `1920x1080 Rgba16Float` bloom textures/views (A and B)
- Uniform buffers frame (144 B) and preset (64 B)
- Storage buffers: compact indices (`MAX_PIXELS * 4` = 33,177,600 B), counters
  (16 B), dispatch args (16 B, also `INDIRECT`)
- Six bind groups: globals, ray, geodesic, bloom H, bloom V, tonemap

Pipelines:

- `compact_8` + `finalize` from the 8×8 compact module (finalize uses
  `@workgroup_size(1)` so the token has no effect on it)
- `geodesic_8`
- optional `compact_16` + `geodesic_16` when hardware supports 16×16 **and**
  timestamps are enabled
- `bloom_h`, `bloom_v`
- `tonemap` render pipeline with surface color format

One render call:

1. Adopt workgroup probe decision if ready (else keep 8×8).
2. Resize surface if canvas size changed.
3. Build frame uniforms (including escape radius and flags), write frame and
   preset buffers.
4. Acquire surface texture; handle Lost/Outdated/Timeout/Other as
   `Skipped`, OOM as error.
5. Acquire async timestamp staging slot. If compaction path is active and frame
   index % 15 == 0, acquire counter staging slot.
6. Encode:
   - **Compaction path** (`tw*th > MAX_PIXELS`, above 4K): clear counters;
     pass 1 compact dispatch on active workgroup (workgroup-aggregated
     counters); pass 2 finalize `(1,1,1)`; pass 3 geodesic indirect dispatch at
     offset 0. Timestamp start write on compact pass.
   - **Direct path** (`tw*th <= MAX_PIXELS`, all supported tiers 0–7 currently selected):
     geodesic direct 2D dispatch. Timestamp start write on geodesic pass.
   - Bloom H `(ceil(tw/2), ceil(th/2))` with workgroup 8×8, then bloom V.
   - Tonemap render pass draws fullscreen triangle to swapchain, timestamp end
     write attached.
7. Copy counters (if slot) and resolve timestamps (if slot) into staging.
8. If frame index == 3 and probe exists, append probe encoding (4 compact passes
   timed in two pairs; clears counters each pass; resolves probe queries).
9. Submit, present.
10. Async `map_async` for timestamp/counter slots (and probe map on frame 3).

Compaction path avoids re-dispatching expensive fine integration for rays the
coarse classifier resolved as definitely absorbed or escaped in the weak field.
Direct path avoids finalize/indirect overhead at low resolutions.

## 7. Customizing guidance

- Add a runtime feature by updating pure modules/data layouts first, then
  shader sources, then engine resources, then native test mirror, then run host
  and native tests.
- Keep `src/engine.rs` and `tests/native_render.rs` structurally aligned; the
  native test is the integration check that catches bind group/layout mistakes
  (validation happens even if rendering is slow).
- Do not allocate textures per tier change; tier changes update uniforms and
  active viewport only.
- Do not use synchronous GPU readbacks in wasm runtime; only the native test
  blocks on `device.poll`.
