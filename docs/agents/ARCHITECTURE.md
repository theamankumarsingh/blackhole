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
   and wheel input, install `ResizeObserver` + window resize handlers, resize
   canvas using the actual device `max_texture_dimension_2d`, build the `Ui`
   and shared `UiState` handle, clone `SharedGpu`.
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
types in sync with `src/ui.rs` and `src/platform.rs`.

- Canvas: `#viewport` (`HtmlCanvasElement`)
- Drawer: `#settings-toggle` (button), `#drawer-close` (button),
  `#drawer-backdrop` (div), `#settings-drawer` (aside; class `drawer` or
  `drawer open`; `aria-hidden`)
- Auto toggle: `#auto-optimize` checkbox, checked by default
- Tier select: `#tier-select` with 16 `<option>` values `0..15`, labels matching
  `TIERS`, selected value 12, disabled initially because auto is on
- Telemetry toggle: `#telemetry-toggle`; panel `#telemetry` hidden by default;
  text nodes `#telemetry-tier`, `#telemetry-workgroup`,
  `#telemetry-compaction`, `#telemetry-gpu`, `#telemetry-fps`
- Experimental: `#doppler-exp` number input min 0 max 6 step 0.1 value 4.0;
  `#spin-a` disabled placeholder min 0 max 0.998 step 0.01 value 0.00
- Buttons: `#reset-view`
- Overlay: `#unsupported` hidden `role="alert"`, text `#unsupported-detail`
- `<noscript>` fallback

`Ui::new` binds plain DOM listeners through closures stored in `Ui._closures`.
`UiState` carries desired values plus one-shot dirty flags:

| Field | Default | Meaning |
| --- | --- | --- |
| `auto_optimize` | true | Auto quality controller enabled |
| `manual_tier` | 12 | Selected tier for manual mode |
| `telemetry_enabled` | false | Show telemetry rows/update them |
| `doppler_exp` | 4.0 | Experimental Doppler exponent |
| `drawer_open` | false | Drawer visual state |
| `reset_requested` | false | One-shot camera reset |
| `auto_dirty` / `tier_dirty` / `doppler_dirty` | false | One-shot change flags |

The game loop consumes dirty flags at the start of `App::tick` and clears them,
so the app loop remains the single writer of controller/preset/camera state.
`Ui::sync_controls(tier_index)` runs every tick and reflects controller tier,
auto checkbox/select disabled state, and telemetry visibility back to the DOM
only when changed. Event handlers also update immediate visual state where
needed (e.g. select disabled on auto toggle).

Drawer accessibility state (`platform::set_drawer_open`) sets class, drawer
`aria-hidden`, toggle `aria-expanded`, and backdrop `hidden`.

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

Timing fields: `start_ms`, `last_render_ms`, `rendered_frames`,
`ema_fallback_ms`, `last_gpu_seq`, `skip_gpu_samples`, `frames_in_window`,
`window_start_ms`, `measured_fps`, `last_ui_update_ms`.

`frame(now_ms)`:

- If halted, return.
- Initialize timing anchors on first call.
- `interval = 1000 / current_tier.fps`; `gate = max(interval - 3, 0)`. Skip tick
  until `now - last_render >= gate`. This lets a 30 fps tier render on every
  other 60 Hz rAF and absorbs timestamp jitter up to 3 ms.
- `tick(now_ms)` does the work; outer closure reschedules rAF if not halted.

`tick(now_ms)` sequence:

1. Compute `raw_dt_ms` and `paused_gap` (> 200 ms). Update `last_render_ms`.
2. Apply UI dirty flags to controller/preset/camera before sampling controller
   (so a manual tier change takes effect on this frame and resets adaptation
   state).
3. Snapshot shared GPU telemetry. Determine `timestamps_working` =
   timestamp feature enabled && `gpu_is_timestamp` && sequence > 0.
4. Feed controller:
   - Timestamp mode: only feed when `gpu_sample_seq` advanced; skip if
     `skip_gpu_samples > 0` (set by tier changes/transitions to avoid old-tier
     timing samples), else `controller.on_gpu_sample(ms)`.
   - Startup grace: if timestamps enabled but no sample yet and
     `rendered_frames < 12`, wait instead of falling back.
   - Fallback mode: clamp raw interval to [0.1, 250] ms, smooth with a 0.10 EMA,
     feed that EMA (subject to skip counter). Fallback cannot see GPU headroom,
     only paced frame interval/stalls.
   - Pause gap: discard sample, clear fallback EMA/skip, resync last GPU seq.
   - Any transition: clear fallback EMA and set skip=2.
5. `ui.sync_controls(current_index)`.
6. Camera `update(dt_seconds)` where `dt_seconds` is 0.016 on pause gap else
   clamp raw dt to [0.001, 0.1] s; extract pose.
7. Resize swapchain canvas to CSS size × DPR (clamped [1, 2], then texture
   dimension limit) on every tick via `platform::resize_canvas`.
8. Simulation `time_seconds = max((now - start_ms)/1000 * 2.0, 0.0)`.
9. `engine.render(pose, &preset, tier, canvas_w, canvas_h, time_seconds)`.
   `Skipped` returns before frame counters; hard error shows unsupported overlay
   and returns.
10. Presented frame counters + FPS window (500 ms).
11. Telemetry DOM text update throttled to 250 ms and only when enabled.

Telemetry labels are built in `App::update_telemetry`:
`"<label>  (AUTO|MANUAL)"`, workgroup with thread count and `, probed` after
probe ran, compaction percentage/total or bypass/sampling, GPU time with
timestamp/fallback source, integer FPS.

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
   - **Direct path** (`tw*th <= MAX_PIXELS`, all tiers 0–15 currently selected):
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
