//! Application startup, pacing and the requestAnimationFrame loop.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::JsCast;
use web_sys::HtmlCanvasElement;

use crate::adaptive::{AdaptiveController, PACE_TOLERANCE_MS, TARGET_FRAME_MS};
use crate::camera::OrbitCamera;
use crate::engine::{Engine, RenderStatus};
use crate::gpu_telemetry::SharedGpu;
use crate::input::{self, CameraInput};
use crate::platform::{self, ResizeHandles};
use crate::preset::BlackHolePreset;
use crate::ui::{Ui, UiSnapshot, UiState};

/// Simulation time runs a little faster than wall time so the inner disk
/// completes an orbit in roughly twenty seconds.
const TIME_SCALE: f64 = 2.0;
const FPS_WINDOW_MS: f64 = 500.0;
const PAUSE_GAP_MS: f64 = 200.0;

fn init_error_detail(error: &str) -> String {
    if error.to_ascii_lowercase().contains("adapter") {
        "This browser could not provide a compatible WebGPU adapter. Check that WebGPU and hardware acceleration are enabled.".to_string()
    } else {
        format!("WebGPU could not start on this device. {error}")
    }
}

pub struct App {
    engine: Engine,
    camera: Rc<RefCell<OrbitCamera>>,
    controller: AdaptiveController,
    preset: BlackHolePreset,
    ui: Ui,
    ui_state: Rc<RefCell<UiState>>,
    ui_snapshot: Rc<RefCell<UiSnapshot>>,
    shared_gpu: SharedGpu,
    canvas_size: Rc<Cell<(u32, u32)>>,
    _input: CameraInput,
    _resize: ResizeHandles,

    start_ms: f64,
    last_render_ms: f64,
    last_raf_ms: f64,
    display_period_ms: f32,
    display_min_ms: f32,
    display_samples: u32,
    has_display_period: bool,
    last_gpu_seq: u64,
    frames_in_window: u32,
    window_start_ms: f64,
    measured_fps: f32,
    pending_sweep: bool,
}

impl App {
    #[allow(clippy::too_many_arguments)]
    fn new(
        engine: Engine,
        camera: Rc<RefCell<OrbitCamera>>,
        input: CameraInput,
        resize: ResizeHandles,
        ui: Ui,
        ui_state: Rc<RefCell<UiState>>,
        ui_snapshot: Rc<RefCell<UiSnapshot>>,
        shared_gpu: SharedGpu,
        preset: BlackHolePreset,
        canvas_size: Rc<Cell<(u32, u32)>>,
    ) -> Self {
        let mut controller = AdaptiveController::new();
        controller.set_gpu_timing_available(engine.timestamps_enabled());
        Self {
            engine,
            camera,
            controller,
            preset,
            ui,
            ui_state,
            ui_snapshot,
            shared_gpu,
            canvas_size,
            _input: input,
            _resize: resize,
            start_ms: -1.0,
            last_render_ms: -1.0,
            last_raf_ms: -1.0,
            display_period_ms: 1000.0 / 60.0,
            display_min_ms: f32::INFINITY,
            display_samples: 0,
            has_display_period: false,
            last_gpu_seq: 0,
            frames_in_window: 0,
            window_start_ms: -1.0,
            measured_fps: 0.0,
            pending_sweep: true,
        }
    }

    /// Estimate the display refresh period from rAF timestamps. The outer rAF
    /// callback runs on every display refresh even when the pacing gate skips
    /// a render, so the minimum delta over a short window is the refresh period.
    fn update_display_period(&mut self, now_ms: f64) {
        if self.last_raf_ms >= 0.0 {
            let delta = (now_ms - self.last_raf_ms) as f32;
            if delta.is_finite() && (2.0..=250.0).contains(&delta) {
                if !self.has_display_period {
                    self.display_period_ms = delta;
                    self.display_min_ms = delta;
                    self.display_samples = 0;
                    self.has_display_period = true;
                } else if delta < self.display_period_ms * 0.92 {
                    // The window moved to a higher-refresh display.
                    self.display_period_ms = delta;
                    self.display_min_ms = delta;
                    self.display_samples = 0;
                } else {
                    if delta < self.display_min_ms {
                        self.display_min_ms = delta;
                    }
                    self.display_samples += 1;
                    if self.display_samples >= 60 {
                        self.display_period_ms = self.display_min_ms.clamp(2.0, 250.0);
                        self.display_min_ms = f32::INFINITY;
                        self.display_samples = 0;
                    }
                }
            }
        }
        self.last_raf_ms = now_ms;
        if self.has_display_period {
            self.controller
                .set_display_period_ms(self.display_period_ms);
        }
    }

    /// Pacing gate. Called once per rAF tick.
    fn frame(&mut self, now_ms: f64) {
        if platform::is_halted() {
            return;
        }
        // The renderer is locked to a 60 fps target. Estimate the display
        // period first, then refresh DOM UI at the paced cadence before the
        // simulation pacing gate so UI updates remain prioritized and
        // responsive.
        self.update_display_period(now_ms);
        self.ui
            .refresh(self.controller.expected_frame_interval_ms() as f64, now_ms);
        if self.start_ms < 0.0 {
            self.start_ms = now_ms;
            self.window_start_ms = now_ms;
        }
        let interval_ms = self.controller.expected_frame_interval_ms() as f64;
        // Small tolerance absorbs rAF timestamp jitter and display cadence
        // quantization while keeping the engine locked near 60 fps.
        let gate = (interval_ms - PACE_TOLERANCE_MS as f64).max(0.0);
        if self.last_render_ms >= 0.0 && now_ms - self.last_render_ms < gate {
            return;
        }
        self.tick(now_ms);
    }

    fn tick(&mut self, now_ms: f64) {
        let raw_dt_ms = if self.last_render_ms >= 0.0 {
            (now_ms - self.last_render_ms).max(0.001)
        } else {
            TARGET_FRAME_MS as f64
        };
        let paused_gap = raw_dt_ms > PAUSE_GAP_MS;
        self.last_render_ms = now_ms;

        // Apply UI changes before sampling so a manual tier takes effect now.
        let (adaptive_dirty, adaptive_enabled, tier_dirty, manual_tier) = {
            let mut s = self.ui_state.borrow_mut();
            (
                std::mem::take(&mut s.adaptive_dirty),
                s.adaptive_performance,
                std::mem::take(&mut s.tier_dirty),
                s.manual_tier,
            )
        };
        if adaptive_dirty {
            self.controller.set_adaptive_performance(adaptive_enabled);
            self.pending_sweep = adaptive_enabled;
        }
        if tier_dirty {
            self.controller.select_manual_tier(manual_tier);
            self.pending_sweep = false;
        }

        let (seq, gpu_ms, gpu_is_timestamp, gpu_tier_index) = {
            let state = self.shared_gpu.borrow();
            (
                state.gpu_sample_seq,
                state.gpu_ms,
                state.gpu_is_timestamp,
                state.gpu_tier_index,
            )
        };
        let timestamps_enabled = self.engine.timestamps_enabled();
        let timestamps_working = timestamps_enabled && gpu_is_timestamp && seq > 0;

        if paused_gap {
            // Tab was backgrounded or the thread stalled. Discard the sample.
            self.controller.on_pause();
            self.last_gpu_seq = seq;
        } else {
            if self.controller.adaptive_performance() && self.pending_sweep {
                self.controller.start_sweep();
                self.pending_sweep = false;
            }
            let fresh_gpu = if seq != self.last_gpu_seq {
                self.last_gpu_seq = seq;
                if gpu_is_timestamp && gpu_tier_index == Some(self.controller.current_index()) {
                    gpu_ms
                } else {
                    None
                }
            } else {
                None
            };
            // GPU timestamps are tagged with the tier that produced them, so
            // stale old-tier samples are filtered above and no settle-frame
            // skipping is needed after transitions.
            let gpu_sample = if timestamps_enabled { fresh_gpu } else { None };
            let _ = self
                .controller
                .on_frame_sample(raw_dt_ms as f32, gpu_sample);
        }

        let dt_seconds = if paused_gap {
            0.016
        } else {
            (raw_dt_ms / 1000.0).clamp(0.001, 0.1) as f32
        };
        let pose = {
            let mut camera = self.camera.borrow_mut();
            camera.update(dt_seconds);
            camera.pose()
        };

        // Read the size published by ResizeObserver/window handlers instead of
        // forcing a synchronous layout on every frame.
        let (canvas_w, canvas_h) = self.canvas_size.get();
        let time_seconds = (((now_ms - self.start_ms) / 1000.0) * TIME_SCALE).max(0.0) as f32;
        let tier = self.controller.current();
        let status = self
            .engine
            .render(pose, &self.preset, tier, canvas_w, canvas_h, time_seconds);
        match status {
            Ok(RenderStatus::Presented) => {}
            Ok(RenderStatus::Skipped) => {
                self.publish_snapshot(timestamps_working);
                return;
            }
            Err(error) => {
                platform::show_unsupported(Some(&init_error_detail(&error)));
                return;
            }
        }

        self.frames_in_window += 1;
        if now_ms - self.window_start_ms >= FPS_WINDOW_MS {
            let elapsed = (now_ms - self.window_start_ms).max(1.0);
            self.measured_fps = self.frames_in_window as f32 * 1000.0 / elapsed as f32;
            self.frames_in_window = 0;
            self.window_start_ms = now_ms;
        }
        self.publish_snapshot(timestamps_working);
    }

    fn publish_snapshot(&self, timestamps_working: bool) {
        let (probe_ran, counters, gpu_is_timestamp, gpu_seq) = {
            let shared = self.shared_gpu.borrow();
            (
                shared.features.probe_ran,
                shared.counters,
                shared.gpu_is_timestamp,
                shared.gpu_sample_seq,
            )
        };
        let live_timestamp = self.engine.timestamps_enabled()
            && gpu_is_timestamp
            && gpu_seq > 0
            && timestamps_working;
        let workgroup = self.engine.active_workgroup();
        let tier_index = self.controller.current_index();
        let adaptive_performance = self.controller.adaptive_performance();
        let gpu_ema_ms = self.controller.ema_gpu_ms();
        // Submission fps is not the whole story: WebGPU can accept frames
        // faster than the GPU finishes them, especially on Safari. When live
        // GPU timing is available, cap the reported fps by GPU throughput so
        // telemetry and status color reflect actual responsiveness.
        let mut reported_fps = self.measured_fps;
        if live_timestamp {
            if let Some(ms) = gpu_ema_ms {
                if ms.is_finite() && ms > 0.0 {
                    reported_fps = reported_fps.min(1000.0 / ms);
                }
            }
        }
        let mut snap = self.ui_snapshot.borrow_mut();
        snap.tier_index = tier_index;
        snap.adaptive_performance = adaptive_performance;
        snap.workgroup = workgroup;
        snap.probe_ran = probe_ran;
        snap.counters = counters;
        snap.gpu_ema_ms = gpu_ema_ms;
        snap.timestamps_working = live_timestamp;
        snap.measured_fps = reported_fps;
    }
}

pub async fn run() -> Result<(), wasm_bindgen::JsValue> {
    console_error_panic_hook::set_once();

    if !platform::webgpu_available() {
        platform::show_unsupported(None);
        return Ok(());
    }

    let canvas: HtmlCanvasElement = platform::by_id("viewport")
        .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing viewport canvas"))?;
    let _ = platform::resize_canvas(&canvas, 8192);

    let preset = BlackHolePreset::default();
    let engine = match Engine::new(canvas.clone(), &preset).await {
        Ok(engine) => engine,
        Err(error) => {
            web_sys::console::warn_1(&wasm_bindgen::JsValue::from_str(&format!(
                "blackhole init failed: {error}"
            )));
            platform::show_unsupported(Some(&init_error_detail(&error)));
            return Ok(());
        }
    };

    {
        let shared = engine.shared();
        let state = shared.borrow();
        let f = &state.features;
        web_sys::console::info_1(&wasm_bindgen::JsValue::from_str(&format!(
            "blackhole gpu: adapter={} backend={} timestamp_query={} shader_f16={} subgroups={} workgroup16_capable={}",
            f.adapter_name, f.backend, f.timestamp_query, f.shader_f16, f.subgroups, f.supports_16x16
        )));
    }

    let camera = Rc::new(RefCell::new(OrbitCamera::new(preset.camera_distance)));
    let input = input::bind_camera(&canvas, camera.clone())?;
    let max_canvas_dimension = Rc::new(Cell::new(engine.max_canvas_dimension()));
    let canvas_size = Rc::new(Cell::new((1u32, 1u32)));
    let resize = platform::install_resize_handlers(
        &canvas,
        max_canvas_dimension.clone(),
        canvas_size.clone(),
    )?;
    let dims = platform::resize_canvas(&canvas, max_canvas_dimension.get());
    canvas_size.set(dims);
    let ui = Ui::new()?;
    let ui_state = ui.state();
    let ui_snapshot = ui.snapshot();
    let shared_gpu = engine.shared();

    let app = App::new(
        engine,
        camera,
        input,
        resize,
        ui,
        ui_state,
        ui_snapshot,
        shared_gpu,
        preset,
        canvas_size,
    );
    let app = Rc::new(RefCell::new(app));
    type FrameClosure = Closure<dyn FnMut(f64)>;
    type FrameHolder = Rc<RefCell<Option<FrameClosure>>>;
    let holder: FrameHolder = Rc::new(RefCell::new(None));

    let app_cb = app.clone();
    let holder_cb = holder.clone();
    let closure = Closure::<dyn FnMut(f64)>::new(move |now: f64| {
        {
            let mut app = app_cb.borrow_mut();
            app.frame(now);
        }
        if !platform::is_halted() {
            if let Some(cb) = holder_cb.borrow().as_ref() {
                let _ = platform::window().request_animation_frame(cb.as_ref().unchecked_ref());
            }
        }
    });
    *holder.borrow_mut() = Some(closure);

    let window = platform::window();
    if let Some(cb) = holder.borrow().as_ref() {
        window.request_animation_frame(cb.as_ref().unchecked_ref())?;
    }
    // The closure and holder form a deliberate page-lifetime cycle.
    std::mem::forget(holder);
    Ok(())
}
