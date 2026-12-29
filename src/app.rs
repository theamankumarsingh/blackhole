//! Application startup, pacing and the requestAnimationFrame loop.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::JsCast;
use web_sys::HtmlCanvasElement;

use crate::adaptive::AdaptiveController;
use crate::camera::OrbitCamera;
use crate::engine::{Engine, RenderStatus, COMPACTION_BYPASS_PIXELS};
use crate::gpu_telemetry::SharedGpu;
use crate::input::{self, CameraInput};
use crate::platform::{self, ResizeHandles};
use crate::preset::BlackHolePreset;
use crate::ui::{Ui, UiState};
use crate::workgroup::pixels;

/// Simulation time runs a little faster than wall time so the inner disk
/// completes an orbit in roughly twenty seconds.
const TIME_SCALE: f64 = 2.0;
const FPS_WINDOW_MS: f64 = 500.0;
const TELEMETRY_INTERVAL_MS: f64 = 250.0;
const PAUSE_GAP_MS: f64 = 200.0;
const FALLBACK_EMA_ALPHA: f32 = 0.10;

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
    canvas: HtmlCanvasElement,
    shared_gpu: SharedGpu,
    max_canvas_dimension: Rc<Cell<u32>>,
    _input: CameraInput,
    _resize: ResizeHandles,

    start_ms: f64,
    last_render_ms: f64,
    rendered_frames: u64,
    ema_fallback_ms: Option<f32>,
    last_gpu_seq: u64,
    skip_gpu_samples: u8,
    frames_in_window: u32,
    window_start_ms: f64,
    measured_fps: f32,
    last_ui_update_ms: f64,
}

impl App {
    #[allow(clippy::too_many_arguments)]
    fn new(
        engine: Engine,
        canvas: HtmlCanvasElement,
        camera: Rc<RefCell<OrbitCamera>>,
        input: CameraInput,
        resize: ResizeHandles,
        ui: Ui,
        ui_state: Rc<RefCell<UiState>>,
        shared_gpu: SharedGpu,
        preset: BlackHolePreset,
        max_canvas_dimension: Rc<Cell<u32>>,
    ) -> Self {
        Self {
            engine,
            camera,
            controller: AdaptiveController::new(),
            preset,
            ui,
            ui_state,
            canvas,
            shared_gpu,
            max_canvas_dimension,
            _input: input,
            _resize: resize,
            start_ms: -1.0,
            last_render_ms: -1.0,
            rendered_frames: 0,
            ema_fallback_ms: None,
            last_gpu_seq: 0,
            skip_gpu_samples: 0,
            frames_in_window: 0,
            window_start_ms: -1.0,
            measured_fps: 0.0,
            last_ui_update_ms: -1.0,
        }
    }

    /// Pacing gate. Called once per rAF tick.
    fn frame(&mut self, now_ms: f64) {
        if platform::is_halted() {
            return;
        }
        if self.start_ms < 0.0 {
            self.start_ms = now_ms;
            self.window_start_ms = now_ms;
            self.last_ui_update_ms = now_ms;
        }
        let tier = self.controller.current();
        let interval_ms = 1000.0 / tier.fps as f64;
        // Small tolerance absorbs rAF timestamp jitter on 60 Hz displays.
        let gate = (interval_ms - 3.0).max(0.0);
        if self.last_render_ms >= 0.0 && now_ms - self.last_render_ms < gate {
            return;
        }
        self.tick(now_ms);
    }

    fn tick(&mut self, now_ms: f64) {
        let raw_dt_ms = if self.last_render_ms >= 0.0 {
            (now_ms - self.last_render_ms).max(0.001)
        } else {
            1000.0 / self.controller.current().fps as f64
        };
        let paused_gap = raw_dt_ms > PAUSE_GAP_MS;
        self.last_render_ms = now_ms;

        // Apply UI changes before sampling so a manual tier takes effect now.
        let (auto_dirty, auto_opt, tier_dirty, manual_tier, doppler_dirty, doppler_exp, reset) = {
            let mut s = self.ui_state.borrow_mut();
            (
                std::mem::take(&mut s.auto_dirty),
                s.auto_optimize,
                std::mem::take(&mut s.tier_dirty),
                s.manual_tier,
                std::mem::take(&mut s.doppler_dirty),
                s.doppler_exp,
                std::mem::take(&mut s.reset_requested),
            )
        };
        if auto_dirty {
            self.controller.set_auto_optimize(auto_opt);
            self.ema_fallback_ms = None;
            self.skip_gpu_samples = 0;
        }
        if tier_dirty {
            self.controller.select_manual_tier(manual_tier);
            self.ema_fallback_ms = None;
            self.skip_gpu_samples = 2;
        }
        if doppler_dirty {
            self.preset.doppler_exp = doppler_exp;
            self.preset.sanitize();
        }
        if reset {
            self.camera.borrow_mut().reset();
        }

        let (seq, gpu_ms, gpu_is_timestamp) = {
            let state = self.shared_gpu.borrow();
            (state.gpu_sample_seq, state.gpu_ms, state.gpu_is_timestamp)
        };
        let timestamps_enabled = self.engine.timestamps_enabled();
        let timestamps_working = timestamps_enabled && gpu_is_timestamp && seq > 0;

        if !paused_gap {
            let transitioned = if timestamps_working {
                if seq != self.last_gpu_seq {
                    self.last_gpu_seq = seq;
                    if self.skip_gpu_samples > 0 {
                        self.skip_gpu_samples -= 1;
                        None
                    } else {
                        gpu_ms.and_then(|ms| self.controller.on_gpu_sample(ms))
                    }
                } else {
                    None
                }
            } else if timestamps_enabled && seq == 0 && self.rendered_frames < 12 {
                // Give the first timestamp readback a few frames to arrive
                // before falling back to the EMA estimator.
                None
            } else {
                let dt_ms = raw_dt_ms.clamp(0.1, 250.0) as f32;
                let ema = match self.ema_fallback_ms {
                    Some(previous) => {
                        previous * (1.0 - FALLBACK_EMA_ALPHA) + dt_ms * FALLBACK_EMA_ALPHA
                    }
                    None => dt_ms,
                };
                self.ema_fallback_ms = Some(ema);
                if self.skip_gpu_samples > 0 {
                    self.skip_gpu_samples -= 1;
                    None
                } else {
                    self.controller.on_gpu_sample(ema)
                }
            };
            if transitioned.is_some() {
                self.ema_fallback_ms = None;
                self.skip_gpu_samples = 2;
            }
        } else {
            // Tab was backgrounded or the thread stalled. Discard the sample.
            self.ema_fallback_ms = None;
            self.skip_gpu_samples = 0;
            self.last_gpu_seq = seq;
        }

        self.ui.sync_controls(self.controller.current_index());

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

        let (canvas_w, canvas_h) =
            platform::resize_canvas(&self.canvas, self.max_canvas_dimension.get());
        let time_seconds = (((now_ms - self.start_ms) / 1000.0) * TIME_SCALE).max(0.0) as f32;
        let tier = self.controller.current();
        let status = self
            .engine
            .render(pose, &self.preset, tier, canvas_w, canvas_h, time_seconds);
        match status {
            Ok(RenderStatus::Presented) => {}
            Ok(RenderStatus::Skipped) => return,
            Err(error) => {
                platform::show_unsupported(Some(&init_error_detail(&error)));
                return;
            }
        }

        self.rendered_frames = self.rendered_frames.wrapping_add(1);
        self.frames_in_window += 1;
        if now_ms - self.window_start_ms >= FPS_WINDOW_MS {
            let elapsed = (now_ms - self.window_start_ms).max(1.0);
            self.measured_fps = self.frames_in_window as f32 * 1000.0 / elapsed as f32;
            self.frames_in_window = 0;
            self.window_start_ms = now_ms;
        }

        if now_ms - self.last_ui_update_ms >= TELEMETRY_INTERVAL_MS {
            self.last_ui_update_ms = now_ms;
            self.update_telemetry(timestamps_working);
        }
    }

    fn update_telemetry(&self, timestamps_working: bool) {
        if !self.ui_state.borrow().telemetry_enabled {
            return;
        }
        let tier = self.controller.current();
        let mode = if self.controller.auto_optimize() {
            "AUTO"
        } else {
            "MANUAL"
        };
        let tier_text = format!("{}  ({mode})", tier.label);

        let wg = self.engine.active_workgroup();
        let shared = self.shared_gpu.borrow();
        let workgroup_text = if shared.features.probe_ran {
            format!("{wg}  ({} threads, probed)", wg.area())
        } else {
            format!("{wg}  ({} threads)", wg.area())
        };
        let compaction_text = if pixels(tier.width, tier.height) <= COMPACTION_BYPASS_PIXELS {
            "Bypassed at this tier".to_string()
        } else if let Some(c) = shared.counters {
            let active = c[0];
            let total = c[0].saturating_add(c[1]).saturating_add(c[2]);
            if total > 0 {
                format!(
                    "{:.1}% active  ({} of {} rays)",
                    active as f32 * 100.0 / total as f32,
                    active,
                    total
                )
            } else {
                "Sampling".to_string()
            }
        } else {
            "Sampling".to_string()
        };
        let live_timestamp = self.engine.timestamps_enabled()
            && shared.gpu_is_timestamp
            && shared.gpu_sample_seq > 0
            && timestamps_working;
        drop(shared);

        let gpu_text = match self.controller.ema_gpu_ms() {
            Some(ms) if live_timestamp => format!("{ms:.2} ms  (GPU timestamp)"),
            Some(ms) => format!("{ms:.2} ms  (EMA fallback)"),
            None => "Waiting for sample".to_string(),
        };
        let fps_text = format!("{:.0}", self.measured_fps);
        self.ui.update_telemetry(
            &tier_text,
            &workgroup_text,
            &compaction_text,
            &gpu_text,
            &fps_text,
        );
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
    let resize = platform::install_resize_handlers(&canvas, max_canvas_dimension.clone())?;
    let _ = platform::resize_canvas(&canvas, max_canvas_dimension.get());
    let ui = Ui::new()?;
    let ui_state = ui.state();
    let shared_gpu = engine.shared();

    let app = App::new(
        engine,
        canvas,
        camera,
        input,
        resize,
        ui,
        ui_state,
        shared_gpu,
        preset,
        max_canvas_dimension,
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
