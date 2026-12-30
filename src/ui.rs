//! Footer bindings and an independent UI refresh loop.
//!
//! DOM work never runs inside the simulation render tick. The app publishes a
//! small snapshot and the UI refreshes at the fixed 60 fps simulation cadence
//! before simulation pacing, writing only values that changed.

use std::cell::{Cell, RefCell};
use std::rc::Rc;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::JsCast;
use web_sys::{Element, Event, EventTarget, HtmlElement, HtmlSelectElement};

use crate::adaptive::{DEFAULT_TIER, MIN_GOOD_FPS, TIERS};
use crate::engine::COMPACTION_BYPASS_PIXELS;
use crate::platform;
use crate::workgroup::{pixels, WorkgroupSize, WG_8X8};

#[derive(Clone, Debug)]
pub struct UiState {
    pub adaptive_performance: bool,
    pub manual_tier: usize,
    pub telemetry_enabled: bool,
    pub adaptive_dirty: bool,
    pub tier_dirty: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            adaptive_performance: true,
            manual_tier: DEFAULT_TIER,
            telemetry_enabled: false,
            adaptive_dirty: false,
            tier_dirty: false,
        }
    }
}

/// Cheap copyable snapshot published by the render loop for the UI refresh.
#[derive(Clone, Copy, Debug)]
pub struct UiSnapshot {
    pub tier_index: usize,
    pub adaptive_performance: bool,
    pub workgroup: WorkgroupSize,
    pub probe_ran: bool,
    pub counters: Option<[u32; 4]>,
    pub gpu_ema_ms: Option<f32>,
    pub timestamps_working: bool,
    pub measured_fps: f32,
}

impl Default for UiSnapshot {
    fn default() -> Self {
        Self {
            tier_index: DEFAULT_TIER,
            adaptive_performance: true,
            workgroup: WG_8X8,
            probe_ran: false,
            counters: None,
            gpu_ema_ms: None,
            timestamps_working: false,
            measured_fps: 0.0,
        }
    }
}

const FPS_FLASH_MS: f64 = 700.0;

struct TelemetryView {
    performance_mode: HtmlElement,
    performance_config: HtmlElement,
    tier_select: HtmlSelectElement,
    telemetry_toggle: HtmlElement,
    rows: [Element; 5],
    synced_tier: usize,
    synced_adaptive: bool,
    synced_telemetry: bool,
    synced_fps_tier: usize,
    synced_fps_adaptive: bool,
    fps_state: &'static str,
    flash_state: &'static str,
    flash_until_ms: f64,
    last_mode: String,
    last_config: String,
    last_rows: [String; 5],
}

impl TelemetryView {
    fn new() -> Result<Self, wasm_bindgen::JsValue> {
        let performance_mode = platform::by_id::<HtmlElement>("performance-mode")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing performance-mode"))?;
        let performance_config = platform::by_id::<HtmlElement>("performance-config")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing performance-config"))?;
        let tier_select = platform::by_id::<HtmlSelectElement>("tier-select")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing tier-select"))?;
        let telemetry_toggle = platform::by_id::<HtmlElement>("telemetry-toggle")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing telemetry-toggle"))?;
        let mut rows = Vec::with_capacity(5);
        for id in [
            "telemetry-tier",
            "telemetry-workgroup",
            "telemetry-compaction",
            "telemetry-gpu",
            "telemetry-fps",
        ] {
            rows.push(
                platform::by_id::<Element>(id)
                    .ok_or_else(|| wasm_bindgen::JsValue::from_str(&format!("missing {id}")))?,
            );
        }
        let rows: [Element; 5] = rows
            .try_into()
            .map_err(|_| wasm_bindgen::JsValue::from_str("missing telemetry rows"))?;
        Ok(Self {
            performance_mode,
            performance_config,
            tier_select,
            telemetry_toggle,
            rows,
            synced_tier: DEFAULT_TIER,
            synced_adaptive: true,
            synced_telemetry: false,
            synced_fps_tier: DEFAULT_TIER,
            synced_fps_adaptive: true,
            fps_state: "",
            flash_state: "",
            flash_until_ms: 0.0,
            last_mode: String::new(),
            last_config: String::new(),
            last_rows: std::array::from_fn(|_| String::new()),
        })
    }

    fn write_row(&mut self, index: usize, text: String) {
        if self.last_rows[index] != text {
            self.rows[index].set_text_content(Some(&text));
            self.last_rows[index] = text;
        }
    }

    fn apply_fps_state(&mut self, desired: &'static str) {
        if self.fps_state != desired {
            self.performance_config
                .set_attribute("data-fps", desired)
                .ok();
            self.tier_select.set_attribute("data-fps", desired).ok();
            self.fps_state = desired;
        }
    }

    fn sync(&mut self, snap: &UiSnapshot, state: &UiState, now_ms: f64) {
        let tier_index = snap.tier_index.min(TIERS.len() - 1);
        if self.synced_tier != tier_index {
            self.tier_select.set_value(&tier_index.to_string());
            self.synced_tier = tier_index;
        }

        let mode_text = if snap.adaptive_performance {
            "ADAPTIVE PERFORMANCE"
        } else {
            "MANUAL PERFORMANCE"
        };
        if self.last_mode != mode_text {
            self.performance_mode.set_text_content(Some(mode_text));
            self.last_mode = mode_text.to_string();
        }
        let config_text = TIERS[tier_index].label.to_string();
        if self.last_config != config_text {
            self.performance_config.set_text_content(Some(&config_text));
            self.last_config = config_text;
        }

        if self.synced_adaptive != snap.adaptive_performance {
            platform::set_hidden("performance-config", !snap.adaptive_performance);
            platform::set_hidden("tier-select", snap.adaptive_performance);
            self.performance_mode
                .set_attribute(
                    "aria-pressed",
                    if snap.adaptive_performance {
                        "true"
                    } else {
                        "false"
                    },
                )
                .ok();
            self.synced_adaptive = snap.adaptive_performance;
        }
        if self.synced_telemetry != state.telemetry_enabled {
            self.telemetry_toggle
                .set_attribute(
                    "aria-expanded",
                    if state.telemetry_enabled {
                        "true"
                    } else {
                        "false"
                    },
                )
                .ok();
            platform::set_hidden("telemetry", !state.telemetry_enabled);
            self.synced_telemetry = state.telemetry_enabled;
        }

        let tier = &TIERS[tier_index];
        // The engine always targets 60 fps; 50 fps is the minimum acceptable
        // delivered rate. A small tolerance avoids flicker right at the edge.
        let fps_known = snap.measured_fps > 0.0;
        let meets_target = snap.measured_fps + 0.5 >= MIN_GOOD_FPS;
        let desired_state = if snap.adaptive_performance {
            if self.synced_fps_adaptive {
                if tier_index > self.synced_fps_tier {
                    self.flash_state = "good";
                    self.flash_until_ms = now_ms + FPS_FLASH_MS;
                } else if tier_index < self.synced_fps_tier {
                    self.flash_state = "warn";
                    self.flash_until_ms = now_ms + FPS_FLASH_MS;
                }
            }
            if tier_index == 0 && fps_known && !meets_target {
                // On the lowest resolution with no headroom left, stay red.
                self.flash_state = "";
                "bad"
            } else if !self.flash_state.is_empty() && now_ms < self.flash_until_ms {
                self.flash_state
            } else {
                self.flash_state = "";
                ""
            }
        } else {
            self.flash_state = "";
            self.flash_until_ms = 0.0;
            if !fps_known {
                ""
            } else if meets_target {
                "good"
            } else if tier_index == 0 {
                "bad"
            } else {
                "warn"
            }
        };
        self.apply_fps_state(desired_state);
        self.synced_fps_tier = tier_index;
        self.synced_fps_adaptive = snap.adaptive_performance;

        if !state.telemetry_enabled {
            return;
        }

        let mode = if snap.adaptive_performance {
            "ADAPTIVE"
        } else {
            "MANUAL"
        };
        let tier_text = format!("{}  ({mode})", tier.label);

        let workgroup_text = if snap.probe_ran {
            format!(
                "{}  ({} threads, probed)",
                snap.workgroup,
                snap.workgroup.area()
            )
        } else {
            format!("{}  ({} threads)", snap.workgroup, snap.workgroup.area())
        };

        let compaction_text = if pixels(tier.width, tier.height) <= COMPACTION_BYPASS_PIXELS {
            "Bypassed at this tier".to_string()
        } else if let Some(c) = snap.counters {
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

        let gpu_text = match snap.gpu_ema_ms {
            Some(ms) if snap.timestamps_working => format!("{ms:.2} ms  (GPU timestamp)"),
            Some(ms) => format!("{ms:.2} ms  (EMA estimate)"),
            None => "Waiting for sample".to_string(),
        };
        let fps_text = format!("{:.0}", snap.measured_fps);

        self.write_row(0, tier_text);
        self.write_row(1, workgroup_text);
        self.write_row(2, compaction_text);
        self.write_row(3, gpu_text);
        self.write_row(4, fps_text);
    }
}

pub struct Ui {
    state: Rc<RefCell<UiState>>,
    snapshot: Rc<RefCell<UiSnapshot>>,
    view: RefCell<TelemetryView>,
    last_refresh_ms: Cell<f64>,
    _closures: Vec<Closure<dyn FnMut(Event)>>,
}

fn listen<F>(
    target: &EventTarget,
    event: &str,
    state: &Rc<RefCell<UiState>>,
    mut handler: F,
) -> Result<Closure<dyn FnMut(Event)>, wasm_bindgen::JsValue>
where
    F: FnMut(&mut UiState, Event) + 'static,
{
    let shared = state.clone();
    let closure = Closure::<dyn FnMut(Event)>::new(move |ev: Event| {
        let mut state = shared.borrow_mut();
        handler(&mut state, ev);
    });
    target.add_event_listener_with_callback(event, closure.as_ref().unchecked_ref())?;
    Ok(closure)
}

impl Ui {
    pub fn new() -> Result<Self, wasm_bindgen::JsValue> {
        let state = Rc::new(RefCell::new(UiState::default()));
        let snapshot = Rc::new(RefCell::new(UiSnapshot::default()));
        let mut closures = Vec::new();

        let telemetry_toggle = platform::by_id::<HtmlElement>("telemetry-toggle")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing telemetry-toggle"))?;
        closures.push(listen(&telemetry_toggle, "click", &state, |s, _| {
            s.telemetry_enabled = !s.telemetry_enabled;
            platform::set_hidden("telemetry", !s.telemetry_enabled);
            platform::set_attribute(
                "telemetry-toggle",
                "aria-expanded",
                if s.telemetry_enabled { "true" } else { "false" },
            );
        })?);

        let performance_mode = platform::by_id::<HtmlElement>("performance-mode")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing performance-mode"))?;
        closures.push(listen(&performance_mode, "click", &state, |s, _| {
            s.adaptive_performance = !s.adaptive_performance;
            s.adaptive_dirty = true;
        })?);

        let tier_select = platform::by_id::<HtmlSelectElement>("tier-select")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing tier-select"))?;
        closures.push(listen(&tier_select, "change", &state, |s, ev| {
            let value = ev
                .target()
                .and_then(|t| t.dyn_into::<HtmlSelectElement>().ok())
                .map(|select| select.value());
            if let Some(value) = value {
                if let Ok(index) = value.parse::<usize>() {
                    if index < TIERS.len() {
                        s.manual_tier = index;
                        s.tier_dirty = true;
                    }
                }
            }
        })?);

        let view = TelemetryView::new()?;

        Ok(Self {
            state,
            snapshot,
            view: RefCell::new(view),
            last_refresh_ms: Cell::new(-1.0),
            _closures: closures,
        })
    }

    /// Called from the app's rAF callback before the simulation pacing gate.
    /// Refreshes at the fixed 60 fps simulation cadence using the same 3 ms
    /// rAF jitter tolerance as the simulation pacing gate, while event handlers
    /// keep controls immediately responsive.
    pub fn refresh(&self, interval_ms: f64, now_ms: f64) {
        let gate = (interval_ms - 3.0).max(0.0);
        let last = self.last_refresh_ms.get();
        if last >= 0.0 && now_ms - last < gate {
            return;
        }
        self.last_refresh_ms.set(now_ms);
        let snap = *self.snapshot.borrow();
        let state = self.state.borrow();
        self.view.borrow_mut().sync(&snap, &state, now_ms);
    }

    pub fn state(&self) -> Rc<RefCell<UiState>> {
        self.state.clone()
    }

    pub fn snapshot(&self) -> Rc<RefCell<UiSnapshot>> {
        self.snapshot.clone()
    }
}
