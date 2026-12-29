//! Settings drawer bindings. The drawer is hidden by default and uses plain
//! DOM events so all rendering stays on the GPU frame loop.

use std::cell::RefCell;
use std::rc::Rc;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::JsCast;
use web_sys::{Event, EventTarget, HtmlInputElement, HtmlSelectElement};

use crate::platform;

#[derive(Clone, Debug)]
pub struct UiState {
    pub auto_optimize: bool,
    pub manual_tier: usize,
    pub telemetry_enabled: bool,
    pub doppler_exp: f32,
    pub drawer_open: bool,
    pub reset_requested: bool,
    pub auto_dirty: bool,
    pub tier_dirty: bool,
    pub doppler_dirty: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            auto_optimize: true,
            manual_tier: crate::adaptive::DEFAULT_TIER,
            telemetry_enabled: false,
            doppler_exp: 4.0,
            drawer_open: false,
            reset_requested: false,
            auto_dirty: false,
            tier_dirty: false,
            doppler_dirty: false,
        }
    }
}

pub struct Ui {
    state: Rc<RefCell<UiState>>,
    _closures: Vec<Closure<dyn FnMut(Event)>>,
    synced_tier: usize,
    synced_auto: bool,
    synced_telemetry: bool,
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

fn read_target_input(event: &Event) -> Option<HtmlInputElement> {
    event
        .target()
        .and_then(|t| t.dyn_into::<HtmlInputElement>().ok())
}

fn format_doppler(value: f32) -> String {
    format!("{value:.1}")
}

impl Ui {
    pub fn new() -> Result<Self, wasm_bindgen::JsValue> {
        let state = Rc::new(RefCell::new(UiState::default()));
        let mut closures = Vec::new();

        let settings_button = platform::by_id::<web_sys::HtmlElement>("settings-toggle")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing settings-toggle"))?;
        closures.push(listen(&settings_button, "click", &state, |s, _| {
            s.drawer_open = !s.drawer_open;
            platform::set_drawer_open(s.drawer_open);
        })?);

        let close_button = platform::by_id::<web_sys::HtmlElement>("drawer-close")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing drawer-close"))?;
        closures.push(listen(&close_button, "click", &state, |s, _| {
            s.drawer_open = false;
            platform::set_drawer_open(false);
        })?);

        let backdrop = platform::by_id::<web_sys::HtmlElement>("drawer-backdrop")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing drawer-backdrop"))?;
        closures.push(listen(&backdrop, "click", &state, |s, _| {
            s.drawer_open = false;
            platform::set_drawer_open(false);
        })?);

        let auto_toggle = platform::by_id::<HtmlInputElement>("auto-optimize")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing auto-optimize"))?;
        closures.push(listen(&auto_toggle, "change", &state, |s, ev| {
            let checked = read_target_input(&ev)
                .map(|input| input.checked())
                .unwrap_or(s.auto_optimize);
            s.auto_optimize = checked;
            s.auto_dirty = true;
            if let Some(select) = platform::by_id::<HtmlSelectElement>("tier-select") {
                select.set_disabled(checked);
            }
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
                    if index < crate::adaptive::TIERS.len() {
                        s.manual_tier = index;
                        s.tier_dirty = true;
                    }
                }
            }
        })?);

        let telemetry_toggle = platform::by_id::<HtmlInputElement>("telemetry-toggle")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing telemetry-toggle"))?;
        closures.push(listen(&telemetry_toggle, "change", &state, |s, ev| {
            let checked = read_target_input(&ev)
                .map(|input| input.checked())
                .unwrap_or(s.telemetry_enabled);
            s.telemetry_enabled = checked;
            platform::set_hidden("telemetry", !checked);
        })?);

        let doppler = platform::by_id::<HtmlInputElement>("doppler-exp")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing doppler-exp"))?;
        closures.push(listen(&doppler, "input", &state, |s, ev| {
            if let Some(input) = read_target_input(&ev) {
                if let Ok(value) = input.value().trim().parse::<f32>() {
                    if value.is_finite() {
                        s.doppler_exp = value.clamp(0.0, 6.0);
                        s.doppler_dirty = true;
                    }
                }
            }
        })?);
        let doppler_commit = doppler.clone();
        closures.push(listen(&doppler, "change", &state, move |s, ev| {
            if let Some(input) = read_target_input(&ev) {
                if let Ok(value) = input.value().trim().parse::<f32>() {
                    if value.is_finite() {
                        s.doppler_exp = value.clamp(0.0, 6.0);
                        s.doppler_dirty = true;
                    }
                }
                input.set_value(&format_doppler(s.doppler_exp));
            } else {
                doppler_commit.set_value(&format_doppler(s.doppler_exp));
            }
        })?);

        let reset = platform::by_id::<web_sys::HtmlElement>("reset-view")
            .ok_or_else(|| wasm_bindgen::JsValue::from_str("missing reset-view"))?;
        closures.push(listen(&reset, "click", &state, |s, _| {
            s.reset_requested = true;
        })?);

        Ok(Self {
            state,
            _closures: closures,
            synced_tier: crate::adaptive::DEFAULT_TIER,
            synced_auto: true,
            synced_telemetry: false,
        })
    }

    pub fn state(&self) -> Rc<RefCell<UiState>> {
        self.state.clone()
    }

    /// Keep the drawer controls in sync with controller state.
    pub fn sync_controls(&mut self, tier_index: usize) {
        let (auto, telemetry) = {
            let s = self.state.borrow();
            (s.auto_optimize, s.telemetry_enabled)
        };
        if self.synced_tier != tier_index {
            if let Some(select) = platform::by_id::<HtmlSelectElement>("tier-select") {
                select.set_value(&tier_index.to_string());
            }
            self.synced_tier = tier_index;
        }
        if self.synced_auto != auto {
            if let Some(input) = platform::by_id::<HtmlInputElement>("auto-optimize") {
                input.set_checked(auto);
            }
            if let Some(select) = platform::by_id::<HtmlSelectElement>("tier-select") {
                select.set_disabled(auto);
            }
            self.synced_auto = auto;
        }
        if self.synced_telemetry != telemetry {
            if let Some(input) = platform::by_id::<HtmlInputElement>("telemetry-toggle") {
                input.set_checked(telemetry);
            }
            platform::set_hidden("telemetry", !telemetry);
            self.synced_telemetry = telemetry;
        }
    }

    pub fn update_telemetry(
        &self,
        tier: &str,
        workgroup: &str,
        compaction: &str,
        gpu: &str,
        fps: &str,
    ) {
        platform::set_text("telemetry-tier", tier);
        platform::set_text("telemetry-workgroup", workgroup);
        platform::set_text("telemetry-compaction", compaction);
        platform::set_text("telemetry-gpu", gpu);
        platform::set_text("telemetry-fps", fps);
    }
}
