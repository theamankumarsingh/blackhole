//! Small DOM helpers shared by the UI, input and app loop.

use std::cell::Cell;
use std::rc::Rc;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::JsCast;
use web_sys::{Event, HtmlCanvasElement, ResizeObserver, Window};

thread_local! {
    static HALTED: Cell<bool> = const { Cell::new(false) };
}

pub fn window() -> Window {
    web_sys::window().expect("browser window")
}

pub fn document() -> web_sys::Document {
    window().document().expect("browser document")
}

pub fn by_id<T: JsCast>(id: &str) -> Option<T> {
    document()
        .get_element_by_id(id)
        .and_then(|el| el.dyn_into::<T>().ok())
}

pub fn set_hidden(id: &str, hidden: bool) {
    if let Some(el) = document().get_element_by_id(id) {
        if hidden {
            let _ = el.set_attribute("hidden", "");
        } else {
            let _ = el.remove_attribute("hidden");
        }
    }
}

pub fn set_text(id: &str, text: &str) {
    if let Some(el) = document().get_element_by_id(id) {
        el.set_text_content(Some(text));
    }
}

pub fn set_attribute(id: &str, name: &str, value: &str) {
    if let Some(el) = document().get_element_by_id(id) {
        let _ = el.set_attribute(name, value);
    }
}

/// Compatibility gate. Checks for navigator.gpu without relying on unstable
/// web-sys bindings.
pub fn webgpu_available() -> bool {
    let navigator = window().navigator();
    match js_sys::Reflect::get(&navigator, &wasm_bindgen::JsValue::from_str("gpu")) {
        Ok(value) => !value.is_undefined() && !value.is_null(),
        Err(_) => false,
    }
}

pub fn show_unsupported(detail: Option<&str>) {
    HALTED.with(|flag| flag.set(true));
    if let Some(text) = detail {
        set_text("unsupported-detail", text);
    }
    set_hidden("unsupported", false);
}

/// Called from the wgpu device-lost callback. It must not capture non-Send
/// values, so it only touches thread-local state and the DOM.
pub fn show_device_lost() {
    show_unsupported(Some(
        "The graphics device was lost. Reload the page to try again.",
    ));
}

pub fn is_halted() -> bool {
    HALTED.with(|flag| flag.get())
}

/// Resize the swapchain canvas to CSS size times a capped device pixel ratio.
/// Returns the pixel dimensions that were applied.
pub fn resize_canvas(canvas: &HtmlCanvasElement, max_dimension: u32) -> (u32, u32) {
    let win = window();
    let raw_dpr = win.device_pixel_ratio();
    let dpr = if raw_dpr.is_finite() {
        raw_dpr.clamp(1.0, 2.0)
    } else {
        1.0
    };
    let css_w = canvas.client_width() as f64;
    let css_h = canvas.client_height() as f64;
    let (cw, ch) = if css_w >= 1.0 && css_h >= 1.0 {
        (css_w, css_h)
    } else {
        let w = win
            .inner_width()
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(960.0);
        let h = win
            .inner_height()
            .ok()
            .and_then(|v| v.as_f64())
            .unwrap_or(540.0);
        (w.max(1.0), h.max(1.0))
    };
    let max = max_dimension.max(1) as f64;
    let w = (cw * dpr).round().clamp(1.0, max) as u32;
    let h = (ch * dpr).round().clamp(1.0, max) as u32;
    if canvas.width() != w {
        canvas.set_width(w);
    }
    if canvas.height() != h {
        canvas.set_height(h);
    }
    (w, h)
}

pub struct ResizeHandles {
    pub _observer: ResizeObserver,
    pub _observer_closure: Closure<dyn FnMut(js_sys::Array, ResizeObserver)>,
    pub _window_closure: Closure<dyn FnMut(Event)>,
}

/// Install resize observers that update the canvas backing size and publish the
/// resulting pixel dimensions into `size`. The render loop reads the cached
/// size instead of querying layout properties every frame.
pub fn install_resize_handlers(
    canvas: &HtmlCanvasElement,
    max_dimension: Rc<Cell<u32>>,
    size: Rc<Cell<(u32, u32)>>,
) -> Result<ResizeHandles, wasm_bindgen::JsValue> {
    let canvas_observer = canvas.clone();
    let cap_observer = max_dimension.clone();
    let size_observer = size.clone();
    let observer_closure =
        Closure::<dyn FnMut(js_sys::Array, ResizeObserver)>::new(move |_entries, _observer| {
            let dims = resize_canvas(&canvas_observer, cap_observer.get());
            size_observer.set(dims);
        });
    let observer = ResizeObserver::new(observer_closure.as_ref().unchecked_ref())?;
    observer.observe(canvas);

    let canvas_window = canvas.clone();
    let cap_window = max_dimension;
    let window_closure = Closure::<dyn FnMut(Event)>::new(move |_event| {
        let dims = resize_canvas(&canvas_window, cap_window.get());
        size.set(dims);
    });
    window().add_event_listener_with_callback("resize", window_closure.as_ref().unchecked_ref())?;

    Ok(ResizeHandles {
        _observer: observer,
        _observer_closure: observer_closure,
        _window_closure: window_closure,
    })
}
