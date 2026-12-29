//! Unified Pointer Events camera controller for mouse, pen and touch.
//!
//! One active pointer orbits the camera. Two active pointers pinch to zoom.
//! Wheel input zooms with an exponential curve.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use wasm_bindgen::closure::Closure;
use wasm_bindgen::JsCast;
use web_sys::{EventTarget, HtmlCanvasElement, PointerEvent, WheelEvent};

use crate::camera::OrbitCamera;

type Pointers = Rc<RefCell<HashMap<i32, (f64, f64)>>>;

fn distance(a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = a.0 - b.0;
    let dy = a.1 - b.1;
    (dx * dx + dy * dy).sqrt()
}

pub struct CameraInput {
    _pointer_closures: Vec<Closure<dyn FnMut(PointerEvent)>>,
    _wheel_closures: Vec<Closure<dyn FnMut(WheelEvent)>>,
}

pub fn bind_camera(
    canvas: &HtmlCanvasElement,
    camera: Rc<RefCell<OrbitCamera>>,
) -> Result<CameraInput, wasm_bindgen::JsValue> {
    let target: &EventTarget = canvas.as_ref();
    let pointers: Pointers = Rc::new(RefCell::new(HashMap::new()));
    let mut pointer_closures = Vec::new();
    let mut wheel_closures = Vec::new();

    // Pointer down: start tracking and capture so drags survive leaving the canvas.
    {
        let pointers = pointers.clone();
        let canvas_cb = canvas.clone();
        let closure = Closure::<dyn FnMut(PointerEvent)>::new(move |ev: PointerEvent| {
            if ev.pointer_type() == "mouse" && ev.button() != 0 {
                return;
            }
            ev.prevent_default();
            let id = ev.pointer_id();
            pointers
                .borrow_mut()
                .insert(id, (ev.client_x() as f64, ev.client_y() as f64));
            let _ = canvas_cb.set_pointer_capture(id);
        });
        target.add_event_listener_with_callback("pointerdown", closure.as_ref().unchecked_ref())?;
        pointer_closures.push(closure);
    }

    // Pointer move: single pointer orbits, two pointers pinch.
    {
        let pointers = pointers.clone();
        let camera_cb = camera.clone();
        let closure = Closure::<dyn FnMut(PointerEvent)>::new(move |ev: PointerEvent| {
            let id = ev.pointer_id();
            let now = (ev.client_x() as f64, ev.client_y() as f64);
            enum Action {
                None,
                Orbit((f64, f64), (f64, f64)),
                Pinch(f64, f64),
            }
            let action = {
                let mut active = pointers.borrow_mut();
                let Some(&prev) = active.get(&id) else {
                    return;
                };
                if active.len() <= 1 {
                    active.insert(id, now);
                    Action::Orbit(prev, now)
                } else {
                    let other = active
                        .iter()
                        .find(|(&other_id, _)| other_id != id)
                        .map(|(_, pos)| *pos);
                    if let Some(other) = other {
                        let old_distance = distance(prev, other);
                        active.insert(id, now);
                        let new_distance = distance(now, other);
                        Action::Pinch(old_distance, new_distance)
                    } else {
                        active.insert(id, now);
                        Action::None
                    }
                }
            };
            match action {
                Action::None => {}
                Action::Orbit(prev, now) => {
                    ev.prevent_default();
                    camera_cb
                        .borrow_mut()
                        .orbit_delta((now.0 - prev.0) as f32, (now.1 - prev.1) as f32);
                }
                Action::Pinch(old_distance, new_distance) => {
                    ev.prevent_default();
                    camera_cb
                        .borrow_mut()
                        .pinch_delta(old_distance as f32, new_distance as f32);
                }
            }
        });
        target.add_event_listener_with_callback("pointermove", closure.as_ref().unchecked_ref())?;
        pointer_closures.push(closure);
    }

    // Pointer up / cancel / capture lost: stop tracking.
    for event_name in ["pointerup", "pointercancel", "lostpointercapture"] {
        let pointers = pointers.clone();
        let closure = Closure::<dyn FnMut(PointerEvent)>::new(move |ev: PointerEvent| {
            pointers.borrow_mut().remove(&ev.pointer_id());
        });
        target.add_event_listener_with_callback(event_name, closure.as_ref().unchecked_ref())?;
        pointer_closures.push(closure);
    }

    // Wheel zoom with delta mode normalization.
    {
        let camera_cb = camera.clone();
        let closure = Closure::<dyn FnMut(WheelEvent)>::new(move |ev: WheelEvent| {
            ev.prevent_default();
            let scale = match ev.delta_mode() {
                1 => 16.0,
                2 => 400.0,
                _ => 1.0,
            };
            camera_cb
                .borrow_mut()
                .wheel_delta((ev.delta_y() * scale) as f32);
        });
        target.add_event_listener_with_callback("wheel", closure.as_ref().unchecked_ref())?;
        wheel_closures.push(closure);
    }

    Ok(CameraInput {
        _pointer_closures: pointer_closures,
        _wheel_closures: wheel_closures,
    })
}
