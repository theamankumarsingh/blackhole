//! blackhole: browser-only relativistic black hole simulator.
//!
//! Pure modules (layout, preset, physics, adaptive, camera, workgroup, shaders)
//! build and test on the host. The WebGPU runtime is compiled for wasm32 only.

pub mod adaptive;
pub mod camera;
pub mod layout;
pub mod physics;
pub mod preset;
pub mod shaders;
pub mod workgroup;

#[cfg(target_arch = "wasm32")]
mod app;
#[cfg(target_arch = "wasm32")]
mod engine;
#[cfg(target_arch = "wasm32")]
mod gpu_telemetry;
#[cfg(target_arch = "wasm32")]
mod input;
#[cfg(target_arch = "wasm32")]
mod platform;
#[cfg(target_arch = "wasm32")]
mod ui;

#[cfg(target_arch = "wasm32")]
#[wasm_bindgen::prelude::wasm_bindgen(start)]
pub fn start() {
    wasm_bindgen_futures::spawn_local(async {
        if let Err(error) = app::run().await {
            web_sys::console::error_1(&error);
            platform::show_unsupported(None);
        }
    });
}
