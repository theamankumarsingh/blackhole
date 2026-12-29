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
mod input;
#[cfg(target_arch = "wasm32")]
mod platform;
#[cfg(target_arch = "wasm32")]
mod ui;
