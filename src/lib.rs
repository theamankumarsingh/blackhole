//! blackhole: browser-only relativistic black hole simulator.
//!
//! Pure modules (layout, preset, physics, adaptive, camera, workgroup, shaders)
//! build and test on the host. The WebGPU runtime is compiled for wasm32 only.

pub mod layout;
pub mod physics;
pub mod preset;
pub mod shaders;
pub mod workgroup;
