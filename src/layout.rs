//! Shared Rust/WGSL uniform layouts and render-target constants.
//!
//! Every struct in this module mirrors a WGSL struct in `shaders/common.wgsl`.
//! Rust uses explicit 16-byte rows so the byte layout matches WGSL uniform
//! alignment on every target. A unit test in this module checks the sizes.

use bytemuck::{Pod, Zeroable};

/// Pre-allocated linear HDR render target. Tiers only change the active
/// top-left viewport, never the allocation.
pub const HDR_TARGET_WIDTH: u32 = 3840;
pub const HDR_TARGET_HEIGHT: u32 = 2160;

/// Pre-allocated half-resolution bloom targets.
pub const BLOOM_TARGET_WIDTH: u32 = 1920;
pub const BLOOM_TARGET_HEIGHT: u32 = 1080;

/// Maximum ray-marched pixels, bounded by the 4K ceiling.
pub const MAX_PIXELS: u32 = HDR_TARGET_WIDTH * HDR_TARGET_HEIGHT;

/// Atomic counter slots: active, absorbed, escaped, reserved.
pub const COUNTER_COUNT: usize = 4;
pub const COUNTER_ACTIVE: usize = 0;
pub const COUNTER_ABSORBED: usize = 1;
pub const COUNTER_ESCAPED: usize = 2;

/// Two timestamps per measured frame: start of ray work and end of tonemap.
pub const TIMESTAMP_QUERY_COUNT: u32 = 2;

/// Number of staging slots in the asynchronous readback ring.
pub const READBACK_RING_SIZE: usize = 4;

/// Per-frame globals. Size: 144 bytes (nine 16-byte rows).
///
/// Field meaning shared with WGSL:
/// - `cam_pos.xyz`: camera position in units of r_s, `cam_pos.w`: time in seconds
/// - `cam_right.xyz`: unit camera right vector, `cam_right.w`: tan(vertical FOV / 2)
/// - `cam_up.xyz`: unit camera up vector, `cam_up.w`: aspect ratio (width / height)
/// - `cam_forward.xyz`: unit camera forward vector, `cam_forward.w`: reserved
/// - `viewport`: active ray width, active ray height, 1 / width, 1 / height
/// - `target`: HDR target width, HDR target height, reserved, reserved
/// - `params`: time in seconds, frame index, coarse step constant, escape radius (r_s)
/// - `flags`: compaction enabled, max coarse steps, max fine steps, workgroup area
/// - `extra`: canvas width, canvas height, canvas aspect, output-is-sRGB flag
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct FrameUniforms {
    pub cam_pos: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub cam_forward: [f32; 4],
    pub viewport: [f32; 4],
    pub target: [f32; 4],
    pub params: [f32; 4],
    pub flags: [u32; 4],
    pub extra: [f32; 4],
}

impl Default for FrameUniforms {
    fn default() -> Self {
        Self {
            cam_pos: [0.0, 0.0, 20.0, 0.0],
            cam_right: [1.0, 0.0, 0.0, 0.414_213_56],
            cam_up: [0.0, 1.0, 0.0, 16.0 / 9.0],
            cam_forward: [0.0, 0.0, -1.0, 0.0],
            viewport: [1920.0, 1080.0, 1.0 / 1920.0, 1.0 / 1080.0],
            target: [HDR_TARGET_WIDTH as f32, HDR_TARGET_HEIGHT as f32, 0.0, 0.0],
            params: [0.0, 0.0, 0.045, 44.0],
            flags: [1, 96, 256, 64],
            extra: [1.0, 1.0, 1.0, 1.0],
        }
    }
}

/// Indirect dispatch arguments written by the compaction finalize entry point.
/// Size: 16 bytes. WebGPU reads the first 12 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct DispatchArgs {
    pub x: u32,
    pub y: u32,
    pub z: u32,
    pub pad: u32,
}

/// Named bind group indices used by every pipeline.
pub const GROUP_GLOBALS: u32 = 0;
pub const GROUP_PASS: u32 = 1;

/// Group 0 bindings shared by all pipelines.
pub const GLOBAL_FRAME: u32 = 0;
pub const GLOBAL_PRESET: u32 = 1;

/// Group 1 bindings for the ray-marching pipelines.
pub const RAY_COMPACT_INDICES: u32 = 0;
pub const RAY_COUNTERS: u32 = 1;
/// Bound only by compact and finalize. The geodesic pass uses the same buffer
/// as indirect dispatch arguments and must not bind it as storage.
pub const RAY_DISPATCH_ARGS: u32 = 2;
pub const RAY_HDR_OUT: u32 = 3;

/// Group 1 bindings for the bloom pipelines.
pub const BLOOM_SRC_TEXTURE: u32 = 0;
pub const BLOOM_DST_TEXTURE: u32 = 1;

/// Group 1 bindings for the tonemap pipeline.
pub const TONEMAP_HDR_TEXTURE: u32 = 0;
pub const TONEMAP_BLOOM_TEXTURE: u32 = 1;
pub const TONEMAP_SAMPLER: u32 = 2;

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, size_of};

    #[test]
    fn frame_uniforms_layout_matches_wgsl() {
        assert_eq!(size_of::<FrameUniforms>(), 144);
        assert_eq!(align_of::<FrameUniforms>(), 4);
        // Every member is a 16-byte row, so no implicit padding exists.
        let offsets = [
            std::mem::offset_of!(FrameUniforms, cam_pos),
            std::mem::offset_of!(FrameUniforms, cam_right),
            std::mem::offset_of!(FrameUniforms, cam_up),
            std::mem::offset_of!(FrameUniforms, cam_forward),
            std::mem::offset_of!(FrameUniforms, viewport),
            std::mem::offset_of!(FrameUniforms, target),
            std::mem::offset_of!(FrameUniforms, params),
            std::mem::offset_of!(FrameUniforms, flags),
            std::mem::offset_of!(FrameUniforms, extra),
        ];
        for (i, offset) in offsets.iter().enumerate() {
            assert_eq!(*offset, i * 16);
        }
    }

    #[test]
    fn dispatch_args_layout_matches_webgpu_indirect() {
        assert_eq!(size_of::<DispatchArgs>(), 16);
        assert_eq!(std::mem::offset_of!(DispatchArgs, x), 0);
        assert_eq!(std::mem::offset_of!(DispatchArgs, y), 4);
        assert_eq!(std::mem::offset_of!(DispatchArgs, z), 8);
    }

    #[test]
    fn target_ceiling_is_4k() {
        assert_eq!(HDR_TARGET_WIDTH, 3840);
        assert_eq!(HDR_TARGET_HEIGHT, 2160);
        assert_eq!(MAX_PIXELS, 8_294_400);
        assert_eq!(BLOOM_TARGET_WIDTH * 2, HDR_TARGET_WIDTH);
        assert_eq!(BLOOM_TARGET_HEIGHT * 2, HDR_TARGET_HEIGHT);
    }
}
