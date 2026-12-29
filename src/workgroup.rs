//! Workgroup selection and dispatch math shared by the engine and tests.
//!
//! The ray-marching shaders are generated with a `(WG_X, WG_Y)` workgroup
//! size. The default is 8x8. A 16x16 variant is only used when the device
//! limits allow it and a startup timing probe favors it.

use crate::layout::DispatchArgs;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorkgroupSize {
    pub x: u32,
    pub y: u32,
}

pub const WG_8X8: WorkgroupSize = WorkgroupSize { x: 8, y: 8 };
pub const WG_16X16: WorkgroupSize = WorkgroupSize { x: 16, y: 16 };

impl WorkgroupSize {
    pub const fn new(x: u32, y: u32) -> Self {
        Self { x, y }
    }

    pub const fn area(self) -> u32 {
        self.x * self.y
    }

    /// Largest supported size within the adapter's limits. This only checks
    /// capability. Timing decides whether 16x16 is actually selected.
    pub fn allow_16x16(max_invocations: u32, max_x: u32, max_y: u32) -> bool {
        max_invocations >= WG_16X16.area() && max_x >= WG_16X16.x && max_y >= WG_16X16.y
    }
}

impl std::fmt::Display for WorkgroupSize {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}x{}", self.x, self.y)
    }
}

pub fn ceil_div(value: u32, divisor: u32) -> u32 {
    if divisor == 0 {
        return 0;
    }
    if value == 0 {
        0
    } else {
        1 + (value - 1) / divisor
    }
}

/// Tiled 2D dispatch for the full-screen passes.
pub fn dispatch_2d(width: u32, height: u32, wg: WorkgroupSize) -> [u32; 3] {
    [ceil_div(width, wg.x), ceil_div(height, wg.y), 1]
}

/// Indirect dispatch args written by `compact.wgsl:finalize_main`.
///
/// Compaction stores one pixel index per thread, so the second stage is a 1D
/// list of workgroups along X. The workgroup still has `WG_X * WG_Y` threads
/// and uses `workgroup_id.x * area + local_invocation_index` as its linear id.
/// At least one workgroup is always dispatched so an empty active list is a
/// legal indirect dispatch that exits immediately.
pub fn compact_dispatch(active: u32, wg: WorkgroupSize) -> DispatchArgs {
    let area = wg.area().max(1);
    let groups = ceil_div(active, area).max(1);
    DispatchArgs {
        x: groups,
        y: 1,
        z: 1,
        pad: 0,
    }
}

pub fn in_bounds(x: u32, y: u32, width: u32, height: u32) -> bool {
    x < width && y < height
}

pub fn pixel_index(x: u32, y: u32, width: u32) -> u32 {
    y.saturating_mul(width).saturating_add(x)
}

pub fn linear_invocation(workgroup_x: u32, local_index: u32, wg: WorkgroupSize) -> u32 {
    workgroup_x
        .saturating_mul(wg.area())
        .saturating_add(local_index)
}

pub fn pixels(width: u32, height: u32) -> u32 {
    width.saturating_mul(height)
}

#[cfg(test)]
mod tests {
    use super::*;

    const RESOLUTIONS: &[(u32, u32)] = &[
        (256, 144),
        (426, 240),
        (640, 360),
        (854, 480),
        (960, 540),
        (1280, 720),
        (1920, 1080),
        (3840, 2160),
    ];

    #[test]
    fn dispatch_covers_non_divisible_resolutions() {
        for &wg in &[WG_8X8, WG_16X16] {
            for &(w, h) in RESOLUTIONS {
                let d = dispatch_2d(w, h, wg);
                assert_eq!(d[2], 1);
                assert!(d[0] * wg.x >= w);
                assert!(d[1] * wg.y >= h);
                if d[0] > 0 {
                    assert!((d[0] - 1) * wg.x < w);
                }
                if d[1] > 0 {
                    assert!((d[1] - 1) * wg.y < h);
                }
            }
        }
        // 426 / 8 = 53.25 and 854 / 8 = 106.75 need partial final tiles.
        assert_eq!(dispatch_2d(426, 240, WG_8X8), [54, 30, 1]);
        assert_eq!(dispatch_2d(854, 480, WG_8X8), [107, 60, 1]);
        assert_eq!(dispatch_2d(426, 240, WG_16X16), [27, 15, 1]);
        assert_eq!(dispatch_2d(360, 240, WG_16X16), [23, 15, 1]);
    }

    #[test]
    fn bounds_checks_guard_non_divisible_tail_pixels() {
        let (w, h) = (426u32, 240u32);
        let d = dispatch_2d(w, h, WG_8X8);
        let mut inside = 0u32;
        for gy in 0..d[1] {
            for gx in 0..d[0] {
                for ly in 0..WG_8X8.y {
                    for lx in 0..WG_8X8.x {
                        let x = gx * WG_8X8.x + lx;
                        let y = gy * WG_8X8.y + ly;
                        if in_bounds(x, y, w, h) {
                            inside += 1;
                            let idx = pixel_index(x, y, w);
                            assert!(idx < pixels(w, h));
                            assert_eq!(idx % w, x);
                            assert_eq!(idx / w, y);
                        }
                    }
                }
            }
        }
        assert_eq!(inside, w * h);
        assert_eq!(
            d[0] * WG_8X8.x * d[1] * WG_8X8.y - inside,
            54 * 8 * 30 * 8 - 426 * 240
        );
    }

    #[test]
    fn compact_dispatch_matches_indirect_args() {
        for &wg in &[WG_8X8, WG_16X16] {
            let area = wg.area();
            assert_eq!(compact_dispatch(0, wg).x, 1);
            assert_eq!(compact_dispatch(1, wg).x, 1);
            assert_eq!(compact_dispatch(area, wg).x, 1);
            assert_eq!(compact_dispatch(area + 1, wg).x, 2);
            assert_eq!(compact_dispatch(426 * 240, wg).x, ceil_div(426 * 240, area));
            let d = compact_dispatch(1920 * 1080, wg);
            assert_eq!(d.y, 1);
            assert_eq!(d.z, 1);
            assert!(d.x * area >= 1920 * 1080);
            assert!((d.x - 1) * area < 1920 * 1080);
        }
    }

    #[test]
    fn compact_linear_ids_are_dense_and_bounded() {
        let active = 426 * 240 - 17;
        let wg = WG_8X8;
        let d = compact_dispatch(active, wg);
        let mut seen = 0u32;
        for wx in 0..d.x {
            for lid in 0..wg.area() {
                let linear = linear_invocation(wx, lid, wg);
                if linear < active {
                    seen += 1;
                    assert!(linear < active);
                }
            }
        }
        assert_eq!(seen, active);
    }

    #[test]
    fn every_tier_pixel_count_fits_compaction_buffer() {
        for &(w, h) in RESOLUTIONS {
            let n = pixels(w, h);
            assert!(n <= crate::layout::MAX_PIXELS);
        }
        assert_eq!(pixels(3840, 2160), crate::layout::MAX_PIXELS);
    }

    #[test]
    fn workgroup_limit_probe_requires_all_dimensions() {
        assert!(WorkgroupSize::allow_16x16(256, 16, 16));
        assert!(!WorkgroupSize::allow_16x16(255, 16, 16));
        assert!(!WorkgroupSize::allow_16x16(1024, 8, 16));
        assert!(!WorkgroupSize::allow_16x16(1024, 16, 8));
        assert_eq!(WG_8X8.area(), 64);
        assert_eq!(WG_16X16.area(), 256);
    }
}
