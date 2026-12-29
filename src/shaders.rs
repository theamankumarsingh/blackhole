//! WGSL source assembly shared by the runtime and the Naga validation tests.
//!
//! Shaders are embedded at compile time with `include_str!`, so the static
//! build has no runtime fetches.

use crate::workgroup::WorkgroupSize;

pub const WG_X_TOKEN: &str = "{{WG_X}}";
pub const WG_Y_TOKEN: &str = "{{WG_Y}}";

pub fn common_source() -> &'static str {
    include_str!("../shaders/common.wgsl")
}

pub fn ray_common_source() -> &'static str {
    include_str!("../shaders/ray_common.wgsl")
}

fn apply_workgroup(template: &str, wg: WorkgroupSize) -> String {
    template
        .replace(WG_X_TOKEN, &wg.x.to_string())
        .replace(WG_Y_TOKEN, &wg.y.to_string())
}

fn ray_source(ray_body: &str, wg: WorkgroupSize) -> String {
    format!(
        "{}\n{}\n{}",
        common_source(),
        ray_common_source(),
        apply_workgroup(ray_body, wg)
    )
}

pub fn compact_source(wg: WorkgroupSize) -> String {
    ray_source(include_str!("../shaders/compact.wgsl"), wg)
}

pub fn geodesic_source(wg: WorkgroupSize) -> String {
    ray_source(include_str!("../shaders/geodesic.wgsl"), wg)
}

pub fn bloom_source() -> String {
    format!(
        "{}\n{}",
        common_source(),
        include_str!("../shaders/bloom.wgsl")
    )
}

pub fn tonemap_source() -> String {
    format!(
        "{}\n{}",
        common_source(),
        include_str!("../shaders/tonemap.wgsl")
    )
}

/// Validate every shader variant with Naga, the same front end wgpu uses.
#[cfg(test)]
mod tests {
    use super::*;
    use crate::workgroup::{WG_16X16, WG_8X8};

    fn validate(name: &str, source: &str) {
        let module = match naga::front::wgsl::parse_str(source) {
            Ok(module) => module,
            Err(err) => panic!("{name} failed to parse:\n{}", err.emit_to_string(source)),
        };
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        if let Err(err) = validator.validate(&module) {
            panic!("{name} failed validation:\n{}", err.emit_to_string(source));
        }
    }

    #[test]
    fn all_shaders_validate_for_8x8_and_16x16() {
        for wg in [WG_8X8, WG_16X16] {
            validate(&format!("compact {wg}"), &compact_source(wg));
            validate(&format!("geodesic {wg}"), &geodesic_source(wg));
        }
        validate("bloom", &bloom_source());
        validate("tonemap", &tonemap_source());
    }

    #[test]
    fn no_unreplaced_workgroup_tokens() {
        for wg in [WG_8X8, WG_16X16] {
            assert!(!compact_source(wg).contains(WG_X_TOKEN));
            assert!(!geodesic_source(wg).contains(WG_X_TOKEN));
        }
    }
}
