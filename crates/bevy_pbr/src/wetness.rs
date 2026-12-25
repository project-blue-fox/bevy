//! The wet look of surfaces (Lagarde, "Water drop 3"): porous surfaces darken their diffuse colour and
//! gain gloss as they get wet; one medium porosity for everything.
//!
//! How wet surfaces are is [`SurfaceWetness`](bevy_render::globals::SurfaceWetness). The shaders apply
//! this model (`bevy_pbr::wetness` in WESL, with the same numbers) to lit `StandardMaterial`s that are
//! not blended, see [`StandardMaterial::takes_wetness`](crate::StandardMaterial::takes_wetness). The
//! functions here are for code that reads material colours on the CPU.

use bevy_color::LinearRgba;

/// Diffuse colour at full wetness, as a factor of the dry colour.
pub const WET_DARKEN: f32 = 0.55;
/// Perceptual roughness wet surfaces tend to (a thin water film).
pub const WET_ROUGHNESS: f32 = 0.22;
/// How far towards [`WET_ROUGHNESS`] a soaked surface goes.
pub const WET_GLOSS: f32 = 0.8;

/// The fragment shader def of a material extension that lays layers over its base and wets the result
/// itself: `pbr_input_from_standard_material` then leaves the base dry.
pub const EXTENSION_APPLIES_WETNESS: &str = "EXTENSION_APPLIES_WETNESS";

/// The wet diffuse colour at `wetness` 0..1 (alpha unchanged).
pub fn wet_albedo(dry: LinearRgba, wetness: f32) -> LinearRgba {
    let k = 1.0 - (1.0 - WET_DARKEN) * wetness.clamp(0.0, 1.0);
    LinearRgba::new(dry.red * k, dry.green * k, dry.blue * k, dry.alpha)
}

/// The wet perceptual roughness at `wetness` 0..1.
pub fn wet_roughness(dry: f32, wetness: f32) -> f32 {
    let target = dry.min(WET_ROUGHNESS);
    dry + (target - dry) * wetness.clamp(0.0, 1.0) * WET_GLOSS
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of `const NAME: f32 = <value>;` in the WESL source.
    fn wesl_const(name: &str) -> f32 {
        let value = include_str!("wetness.wesl")
            .split_once(&format!("const {name}: f32 = "))
            .and_then(|(_, rest)| rest.split_once(';'))
            .map(|(value, _)| value)
            .unwrap_or_else(|| panic!("no const {name} in wetness.wesl"));
        value
            .parse()
            .unwrap_or_else(|_| panic!("const {name}: {value} is not a number"))
    }

    #[test]
    fn the_shader_uses_the_same_constants() {
        assert_eq!(wesl_const("WET_DARKEN"), WET_DARKEN);
        assert_eq!(wesl_const("WET_ROUGHNESS"), WET_ROUGHNESS);
        assert_eq!(wesl_const("WET_GLOSS"), WET_GLOSS);
    }

    #[test]
    fn the_shader_leaves_the_base_dry_for_extensions_that_wet_themselves() {
        let shader = include_str!("render/pbr_fragment.wesl");
        assert!(shader.contains(&format!("@if(!{EXTENSION_APPLIES_WETNESS})")));
    }

    #[test]
    fn soaked_darkens_and_glosses_dry_stays_to_the_bit() {
        let dry = LinearRgba::new(0.4, 0.3, 0.2, 0.7);
        assert_eq!(wet_albedo(dry, 0.0), dry);
        let soaked = wet_albedo(dry, 1.0);
        assert!((soaked.red - 0.4 * WET_DARKEN).abs() < 1e-6 && soaked.alpha == 0.7);
        assert_eq!(wet_roughness(0.9, 0.0), 0.9);
        assert!((wet_roughness(0.9, 1.0) - (0.9 + (0.22 - 0.9) * 0.8)).abs() < 1e-6);
        assert_eq!(
            wet_roughness(0.1, 1.0),
            0.1,
            "already glossier than water stays"
        );
        assert_eq!(wet_albedo(dry, 4.0), wet_albedo(dry, 1.0));
    }
}
