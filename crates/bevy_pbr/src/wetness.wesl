// The wet look of a surface (Lagarde, "Water drop 3"): porous surfaces darken their diffuse colour and
// gain gloss as they get wet; one medium porosity for everything. `wetness.rs` has the same model for
// the CPU.
//
// `pbr_input_from_standard_material` applies it to the material's factors. A material that lays layers
// over its base sets the shader def `EXTENSION_APPLIES_WETNESS`, which leaves that step out, and applies
// `surface_wetness` to what its layers give.

import package::render::{mesh_view_bindings::view, pbr_types::STANDARD_MATERIAL_FLAGS_WETNESS_ENABLED_BIT};
// The prepass view layout has the globals at another binding than the main pass one.
@if(!PREPASS_PIPELINE)
import package::render::mesh_view_bindings::globals;
@if(PREPASS_PIPELINE)
import package::prepass::bindings::globals;

// Diffuse colour at full wetness, as a factor of the dry colour.
const WET_DARKEN: f32 = 0.55;
// Perceptual roughness wet surfaces tend to (a thin water film).
const WET_ROUGHNESS: f32 = 0.22;
// How far towards WET_ROUGHNESS a soaked surface goes.
const WET_GLOSS: f32 = 0.8;

// The wet diffuse colour (linear) at `wetness` 0..1.
fn wet_albedo(dry: vec3<f32>, wetness: f32) -> vec3<f32> {
    return dry * (1.0 - (1.0 - WET_DARKEN) * saturate(wetness));
}

// The wet perceptual roughness at `wetness` 0..1.
fn wet_roughness(dry: f32, wetness: f32) -> f32 {
    let target_roughness = min(dry, WET_ROUGHNESS);
    return dry + (target_roughness - dry) * saturate(wetness) * WET_GLOSS;
}

// How wet a surface with these `StandardMaterial` flags shows in this view, 0..1.
fn surface_wetness(material_flags: u32) -> f32 {
    if (material_flags & STANDARD_MATERIAL_FLAGS_WETNESS_ENABLED_BIT) == 0u || view.dry_surfaces != 0u {
        return 0.0;
    }
    return globals.surface_wetness;
}
