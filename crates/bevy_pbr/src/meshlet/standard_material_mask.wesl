//! `StandardMaterial`'s mask shader for the masked meshlet raster bins
//! (`Material::meshlet_mesh_mask_shader`): the fragment stage of the bin's hardware raster pipeline.
//! A fragment whose alpha (`base_color.a`, times the base colour texture's alpha) is below the
//! material's `alpha_cutoff` writes nothing, so the surface behind it stays in the visibility buffer.
//! Reads only UV0 and the mask, through the material's (bindless) slot, with one sampler.

import bevy_render::bindless::{bindless_samplers_filtering, bindless_textures_2d};
import package::{
    meshlet::{
        bindings::view,
        hardware_raster_io::{VertexOutput, keeps_face, write_visibility},
    },
    render::{pbr_bindings, pbr_types},
};
@if(BINDLESS)
import package::render::pbr_bindings::material_indices;

@fragment
fn fragment(vertex_output: VertexOutput, @builtin(front_facing) is_front: bool) {
    let alpha = standard_material_alpha(vertex_output);
    if !keeps_face(vertex_output.face_flags, is_front) {
        return;
    }
    if alpha_masked(vertex_output.material_slot, alpha) {
        return;
    }
    write_visibility(vertex_output);
}

/// The alpha the standard path tests against `alpha_cutoff` (`prepass_sample_color_and_alpha_discard`).
/// Sampled before any branch on the fragment, in uniform control flow, with the hardware derivatives.
fn standard_material_alpha(vertex_output: VertexOutput) -> f32 {
@if(BINDLESS) {
    let slot = vertex_output.material_slot;
    let material = pbr_bindings::material_array[material_indices[slot].material];
    let texture = bindless_textures_2d[material_indices[slot].base_color_texture];
    let sampler_ = bindless_samplers_filtering[material_indices[slot].base_color_sampler];
}
@else {
    let material = pbr_bindings::material;
    let texture = pbr_bindings::base_color_texture;
    let sampler_ = pbr_bindings::base_color_sampler;
}
    var alpha = material.base_color.a;
    if (material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_BASE_COLOR_TEXTURE_BIT) != 0u {
        // Meshlets carry UV0 only.
        let uv = (material.uv_transform * vec3(vertex_output.uv, 1.0)).xy;
        alpha *= textureSampleBias(texture, sampler_, uv, view.mip_bias).a;
    }
    return alpha;
}

/// Whether the material masks the fragment out. Only `AlphaMode::Mask` materials are put into a
/// masked bin; any other mode keeps every fragment.
fn alpha_masked(slot: u32, alpha: f32) -> bool {
@if(BINDLESS)
    let material = pbr_bindings::material_array[material_indices[slot].material];
@else
    let material = pbr_bindings::material;
    let alpha_mode = material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    return alpha_mode == pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MASK && alpha < material.alpha_cutoff;
}
