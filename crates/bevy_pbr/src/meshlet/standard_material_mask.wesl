//! `StandardMaterial`'s mask shader for the masked meshlet raster bins
//! (`Material::meshlet_mesh_mask_shader`). It holds both of a bin's rasters:
//! - `fragment`, the fragment stage of the bin's hardware raster pipeline;
//! - `rasterize_masked_cluster` (with `MESHLET_MASKED_SOFTWARE_RASTER`), the bin's software raster,
//!   on `masked_software_raster.wesl`'s cluster setup and pixel scan.
//! A pixel whose alpha (`base_color.a`, times the base colour texture's alpha) is below the
//! material's `alpha_cutoff` writes nothing, so the surface behind it stays in the visibility buffer.
//! Reads only UV0 and the mask, through the material's (bindless) slot, with one sampler. Both
//! rasters sample with the gradients of UV0 on screen (the hardware's derivatives, or the software
//! raster's analytic ones), so they pick the same mip at the size where a cluster changes raster.

import bevy_render::bindless::{bindless_samplers_filtering, bindless_textures_2d};
import package::{
    meshlet::bindings::view,
    render::{pbr_bindings, pbr_types},
};
@if(!MESHLET_MASKED_SOFTWARE_RASTER)
import package::meshlet::hardware_raster_io::{VertexOutput, keeps_face, write_visibility};
@if(MESHLET_MASKED_SOFTWARE_RASTER)
import package::meshlet::masked_software_raster::{
    MaskedPixel,
    MaskedTriangle,
    begin_masked_triangle,
    next_masked_pixel,
    write_masked_pixel,
};
@if(BINDLESS)
import package::render::pbr_bindings::material_indices;

@if(!MESHLET_MASKED_SOFTWARE_RASTER)
@fragment
fn fragment(vertex_output: VertexOutput, @builtin(front_facing) is_front: bool) {
    // Derivatives before any branch on the fragment, in uniform control flow.
    let uv_dx = dpdx(vertex_output.uv);
    let uv_dy = dpdy(vertex_output.uv);
    if !keeps_face(vertex_output.face_flags, is_front) {
        return;
    }
    if alpha_masked(vertex_output.material_slot, vertex_output.uv, uv_dx, uv_dy) {
        return;
    }
    write_visibility(vertex_output);
}

@if(MESHLET_MASKED_SOFTWARE_RASTER)
@compute
@workgroup_size(128, 1, 1) // 1 cluster per workgroup, 1 triangle per thread
fn rasterize_masked_cluster(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
) {
    var triangle: MaskedTriangle;
    if !begin_masked_triangle(workgroup_id, num_workgroups, local_invocation_index, &triangle) {
        return;
    }
    var pixel: MaskedPixel;
    while next_masked_pixel(&triangle, &pixel) {
        if !alpha_masked(triangle.material_slot, pixel.uv, pixel.uv_dx, pixel.uv_dy) {
            write_masked_pixel(triangle, pixel);
        }
    }
}

/// Whether the material masks the pixel out: the alpha the standard path tests against
/// `alpha_cutoff` (`prepass_sample_color_and_alpha_discard`), sampled at UV0 (`uv`, before
/// `uv_transform`) with its screen-space gradients. Only `AlphaMode::Mask` materials are put into a
/// masked bin; any other mode keeps every pixel.
fn alpha_masked(slot: u32, uv: vec2<f32>, uv_dx: vec2<f32>, uv_dy: vec2<f32>) -> bool {
@if(BINDLESS) {
    let material = pbr_bindings::material_array[material_indices[slot].material];
    let texture = bindless_textures_2d[material_indices[slot].base_color_texture];
    let sampler_ = bindless_samplers_filtering[material_indices[slot].base_color_sampler];
}
@else {
    let material = pbr_bindings::material;
    let texture = pbr_bindings::base_color_texture;
    let sampler_ = pbr_bindings::base_color_sampler;
}
    let alpha_mode = material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_RESERVED_BITS;
    if alpha_mode != pbr_types::STANDARD_MATERIAL_FLAGS_ALPHA_MODE_MASK {
        return false;
    }
    var alpha = material.base_color.a;
    if (material.flags & pbr_types::STANDARD_MATERIAL_FLAGS_BASE_COLOR_TEXTURE_BIT) != 0u {
        // Meshlets carry UV0 only. The view's mip bias (`textureSampleBias` on the standard path)
        // scales the gradients: 2^bias times longer is `bias` levels further.
        let transform = mat2x2(material.uv_transform[0].xy, material.uv_transform[1].xy);
        let transformed_uv = (material.uv_transform * vec3(uv, 1.0)).xy;
        @if(!MESHLET_VIRTUAL_SHADOW_RASTER)
        let scale = exp2(view.mip_bias);
        // A virtual shadow map's pass binds the camera's view, whose bias is not the shadow's (the shadow
        // views of the standard path have none).
        @if(MESHLET_VIRTUAL_SHADOW_RASTER)
        let scale = 1.0;
        alpha *= textureSampleGrad(
            texture,
            sampler_,
            transformed_uv,
            transform * uv_dx * scale,
            transform * uv_dy * scale,
        ).a;
    }
    return alpha < material.alpha_cutoff;
}
