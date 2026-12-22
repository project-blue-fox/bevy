//! What the hardware raster's vertex stage hands its fragment stage, and the fragment stage's face
//! test and visibility buffer write. Shared by the opaque fragment shader
//! (`visibility_buffer_hardware_raster.wesl`) and the mask shaders of the masked raster bins
//! (`MESHLET_MASKED_RASTER`, see `Material::meshlet_mesh_mask_shader`). With
//! `MESHLET_VIRTUAL_SHADOW_RASTER` (masked bins only) the clusters are those of a virtual shadow map:
//! each lies in its clipmap level, and the write goes into the level's page under the fragment.

import package::{
    meshlet::bindings::meshlet_visibility_buffer,
    render::mesh_types::{MESH_FLAGS_MESHLET_CULL_FRONT_BIT, MESH_FLAGS_MESHLET_TWO_SIDED_BIT},
};

@if(MESHLET_VIRTUAL_SHADOW_RASTER)
import package::meshlet::virtual_shadow_pages::write_fragment_depth;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
    @location(0) @interpolate(flat) packed_ids: u32,
    // The instance's `MESH_FLAGS_MESHLET_*` face bits: which faces `fragment` drops.
    @location(1) @interpolate(flat) face_flags: u32,
    // Masked bins: UV0, and the material's slot in its (bindless) bind group.
    @if(MESHLET_MASKED_RASTER)
    @location(2) uv: vec2<f32>,
    @if(MESHLET_MASKED_RASTER)
    @location(3) @interpolate(flat) material_slot: u32,
    // Virtual shadow maps: the clipmap level, and the depth, outside the clip volume's z so that no
    // caster is clipped towards the light.
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    @location(4) @interpolate(flat) level: u32,
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    @location(5) depth: f32,
}

/// Face culling as the material's pipeline would cull on the standard path (the pipeline itself
/// culls nothing: one draw holds clusters of every material). Back faces are dropped, front faces
/// for `Face::Front` materials, none for two-sided ones.
fn keeps_face(face_flags: u32, is_front: bool) -> bool {
    return (face_flags & MESH_FLAGS_MESHLET_TWO_SIDED_BIT) != 0u
        || is_front != ((face_flags & MESH_FLAGS_MESHLET_CULL_FRONT_BIT) != 0u);
}

/// Writes the fragment's depth into the page under it, if nearer.
@if(MESHLET_VIRTUAL_SHADOW_RASTER)
fn write_visibility(vertex_output: VertexOutput) {
    write_fragment_depth(vertex_output.level, vertex_output.position.xy, vertex_output.depth);
}

/// Writes the fragment's depth (and cluster and triangle) to the visibility buffer, if nearer.
@if(!MESHLET_VIRTUAL_SHADOW_RASTER)
fn write_visibility(vertex_output: VertexOutput) {
    // Unclipped (directional shadow) views also rasterize beyond the far plane: a negative depth
    // would win `textureAtomicMax` as a huge u32, so it is clamped to 0 (empty), as the depth
    // attachment would clamp it. Depths above 1 (in front of the near plane) stay and sort right.
    let depth = bitcast<u32>(max(vertex_output.position.z, 0.0));
    @if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
    let visibility = (u64(depth) << 32u) | u64(vertex_output.packed_ids);
    @else
    let visibility = depth;
    textureAtomicMax(meshlet_visibility_buffer, vec2<u32>(vertex_output.position.xy), visibility);
}
