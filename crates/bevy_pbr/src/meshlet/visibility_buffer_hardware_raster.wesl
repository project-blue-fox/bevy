//! Vertex/fragment shader for rasterizing large clusters into a visibility buffer.
//!
//! With `MESHLET_MASKED_RASTER` the vertex shader draws one masked raster bin (its range of
//! `meshlet_raster_clusters`, see `raster_bins.wesl`) and passes UV0 on; the bin's fragment shader
//! is the material's mask shader (`Material::meshlet_mesh_mask_shader`), which tests the alpha
//! before it writes the visibility buffer. With `MESHLET_VIRTUAL_SHADOW_RASTER` too, the bin's clusters
//! are those of a virtual shadow map, each drawn in the clipmap level it carries, and with
//! `VSM_CLIP_DISTANCES` (vertex stage only) clipped to the pages it has to cover.

import package::{
    meshlet::{
        bindings::{
            meshlets,
            meshlet_instance_uniforms,
            meshlet_raster_clusters,
            meshlet_previous_raster_counts,
            view,
            get_meshlet_triangle_count,
            get_meshlet_vertex_id,
            get_meshlet_start_index_id,
            get_meshlet_vertex_position,
        },
        hardware_raster_io::{VertexOutput, keeps_face, write_visibility},
    },
    render::{
        mesh_functions::mesh_position_local_to_world,
        mesh_types::{MESH_FLAGS_MESHLET_CULL_FRONT_BIT, MESH_FLAGS_MESHLET_TWO_SIDED_BIT},
    },
};
@if(MESHLET_MASKED_RASTER)
import package::meshlet::bindings::{meshlet_raster_bins, get_meshlet_vertex_uv};
@if(MESHLET_VIRTUAL_SHADOW_RASTER)
import package::meshlet::virtual_shadow_pages::{LEVEL_SHIFT, INSTANCE_MASK, vsm, caster_world_from_local, draw_level};
@if(VSM_CLIP_DISTANCES)
import package::meshlet::virtual_shadow_pages::page_clip_distances;
import bevy_render::maths::affine3_to_square;

@if(VSM_CLIP_DISTANCES)
enable clip_distances;

@if(MESHLET_MASKED_RASTER)
struct MaskedRasterImmediates { rightmost_slot: u32, raster_bin: u32 }
@if(MESHLET_MASKED_RASTER)
var<immediate> masked_raster: MaskedRasterImmediates;
@if(!MESHLET_MASKED_RASTER)
var<immediate> meshlet_raster_cluster_rightmost_slot: u32;

@if(!VSM_CLIP_DISTANCES)
@vertex
fn vertex(@builtin(instance_index) instance_index: u32, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    return cluster_vertex(instance_index, vertex_index);
}

/// The masked bins' `VertexOutput` with clip distances, which a fragment input cannot carry.
@if(VSM_CLIP_DISTANCES)
struct ClippedVertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(1) @interpolate(flat) face_flags: u32,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) material_slot: u32,
    @location(4) @interpolate(flat) level: u32,
    @location(5) depth: f32,
    @builtin(clip_distances) clip_distances: array<f32, 4>,
}

@if(VSM_CLIP_DISTANCES)
@vertex
fn vertex(@builtin(instance_index) instance_index: u32, @builtin(vertex_index) vertex_index: u32) -> ClippedVertexOutput {
    let v = cluster_vertex(instance_index, vertex_index);
    let cluster_in_draw = meshlet_raster_bins.bins[masked_raster.raster_bin].offset + instance_index;
    var out: ClippedVertexOutput;
    out.position = v.position;
    out.face_flags = v.face_flags;
    out.uv = v.uv;
    out.material_slot = v.material_slot;
    out.level = v.level;
    out.depth = v.depth;
    out.clip_distances = page_clip_distances(cluster_in_draw, v.position.xy);
    return out;
}

fn cluster_vertex(instance_index: u32, vertex_index: u32) -> VertexOutput {
    @if(MESHLET_MASKED_RASTER)
    let rightmost_slot = masked_raster.rightmost_slot;
    @if(MESHLET_MASKED_RASTER)
    let cluster_in_draw = meshlet_raster_bins.bins[masked_raster.raster_bin].offset + instance_index;
    @if(!MESHLET_MASKED_RASTER)
    let rightmost_slot = meshlet_raster_cluster_rightmost_slot;
    @if(!MESHLET_MASKED_RASTER)
    let cluster_in_draw = meshlet_previous_raster_counts[1] + instance_index;
    // Never past the buffer's capacity (`raster_slot_left` in the cluster cull); kept as a guard.
    if cluster_in_draw > rightmost_slot { return dummy_vertex(); }
    let cluster_id = rightmost_slot - cluster_in_draw;
    let instanced_offset = meshlet_raster_clusters[cluster_id];
    var meshlet = meshlets[instanced_offset.offset];

    let triangle_id = vertex_index / 3u;
    if triangle_id >= get_meshlet_triangle_count(&meshlet) { return dummy_vertex(); }
    let index_id = vertex_index;
    let vertex_id = get_meshlet_vertex_id(get_meshlet_start_index_id(&meshlet) + index_id);

    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let instance_id = instanced_offset.instance_id & INSTANCE_MASK;
    @if(!MESHLET_VIRTUAL_SHADOW_RASTER)
    let instance_id = instanced_offset.instance_id;
    let instance_uniform = meshlet_instance_uniforms[instance_id];

    let vertex_position = get_meshlet_vertex_position(&meshlet, vertex_id);
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let world_from_local = caster_world_from_local(instance_id);
    @if(!MESHLET_VIRTUAL_SHADOW_RASTER)
    let world_from_local = affine3_to_square(instance_uniform.world_from_local);
    let world_position = mesh_position_local_to_world(world_from_local, vec4(vertex_position, 1.0));
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let level = instanced_offset.instance_id >> LEVEL_SHIFT;
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let level_position = vsm.levels[level].clip_from_world * vec4(world_position.xyz, 1.0);
    // Orthographic; the depth goes beside the position (`VertexOutput::depth`).
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let clip_position = vec4(level_position.xy, 0.5, 1.0);
    @if(!MESHLET_VIRTUAL_SHADOW_RASTER)
    let clip_position = view.clip_from_world * vec4(world_position.xyz, 1.0);

    let face_flags = instance_uniform.flags & (MESH_FLAGS_MESHLET_TWO_SIDED_BIT | MESH_FLAGS_MESHLET_CULL_FRONT_BIT);
    var out: VertexOutput;
    out.position = clip_position;
    @if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
    out.packed_ids = (cluster_id << 7u) | triangle_id;
    out.face_flags = face_flags;
    @if(MESHLET_MASKED_RASTER)
    out.uv = get_meshlet_vertex_uv(&meshlet, vertex_id);
    @if(MESHLET_MASKED_RASTER)
    out.material_slot = instance_uniform.material_and_lightmap_bind_group_slot & 0xffffu;
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    out.level = draw_level(level, instance_id);
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    out.depth = level_position.z;
    return out;
}

@fragment
fn fragment(vertex_output: VertexOutput, @builtin(front_facing) is_front: bool) {
    if !keeps_face(vertex_output.face_flags, is_front) {
        return;
    }
    write_visibility(vertex_output);
}

fn dummy_vertex() -> VertexOutput {
    var out: VertexOutput;
    out.position = vec4(divide(0.0, 0.0)); // NaN vertex position
    @if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
    out.packed_ids = 0u;
    out.face_flags = 0u;
    @if(MESHLET_MASKED_RASTER)
    out.uv = vec2(0.0);
    @if(MESHLET_MASKED_RASTER)
    out.material_slot = 0u;
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    out.level = 0u;
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    out.depth = 0.0;
    return out;
}

/// Naga doesn't allow divide by zero literals, but this lets us work around it
fn divide(a: f32, b: f32) -> f32 {
    return a / b;
}
