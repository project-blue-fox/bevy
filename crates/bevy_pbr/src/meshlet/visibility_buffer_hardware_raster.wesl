//! Vertex/fragment shader for rasterizing large clusters into a visibility buffer.

import package::{
    meshlet::bindings::{
        meshlet_cluster_meshlet_ids,
        meshlets,
        meshlet_cluster_instance_ids,
        meshlet_instance_uniforms,
        meshlet_raster_clusters,
        meshlet_previous_raster_counts,
        meshlet_visibility_buffer,
        view,
        get_meshlet_triangle_count,
        get_meshlet_vertex_id,
        get_meshlet_vertex_position,
    },
    render::{
        mesh_functions::mesh_position_local_to_world,
        mesh_types::{MESH_FLAGS_MESHLET_CULL_FRONT_BIT, MESH_FLAGS_MESHLET_TWO_SIDED_BIT},
    },
};
import bevy_render::maths::affine3_to_square;
var<immediate> meshlet_raster_cluster_rightmost_slot: u32;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
    @location(0) @interpolate(flat) packed_ids: u32,
    // The instance's `MESH_FLAGS_MESHLET_*` face bits: which faces `fragment` drops.
    @location(1) @interpolate(flat) face_flags: u32,
}

@vertex
fn vertex(@builtin(instance_index) instance_index: u32, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let cluster_in_draw = meshlet_previous_raster_counts[1] + instance_index;
    // Clusters past the buffer's capacity were not written (`queue_write_fits`).
    if cluster_in_draw > meshlet_raster_cluster_rightmost_slot { return dummy_vertex(); }
    let cluster_id = meshlet_raster_cluster_rightmost_slot - cluster_in_draw;
    let instanced_offset = meshlet_raster_clusters[cluster_id];
    var meshlet = meshlets[instanced_offset.offset];

    let triangle_id = vertex_index / 3u;
    if triangle_id >= get_meshlet_triangle_count(&meshlet) { return dummy_vertex(); }
    let index_id = vertex_index;
    let vertex_id = get_meshlet_vertex_id(meshlet.start_index_id + index_id);

    let instance_uniform = meshlet_instance_uniforms[instanced_offset.instance_id];

    let vertex_position = get_meshlet_vertex_position(&meshlet, vertex_id);
    let world_from_local = affine3_to_square(instance_uniform.world_from_local);
    let world_position = mesh_position_local_to_world(world_from_local, vec4(vertex_position, 1.0));
    let clip_position = view.clip_from_world * vec4(world_position.xyz, 1.0);

    let face_flags = instance_uniform.flags & (MESH_FLAGS_MESHLET_TWO_SIDED_BIT | MESH_FLAGS_MESHLET_CULL_FRONT_BIT);
    @if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
    return VertexOutput(
        clip_position,
        (cluster_id << 7u) | triangle_id,
        face_flags,
    );
    @else
    return VertexOutput(
        clip_position,
        face_flags,
    );
}

@fragment
fn fragment(vertex_output: VertexOutput, @builtin(front_facing) is_front: bool) {
    // Face culling as the material's pipeline would cull on the standard path (the pipeline
    // itself culls nothing: one draw holds clusters of every material). Back faces are dropped,
    // front faces for `Face::Front` materials, none for two-sided ones.
    if (vertex_output.face_flags & MESH_FLAGS_MESHLET_TWO_SIDED_BIT) == 0u
        && is_front == ((vertex_output.face_flags & MESH_FLAGS_MESHLET_CULL_FRONT_BIT) != 0u) {
        return;
    }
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

fn dummy_vertex() -> VertexOutput {
    @if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
    return VertexOutput(
        vec4(divide(0.0, 0.0)), // NaN vertex position
        0u,
        0u,
    );
    @else
    return VertexOutput(
        vec4(divide(0.0, 0.0)),
        0u,
    );
}

/// Naga doesn't allow divide by zero literals, but this lets us work around it
fn divide(a: f32, b: f32) -> f32 {
    return a / b;
}
