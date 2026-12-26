import bevy_core_pipeline::fullscreen_vertex_shader::FullscreenVertexOutput;
import package::meshlet::bindings::InstancedOffset;

@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
@group(0) @binding(0) var meshlet_visibility_buffer: texture_storage_2d<r64uint, read>;
@else
@group(0) @binding(0) var meshlet_visibility_buffer: texture_storage_2d<r32uint, read>;
@group(0) @binding(1) var<storage, read> meshlet_raster_clusters: array<InstancedOffset>;  // Per cluster
@group(0) @binding(2) var<storage, read> meshlet_instance_material_ids: array<u32>; // Per entity instance
@if(MESHLET_STAND_IN_GROUPS)
@group(0) @binding(3) var<storage, read> meshlet_instance_stand_in_groups: array<u32>; // Per entity instance

/// The visibility buffer covers the pass's viewport, which may start anywhere in the target.
fn visibility_pixel(in: FullscreenVertexOutput) -> vec2<u32> {
    return vec2<u32>(in.uv * vec2<f32>(textureDimensions(meshlet_visibility_buffer)));
}

/// This pass writes out the depth texture.
@fragment
fn resolve_depth(in: FullscreenVertexOutput) -> @builtin(frag_depth) f32 {
    let visibility = textureLoad(meshlet_visibility_buffer, visibility_pixel(in)).r;
    @if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
    let depth = u32(visibility >> 32u);
    @else
    let depth = visibility;

    if depth == 0u { discard; }

    return bitcast<f32>(depth);
}

/// This pass writes out the material depth texture.
@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
@fragment
fn resolve_material_depth(in: FullscreenVertexOutput) -> @builtin(frag_depth) f32 {
    let visibility = textureLoad(meshlet_visibility_buffer, visibility_pixel(in)).r;

    let depth = visibility >> 32u;
    if depth == 0lu { discard; }

    let cluster_id = u32(visibility) >> 7u;
    let instance_id = meshlet_raster_clusters[cluster_id].instance_id;
    let material_id = meshlet_instance_material_ids[instance_id];
    return f32(material_id) / 65535.0;
}

struct MaterialDepthAndStandInGroup {
    @builtin(frag_depth) depth: f32,
    @location(0) stand_in_group: u32,
}

/// The material depth texture, and the stand-in group of each pixel's instance for ray-traced lighting
/// (0 for none; the target is cleared to 0 where no meshlet was drawn).
@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT && MESHLET_STAND_IN_GROUPS)
@fragment
fn resolve_material_depth_and_stand_in_groups(in: FullscreenVertexOutput) -> MaterialDepthAndStandInGroup {
    let visibility = textureLoad(meshlet_visibility_buffer, visibility_pixel(in)).r;

    let depth = visibility >> 32u;
    if depth == 0lu { discard; }

    let cluster_id = u32(visibility) >> 7u;
    let instance_id = meshlet_raster_clusters[cluster_id].instance_id;
    let material_id = meshlet_instance_material_ids[instance_id];
    return MaterialDepthAndStandInGroup(f32(material_id) / 65535.0, meshlet_instance_stand_in_groups[instance_id]);
}
