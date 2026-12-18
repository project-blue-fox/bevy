//! Rasterizes the clusters chosen by `virtual_shadow_cull.wesl` into the physical pages of a virtual
//! shadow map: in each cluster's clipmap level, every texel looks up its page and writes its depth with
//! `textureAtomicMax` only where the page's static casters are rendered this frame. Meshlet casters are
//! static: with static separation they also write the static layer of pages under dynamic casters
//! (`ENTRY_STATIC_VALID`), which then render only their dynamic casters over that depth.
//!
//! A hardware-rasterized cluster is clipped to the pages it has to cover (`raster_rects`, from the cull)
//! with clip distances where the device has them (`VSM_CLIP_DISTANCES`, vertex stage only: a fragment
//! input cannot carry them, hence `FragmentInput`).
//!
//! The level's clip space is mirrored against Bevy's cascades (texel rows grow with light-space y), so
//! the software rasterizer swaps the winding to keep culling the faces Bevy's shadow passes cull.

import package::meshlet::bindings::{
    meshlets,
    meshlet_instance_uniforms,
    meshlet_raster_clusters,
    meshlet_software_raster_cluster_count,
    meshlet_visibility_buffer,
    get_meshlet_vertex_count,
    get_meshlet_triangle_count,
    get_meshlet_vertex_id,
    get_meshlet_vertex_position,
};
import package::render::mesh_functions::mesh_position_local_to_world;
import package::virtual_shadows::types::{
    PAGE_SIZE, ENTRY_PHYS_MASK, ENTRY_STATIC_RENDER, ENTRY_STATIC_VALID, VirtualShadowUniform,
    page_slot, entry_index, pool_page_origin, FLAG_COUNT_FRAGMENTS,
};
import bevy_render::maths::affine3_to_square;

@if(VSM_CLIP_DISTANCES)
enable clip_distances;

const LEVEL_SHIFT: u32 = 28u;
const INSTANCE_MASK: u32 = 0x0FFFFFFFu;

@group(1) @binding(0) var<uniform> vsm: VirtualShadowUniform;
@group(1) @binding(1) var<storage, read> page_table: array<u32>;
/// The pages each hardware-rasterized cluster covers (`pack_rect` in `virtual_shadow_cull.wesl`), by
/// its draw instance.
@group(1) @binding(2) var<storage, read> raster_rects: array<vec2<u32>>;
/// The virtual shadow map's raster counters: with `FLAG_COUNT_FRAGMENTS`, words 10 and 11 count the
/// hardware raster's fragments that wrote a page and those whose page was not to be rendered.
@group(1) @binding(3) var<storage, read_write> raster_stats: array<atomic<u32>, 12>;

var<immediate> rightmost_slot: u32;

/// The physical texel (combined layer) of virtual texel `texel` of `level` in `xy`, and whether its
/// page keeps a static layer in `z` (1 or 0); `x` is `u32::MAX` when its page's static casters are not
/// rendered this frame.
fn physical_texel(level: u32, texel: vec2<u32>) -> vec3<u32> {
    let n = vsm.pages_per_side;
    let page = vsm.levels[level].origin_page + vec2<i32>(texel / PAGE_SIZE);
    let entry = page_table[entry_index(level, page_slot(page, n), n)];
    if (entry & ENTRY_STATIC_RENDER) == 0u {
        return vec3(0xFFFFFFFFu);
    }
    return vec3(
        pool_page_origin(entry & ENTRY_PHYS_MASK, vsm.pool_columns) + texel % PAGE_SIZE,
        select(0u, 1u, (entry & ENTRY_STATIC_VALID) != 0u),
    );
}

/// Whether the texel's page was rendered (and written).
fn write_depth(level: u32, texel: vec2<u32>, depth: f32) -> bool {
    let physical = physical_texel(level, texel);
    if physical.x == 0xFFFFFFFFu { return false; }
    let bits = bitcast<u32>(clamp(depth, 0.0, 1.0));
    textureAtomicMax(meshlet_visibility_buffer, physical.xy, bits);
    if physical.z != 0u {
        // A named coordinate: naga's MSL output of an atomic's coordinate expression lost its
        // parentheses.
        let static_texel = physical.xy + vec2(0u, vsm.static_row_offset);
        textureAtomicMax(meshlet_visibility_buffer, static_texel, bits);
    }
    return true;
}

var<workgroup> viewport_vertices: array<vec3f, 256>;

@compute
@workgroup_size(128, 1, 1) // 1 cluster per workgroup, 1 triangle per thread
fn rasterize_cluster(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
) {
    let cluster_id = workgroup_id.x + workgroup_id.y * num_workgroups.x;
    if cluster_id >= meshlet_software_raster_cluster_count { return; }
    let instanced_offset = meshlet_raster_clusters[cluster_id];
    let level = instanced_offset.instance_id >> LEVEL_SHIFT;
    let instance_id = instanced_offset.instance_id & INSTANCE_MASK;
    var meshlet = meshlets[instanced_offset.offset];
    let clip_from_world = vsm.levels[level].clip_from_world;
    let size = f32(vsm.virtual_size);

    let world_from_local = affine3_to_square(meshlet_instance_uniforms[instance_id].world_from_local);
    for (var i = 0u; i <= 128u; i += 128u) {
        let vertex_id = local_invocation_index + i;
        if vertex_id < get_meshlet_vertex_count(&meshlet) {
            let local = get_meshlet_vertex_position(&meshlet, vertex_id);
            let world = mesh_position_local_to_world(world_from_local, vec4(local, 1.0));
            let clip = clip_from_world * vec4(world.xyz, 1.0);
            // Orthographic: w is 1. Texel rows from the top of the viewport.
            let xy = vec2(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5) * size;
            viewport_vertices[vertex_id] = vec3(xy, clip.z);
        }
    }
    workgroupBarrier();

    let triangle_id = local_invocation_index;
    if triangle_id >= get_meshlet_triangle_count(&meshlet) { return; }
    let index_ids = meshlet.start_index_id + (triangle_id * 3u) + vec3(0u, 1u, 2u);
    // Mirrored clip space: the reverse of the order Bevy's rasterizer uses.
    let vertex_0 = viewport_vertices[get_meshlet_vertex_id(index_ids[0])];
    let vertex_1 = viewport_vertices[get_meshlet_vertex_id(index_ids[1])];
    let vertex_2 = viewport_vertices[get_meshlet_vertex_id(index_ids[2])];

    let triangle_double_area = edge_function(vertex_0.xy, vertex_1.xy, vertex_2.xy);
    if triangle_double_area <= 0.0 { return; }

    let w_x = vec3(vertex_1.y - vertex_2.y, vertex_2.y - vertex_0.y, vertex_0.y - vertex_1.y);
    let w_y = vec3(vertex_2.x - vertex_1.x, vertex_0.x - vertex_2.x, vertex_1.x - vertex_0.x);
    let vertices_z = vec3(vertex_0.z, vertex_1.z, vertex_2.z) / triangle_double_area;
    let z_x = dot(vertices_z, w_x);
    let z_y = dot(vertices_z, w_y);

    let min_x = max(floor(min3(vertex_0.x, vertex_1.x, vertex_2.x)), 0.0);
    let min_y = max(floor(min3(vertex_0.y, vertex_1.y, vertex_2.y)), 0.0);
    let max_x = min(ceil(max3(vertex_0.x, vertex_1.x, vertex_2.x)), size - 1.0);
    let max_y = min(ceil(max3(vertex_0.y, vertex_1.y, vertex_2.y)), size - 1.0);
    if min_x > max_x || min_y > max_y { return; }

    let starting_pixel = vec2(min_x, min_y) + 0.5;
    var w_row = vec3(
        edge_function(vertex_1.xy, vertex_2.xy, starting_pixel),
        edge_function(vertex_2.xy, vertex_0.xy, starting_pixel),
        edge_function(vertex_0.xy, vertex_1.xy, starting_pixel),
    );
    var z_row = dot(vertices_z, w_row);

    for (var y = min_y; y <= max_y; y += 1.0) {
        var w = w_row;
        var z = z_row;
        for (var x = min_x; x <= max_x; x += 1.0) {
            if min3(w[0], w[1], w[2]) >= 0.0 {
                write_depth(level, vec2(u32(x), u32(y)), z);
            }
            w += w_x;
            z += z_x;
        }
        w_row += w_y;
        z_row += z_y;
    }
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) level: u32,
    /// The depth, outside the clip volume's z so that no caster is clipped towards the light.
    @location(1) depth: f32,
    @if(VSM_CLIP_DISTANCES)
    @builtin(clip_distances) clip_distances: array<f32, 4>,
}

/// `VertexOutput` without the clip distances.
struct FragmentInput {
    @builtin(position) position: vec4<f32>,
    @location(0) @interpolate(flat) level: u32,
    @location(1) depth: f32,
}

/// Distances of the level's clip position `clip` inside the pages the hardware-rasterized cluster
/// `hw_index` has to cover, in texels (negative outside); unclipped past `raster_rects`.
fn page_clip_distances(hw_index: u32, clip: vec2<f32>) -> array<f32, 4> {
    if hw_index >= arrayLength(&raster_rects) {
        return array(1.0, 1.0, 1.0, 1.0);
    }
    let packed = raster_rects[hw_index];
    let lo = vec2<f32>(vec2(packed.x & 0xffffu, packed.x >> 16u) * PAGE_SIZE);
    let hi = vec2<f32>((vec2(packed.y & 0xffffu, packed.y >> 16u) + 1u) * PAGE_SIZE);
    // The level's texel, row 0 at the top, as the fragment addresses it.
    let texel = vec2(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5) * f32(vsm.virtual_size);
    return array(texel.x - lo.x, hi.x - texel.x, texel.y - lo.y, hi.y - texel.y);
}

@vertex
fn vertex(@builtin(instance_index) instance_index: u32, @builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let cluster_id = rightmost_slot - instance_index;
    let instanced_offset = meshlet_raster_clusters[cluster_id];
    let level = instanced_offset.instance_id >> LEVEL_SHIFT;
    let instance_id = instanced_offset.instance_id & INSTANCE_MASK;
    var meshlet = meshlets[instanced_offset.offset];
    let triangle_id = vertex_index / 3u;
    var out: VertexOutput;
    if triangle_id >= get_meshlet_triangle_count(&meshlet) {
        out.position = vec4(divide(0.0, 0.0));
        return out;
    }
    let vertex_id = get_meshlet_vertex_id(meshlet.start_index_id + vertex_index);
    let world_from_local = affine3_to_square(meshlet_instance_uniforms[instance_id].world_from_local);
    let local = get_meshlet_vertex_position(&meshlet, vertex_id);
    let world = mesh_position_local_to_world(world_from_local, vec4(local, 1.0));
    let clip = vsm.levels[level].clip_from_world * vec4(world.xyz, 1.0);
    out.position = vec4(clip.xy, 0.5, 1.0);
    out.level = level;
    out.depth = clip.z;
@if(VSM_CLIP_DISTANCES)
    out.clip_distances = page_clip_distances(instance_index, clip.xy);
    return out;
}

@fragment
fn fragment(in: FragmentInput) {
    let written = write_depth(in.level, vec2<u32>(in.position.xy), in.depth);
    if (vsm.flags & FLAG_COUNT_FRAGMENTS) != 0u {
        atomicAdd(&raster_stats[select(11u, 10u, written)], 1u);
    }
}

fn edge_function(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

fn min3(a: f32, b: f32, c: f32) -> f32 {
    return min(a, min(b, c));
}

fn max3(a: f32, b: f32, c: f32) -> f32 {
    return max(a, max(b, c));
}

/// Naga doesn't allow divide by zero literals, but this lets us work around it
fn divide(a: f32, b: f32) -> f32 {
    return a / b;
}
