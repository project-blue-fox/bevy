//! Culling of meshlet instances, BVH nodes and clusters for a virtual shadow map: one batched chain
//! for every clipmap level at once (Nanite's multi-view culling), instead of a chain per shadow view.
//!
//! A queue entry carries its clipmap level in the top bits of `instance_id`. An instance enters once
//! per level whose pages to render (the render mask) its bounds touch; BVH nodes and clusters are then
//! tested against that level only: its region, its render mask, and LOD from its texel size (the
//! projection is orthographic, so the error is distance-independent).

import package::meshlet::bindings::{
    BvhNode, MeshletCullData, MeshletAabb, MeshletAabbErrorOffset, InstancedOffset, get_aabb,
    get_aabb_error, get_aabb_child_offset,
};
import package::render::mesh_types::Mesh;
import package::virtual_shadows::types::{
    PAGE_SIZE, MASK_STATIC_RENDER, VirtualShadowUniform, mask_level_size, mask_mip_offset,
};
import bevy_render::maths::affine3_to_square;

const LEVEL_SHIFT: u32 = 28u;
const INSTANCE_MASK: u32 = 0x0FFFFFFFu;

struct Dispatch {
    x: atomic<u32>,
    y: u32,
    z: u32,
}

struct DrawArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

/// Counters and indirect arguments of the chain (byte offsets used on the CPU in brackets).
struct CullState {
    bvh_count: array<atomic<u32>, 2>,     // [0]
    cluster_count: atomic<u32>,           // [8]
    dropped: atomic<u32>,                 // [12]
    bvh_dispatch: array<Dispatch, 2>,     // [16]
    cluster_dispatch: Dispatch,           // [40]
    sw_dispatch: Dispatch,                // [52]
    hw_draw: DrawArgs,                    // [64]
    // Statistics, read back with the page statistics.
    instance_entries: atomic<u32>,        // [80] (instance, level) pairs that enter the BVH
    bvh_nodes: atomic<u32>,               // [84] BVH children kept
    clusters: atomic<u32>,                // [88] clusters rasterized
    _pad: u32,                            // [92]
}

struct Constants {
    instance_count: u32,
    rightmost_slot: u32,
    /// 1 when this BVH pass reads queue A (and writes B), 0 for the other way round.
    read_from_a: u32,
    lod_threshold_texels: f32,
}
var<immediate> constants: Constants;

@group(0) @binding(0) var<uniform> vsm: VirtualShadowUniform;
@group(0) @binding(1) var<storage, read> page_table: array<u32>;
@group(0) @binding(2) var<storage, read> render_mask: array<u32>;
@group(0) @binding(3) var<storage, read> instance_uniforms: array<Mesh>;
@group(0) @binding(4) var<storage, read> instance_visibility: array<u32>;
@group(0) @binding(5) var<storage, read> instance_aabbs: array<MeshletAabb>;
@group(0) @binding(6) var<storage, read> instance_bvh_root_nodes: array<u32>;
@group(0) @binding(7) var<storage, read> bvh_nodes: array<BvhNode>;
@group(0) @binding(8) var<storage, read> cull_data: array<MeshletCullData>;
@group(0) @binding(9) var<storage, read_write> bvh_queue_a: array<InstancedOffset>;
@group(0) @binding(10) var<storage, read_write> bvh_queue_b: array<InstancedOffset>;
@group(0) @binding(11) var<storage, read_write> cluster_queue: array<InstancedOffset>;
@group(0) @binding(12) var<storage, read_write> raster_clusters: array<InstancedOffset>;
@group(0) @binding(13) var<storage, read_write> state: CullState;
@group(0) @binding(14) var<storage, read_write> sw_count: atomic<u32>;
/// Per hardware-rasterized cluster (its index from the right end of `raster_clusters`): the pages its
/// draw has to cover (`pack_rect`), for the raster's clip distances. Clusters past its length are drawn
/// unclipped.
@group(0) @binding(15) var<storage, read_write> raster_rects: array<vec2<u32>>;

/// Resets the counters and the indirect arguments.
@compute
@workgroup_size(1, 1, 1)
fn cull_begin() {
    for (var i = 0u; i < 2u; i += 1u) {
        atomicStore(&state.bvh_count[i], 0u);
        atomicStore(&state.bvh_dispatch[i].x, 0u);
        state.bvh_dispatch[i].y = 1u;
        state.bvh_dispatch[i].z = 1u;
    }
    atomicStore(&state.cluster_count, 0u);
    atomicStore(&state.dropped, 0u);
    atomicStore(&state.cluster_dispatch.x, 0u);
    state.cluster_dispatch.y = 1u;
    state.cluster_dispatch.z = 1u;
    atomicStore(&state.sw_dispatch.x, 0u);
    state.sw_dispatch.y = 1u;
    state.sw_dispatch.z = 1u;
    // 128 triangles of 3 vertices per hardware-rasterized cluster.
    state.hw_draw.vertex_count = 128u * 3u;
    atomicStore(&state.hw_draw.instance_count, 0u);
    state.hw_draw.first_vertex = 0u;
    state.hw_draw.first_instance = 0u;
    atomicStore(&sw_count, 0u);
    atomicStore(&state.instance_entries, 0u);
    atomicStore(&state.bvh_nodes, 0u);
    atomicStore(&state.clusters, 0u);
}

/// Whether the static casters of any page of `level_index` in the region-relative page rectangle
/// `lo..=hi` are rendered this frame, from the render mask's mips (at most 3 x 3 words read). Meshlet
/// instances are static casters: pages that render only their dynamic casters skip them.
fn rect_needs_render(level_index: u32, lo: vec2<u32>, hi: vec2<u32>) -> bool {
    let n = vsm.pages_per_side;
    var mip = 0u;
    while any(((hi - lo) >> vec2(mip)) > vec2(1u)) {
        mip += 1u;
    }
    let a = lo >> vec2(mip);
    let b = hi >> vec2(mip);
    let size = n >> mip;
    let base = level_index * mask_level_size(n) + mask_mip_offset(n, mip);
    for (var y = a.y; y <= b.y; y += 1u) {
        for (var x = a.x; x <= b.x; x += 1u) {
            if (render_mask[base + y * size + x] & MASK_STATIC_RENDER) != 0u {
                return true;
            }
        }
    }
    return false;
}

/// The pages of `level_index` whose static casters render this frame under the light-space bounds
/// `bounds` (`light_bounds`): their bounding rectangle (region-relative pages, `min.xy`, `max.xy`
/// inclusive), found on the coarsest render mask mip where the bounds span at most 8 cells. A large
/// cluster's draw is clipped to it: without, its triangles rasterize over the level wherever they reach
/// (a floor of Sponza or a street of the Bistro over millions of texels), although only a few pages
/// under it render. `max < min` when no page renders.
fn render_rect(level_index: u32, bounds: vec4<f32>) -> vec4<u32> {
    let none = vec4(1u, 1u, 0u, 0u);
    let level = vsm.levels[level_index];
    let page_size = level.texel_size * f32(PAGE_SIZE);
    let first = vec2<i32>(floor(bounds.xy / page_size)) - level.origin_page;
    let last_page = vec2<i32>(floor(bounds.zw / page_size)) - level.origin_page;
    let last = i32(vsm.pages_per_side) - 1;
    if any(last_page < vec2(0)) || any(first > vec2(last)) {
        return none;
    }
    let lo = vec2<u32>(clamp(first, vec2(0), vec2(last)));
    let hi = vec2<u32>(clamp(last_page, vec2(0), vec2(last)));
    let n = vsm.pages_per_side;
    var mip = 0u;
    while any(((hi - lo) >> vec2(mip)) > vec2(7u)) {
        mip += 1u;
    }
    let a = lo >> vec2(mip);
    let b = hi >> vec2(mip);
    let size = n >> mip;
    let base = level_index * mask_level_size(n) + mask_mip_offset(n, mip);
    var cells_min = vec2(0xffffffffu);
    var cells_max = vec2(0u);
    for (var y = a.y; y <= b.y; y += 1u) {
        for (var x = a.x; x <= b.x; x += 1u) {
            if (render_mask[base + y * size + x] & MASK_STATIC_RENDER) != 0u {
                cells_min = min(cells_min, vec2(x, y));
                cells_max = max(cells_max, vec2(x, y));
            }
        }
    }
    if any(cells_min > cells_max) {
        return none;
    }
    return vec4(max(cells_min << vec2(mip), lo), min(((cells_max + 1u) << vec2(mip)) - 1u, hi));
}

/// A rectangle of `render_rect` in a slot of `raster_rects` (`virtual_shadow_raster.wesl` unpacks it).
fn pack_rect(rect: vec4<u32>) -> vec2<u32> {
    return vec2(rect.x | (rect.y << 16u), rect.z | (rect.w << 16u));
}

/// The light-space x and y bounds of a local-space box placed by `world_from_local`.
fn light_bounds(aabb: MeshletAabb, world_from_local: mat4x4<f32>) -> vec4<f32> {
    let light_from_local = vsm.light_from_world * world_from_local;
    let center = (light_from_local * vec4(aabb.center, 1.0)).xy;
    let m = mat3x3<f32>(light_from_local[0].xyz, light_from_local[1].xyz, light_from_local[2].xyz);
    let half = (abs(m[0]) * aabb.half_extent.x + abs(m[1]) * aabb.half_extent.y
        + abs(m[2]) * aabb.half_extent.z).xy;
    return vec4(center - half, center + half);
}

/// Whether a box touches a page of `level_index` that is rendered this frame.
fn box_needs_render(aabb: MeshletAabb, world_from_local: mat4x4<f32>, level_index: u32) -> bool {
    let level = vsm.levels[level_index];
    let bounds = light_bounds(aabb, world_from_local);
    let page_size = level.texel_size * f32(PAGE_SIZE);
    let lo = vec2<i32>(floor(bounds.xy / page_size)) - level.origin_page;
    let hi = vec2<i32>(floor(bounds.zw / page_size)) - level.origin_page;
    let last = i32(vsm.pages_per_side) - 1;
    if any(hi < vec2(0)) || any(lo > vec2(last)) {
        return false;
    }
    return rect_needs_render(
        level_index,
        vec2<u32>(clamp(lo, vec2(0), vec2(last))),
        vec2<u32>(clamp(hi, vec2(0), vec2(last))),
    );
}

/// Whether a simplification error is below the LOD threshold in texels of `level_index`.
fn error_is_imperceptible(simplification_error: f32, world_from_local: mat4x4<f32>, level_index: u32) -> bool {
    let world_scale = max(length(world_from_local[0]), max(length(world_from_local[1]), length(world_from_local[2])));
    return simplification_error * world_scale < constants.lod_threshold_texels * vsm.levels[level_index].texel_size;
}

fn world_from_local(instance_id: u32) -> mat4x4<f32> {
    return affine3_to_square(instance_uniforms[instance_id].world_from_local);
}

fn push_bvh_node(write_to_a: bool, value: InstancedOffset) {
    let slot = select(1u, 0u, write_to_a);
    let id = atomicAdd(&state.bvh_count[slot], 1u);
    if id > constants.rightmost_slot {
        atomicAdd(&state.dropped, 1u);
        return;
    }
    if write_to_a {
        bvh_queue_a[id] = value;
    } else {
        bvh_queue_b[id] = value;
    }
    // 16 nodes per workgroup of `cull_bvh`.
    if (id & 15u) == 0u {
        atomicAdd(&state.bvh_dispatch[slot].x, 1u);
    }
}

@compute
@workgroup_size(128, 1, 1)
fn cull_instances(@builtin(global_invocation_id) global_invocation_id: vec3<u32>) {
    let instance_id = global_invocation_id.x;
    if instance_id >= constants.instance_count { return; }
    // A set bit hides the instance from this view (render layers, `NotShadowCaster`).
    if extractBits(instance_visibility[instance_id >> 5u], instance_id & 31u, 1u) != 0u { return; }
    let aabb = instance_aabbs[instance_id];
    let transform = world_from_local(instance_id);
    let root = instance_bvh_root_nodes[instance_id];
    for (var level = 0u; level < vsm.level_count; level += 1u) {
        if box_needs_render(aabb, transform, level) {
            atomicAdd(&state.instance_entries, 1u);
            push_bvh_node(true, InstancedOffset(instance_id | (level << LEVEL_SHIFT), root));
        }
    }
}

@compute
@workgroup_size(128, 1, 1) // 8 threads per node, 16 nodes per workgroup
fn cull_bvh(@builtin(global_invocation_id) global_invocation_id: vec3<u32>) {
    let node = global_invocation_id.x >> 3u;
    let subnode = global_invocation_id.x & 7u;
    let read_from_a = constants.read_from_a != 0u;
    let count = atomicLoad(&state.bvh_count[select(1u, 0u, read_from_a)]);
    if node >= count || node > constants.rightmost_slot { return; }
    var entry: InstancedOffset;
    if read_from_a {
        entry = bvh_queue_a[node];
    } else {
        entry = bvh_queue_b[node];
    }
    let instance_id = entry.instance_id & INSTANCE_MASK;
    let level = entry.instance_id >> LEVEL_SHIFT;
    let bvh_node = &bvh_nodes[entry.offset];

    var aabb_error_offset = (*bvh_node).aabbs[subnode];
    let aabb = get_aabb(&aabb_error_offset);
    let parent_error = get_aabb_error(&aabb_error_offset);
    let child_offset = get_aabb_child_offset(&aabb_error_offset);
    let child_count = extractBits((*bvh_node).child_counts[subnode >> 2u], (subnode & 3u) * 8u, 8u);
    if child_count == 0u { return; }

    let transform = world_from_local(instance_id);
    // A coarser LOD in an ancestor is enough when the parent error is below a texel.
    if error_is_imperceptible(parent_error, transform, level) || !box_needs_render(aabb, transform, level) {
        return;
    }

    atomicAdd(&state.bvh_nodes, 1u);
    if child_count == 255u {
        push_bvh_node(!read_from_a, InstancedOffset(entry.instance_id, child_offset));
        return;
    }
    let base = atomicAdd(&state.cluster_count, child_count);
    let end = base + child_count;
    if end > constants.rightmost_slot + 1u {
        atomicAdd(&state.dropped, child_count);
        return;
    }
    for (var k = 0u; k < child_count; k += 1u) {
        cluster_queue[base + k] = InstancedOffset(entry.instance_id, child_offset + k);
    }
    atomicMax(&state.cluster_dispatch.x, (end + 127u) >> 7u);
}

@compute
@workgroup_size(128, 1, 1) // 1 cluster per thread
fn cull_clusters(@builtin(global_invocation_id) global_invocation_id: vec3<u32>) {
    let i = global_invocation_id.x;
    if i >= atomicLoad(&state.cluster_count) || i > constants.rightmost_slot { return; }
    let entry = cluster_queue[i];
    let instance_id = entry.instance_id & INSTANCE_MASK;
    let level = entry.instance_id >> LEVEL_SHIFT;
    var aabb_error_offset = cull_data[entry.offset].aabb;
    let aabb = get_aabb(&aabb_error_offset);
    let error = get_aabb_error(&aabb_error_offset);
    let transform = world_from_local(instance_id);
    // The cluster's own error must be below a texel (its parent's was not, or the BVH stopped).
    if !error_is_imperceptible(error, transform, level) || !box_needs_render(aabb, transform, level) {
        return;
    }

    // Small clusters go to the software rasterizer, large ones to the hardware one.
    let bounds = light_bounds(aabb, transform);
    let texels = (bounds.zw - bounds.xy) / vsm.levels[level].texel_size;
    var slot: u32;
    if all(texels <= vec2(64.0)) {
        slot = atomicAdd(&sw_count, 1u);
        if slot > constants.rightmost_slot {
            atomicAdd(&state.dropped, 1u);
            return;
        }
    } else {
        let hw = atomicAdd(&state.hw_draw.instance_count, 1u);
        if hw > constants.rightmost_slot {
            atomicAdd(&state.dropped, 1u);
            return;
        }
        slot = constants.rightmost_slot - hw;
        if hw < arrayLength(&raster_rects) {
            raster_rects[hw] = pack_rect(render_rect(level, bounds));
        }
    }
    raster_clusters[slot] = entry;
    atomicAdd(&state.clusters, 1u);
}

/// The software raster's dispatch: one workgroup per cluster, in two dimensions past 65535.
@compute
@workgroup_size(1, 1, 1)
fn prepare_raster() {
    let rightmost = constants.rightmost_slot;
    let total = min(atomicLoad(&sw_count), rightmost + 1u);
    let hw = atomicLoad(&state.hw_draw.instance_count);
    // Software and hardware clusters share the list from both ends; never let them overlap.
    let hw_kept = min(hw, rightmost + 1u - total);
    atomicStore(&state.hw_draw.instance_count, hw_kept);
    atomicStore(&sw_count, total);
    let x = min(total, 65535u);
    atomicStore(&state.sw_dispatch.x, x);
    state.sw_dispatch.y = select(1u, (total + 65534u) / 65535u, total > 0u);
}
