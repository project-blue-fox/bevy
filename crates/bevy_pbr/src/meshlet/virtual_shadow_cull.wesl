//! Culling of meshlet instances, BVH nodes and clusters for a virtual shadow map: one batched chain
//! for every clipmap level at once (Nanite's multi-view culling), instead of a chain per shadow view.
//!
//! A queue entry carries its clipmap level in the top bits of `instance_id`. An instance enters once
//! per level whose pages to render (the render mask) its bounds touch; BVH nodes and clusters are then
//! tested against that level only: its region, its render mask, and LOD from its texel size (the
//! projection is orthographic, so the error is distance-independent).

import package::meshlet::bindings::{
    BvhNode, MeshletCullData, MeshletAabb, MeshletAabbErrorOffset, InstancedOffset, get_aabb,
    get_aabb_error, get_aabb_child_offset, MeshletInstanceAabb, INSTANCE_NOT_DRAWN, MeshletRasterBins,
    MASKED_SOFTWARE_RASTER_BIT, CLOSED_LEAF, request_priority,
};
import package::meshlet::virtual_shadow_pages::{ShadowPoses, has_shadow_pose, is_dynamic_caster};
import package::render::mesh_types::Mesh;
import package::virtual_shadows::types::{
    PAGE_SIZE, ENTRY_MAPPED, ENTRY_DYNAMIC_NEXT, ENTRY_REDRAW_NEXT, ENTRY_STATIC_RENDER, ENTRY_COARSE, MASK_RENDER, MASK_REQUESTED, MASK_STATIC_RENDER,
    VirtualShadowUniform, entry_index, mask_level_size, mask_mip_offset, page_slot, redraw_interval, redraw_turn,
    DEFORMATION_TRAVEL,
};
import bevy_render::maths::affine3_to_square;

const LEVEL_SHIFT: u32 = 28u;
const INSTANCE_MASK: u32 = 0x0FFFFFFFu;

struct Dispatch {
    x: atomic<u32>,
    /// Rows past the workgroup limit per dimension, see `dispatch_x`.
    y: atomic<u32>,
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
    clusters: atomic<u32>,                // [88] clusters rasterized, masked ones included
    lod_threshold_texels: f32,            // [92] the threshold these numbers were made with
    // Since the last readback, which a frame's own counters would miss; the CPU clears both.
    window_dropped: atomic<u32>,          // [96] clusters and nodes dropped
    window_needed: atomic<u32>,           // [100] most cluster slots one frame needed
    masked_software: u32,                 // [104] masked clusters in the software raster (`virtual_shadow_bins.wesl`)
}

struct Constants {
    instance_count: u32,
    rightmost_slot: u32,
    /// 1 when this BVH pass reads queue A (and writes B), 0 for the other way round.
    read_from_a: u32,
    lod_threshold_texels: f32,
    /// The device's `max_compute_workgroups_per_dimension`: the row width of the 2D dispatches.
    dispatch_width: u32,
    /// `cull_instances`: 0 for the entities' slots, the start of the GPU range for assemblies' parts.
    first_instance: u32,
    /// The word of `page_requests` the shadow map's request array begins at.
    requests_first: u32,
    /// The priority of a leaf whose parent error is exactly at the threshold.
    priority_one: u32,
}
var<immediate> constants: Constants;

@group(0) @binding(0) var<uniform> vsm: VirtualShadowUniform;
/// Dynamic casters mark their pages (`ENTRY_DYNAMIC_NEXT`, `ENTRY_REDRAW_NEXT`).
@group(0) @binding(1) var<storage, read_write> page_table: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read> render_mask: array<u32>;
@group(0) @binding(3) var<storage, read> instance_uniforms: array<Mesh>;
@group(0) @binding(4) var<storage, read> instance_visibility: array<u32>;
@group(0) @binding(5) var<storage, read> instance_aabbs: array<MeshletInstanceAabb>;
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
@group(0) @binding(16) var<storage, read> shadow_poses: ShadowPoses;
/// The capacity statistics of the main chain and the page request arrays behind them (`requests.rs`).
@group(0) @binding(17) var<storage, read_write> page_requests: array<atomic<u32>>;

// `cull_clusters` only: the raster bin of each instance (0: opaque), the map's bins and the masked clusters
// waiting for their bin (`virtual_shadow_bins.wesl`).
@group(1) @binding(0) var<storage, read> instance_raster_bins: array<u32>;
@group(1) @binding(1) var<storage, read_write> masked_bins: MeshletRasterBins;
@group(1) @binding(2) var<storage, read_write> masked_staging: array<InstancedOffset>;
/// As `raster_rects`, by the slot of `masked_staging`.
@group(1) @binding(3) var<storage, read_write> masked_rects: array<vec2<u32>>;

/// Resets the counters and the indirect arguments.
@compute
@workgroup_size(1, 1, 1)
fn cull_begin() {
    for (var i = 0u; i < 2u; i += 1u) {
        atomicStore(&state.bvh_count[i], 0u);
        atomicStore(&state.bvh_dispatch[i].x, 0u);
        atomicStore(&state.bvh_dispatch[i].y, 1u);
        state.bvh_dispatch[i].z = 1u;
    }
    atomicStore(&state.cluster_count, 0u);
    atomicStore(&state.dropped, 0u);
    atomicStore(&state.cluster_dispatch.x, 0u);
    atomicStore(&state.cluster_dispatch.y, 1u);
    state.cluster_dispatch.z = 1u;
    atomicStore(&state.sw_dispatch.x, 0u);
    atomicStore(&state.sw_dispatch.y, 1u);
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
    // Numbers of another threshold say nothing about this one.
    if state.lod_threshold_texels != constants.lod_threshold_texels {
        atomicStore(&state.window_dropped, 0u);
        atomicStore(&state.window_needed, 0u);
    }
    state.lod_threshold_texels = constants.lod_threshold_texels;
    state.masked_software = 0u;
}

/// The pages an instance draws into: a static caster into those whose static casters are rendered this
/// frame, a dynamic one into every page that is rendered.
fn page_class(instance_id: u32) -> u32 {
    let dynamic = is_dynamic_caster(instance_uniforms[instance_id].flags, vsm.flags);
    return select(MASK_STATIC_RENDER, MASK_RENDER, dynamic);
}

/// Whether any page of `level_index` in the region-relative page rectangle `lo..=hi` has one of
/// `class_bits` (`MASK_*`), from the render mask's mips (at most 3 x 3 words read).
fn rect_needs_render(level_index: u32, lo: vec2<u32>, hi: vec2<u32>, class_bits: u32) -> bool {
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
            if (render_mask[base + y * size + x] & class_bits) != 0u {
                return true;
            }
        }
    }
    return false;
}

/// Cells per side of the grid `render_rects` searches (bounds span at most 16 cells of a render mask
/// mip, plus one for alignment).
const RECT_GRID: u32 = 17u;

/// Up to two rectangles of region-relative pages (`min.xy`, `max.xy` inclusive; `max < min`: none).
struct RenderRects {
    a: vec4<u32>,
    b: vec4<u32>,
}

/// The box (cells: `x0, y0, x1, y1`) of the set cells of rows `r0..=r1`, `max < min` without any.
fn rows_box(rows: ptr<function, array<u32, RECT_GRID>>, r0: u32, r1: u32) -> vec4<u32> {
    var mask = 0u;
    var y0 = 0xffffffffu;
    var y1 = 0u;
    for (var y = r0; y <= r1; y += 1u) {
        let row = (*rows)[y];
        if row != 0u {
            mask |= row;
            y0 = min(y0, y);
            y1 = max(y1, y);
        }
    }
    if mask == 0u {
        return vec4(1u, 1u, 0u, 0u);
    }
    return vec4(firstTrailingBit(mask), y0, firstLeadingBit(mask), y1);
}

fn box_area(box: vec4<u32>) -> u32 {
    if any(box.zw < box.xy) {
        return 0u;
    }
    let size = box.zw - box.xy + 1u;
    return size.x * size.y;
}

/// The split of the set cells of `rows` (`height` rows) along a row with the least total area: the
/// two boxes in `out`, the area returned (`u32::MAX` without a split).
fn best_split(
    rows: ptr<function, array<u32, RECT_GRID>>,
    height: u32,
    out: ptr<function, RenderRects>,
) -> u32 {
    var best = 0xffffffffu;
    for (var k = 1u; k < height; k += 1u) {
        let top = rows_box(rows, 0u, k - 1u);
        let bottom = rows_box(rows, k, height - 1u);
        let area_top = box_area(top);
        let area_bottom = box_area(bottom);
        if area_top == 0u || area_bottom == 0u {
            continue;
        }
        if area_top + area_bottom < best {
            best = area_top + area_bottom;
            (*out).a = top;
            (*out).b = bottom;
        }
    }
    return best;
}

/// Whether a page of `level_index` in the region-relative page rectangle `rect` has one of `class_bits`
/// (mip 0).
fn pages_render(level_index: u32, rect: vec4<u32>, class_bits: u32) -> bool {
    let n = vsm.pages_per_side;
    let base = level_index * mask_level_size(n);
    for (var y = rect.y; y <= rect.w; y += 1u) {
        for (var x = rect.x; x <= rect.z; x += 1u) {
            if (render_mask[base + y * n + x] & class_bits) != 0u {
                return true;
            }
        }
    }
    return false;
}

/// `rect` shrunk along its edges to the pages of `pages_render`.
fn tighten(level_index: u32, rect: vec4<u32>, class_bits: u32) -> vec4<u32> {
    var r = rect;
    while r.y < r.w && !pages_render(level_index, vec4(r.x, r.y, r.z, r.y), class_bits) {
        r.y += 1u;
    }
    while r.w > r.y && !pages_render(level_index, vec4(r.x, r.w, r.z, r.w), class_bits) {
        r.w -= 1u;
    }
    while r.x < r.z && !pages_render(level_index, vec4(r.x, r.y, r.x, r.w), class_bits) {
        r.x += 1u;
    }
    while r.z > r.x && !pages_render(level_index, vec4(r.z, r.y, r.z, r.w), class_bits) {
        r.z -= 1u;
    }
    return r;
}

/// The pages of `level_index` with one of `class_bits` under the light-space bounds `bounds`
/// (`light_bounds`), for the clip distances of a hardware-rasterized cluster: without, its
/// triangles rasterize over the level wherever they reach (a floor of Sponza or a street of the Bistro
/// over millions of texels), although only a few pages under it render. As the standard meshes'
/// `vsm_footprint_render_rects` in `mesh_preprocess.wesl` (keep the two alike): the set cells on the
/// coarsest render mask mip where the bounds span at most 16 cells, one bounding box or two boxes along
/// a row or column when they cover at most half of it (the pages a moving camera renders are strips
/// along the region's edges), their edges tightened to the pages. `a.zw < a.xy` when no page renders
/// (the cluster is culled: the coarse mask tests of the BVH let it through).
fn render_rects(level_index: u32, bounds: vec4<f32>, class_bits: u32) -> RenderRects {
    let none = vec4(1u, 1u, 0u, 0u);
    var out = RenderRects(none, none);
    let level = vsm.levels[level_index];
    let page_size = level.texel_size * f32(PAGE_SIZE);
    let first = vec2<i32>(floor(bounds.xy / page_size)) - level.origin_page;
    let last_page = vec2<i32>(floor(bounds.zw / page_size)) - level.origin_page;
    let last = i32(vsm.pages_per_side) - 1;
    if any(last_page < vec2(0)) || any(first > vec2(last)) {
        return out;
    }
    let lo = vec2<u32>(clamp(first, vec2(0), vec2(last)));
    let hi = vec2<u32>(clamp(last_page, vec2(0), vec2(last)));
    let n = vsm.pages_per_side;
    var mip = 0u;
    while any(((hi - lo) >> vec2(mip)) > vec2(RECT_GRID - 2u)) {
        mip += 1u;
    }
    let a = lo >> vec2(mip);
    let b = hi >> vec2(mip);
    let size = n >> mip;
    let base = level_index * mask_level_size(n) + mask_mip_offset(n, mip);
    let grid = b - a + 1u;
    var rows: array<u32, RECT_GRID>;
    var cols: array<u32, RECT_GRID>;
    for (var y = 0u; y < grid.y; y += 1u) {
        for (var x = 0u; x < grid.x; x += 1u) {
            if (render_mask[base + (a.y + y) * size + a.x + x] & class_bits) != 0u {
                rows[y] |= 1u << x;
                cols[x] |= 1u << y;
            }
        }
    }
    let box = rows_box(&rows, 0u, grid.y - 1u);
    if any(box.zw < box.xy) {
        return out;
    }
    var cells = RenderRects(box, none);
    var by_rows = RenderRects(none, none);
    var by_cols = RenderRects(none, none);
    let area_rows = best_split(&rows, grid.y, &by_rows);
    let area_cols = best_split(&cols, grid.x, &by_cols);
    if min(area_rows, area_cols) * 2u <= box_area(box) {
        if area_rows <= area_cols {
            cells = by_rows;
        } else {
            cells = RenderRects(by_cols.a.yxwz, by_cols.b.yxwz);
        }
    }
    out.a = vec4(
        max((cells.a.xy + a) << vec2(mip), lo),
        min(((cells.a.zw + a + 1u) << vec2(mip)) - 1u, hi),
    );
    if mip > 0u {
        out.a = tighten(level_index, out.a, class_bits);
    }
    if all(cells.b.zw >= cells.b.xy) {
        out.b = vec4(
            max((cells.b.xy + a) << vec2(mip), lo),
            min(((cells.b.zw + a + 1u) << vec2(mip)) - 1u, hi),
        );
        if mip > 0u {
            out.b = tighten(level_index, out.b, class_bits);
        }
    }
    // The mask mips are coarser than pages: a box over a rendered cell may hold no rendered page.
    if !pages_render(level_index, out.b, class_bits) {
        out.b = none;
    }
    if !pages_render(level_index, out.a, class_bits) {
        out.a = out.b;
        out.b = none;
    }
    return out;
}

/// A rectangle of `render_rects` in a slot of `raster_rects` (`virtual_shadow_raster.wesl` unpacks it).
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

/// Whether a box touches a page of `level_index` with one of `class_bits`.
fn box_needs_render(aabb: MeshletAabb, world_from_local: mat4x4<f32>, level_index: u32, class_bits: u32) -> bool {
    return bounds_need_render(light_bounds(aabb, world_from_local), level_index, class_bits);
}

/// `box_needs_render` for the light-space bounds of a box (`light_bounds`).
fn bounds_need_render(bounds: vec4<f32>, level_index: u32, class_bits: u32) -> bool {
    let level = &vsm.levels[level_index];
    let page_size = (*level).texel_size * f32(PAGE_SIZE);
    let lo = vec2<i32>(floor(bounds.xy / page_size)) - (*level).origin_page;
    let hi = vec2<i32>(floor(bounds.zw / page_size)) - (*level).origin_page;
    let last = i32(vsm.pages_per_side) - 1;
    if any(hi < vec2(0)) || any(lo > vec2(last)) {
        return false;
    }
    return rect_needs_render(
        level_index,
        vec2<u32>(clamp(lo, vec2(0), vec2(last))),
        vec2<u32>(clamp(hi, vec2(0), vec2(last))),
        class_bits,
    );
}

/// Whether a simplification error is below the LOD threshold in texels of `level_index`.
fn error_is_imperceptible(simplification_error: f32, world_from_local: mat4x4<f32>, level_index: u32) -> bool {
    return simplification_error * max_scale(world_from_local) < constants.lod_threshold_texels * vsm.levels[level_index].texel_size;
}

fn max_scale(world_from_local: mat4x4<f32>) -> f32 {
    return max(length(world_from_local[0]), max(length(world_from_local[1]), length(world_from_local[2])));
}

/// Raises the request of a leaf slot to the priority of its parent error on `level_index`.
fn request_page(slot: u32, parent_error: f32, world_from_local: mat4x4<f32>, level_index: u32) {
    let word = constants.requests_first + slot;
    if word >= arrayLength(&page_requests) { return; }
    let threshold = constants.lod_threshold_texels * vsm.levels[level_index].texel_size;
    let ratio = parent_error * max_scale(world_from_local) / max(threshold, 1.0e-20);
    let priority = request_priority(ratio, constants.priority_one);
    if atomicLoad(&page_requests[word]) < priority {
        atomicMax(&page_requests[word], priority);
    }
}

// The indirect dispatches of the chain go 2D past the device's workgroup limit per dimension, as
// the main chain's (`cull_shared.wesl`, #643): `(min(n, width), ceil(n / width), 1)`.
fn dispatch_x(workgroups: u32) -> u32 {
    return min(workgroups, constants.dispatch_width);
}

fn dispatch_rows(workgroups: u32) -> u32 {
    return (workgroups + constants.dispatch_width - 1u) / constants.dispatch_width;
}

/// The 1D index of the calling thread in a dispatch of 128-thread workgroups made as above.
fn dispatch_index(workgroup_id: vec3<u32>, num_workgroups: vec3<u32>, local_invocation_index: u32) -> u32 {
    return (workgroup_id.y * num_workgroups.x + workgroup_id.x) * 128u + local_invocation_index;
}

/// Where the map draws an instance, as the rasters' `caster_world_from_local`.
fn world_from_local(instance_id: u32) -> mat4x4<f32> {
    if has_shadow_pose(instance_uniforms[instance_id].flags) {
        return affine3_to_square(shadow_poses.world_from_local[instance_id - shadow_poses.first_instance]);
    }
    return affine3_to_square(instance_uniforms[instance_id].world_from_local);
}

/// The farthest a point of the box has moved since the last frame, or more. Its pose in the shadow, somewhere
/// between that place and its rest, moves about as far at most.
fn box_travel(aabb: MeshletAabb, instance_id: u32) -> f32 {
    let now = affine3_to_square(instance_uniforms[instance_id].world_from_local);
    let before = affine3_to_square(instance_uniforms[instance_id].previous_world_from_local);
    let moved = now - before;
    return length((moved * vec4(aabb.center, 1.0)).xyz)
        + length(moved[0].xyz) * aabb.half_extent.x
        + length(moved[1].xyz) * aabb.half_extent.y
        + length(moved[2].xyz) * aabb.half_extent.z;
}

/// Pages per side of the blocks `mark_dynamic` leaves out as a whole, as a render mask mip.
const MARK_BLOCK_MIP: u32 = 3u;

/// Marks the requested pages of `level_index` under the light-space bounds `bounds` as overlapped by a
/// dynamic caster this frame, as `vsm_mark_dynamic` in `mesh_preprocess.wesl`: next frame those whose turn
/// it is in `interval` (`redraw_turn`) render again.
fn mark_dynamic(level_index: u32, bounds: vec4<f32>, interval: u32) {
    let level = &vsm.levels[level_index];
    let n = vsm.pages_per_side;
    let origin = (*level).origin_page;
    let page_size = (*level).texel_size * f32(PAGE_SIZE);
    let first = vec2<i32>(floor(bounds.xy / page_size)) - origin;
    let end = vec2<i32>(floor(bounds.zw / page_size)) - origin;
    let last = i32(n) - 1;
    if any(end < vec2(0)) || any(first > vec2(last)) { return; }
    let lo = vec2<u32>(clamp(first, vec2(0), vec2(last)));
    let hi = vec2<u32>(clamp(end, vec2(0), vec2(last)));
    // The bounds of a tree hold thousands of pages of a fine level, few of them requested.
    let base = level_index * mask_level_size(n);
    let mip = min(MARK_BLOCK_MIP, firstTrailingBit(n));
    let blocks = base + mask_mip_offset(n, mip);
    let size = 1u << mip;
    for (var by = lo.y >> mip; by <= hi.y >> mip; by += 1u) {
        for (var bx = lo.x >> mip; bx <= hi.x >> mip; bx += 1u) {
            if (render_mask[blocks + by * (n >> mip) + bx] & MASK_REQUESTED) == 0u { continue; }
            let a = max(vec2(bx, by) * size, lo);
            let b = min(vec2(bx, by) * size + size - 1u, hi);
            for (var y = a.y; y <= b.y; y += 1u) {
                for (var x = a.x; x <= b.x; x += 1u) {
                    if (render_mask[base + y * n + x] & MASK_REQUESTED) == 0u { continue; }
                    let page = origin + vec2<i32>(vec2(x, y));
                    let turn = redraw_turn(page, level_index, vsm.frame, interval);
                    let marks = ENTRY_DYNAMIC_NEXT | select(0u, ENTRY_REDRAW_NEXT, turn);
                    let e = entry_index(level_index, page_slot(page, n), n);
                    let entry = atomicLoad(&page_table[e]);
                    if (entry & ENTRY_MAPPED) != 0u && (entry & marks) != marks {
                        atomicOr(&page_table[e], marks);
                    }
                }
            }
        }
    }
}

/// Marks the pages of `level_index` in the region-relative rectangle `pages` that draw their static
/// casters this frame as drawn coarser than asked for (`ENTRY_COARSE`). Cached pages are left alone:
/// what they hold was drawn before. Nothing for an empty rectangle.
fn mark_coarse(level_index: u32, pages: vec4<u32>) {
    let n = vsm.pages_per_side;
    let origin = vsm.levels[level_index].origin_page;
    for (var y = pages.y; y <= pages.w; y += 1u) {
        for (var x = pages.x; x <= pages.z; x += 1u) {
            let e = entry_index(level_index, page_slot(origin + vec2<i32>(vec2(x, y)), n), n);
            if (atomicLoad(&page_table[e]) & (ENTRY_STATIC_RENDER | ENTRY_COARSE)) == ENTRY_STATIC_RENDER {
                atomicOr(&page_table[e], ENTRY_COARSE);
            }
        }
    }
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
        // Always both: between BVH passes the CPU clears x and y of the slot this pass writes.
        let workgroups = (id >> 4u) + 1u;
        atomicMax(&state.bvh_dispatch[slot].x, dispatch_x(workgroups));
        atomicMax(&state.bvh_dispatch[slot].y, dispatch_rows(workgroups));
    }
}

@compute
@workgroup_size(128, 1, 1)
fn cull_instances(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
) {
    let index = dispatch_index(workgroup_id, num_workgroups, local_invocation_index);
    if index >= constants.instance_count { return; }
    let instance_id = constants.first_instance + index;
    let instance_aabb = instance_aabbs[instance_id];
    // A set bit hides the instance from this view (render layers, `NotShadowCaster`).
    let visibility_slot = instance_aabb.visibility_slot;
    if visibility_slot == INSTANCE_NOT_DRAWN { return; }
    if extractBits(instance_visibility[visibility_slot >> 5u], visibility_slot & 31u, 1u) != 0u { return; }
    let aabb = MeshletAabb(instance_aabb.center, instance_aabb.half_extent);
    let transform = world_from_local(instance_id);
    let root = instance_bvh_root_nodes[instance_id];
    let class_bits = page_class(instance_id);
    let dynamic = class_bits == MASK_RENDER;
    let bounds = light_bounds(aabb, transform);
    // The parts of assemblies move with the wind, little from frame to frame, or stand still (those drawn
    // far): their pages wait until a movement shows. Other dynamic casters have theirs drawn every frame, but
    // for the coarsest levels.
    var travel = 0.0;
    if dynamic {
        travel = box_travel(aabb, instance_id) + select(DEFORMATION_TRAVEL, 0.0, constants.first_instance != 0u);
    }
    for (var level = 0u; level < vsm.level_count; level += 1u) {
        // A look at a few cells of the mask leaves out most levels.
        if dynamic && bounds_need_render(bounds, level, MASK_REQUESTED) {
            let interval = redraw_interval(travel, vsm.levels[level].texel_size, vsm.animated_caster_texels);
            mark_dynamic(level, bounds, interval);
        }
        if bounds_need_render(bounds, level, class_bits) {
            atomicAdd(&state.instance_entries, 1u);
            push_bvh_node(true, InstancedOffset(instance_id | (level << LEVEL_SHIFT), root));
        }
    }
}

@compute
@workgroup_size(128, 1, 1) // 8 threads per node, 16 nodes per workgroup
fn cull_bvh(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
) {
    let dispatch_id = dispatch_index(workgroup_id, num_workgroups, local_invocation_index);
    let node = dispatch_id >> 3u;
    let subnode = dispatch_id & 7u;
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
    if error_is_imperceptible(parent_error, transform, level) || !box_needs_render(aabb, transform, level, page_class(instance_id)) {
        return;
    }

    // A leaf: its group is wanted, resident or not.
    if child_count != 255u {
        request_page(entry.offset * 8u + subnode, parent_error, transform, level);
        // A group whose page is not resident: the coarser clusters made from it are drawn instead.
        if (child_offset & CLOSED_LEAF) != 0u {
            // Static casters are cached, so their pages are drawn again once the group is there;
            // dynamic ones are drawn again within a few frames anyway. The coarser surface lies within the parent
            // error of the group's box.
            if page_class(instance_id) == MASK_STATIC_RENDER {
                let around = MeshletAabb(aabb.center, aabb.half_extent + vec3(parent_error));
                let pages = render_rects(level, light_bounds(around, transform), MASK_STATIC_RENDER);
                mark_coarse(level, pages.a);
                mark_coarse(level, pages.b);
            }
            return;
        }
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
    let workgroups = (end + 127u) >> 7u;
    atomicMax(&state.cluster_dispatch.x, dispatch_x(workgroups));
    if workgroups > constants.dispatch_width {
        atomicMax(&state.cluster_dispatch.y, dispatch_rows(workgroups));
    }
}

@compute
@workgroup_size(128, 1, 1) // 1 cluster per thread
fn cull_clusters(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
) {
    let i = dispatch_index(workgroup_id, num_workgroups, local_invocation_index);
    if i >= atomicLoad(&state.cluster_count) || i > constants.rightmost_slot { return; }
    let entry = cluster_queue[i];
    let instance_id = entry.instance_id & INSTANCE_MASK;
    let level = entry.instance_id >> LEVEL_SHIFT;
    var aabb_error_offset = cull_data[entry.offset].aabb;
    let aabb = get_aabb(&aabb_error_offset);
    let error = get_aabb_error(&aabb_error_offset);
    let transform = world_from_local(instance_id);
    // The cluster's own error must be below a texel (its parent's was not, or the BVH stopped).
    if !error_is_imperceptible(error, transform, level) || !box_needs_render(aabb, transform, level, page_class(instance_id)) {
        return;
    }

    // Small clusters go to the software rasterizer, large ones to the hardware one.
    let bounds = light_bounds(aabb, transform);
    let texels = (bounds.zw - bounds.xy) / vsm.levels[level].texel_size;
    let raster_bin = instance_raster_bins[instance_id];
    if raster_bin != 0u {
        if all(texels <= vec2(64.0)) {
            queue_masked_cluster(raster_bin, entry, true, vec4(0u));
            return;
        }
        let rects = render_rects(level, bounds, page_class(instance_id));
        if all(rects.a.zw >= rects.a.xy) {
            queue_masked_cluster(raster_bin, entry, false, rects.a);
        }
        if all(rects.b.zw >= rects.b.xy) {
            queue_masked_cluster(raster_bin, entry, false, rects.b);
        }
        return;
    }
    var slot: u32;
    if all(texels <= vec2(64.0)) {
        slot = atomicAdd(&sw_count, 1u);
        if slot > constants.rightmost_slot {
            atomicAdd(&state.dropped, 1u);
            return;
        }
    } else {
        // Clipped to the pages it covers: one draw, or two for pages in two strips.
        let rects = render_rects(level, bounds, page_class(instance_id));
        if any(rects.a.zw < rects.a.xy) {
            return;
        }
        let split = all(rects.b.zw >= rects.b.xy);
        let draws = select(1u, 2u, split);
        let hw = atomicAdd(&state.hw_draw.instance_count, draws);
        if hw + draws - 1u > constants.rightmost_slot {
            atomicAdd(&state.dropped, 1u);
            return;
        }
        slot = constants.rightmost_slot - hw;
        if hw < arrayLength(&raster_rects) {
            raster_rects[hw] = pack_rect(rects.a);
        }
        if split {
            raster_clusters[slot - 1u] = entry;
            if hw + 1u < arrayLength(&raster_rects) {
                raster_rects[hw + 1u] = pack_rect(rects.b);
            }
        }
    }
    raster_clusters[slot] = entry;
    atomicAdd(&state.clusters, 1u);
}

/// Queues a cluster of a masked material for its bin's software or hardware raster. The clipmap level has
/// the top bits of `instance_id`, so the flag goes into `offset` (meshlet indices stay far below 2^31).
/// `rect`: the pages a hardware raster's draw has to cover, as for the opaque clusters.
fn queue_masked_cluster(bin: u32, entry: InstancedOffset, software: bool, rect: vec4<u32>) {
    let slot = atomicAdd(&masked_bins.staging_count, 1u);
    if slot >= arrayLength(&masked_staging) {
        atomicAdd(&state.dropped, 1u);
        return;
    }
    let flag = select(0u, MASKED_SOFTWARE_RASTER_BIT, software);
    masked_staging[slot] = InstancedOffset(entry.instance_id, entry.offset | flag);
    if software {
        atomicAdd(&masked_bins.bins[bin].software_count, 1u);
    } else {
        atomicAdd(&masked_bins.bins[bin].count, 1u);
        if slot < arrayLength(&masked_rects) {
            masked_rects[slot] = pack_rect(rect);
        }
    }
}

/// The software raster's dispatch: one workgroup per cluster, in two dimensions past the limit.
@compute
@workgroup_size(1, 1, 1)
fn prepare_raster() {
    let rightmost = constants.rightmost_slot;
    let total = min(atomicLoad(&sw_count), rightmost + 1u);
    let hw = atomicLoad(&state.hw_draw.instance_count);
    // Software and hardware clusters share the list from both ends; never let them overlap.
    let hw_kept = min(hw, rightmost + 1u - total);
    atomicAdd(&state.dropped, hw - hw_kept);
    atomicAdd(&state.window_dropped, atomicLoad(&state.dropped));
    let needed = max(atomicLoad(&state.cluster_count), atomicLoad(&state.clusters));
    atomicMax(&state.window_needed, needed);
    atomicStore(&state.hw_draw.instance_count, hw_kept);
    atomicStore(&sw_count, total);
    atomicStore(&state.sw_dispatch.x, dispatch_x(total));
    atomicStore(&state.sw_dispatch.y, max(dispatch_rows(total), 1u));
}
