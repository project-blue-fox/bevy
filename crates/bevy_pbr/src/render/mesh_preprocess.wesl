//! GPU mesh transforming and culling.
//!
//! This is a compute shader that expands each `MeshInputUniform` out to a full
//! `MeshUniform` for each view before rendering. (Thus `MeshInputUniform` and
//! `MeshUniform` are in a 1:N relationship.) It runs in parallel for all meshes
//! for all views. As part of this process, the shader gathers each mesh's
//! transform on the previous frame and writes it into the `MeshUniform` so that
//! TAA works. It also performs frustum culling and occlusion culling, if
//! requested.
//!
//! If occlusion culling is on, this shader runs twice: once to prepare the
//! meshes that were visible last frame, and once to prepare the meshes that
//! weren't visible last frame but became visible this frame. The two invocations
//! are known as *early mesh preprocessing* and *late mesh preprocessing*
//! respectively.

import bevy_render::occlusion_culling::mesh_preprocess_types::{
    IndirectParametersMetadata, MeshInput, PreviousMeshInput, PreprocessWorkItem
};
import package::render::mesh_types::{
    Mesh, MESH_FLAGS_AABB_BASED_VISIBILITY_RANGE_BIT, MESH_FLAGS_NO_FRUSTUM_CULLING_BIT,
    MESH_FLAGS_VISIBILITY_RANGE_INDEX_BITS, MESH_FLAGS_VSM_DYNAMIC_BIT
};
import package::render::mesh_view_bindings::view;
import package::render::occlusion_culling;
import package::prepass::bindings::previous_view_uniforms;
import package::render::view_transformations::{
    position_world_to_ndc, position_world_to_view, ndc_to_uv, view_z_to_depth_ndc,
    position_world_to_prev_ndc, position_world_to_prev_view, prev_view_z_to_depth_ndc
};
import bevy_render::maths;
import bevy_render::view::View;
@if(VIRTUAL_SHADOW_MAP)
import package::virtual_shadows::types::{
    PAGE_SIZE, ENTRY_MAPPED, ENTRY_DYNAMIC_NEXT, ENTRY_REDRAW_NEXT, FLAG_STATIC_SEPARATION, MASK_RENDER,
    MASK_STATIC_RENDER, MASK_REQUESTED, VirtualShadowUniform, mask_level_size, mask_mip_offset, page_slot,
    entry_index, redraw_interval, redraw_turn, DEFORMATION_TRAVEL,
};

/// Information about each mesh instance needed to cull it on GPU.
///
/// At the moment, this just consists of its axis-aligned bounding box (AABB).
struct MeshCullingData {
    /// The 3D center of the AABB in model space, padded with an extra unused
    /// float value.
    aabb_center: vec4<f32>,
    /// The 3D extents of the AABB in model space, divided by two, padded with
    /// an extra unused float value.
    aabb_half_extents: vec4<f32>,
}

/// The parameters for the indirect compute dispatch for the late mesh
/// preprocessing phase.
struct LatePreprocessWorkItemIndirectParameters {
    /// The number of workgroups we're going to dispatch.
    ///
    /// This value should always be equal to `ceil(work_item_count / 64)`.
    ///
    /// In the late phase this buffer is bound read-only, and the atomic built-ins
    /// are only defined for `read_write` storage, so the fields are plain `u32`
    /// there and `atomic<u32>` in the early phase. `u32` and `atomic<u32>` are
    /// layout-identical, so the buffer's memory layout is unchanged either way.
    @if(LATE_PHASE)
    dispatch_x: u32,
    @else   // LATE_PHASE
    dispatch_x: atomic<u32>,
    /// The number of workgroups in the Y direction; always 1.
    dispatch_y: u32,
    /// The number of workgroups in the Z direction; always 1.
    dispatch_z: u32,
    /// The precise number of work items.
    @if(LATE_PHASE)
    work_item_count: u32,
    @else   // LATE_PHASE
    work_item_count: atomic<u32>,
    /// Padding.
    ///
    /// This isn't the usual structure padding; it's needed because some hardware
    /// requires indirect compute dispatch parameters to be aligned on 64-byte
    /// boundaries.
    pad: vec4<u32>,
}

/// These have to be in a structure because of Naga limitations on DX12.
struct Immediates {
    /// The offset into the `late_preprocess_work_item_indirect_parameters`
    /// buffer.
    late_preprocess_work_item_indirect_offset: u32,
}

/// The current frame's `MeshInput`.
@group(0) @binding(3) var<storage> current_input: array<MeshInput>;
/// The `MeshInput` values from the previous frame.
@group(0) @binding(4) var<storage> previous_input: array<PreviousMeshInput>;
/// Indices into the `MeshInput` buffer.
///
/// There may be many indices that map to the same `MeshInput`.
@group(0) @binding(5) var<storage> work_items: array<PreprocessWorkItem>;
/// The output array of `Mesh`es.
@group(0) @binding(6) var<storage, read_write> output: array<Mesh>;

@if(INDIRECT)
/// The array of indirect parameters for drawcalls.
@group(0) @binding(7) var<storage, read_write> indirect_parameters_metadata:
    array<IndirectParametersMetadata>;

@if(FRUSTUM_CULLING) {
/// Data needed to cull the meshes.
///
/// At the moment, this consists only of AABBs.
@group(0) @binding(9) var<storage> mesh_culling_data: array<MeshCullingData>;

@group(0) @binding(10) var<storage> visibility_ranges: array<vec4<f32>>;
}

@if(OCCLUSION_CULLING)
@group(0) @binding(11) var depth_pyramid: texture_2d<f32>;

@if(OCCLUSION_CULLING && EARLY_PHASE) {
@group(0) @binding(12) var<storage, read_write> late_preprocess_work_items:
    array<PreprocessWorkItem>;

@group(0) @binding(13) var<storage, read_write> late_preprocess_work_item_indirect_parameters:
    array<LatePreprocessWorkItemIndirectParameters>;
}

@if(OCCLUSION_CULLING && LATE_PHASE)
@group(0) @binding(13) var<storage, read> late_preprocess_work_item_indirect_parameters:
    array<LatePreprocessWorkItemIndirectParameters>;

@if(OCCLUSION_CULLING)
var<immediate> immediates: Immediates;

@if(VIRTUAL_SHADOW_MAP) {
struct VirtualShadowImmediates {
    /// The output slots batching reserved per instance (`ViewOutputReplication`): the most levels
    /// an instance may be drawn into.
    max_draws: u32,
}
var<immediate> virtual_shadow_immediates: VirtualShadowImmediates;

@group(1) @binding(0) var<uniform> vsm: VirtualShadowUniform;
/// Per level, every mip of the pages rendered this frame.
@group(1) @binding(1) var<storage> vsm_render_mask: array<u32>;
/// Statistics: instances tested, (instance, level) draws, draws dropped for lack of slots, dynamic
/// instances, static draws, dynamic draws, second-rectangle draws (`vsm_footprint_render_rects`).
@group(1) @binding(2) var<storage, read_write> vsm_stats: array<atomic<u32>, 8>;
/// The clipmap level and page rectangle of every output slot (`virtual_shadows/raster.wesl`).
@group(1) @binding(3) var<storage, read_write> vsm_instance_levels: array<vec2<u32>>;
/// The page table: dynamic casters mark their pages (`ENTRY_DYNAMIC_NEXT`, `ENTRY_REDRAW_NEXT`).
@group(1) @binding(4) var<storage, read_write> vsm_page_table: array<atomic<u32>>;
}

/// Whether any page of `level_index` in the region-relative page rectangle `lo..=hi` has one of the
/// render mask bits `bits` this frame (`MASK_RENDER` for dynamic casters, `MASK_STATIC_RENDER` for
/// static ones), from the render mask's mips (as `rect_needs_render` of the meshlet chain).
@if(VIRTUAL_SHADOW_MAP)
fn vsm_rect_needs_render(level_index: u32, lo: vec2<u32>, hi: vec2<u32>, bits: u32) -> bool {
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
            if (vsm_render_mask[base + y * size + x] & bits) != 0u {
                return true;
            }
        }
    }
    return false;
}

/// The light-space x and y bounds (`min.xy`, `max.xy`) of a box (center `aabb_center`, half extents
/// `aabb_half_extents`, local space placed by `world_from_local`). A caster shades what lies below it
/// along the light, so only its light-space x and y matter.
@if(VIRTUAL_SHADOW_MAP)
fn vsm_light_footprint(
    world_from_local: mat4x4<f32>,
    aabb_center: vec3<f32>,
    aabb_half_extents: vec3<f32>,
) -> vec4<f32> {
    let light_from_local = vsm.light_from_world * world_from_local;
    let center = (light_from_local * vec4(aabb_center, 1.0)).xy;
    let half = (abs(light_from_local[0].xyz) * aabb_half_extents.x
        + abs(light_from_local[1].xyz) * aabb_half_extents.y
        + abs(light_from_local[2].xyz) * aabb_half_extents.z).xy;
    return vec4(center - half, center + half);
}

/// The region-relative pages (`min.xy`, `max.xy` inclusive) of level `level_index` under the
/// light-space footprint `footprint` (`vsm_light_footprint`); `max < min` outside the region.
@if(VIRTUAL_SHADOW_MAP)
fn vsm_footprint_pages(level_index: u32, footprint: vec4<f32>) -> vec4<u32> {
    let level = vsm.levels[level_index];
    let page_size = level.texel_size * f32(PAGE_SIZE);
    let first = vec2<i32>(floor(footprint.xy / page_size)) - level.origin_page;
    let last_page = vec2<i32>(floor(footprint.zw / page_size)) - level.origin_page;
    let last = i32(vsm.pages_per_side) - 1;
    if any(last_page < vec2(0)) || any(first > vec2(last)) {
        return vec4(1u, 1u, 0u, 0u);
    }
    return vec4(
        vec2<u32>(clamp(first, vec2(0), vec2(last))),
        vec2<u32>(clamp(last_page, vec2(0), vec2(last))),
    );
}

/// Marks the mapped pages of level `level_index` in the region-relative rectangle `pages` as
/// overlapped by a dynamic caster this frame (`ENTRY_DYNAMIC_NEXT`): with static separation those whose turn
/// it is in `interval` (`redraw_turn`) render again next frame, whether or not anything renders now. `pages` is the bounding rectangle of the
/// requested pages under the caster (`vsm_footprint_render_rect` with `MASK_REQUESTED`): a large
/// caster over a fine level would otherwise loop over its whole region. A page that is requested only
/// later is marked then and renders a frame later.
@if(VIRTUAL_SHADOW_MAP)
fn vsm_mark_dynamic(level_index: u32, pages: vec4<u32>, interval: u32) {
    let n = vsm.pages_per_side;
    let origin = vsm.levels[level_index].origin_page;
    for (var y = pages.y; y <= pages.w; y += 1u) {
        for (var x = pages.x; x <= pages.z; x += 1u) {
            let page = origin + vec2<i32>(vec2(x, y));
            let turn = redraw_turn(page, level_index, vsm.frame, interval);
            let marks = ENTRY_DYNAMIC_NEXT | select(0u, ENTRY_REDRAW_NEXT, turn);
            let e = entry_index(level_index, page_slot(page, n), n);
            let entry = atomicLoad(&vsm_page_table[e]);
            if (entry & ENTRY_MAPPED) != 0u && (entry & marks) != marks {
                atomicOr(&vsm_page_table[e], marks);
            }
        }
    }
}

/// Cells per side of the grid `vsm_footprint_render_rects` searches (a footprint spans at most 16
/// cells of a render mask mip, plus one for alignment).
const VSM_RECT_GRID: u32 = 17u;

/// Up to two rectangles of region-relative pages (`min.xy`, `max.xy` inclusive; `max < min`: none).
struct VsmRects {
    a: vec4<u32>,
    b: vec4<u32>,
}

/// The bounding box (cells: `x0, y0, x1, y1`) of the set cells of rows `r0..=r1` of `rows`, `max <
/// min` when there are none.
@if(VIRTUAL_SHADOW_MAP)
fn vsm_rows_box(rows: ptr<function, array<u32, VSM_RECT_GRID>>, r0: u32, r1: u32) -> vec4<u32> {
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

@if(VIRTUAL_SHADOW_MAP)
fn vsm_box_area(box: vec4<u32>) -> u32 {
    if any(box.zw < box.xy) {
        return 0u;
    }
    let size = box.zw - box.xy + 1u;
    return size.x * size.y;
}

/// The best split of the set cells of `rows` (`height` rows) into two boxes along a row: the two
/// boxes, the second on rows `k..`, with the least total area (`vec4` pairs in `out`). Returns that
/// area, or `u32::MAX` without a split.
@if(VIRTUAL_SHADOW_MAP)
fn vsm_best_split(
    rows: ptr<function, array<u32, VSM_RECT_GRID>>,
    height: u32,
    out: ptr<function, VsmRects>,
) -> u32 {
    var best = 0xffffffffu;
    for (var k = 1u; k < height; k += 1u) {
        let top = vsm_rows_box(rows, 0u, k - 1u);
        let bottom = vsm_rows_box(rows, k, height - 1u);
        let area_top = vsm_box_area(top);
        let area_bottom = vsm_box_area(bottom);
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

/// Whether any page of level `level_index` in the region-relative page rectangle `rect` has a render
/// mask bit of `bits` (mip 0).
@if(VIRTUAL_SHADOW_MAP)
fn vsm_pages_have(level_index: u32, rect: vec4<u32>, bits: u32) -> bool {
    let n = vsm.pages_per_side;
    let base = level_index * mask_level_size(n);
    for (var y = rect.y; y <= rect.w; y += 1u) {
        for (var x = rect.x; x <= rect.z; x += 1u) {
            if (vsm_render_mask[base + y * n + x] & bits) != 0u {
                return true;
            }
        }
    }
    return false;
}

/// `rect` (pages, from a coarser mask mip) shrunk to the pages with render mask bits `bits` along its
/// edges: an edge moves inwards while its row or column of pages has none. A strip one page wide
/// found on cells of eight pages is cut to that page.
@if(VIRTUAL_SHADOW_MAP)
fn vsm_tighten(level_index: u32, rect: vec4<u32>, bits: u32) -> vec4<u32> {
    var r = rect;
    while r.y < r.w && !vsm_pages_have(level_index, vec4(r.x, r.y, r.z, r.y), bits) {
        r.y += 1u;
    }
    while r.w > r.y && !vsm_pages_have(level_index, vec4(r.x, r.w, r.z, r.w), bits) {
        r.w -= 1u;
    }
    while r.x < r.z && !vsm_pages_have(level_index, vec4(r.x, r.y, r.x, r.w), bits) {
        r.x += 1u;
    }
    while r.z > r.x && !vsm_pages_have(level_index, vec4(r.z, r.y, r.z, r.w), bits) {
        r.z -= 1u;
    }
    return r;
}

/// The pages of level `level_index` that draws of the light-space footprint `footprint`
/// (`vsm_light_footprint`) must cover this frame: the pages with render mask bits `bits` under the
/// footprint, found on the coarsest render mask mip where the footprint spans at most 16 cells. One
/// rectangle is their bounding box; two when splitting the set cells along a row or a column halves
/// the area (the pages rendered when the camera moves are strips along the region's edges, an L
/// whose bounding box is the whole region). Their edges are then tightened to the pages
/// (`vsm_tighten`).
@if(VIRTUAL_SHADOW_MAP)
fn vsm_footprint_render_rects(level_index: u32, footprint: vec4<f32>, bits: u32) -> VsmRects {
    let none = vec4(1u, 1u, 0u, 0u);
    var out = VsmRects(none, none);
    let pages = vsm_footprint_pages(level_index, footprint);
    if any(pages.zw < pages.xy) {
        return out;
    }
    let lo = pages.xy;
    let hi = pages.zw;
    // Most footprints are over no page to render: a look at a few cells first.
    if !vsm_rect_needs_render(level_index, lo, hi, bits) {
        return out;
    }
    let n = vsm.pages_per_side;
    var mip = 0u;
    while any(((hi - lo) >> vec2(mip)) > vec2(VSM_RECT_GRID - 2u)) {
        mip += 1u;
    }
    let a = lo >> vec2(mip);
    let b = hi >> vec2(mip);
    let size = n >> mip;
    let base = level_index * mask_level_size(n) + mask_mip_offset(n, mip);
    let grid = b - a + 1u;
    // The set cells, by row and by column (bit x of `rows[y]` and bit y of `cols[x]`).
    var rows: array<u32, VSM_RECT_GRID>;
    var cols: array<u32, VSM_RECT_GRID>;
    for (var y = 0u; y < grid.y; y += 1u) {
        for (var x = 0u; x < grid.x; x += 1u) {
            if (vsm_render_mask[base + (a.y + y) * size + a.x + x] & bits) != 0u {
                rows[y] |= 1u << x;
                cols[x] |= 1u << y;
            }
        }
    }
    let bounds = vsm_rows_box(&rows, 0u, grid.y - 1u);
    if any(bounds.zw < bounds.xy) {
        return out;
    }
    var cells = VsmRects(bounds, none);
    // Two boxes when they cover at most half the bounding box: along a row, or along a column (the
    // boxes of `cols` come back transposed).
    var by_rows = VsmRects(none, none);
    var by_cols = VsmRects(none, none);
    let area_rows = vsm_best_split(&rows, grid.y, &by_rows);
    let area_cols = vsm_best_split(&cols, grid.x, &by_cols);
    let area = vsm_box_area(bounds);
    if min(area_rows, area_cols) * 2u <= area {
        if area_rows <= area_cols {
            cells = by_rows;
        } else {
            cells = VsmRects(by_cols.a.yxwz, by_cols.b.yxwz);
        }
    }
    // Cells to pages, within the footprint, tightened to the pages.
    out.a = vec4(
        max((cells.a.xy + a) << vec2(mip), lo),
        min(((cells.a.zw + a + 1u) << vec2(mip)) - 1u, hi),
    );
    if mip > 0u {
        out.a = vsm_tighten(level_index, out.a, bits);
    }
    if all(cells.b.zw >= cells.b.xy) {
        out.b = vec4(
            max((cells.b.xy + a) << vec2(mip), lo),
            min(((cells.b.zw + a + 1u) << vec2(mip)) - 1u, hi),
        );
        if mip > 0u {
            out.b = vsm_tighten(level_index, out.b, bits);
        }
    }
    return out;
}

/// A slot of `vsm_instance_levels`: the level, the page rectangle and whether the draw is a dynamic
/// caster's (`raster.wesl`'s `select_instance` unpacks it).
@if(VIRTUAL_SHADOW_MAP)
fn vsm_pack_slot(level: u32, rect: vec4<u32>, dynamic: bool) -> vec2<u32> {
    return vec2(
        level | (rect.x << 4u) | (rect.z << 18u),
        rect.y | (rect.w << 14u) | select(0u, 0x80000000u, dynamic),
    );
}

@if(FRUSTUM_CULLING)
/// Returns true if the view frustum intersects an oriented bounding box (OBB).
///
/// `aabb_center.w` should be 1.0.
fn view_frustum_intersects_obb(
    world_from_local: mat4x4<f32>,
    aabb_center: vec4<f32>,
    aabb_half_extents: vec3<f32>,
) -> bool {

    for (var i = 0; i < 5; i += 1) {
        // Calculate relative radius of the sphere associated with this plane.
        let plane_normal = view.frustum[i];
        let relative_radius = dot(
            abs(
                vec3(
                    dot(plane_normal.xyz, world_from_local[0].xyz),
                    dot(plane_normal.xyz, world_from_local[1].xyz),
                    dot(plane_normal.xyz, world_from_local[2].xyz),
                )
            ),
            aabb_half_extents
        );

        // Check the frustum plane.
        if (!maths::sphere_intersects_plane_half_space(
                plane_normal, aabb_center, relative_radius)) {
            return false;
        }
    }

    return true;
}

@compute
@workgroup_size(64)
fn main(@builtin(global_invocation_id) global_invocation_id: vec3<u32>) {
    // Figure out our instance index. If this thread doesn't correspond to any
    // index, bail.
    let instance_index = global_invocation_id.x;

@if(LATE_PHASE)
    if (instance_index >= late_preprocess_work_item_indirect_parameters[
            immediates.late_preprocess_work_item_indirect_offset].work_item_count) {
        return;
    }
@else   // LATE_PHASE
    if (instance_index >= arrayLength(&work_items)) {
        return;
    }

    // Unpack the work item.
    let input_index = work_items[instance_index].input_index;
@if(INDIRECT)
    let indirect_parameters_index = work_items[instance_index].output_or_indirect_parameters_index;

    // If we're the first mesh instance in this batch, write the index of our
    // `MeshInput` into the appropriate slot so that the indirect parameters
    // building shader can access it.
@if(INDIRECT && !LATE_PHASE)
    if (instance_index == 0u) || (work_items[instance_index - 1].output_or_indirect_parameters_index != indirect_parameters_index) {
        indirect_parameters_metadata[indirect_parameters_index].mesh_index = input_index;
    }

@if(!INDIRECT)
    let mesh_output_index = work_items[instance_index].output_or_indirect_parameters_index;

    // Unpack the input matrix.
    let world_from_local_affine_transpose = current_input[input_index].world_from_local;
    let world_from_local = maths::affine3_to_square(world_from_local_affine_transpose);

@if(FRUSTUM_CULLING) {
    // Frustum cull if necessary.
    if ((current_input[input_index].flags & MESH_FLAGS_NO_FRUSTUM_CULLING_BIT) == 0u) {
        let aabb_center = mesh_culling_data[input_index].aabb_center.xyz;
        let aabb_half_extents = mesh_culling_data[input_index].aabb_half_extents.xyz;

        // Do an OBB-based frustum cull.
        let model_center = world_from_local * vec4(aabb_center, 1.0);
        if (!view_frustum_intersects_obb(world_from_local, model_center, aabb_half_extents)) {
            return;
        }
    }

    // Visibility range cull if necessary.
    let visibility_buffer_array_len = arrayLength(&visibility_ranges);
    let visibility_buffer_index =
        current_input[input_index].flags & MESH_FLAGS_VISIBILITY_RANGE_INDEX_BITS;
    if (visibility_buffer_index < visibility_buffer_array_len) {
        let lod_range = visibility_ranges[visibility_buffer_index];

        // If we're using the AABB as the mesh center, determine its world space position.
        // Otherwise, just use the center of the transform.
        var world_pos: vec3<f32>;
        if ((current_input[input_index].flags & MESH_FLAGS_AABB_BASED_VISIBILITY_RANGE_BIT) != 0u) {
            let aabb_center = mesh_culling_data[input_index].aabb_center.xyz;
            world_pos = (world_from_local * vec4(aabb_center, 1.0)).xyz;
        } else {
            world_pos = world_from_local[3].xyz;
        }

        let camera_distance = length(world_pos - view.lod_view_world_position);
        // `x` is the minimum range; `w` is the largest range.
        if (camera_distance < lod_range.x || camera_distance >= lod_range.w) {
            return;
        }
    }
}

    // See whether the `MeshInputUniform` was updated on this frame. If it
    // wasn't, then we know the transforms of this mesh must be identical to
    // those on the previous frame, and therefore we don't need to access the
    // `previous_input_index` (in fact, we can't; that index are only valid for
    // one frame and will be invalid).
    let timestamp = current_input[input_index].timestamp;
    let mesh_changed_this_frame = timestamp == view.frame_count;

    // Look up the previous model matrix, if it could have been.
    let previous_input_index = current_input[input_index].previous_input_index;
    var previous_world_from_local_affine_transpose: mat3x4<f32>;
    if (mesh_changed_this_frame && previous_input_index != 0xffffffffu) {
        previous_world_from_local_affine_transpose =
            previous_input[previous_input_index].world_from_local;
    } else {
        previous_world_from_local_affine_transpose = world_from_local_affine_transpose;
    }
    let previous_world_from_local =
        maths::affine3_to_square(previous_world_from_local_affine_transpose);

    // Occlusion cull if necessary. This is done by calculating the screen-space
    // axis-aligned bounding box (AABB) of the mesh and testing it against the
    // appropriate level of the depth pyramid (a.k.a. hierarchical Z-buffer). If
    // no part of the AABB is in front of the corresponding pixel quad in the
    // hierarchical Z-buffer, then this mesh must be occluded, and we can skip
    // rendering it.
@if(OCCLUSION_CULLING) {
    let aabb_center = mesh_culling_data[input_index].aabb_center.xyz;
    let aabb_half_extents = mesh_culling_data[input_index].aabb_half_extents.xyz;

    // Initialize the AABB and the maximum depth.
    let infinity = bitcast<f32>(0x7f800000u);
    let neg_infinity = bitcast<f32>(0xff800000u);
    var aabb = vec4(infinity, infinity, neg_infinity, neg_infinity);
    var max_depth_view = neg_infinity;

    // Build up the AABB by taking each corner of this mesh's OBB, transforming
    // it, and updating the AABB and depth accordingly.
    for (var i = 0u; i < 8u; i += 1u) {
        let local_pos = aabb_center + select(
            vec3(-1.0),
            vec3(1.0),
            vec3((i & 1) != 0, (i & 2) != 0, (i & 4) != 0)
        ) * aabb_half_extents;

        // If we're in the early phase, we're testing against the last frame's
        // depth buffer, so we need to use the previous frame's transform.
        @if(EARLY_PHASE)
        let prev_world_pos = (previous_world_from_local * vec4(local_pos, 1.0)).xyz;
        @if(EARLY_PHASE)
        let view_pos = position_world_to_prev_view(prev_world_pos);
        @if(EARLY_PHASE)
        let ndc_pos = position_world_to_prev_ndc(prev_world_pos);
        // Otherwise, if this is the late phase, we use the current frame's
        // transform.
        @if(!EARLY_PHASE)
        let world_pos = (world_from_local * vec4(local_pos, 1.0)).xyz;
        @if(!EARLY_PHASE)
        let view_pos = position_world_to_view(world_pos);
        @if(!EARLY_PHASE)
        let ndc_pos = position_world_to_ndc(world_pos);

        let uv_pos = ndc_to_uv(ndc_pos.xy);

        // Update the AABB and maximum view-space depth.
        aabb = vec4(min(aabb.xy, uv_pos), max(aabb.zw, uv_pos));
        max_depth_view = max(max_depth_view, view_pos.z);
    }

    // Clip to the near plane to avoid the NDC depth becoming negative.
    @if(EARLY_PHASE)
    max_depth_view = min(-previous_view_uniforms.clip_from_view[3][2], max_depth_view);
    @else   // EARLY_PHASE
    max_depth_view = min(-view.clip_from_view[3][2], max_depth_view);

    // Figure out the depth of the occluder, and compare it to our own depth.

    let aabb_pixel_size = occlusion_culling::get_aabb_size_in_pixels(aabb, depth_pyramid);
    let occluder_depth_ndc =
        occlusion_culling::get_occluder_depth(aabb, aabb_pixel_size, depth_pyramid);

    @if(EARLY_PHASE)
    let max_depth_ndc = prev_view_z_to_depth_ndc(max_depth_view);
    @else   // EARLY_PHASE
    let max_depth_ndc = view_z_to_depth_ndc(max_depth_view);

    // Are we culled out?
    if (max_depth_ndc < occluder_depth_ndc) {
@if(EARLY_PHASE) {
        // If this is the early phase, we need to make a note of this mesh so
        // that we examine it again in the late phase, so that we handle the
        // case in which a mesh that was invisible last frame became visible in
        // this frame.
        let output_work_item_index = atomicAdd(&late_preprocess_work_item_indirect_parameters[
            immediates.late_preprocess_work_item_indirect_offset].work_item_count, 1u);
        if (output_work_item_index % 64u == 0u) {
            // Our workgroup size is 64, and the indirect parameters for the
            // late mesh preprocessing phase are counted in workgroups, so if
            // we're the first thread in this workgroup, bump the workgroup
            // count.
            atomicAdd(&late_preprocess_work_item_indirect_parameters[
                immediates.late_preprocess_work_item_indirect_offset].dispatch_x, 1u);
        }

        // Enqueue a work item for the late prepass phase.
        late_preprocess_work_items[output_work_item_index].input_index = input_index;
        late_preprocess_work_items[output_work_item_index].output_or_indirect_parameters_index =
            indirect_parameters_index;
}
        // This mesh is culled. Skip it.
        return;
    }
}

    // Calculate inverse transpose.
    let local_from_world_transpose = transpose(maths::inverse_affine3(transpose(
        world_from_local_affine_transpose)));

    // Pack inverse transpose.
    let local_from_world_transpose_a = mat2x4<f32>(
        vec4<f32>(local_from_world_transpose[0].xyz, local_from_world_transpose[1].x),
        vec4<f32>(local_from_world_transpose[1].yz, local_from_world_transpose[2].xy));
    let local_from_world_transpose_b = local_from_world_transpose[2].z;

    // A virtual shadow map draws the instance once per clipmap level that renders a page under it,
    // each copy in its own output slot with its level beside it (`virtual_shadows/raster.wesl`).
    //
    // With static separation, a static caster draws only into pages whose static casters render
    // (`MASK_STATIC_RENDER`); a dynamic one into every page rendered this frame, and it marks the
    // requested pages under it so that they render again next frame. Without, every caster is dynamic
    // (and marks nothing).
@if(VIRTUAL_SHADOW_MAP) {
    atomicAdd(&vsm_stats[0], 1u);
    let cull_levels =
        (current_input[input_index].flags & MESH_FLAGS_NO_FRUSTUM_CULLING_BIT) == 0u;
    let footprint = vsm_light_footprint(
        world_from_local,
        mesh_culling_data[input_index].aabb_center.xyz,
        mesh_culling_data[input_index].aabb_half_extents.xyz);
    let separation = (vsm.flags & FLAG_STATIC_SEPARATION) != 0u;
    let dynamic_caster =
        separation && (current_input[input_index].flags & MESH_FLAGS_VSM_DYNAMIC_BIT) != 0u;
    let dynamic_draw = dynamic_caster || !separation;
    let class_bits = select(MASK_STATIC_RENDER, MASK_RENDER, dynamic_draw);
    if (dynamic_caster) {
        atomicAdd(&vsm_stats[3], 1u);
        if (cull_levels) {
            let travel = DEFORMATION_TRAVEL + length(vec3(
                world_from_local_affine_transpose[0].w - previous_world_from_local_affine_transpose[0].w,
                world_from_local_affine_transpose[1].w - previous_world_from_local_affine_transpose[1].w,
                world_from_local_affine_transpose[2].w - previous_world_from_local_affine_transpose[2].w,
            ));
            for (var level = 0u; level < vsm.level_count; level += 1u) {
                let interval = redraw_interval(travel, vsm.levels[level].texel_size, vsm.animated_caster_texels);
                let pages = vsm_footprint_render_rects(level, footprint, MASK_REQUESTED);
                if all(pages.a.zw >= pages.a.xy) {
                    vsm_mark_dynamic(level, pages.a, interval);
                }
                if all(pages.b.zw >= pages.b.xy) {
                    vsm_mark_dynamic(level, pages.b, interval);
                }
            }
        }
    }
    // The levels to draw into, at most `max_draws` (the slots batching reserved per instance), and
    // the pages each draw covers.
    // A level whose pages split into two rectangles gets a second draw while slots are left over.
    var rects: array<vec4<u32>, 16>;
    var second_rects: array<vec4<u32>, 16>;
    var levels = 0u;
    var split_levels = 0u;
    var draws = 0u;
    let full = vec4(0u, 0u, vsm.pages_per_side - 1u, vsm.pages_per_side - 1u);
    for (var level = 0u; level < vsm.level_count; level += 1u) {
        var found = VsmRects(full, vec4(1u, 1u, 0u, 0u));
        if (cull_levels) {
            found = vsm_footprint_render_rects(level, footprint, class_bits);
            if any(found.a.zw < found.a.xy) {
                continue;
            }
        }
        if (draws == virtual_shadow_immediates.max_draws) {
            atomicAdd(&vsm_stats[2], 1u);
            break;
        }
        rects[level] = found.a;
        second_rects[level] = found.b;
        levels |= 1u << level;
        if all(found.b.zw >= found.b.xy) {
            split_levels |= 1u << level;
        }
        draws += 1u;
    }
    if (draws == 0u) {
        return;
    }
    // Second rectangles in the slots left; a level without a slot for its second keeps one
    // rectangle around both.
    var splits = 0u;
    var pending = split_levels;
    while (pending != 0u) {
        let level = firstTrailingBit(pending);
        pending &= pending - 1u;
        if (draws + splits < virtual_shadow_immediates.max_draws) {
            splits += 1u;
        } else {
            split_levels &= ~(1u << level);
            let a = rects[level];
            let b = second_rects[level];
            rects[level] = vec4(min(a.xy, b.xy), max(a.zw, b.zw));
        }
    }
    draws += splits;
    var vsm_output_index =
        indirect_parameters_metadata[indirect_parameters_index].base_output_index + atomicAdd(
            &indirect_parameters_metadata[indirect_parameters_index].early_instance_count,
            draws
        );
    while (levels != 0u) {
        let level = firstTrailingBit(levels);
        levels &= levels - 1u;
        write_output(
            vsm_output_index,
            input_index,
            world_from_local_affine_transpose,
            previous_world_from_local_affine_transpose,
            local_from_world_transpose_a,
            local_from_world_transpose_b
        );
        if (vsm_output_index < arrayLength(&vsm_instance_levels)) {
            vsm_instance_levels[vsm_output_index] =
                vsm_pack_slot(level, rects[level], dynamic_draw);
        } else {
            // No level for the slot: collapse the copy to a point, it draws nothing.
            output[vsm_output_index].world_from_local = mat3x4<f32>();
            atomicAdd(&vsm_stats[2], 1u);
        }
        vsm_output_index += 1u;
        if (split_levels & (1u << level)) != 0u {
            write_output(
                vsm_output_index,
                input_index,
                world_from_local_affine_transpose,
                previous_world_from_local_affine_transpose,
                local_from_world_transpose_a,
                local_from_world_transpose_b
            );
            if (vsm_output_index < arrayLength(&vsm_instance_levels)) {
                vsm_instance_levels[vsm_output_index] =
                    vsm_pack_slot(level, second_rects[level], dynamic_draw);
            } else {
                output[vsm_output_index].world_from_local = mat3x4<f32>();
                atomicAdd(&vsm_stats[2], 1u);
            }
            vsm_output_index += 1u;
        }
    }
    atomicAdd(&vsm_stats[1], draws);
    atomicAdd(&vsm_stats[6], splits);
    atomicAdd(&vsm_stats[select(4u, 5u, dynamic_draw)], draws);
} @else {
    // Figure out the output index. In indirect mode, this involves bumping the
    // instance index in the indirect parameters metadata, which
    // `build_indirect_params.wesl` will use to generate the actual indirect
    // parameters. Otherwise, this index was directly supplied to us.
@if(INDIRECT && LATE_PHASE)
    let batch_output_index = atomicLoad(
        &indirect_parameters_metadata[indirect_parameters_index].early_instance_count
    ) + atomicAdd(
        &indirect_parameters_metadata[indirect_parameters_index].late_instance_count,
        1u
    );
@if(INDIRECT && !LATE_PHASE)
    let batch_output_index = atomicAdd(
        &indirect_parameters_metadata[indirect_parameters_index].early_instance_count,
        1u
    );

@if(INDIRECT)
    let mesh_output_index =
        indirect_parameters_metadata[indirect_parameters_index].base_output_index +
        batch_output_index;

    write_output(
        mesh_output_index,
        input_index,
        world_from_local_affine_transpose,
        previous_world_from_local_affine_transpose,
        local_from_world_transpose_a,
        local_from_world_transpose_b
    );
}
}

/// Writes the output `Mesh` of the input `input_index` at `mesh_output_index`.
fn write_output(
    mesh_output_index: u32,
    input_index: u32,
    world_from_local_affine_transpose: mat3x4<f32>,
    previous_world_from_local_affine_transpose: mat3x4<f32>,
    local_from_world_transpose_a: mat2x4<f32>,
    local_from_world_transpose_b: f32,
) {
    output[mesh_output_index].world_from_local = world_from_local_affine_transpose;
    output[mesh_output_index].previous_world_from_local =
        previous_world_from_local_affine_transpose;
    output[mesh_output_index].local_from_world_transpose_a = local_from_world_transpose_a;
    output[mesh_output_index].local_from_world_transpose_b = local_from_world_transpose_b;
    output[mesh_output_index].flags = current_input[input_index].flags;
    output[mesh_output_index].lightmap_uv_rect = current_input[input_index].lightmap_uv_rect;
    output[mesh_output_index].first_vertex_index = current_input[input_index].first_vertex_index;
    output[mesh_output_index].current_skin_index = current_input[input_index].current_skin_index;
    output[mesh_output_index].material_and_lightmap_bind_group_slot =
        current_input[input_index].material_and_lightmap_bind_group_slot;
    output[mesh_output_index].tag = current_input[input_index].tag;
    output[mesh_output_index].morph_descriptor_index = current_input[input_index].morph_descriptor_index;
    output[mesh_output_index].metadata_index = current_input[input_index].metadata_index;
    let center = current_input[input_index].visibility_range_center;
    output[mesh_output_index].visibility_range_center = vec3(center[0], center[1], center[2]);
}
