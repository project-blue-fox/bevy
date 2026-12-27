//! Page management of a virtual shadow map, on the GPU in the frame that needs the pages (Unreal's
//! way: no read-back, so a page a pixel needs is rendered in the same frame).
//!
//! Order of the passes each frame:
//! 1. `update_entries`: forget last frame's per-frame flags (and turn last frame's dynamic marks into
//!    `ENTRY_DYNAMIC`), queue the coarse pages for a redraw when their geometry has landed, release pages that scrolled out of their level's region or whose level's depth
//!    mapping changed; `invalidate`: mark pages under changed casters dirty.
//! 2. `mark_depth`: every depth pixel requests the page it reads (and the neighbour when it is near a
//!    page edge, for filtering), once per run of equal requests in its 16 x 16 pixel tile.
//! 3. `collect_requests`: requested mapped pages are kept, and queued for rendering when dirty (their
//!    static casters too: `ENTRY_STATIC_RENDER`) or, with static separation, when a dynamic caster
//!    overlapped them last frame (only the dynamic casters, over the static layer such a page keeps:
//!    `ENTRY_STATIC_VALID`; a page without one renders its static casters into it first); requested pages without memory are queued
//!    for allocation. The coarsest levels are requested in full. A dynamic page that is not requested
//!    turns dirty: its combined layer keeps a dynamic caster that may move on.
//! 4. `classify_pool`, `prefix`, `scatter_pool`: list the physical pages that can be handed out, free
//!    ones first, then cached pages not requested for the longest (age buckets: an approximate LRU).
//! 5. `allocate`: queued requests take pages from that list; an evicted page's old entry is cleared.
//! 6. `prepare_clear`, `clear_pages`: pages whose static casters render are cleared to the farthest
//!    depth (and their static layer, if they keep one); pages that render only their dynamic casters copy the static layer into the
//!    combined one.
//! 7. `build_mask_blocks`, `build_mask_mip`: the render mask (`MASK_RENDER`, `MASK_STATIC_RENDER`).

import package::virtual_shadows::types::{
    PAGE_SIZE, ENTRY_PHYS_MASK, ENTRY_MAPPED, ENTRY_DIRTY, ENTRY_RENDER, ENTRY_REQUESTED,
    ENTRY_STATIC_RENDER, ENTRY_DYNAMIC, ENTRY_STATIC_VALID, NO_ENTRY, FLAG_INVALIDATE_ALL,
    FLAG_STATIC_SEPARATION, ENTRY_COARSE, ENTRY_STALE, FLAG_REDRAW_COARSE, COARSE_REDRAWS_PER_FRAME,
    LEVEL_FLAG_RESET, MASK_RENDER, MASK_STATIC_RENDER, MASK_REQUESTED, VirtualShadowUniform,
    level_for_distance,
    world_page, page_slot, region_page_in_slot, entry_index, pool_page_origin, mask_level_size,
    mask_mip_offset, roll_entry_flags,
};
@if(MARK_DEPTH) import bevy_render::view::View;

struct PhysicalPage {
    /// The page-table entry that owns the page, or `NO_ENTRY`.
    entry: u32,
    /// The frame in which a pixel last requested it.
    last_requested: u32,
}

const BUCKETS: u32 = 5u;
/// Half-size, in pages, of the square around the camera that coarse levels keep.
const COARSE_RADIUS_PAGES: u32 = 8u;
const NO_BUCKET: u32 = 0xFFFFFFFFu;

struct AllocState {
    new_request_count: atomic<u32>,
    render_count: atomic<u32>,
    overflow: atomic<u32>,
    available_count: u32,
    bucket_count: array<atomic<u32>, 5>,
    bucket_offset: array<u32, 5>,
    bucket_cursor: array<atomic<u32>, 5>,
    allocate_dispatch_x: u32,
    allocate_dispatch_y: u32,
    allocate_dispatch_z: u32,
    clear_dispatch_x: u32,
    clear_dispatch_y: u32,
    clear_dispatch_z: u32,
    requested_count: atomic<u32>,
    cached_count: atomic<u32>,
    /// Pages whose static casters render this frame (new or dirty).
    static_render_count: atomic<u32>,
    /// Pages that render only their dynamic casters this frame.
    dynamic_render_count: atomic<u32>,
    /// Requested pages that hold coarser meshlet geometry than asked for.
    coarse_count: atomic<u32>,
    /// Requested stale pages this frame, those beyond `COARSE_REDRAWS_PER_FRAME` included.
    stale_count: atomic<u32>,
    /// Coarse pages drawn again since the map was made: the CPU clears the words before it only.
    coarse_redrawn: atomic<u32>,
}

@group(0) @binding(0) var<uniform> vsm: VirtualShadowUniform;
@group(0) @binding(1) var<storage, read_write> page_table: array<atomic<u32>>;
@group(0) @binding(2) var<storage, read_write> page_owner: array<vec2<i32>>;
@group(0) @binding(3) var<storage, read_write> physical_pages: array<PhysicalPage>;
@group(0) @binding(4) var<storage, read_write> alloc: AllocState;
@group(0) @binding(5) var<storage, read_write> new_requests: array<u32>;
@group(0) @binding(6) var<storage, read_write> available: array<u32>;
@group(0) @binding(7) var<storage, read_write> render_list: array<u32>;
@group(0) @binding(8) var<storage, read> invalidations: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read_write> render_mask: array<u32>;

/// The mip of the render mask that `build_mask_mip` builds.
// A struct, not a bare `u32`: naga writes no HLSL for other immediates (gfx-rs/wgpu#5683).
@if(BUILD_MASK_MIP)
struct MaskMip {
    mip: u32,
}
@if(BUILD_MASK_MIP)
var<immediate> mask_mip: MaskMip;

/// Only `mark_depth` binds the view and its depth.
@if(MARK_DEPTH)
@group(1) @binding(0) var<uniform> view: View;
@if(MARK_DEPTH && MULTISAMPLED)
@group(1) @binding(1) var depth: texture_depth_multisampled_2d;
@if(MARK_DEPTH && !MULTISAMPLED)
@group(1) @binding(1) var depth: texture_depth_2d;

/// Only `clear_pages` binds the pool (it copies between its layers).
@if(CLEAR_PAGES)
@group(1) @binding(0) var pool: texture_storage_2d<r32uint, read_write>;

fn entry_count() -> u32 {
    return vsm.pages_per_side * vsm.pages_per_side * vsm.level_count;
}

@compute
@workgroup_size(64, 1, 1)
fn update_entries(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if e >= entry_count() { return; }
    let last = atomicLoad(&page_table[e]);
    // Most entries hold no page.
    if last == 0u { return; }
    let n = vsm.pages_per_side;
    let per_level = n * n;
    let level_index = e / per_level;
    let slot_index = e % per_level;
    let slot = vec2(slot_index % n, slot_index / n);
    let level = &vsm.levels[level_index];

    var entry = roll_entry_flags(last);
    if (entry & ENTRY_MAPPED) != 0u {
        let expected = region_page_in_slot((*level).origin_page, slot, n);
        if any(page_owner[e] != expected) || ((*level).flags & LEVEL_FLAG_RESET) != 0u {
            // Scrolled out of the region, or the level's depth moved: give the page back.
            physical_pages[entry & ENTRY_PHYS_MASK].entry = NO_ENTRY;
            entry = 0u;
        } else {
            if (vsm.flags & FLAG_INVALIDATE_ALL) != 0u {
                entry |= ENTRY_DIRTY;
            }
            if (vsm.flags & FLAG_REDRAW_COARSE) != 0u && (entry & ENTRY_COARSE) != 0u {
                entry = (entry & ~ENTRY_COARSE) | ENTRY_STALE;
            }
        }
    }
    atomicStore(&page_table[e], entry);
}

/// Rectangles per row of the dispatch (`mod.rs`).
const INVALIDATIONS_PER_ROW = 32768u;

/// Marks the mapped pages under changed casters: dirty under a static one, under a dynamic one only to
/// draw their dynamic casters again. One workgroup per (caster rectangle, level), its threads striding over
/// the rectangle's pages within the level's region. The rectangles lie in rows along x and z.
@compute
@workgroup_size(64, 1, 1)
fn invalidate(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    let rect_index = group.z * INVALIDATIONS_PER_ROW + group.x;
    if rect_index >= vsm.invalidation_count { return; }
    let rect = invalidations[rect_index];
    let change = select(ENTRY_DYNAMIC, ENTRY_DIRTY, rect_index < vsm.stale_count);
    let level_index = group.y;
    let level = &vsm.levels[level_index];
    let n = i32(vsm.pages_per_side);
    let page_size = (*level).texel_size * f32(PAGE_SIZE);
    let lo = max(world_page(rect.xy, page_size), (*level).origin_page);
    let hi = min(world_page(rect.zw, page_size), (*level).origin_page + vec2(n - 1));
    if any(hi < lo) { return; }
    let size = vec2<u32>(hi - lo) + 1u;
    for (var i = thread; i < size.x * size.y; i += 64u) {
        let page = lo + vec2(i32(i % size.x), i32(i / size.x));
        let e = entry_index(level_index, page_slot(page, vsm.pages_per_side), vsm.pages_per_side);
        if (atomicLoad(&page_table[e]) & ENTRY_MAPPED) != 0u && all(page_owner[e] == page) {
            atomicOr(&page_table[e], change);
        }
    }
}

fn in_region(page: vec2<i32>, origin_page: vec2<i32>) -> bool {
    let rel = page - origin_page;
    return all(rel >= vec2(0)) && all(rel < vec2(i32(vsm.pages_per_side)));
}

/// The pages a receiver requests: its page of a level and the neighbours within the filter margin.
struct Marks {
    level: u32,
    page: vec2<i32>,
    /// The neighbours: -1, 0 or 1 pages from `page` per axis.
    lo: vec2<i32>,
    hi: vec2<i32>,
    /// `marks_key` of these, 0 for none.
    key: u32,
}

/// What a receiver at world position `world` requests: the page it reads, and its neighbours when it
/// is within the filter margin of the page's edge.
@if(MARK_DEPTH)
fn marks_at(world: vec3<f32>) -> Marks {
    var out = Marks(0u, vec2(0), vec2(0), vec2(0), 0u);
    let light = (vsm.light_from_world * vec4(world, 1.0)).xyz;
    let first = level_for_distance(
        length(light - vsm.camera_light),
        vsm.first_level,
        vsm.lod_bias,
        vsm.pages_per_side,
        vsm.level_count,
        vsm.pixel_footprint,
        vsm.virtual_size,
    );
    if first < 0 { return out; }
    for (var i = u32(first); i < vsm.level_count; i += 1u) {
        let level = &vsm.levels[i];
        let page_size = (*level).texel_size * f32(PAGE_SIZE);
        let page = world_page(light.xy, page_size);
        if !in_region(page, (*level).origin_page) { continue; }
        let in_page = light.xy / (*level).texel_size - vec2<f32>(page) * f32(PAGE_SIZE);
        let margin = vsm.mark_margin_texels;
        out.level = i;
        out.page = page;
        out.lo = select(vec2(0), vec2(-1), in_page < vec2(margin));
        out.hi = select(vec2(0), vec2(1), in_page > vec2(f32(PAGE_SIZE) - margin));
        let e = entry_index(i, page_slot(page, vsm.pages_per_side), vsm.pages_per_side);
        let sides = vec4<u32>(vec4(-out.lo, out.hi));
        out.key = ((e << 4u) | sides.x | (sides.y << 1u) | (sides.z << 2u) | (sides.w << 3u)) + 1u;
        return out;
    }
    return out;
}

fn request(level_index: u32, page: vec2<i32>) {
    let e = entry_index(level_index, page_slot(page, vsm.pages_per_side), vsm.pages_per_side);
    if (atomicLoad(&page_table[e]) & ENTRY_REQUESTED) == 0u {
        atomicOr(&page_table[e], ENTRY_REQUESTED);
    }
}

/// Requests the pages of `marks`.
fn request_marks(marks: Marks) {
    let origin_page = vsm.levels[marks.level].origin_page;
    for (var y = marks.lo.y; y <= marks.hi.y; y += 1) {
        for (var x = marks.lo.x; x <= marks.hi.x; x += 1) {
            let page = marks.page + vec2(x, y);
            if (x == 0 && y == 0) || in_region(page, origin_page) {
                request(marks.level, page);
            }
        }
    }
}

/// Pixels per side of the tile of a `mark_depth` workgroup: 8 x 8 threads of 2 x 2 pixels.
const MARK_TILE: u32 = 16u;

/// The `Marks::key` of each pixel of the workgroup's tile (row-major).
@if(MARK_DEPTH)
var<workgroup> tile_keys: array<u32, 256>;

/// What the receiver at a pixel `id` of the main pass viewport requests (`key` 0: nothing).
@if(MARK_DEPTH)
fn marks_at_pixel(id: vec2<u32>) -> Marks {
    let viewport = view.main_pass_viewport;
    if any(vec2<f32>(id) >= viewport.zw) {
        return Marks(0u, vec2(0), vec2(0), vec2(0), 0u);
    }
    let d = textureLoad(depth, vec2<u32>(viewport.xy) + id, 0);
    // Reverse z: 0 is the far plane (sky).
    if d <= 0.0 {
        return Marks(0u, vec2(0), vec2(0), vec2(0), 0u);
    }
    let uv = (vec2<f32>(id) + 0.5) / viewport.zw;
    let ndc = vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let world = view.world_from_clip * ndc;
    return marks_at(world.xyz / world.w);
}

/// Requests the pages the pixels' receivers read, 2 x 2 pixels per thread. The pixels of a tile
/// mostly request the same pages, and the page table's atomics are costly: a pixel requests only when
/// its left and top neighbours in the tile request something else. Every distinct request of the tile
/// is still made, by the pixel at the top left of each run of equal ones.
@if(MARK_DEPTH)
@compute
@workgroup_size(8, 8, 1)
fn mark_depth(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
) {
    var marks: array<Marks, 4>;
    for (var i = 0u; i < 4u; i += 1u) {
        let in_tile = local.xy * 2u + vec2(i & 1u, i >> 1u);
        marks[i] = marks_at_pixel(group.xy * MARK_TILE + in_tile);
        tile_keys[in_tile.y * MARK_TILE + in_tile.x] = marks[i].key;
    }
    workgroupBarrier();
    for (var i = 0u; i < 4u; i += 1u) {
        let key = marks[i].key;
        let in_tile = local.xy * 2u + vec2(i & 1u, i >> 1u);
        let at = in_tile.y * MARK_TILE + in_tile.x;
        if key == 0u
            || (in_tile.x > 0u && tile_keys[at - 1u] == key)
            || (in_tile.y > 0u && tile_keys[at - MARK_TILE] == key) {
            continue;
        }
        request_marks(marks[i]);
    }
}

@compute
@workgroup_size(64, 1, 1)
fn collect_requests(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = id.x;
    if e >= entry_count() { return; }
    let level_index = e / (vsm.pages_per_side * vsm.pages_per_side);
    var entry = atomicLoad(&page_table[e]);
    // The coarsest levels keep the pages around the camera, for receivers without depth.
    if level_index + vsm.coarse_levels >= vsm.level_count {
        let n = vsm.pages_per_side;
        let cell = e % (n * n);
        let slot = vec2(cell % n, cell / n);
        let page = region_page_in_slot(vsm.levels[level_index].origin_page, slot, n);
        let rel = page - vsm.levels[level_index].origin_page - vec2(i32(n / 2u));
        if all(abs(rel) < vec2(i32(COARSE_RADIUS_PAGES))) {
            entry |= ENTRY_REQUESTED;
        }
    }
    if entry == 0u { return; }
    if (entry & ENTRY_REQUESTED) == 0u {
        // Not rendered while a dynamic caster may move on: render it in full when next requested.
        if (entry & (ENTRY_MAPPED | ENTRY_DYNAMIC)) == (ENTRY_MAPPED | ENTRY_DYNAMIC) {
            atomicStore(&page_table[e], entry | ENTRY_DIRTY);
        }
        return;
    }
    atomicAdd(&alloc.requested_count, 1u);
    if (entry & ENTRY_MAPPED) != 0u {
        physical_pages[entry & ENTRY_PHYS_MASK].last_requested = vsm.frame;
        let separation = (vsm.flags & FLAG_STATIC_SEPARATION) != 0u;
        let dynamic = (entry & ENTRY_DYNAMIC) != 0u && separation;
        var full = (entry & ENTRY_DIRTY) != 0u || (dynamic && (entry & ENTRY_STATIC_VALID) == 0u);
        if !full && (entry & ENTRY_STALE) != 0u {
            full = atomicAdd(&alloc.stale_count, 1u) < COARSE_REDRAWS_PER_FRAME;
            if full {
                atomicAdd(&alloc.coarse_redrawn, 1u);
            }
        }
        if !full && (entry & (ENTRY_COARSE | ENTRY_STALE)) != 0u {
            atomicAdd(&alloc.coarse_count, 1u);
        }
        if full {
            // The static casters render; a page under dynamic casters keeps them in its static
            // layer too. The cull marks it coarse again if geometry is still missing.
            entry = (entry & ~(ENTRY_DIRTY | ENTRY_STATIC_VALID | ENTRY_COARSE | ENTRY_STALE))
                | ENTRY_RENDER | ENTRY_STATIC_RENDER | select(0u, ENTRY_STATIC_VALID, dynamic);
            render_list[atomicAdd(&alloc.render_count, 1u)] = e;
            atomicAdd(&alloc.static_render_count, 1u);
        } else if dynamic {
            entry |= ENTRY_RENDER;
            render_list[atomicAdd(&alloc.render_count, 1u)] = e;
            atomicAdd(&alloc.dynamic_render_count, 1u);
        } else {
            atomicAdd(&alloc.cached_count, 1u);
        }
    } else {
        new_requests[atomicAdd(&alloc.new_request_count, 1u)] = e;
    }
    atomicStore(&page_table[e], entry);
}

/// Which list a physical page goes to: 0 free, 1 to 4 cached and not requested this frame (oldest
/// first), `NO_BUCKET` in use this frame.
fn bucket_of(p: u32) -> u32 {
    let page = physical_pages[p];
    if page.entry == NO_ENTRY { return 0u; }
    let age = vsm.frame - page.last_requested;
    if age == 0u { return NO_BUCKET; }
    if age >= 64u { return 1u; }
    if age >= 16u { return 2u; }
    if age >= 4u { return 3u; }
    return 4u;
}

@compute
@workgroup_size(64, 1, 1)
fn classify_pool(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= vsm.pool_pages { return; }
    let b = bucket_of(id.x);
    if b != NO_BUCKET {
        atomicAdd(&alloc.bucket_count[b], 1u);
    }
}

@compute
@workgroup_size(1, 1, 1)
fn prefix() {
    var offset = 0u;
    for (var b = 0u; b < BUCKETS; b += 1u) {
        alloc.bucket_offset[b] = offset;
        offset += atomicLoad(&alloc.bucket_count[b]);
    }
    alloc.available_count = offset;
    alloc.allocate_dispatch_x = (atomicLoad(&alloc.new_request_count) + 63u) / 64u;
    alloc.allocate_dispatch_y = 1u;
    alloc.allocate_dispatch_z = 1u;
}

@compute
@workgroup_size(64, 1, 1)
fn scatter_pool(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= vsm.pool_pages { return; }
    let b = bucket_of(id.x);
    if b != NO_BUCKET {
        available[alloc.bucket_offset[b] + atomicAdd(&alloc.bucket_cursor[b], 1u)] = id.x;
    }
}

@compute
@workgroup_size(64, 1, 1)
fn allocate(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= atomicLoad(&alloc.new_request_count) { return; }
    if i >= alloc.available_count {
        // Pool full: the page stays unmapped and its pixels read a coarser level.
        atomicAdd(&alloc.overflow, 1u);
        return;
    }
    let e = new_requests[i];
    let p = available[i];
    // The evicted page's owner was not requested this frame, so no other thread touches it.
    let old = physical_pages[p].entry;
    if old != NO_ENTRY {
        atomicStore(&page_table[old], 0u);
    }
    let n = vsm.pages_per_side;
    let per_level = n * n;
    let slot_index = e % per_level;
    let slot = vec2(slot_index % n, slot_index / n);
    page_owner[e] = region_page_in_slot(vsm.levels[e / per_level].origin_page, slot, n);
    physical_pages[p] = PhysicalPage(e, vsm.frame);
    atomicStore(
        &page_table[e],
        ENTRY_MAPPED | ENTRY_REQUESTED | ENTRY_RENDER | ENTRY_STATIC_RENDER | p,
    );
    render_list[atomicAdd(&alloc.render_count, 1u)] = e;
    atomicAdd(&alloc.static_render_count, 1u);
}

@compute
@workgroup_size(1, 1, 1)
fn prepare_clear() {
    // One workgroup of 16 x 16 texels per 16 x 16 tile of each page to render.
    alloc.clear_dispatch_x = PAGE_SIZE / 16u;
    alloc.clear_dispatch_y = PAGE_SIZE / 16u;
    alloc.clear_dispatch_z = atomicLoad(&alloc.render_count);
}

@if(CLEAR_PAGES)
@compute
@workgroup_size(16, 16, 1)
fn clear_pages(@builtin(global_invocation_id) id: vec3<u32>) {
    let e = render_list[id.z];
    let entry = atomicLoad(&page_table[e]);
    let combined = pool_page_origin(entry & ENTRY_PHYS_MASK, vsm.pool_columns) + id.xy;
    let static_texel = combined + vec2(0u, vsm.static_row_offset);
    if (entry & ENTRY_STATIC_RENDER) != 0u {
        textureStore(pool, combined, vec4(0u));
        if (entry & ENTRY_STATIC_VALID) != 0u {
            textureStore(pool, static_texel, vec4(0u));
        }
    } else {
        // Only the dynamic casters render: they draw over the static depth.
        textureStore(pool, combined, textureLoad(pool, static_texel));
    }
}

/// Pages per side of the block of a `build_mask_blocks` workgroup.
const MASK_BLOCK: u32 = 16u;
/// Cells of the block's mips 1 to 4: 8 x 8, 4 x 4, 2 x 2 and 1.
const BLOCK_MIP_CELLS: u32 = 85u;
/// The block's mips 1 to 4, one after the other.
var<workgroup> block_mips: array<atomic<u32>, BLOCK_MIP_CELLS>;

/// The first cell of mip `mip` (1 to 4) in `block_mips`.
fn block_mip_offset(mip: u32) -> u32 {
    // 0, 64, 80, 84.
    return (256u - (1024u >> (2u * mip))) / 3u;
}

/// Render mask, mips 0 to 4: per level, one word per page of the region (region-relative, row major):
/// `MASK_RENDER` where the page is rendered this frame, `MASK_STATIC_RENDER` where its static casters
/// are, `MASK_REQUESTED` where it is requested. Culling tests rectangles against its mips, static
/// casters the second bit; dynamic casters mark the requested pages under them.
///
/// One workgroup per block of pages and level, a thread per page: the mips of a block need no dispatch
/// of their own each, which would wait for the one before.
@compute
@workgroup_size(16, 16, 1)
fn build_mask_blocks(
    @builtin(workgroup_id) group: vec3<u32>,
    @builtin(local_invocation_id) local: vec3<u32>,
    @builtin(local_invocation_index) thread: u32,
) {
    if thread < BLOCK_MIP_CELLS { atomicStore(&block_mips[thread], 0u); }
    workgroupBarrier();
    let n = vsm.pages_per_side;
    let level_index = group.z;
    let base = level_index * mask_level_size(n);
    let cell = group.xy * MASK_BLOCK + local.xy;
    if all(cell < vec2(n)) {
        let page = vsm.levels[level_index].origin_page + vec2<i32>(cell);
        let entry = atomicLoad(&page_table[entry_index(level_index, page_slot(page, n), n)]);
        let bits = select(0u, MASK_RENDER, (entry & ENTRY_RENDER) != 0u)
            | select(0u, MASK_STATIC_RENDER, (entry & ENTRY_STATIC_RENDER) != 0u)
            | select(0u, MASK_REQUESTED, (entry & ENTRY_REQUESTED) != 0u);
        render_mask[base + cell.y * n + cell.x] = bits;
        for (var mip = 1u; bits != 0u && mip <= 4u; mip += 1u) {
            let at = local.xy >> vec2(mip);
            atomicOr(&block_mips[block_mip_offset(mip) + at.y * (MASK_BLOCK >> mip) + at.x], bits);
        }
    }
    workgroupBarrier();
    if thread >= BLOCK_MIP_CELLS { return; }
    var mip = 1u;
    while mip < 4u && thread >= block_mip_offset(mip + 1u) { mip += 1u; }
    let side = MASK_BLOCK >> mip;
    let in_block = thread - block_mip_offset(mip);
    let at = group.xy * side + vec2(in_block % side, in_block / side);
    let size = n >> mip;
    if all(at < vec2(size)) {
        render_mask[base + mask_mip_offset(n, mip) + at.y * size + at.x] = atomicLoad(&block_mips[thread]);
    }
}

/// Render mask, mip `mask_mip` (those above the blocks'): the bits any of the four cells below has.
@if(BUILD_MASK_MIP)
@compute
@workgroup_size(64, 1, 1)
fn build_mask_mip(@builtin(global_invocation_id) id: vec3<u32>) {
    let n = vsm.pages_per_side;
    let size = n >> mask_mip.mip;
    let below = n >> (mask_mip.mip - 1u);
    let per_level = size * size;
    let i = id.x;
    if i >= per_level * vsm.level_count { return; }
    let level_index = i / per_level;
    let cell = i % per_level;
    let x = (cell % size) * 2u;
    let y = (cell / size) * 2u;
    let base = level_index * mask_level_size(n) + mask_mip_offset(n, mask_mip.mip - 1u);
    let any_set = render_mask[base + y * below + x] | render_mask[base + y * below + x + 1u]
        | render_mask[base + (y + 1u) * below + x] | render_mask[base + (y + 1u) * below + x + 1u];
    render_mask[level_index * mask_level_size(n) + mask_mip_offset(n, mask_mip.mip) + cell] = any_set;
}
