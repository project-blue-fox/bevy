//! Types and helpers shared by the virtual shadow map passes: page management, raster and sampling.
//! The layout is described in `bevy_light::virtual_shadow` (CPU side, same rules).

/// Texels per side of a page.
const PAGE_SIZE: u32 = 128u;
/// Most clipmap levels.
const MAX_LEVELS: u32 = 16u;

/// Page-table entry: the physical page in the low 16 bits, flags above.
const ENTRY_PHYS_MASK: u32 = 0xFFFFu;
/// The entry has a physical page, owned by the world page its slot holds in the current region.
const ENTRY_MAPPED: u32 = 0x80000000u;
/// The page's depth is stale (a caster changed); it is rendered again when next requested.
const ENTRY_DIRTY: u32 = 0x40000000u;
/// The page is rendered this frame: its static layer, or only its dynamic casters
/// (`ENTRY_STATIC_RENDER`).
const ENTRY_RENDER: u32 = 0x20000000u;
/// A pixel needs the page this frame.
const ENTRY_REQUESTED: u32 = 0x10000000u;
/// The page's static casters are rendered this frame (it is new, or a static caster changed): both
/// layers are cleared and every caster draws. Without it, a page that is rendered copies its static
/// layer into the combined one and only the dynamic casters draw.
const ENTRY_STATIC_RENDER: u32 = 0x08000000u;
/// A dynamic caster overlapped the page last frame, or one that moved overlaps it now (static separation):
/// its combined layer holds more than its static casters. With `ENTRY_REDRAW` it is rendered again.
const ENTRY_DYNAMIC: u32 = 0x04000000u;
/// A dynamic caster overlaps the page this frame (set by the standard-mesh preprocessing, after the
/// page management); `update_entries` turns it into `ENTRY_DYNAMIC` next frame.
const ENTRY_DYNAMIC_NEXT: u32 = 0x02000000u;
/// The page's static layer holds its static casters. Only pages under dynamic casters keep one: the
/// static casters of other pages write only the combined layer, and such a page renders its static
/// casters again (`ENTRY_STATIC_RENDER`) when a dynamic caster first comes over it.
const ENTRY_STATIC_VALID: u32 = 0x01000000u;
/// The page's static casters were drawn while a wanted meshlet page was missing: from coarser geometry
/// than asked for. Set by the meshlet cull, gone once the page is drawn in full again or freed.
const ENTRY_COARSE: u32 = 0x00010000u;
/// The dynamic casters over the page are drawn again this frame, while it is requested. Not set for a page
/// under casters that have swayed by less than `animated_caster_texels` since it was drawn (`redraw_interval`).
const ENTRY_REDRAW: u32 = 0x00040000u;
/// A dynamic caster over the page asks for `ENTRY_REDRAW` in the next frame.
const ENTRY_REDRAW_NEXT: u32 = 0x00080000u;
/// A coarse page whose batch has come (`FLAG_REDRAW_COARSE`): it is drawn again when requested, at
/// most `COARSE_REDRAWS_PER_FRAME` of these a frame.
const ENTRY_STALE: u32 = 0x00020000u;

/// A physical page that no entry owns.
const NO_ENTRY: u32 = 0xFFFFFFFFu;

/// Uniform flag: every mapped page is stale (the light turned, or the settings changed).
const FLAG_INVALIDATE_ALL: u32 = 1u;
/// Uniform flag: static separation. The pool has a static layer `static_row_offset` texel rows below
/// the combined one, which samplers read.
const FLAG_STATIC_SEPARATION: u32 = 2u;
/// Uniform flag: the raster passes count their fragments that write a page and those that do not
/// (debug statistics, an atomic per fragment).
const FLAG_COUNT_FRAGMENTS: u32 = 4u;
/// Uniform flag: meshlet pages have landed; `update_entries` turns `ENTRY_COARSE` into `ENTRY_STALE`.
const FLAG_REDRAW_COARSE: u32 = 8u;

/// The most stale pages drawn again in a frame: a redraw of everything at once would be a spike.
const COARSE_REDRAWS_PER_FRAME: u32 = 128u;

/// Render mask bits (all mips): a page under the cell is rendered this frame / its static casters are
/// / it is requested this frame.
const MASK_RENDER: u32 = 1u;
const MASK_STATIC_RENDER: u32 = 2u;
const MASK_REQUESTED: u32 = 4u;
/// Level flag: the level's depth mapping changed; its pages are released.
const LEVEL_FLAG_RESET: u32 = 1u;

struct VirtualShadowLevel {
    /// World to the level's clip space (x, y over the region, row 0 at the top; z the stored depth).
    clip_from_world: mat4x4<f32>,
    /// Light-space x and y of the region's smallest corner.
    origin: vec2<f32>,
    /// The world page at the region's smallest corner.
    origin_page: vec2<i32>,
    texel_size: f32,
    depth_anchor: f32,
    depth_half_range: f32,
    flags: u32,
}

struct VirtualShadowUniform {
    light_from_world: mat4x4<f32>,
    camera_light: vec3<f32>,
    level_count: u32,
    first_level: i32,
    pages_per_side: u32,
    virtual_size: u32,
    pool_pages: u32,
    pool_columns: u32,
    frame: u32,
    flags: u32,
    invalidation_count: u32,
    /// The first of the invalidations: those of static casters. The others are of dynamic ones.
    stale_count: u32,
    lod_bias: f32,
    coarse_levels: u32,
    debug_view: u32,
    filter_rays: u32,
    filter_samples: u32,
    mark_margin_texels: f32,
    pixel_footprint: f32,
    /// Tangent of the light source's angular radius (ray-traced filter).
    tan_source_radius: f32,
    /// World length of the ray-traced filter's rays towards the light.
    ray_length: f32,
    /// Texel rows from a page in the pool's combined layer to the same page in its static layer
    /// (`FLAG_STATIC_SEPARATION`), 0 without.
    static_row_offset: u32,
    /// The light's direction towards it, and its normal and depth biases (those of its cascades).
    direction_to_light: vec3<f32>,
    shadow_normal_bias: f32,
    shadow_depth_bias: f32,
    /// How far, in texels, a swaying caster may move before the pages under it render again
    /// (`redraw_interval`).
    animated_caster_texels: f32,
    levels: array<VirtualShadowLevel, MAX_LEVELS>,
}

/// The level index a receiver at `distance` from the camera reads first (before checking it lies in
/// the region), or -1 beyond the last level. Matches `bevy_light::virtual_shadow::level_index`: the
/// coarser of the level whose texel matches the pixel footprint and the finest level that reaches.
fn level_for_distance(
    distance: f32,
    first_level: i32,
    lod_bias: f32,
    pages_per_side: u32,
    level_count: u32,
    pixel_footprint: f32,
    virtual_size: u32,
) -> i32 {
    let d = max(distance, 1e-30);
    let reach = 1.0 - 1.0 / (f32(pages_per_side) * 0.5);
    let coverage = ceil(log2(d / reach));
    var resolution = coverage + round(lod_bias);
    if pixel_footprint > 0.0 {
        resolution = round(log2(d * pixel_footprint * f32(virtual_size) * 0.5) + lod_bias);
    }
    // Coverage decides whether a level reaches at all; resolution may ask for a coarser level than
    // the last, which then serves with finer texels than needed.
    let coverage_index = max(i32(coverage) - first_level, 0);
    let resolution_index = clamp(i32(resolution) - first_level, 0, i32(level_count) - 1);
    return select(-1, max(coverage_index, resolution_index), coverage_index < i32(level_count));
}

/// The world page of a light-space position at a level with pages `page_size` wide.
fn world_page(light_xy: vec2<f32>, page_size: f32) -> vec2<i32> {
    return vec2<i32>(floor(light_xy / page_size));
}

/// The toroidal slot of a world page.
fn page_slot(page: vec2<i32>, pages_per_side: u32) -> vec2<u32> {
    let n = i32(pages_per_side);
    return vec2<u32>(((page % n) + n) % n);
}

/// The world page a region starting at `origin_page` keeps in `slot`.
fn region_page_in_slot(origin_page: vec2<i32>, slot: vec2<u32>, pages_per_side: u32) -> vec2<i32> {
    let n = i32(pages_per_side);
    let offset = (((vec2<i32>(slot) - origin_page) % n) + n) % n;
    return origin_page + offset;
}

/// Index of a page-table entry.
fn entry_index(level_index: u32, slot: vec2<u32>, pages_per_side: u32) -> u32 {
    return (level_index * pages_per_side + slot.y) * pages_per_side + slot.x;
}

/// The texel at the top-left corner of a physical page in the pool.
fn pool_page_origin(physical_page: u32, pool_columns: u32) -> vec2<u32> {
    return vec2(physical_page % pool_columns, physical_page / pool_columns) * PAGE_SIZE;
}

/// Page-table entry update of `update_entries`: forgets the per-frame flags and rolls the dynamic
/// marks (last frame's become this frame's `ENTRY_DYNAMIC` and `ENTRY_REDRAW`).
fn roll_entry_flags(entry: u32) -> u32 {
    let cleared = entry
        & ~(ENTRY_RENDER | ENTRY_REQUESTED | ENTRY_STATIC_RENDER | ENTRY_DYNAMIC | ENTRY_DYNAMIC_NEXT
            | ENTRY_REDRAW | ENTRY_REDRAW_NEXT);
    if (entry & ENTRY_DYNAMIC_NEXT) != 0u {
        return cleared | ENTRY_DYNAMIC | select(0u, ENTRY_REDRAW, (entry & ENTRY_REDRAW_NEXT) != 0u);
    }
    // Every dynamic caster has left a page that was not rendered since: it still shows them, and renders
    // once more without them. (A dirty page renders in full anyway.)
    if (entry & (ENTRY_DYNAMIC | ENTRY_RENDER | ENTRY_DIRTY)) == ENTRY_DYNAMIC {
        return cleared | ENTRY_DYNAMIC | ENTRY_REDRAW;
    }
    return cleared;
}

/// The most frames a page under swaying casters waits before it renders again, a power of two.
const MAX_REDRAW_INTERVAL: u32 = 4u;
/// As `MAX_REDRAW_INTERVAL`, under dynamic casters that stand still, or as good as still for texels this
/// wide: what the page shows is right, but one may have changed its shape or have loaded since.
const RESTING_REDRAW_INTERVAL: u32 = 32u;
/// How many times `RESTING_REDRAW_INTERVAL` frames of its movement must fit into the tolerance for a caster
/// to count as standing still: it moves faster at other moments of its sway.
const RESTING_RESERVE: f32 = 8.0;

/// How far, in world units, a point of a dynamic caster that is no part of an assembly may move in a frame
/// beyond the movement of its transform: the limbs of a creature, a blade of grass. Only on levels whose
/// texels are many times this wide may the pages under such casters wait (`redraw_interval`).
const DEFORMATION_TRAVEL: f32 = 0.05;

/// Every how many frames (a power of two) a page with texels `texel_size` wide renders again under a caster
/// that moves by `travel` in a frame, so that it moves by less than `tolerance` texels in between.
fn redraw_interval(travel: f32, texel_size: f32, tolerance: f32) -> u32 {
    if travel * f32(RESTING_REDRAW_INTERVAL) * RESTING_RESERVE < tolerance * texel_size {
        return RESTING_REDRAW_INTERVAL;
    }
    var interval = 1u;
    while interval < MAX_REDRAW_INTERVAL && travel * f32(interval * 2u) < tolerance * texel_size {
        interval *= 2u;
    }
    return interval;
}

/// Whether the world page `page` of a level has its turn in frame `frame`, one of `interval` (a power of two).
/// The pages of a block of 4 x 4 have it together, as a caster mostly covers several; the blocks around it
/// and the other levels in other frames, so that every frame renders about as many pages.
fn redraw_turn(page: vec2<i32>, level_index: u32, frame: u32, interval: u32) -> bool {
    let block = bitcast<vec2<u32>>(page >> vec2(2u));
    return ((block.x + 2u * block.y + level_index + frame) & (interval - 1u)) == 0u;
}

/// The stored depth of light-space z at a level: 0.5 at the anchor, larger nearer the light.
fn level_depth(depth_anchor: f32, depth_half_range: f32, light_z: f32) -> f32 {
    return clamp(0.5 + 0.5 * (light_z - depth_anchor) / depth_half_range, 0.0, 1.0);
}

/// Words of one level's render mask: every mip from `pages_per_side`² down to 1.
fn mask_level_size(pages_per_side: u32) -> u32 {
    return mask_mip_offset(pages_per_side, firstTrailingBit(pages_per_side) + 1u);
}

/// Offset of mip `mip` within a level's render mask.
fn mask_mip_offset(pages_per_side: u32, mip: u32) -> u32 {
    var offset = 0u;
    for (var m = 0u; m < mip; m += 1u) {
        let size = pages_per_side >> m;
        offset += size * size;
    }
    return offset;
}
