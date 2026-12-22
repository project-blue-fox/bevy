//! The page lookup and depth write of the meshlet rasters of a virtual shadow map, opaque
//! (`virtual_shadow_raster.wesl`, these bindings in group 1) and masked (the raster bins' rasters with
//! `MESHLET_VIRTUAL_SHADOW_RASTER`, whose group 1 is the material: group 2). Every texel looks up its
//! page and is written with `textureAtomicMax` only where the page's static casters are rendered this
//! frame.

import package::meshlet::bindings::meshlet_visibility_buffer;
import package::virtual_shadows::types::{
    PAGE_SIZE, ENTRY_PHYS_MASK, ENTRY_STATIC_RENDER, ENTRY_STATIC_VALID, VirtualShadowUniform,
    page_slot, entry_index, pool_page_origin, FLAG_COUNT_FRAGMENTS,
};

/// A cluster of the virtual shadow map's chain carries its clipmap level in the top bits of
/// `instance_id` (`virtual_shadow_cull.wesl`).
const LEVEL_SHIFT: u32 = 28u;
const INSTANCE_MASK: u32 = 0x0FFFFFFFu;

// `raster_stats`: the virtual shadow map's raster counters. With `FLAG_COUNT_FRAGMENTS`, words 10 and 11
// count the hardware rasters' fragments that wrote a page and those whose page was not to be rendered.
@if(!MESHLET_MASKED_RASTER) {
@group(1) @binding(0) var<uniform> vsm: VirtualShadowUniform;
@group(1) @binding(1) var<storage, read> page_table: array<u32>;
@group(1) @binding(3) var<storage, read_write> raster_stats: array<atomic<u32>, 12>;
}
@if(MESHLET_MASKED_RASTER) {
@group(2) @binding(0) var<uniform> vsm: VirtualShadowUniform;
@group(2) @binding(1) var<storage, read> page_table: array<u32>;
@group(2) @binding(3) var<storage, read_write> raster_stats: array<atomic<u32>, 12>;
}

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

/// `write_depth` for a fragment of a hardware raster at `position` (`@builtin(position)`), counted with
/// `FLAG_COUNT_FRAGMENTS`.
fn write_fragment_depth(level: u32, position: vec2<f32>, depth: f32) {
    let written = write_depth(level, vec2<u32>(position), depth);
    if (vsm.flags & FLAG_COUNT_FRAGMENTS) != 0u {
        atomicAdd(&raster_stats[select(11u, 10u, written)], 1u);
    }
}
