//! The fragment side of the standard-mesh raster of virtual shadow maps: a prepass pipeline with
//! `VIRTUAL_SHADOW_MAP_PASS` renders one clipmap level (group 1 below) and calls `write_depth` in its
//! fragment shader, after the material's own discards.
//!
//! The level view's clip space is the level's (`VirtualShadowLevel::clip_from_world`) with y negated,
//! so that triangles keep the winding of Bevy's cascades: framebuffer row 0 is the level's last texel
//! row.

import package::virtual_shadows::types::{
    PAGE_SIZE, ENTRY_PHYS_MASK, ENTRY_RENDER, VirtualShadowUniform, page_slot, entry_index,
    pool_page_origin,
};

@group(1) @binding(0) var<uniform> vsm: VirtualShadowUniform;
@group(1) @binding(1) var<storage, read> page_table: array<u32>;
@group(1) @binding(2) var pool: texture_storage_2d<r32uint, atomic>;
/// The clipmap level the view renders, in `x`.
@group(1) @binding(3) var<uniform> level_index: vec4<u32>;

/// Writes the depth of `world_position` at the fragment `frag_coord` (`@builtin(position)`) into the
/// level's page, where the page is rendered this frame; the nearest caster wins (`textureAtomicMax`
/// of the depth's bits, larger nearer the light).
fn write_depth(frag_coord: vec4<f32>, world_position: vec3<f32>) {
    let level = level_index.x;
    let size = vsm.virtual_size;
    let texel = vec2(u32(frag_coord.x), size - 1u - min(u32(frag_coord.y), size - 1u));
    let n = vsm.pages_per_side;
    let page = vsm.levels[level].origin_page + vec2<i32>(texel / PAGE_SIZE);
    let entry = page_table[entry_index(level, page_slot(page, n), n)];
    if (entry & ENTRY_RENDER) == 0u {
        return;
    }
    let physical = pool_page_origin(entry & ENTRY_PHYS_MASK, vsm.pool_columns) + texel % PAGE_SIZE;
    let depth = (vsm.levels[level].clip_from_world * vec4(world_position, 1.0)).z;
    textureAtomicMax(pool, physical, bitcast<u32>(clamp(depth, 0.0, 1.0)));
}
