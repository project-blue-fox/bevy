//! The standard-mesh raster of virtual shadow maps: prepass pipelines with `VIRTUAL_SHADOW_MAP_PASS`
//! draw every clipmap level of a camera's map in one pass (group 1 below).
//!
//! The mesh preprocessing emits an instance once per level it has a page to render under, each copy
//! with its own `Mesh` slot and its level in `instance_levels` (`mesh_preprocess.wesl`,
//! `VIRTUAL_SHADOW_MAP`). On the vertex side, `mesh_functions::get_world_from_local` remembers the
//! instance's level (`select_instance`) and `view_transformations::position_world_to_clip` places the
//! vertex in that level's clip space (`clip_from_world_position`), so material vertex shaders run
//! unchanged. The level rides to the fragment shader in the clip-space depth (the depth target is a
//! dummy; the depth is written with atomics): `write_depth` reads it back from the fragment's `z`.
//!
//! Each draw also carries the rectangle of pages it has to cover (rendered pages under the instance).
//! With `VSM_CLIP_DISTANCES` (the device has clip distances), Bevy's prepass vertex shader clips the
//! draw to it (`clip_distances`): a large caster rasterizes only over the pages rendered this frame,
//! not over its whole footprint. Other vertex shaders may do the same; without it the fragment shader
//! still skips pages that are not rendered.
//!
//! A level's clip space is `VirtualShadowLevel::clip_from_world` with y negated, so that triangles
//! keep the winding of Bevy's cascades: framebuffer row 0 is the level's last texel row.

import package::virtual_shadows::types::{
    PAGE_SIZE, MAX_LEVELS, ENTRY_PHYS_MASK, ENTRY_RENDER, VirtualShadowUniform, page_slot,
    entry_index, pool_page_origin,
};

@group(1) @binding(0) var<uniform> vsm: VirtualShadowUniform;
@group(1) @binding(1) var<storage, read> page_table: array<u32>;
@group(1) @binding(2) var pool: texture_storage_2d<r32uint, atomic>;
/// The clipmap level and page rectangle of every `Mesh` slot the virtual shadow map's view draws
/// (`vsm_pack_slot` in `mesh_preprocess.wesl`).
@group(1) @binding(3) var<storage, read> instance_levels: array<vec2<u32>>;

/// The level of the instance the vertex shader draws (`select_instance`).
var<private> selected_level: u32;
/// The region-relative pages the draw covers, `min.xy`, `max.xy` inclusive (`select_instance`).
var<private> selected_pages: vec4<u32>;

/// Remembers the clipmap level and page rectangle of the drawn instance `instance_index` for
/// `clip_from_world_position` and `clip_distances`. `mesh_functions::get_world_from_local` calls it.
fn select_instance(instance_index: u32) {
    let slot = instance_levels[instance_index];
    selected_level = min(slot.x & 15u, vsm.level_count - 1u);
    selected_pages = vec4(
        (slot.x >> 4u) & 0x3fffu,
        slot.y & 0xffffu,
        slot.x >> 18u,
        slot.y >> 16u,
    );
}

/// Distances of `world_position` inside the selected draw's page rectangle, in texels (negative
/// outside): `@builtin(clip_distances)` that clip the draw to the pages it has to cover.
fn clip_distances(world_position: vec3<f32>) -> array<f32, 4> {
    let clip = vsm.levels[selected_level].clip_from_world * vec4(world_position, 1.0);
    // The level's virtual texel (row 0 at the top), as `write_depth` addresses it.
    let texel = vec2(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5) * f32(vsm.virtual_size);
    let lo = vec2<f32>(selected_pages.xy * PAGE_SIZE);
    let hi = vec2<f32>((selected_pages.zw + 1u) * PAGE_SIZE);
    return array(texel.x - lo.x, hi.x - texel.x, texel.y - lo.y, hi.y - texel.y);
}

/// The clip position of `world_position` in the selected instance's level: x and y over the level's
/// region, the level in z.
fn clip_from_world_position(world_position: vec3<f32>) -> vec4<f32> {
    let clip = vsm.levels[selected_level].clip_from_world * vec4(world_position, 1.0);
    return vec4(clip.x, -clip.y, level_depth(selected_level), 1.0);
}

/// The clip-space depth that carries `level` (constant over a triangle, inside the clip volume).
fn level_depth(level: u32) -> f32 {
    return (f32(level) + 0.5) / f32(MAX_LEVELS);
}

/// The level `level_depth` encoded, from a fragment's depth.
fn level_from_depth(depth: f32) -> u32 {
    return min(u32(depth * f32(MAX_LEVELS)), MAX_LEVELS - 1u);
}

/// Writes the depth of `world_position` at the fragment `frag_coord` (`@builtin(position)`) into the
/// page of the fragment's level, where the page is rendered this frame; the nearest caster wins
/// (`textureAtomicMax` of the depth's bits, larger nearer the light).
fn write_depth(frag_coord: vec4<f32>, world_position: vec3<f32>) {
    let level = level_from_depth(frag_coord.z);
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
