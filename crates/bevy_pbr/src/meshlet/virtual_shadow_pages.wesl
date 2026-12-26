//! The page lookup and depth write of the meshlet rasters of a virtual shadow map, opaque
//! (`virtual_shadow_raster.wesl`, these bindings in group 1) and masked (the raster bins' rasters with
//! `MESHLET_VIRTUAL_SHADOW_RASTER`, whose group 1 is the material: group 2). Every texel looks up its
//! page and is written with `textureAtomicMax` only where the page's static casters are rendered this
//! frame; those of a dynamic caster wherever the page is, but never into its static layer.

import package::meshlet::bindings::{meshlet_visibility_buffer, meshlet_instance_uniforms};
import package::render::mesh_types::{Mesh, MESH_FLAGS_MESHLET_SWAYS_BIT, MESH_FLAGS_VSM_DYNAMIC_BIT};
import package::virtual_shadows::types::{
    PAGE_SIZE, ENTRY_PHYS_MASK, ENTRY_RENDER, ENTRY_STATIC_RENDER, ENTRY_STATIC_VALID, VirtualShadowUniform,
    page_slot, entry_index, pool_page_origin, FLAG_COUNT_FRAGMENTS, FLAG_STATIC_SEPARATION,
};
import bevy_render::maths::affine3_to_square;

/// A cluster of the virtual shadow map's chain carries its clipmap level in the top bits of
/// `instance_id` (`virtual_shadow_cull.wesl`).
const LEVEL_SHIFT: u32 = 28u;
const INSTANCE_MASK: u32 = 0x0FFFFFFFu;
/// Set in the level a raster hands `write_depth` for a cluster of a dynamic caster (`draw_level`).
const DYNAMIC_DRAW: u32 = 0x80000000u;

/// Where the parts of assemblies cast their shadow from that the wind has moved
/// (`MESH_FLAGS_MESHLET_SWAYS_BIT`), by slot of the GPU range, which begins at `first_instance`: static
/// casters from where they rest, for what is cached must not hold one moment of the sway, dynamic ones from
/// ever nearer to their rest as the distance grows. `expand_assemblies.wesl` writes it.
struct ShadowPoses {
    first_instance: u32,
    world_from_local: array<mat3x4<f32>>,
}

/// Whether an instance with these mesh flags is a dynamic caster of a map with these flags: drawn into
/// every page that renders, each frame, instead of cached.
fn is_dynamic_caster(mesh_flags: u32, map_flags: u32) -> bool {
    return (mesh_flags & MESH_FLAGS_VSM_DYNAMIC_BIT) != 0u && (map_flags & FLAG_STATIC_SEPARATION) != 0u;
}

/// Whether the instance has a pose of its own in the shadow (`ShadowPoses`).
fn has_shadow_pose(mesh_flags: u32) -> bool {
    return (mesh_flags & MESH_FLAGS_MESHLET_SWAYS_BIT) != 0u;
}

// `raster_rects`: the pages each hardware-rasterized cluster covers (`pack_rect` in `virtual_shadow_cull.wesl`),
// by its place from the right end of the cluster list.
// `raster_stats`: the virtual shadow map's raster counters. With `FLAG_COUNT_FRAGMENTS`, words 10 and 11
// count the hardware rasters' fragments that wrote a page and those whose page was not to be rendered.
@if(!MESHLET_MASKED_RASTER) {
@group(1) @binding(0) var<uniform> vsm: VirtualShadowUniform;
@group(1) @binding(1) var<storage, read> page_table: array<u32>;
@group(1) @binding(2) var<storage, read> raster_rects: array<vec2<u32>>;
@group(1) @binding(3) var<storage, read_write> raster_stats: array<atomic<u32>, 12>;
@group(1) @binding(4) var<storage, read> shadow_poses: ShadowPoses;
}
@if(MESHLET_MASKED_RASTER) {
@group(2) @binding(0) var<uniform> vsm: VirtualShadowUniform;
@group(2) @binding(1) var<storage, read> page_table: array<u32>;
@group(2) @binding(2) var<storage, read> raster_rects: array<vec2<u32>>;
@group(2) @binding(3) var<storage, read_write> raster_stats: array<atomic<u32>, 12>;
@group(2) @binding(4) var<storage, read> shadow_poses: ShadowPoses;
}

/// Where the map draws an instance.
fn caster_world_from_local(instance_id: u32) -> mat4x4<f32> {
    if has_shadow_pose(meshlet_instance_uniforms[instance_id].flags) {
        return affine3_to_square(shadow_poses.world_from_local[instance_id - shadow_poses.first_instance]);
    }
    return affine3_to_square(meshlet_instance_uniforms[instance_id].world_from_local);
}

/// The clipmap level a cluster of the instance is drawn into, as `write_depth` takes it.
fn draw_level(level: u32, instance_id: u32) -> u32 {
    let dynamic = is_dynamic_caster(meshlet_instance_uniforms[instance_id].flags, vsm.flags);
    return level | select(0u, DYNAMIC_DRAW, dynamic);
}

/// Distances of the level's clip position `clip` inside the pages the hardware-rasterized cluster
/// `hw_index` (its place from the right end of the cluster list) has to cover, in texels (negative
/// outside); unclipped past `raster_rects`.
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

/// The physical texel (combined layer) of virtual texel `texel` in `xy`, and whether the draw goes into
/// its page's static layer too in `z` (1 or 0); `x` is `u32::MAX` when the page is not rendered for it.
fn physical_texel(drawn_level: u32, texel: vec2<u32>) -> vec3<u32> {
    let dynamic = (drawn_level & DYNAMIC_DRAW) != 0u;
    let level = drawn_level & ~DYNAMIC_DRAW;
    let n = vsm.pages_per_side;
    let page = vsm.levels[level].origin_page + vec2<i32>(texel / PAGE_SIZE);
    let entry = page_table[entry_index(level, page_slot(page, n), n)];
    if (entry & select(ENTRY_STATIC_RENDER, ENTRY_RENDER, dynamic)) == 0u {
        return vec3(0xFFFFFFFFu);
    }
    return vec3(
        pool_page_origin(entry & ENTRY_PHYS_MASK, vsm.pool_columns) + texel % PAGE_SIZE,
        select(0u, 1u, !dynamic && (entry & ENTRY_STATIC_VALID) != 0u),
    );
}

/// Whether the texel's page was rendered (and written). `level` as `draw_level` returns it.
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
