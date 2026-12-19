//! Sampling a directional light's virtual shadow map: in the lighting passes (the mesh view bindings),
//! and in the screen-space projection (`projection.wesl`, `VIRTUAL_SHADOW_PROJECTION`, the same names
//! from `projection_bindings.wesl`). With `VIRTUAL_SHADOW_MASK`, opaque lighting reads the projected
//! mask (`virtual_shadow_mask`) and its other lookups (fog, diffuse transmission) use the hard filter:
//! the trace stays out of the lighting shader.

@if(VIRTUAL_SHADOW_PROJECTION)
import package::virtual_shadows::projection_bindings as view_bindings;
@else
import package::render::mesh_view_bindings as view_bindings;
import package::virtual_shadows::types::{
    PAGE_SIZE, ENTRY_PHYS_MASK, ENTRY_MAPPED, ENTRY_RENDER, ENTRY_DYNAMIC, VirtualShadowLevel, level_for_distance,
    page_slot, entry_index, pool_page_origin, level_depth,
};
import package::render::utils::interleaved_gradient_noise;
import bevy_render::color_operations::hsv_to_rgb;
import bevy_render::maths::PI_2;

/// The page-table entry of virtual texel `texel` of level `level_index`, 0 when outside the region.
fn texel_entry(level_index: u32, level: VirtualShadowLevel, texel: vec2<i32>) -> u32 {
    let n = view_bindings::virtual_shadow.pages_per_side;
    let size = i32(view_bindings::virtual_shadow.virtual_size);
    if any(texel < vec2(0)) || any(texel >= vec2(size)) { return 0u; }
    let page = level.origin_page + texel / i32(PAGE_SIZE);
    return view_bindings::virtual_shadow_page_table[entry_index(level_index, page_slot(page, n), n)];
}

/// The stored depth at virtual texel `texel`, from its page-table entry; -1 when unmapped.
fn texel_depth(entry: u32, texel: vec2<i32>) -> f32 {
    if (entry & ENTRY_MAPPED) == 0u { return -1.0; }
    let in_page = vec2<u32>(texel % i32(PAGE_SIZE));
    let pool_texel = pool_page_origin(entry & ENTRY_PHYS_MASK, view_bindings::virtual_shadow.pool_columns) + in_page;
    return bitcast<f32>(textureLoad(view_bindings::virtual_shadow_pool, pool_texel, 0).r);
}

/// Hard shadow from one level: bilinear 2 x 2 comparison at virtual texel position `position`
/// (fractional). -1 when the receiver's own page is not mapped, so the caller reads a coarser level.
fn sample_level_hard(level_index: u32, level: VirtualShadowLevel, position: vec2<f32>, receiver: f32) -> f32 {
    let center = texel_entry(level_index, level, vec2<i32>(floor(position)));
    if (center & ENTRY_MAPPED) == 0u { return -1.0; }
    let t = position - 0.5;
    let base = vec2<i32>(floor(t));
    let f = fract(t);
    var lit = vec4(1.0);
    for (var i = 0u; i < 4u; i += 1u) {
        let texel = base + vec2(i32(i & 1u), i32(i >> 1u));
        var stored = texel_depth(texel_entry(level_index, level, texel), texel);
        if stored < 0.0 {
            // A neighbour page without memory: use the receiver's own texel.
            let own = vec2<i32>(floor(position));
            stored = texel_depth(center, own);
        }
        lit[i] = select(0.0, 1.0, receiver >= stored);
    }
    return mix(mix(lit.x, lit.y, f.x), mix(lit.z, lit.w, f.x), f.y);
}

/// Whether the shadow map holds an occluder above light-space position `p` (nearer the light than
/// `p.z`), read from the finest level at or above `level_index` whose page there is mapped. `true`
/// when no level has the page (unknown: lit).
fn occluded_at(level_index: u32, p: vec3<f32>) -> bool {
    let vsm = &view_bindings::virtual_shadow;
    for (var i = level_index; i < (*vsm).level_count; i += 1u) {
        let level = (*vsm).levels[i];
        let texel = vec2<i32>(floor((p.xy - level.origin) / level.texel_size));
        let entry = texel_entry(i, level, texel);
        if (entry & ENTRY_MAPPED) == 0u { continue; }
        return texel_depth(entry, texel) > level_depth(level.depth_anchor, level.depth_half_range, p.z);
    }
    return false;
}

/// Shadow map ray tracing (Unreal's SMRT) from light-space receiver position `receiver`, read at
/// `level_index` and coarser: `rays` rays towards random points of the light's disk, each probing the
/// depth heightfield at `samples` heights up to the ray length, denser near the receiver (contact
/// hardening). A probe whose xy moved off the receiver's texels reads the level whose texels match
/// its offset. Noise per pixel and frame; the temporal anti-aliasing resolves it.
fn ray_traced_visibility(
    level_index: u32,
    receiver: vec3<f32>,
    light_normal: vec3<f32>,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let vsm = &view_bindings::virtual_shadow;
    let rays = (*vsm).filter_rays;
    let samples = max((*vsm).filter_samples, 1u);
    let tan_radius = (*vsm).tan_source_radius;
    let base_texel = (*vsm).levels[level_index].texel_size;
    // Start above the receiver's own texel slope.
    let start = 2.0 * base_texel;
    let noise = interleaved_gradient_noise(frag_coord_xy, (*vsm).frame);
    // How fast the receiver's surface rises towards the light per unit of light-space xy, capped for
    // surfaces nearly parallel to the light: a probe off the receiver's xy is lowered by it. The
    // receiver's own texel is covered by the normal offset, as in the hard filter (a slope bias per
    // texel would swallow short occluders such as grass under a low sun).
    let slope = min(length(light_normal.xy) / max(abs(light_normal.z), 1e-3), 8.0);
    var lit = 0u;
    for (var r = 0u; r < rays; r += 1u) {
        // A point of the disk (golden-ratio sequence, rotated per pixel and frame).
        let u = fract(noise + f32(r) * 0.618034);
        let angle = PI_2 * fract(noise * 7.0 + f32(r) * 0.754878);
        let offset = sqrt(u) * tan_radius * vec2(cos(angle), sin(angle));
        var hit = false;
        // The ray's height at the previous probe: a probe's occluder counts when it rises above the
        // ray anywhere between the two probes (conservative, so a short occluder next to the
        // receiver is never stepped over).
        var below = start;
        for (var k = 0u; k < samples && !hit; k += 1u) {
            let t = (f32(k) + fract(noise * 13.0 + f32(r) * 0.5698)) / f32(samples);
            let height = start + t * t * (*vsm).ray_length;
            let reach = height * length(offset);
            // The finest level whose texel covers an eighth of the probe's offset.
            var level = level_index;
            while level + 1u < (*vsm).level_count && (*vsm).levels[level].texel_size * 8.0 < reach {
                level += 1u;
            }
            // The surface under the probe may rise by the slope over the probe's offset.
            let probe = receiver + vec3(offset * height, below - slope * reach);
            hit = occluded_at(level, probe);
            below = height;
        }
        lit += select(1u, 0u, hit);
        // Adaptive ray count (Unreal's): when the first two rays agree, the pixel is taken to be
        // fully lit or fully shadowed; only penumbra pixels trace every ray. The temporal
        // anti-aliasing hides the rare penumbra pixel this misses.
        if r == 1u && rays > 2u && (lit == 0u || lit == 2u) {
            return f32(lit) * 0.5;
        }
    }
    return f32(lit) / f32(max(rays, 1u));
}

/// The visibility of the light at a world position, 0 (shadowed) to 1 (lit), from the view's virtual
/// shadow map. Biases are those of the light, scaled to the texel size of the level read.
fn fetch_virtual_shadow(
    frag_position: vec4<f32>,
    surface_normal: vec3<f32>,
    shadow_normal_bias: f32,
    shadow_depth_bias: f32,
    direction_to_light: vec3<f32>,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let vsm = &view_bindings::virtual_shadow;
    let light = ((*vsm).light_from_world * vec4(frag_position.xyz, 1.0)).xyz;
    let first = level_for_distance(
        length(light - (*vsm).camera_light),
        (*vsm).first_level,
        (*vsm).lod_bias,
        (*vsm).pages_per_side,
        (*vsm).level_count,
        (*vsm).pixel_footprint,
        (*vsm).virtual_size,
    );
    if first < 0 { return 1.0; }
    for (var i = u32(first); i < (*vsm).level_count; i += 1u) {
        let level = (*vsm).levels[i];
        let offset = shadow_normal_bias * level.texel_size * surface_normal
            + shadow_depth_bias * direction_to_light;
        let p = ((*vsm).light_from_world * vec4(frag_position.xyz + offset, 1.0)).xyz;
        let position = (p.xy - level.origin) / level.texel_size;
        // A penumbra narrower than the level's texels needs no rays (far receivers read coarse levels).
        @if(!VIRTUAL_SHADOW_MASK)
        if (*vsm).filter_rays > 0u
                && (*vsm).tan_source_radius * (*vsm).ray_length >= 2.0 * level.texel_size {
            // The receiver's own page decides the level; the rays fall back per probe.
            if (texel_entry(i, level, vec2<i32>(floor(position))) & ENTRY_MAPPED) == 0u { continue; }
            let light_normal = ((*vsm).light_from_world * vec4(surface_normal, 0.0)).xyz;
            return ray_traced_visibility(i, p, light_normal, frag_coord_xy);
        }
        let receiver = level_depth(level.depth_anchor, level.depth_half_range, p.z);
        let visibility = sample_level_hard(i, level, position, receiver);
        if visibility >= 0.0 {
            return visibility;
        }
    }
    return 1.0;
}

/// The visibility of the light at the fragment `frag_coord_xy` (`@builtin(position).xy`) of an opaque
/// surface, from the screen-space mask the projection traced (`projection.wesl`).
@if(VIRTUAL_SHADOW_MASK)
fn virtual_shadow_mask(frag_coord_xy: vec2<f32>) -> f32 {
    return textureLoad(view_bindings::virtual_shadow_mask, vec2<i32>(frag_coord_xy), 0).r;
}

/// Whether the fragment `frag_coord` (`@builtin(position)`) is the surface the projection traced, the
/// one in the depth prepass. The meshlet material and deferred lighting passes shade exactly those; a
/// forward fragment is when its depth is the prepass depth (a transmissive surface is not).
@if(VIRTUAL_SHADOW_MASK)
fn virtual_shadow_mask_covers(frag_coord: vec4<f32>) -> bool {
@if(MESHLET_MESH_MATERIAL_PASS || DEFERRED_LIGHTING_PIPELINE) {
    return true;
} @elif(DEPTH_PREPASS && !MULTISAMPLED) {
    let prepass = textureLoad(view_bindings::depth_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    return abs(prepass - frag_coord.z) <= 1e-5 * max(prepass, frag_coord.z);
} @else {
    return false;
}
}

/// Debug colouring (`VirtualShadowMap` debug view): 1 clipmap level, 2 physical page, 3 cached (green)
/// or rendered this frame (red), 4 depth test at the receiver's texel (green lit, red shadowed, blue
/// a cleared texel that no caster wrote), 5 pages a dynamic caster overlapped last frame (red, rendered
/// every frame they are requested) or not (green). Magenta: no level holds a mapped page for the receiver;
/// yellow: beyond the last level. `light_color` scales the colours to the scene's exposure.
fn virtual_shadow_debug(output_color: vec3<f32>, light_color: vec3<f32>, frag_position: vec4<f32>) -> vec3<f32> {
    let vsm = &view_bindings::virtual_shadow;
    let mode = (*vsm).debug_view;
    if mode == 0u { return output_color; }
    let scale = 0.5 * dot(light_color, vec3(0.2126, 0.7152, 0.0722));
    let light = ((*vsm).light_from_world * vec4(frag_position.xyz, 1.0)).xyz;
    let first = level_for_distance(
        length(light - (*vsm).camera_light),
        (*vsm).first_level,
        (*vsm).lod_bias,
        (*vsm).pages_per_side,
        (*vsm).level_count,
        (*vsm).pixel_footprint,
        (*vsm).virtual_size,
    );
    var color = vec3(1.0, 1.0, 0.0);
    if first >= 0 {
        color = vec3(1.0, 0.0, 1.0);
        for (var i = u32(first); i < (*vsm).level_count; i += 1u) {
            let level = (*vsm).levels[i];
            let texel = vec2<i32>(floor((light.xy - level.origin) / level.texel_size));
            let entry = texel_entry(i, level, texel);
            if (entry & ENTRY_MAPPED) == 0u { continue; }
            if mode == 1u {
                // The level read; darker when a coarser level than the first stands in.
                let value = select(0.4, 1.0, i == u32(first));
                color = hsv_to_rgb(vec3(f32(i) / 7.0 * PI_2, 1.0, value));
            } else if mode == 2u {
                let p = entry & ENTRY_PHYS_MASK;
                color = hsv_to_rgb(vec3(f32((p * 2654435761u) >> 8u) / 16777216.0 * PI_2, 0.8, 1.0));
            } else if mode == 3u {
                color = select(vec3(0.1, 0.9, 0.1), vec3(1.0, 0.1, 0.1), (entry & ENTRY_RENDER) != 0u);
            } else if mode == 5u {
                color = select(vec3(0.1, 0.9, 0.1), vec3(1.0, 0.1, 0.1), (entry & ENTRY_DYNAMIC) != 0u);
            } else {
                let stored = texel_depth(entry, texel);
                let receiver = level_depth(level.depth_anchor, level.depth_half_range, light.z);
                if stored <= 0.0 {
                    color = vec3(0.1, 0.2, 1.0);
                } else {
                    color = select(vec3(1.0, 0.1, 0.1), vec3(0.1, 0.9, 0.1), receiver >= stored - 1e-5);
                }
            }
            break;
        }
    }
    return mix(output_color, color * scale, 0.7);
}
