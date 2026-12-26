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
    PAGE_SIZE, ENTRY_PHYS_MASK, ENTRY_MAPPED, ENTRY_RENDER, ENTRY_DYNAMIC, level_for_distance, pool_page_origin,
    level_depth,
};
import package::render::utils::interleaved_gradient_noise;
import bevy_render::color_operations::hsv_to_rgb;
import bevy_render::maths::PI_2;

// These functions run up to some dozens of times per pixel. They read single fields of a level through the
// uniform: a level copied into a variable (with its matrix), or handed on as one, makes them several times
// slower on Apple GPUs.

/// The texel of level `level_index` at light-space position `xy`, counted from the light-space origin.
fn texel_at(level_index: u32, xy: vec2<f32>) -> vec2<i32> {
    return vec2<i32>(floor(xy / view_bindings::virtual_shadow.levels[level_index].texel_size));
}

/// The page-table entry over texel `texel` (`texel_at`) of level `level_index`, 0 when outside its region.
fn texel_entry(level_index: u32, texel: vec2<i32>) -> u32 {
    let vsm = &view_bindings::virtual_shadow;
    let n = (*vsm).pages_per_side;
    let page = texel >> vec2(firstTrailingBit(PAGE_SIZE));
    // A page before the region wraps to a large number.
    let in_region = vec2<u32>(page - (*vsm).levels[level_index].origin_page);
    if in_region.x >= n || in_region.y >= n { return 0u; }
    // `page_slot` and `entry_index`, for a power of two.
    let slot = vec2<u32>(page) & vec2(n - 1u);
    return view_bindings::virtual_shadow_page_table[(level_index * n + slot.y) * n + slot.x];
}

/// The stored depth at texel `texel`, from its page-table entry; -1 when unmapped.
fn texel_depth(entry: u32, texel: vec2<i32>) -> f32 {
    if (entry & ENTRY_MAPPED) == 0u { return -1.0; }
    let in_page = vec2<u32>(texel) & vec2(PAGE_SIZE - 1u);
    let pool_texel = pool_page_origin(entry & ENTRY_PHYS_MASK, view_bindings::virtual_shadow.pool_columns) + in_page;
    return bitcast<f32>(textureLoad(view_bindings::virtual_shadow_pool, pool_texel, 0).r);
}

/// One comparison of the hard filter at texel `texel`: 1 lit, 0 shadowed. `center` is the page-table entry
/// of the receiver's own texel `own`.
fn tap_lit(level_index: u32, center: u32, own: vec2<i32>, texel: vec2<i32>, receiver: f32) -> f32 {
    var stored = texel_depth(texel_entry(level_index, texel), texel);
    if stored < 0.0 {
        // A neighbour page without memory: use the receiver's own texel.
        stored = texel_depth(center, own);
    }
    return select(0.0, 1.0, receiver >= stored);
}

/// Hard shadow from one level: bilinear 2 x 2 comparison at light-space position `position`, whose page is
/// mapped.
fn sample_level_hard(level_index: u32, position: vec3<f32>) -> f32 {
    let level = &view_bindings::virtual_shadow.levels[level_index];
    let receiver = level_depth((*level).depth_anchor, (*level).depth_half_range, position.z);
    let own = texel_at(level_index, position.xy);
    let center = texel_entry(level_index, own);
    // From the region's corner: far from the origin a large number would swallow the fraction.
    let t = (position.xy - (*level).origin) / (*level).texel_size - 0.5;
    let base = (*level).origin_page * i32(PAGE_SIZE) + vec2<i32>(floor(t));
    let f = fract(t);
    // Written out: FXC (DX12) cannot write a vector component by a loop counter without unrolling
    // this loop and the level loop around the call, which it then refuses (X3511).
    let lit = vec4(
        tap_lit(level_index, center, own, base, receiver),
        tap_lit(level_index, center, own, base + vec2(1, 0), receiver),
        tap_lit(level_index, center, own, base + vec2(0, 1), receiver),
        tap_lit(level_index, center, own, base + vec2(1, 1), receiver),
    );
    return mix(mix(lit.x, lit.y, f.x), mix(lit.z, lit.w, f.x), f.y);
}

/// How wide the filters are at the receiver itself, in texels to each side: a border whose penumbra is
/// narrower than the shadow texels (a caster close to the receiver) would show them as steps.
const BASE_TEXELS: f32 = 2.0;

/// The light-space height of the occluder above light-space position `xy`: the stored depth of the
/// finest level at or above `level_index` whose page there is mapped, back in light space. A cleared
/// texel lies at the bottom of its level's range; no mapped level gives -inf (nothing above).
fn occluder_height(level_index: u32, xy: vec2<f32>) -> f32 {
    let vsm = &view_bindings::virtual_shadow;
    for (var i = level_index; i < (*vsm).level_count; i += 1u) {
        let texel = texel_at(i, xy);
        let entry = texel_entry(i, texel);
        if (entry & ENTRY_MAPPED) == 0u { continue; }
        let depth = texel_depth(entry, texel);
        return (*vsm).levels[i].depth_anchor + (depth - 0.5) * 2.0 * (*vsm).levels[i].depth_half_range;
    }
    return -1e30;
}

/// The finest level from `level_index` up whose texels are at least an eighth of `reach`: samples
/// far from the receiver read coarser levels (as the ray probes do).
fn level_for_reach(level_index: u32, reach: f32) -> u32 {
    let vsm = &view_bindings::virtual_shadow;
    // Every level's texels are twice as large as those of the one before.
    let ratio = reach / (8.0 * (*vsm).levels[level_index].texel_size);
    if ratio <= 1.0 { return level_index; }
    return min(level_index + u32(ceil(log2(ratio))), (*vsm).level_count - 1u);
}

/// What a ray finds at one height over the receiver.
struct RayProbe {
    /// The surface nearest the light under the ray, above the receiver.
    above: f32,
    /// How high the receiver's own surface may reach there.
    rise: f32,
}

/// The radius of the cone of rays at `height` above the receiver: the light's disk seen from there, over the
/// disk of `BASE_TEXELS` the rays leave from.
fn cone_radius(level_index: u32, height: f32) -> f32 {
    let vsm = &view_bindings::virtual_shadow;
    return BASE_TEXELS * (*vsm).levels[level_index].texel_size + (*vsm).tan_source_radius * height;
}

/// Probes the ray towards the point `direction` of the light's disk (radius 1) at `height` above the
/// receiver, in the level whose texels match the ray's offset there.
fn probe_ray(level_index: u32, receiver: vec3<f32>, slope: f32, direction: vec2<f32>, height: f32) -> RayProbe {
    let vsm = &view_bindings::virtual_shadow;
    let texel = (*vsm).levels[level_index].texel_size;
    let offset = direction * cone_radius(level_index, height);
    let reach = length(offset);
    let level = level_for_reach(level_index, reach);
    // A coarser texel holds the surface's highest point up to its own size away.
    let rise = slope * (reach + (*vsm).levels[level].texel_size - texel);
    return RayProbe(occluder_height(level, receiver.xy + offset) - receiver.z, rise);
}

/// Shadow map ray tracing (SMRT) from light-space receiver position `receiver`, read at `level_index`
/// and coarser: `rays` rays towards points of the light's disk, each probing the depth heightfield at the
/// receiver and at `samples` heights up to the ray length, denser near the receiver (contact hardening).
/// The rays leave from a disk of `BASE_TEXELS`, so that a border close to its caster is smooth too.
///
/// An occluder counts as solid down to the receiver: a ray below its top is blocked, so thin casters far
/// above keep their full shadow. A probe above an occluder's top looks again at the height of that top,
/// where the ray really passes it.
///
/// Noise per pixel and frame; the mask filter and the temporal anti-aliasing resolve it. `filter_model.rs`
/// mirrors these rules for tests.
fn ray_traced_visibility(
    level_index: u32,
    receiver: vec3<f32>,
    light_normal: vec3<f32>,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let vsm = &view_bindings::virtual_shadow;
    let rays = (*vsm).filter_rays;
    let samples = max((*vsm).filter_samples, 1u);
    let noise = interleaved_gradient_noise(frag_coord_xy, (*vsm).frame);
    // How fast the receiver's surface may rise towards the light per unit of light-space xy, capped for
    // surfaces nearly parallel to the light. The receiver's own texel is covered by the normal offset, as in
    // the hard filter (a slope bias per texel would swallow short occluders such as grass under a low sun).
    let slope = min(length(light_normal.xy) / max(abs(light_normal.z), 1e-3), 8.0);
    let covered = occluder_height(level_index, receiver.xy) > receiver.z;
    // Whether a probe met an occluder that reaches into the cone or stands close to it, even if its ray
    // passes by.
    var seen = covered;
    var lit = 0u;
    // Pairs of opposite rays, each pair in a ring of its own of equal area, the outermost first.
    let pairs = (rays + 1u) / 2u;
    var radius = 0.0;
    var direction = vec2(0.0);
    for (var r = 0u; r < rays; r += 1u) {
        if r % 2u == 0u {
            let pair = r / 2u;
            let ring = fract(noise * 7.0 + f32(pair) * 0.618034);
            radius = sqrt(1.0 - (f32(pair) + ring) / f32(pairs));
            let angle = PI_2 * (noise + 0.5 * f32(pair) / f32(pairs));
            direction = radius * vec2(cos(angle), sin(angle));
        } else {
            direction = -direction;
        }
        let shift = fract(noise * 13.0 + f32(r) * 0.5698);
        var hit = false;
        for (var k = 0u; k <= samples && !hit; k += 1u) {
            let t = (f32(k) - 1.0 + shift) / f32(samples);
            let height = select(t * t * (*vsm).ray_length, 0.0, k == 0u);
            let probe = probe_ray(level_index, receiver, slope, direction, height);
            if probe.above <= probe.rise { continue; }
            seen = seen || radius * cone_radius(level_index, height) < 2.0 * cone_radius(level_index, probe.above);
            hit = probe.above >= height;
            if !hit {
                let top = probe_ray(level_index, receiver, slope, direction, probe.above);
                hit = top.above > max(top.rise, 0.5 * probe.above);
            }
        }
        lit += select(1u, 0u, hit);
        // Two opposite rays at the rim of the disk that agree with the receiver's own texel decide the
        // pixel: only penumbra pixels, and those near a thin caster or gap, trace every ray.
        if r == 1u && rays > 2u && ((lit == 0u && covered) || (lit == 2u && !seen)) {
            return f32(lit) * 0.5;
        }
    }
    return f32(lit) / f32(max(rays, 1u));
}

/// Point `k` of `n` of a Vogel disk of radius 1, rotated by `angle`.
fn vogel_disk(k: u32, n: u32, angle: f32) -> vec2<f32> {
    let r = sqrt((f32(k) + 0.5) / f32(n));
    let a = f32(k) * 2.39996323 + angle;
    return r * vec2(cos(a), sin(a));
}

/// Stochastic percentage-closer soft shadows (SPCSS) from light-space receiver position
/// `receiver`, read at `level_index` and coarser: a blocker search over the largest penumbra (the
/// light's disk seen over the ray length) finds the occluders' mean height above the receiver; the
/// penumbra is the disk seen over that height (at least `BASE_TEXELS`); `filter_samples` depth comparisons
/// over it give the visibility. The receiver's plane rises by its slope over each offset. Noise per
/// pixel and frame; the mask filter and the temporal anti-aliasing resolve it.
fn soft_visibility(
    level_index: u32,
    receiver: vec3<f32>,
    light_normal: vec3<f32>,
    frag_coord_xy: vec2<f32>,
) -> f32 {
    let vsm = &view_bindings::virtual_shadow;
    let samples = max((*vsm).filter_samples, 1u);
    let tan_radius = (*vsm).tan_source_radius;
    let base = BASE_TEXELS * (*vsm).levels[level_index].texel_size;
    let search = max(tan_radius * (*vsm).ray_length, base);
    let slope = min(length(light_normal.xy) / max(abs(light_normal.z), 1e-3), 8.0);
    let noise = interleaved_gradient_noise(frag_coord_xy, (*vsm).frame);
    let angle = PI_2 * noise;
    // The occluders above the receiver's plane, within the largest penumbra.
    let search_samples = max(samples / 2u, 2u) + 1u;
    var blockers = 0u;
    var height = 0.0;
    for (var k = 0u; k < search_samples; k += 1u) {
        // The first sample is next to the receiver: a small occluder right above it (grass) casts a
        // small shadow that sparse samples over the whole disk would miss.
        let offset = select(
            vogel_disk(max(k, 1u) - 1u, search_samples - 1u, angle) * search,
            vogel_disk(0u, 1u, angle) * base,
            k == 0u,
        );
        let reach = length(offset);
        let above = occluder_height(level_for_reach(level_index, reach), receiver.xy + offset)
            - (receiver.z + slope * reach);
        if above > 0.0 {
            blockers += 1u;
            height += above;
        }
    }
    // Most pixels are fully lit or fully shadowed: no occluder over the largest penumbra, or one
    // under every search sample. Only the others filter.
    if blockers == 0u { return 1.0; }
    if blockers == search_samples { return 0.0; }
    let penumbra = clamp(height / f32(blockers) * tan_radius, base, search);
    // Percentage-closer filtering over the penumbra, with another rotation of the disk.
    var lit = 0u;
    let filter_angle = PI_2 * fract(noise * 7.0 + 0.5);
    for (var m = 0u; m < samples; m += 1u) {
        let offset = vogel_disk(m, samples, filter_angle) * penumbra;
        let reach = length(offset);
        let occluder = occluder_height(level_for_reach(level_index, reach), receiver.xy + offset);
        lit += select(0u, 1u, occluder <= receiver.z + slope * reach);
    }
    return f32(lit) / f32(samples);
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
    let light_normal = ((*vsm).light_from_world * vec4(surface_normal, 0.0)).xyz;
    let towards_light = ((*vsm).light_from_world * vec4(shadow_depth_bias * direction_to_light, 0.0)).xyz;
    // The finest level that holds the receiver's own page; the rays fall back per probe. The filters stay
    // outside of this loop.
    var level = u32(first);
    var receiver = light;
    for (; level < (*vsm).level_count; level += 1u) {
        receiver = light + shadow_normal_bias * (*vsm).levels[level].texel_size * light_normal + towards_light;
        if (texel_entry(level, texel_at(level, receiver.xy)) & ENTRY_MAPPED) != 0u { break; }
    }
    if level >= (*vsm).level_count { return 1.0; }
@if(!VIRTUAL_SHADOW_MASK) {
    // A penumbra narrower than the level's texels needs no rays (far receivers read coarse levels).
    if (*vsm).tan_source_radius * (*vsm).ray_length >= 2.0 * (*vsm).levels[level].texel_size {
        if (*vsm).filter_rays > 0u {
            return ray_traced_visibility(level, receiver, light_normal, frag_coord_xy);
        }
        if (*vsm).filter_samples > 0u {
            return soft_visibility(level, receiver, light_normal, frag_coord_xy);
        }
    }
}
    return sample_level_hard(level, receiver);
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
            let level = &(*vsm).levels[i];
            let texel = texel_at(i, light.xy);
            let entry = texel_entry(i, texel);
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
                let receiver = level_depth((*level).depth_anchor, (*level).depth_half_range, light.z);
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
