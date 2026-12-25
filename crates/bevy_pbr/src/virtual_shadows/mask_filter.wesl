//! Smooths the traced mask of `projection.wesl`: each pixel's few rays leave a grain in the penumbra that the
//! temporal anti-aliasing alone does not resolve. A small Gaussian over the neighbours on the same surface
//! (depth and normal) that face the sun. Where the neighbourhood agrees, lit or shadowed, nothing is filtered.

import package::virtual_shadows::projection_bindings::virtual_shadow;
import bevy_render::view::View;

@group(0) @binding(1) var<uniform> view: View;
@group(0) @binding(2) var depth: texture_depth_2d;
@group(0) @binding(3) var normals: texture_2d<f32>;
@group(0) @binding(4) var traced: texture_2d<f32>;
@if(MASK_R8)
@group(0) @binding(5) var mask: texture_storage_2d<r8unorm, write>;
@if(!MASK_R8)
@group(0) @binding(5) var mask: texture_storage_2d<rgba8unorm, write>;

/// The neighbours: the eight around the pixel, then four at two pixels.
const TAPS: u32 = 12u;
const OFFSETS: array<vec2<i32>, 12> = array(
    vec2(-1, 0), vec2(1, 0), vec2(0, -1), vec2(0, 1),
    vec2(-1, -1), vec2(1, -1), vec2(-1, 1), vec2(1, 1),
    vec2(-2, 0), vec2(2, 0), vec2(0, -2), vec2(0, 2),
);
/// How far a neighbour's depth may lie off the pixel's plane, relative to its depth.
const DEPTH_TOLERANCE: f32 = 0.004;

fn normal_at(pixel: vec2<i32>) -> vec3<f32> {
    return normalize(textureLoad(normals, pixel, 0).xyz * 2.0 - 1.0);
}

/// The slope of the depth along an axis from the neighbours on both sides: the flatter one, which stays on
/// the pixel's surface at its silhouette.
fn flatter(before: f32, at: f32, after: f32) -> f32 {
    let a = at - before;
    let b = after - at;
    return select(b, a, abs(a) < abs(b));
}

@compute
@workgroup_size(8, 8, 1)
fn filter_mask(@builtin(global_invocation_id) id: vec3<u32>) {
    let viewport = view.main_pass_viewport;
    if any(vec2<f32>(id.xy) >= viewport.zw) { return; }
    let low = vec2<i32>(viewport.xy);
    let high = low + vec2<i32>(viewport.zw) - 1;
    let pixel = low + vec2<i32>(id.xy);
    let center = textureLoad(traced, pixel, 0).r;
    // A copy in a variable: a constant array takes no index known only at run time on every backend.
    var offsets = OFFSETS;
    var values: array<f32, 12>;
    var differs = false;
    for (var i = 0u; i < TAPS; i += 1u) {
        values[i] = textureLoad(traced, clamp(pixel + offsets[i], low, high), 0).r;
        differs = differs || values[i] != center;
    }
    let d = textureLoad(depth, pixel, 0);
    if !differs || d <= 0.0 {
        textureStore(mask, pixel, vec4(center));
        return;
    }
    let normal = normal_at(pixel);
    let to_light = virtual_shadow.direction_to_light;
    // A surface facing away from the sun is 0 whatever casts a shadow there.
    if dot(normal, to_light) <= 0.0 {
        textureStore(mask, pixel, vec4(center));
        return;
    }
    // Depth is affine in screen space over a plane.
    let slope = vec2(
        flatter(
            textureLoad(depth, clamp(pixel + OFFSETS[0], low, high), 0), d,
            textureLoad(depth, clamp(pixel + OFFSETS[1], low, high), 0),
        ),
        flatter(
            textureLoad(depth, clamp(pixel + OFFSETS[2], low, high), 0), d,
            textureLoad(depth, clamp(pixel + OFFSETS[3], low, high), 0),
        ),
    );
    var sum = center;
    var weights = 1.0;
    for (var i = 0u; i < TAPS; i += 1u) {
        let at = clamp(pixel + offsets[i], low, high);
        let away = vec2<f32>(at - pixel);
        let off_plane = abs(textureLoad(depth, at, 0) - d - dot(slope, away));
        if off_plane > DEPTH_TOLERANCE * d { continue; }
        let n = normal_at(at);
        if dot(n, to_light) <= 0.0 { continue; }
        let weight = exp2(-0.5 * dot(away, away)) * pow(max(dot(n, normal), 0.0), 8.0);
        sum += weight * values[i];
        weights += weight;
    }
    textureStore(mask, pixel, vec4(sum / weights));
}
