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

@group(0) @binding(6) var nearest: sampler;

// The neighbours are the eight around the pixel and four at two pixels. They lie in four blocks of 2 x 2
// texels around it like a pinwheel, so four gathers read them: `a` left, `b` above, `c` right, `e` below. One
// texel of each block is no neighbour (weight 0). Loops over an array of taps are several times slower on
// Apple GPUs. A gather returns the texels (0, 1), (1, 1), (1, 0), (0, 0) of its block.
const A_X: vec4<i32> = vec4(-2, -1, -1, -2);
const A_Y: vec4<i32> = vec4(0, 0, -1, -1);
const B_X: vec4<i32> = vec4(0, 1, 1, 0);
const B_Y: vec4<i32> = vec4(-1, -1, -2, -2);
const C_X: vec4<i32> = vec4(1, 2, 2, 1);
const C_Y: vec4<i32> = vec4(1, 1, 0, 0);
const E_X: vec4<i32> = vec4(-1, 0, 0, -1);
const E_Y: vec4<i32> = vec4(2, 2, 1, 1);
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

/// The neighbours of one block, weighted: their sum and that of their weights.
struct Block {
    sum: f32,
    weight: f32,
}

/// The pixel that is filtered, and its surface.
struct Center {
    pixel: vec2<i32>,
    depth: f32,
    /// The slope of the depth per pixel.
    slope: vec2<f32>,
    normal: vec3<f32>,
}

/// Which texels of a block lie in the viewport `low` to `high` (inclusive).
fn inside(pixel: vec2<i32>, x: vec4<i32>, y: vec4<i32>, low: vec2<i32>, high: vec2<i32>) -> vec4<bool> {
    let px = pixel.x + x;
    let py = pixel.y + y;
    return (px >= vec4(low.x)) & (px <= vec4(high.x)) & (py >= vec4(low.y)) & (py <= vec4(high.y));
}

/// Sums the neighbours of a block at offsets `x`, `y` that lie on the center's surface and face the sun.
/// `near` holds the Gaussian weights, 0 for a texel that is no neighbour or outside the viewport.
fn sum_block(center: Center, x: vec4<i32>, y: vec4<i32>, near: vec4<f32>, values: vec4<f32>, depths: vec4<f32>) -> Block {
    // Depth is affine in screen space over a plane.
    let plane = center.depth + center.slope.x * vec4<f32>(x) + center.slope.y * vec4<f32>(y);
    let on_plane = abs(depths - plane) <= vec4(DEPTH_TOLERANCE * center.depth);
    let n0 = normal_at(center.pixel + vec2(x.x, y.x));
    let n1 = normal_at(center.pixel + vec2(x.y, y.y));
    let n2 = normal_at(center.pixel + vec2(x.z, y.z));
    let n3 = normal_at(center.pixel + vec2(x.w, y.w));
    let to_light = virtual_shadow.direction_to_light;
    let sun = vec4(dot(n0, to_light), dot(n1, to_light), dot(n2, to_light), dot(n3, to_light));
    let same = vec4(dot(n0, center.normal), dot(n1, center.normal), dot(n2, center.normal), dot(n3, center.normal));
    let same2 = max(same, vec4(0.0)) * max(same, vec4(0.0));
    let same4 = same2 * same2;
    let weights = select(vec4(0.0), near * same4 * same4, on_plane & (sun > vec4(0.0)));
    return Block(dot(weights, values), dot(weights, vec4(1.0)));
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
    // The corner that the four texels of each block share.
    let texel = 1.0 / vec2<f32>(textureDimensions(traced));
    let at_a = (vec2<f32>(pixel) + vec2(-1.0, 0.0)) * texel;
    let at_b = (vec2<f32>(pixel) + vec2(1.0, -1.0)) * texel;
    let at_c = (vec2<f32>(pixel) + vec2(2.0, 1.0)) * texel;
    let at_e = (vec2<f32>(pixel) + vec2(0.0, 2.0)) * texel;
    let a = textureGather(0, traced, nearest, at_a);
    let b = textureGather(0, traced, nearest, at_b);
    let c = textureGather(0, traced, nearest, at_c);
    let e = textureGather(0, traced, nearest, at_e);
    let agrees = all(a == vec4(center)) && all(b == vec4(center)) && all(c == vec4(center)) && all(e == vec4(center));
    let d = textureLoad(depth, pixel, 0);
    if agrees || d <= 0.0 {
        textureStore(mask, pixel, vec4(center));
        return;
    }
    let normal = normal_at(pixel);
    // A surface facing away from the sun is 0 whatever casts a shadow there.
    if dot(normal, virtual_shadow.direction_to_light) <= 0.0 {
        textureStore(mask, pixel, vec4(center));
        return;
    }
    let in_a = inside(pixel, A_X, A_Y, low, high);
    let in_b = inside(pixel, B_X, B_Y, low, high);
    let in_c = inside(pixel, C_X, C_Y, low, high);
    let in_e = inside(pixel, E_X, E_Y, low, high);
    // Beyond the viewport lies no surface: the pixel's own depth stands in.
    let depth_a = select(vec4(d), textureGather(depth, nearest, at_a), in_a);
    let depth_b = select(vec4(d), textureGather(depth, nearest, at_b), in_b);
    let depth_c = select(vec4(d), textureGather(depth, nearest, at_c), in_c);
    let depth_e = select(vec4(d), textureGather(depth, nearest, at_e), in_e);
    let slope = vec2(flatter(depth_a.y, d, depth_c.w), flatter(depth_b.x, d, depth_e.z));
    // exp2(-0.5 * distance^2) at one pixel, over the corner and at two pixels.
    let g1 = 0.70710678;
    let g2 = 0.5;
    let g4 = 0.25;
    let surface = Center(pixel, d, slope, normal);
    let sum_a = sum_block(surface, A_X, A_Y, select(vec4(0.0), vec4(g4, g1, g2, 0.0), in_a), a, depth_a);
    let sum_b = sum_block(surface, B_X, B_Y, select(vec4(0.0), vec4(g1, g2, 0.0, g4), in_b), b, depth_b);
    let sum_c = sum_block(surface, C_X, C_Y, select(vec4(0.0), vec4(g2, 0.0, g4, g1), in_c), c, depth_c);
    let sum_e = sum_block(surface, E_X, E_Y, select(vec4(0.0), vec4(0.0, g4, g1, g2), in_e), e, depth_e);
    let sum = center + sum_a.sum + sum_b.sum + sum_c.sum + sum_e.sum;
    let weight = 1.0 + sum_a.weight + sum_b.weight + sum_c.weight + sum_e.weight;
    textureStore(mask, pixel, vec4(sum / weight));
}
