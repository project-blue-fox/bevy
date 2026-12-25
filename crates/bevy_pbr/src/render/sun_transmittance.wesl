// The factor of `SunTransmittance` at a place of the world: what its map lets through of one directional light.
import package::render::mesh_view_bindings as view_bindings;

// Whether directional light `light` is the one the map is for.
fn is_transmittance_light(light: u32) -> bool {
    let to_light = view_bindings::lights.directional_lights[light].direction_to_light;
    return dot(to_light, view_bindings::sun_transmittance.direction_strength.xyz) > 0.999;
}

fn transmittance_texel(at: vec2<i32>) -> f32 {
    return textureLoad(view_bindings::sun_transmittance_texture, at, 0).r;
}

// 1 leaves the light as it is. The map repeats, and is filtered here so that it needs no sampler of its own.
fn sun_transmittance(world_position: vec3<f32>) -> f32 {
    let strength = view_bindings::sun_transmittance.direction_strength.w;
    if strength <= 0.0 {
        return 1.0;
    }
    let p = vec4<f32>(world_position, 1.0);
    let uv = fract(vec2<f32>(
        dot(view_bindings::sun_transmittance.uv_u, p),
        dot(view_bindings::sun_transmittance.uv_v, p),
    ));
    let size = vec2<i32>(textureDimensions(view_bindings::sun_transmittance_texture));
    let at = uv * vec2<f32>(size) - 0.5;
    let corner = floor(at);
    let share = at - corner;
    // `at` is at least -0.5, so the corner is at least -1.
    let low = (vec2<i32>(corner) + size) % size;
    let high = (low + 1) % size;
    let near = mix(transmittance_texel(low), transmittance_texel(vec2<i32>(high.x, low.y)), share.x);
    let far = mix(transmittance_texel(vec2<i32>(low.x, high.y)), transmittance_texel(high), share.x);
    return 1.0 + strength * (2.0 * mix(near, far, share.y) - 1.0);
}
