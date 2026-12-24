//! Diffuse indirect light from the view's texture (`ViewDiffuseIndirect` in `diffuse_indirect.rs`).

import package::light_probe::environment_map::compute_multiscatter;
import package::render::{
    mesh_view_bindings as view_bindings,
    pbr_lighting::{F_Schlick_vec, LightingInput, LAYER_CLEARCOAT},
    rgb9e5::rgb9e5_to_vec3_,
};

/// Whether the texture holds the light of the fragment `frag_coord` (`@builtin(position)`): of the surface
/// in the depth prepass. The meshlet material and deferred lighting passes shade exactly those.
@if(DIFFUSE_INDIRECT)
fn diffuse_indirect_covers(frag_coord: vec4<f32>) -> bool {
@if(MESHLET_MESH_MATERIAL_PASS || DEFERRED_LIGHTING_PIPELINE) {
    return true;
} @elif(DEPTH_PREPASS && !MULTISAMPLED) {
    let prepass = textureLoad(view_bindings::depth_prepass_texture, vec2<i32>(frag_coord.xy), 0);
    return abs(prepass - frag_coord.z) <= 1e-5 * max(prepass, frag_coord.z);
} @else {
    return false;
}
}

/// The light the surface reflects, without occlusion. The texture's light is shared out between the
/// layers of the material as `environment_map_light` does with the diffuse irradiance of an environment
/// map, so that surfaces that keep the map match their neighbours.
@if(DIFFUSE_INDIRECT)
fn diffuse_indirect_light(input: ptr<function, LightingInput>, frag_coord_xy: vec2<f32>) -> vec3<f32> {
    let texel = vec2<i32>(frag_coord_xy - view_bindings::view.viewport.xy);
    let irradiance = rgb9e5_to_vec3_(textureLoad(view_bindings::diffuse_indirect_texture, texel, 0).r);

    let F_ab = (*input).F_ab;
    let F0_dielectric = (*input).F0_dielectric;
    let F0_metallic = (*input).F0_metallic;
    let metallic = (*input).metallic;
    let specular_occlusion =
        saturate(dot(mix(F0_dielectric, F0_metallic, metallic), vec3(50.0 * 0.33)));
    let Ems = 1.0 - (F_ab.x + F_ab.y);
    let dielectric = compute_multiscatter(F0_dielectric, F_ab, Ems, specular_occlusion);
    let metal = compute_multiscatter(F0_metallic, F_ab, Ems, specular_occlusion);
    var reflectance = mix(dielectric.FmsEms, metal.FmsEms, metallic)
        + (*input).diffuse_color * dielectric.Edss;

    @if(STANDARD_MATERIAL_CLEARCOAT)
    reflectance *= 1.0 - F_Schlick_vec(vec3(0.04), 1.0, (*input).layers[LAYER_CLEARCOAT].NdotV)
        * (*input).clearcoat_strength;

    return reflectance * irradiance;
}
