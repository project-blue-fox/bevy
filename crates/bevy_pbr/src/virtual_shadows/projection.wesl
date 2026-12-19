//! The screen-space projection of a virtual shadow map (Unreal's `VirtualShadowMapProjection`): the
//! sun's visibility at every pixel of the depth prepass, traced once (shadow map ray tracing, SMRT)
//! into a mask that the lighting passes read with one load (`VIRTUAL_SHADOW_MASK`). Tracing in the
//! lighting shader instead would weigh its registers and occupancy down for every material.

import package::virtual_shadows::projection_bindings::virtual_shadow;
import package::virtual_shadows::sample::fetch_virtual_shadow;
import bevy_render::view::View;

@group(0) @binding(3) var<uniform> view: View;
@group(0) @binding(4) var depth: texture_depth_2d;
@group(0) @binding(5) var normals: texture_2d<f32>;
@if(MASK_R8)
@group(0) @binding(6) var mask: texture_storage_2d<r8unorm, write>;
@if(!MASK_R8)
@group(0) @binding(6) var mask: texture_storage_2d<rgba8unorm, write>;

@compute
@workgroup_size(8, 8, 1)
fn project(@builtin(global_invocation_id) id: vec3<u32>) {
    let viewport = view.main_pass_viewport;
    if any(vec2<f32>(id.xy) >= viewport.zw) { return; }
    let pixel = vec2<u32>(viewport.xy) + id.xy;
    let d = textureLoad(depth, pixel, 0);
    var lit = 1.0;
    // Reverse z: 0 is the far plane (sky).
    if d > 0.0 {
        let uv = (vec2<f32>(id.xy) + 0.5) / viewport.zw;
        let clip = view.world_from_clip * vec4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
        let world = clip.xyz / clip.w;
        // The normal prepass stores the world normal in 0..1.
        let normal = normalize(textureLoad(normals, pixel, 0).xyz * 2.0 - 1.0);
        // A surface facing away from the sun gets no direct light: nothing to trace.
        if dot(normal, virtual_shadow.direction_to_light) <= 0.0 {
            textureStore(mask, pixel, vec4(0.0));
            return;
        }
        lit = fetch_virtual_shadow(
            vec4(world, 1.0),
            normal,
            virtual_shadow.shadow_normal_bias,
            virtual_shadow.shadow_depth_bias,
            virtual_shadow.direction_to_light,
            vec2<f32>(pixel) + 0.5,
        );
    }
    textureStore(mask, pixel, vec4(lit));
}
