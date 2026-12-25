import bevy_render::globals::Globals;

// The one declaration of the globals in the prepass view layout: a shader imports it from here, as two
// variables on one binding do not validate.
@group(0) @binding(1) var<uniform> globals: Globals;

struct PreviousViewUniforms {
    view_from_world: mat4x4<f32>,
    clip_from_world: mat4x4<f32>,
    unjittered_clip_from_world: mat4x4<f32>,
    clip_from_view: mat4x4<f32>,
    world_from_clip: mat4x4<f32>,
    view_from_clip: mat4x4<f32>,
}

@group(0) @binding(2) var<uniform> previous_view_uniforms: PreviousViewUniforms;

// Material bindings will be in @group(2)
