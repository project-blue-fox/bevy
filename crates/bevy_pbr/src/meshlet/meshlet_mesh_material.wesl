import package::{
    meshlet::{
        bindings::{
            meshlet_material_tile_offsets,
            meshlet_material_tiles,
            MESHLET_MATERIAL_TILE_SIZE,
            MESHLET_MATERIAL_TILES_ALL,
        },
        visibility_buffer_resolve::resolve_vertex_output,
    },
    prepass::io as prepass_io,
    render::{
        mesh_types::normal_prepass_alpha,
        mesh_view_bindings::view,
        view_transformations::uv_to_ndc,
        pbr_prepass_functions,
        utils::rand_f,
    },
};

/// A quad over one of the screen tiles the material covers (`material_tiles.wesl`), at the
/// material's depth: the depth-equal test against the material depth keeps the material's pixels.
@vertex
fn vertex(
    @builtin(vertex_index) vertex_input: u32,
    @builtin(instance_index) instance_index: u32,
) -> @builtin(position) vec4<f32> {
    let material_id = vertex_input / 6u;
    let corner_index = vertex_input % 6u;

    let tile_offset = meshlet_material_tile_offsets[material_id];
    var tile_id = instance_index;
    if tile_offset != MESHLET_MATERIAL_TILES_ALL {
        tile_id = meshlet_material_tiles[tile_offset + instance_index];
    }

    // The tiles cover the main pass viewport, as the pass's viewport does. Edge tiles reach past it
    // and are clipped.
    let viewport_size = view.main_pass_viewport.zw;
    let tiles_x = (u32(viewport_size.x) + MESHLET_MATERIAL_TILE_SIZE - 1u) / MESHLET_MATERIAL_TILE_SIZE;
    let tile = vec2(tile_id % tiles_x, tile_id / tiles_x);
    // Two triangles: corners (0, 0) (1, 0) (0, 1) and (0, 1) (1, 0) (1, 1). Adjacent tiles share
    // exact edges, so no pixel is shaded twice or missed.
    let corner = vec2((0x32u >> corner_index) & 1u, (0x2cu >> corner_index) & 1u);
    let pixel = vec2<f32>((tile + corner) * MESHLET_MATERIAL_TILE_SIZE);

    let material_depth = f32(material_id) / 65535.0;
    return vec4(uv_to_ndc(pixel / viewport_size), material_depth, 1.0);
}

@fragment
fn fragment(@builtin(position) frag_coord: vec4<f32>) -> @location(0) vec4<f32> {
    let vertex_output = resolve_vertex_output(frag_coord);
    var rng = vertex_output.cluster_id;
    let color = vec3(rand_f(&rng), rand_f(&rng), rand_f(&rng));
    return vec4(color, 1.0);
}

@if(PREPASS_FRAGMENT)
@fragment
fn prepass_fragment(@builtin(position) frag_coord: vec4<f32>) -> prepass_io::FragmentOutput {
    let vertex_output = resolve_vertex_output(frag_coord);

    var out: prepass_io::FragmentOutput;

    @if(NORMAL_PREPASS)
    out.normal = vec4(vertex_output.world_normal * 0.5 + vec3(0.5), normal_prepass_alpha(vertex_output.mesh_flags));

    @if(MOTION_VECTOR_PREPASS)
    out.motion_vector = vertex_output.motion_vector;

    @if(DEFERRED_PREPASS)
    // There isn't any material info available for this default prepass shader so we are just writing 
    // emissive magenta out to the deferred gbuffer to be rendered by the first deferred lighting pass layer.
    // This is here so if the default prepass fragment is used for deferred magenta will be rendered, and also
    // as an example to show that a user could write to the deferred gbuffer if they were to start from this shader.
    out.deferred = vec4(0u, package::render::rgb9e5::vec3_to_rgb9e5_(vec3(1.0, 0.0, 1.0)), 0u, 0u);
    @if(DEFERRED_PREPASS)
    out.deferred_lighting_pass_id = 1u;

    return out;
}
