import package::scene::bindings::set_stand_in_view;
@if(RTDIAG) import package::scene::bindings::{trace_ray, trace_ray_once, geometry_ids, transforms, load_vertices, transform_positions, stand_in_pixel_group};
import package::scene::bindings::{RAY_T_MIN, RAY_MASK, RTDIAG_FACING};
@if(RTDIAG) import bevy_pbr::render::utils::sample_cosine_hemisphere;
@if(RTDIAG) import bevy_render::maths::affine3_to_square;
import package::realtime::gbuffer_utils::gpixel_resolve;
import package::realtime::initial_path::generate_initial_path;
import package::realtime::bindings::{constants, depth_buffer, gbuffer, stand_in_groups, view, view_output};
import package::scene::bindings::RAY_T_MAX;
import package::scene::sampling::is_finite3;
import package::realtime::world_cache_query::{query_world_cache, WORLD_CACHE_CELL_LIFETIME};

enable wgpu_ray_query;

@compute @workgroup_size(8, 8, 1)
fn initial_and_shade(@builtin(workgroup_id) workgroup_id: vec3<u32>, @builtin(global_invocation_id) global_id: vec3<u32>) {
    RAY_T_MIN = constants.diag_tmin;
    RAY_MASK = constants.diag_mask;
    RTDIAG_FACING = (constants.diag_mask & 0x100u) != 0u;
    if any(global_id.xy >= vec2u(view.main_pass_viewport.zw)) { return; }
    set_stand_in_view(view.world_position, view.clip_from_view, view.main_pass_viewport.w, textureLoad(stand_in_groups, global_id.xy, 0).r);

    let pixel_index = global_id.x + global_id.y * u32(view.main_pass_viewport.z);
    var rng = pixel_index + constants.frame_rng;

    let depth = textureLoad(depth_buffer, global_id.xy, 0);
    if depth == 0.0 { return; }

    let surface = gpixel_resolve(textureLoad(gbuffer, global_id.xy, 0), depth, global_id.xy, view.main_pass_viewport.zw, view.world_from_clip);

    let path = generate_initial_path(surface.world_position, surface.world_normal, surface.material, workgroup_id.xy, global_id.xy, &rng);

    var pixel_color = path.radiance;
    @if(RTDIAG)
    if constants.diag_mode == 5u {
        for (var i = 1u; i < 16u; i++) {
            pixel_color += generate_initial_path(surface.world_position, surface.world_normal, surface.material, workgroup_id.xy, global_id.xy, &rng).radiance;
        }
        pixel_color /= 16.0;
    }
    pixel_color += surface.material.emissive;
    pixel_color *= view.exposure;
    // Later passes (temporal anti-aliasing, bloom) would spread a non-finite pixel: it goes black alone.
    if !is_finite3(pixel_color) {
        pixel_color = vec3(0.0);
    }
    textureStore(view_output, global_id.xy, vec4(pixel_color, 1.0));

    @if(RTDIAG)
    rtdiag_store(global_id.xy, surface.world_position, surface.world_normal, &rng);

    @if(VISUALIZE_WORLD_CACHE)
    textureStore(view_output, global_id.xy, vec4(query_world_cache(surface.world_position, surface.world_normal, view.world_position, RAY_T_MAX, WORLD_CACHE_CELL_LIFETIME, &rng) * view.exposure, 1.0));
}

// Temporary measurement views. Classes are written as flat colours; a band of all of them at the
// bottom of the picture calibrates the reading.
@if(RTDIAG)
fn rtdiag_colour(class_id: u32) -> vec3<f32> {
    var colours = array<vec3<f32>, 8>(
        vec3(0.0, 0.0, 0.0), vec3(0.6, 0.0, 0.0), vec3(0.0, 0.6, 0.0), vec3(0.0, 0.0, 0.6),
        vec3(0.6, 0.6, 0.0), vec3(0.6, 0.0, 0.6), vec3(0.0, 0.6, 0.6), vec3(0.6, 0.6, 0.6));
    return colours[class_id];
}

@if(RTDIAG)
fn rtdiag_back_face(instance: u32, primitive: u32, direction: vec3<f32>) -> bool {
    let p = transform_positions(affine3_to_square(transforms[instance]), load_vertices(geometry_ids[instance], primitive));
    return dot(cross(p[1] - p[0], p[2] - p[0]), direction) > 0.0;
}

@if(RTDIAG)
fn rtdiag_store(pixel: vec2<u32>, position: vec3<f32>, normal: vec3<f32>, rng: ptr<function, u32>) {
    let mode = constants.diag_mode;
    if mode == 0u || mode == 5u { return; }
    if mode == 6u {
        // The share of cosine rays from the drawn surface that reach 200 m: white is open sky.
        var open = 0.0;
        for (var i = 0u; i < 32u; i++) {
            let wi = sample_cosine_hemisphere(normal, rng);
            let hit = trace_ray(position + normal * RAY_T_MIN, wi, RAY_T_MIN, 200.0, RAY_FLAG_NONE);
            if hit.kind == RAY_QUERY_INTERSECTION_NONE { open += 1.0 / 32.0; }
        }
        textureStore(view_output, pixel, vec4(vec3(open), 1.0));
        return;
    }
    if mode == 7u {
        // Red: the normal faces away from the camera.
        let facing = dot(normal, normalize(view.world_position - position));
        textureStore(view_output, pixel, vec4(select(vec3(0.6), vec3(1.0, 0.0, 0.0), facing < 0.0001), 1.0));
        return;
    }
    var class_id = 0u;
    let to = position - view.world_position;
    let drawn = length(to);
    let direction = to / drawn;
    if mode == 1u {
        // Drawn surface against the first traced hit along the view ray.
        let hit = trace_ray_once(view.world_position, direction, 0.05, 1000.0, RAY_FLAG_NONE);
        if hit.kind != RAY_QUERY_INTERSECTION_NONE {
            let gap = drawn - hit.t;
            if abs(gap) < 0.02 { class_id = 7u; }
            else if gap > 0.0 { class_id = select(select(5u, 4u, gap < 0.5), 1u, gap < 0.1); }
            else { class_id = select(select(3u, 6u, gap > -0.5), 2u, gap > -0.1); }
        }
    } else if mode == 2u {
        // What the first traced hit along the view ray is.
        let hit = trace_ray_once(view.world_position, direction, 0.05, 1000.0, RAY_FLAG_NONE);
        if hit.kind != RAY_QUERY_INTERSECTION_NONE {
            let ids = geometry_ids[hit.instance_custom_data];
            let back = rtdiag_back_face(hit.instance_custom_data, hit.primitive_index, direction);
            if ids.stand_in_error < 0.0 { class_id = select(2u, 1u, back); }
            else { class_id = select(4u, 3u, back); }
            if stand_in_pixel_group != 0u && ids.stand_in_group == stand_in_pixel_group { class_id = select(6u, 5u, back); }
        }
    } else if mode == 3u {
        // One cosine ray of at most 0.5 m from the drawn surface, traced as the renderer traces it.
        let wi = sample_cosine_hemisphere(normal, rng);
        let hit = trace_ray(position + normal * RAY_T_MIN, wi, RAY_T_MIN, 0.5, RAY_FLAG_NONE);
        if hit.kind != RAY_QUERY_INTERSECTION_NONE {
            let ids = geometry_ids[hit.instance_custom_data];
            let back = rtdiag_back_face(hit.instance_custom_data, hit.primitive_index, wi);
            if stand_in_pixel_group != 0u && ids.stand_in_group == stand_in_pixel_group { class_id = select(2u, 1u, back); }
            else if ids.stand_in_error < 0.0 { class_id = select(4u, 3u, back); }
            else { class_id = select(6u, 5u, back); }
        }
    } else if mode == 4u {
        class_id = select(7u, 1u, stand_in_pixel_group != 0u);
    }
    var colour = rtdiag_colour(class_id);
    if pixel.y >= 1000u && pixel.y < 1024u && pixel.x >= 200u && pixel.x < 840u {
        colour = rtdiag_colour((pixel.x - 200u) / 80u);
    }
    textureStore(view_output, pixel, vec4(colour, 1.0));
}
