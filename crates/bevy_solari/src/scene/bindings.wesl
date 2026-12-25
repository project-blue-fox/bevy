import bevy_pbr::render::pbr_functions::calculate_tbn_mikktspace;
import bevy_render::maths::affine3_to_square;

enable wgpu_ray_query;
enable wgpu_binding_array;

struct InstanceGeometryIds {
    vertex_buffer_id: u32,
    vertex_buffer_offset: u32,
    index_buffer_id: u32,
    index_buffer_offset: u32,
    triangle_count: u32,
    // `RaytracingStandIn::max_error` in the mesh's units; negative when the mesh is drawn as traced.
    stand_in_error: f32,
    // `RaytracingStandIn::group`; 0 when the mesh is drawn as traced.
    stand_in_group: u32,
}

struct VertexBuffer { vertices: array<PackedVertex> }

struct IndexBuffer { indices: array<u32> }

struct PackedVertex {
    a: vec4<f32>,
    b: vec4<f32>,
    tangent: vec4<f32>,
}

struct Vertex {
    position: vec3<f32>,
    normal: vec3<f32>,
    uv: vec2<f32>,
    tangent: vec4<f32>,
}

fn unpack_vertex(packed: PackedVertex) -> Vertex {
    var vertex: Vertex;
    vertex.position = packed.a.xyz;
    vertex.normal = vec3(packed.a.w, packed.b.xy);
    vertex.uv = packed.b.zw;
    vertex.tangent = packed.tangent;
    return vertex;
}

struct Material {
    normal_map_texture_id: u32,
    base_color_texture_id: u32,
    emissive_texture_id: u32,
    metallic_roughness_texture_id: u32,

    base_color: vec3<f32>,
    perceptual_roughness: f32,
    emissive: vec3<f32>,
    metallic: f32,
    _padding: vec3<f32>,
    reflectance: f32,
}

const TEXTURE_MAP_NONE = 0xFFFFFFFFu;

const MIRROR_ROUGHNESS_THRESHOLD = 0.001f;

struct LightSource {
    kind: u32, // 1 bit for kind, 31 bits for extra data
    id: u32,
}

const LIGHT_SOURCE_KIND_EMISSIVE_MESH = 0u;
const LIGHT_SOURCE_KIND_DIRECTIONAL = 1u;

struct DirectionalLight {
    direction_to_light: vec3<f32>,
    cos_theta_max: f32,
    luminance: vec3<f32>,
    inverse_pdf: f32,
}

struct EnvironmentMapLight {
    light_from_world: mat3x3<f32>,
    intensity: f32,
}

const LIGHT_NOT_PRESENT_THIS_FRAME = 0xFFFFFFFFu;

@group(0) @binding(0) var<storage> vertex_buffers: binding_array<VertexBuffer>;
@group(0) @binding(1) var<storage> index_buffers: binding_array<IndexBuffer>;
@group(0) @binding(2) var textures: binding_array<texture_2d<f32>>;
@group(0) @binding(3) var samplers: binding_array<sampler>;
@group(0) @binding(4) var<storage> materials: array<Material>;
@group(0) @binding(5) var tlas: acceleration_structure;
@group(0) @binding(6) var previous_frame_tlas: acceleration_structure;
@group(0) @binding(7) var<storage> transforms: array<mat3x4<f32>>;
@group(0) @binding(8) var<storage> previous_frame_transforms: array<mat3x4<f32>>;
@group(0) @binding(9) var<storage> geometry_ids: array<InstanceGeometryIds>;
@group(0) @binding(10) var<storage> material_ids: array<u32>;
@group(0) @binding(11) var<storage> light_sources: array<LightSource>;
@group(0) @binding(12) var<storage> directional_lights: array<DirectionalLight>;
@group(0) @binding(13) var<storage> previous_frame_light_id_translations: array<u32>;
@group(0) @binding(14) var brdf_dfg_lut: texture_2d<f32>;
@group(0) @binding(15) var brdf_dfg_lut_sampler: sampler;
@group(0) @binding(16) var environment_map: texture_cube<f32>;
@group(0) @binding(17) var environment_map_sampler: sampler;
@group(0) @binding(18) var<storage> environment_map_light: EnvironmentMapLight;

var<private> RAY_T_MIN: f32 = 0.001f;
var<private> RAY_MASK: u32 = 0xFFu;
var<private> RTDIAG_FACING: bool = false;
const RAY_T_MAX = 100000.0f;

const RAY_NO_CULL = 0xFFu;

// Rays can start inside a stand-in (`RaytracingStandIn`) of the surface drawn in its place, and would
// hit its back face at once. Such hits, within the stand-in's error of the ray's origin, are skipped
// and the ray continues behind them, at most twice (the calls are unrolled: Metal does not allow
// reassigning a ray intersection).
//
// Only the stand-ins of the object the ray starts on are skipped: the hit instance's group must be
// the origin's group, which passes set from the pixel the ray starts on (`set_stand_in_view`, the
// meshlet renderer's per-pixel `StandInGroup`). A ray that starts anywhere else (a later path vertex,
// the world cache, a pixel that is not virtual geometry) has group 0 and skips nothing, so other
// objects' back faces, thin geometry and interiors are always hit.
//
// The drawn surface also deviates from what is traced by up to about a pixel where it is virtual
// geometry (meshlet LOD picks clusters by their projected error) and where positions come from the
// depth buffer. Passes that trace from the camera's pixels set the camera with `set_stand_in_view`;
// the error then grows by `STAND_IN_PIXELS` pixels at the ray origin's distance.
const STAND_IN_PIXELS = 2.0;
var<private> stand_in_view_position: vec3<f32>;
// The world size of one pixel 1 m in front of the camera (perspective), or everywhere (orthographic).
var<private> stand_in_pixel_per_metre: f32;
var<private> stand_in_pixel_fixed: f32;
// The group of the pixel being shaded, and the group of the surface the next rays start on.
var<private> stand_in_pixel_group: u32;
var<private> stand_in_origin_group: u32;

fn set_stand_in_view(view_position: vec3<f32>, clip_from_view: mat4x4<f32>, viewport_height: f32, pixel_group: u32) {
    stand_in_pixel_group = pixel_group;
    stand_in_origin_group = pixel_group;
    stand_in_view_position = view_position;
    let pixel = 2.0 / (clip_from_view[1][1] * viewport_height);
    if clip_from_view[3][3] == 1.0 {
        stand_in_pixel_fixed = pixel;
    } else {
        stand_in_pixel_per_metre = pixel;
    }
}

// Rays from here on start away from the pixel's drawn surface (a later path vertex): skip nothing.
fn stand_in_origin_off_pixel() {
    stand_in_origin_group = 0u;
}

// Rays from here on start on the shaded pixel's drawn surface again.
fn stand_in_origin_on_pixel() {
    stand_in_origin_group = stand_in_pixel_group;
}

// Rays from here on start on the drawn surface of another pixel, with that pixel's group.
fn stand_in_origin_on_group(group: u32) {
    stand_in_origin_group = group;
}

fn trace_ray_once(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    let ray = RayDesc(ray_flag, RAY_MASK, ray_t_min, ray_t_max, ray_origin, ray_direction);
    var rq: ray_query;
    rayQueryInitialize(&rq, tlas, ray);
    rayQueryProceed(&rq);
    return rayQueryGetCommittedIntersection(&rq);
}

fn trace_ray_once_previous_frame(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    let ray = RayDesc(ray_flag, RAY_MASK, ray_t_min, ray_t_max, ray_origin, ray_direction);
    var rq: ray_query;
    rayQueryInitialize(&rq, previous_frame_tlas, ray);
    rayQueryProceed(&rq);
    return rayQueryGetCommittedIntersection(&rq);
}

// Whether a hit is the back face of a stand-in whose plane lies within the stand-in's error of the
// ray's origin, i.e. the origin is at most that deep inside the stand-in. The depth is measured along
// the face normal, so grazing rays (which travel much farther inside) are judged like steep ones; hits
// farther than `STAND_IN_MAX_SKIP` errors along the ray are never skipped, which bounds the cost. The
// face is judged from the triangle's world-space winding (counter-clockwise is front, as Bevy draws),
// not from `front_face`, whose convention differs between backends.
const STAND_IN_MAX_SKIP = 16.0;

fn skip_stand_in_hit(hit: RayIntersection, ray_origin: vec3<f32>, ray_direction: vec3<f32>, previous_frame: bool) -> bool {
    if hit.kind == RAY_QUERY_INTERSECTION_NONE {
        return false;
    }
    // Not a ray from a pixel's drawn surface: nothing to skip.
    if stand_in_origin_group == 0u {
        return false;
    }
    let ids = geometry_ids[hit.instance_custom_data];
    // Negative: not a stand-in, drawn as traced. The instance data is this frame's: a hit in the
    // previous frame's TLAS can name a slot that now holds another mesh, so the triangle is checked
    // against this mesh's count before its vertices are read (Solari itself never resolves those hits).
    if ids.stand_in_error < 0.0 || hit.primitive_index >= ids.triangle_count {
        return false;
    }
    // Another object's stand-in: a real hit.
    if ids.stand_in_group != stand_in_origin_group {
        return false;
    }
    var affine = transforms[hit.instance_custom_data];
    if previous_frame {
        affine = previous_frame_transforms[hit.instance_custom_data];
    }
    let transform = affine3_to_square(affine);
    let scale = max(length(transform[0].xyz), max(length(transform[1].xyz), length(transform[2].xyz)));
    let pixel = stand_in_pixel_fixed + stand_in_pixel_per_metre * distance(ray_origin, stand_in_view_position);
    let error = ids.stand_in_error * scale + STAND_IN_PIXELS * pixel;
    if error <= 0.0 || hit.t >= error * STAND_IN_MAX_SKIP {
        return false;
    }
    let p = transform_positions(transform, load_vertices(ids, hit.primitive_index));
    let face_normal = cross(p[1] - p[0], p[2] - p[0]);
    let facing = dot(face_normal, ray_direction);
    // Back face, and the origin's depth below the face's plane within the error.
    return facing > 0.0 && hit.t * facing < error * length(face_normal);
}

// Where a ray continues behind a skipped hit.
fn stand_in_continue_t(hit: RayIntersection) -> f32 {
    return hit.t + max(hit.t * 1e-4, RAY_T_MIN * 0.1);
}

fn trace_ray(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    let hit0 = trace_ray_once(ray_origin, ray_direction, ray_t_min, ray_t_max, ray_flag);
    if !skip_stand_in_hit(hit0, ray_origin, ray_direction, false) { return hit0; }
    let hit1 = trace_ray_once(ray_origin, ray_direction, stand_in_continue_t(hit0), ray_t_max, ray_flag);
    if !skip_stand_in_hit(hit1, ray_origin, ray_direction, false) { return hit1; }
    return trace_ray_once(ray_origin, ray_direction, stand_in_continue_t(hit1), ray_t_max, ray_flag);
}

fn trace_ray_previous_frame(ray_origin: vec3<f32>, ray_direction: vec3<f32>, ray_t_min: f32, ray_t_max: f32, ray_flag: u32) -> RayIntersection {
    let hit0 = trace_ray_once_previous_frame(ray_origin, ray_direction, ray_t_min, ray_t_max, ray_flag);
    if !skip_stand_in_hit(hit0, ray_origin, ray_direction, true) { return hit0; }
    let hit1 = trace_ray_once_previous_frame(ray_origin, ray_direction, stand_in_continue_t(hit0), ray_t_max, ray_flag);
    if !skip_stand_in_hit(hit1, ray_origin, ray_direction, true) { return hit1; }
    return trace_ray_once_previous_frame(ray_origin, ray_direction, stand_in_continue_t(hit1), ray_t_max, ray_flag);
}

fn sample_texture(id: u32, uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(textures[id], samplers[id], uv, 0.0).rgb; // TODO: Mipmap
}

struct ResolvedMaterial {
    base_color: vec3<f32>,
    emissive: vec3<f32>,
    reflectance: f32,
    perceptual_roughness: f32,
    roughness: f32,
    metallic: f32,
}

struct ResolvedRayHitFull {
    world_position: vec3<f32>,
    previous_frame_world_position: vec3<f32>,
    world_normal: vec3<f32>,
    geometric_world_normal: vec3<f32>,
    world_tangent: vec4<f32>,
    uv: vec2<f32>,
    triangle_area: f32,
    triangle_count: u32,
    material: ResolvedMaterial,
}

fn resolve_material(material: Material, uv: vec2<f32>) -> ResolvedMaterial {
    var m: ResolvedMaterial;

    m.base_color = material.base_color.rgb;
    if material.base_color_texture_id != TEXTURE_MAP_NONE {
        m.base_color *= sample_texture(material.base_color_texture_id, uv);
    }

    m.emissive = material.emissive.rgb;
    if material.emissive_texture_id != TEXTURE_MAP_NONE {
        m.emissive *= sample_texture(material.emissive_texture_id, uv);
    }

    m.reflectance = material.reflectance;

    m.perceptual_roughness = material.perceptual_roughness;
    m.metallic = material.metallic;
    if material.metallic_roughness_texture_id != TEXTURE_MAP_NONE {
        let metallic_roughness = sample_texture(material.metallic_roughness_texture_id, uv);
        m.perceptual_roughness *= metallic_roughness.g;
        m.metallic *= metallic_roughness.b;
    }

    m.roughness = m.perceptual_roughness * m.perceptual_roughness;

    return m;
}

fn resolve_ray_hit_full(ray_hit: RayIntersection) -> ResolvedRayHitFull {
    let barycentrics = vec3(1.0 - ray_hit.barycentrics.x - ray_hit.barycentrics.y, ray_hit.barycentrics);
    return resolve_triangle_data_full(ray_hit.instance_custom_data, ray_hit.primitive_index, barycentrics);
}

fn load_vertices(instance_geometry_ids: InstanceGeometryIds, triangle_id: u32) -> array<Vertex, 3> {
    let index_buffer = &index_buffers[instance_geometry_ids.index_buffer_id].indices;
    let vertex_buffer = &vertex_buffers[instance_geometry_ids.vertex_buffer_id].vertices;

    let indices_i = (triangle_id * 3u) + vec3(0u, 1u, 2u) + instance_geometry_ids.index_buffer_offset;
    let indices = vec3((*index_buffer)[indices_i.x], (*index_buffer)[indices_i.y], (*index_buffer)[indices_i.z]) + instance_geometry_ids.vertex_buffer_offset;

    return array<Vertex, 3>(
        unpack_vertex((*vertex_buffer)[indices.x]),
        unpack_vertex((*vertex_buffer)[indices.y]),
        unpack_vertex((*vertex_buffer)[indices.z])
    );
}

fn transform_positions(transform: mat4x4<f32>, vertices: array<Vertex, 3>) -> array<vec3<f32>, 3> {
    return array<vec3<f32>, 3>(
        (transform * vec4(vertices[0].position, 1.0)).xyz,
        (transform * vec4(vertices[1].position, 1.0)).xyz,
        (transform * vec4(vertices[2].position, 1.0)).xyz
    );
}

// Whether `v` can be normalized: finite, and long enough that its normalization is finite too. The
// exponent bits are tested, so fast-math cannot fold the test away.
fn is_usable_direction(v: vec3<f32>) -> bool {
    let finite = all((bitcast<vec3<u32>>(v) & vec3(0x7f800000u)) != vec3(0x7f800000u));
    return finite && dot(v, v) > 1e-30;
}

fn resolve_triangle_data_full(instance_id: u32, triangle_id: u32, barycentrics: vec3<f32>) -> ResolvedRayHitFull {
    let material_id = material_ids[instance_id];
    let material = materials[material_id];

    let transform = affine3_to_square(transforms[instance_id]);
    let previous_frame_transform = affine3_to_square(previous_frame_transforms[instance_id]);

    let instance_geometry_ids = geometry_ids[instance_id];
    let vertices = load_vertices(instance_geometry_ids, triangle_id);

    let world_vertices = transform_positions(transform, vertices);
    let world_position = mat3x3(world_vertices[0], world_vertices[1], world_vertices[2]) * barycentrics;

    let previous_frame_world_vertices = transform_positions(previous_frame_transform, vertices);
    let previous_frame_world_position = mat3x3(previous_frame_world_vertices[0], previous_frame_world_vertices[1], previous_frame_world_vertices[2]) * barycentrics;

    let uv = mat3x2(vertices[0].uv, vertices[1].uv, vertices[2].uv) * barycentrics;

    let transform_3x3 = mat3x3(transform[0].xyz, transform[1].xyz, transform[2].xyz);

    let cofactor = mat3x3(cross(transform_3x3[1], transform_3x3[2]), cross(transform_3x3[2], transform_3x3[0]), cross(transform_3x3[0], transform_3x3[1]));
    let determinant = dot(transform_3x3[0], cofactor[0]);
    let determinant_sign = select(sign(determinant), 1.0, determinant == 0.0);

    let triangle_edge0 = world_vertices[0] - world_vertices[1];
    let triangle_edge1 = world_vertices[0] - world_vertices[2];
    let triangle_cross = cross(triangle_edge0, triangle_edge1);
    let triangle_area = length(triangle_cross) / 2.0;

    // Vertex data can be degenerate: tangents of zero length where mikktspace met a UV-less corner,
    // normals that cancel out. Normalizing those gives NaN, and one NaN sample spreads through ReSTIR's
    // reservoir reuse and the world cache until whole surfaces shade black. Fall back instead: to the
    // triangle's own normal (counter-clockwise is front) for the normal, and to no normal mapping.
    let local_tangent = mat3x3(vertices[0].tangent.xyz, vertices[1].tangent.xyz, vertices[2].tangent.xyz) * barycentrics;
    let world_tangent_direction = transform_3x3 * local_tangent;
    let tangent_valid = is_usable_direction(world_tangent_direction);
    let world_tangent = vec4(select(vec3(0.0), normalize(world_tangent_direction), tangent_valid), vertices[0].tangent.w * determinant_sign);

    let local_normal = mat3x3(vertices[0].normal, vertices[1].normal, vertices[2].normal) * barycentrics; // TODO: Use barycentric lerp, ray_hit.object_to_world, cross product geo normal
    let world_normal_direction = determinant_sign * (cofactor * local_normal);
    var world_normal = vec3(0.0, 1.0, 0.0);
    if is_usable_direction(world_normal_direction) {
        world_normal = normalize(world_normal_direction);
    } else if is_usable_direction(triangle_cross) {
        world_normal = normalize(triangle_cross);
    }

    let geometric_world_normal = world_normal;
    if material.normal_map_texture_id != TEXTURE_MAP_NONE && tangent_valid {
        let TBN = calculate_tbn_mikktspace(world_normal, world_tangent);
        let T = TBN[0];
        let B = TBN[1];
        let N = TBN[2];
        var Nt = sample_texture(material.normal_map_texture_id, uv) * 2.0 - 1.0;
        Nt.z = sqrt(max(1.0 - dot(Nt.xy, Nt.xy), 0.0)); // Reconstruct Z to support two-channel normal maps
        // A tangent parallel to the normal leaves no plane to map into.
        let mapped_normal = Nt.x * T + Nt.y * B + Nt.z * N;
        if is_usable_direction(mapped_normal) {
            world_normal = normalize(mapped_normal);
        }
    }

    let resolved_material = resolve_material(material, uv);

    return ResolvedRayHitFull(
        world_position,
        previous_frame_world_position,
        world_normal,
        geometric_world_normal,
        world_tangent,
        uv,
        triangle_area,
        instance_geometry_ids.triangle_count,
        resolved_material,
    );
}
