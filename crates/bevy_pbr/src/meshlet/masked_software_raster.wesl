//! The software raster of the masked raster bins: cluster setup and pixel scan for the compute entry
//! point of a material type's mask shader (`rasterize_masked_cluster`, see
//! `Material::meshlet_mesh_mask_shader` and `standard_material_mask.wesl`). The mask shader owns the
//! entry point and the alpha test; this module everything else, so a mask shader's loop is
//!
//! ```wgsl
//! var triangle: MaskedTriangle;
//! if !begin_masked_triangle(workgroup_id, num_workgroups, local_invocation_index, &triangle) { return; }
//! var pixel: MaskedPixel;
//! while next_masked_pixel(&triangle, &pixel) {
//!     if <the material's alpha at pixel.uv, with the gradients pixel.uv_dx and pixel.uv_dy, passes> {
//!         write_masked_pixel(triangle, pixel);
//!     }
//! }
//! ```
//!
//! One workgroup per cluster of the bin's software range, one thread per triangle, as the opaque
//! software raster (`visibility_buffer_software_raster.wesl`, whose scan this follows; that shader
//! stays as it is so the opaque path keeps its code). Compute has no implicit derivatives: the UV
//! and its screen-space gradients are computed per pixel from the triangle's perspective-correct
//! barycentrics (what the hardware raster's derivatives measure), for `textureSampleGrad`.
//!
//! With `MESHLET_VIRTUAL_SHADOW_RASTER` the clusters are those of a virtual shadow map: each is
//! projected into the clipmap level it carries, over the level's virtual size, and written into the
//! pages under it (`virtual_shadow_pages.wesl`). The mask shader does not change.

import package::{
    meshlet::bindings::{
        meshlets,
        meshlet_instance_uniforms,
        meshlet_raster_clusters,
        meshlet_raster_bins,
        meshlet_visibility_buffer,
        view,
        get_meshlet_vertex_count,
        get_meshlet_triangle_count,
        get_meshlet_vertex_id,
        get_meshlet_start_index_id,
        get_meshlet_vertex_position,
        get_meshlet_vertex_uv,
    },
    render::{
        mesh_functions::mesh_position_local_to_world,
        mesh_types::{MESH_FLAGS_MESHLET_CULL_FRONT_BIT, MESH_FLAGS_MESHLET_TWO_SIDED_BIT},
        view_transformations::ndc_to_uv,
    },
};
@if(MESHLET_VIRTUAL_SHADOW_RASTER)
import package::meshlet::virtual_shadow_pages::{LEVEL_SHIFT, INSTANCE_MASK, vsm, caster_world_from_local, draw_level, write_depth};
import bevy_render::maths::affine3_to_square;

/// The same immediates as the bin's hardware raster pipeline.
struct MaskedRasterImmediates { rightmost_slot: u32, raster_bin: u32 }
var<immediate> masked_raster: MaskedRasterImmediates;

/// Viewport position (x, y) and depth of the cluster's vertices.
var<workgroup> masked_viewport_vertices: array<vec3f, 256>;
/// UV0 over clip w, and 1 over clip w, of the cluster's vertices (perspective-correct interpolation).
var<workgroup> masked_vertex_uvs: array<vec3f, 256>;

/// One thread's triangle, set up for the scan, and the scan's position.
struct MaskedTriangle {
    /// The material's slot in its (bindless) bind group.
    material_slot: u32,
    packed_ids: u32,
    /// The cluster's clipmap level, as `write_depth` takes it.
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    level: u32,
    /// Edge function steps along x and y (one per vertex: its barycentric times twice the area).
    w_x: vec3f,
    w_y: vec3f,
    /// Depth over twice the area per vertex, and its steps along x and y.
    vertices_z: vec3f,
    z_x: f32,
    z_y: f32,
    inverse_double_area: f32,
    /// UV0 over clip w (xy) and 1 over clip w (z) per vertex.
    uv_0: vec3f,
    uv_1: vec3f,
    uv_2: vec3f,
    /// Pixel bounds (clamped to the viewport).
    min_x: f32,
    max_x: f32,
    max_y: f32,
    /// Scanline setup.
    open_edge: vec3<bool>,
    inverse_edge: vec3f,
    /// The scan: current row, next pixel of the row and the row's last pixel, the edge functions at
    /// the row's first pixel and at the next pixel.
    y: f32,
    x: f32,
    x_end: f32,
    w_row: vec3f,
    w: vec3f,
}

/// A pixel inside the triangle.
struct MaskedPixel {
    position: vec2f,
    depth: f32,
    /// UV0 (before the material's `uv_transform`) and its gradients along screen x and y.
    uv: vec2f,
    uv_dx: vec2f,
    uv_dy: vec2f,
}

/// Loads this workgroup's cluster, projects its vertices and sets up this thread's triangle. All
/// threads of the workgroup must call it (it has a barrier); false means this thread has no
/// triangle to draw (past the cluster's triangles, culled face, no area, or the workgroup has no
/// cluster).
fn begin_masked_triangle(
    workgroup_id: vec3<u32>,
    num_workgroups: vec3<u32>,
    local_invocation_index: u32,
    triangle: ptr<function, MaskedTriangle>,
) -> bool {
    let bin = masked_raster.raster_bin;
    let workgroup_id_1d = workgroup_id.y * num_workgroups.x + workgroup_id.x;
    if workgroup_id_1d >= meshlet_raster_bins.bins[bin].software_total { return false; }
    let cluster_id = meshlet_raster_bins.bins[bin].software_offset + workgroup_id_1d;
    // Never past the buffer's capacity (`raster_slot_left` in the cluster cull); kept as a guard, the
    // whole workgroup leaves together.
    if cluster_id > masked_raster.rightmost_slot { return false; }
    let instanced_offset = meshlet_raster_clusters[cluster_id];
    var meshlet = meshlets[instanced_offset.offset];

    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let instance_id = instanced_offset.instance_id & INSTANCE_MASK;
    @if(!MESHLET_VIRTUAL_SHADOW_RASTER)
    let instance_id = instanced_offset.instance_id;
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let level = instanced_offset.instance_id >> LEVEL_SHIFT;
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let clip_from_world = vsm.levels[level].clip_from_world;
    @if(!MESHLET_VIRTUAL_SHADOW_RASTER)
    let clip_from_world = view.clip_from_world;
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let viewport_size = vec2(f32(vsm.virtual_size));
    @if(!MESHLET_VIRTUAL_SHADOW_RASTER)
    let viewport_size = view.main_pass_viewport.zw;

    let instance_uniform = meshlet_instance_uniforms[instance_id];
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let world_from_local = caster_world_from_local(instance_id);
    @if(!MESHLET_VIRTUAL_SHADOW_RASTER)
    let world_from_local = affine3_to_square(instance_uniform.world_from_local);

    // Load and project 1 vertex per thread, and then again if there are more than 128 vertices
    for (var i = 0u; i <= 128u; i += 128u) {
        let vertex_id = local_invocation_index + i;
        if vertex_id < get_meshlet_vertex_count(&meshlet) {
            let vertex_position = get_meshlet_vertex_position(&meshlet, vertex_id);
            let world_position = mesh_position_local_to_world(world_from_local, vec4(vertex_position, 1.0));
            let clip_position = clip_from_world * vec4(world_position.xyz, 1.0);
            let inverse_w = 1.0 / clip_position.w;
            let ndc_position = clip_position.xyz * inverse_w;
            let viewport_position_xy = ndc_to_uv(ndc_position.xy) * viewport_size;
            masked_viewport_vertices[vertex_id] = vec3(viewport_position_xy, ndc_position.z);
            masked_vertex_uvs[vertex_id] = vec3(get_meshlet_vertex_uv(&meshlet, vertex_id) * inverse_w, inverse_w);
        }
    }
    workgroupBarrier();

    let triangle_id = local_invocation_index;
    if triangle_id >= get_meshlet_triangle_count(&meshlet) { return false; }
    let index_ids = get_meshlet_start_index_id(&meshlet) + (triangle_id * 3u) + vec3(0u, 1u, 2u);
    @if(!MESHLET_VIRTUAL_SHADOW_RASTER)
    let vertex_ids = vec3(get_meshlet_vertex_id(index_ids[0]), get_meshlet_vertex_id(index_ids[1]), get_meshlet_vertex_id(index_ids[2]));
    // A level's clip space is mirrored against the other views' (texel rows grow with light-space y): the
    // reverse order keeps the faces the material's shadow pass keeps.
    @if(MESHLET_VIRTUAL_SHADOW_RASTER)
    let vertex_ids = vec3(get_meshlet_vertex_id(index_ids[2]), get_meshlet_vertex_id(index_ids[1]), get_meshlet_vertex_id(index_ids[0]));
    let vertex_0 = masked_viewport_vertices[vertex_ids[2]];
    var vertex_1 = masked_viewport_vertices[vertex_ids[1]];
    var vertex_2 = masked_viewport_vertices[vertex_ids[0]];
    let uv_0 = masked_vertex_uvs[vertex_ids[2]];
    var uv_1 = masked_vertex_uvs[vertex_ids[1]];
    var uv_2 = masked_vertex_uvs[vertex_ids[0]];

    // Face culling as in the opaque software raster: a kept clockwise face is drawn with two
    // vertices swapped, so the scan always sees a positive area.
    var triangle_double_area = edge_function(vertex_0.xy, vertex_1.xy, vertex_2.xy);
    if triangle_double_area == 0.0 { return false; }
    if (instance_uniform.flags & MESH_FLAGS_MESHLET_TWO_SIDED_BIT) == 0u {
        let cull_front = (instance_uniform.flags & MESH_FLAGS_MESHLET_CULL_FRONT_BIT) != 0u;
        if (triangle_double_area > 0.0) == cull_front { return false; }
    }
    if triangle_double_area < 0.0 {
        let swap = vertex_1;
        vertex_1 = vertex_2;
        vertex_2 = swap;
        let swap_uv = uv_1;
        uv_1 = uv_2;
        uv_2 = swap_uv;
        triangle_double_area = -triangle_double_area;
    }

    (*triangle).material_slot = instance_uniform.material_and_lightmap_bind_group_slot & 0xffffu;
    (*triangle).packed_ids = (cluster_id << 7u) | triangle_id;
    @if(MESHLET_VIRTUAL_SHADOW_RASTER) {
        (*triangle).level = draw_level(level, instance_id);
    }
    (*triangle).uv_0 = uv_0;
    (*triangle).uv_1 = uv_1;
    (*triangle).uv_2 = uv_2;
    (*triangle).inverse_double_area = 1.0 / triangle_double_area;

    // Triangle gradients
    let w_x = vec3(vertex_1.y - vertex_2.y, vertex_2.y - vertex_0.y, vertex_0.y - vertex_1.y);
    let w_y = vec3(vertex_2.x - vertex_1.x, vertex_0.x - vertex_2.x, vertex_1.x - vertex_0.x);
    let vertices_z = vec3(vertex_0.z, vertex_1.z, vertex_2.z) / triangle_double_area;
    (*triangle).w_x = w_x;
    (*triangle).w_y = w_y;
    (*triangle).vertices_z = vertices_z;
    (*triangle).z_x = dot(vertices_z, w_x);
    (*triangle).z_y = dot(vertices_z, w_y);

    // Bounding box
    var min_x = floor(min3(vertex_0.x, vertex_1.x, vertex_2.x));
    var min_y = floor(min3(vertex_0.y, vertex_1.y, vertex_2.y));
    var max_x = ceil(max3(vertex_0.x, vertex_1.x, vertex_2.x));
    var max_y = ceil(max3(vertex_0.y, vertex_1.y, vertex_2.y));
    min_x = max(min_x, 0.0);
    min_y = max(min_y, 0.0);
    max_x = min(max_x, viewport_size.x - 1.0);
    max_y = min(max_y, viewport_size.y - 1.0);
    (*triangle).min_x = min_x;
    (*triangle).max_x = max_x;
    (*triangle).max_y = max_y;

    // Scanline setup (each row's x interval from the edges, as the opaque raster's wide triangles)
    let edge_012 = -w_x;
    (*triangle).open_edge = edge_012 < vec3(0.0);
    (*triangle).inverse_edge = select(1.0 / edge_012, vec3(1e8), edge_012 == vec3(0.0));

    let starting_pixel = vec2(min_x, min_y) + 0.5;
    (*triangle).w_row = vec3(
        edge_function(vertex_1.xy, vertex_2.xy, starting_pixel),
        edge_function(vertex_2.xy, vertex_0.xy, starting_pixel),
        edge_function(vertex_0.xy, vertex_1.xy, starting_pixel),
    );
    (*triangle).y = min_y;
    begin_row(triangle);
    return true;
}

/// Sets the scan to the first pixel of the current row's x interval.
fn begin_row(triangle: ptr<function, MaskedTriangle>) {
    let w_row = (*triangle).w_row;
    let cross_x = w_row * (*triangle).inverse_edge;
    let open_edge = (*triangle).open_edge;
    let min_x2 = select(vec3(0.0), cross_x, open_edge);
    let max_x2 = select(cross_x, vec3((*triangle).max_x - (*triangle).min_x), open_edge);
    let x0 = ceil(max3(min_x2[0], min_x2[1], min_x2[2]));
    let x1 = min3(max_x2[0], max_x2[1], max_x2[2]);
    (*triangle).w = w_row + (*triangle).w_x * x0;
    (*triangle).x = x0 + (*triangle).min_x;
    (*triangle).x_end = x1 + (*triangle).min_x;
}

/// Moves the scan to the next pixel inside the triangle and describes it; false when the triangle
/// has no more pixels.
fn next_masked_pixel(triangle: ptr<function, MaskedTriangle>, pixel: ptr<function, MaskedPixel>) -> bool {
    loop {
        if (*triangle).y > (*triangle).max_y { return false; }
        if (*triangle).x > (*triangle).x_end {
            (*triangle).y += 1.0;
            (*triangle).w_row += (*triangle).w_y;
            begin_row(triangle);
            continue;
        }
        let x = (*triangle).x;
        let w = (*triangle).w;
        (*triangle).x += 1.0;
        (*triangle).w += (*triangle).w_x;
        // The interval can reach a pixel just outside (as in the opaque raster).
        if min3(w[0], w[1], w[2]) < 0.0 { continue; }

        (*pixel).position = vec2(x, (*triangle).y);
        (*pixel).depth = dot((*triangle).vertices_z, w);

        // Perspective-correct UV: the barycentrics weight UV/w and 1/w. d(uv)/dx follows from the
        // barycentrics' constant screen-space steps (`w_x`, `w_y`) by the quotient rule.
        let inverse_area = (*triangle).inverse_double_area;
        let b = w * inverse_area;
        let b_x = (*triangle).w_x * inverse_area;
        let b_y = (*triangle).w_y * inverse_area;
        let uv_0 = (*triangle).uv_0;
        let uv_1 = (*triangle).uv_1;
        let uv_2 = (*triangle).uv_2;
        let numerator = b[0] * uv_0 + b[1] * uv_1 + b[2] * uv_2;
        let numerator_x = b_x[0] * uv_0 + b_x[1] * uv_1 + b_x[2] * uv_2;
        let numerator_y = b_y[0] * uv_0 + b_y[1] * uv_1 + b_y[2] * uv_2;
        let inverse_q = 1.0 / numerator.z;
        let uv = numerator.xy * inverse_q;
        (*pixel).uv = uv;
        (*pixel).uv_dx = (numerator_x.xy - uv * numerator_x.z) * inverse_q;
        (*pixel).uv_dy = (numerator_y.xy - uv * numerator_y.z) * inverse_q;
        return true;
    }
    return false;
}

/// Writes the pixel's depth into the page under it, if nearer.
@if(MESHLET_VIRTUAL_SHADOW_RASTER)
fn write_masked_pixel(triangle: MaskedTriangle, pixel: MaskedPixel) {
    write_depth(triangle.level, vec2<u32>(pixel.position), pixel.depth);
}

/// Writes the pixel's depth (and cluster and triangle) to the visibility buffer, if nearer.
@if(!MESHLET_VIRTUAL_SHADOW_RASTER)
fn write_masked_pixel(triangle: MaskedTriangle, pixel: MaskedPixel) {
    let depth = bitcast<u32>(pixel.depth);
    @if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
    let visibility = (u64(depth) << 32u) | u64(triangle.packed_ids);
    @else
    let visibility = depth;
    textureAtomicMax(meshlet_visibility_buffer, vec2<u32>(pixel.position), visibility);
}

fn edge_function(a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

fn min3(a: f32, b: f32, c: f32) -> f32 {
    return min(a, min(b, c));
}

fn max3(a: f32, b: f32, c: f32) -> f32 {
    return max(a, max(b, c));
}
