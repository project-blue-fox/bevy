//! For compute passes that write meshlet instances (`instance_producers.rs`): the instance buffers with
//! the producer's slots, and the functions that fill one. Bind the range's bind group as group 1.
//!
//! A pass writes `count` instances (at most `producer_range.slots`), calls `hide_meshlet_instance` for
//! the indices from `count` to the end of its last 128, and stores `meshlet_dispatch_args(count)` in the
//! range's dispatch arguments. All of it every frame: a range may move.

import package::meshlet::bindings::{MeshletInstanceAabb, INSTANCE_NOT_DRAWN};
import package::render::mesh_types::{
    Mesh,
    MESH_FLAGS_MESHLET_CULL_FRONT_BIT,
    MESH_FLAGS_MESHLET_TWO_SIDED_BIT,
    MESH_FLAGS_SHADOW_RECEIVER_BIT,
    MESH_FLAGS_SIGN_DETERMINANT_MODEL_3X3_BIT,
    MESH_FLAGS_VSM_DYNAMIC_BIT,
};

struct ProducerRange {
    /// The instance slot of the producer's index 0.
    first_instance: u32,
    /// How many instances it may write.
    slots: u32,
    /// The device's `max_compute_workgroups_per_dimension`.
    dispatch_width: u32,
    padding: u32,
}

@group(1) @binding(0) var<uniform> producer_range: ProducerRange;
@group(1) @binding(1) var<storage, read_write> producer_instance_uniforms: array<Mesh>;
@group(1) @binding(2) var<storage, read_write> producer_instance_aabbs: array<MeshletInstanceAabb>;
@group(1) @binding(3) var<storage, read_write> producer_instance_material_ids: array<u32>;
@group(1) @binding(4) var<storage, read_write> producer_instance_raster_bins: array<u32>;
@group(1) @binding(5) var<storage, read_write> producer_instance_stand_in_groups: array<u32>;
@group(1) @binding(6) var<storage, read_write> producer_instance_bvh_root_nodes: array<u32>;

/// Writes instance `index` of the producer: the mesh and material of the template in `template_slot` at
/// `world_from_local` (transposed, as `Mesh::world_from_local`: three rows), which was at
/// `previous_world_from_local` in the last frame. It is visible, casts and receives shadows as the
/// template would.
fn write_meshlet_instance(
    index: u32,
    template_slot: u32,
    world_from_local: mat3x4<f32>,
    previous_world_from_local: mat3x4<f32>,
) {
    write_meshlet_instance_of(index, template_slot, template_slot, world_from_local, previous_world_from_local);
}

/// As `write_meshlet_instance`, but visible and casting as the entity in `owner_slot`.
fn write_meshlet_instance_of(
    index: u32,
    template_slot: u32,
    owner_slot: u32,
    world_from_local: mat3x4<f32>,
    previous_world_from_local: mat3x4<f32>,
) {
    if index >= producer_range.slots { return; }
    let slot = producer_range.first_instance + index;

    // The material slot, the face flags and the rest are the template's.
    var mesh = producer_instance_uniforms[template_slot];
    let m = world_from_local;
    mesh.world_from_local = m;
    mesh.previous_world_from_local = previous_world_from_local;

    // The inverse transpose: the cofactors (by rows, as `m`) over the determinant.
    let c0 = cross(m[1].xyz, m[2].xyz);
    let c1 = cross(m[2].xyz, m[0].xyz);
    let c2 = cross(m[0].xyz, m[1].xyz);
    let determinant = dot(m[0].xyz, c0);
    let r0 = c0 / determinant;
    let r1 = c1 / determinant;
    let r2 = c2 / determinant;
    mesh.local_from_world_transpose_a = mat2x4(
        vec4(r0.x, r1.x, r2.x, r0.y),
        vec4(r1.y, r2.y, r0.z, r1.z),
    );
    mesh.local_from_world_transpose_b = r2.z;

    let owner_flags = producer_instance_uniforms[owner_slot].flags;
    var flags = mesh.flags & (MESH_FLAGS_MESHLET_CULL_FRONT_BIT | MESH_FLAGS_MESHLET_TWO_SIDED_BIT);
    flags |= mesh.flags & owner_flags & MESH_FLAGS_SHADOW_RECEIVER_BIT;
    flags |= owner_flags & MESH_FLAGS_VSM_DYNAMIC_BIT;
    if determinant > 0.0 {
        flags |= MESH_FLAGS_SIGN_DETERMINANT_MODEL_3X3_BIT;
    }
    mesh.flags = flags;
    producer_instance_uniforms[slot] = mesh;

    var aabb = producer_instance_aabbs[template_slot];
    aabb.visibility_slot = owner_slot;
    producer_instance_aabbs[slot] = aabb;
    producer_instance_material_ids[slot] = producer_instance_material_ids[template_slot];
    producer_instance_raster_bins[slot] = producer_instance_raster_bins[template_slot];
    producer_instance_bvh_root_nodes[slot] = producer_instance_bvh_root_nodes[template_slot];
    let own_group = producer_instance_stand_in_groups[owner_slot];
    producer_instance_stand_in_groups[slot] =
        select(producer_instance_stand_in_groups[template_slot], own_group, own_group != 0u);
}

/// Keeps instance `index` of the producer from being drawn. The views look at whole groups of 128, and
/// the slots past the last instance hold older ones.
fn hide_meshlet_instance(index: u32) {
    if index >= producer_range.slots { return; }
    producer_instance_aabbs[producer_range.first_instance + index].visibility_slot = INSTANCE_NOT_DRAWN;
}

/// What a range's dispatch arguments must hold for the views to look at its first `count` instances:
/// workgroups of 128, in rows past `dispatch_width`. Also the workgroups of a pass that writes one
/// instance per thread, 128 threads each (`linear_workgroup` in `cull_shared.wesl` numbers them).
fn meshlet_dispatch_args(count: u32, dispatch_width: u32) -> vec3<u32> {
    let workgroups = (count + 127u) / 128u;
    return vec3(min(workgroups, dispatch_width), (workgroups + dispatch_width - 1u) / dispatch_width, 1u);
}
