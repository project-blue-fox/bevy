import package::meshlet::bindings::{
    InstancedOffset,
    MeshletAabb,
    INSTANCE_NOT_DRAWN,
    constants,
    meshlet_view_instance_visibility,
    meshlet_instance_aabbs,
    meshlet_instance_bvh_root_nodes,
    meshlet_bvh_cull_count_write,
    meshlet_bvh_cull_dispatch,
    meshlet_bvh_cull_queue,
    meshlet_second_pass_instance_count,
    meshlet_second_pass_instance_dispatch,
    meshlet_second_pass_instance_candidates,
    queue_write_fits,
    CAPACITY_INSTANCE_CANDIDATES,
    CAPACITY_BVH_FRONT,
};
import package::meshlet::cull_shared::{
    aabb_in_frustum,
    aabb_within_range,
    dispatch_x,
    dispatch_rows,
    linear_workgroup,
    should_occlusion_cull_aabb,
};

fn instance_count() -> u32 {
    @if(MESHLET_FIRST_CULLING_PASS)
    return constants.scene_instance_count;
    @else
    return meshlet_second_pass_instance_count;
}

fn map_instance_id(id: u32) -> u32 {
    @if(MESHLET_FIRST_CULLING_PASS)
    return constants.first_instance + id;
    @else
    return meshlet_second_pass_instance_candidates[id];
}

fn should_cull_instance(visibility_slot: u32) -> bool {
    if visibility_slot == INSTANCE_NOT_DRAWN { return true; }
    let index = visibility_slot >> 5u;
    let bit_offset = visibility_slot & 31u;
    let packed_visibility = meshlet_view_instance_visibility[index];
    return bool(extractBits(packed_visibility, bit_offset, 1u));
}

@compute
@workgroup_size(128, 1, 1) // 1 instance per thread
fn cull_instances(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
) {
    // Calculate the instance ID for this thread (2D past the workgroup limit, see cull_shared.wesl)
    let dispatch_id = linear_workgroup(workgroup_id, num_workgroups) * 128u + local_invocation_index;
    if dispatch_id >= instance_count() { return; }
    @if(!MESHLET_FIRST_CULLING_PASS)
    if dispatch_id >= arrayLength(&meshlet_second_pass_instance_candidates) { return; }

    let instance_id = map_instance_id(dispatch_id);
    let instance_aabb = meshlet_instance_aabbs[instance_id];
    let aabb = MeshletAabb(instance_aabb.center, instance_aabb.half_extent);

    // Visibility and frustum cull, but only in the first pass
    @if(MESHLET_FIRST_CULLING_PASS)
    if should_cull_instance(instance_aabb.visibility_slot) || !aabb_in_frustum(aabb, instance_id) { return; }
    @if(MESHLET_FIRST_CULLING_PASS)
    if constants.range > 0.0 && !aabb_within_range(aabb, instance_id, constants.range) { return; }

    // If we pass, try occlusion culling
    // If this instance was occluded, push it to the second pass to check against this frame's HZB
    if should_occlusion_cull_aabb(aabb, instance_id) {
@if(MESHLET_FIRST_CULLING_PASS) {
        let id = atomicAdd(&meshlet_second_pass_instance_count, 1u);
        if queue_write_fits(id < arrayLength(&meshlet_second_pass_instance_candidates), CAPACITY_INSTANCE_CANDIDATES, id + 1u) {
            meshlet_second_pass_instance_candidates[id] = instance_id;
        }
        if ((id & 127u) == 0u) {
            let workgroups = (id >> 7u) + 1u;
            atomicMax(&meshlet_second_pass_instance_dispatch.x, dispatch_x(workgroups, constants.dispatch_width));
            if workgroups > constants.dispatch_width {
                atomicMax(&meshlet_second_pass_instance_dispatch.y, dispatch_rows(workgroups, constants.dispatch_width));
            }
        }
}
        return;
    }

    // If we pass, push the instance's root node to BVH cull
    let root_node = meshlet_instance_bvh_root_nodes[instance_id];
    let id = atomicAdd(&meshlet_bvh_cull_count_write, 1u);
    if queue_write_fits(id < arrayLength(&meshlet_bvh_cull_queue), CAPACITY_BVH_FRONT, id + 1u) {
        meshlet_bvh_cull_queue[id] = InstancedOffset(instance_id, root_node);
    }
    if ((id & 15u) == 0u) {
        let workgroups = (id >> 4u) + 1u;
        atomicMax(&meshlet_bvh_cull_dispatch.x, dispatch_x(workgroups, constants.dispatch_width));
        if workgroups > constants.dispatch_width {
            atomicMax(&meshlet_bvh_cull_dispatch.y, dispatch_rows(workgroups, constants.dispatch_width));
        }
    }
}
