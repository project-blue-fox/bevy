import package::meshlet::bindings::{
    InstancedOffset,
    get_aabb,
    get_aabb_error,
    get_aabb_child_offset,
    CLOSED_LEAF,
    MeshletAabb,
    request_priority,
    constants,
    meshlet_capacity_stats,
    meshlet_bvh_nodes,
    meshlet_bvh_cull_count_read,
    meshlet_bvh_cull_count_write,
    meshlet_bvh_cull_dispatch,
    meshlet_bvh_cull_queue,
    meshlet_meshlet_cull_count_early,
    meshlet_meshlet_cull_count_late,
    meshlet_meshlet_cull_dispatch_early,
    meshlet_meshlet_cull_dispatch_late,
    meshlet_meshlet_cull_queue,
    meshlet_second_pass_bvh_count,
    meshlet_second_pass_bvh_dispatch,
    meshlet_second_pass_bvh_queue,
    queue_write_fits,
    CAPACITY_BVH_FRONT,
    CAPACITY_BVH_BACK,
    CAPACITY_CLUSTER_CULL_FRONT,
    CAPACITY_CLUSTER_CULL_BACK,
};
import package::meshlet::cull_shared::{
    lod_error_pixels,
    dispatch_x,
    dispatch_rows,
    linear_workgroup,
    aabb_in_frustum,
    should_occlusion_cull_aabb,
};

/// Whether an occluded box stays hidden when it is grown by the group's parent error. What stands in
/// for a group that is not resident lies within that error of it, so it cannot hide the grown box and
/// with it the group's own request.
fn hidden_by_more_than(aabb: MeshletAabb, parent_error: f32, instance_id: u32) -> bool {
    let grown = MeshletAabb(aabb.center, aabb.half_extent + vec3(parent_error));
    return should_occlusion_cull_aabb(grown, instance_id);
}

/// Raises the request of a leaf slot to the priority of its parent error (`requests.rs`).
fn request_page(slot: u32, parent_pixels: f32) {
    let word = constants.requests_first + slot;
    if word >= arrayLength(&meshlet_capacity_stats) { return; }
    let priority = request_priority(parent_pixels / max(constants.lod_error_pixels, 1.0e-6), constants.priority_one);
    // Read first: most requests of a slot are not above the ones before them.
    if atomicLoad(&meshlet_capacity_stats[word]) < priority {
        atomicMax(&meshlet_capacity_stats[word], priority);
    }
}

@compute
@workgroup_size(128, 1, 1) // 8 threads per node, 16 nodes per workgroup
fn cull_bvh(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
) {
    // Calculate the queue ID for this thread (2D past the workgroup limit, see cull_shared.wesl)
    let dispatch_id = linear_workgroup(workgroup_id, num_workgroups) * 128u + local_invocation_index;
    var node = dispatch_id >> 3u;
    let subnode = dispatch_id & 7u;
    if node >= meshlet_bvh_cull_count_read[constants.level] { return; }

    // A count past the queue's capacity (its writes were refused) reads nothing; from the back the
    // index wraps around.
    if node > constants.rightmost_slot { return; }
    node = select(node, constants.rightmost_slot - node, constants.read_from_front == 0u);
    let instanced_offset = meshlet_bvh_cull_queue[node];
    let instance_id = instanced_offset.instance_id;
    let bvh_node = &meshlet_bvh_nodes[instanced_offset.offset];

    var aabb_error_offset = (*bvh_node).aabbs[subnode];
    let aabb = get_aabb(&aabb_error_offset);
    let parent_error = get_aabb_error(&aabb_error_offset);
    let lod_sphere = (*bvh_node).lod_bounds[subnode];

    let parent_pixels = lod_error_pixels(lod_sphere, parent_error, instance_id);
    // Error and frustum cull, in both passes
    if parent_pixels < constants.lod_error_pixels || !aabb_in_frustum(aabb, instance_id) { return; }

    let child_offset = get_aabb_child_offset(&aabb_error_offset);
    let index = subnode >> 2u;
    let bit_offset = subnode & 3u;
    let packed_child_count = (*bvh_node).child_counts[index];
    let child_count = extractBits(packed_child_count, bit_offset * 8u, 8u);
    var value = InstancedOffset(instance_id, child_offset);

    let occluded = should_occlusion_cull_aabb(aabb, instance_id);
    // A leaf: its group is wanted, resident or not.
    if child_count != 255u {
        if !occluded || !hidden_by_more_than(aabb, parent_error, instance_id) {
            request_page(instanced_offset.offset * 8u + subnode, parent_pixels);
        }
        // A group whose page is not resident: the coarser clusters made from it are drawn instead.
        if (child_offset & CLOSED_LEAF) != 0u { return; }
    }

    // An inner node that only the coarse stand-ins of its groups may hide is descended all the same, or the
    // groups under it would never ask for their pages. Its error is the largest of theirs.
    var descend = false;
    @if(!MESHLET_FIRST_CULLING_PASS)
    if occluded && child_count == 255u {
        descend = !hidden_by_more_than(aabb, parent_error, instance_id);
    }

    // If we pass, try occlusion culling
    // If this node was occluded, push it's children to the second pass to check against this frame's HZB
    if occluded && !descend {
        @if(MESHLET_FIRST_CULLING_PASS)
        if child_count == 255u {
            let id = atomicAdd(&meshlet_second_pass_bvh_count, 1u);
            if queue_write_fits(id < arrayLength(&meshlet_second_pass_bvh_queue), CAPACITY_BVH_FRONT, id + 1u) {
                meshlet_second_pass_bvh_queue[id] = value;
            }
            if ((id & 15u) == 0u) {
                let workgroups = (id >> 4u) + 1u;
                atomicMax(&meshlet_second_pass_bvh_dispatch.x, dispatch_x(workgroups, constants.dispatch_width));
                if workgroups > constants.dispatch_width {
                    atomicMax(&meshlet_second_pass_bvh_dispatch.y, dispatch_rows(workgroups, constants.dispatch_width));
                }
            }
        } else {
            let base = atomicAdd(&meshlet_meshlet_cull_count_late, child_count);
            // From the back: slots rightmost_slot - base down to rightmost_slot - base - child_count + 1.
            if queue_write_fits(base + child_count <= constants.rightmost_slot + 1u, CAPACITY_CLUSTER_CULL_BACK, base + child_count) {
                let start = constants.rightmost_slot - base;
                // Counted down from `start`; `start - child_count` wraps around for the last slot.
                for (var k = 0u; k < child_count; k++) {
                    meshlet_meshlet_cull_queue[start - k] = value;
                    value.offset += 1u;
                }
            }
            let workgroups = (base + child_count + 127u) >> 7u;
            atomicMax(&meshlet_meshlet_cull_dispatch_late.x, dispatch_x(workgroups, constants.dispatch_width));
            if workgroups > constants.dispatch_width {
                atomicMax(&meshlet_meshlet_cull_dispatch_late.y, dispatch_rows(workgroups, constants.dispatch_width));
            }
        }
        return;
    }

    // If we pass, push the children to the next BVH cull
    if child_count == 255u {
        let id = atomicAdd(&meshlet_bvh_cull_count_write[constants.level + 1u], 1u);
        let index = select(constants.rightmost_slot - id, id, constants.read_from_front == 0u);
        let side = select(CAPACITY_BVH_BACK, CAPACITY_BVH_FRONT, constants.read_from_front == 0u);
        if queue_write_fits(id <= constants.rightmost_slot, side, id + 1u) {
            meshlet_bvh_cull_queue[index] = value;
        }
        if ((id & 15u) == 0u) {
            let workgroups = (id >> 4u) + 1u;
            atomicMax(&meshlet_bvh_cull_dispatch[constants.level + 1u].x, dispatch_x(workgroups, constants.dispatch_width));
            if workgroups > constants.dispatch_width {
                atomicMax(&meshlet_bvh_cull_dispatch[constants.level + 1u].y, dispatch_rows(workgroups, constants.dispatch_width));
            }
        }
    } else {
@if(MESHLET_FIRST_CULLING_PASS) {
        let base = atomicAdd(&meshlet_meshlet_cull_count_early, child_count);
        let end = base + child_count;
        if queue_write_fits(end <= constants.rightmost_slot + 1u, CAPACITY_CLUSTER_CULL_FRONT, end) {
            for (var i = base; i < end; i++) {
                meshlet_meshlet_cull_queue[i] = value;
                value.offset += 1u;
            }
        }
        let workgroups = (end + 127u) >> 7u;
        atomicMax(&meshlet_meshlet_cull_dispatch_early.x, dispatch_x(workgroups, constants.dispatch_width));
        if workgroups > constants.dispatch_width {
            atomicMax(&meshlet_meshlet_cull_dispatch_early.y, dispatch_rows(workgroups, constants.dispatch_width));
        }
} @else {
        let base = atomicAdd(&meshlet_meshlet_cull_count_late, child_count);
        if queue_write_fits(base + child_count <= constants.rightmost_slot + 1u, CAPACITY_CLUSTER_CULL_BACK, base + child_count) {
            let start = constants.rightmost_slot - base;
            // Counted down from `start`; `start - child_count` wraps around for the last slot.
            for (var k = 0u; k < child_count; k++) {
                meshlet_meshlet_cull_queue[start - k] = value;
                value.offset += 1u;
            }
        }
        let workgroups = (base + child_count + 127u) >> 7u;
        atomicMax(&meshlet_meshlet_cull_dispatch_late.x, dispatch_x(workgroups, constants.dispatch_width));
        if workgroups > constants.dispatch_width {
            atomicMax(&meshlet_meshlet_cull_dispatch_late.y, dispatch_rows(workgroups, constants.dispatch_width));
        }
}
    }
}
