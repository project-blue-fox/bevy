import package::meshlet::bindings::{
    InstancedOffset,
    get_aabb,
    get_aabb_error,
    constants,
    view,
    meshlet_instance_uniforms,
    meshlet_cull_data,
    meshlet_software_raster_indirect_args,
    meshlet_hardware_raster_indirect_args,
    meshlet_previous_raster_counts,
    meshlet_raster_clusters,
    meshlet_meshlet_cull_count_read,
    meshlet_meshlet_cull_count_write,
    meshlet_meshlet_cull_dispatch,
    meshlet_meshlet_cull_queue,
    meshlet_instance_raster_bins,
    meshlet_raster_bins,
    meshlet_masked_staging,
    queue_write_fits,
    CAPACITY_CLUSTER_CULL_BACK,
    CAPACITY_RASTER,
    CAPACITY_MASKED_STAGING,
    MASKED_SOFTWARE_RASTER_BIT,
};
import package::meshlet::cull_shared::{
    ScreenAabb,
    dispatch_x,
    dispatch_rows,
    linear_workgroup,
    project_aabb,
    lod_error_is_imperceptible,
    aabb_in_frustum,
    should_occlusion_cull_aabb,
};
import bevy_render::maths::affine3_to_square;

@compute
@workgroup_size(128, 1, 1) // 1 cluster per thread
fn cull_clusters(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
) {
    // 2D past the workgroup limit, see cull_shared.wesl
    let dispatch_id = linear_workgroup(workgroup_id, num_workgroups) * 128u + local_invocation_index;
    if dispatch_id >= meshlet_meshlet_cull_count_read { return; }
    // A count past the queue's capacity (its writes were refused) reads nothing.
    if dispatch_id > constants.rightmost_slot { return; }

    @if(MESHLET_FIRST_CULLING_PASS)
    let meshlet_id = dispatch_id;
    @else
    let meshlet_id = constants.rightmost_slot - dispatch_id;
    let instanced_offset = meshlet_meshlet_cull_queue[meshlet_id];
    let instance_id = instanced_offset.instance_id;
    let cull_data = &meshlet_cull_data[instanced_offset.offset];
    var aabb_error_offset = (*cull_data).aabb;
    let aabb = get_aabb(&aabb_error_offset);
    let error = get_aabb_error(&aabb_error_offset);
    let lod_sphere = (*cull_data).lod_group_sphere;

    let is_imperceptible = lod_error_is_imperceptible(lod_sphere, error, instance_id, constants.lod_error_pixels);
    // Error and frustum cull, in both passes
    if !is_imperceptible || !aabb_in_frustum(aabb, instance_id) { return; }

    // If we pass, try occlusion culling
    // If this node was occluded, push it's children to the second pass to check against this frame's HZB
    if should_occlusion_cull_aabb(aabb, instance_id) {
@if(MESHLET_FIRST_CULLING_PASS) {
        let id = atomicAdd(&meshlet_meshlet_cull_count_write, 1u);
        let value = InstancedOffset(instance_id, instanced_offset.offset);
        if queue_write_fits(id <= constants.rightmost_slot, CAPACITY_CLUSTER_CULL_BACK, id + 1u) {
            meshlet_meshlet_cull_queue[constants.rightmost_slot - id] = value;
        }
        if ((id & 127u) == 0) {
            let workgroups = (id >> 7u) + 1u;
            atomicMax(&meshlet_meshlet_cull_dispatch.x, dispatch_x(workgroups, constants.dispatch_width));
            if workgroups > constants.dispatch_width {
                atomicMax(&meshlet_meshlet_cull_dispatch.y, dispatch_rows(workgroups, constants.dispatch_width));
            }
        }
}
        return;
    }

    // Check how big the cluster is in screen space
    let world_from_local = affine3_to_square(meshlet_instance_uniforms[instance_id].world_from_local);
    let clip_from_local  = view.clip_from_world * world_from_local;
    let projection = view.clip_from_world;
    var near: f32;
    if projection[3][3] == 1.0 {
        near = projection[3][2] / projection[2][2];
    } else {
        near = projection[3][2];
    }
    var screen_aabb = ScreenAabb(vec3<f32>(0.0), vec3<f32>(0.0));
    var sw_raster = project_aabb(clip_from_local, near, aabb, &screen_aabb);
    if sw_raster {
        let aabb_size = (screen_aabb.max.xy - screen_aabb.min.xy) * view.main_pass_viewport.zw;
        sw_raster = all(aabb_size <= vec2<f32>(64.0));
    }

    if !raster_slot_left() { return; }

    // A cluster of a masked material (raster bin 1 and up) goes to its bin's software or hardware
    // raster by the same size test: queued here and counted per bin and raster, it gets its slot in
    // `meshlet_raster_clusters` once the counts of the pass are known (`raster_bins.wesl`). Bin 0
    // (opaque) goes on below.
    let raster_bin = meshlet_instance_raster_bins[instance_id];
    if raster_bin != 0u {
        let staging_slot = atomicAdd(&meshlet_raster_bins.staging_count, 1u);
        if queue_write_fits(staging_slot < constants.masked_staging_slots, CAPACITY_MASKED_STAGING, staging_slot + 1u) {
            let flag = select(0u, MASKED_SOFTWARE_RASTER_BIT, sw_raster);
            meshlet_masked_staging[staging_slot] = InstancedOffset(instance_id | flag, instanced_offset.offset);
            if sw_raster {
                atomicAdd(&meshlet_raster_bins.bins[raster_bin].software_count, 1u);
            } else {
                atomicAdd(&meshlet_raster_bins.bins[raster_bin].count, 1u);
            }
        }
        return;
    }

    // Within the list: `raster_slot_left` counted both ends.
    var buffer_slot: u32;
    if sw_raster {
        // Append this cluster to the list for software rasterization
        buffer_slot = atomicAdd(&meshlet_software_raster_indirect_args.x, 1u);
        buffer_slot += meshlet_previous_raster_counts[0];
    } else {
        // Append this cluster to the list for hardware rasterization
        buffer_slot = atomicAdd(&meshlet_hardware_raster_indirect_args.instance_count, 1u);
        buffer_slot += meshlet_previous_raster_counts[1];
        buffer_slot = constants.rightmost_slot - buffer_slot;
    }
    meshlet_raster_clusters[buffer_slot] = InstancedOffset(instance_id, instanced_offset.offset);
}

/// Whether `meshlet_raster_clusters` has a slot left for one more cluster of this pass. Software raster
/// clusters fill it from the front, hardware ones from the back, and the masked bins' ranges lie between
/// them, so one count over both ends decides, and no range can reach into another: neither in this pass
/// nor into clusters of earlier passes and views, which the material passes still read. The camera's
/// first `rightmost_slot + 1` requests get the slots; an excess cluster is not drawn and counts as a
/// refused queue write.
fn raster_slot_left() -> bool {
    let slot = meshlet_previous_raster_counts[2] + atomicAdd(&meshlet_raster_bins.raster_requests, 1u);
    return queue_write_fits(slot <= constants.rightmost_slot, CAPACITY_RASTER, slot + 1u);
}
