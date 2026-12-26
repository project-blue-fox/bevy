//! The masked raster bins of a virtual shadow map's meshlet chain (`raster_bins.wesl` is the per-view
//! chain's): after the cluster cull, gives every masked bin its ranges of the chain's own
//! `raster_clusters` and moves the queued masked clusters there.
//!
//! `virtual_shadow_cull.wesl` queues the masked clusters of every clipmap level in `masked_staging`
//! (`queue_masked_cluster`) and counts them per bin and raster. `prepare_raster` then cuts the opaque
//! ranges so that they do not overlap: software clusters from the front, hardware clusters from the back.
//! `reserve_masked_bins` hands out what is left between them, bin by bin, so no range ever overlaps
//! another; clusters without a slot count as dropped, as the chain's opaque ones.
//! `scatter_masked_bins` writes each queued cluster into its bin's range, still with its clipmap level in
//! the top bits of `instance_id`, and the pages a hardware cluster has to cover into `raster_rects`.

import package::meshlet::bindings::{InstancedOffset, MeshletRasterBins, MASKED_SOFTWARE_RASTER_BIT};
import package::meshlet::virtual_shadow_pages::INSTANCE_MASK;

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
}

/// Threads per workgroup of `scatter_masked_bins`.
const SCATTER_WORKGROUP_SIZE = 64u;

/// Words of the chain's `CullState` (`virtual_shadow_cull.wesl`).
const STATE_DROPPED = 3u;
const STATE_HARDWARE_COUNT = 17u;
const STATE_CLUSTERS = 22u;
const STATE_WINDOW_DROPPED = 24u;
const STATE_MASKED_SOFTWARE = 26u;

struct Constants {
    bin_count: u32,
    rightmost_slot: u32,
    /// The device's `max_compute_workgroups_per_dimension`.
    dispatch_width: u32,
}
var<immediate> constants: Constants;

@group(0) @binding(0) var<storage, read_write> masked_bins: MeshletRasterBins;
@group(0) @binding(1) var<storage, read> instance_raster_bins: array<u32>;
@group(0) @binding(2) var<storage, read> masked_staging: array<InstancedOffset>;
@group(0) @binding(3) var<storage, read_write> raster_clusters: array<InstancedOffset>;
/// The pages each queued hardware cluster has to cover, by its slot of `masked_staging`.
@group(0) @binding(4) var<storage, read> masked_rects: array<vec2<u32>>;
/// The same by the cluster's place from the right end of `raster_clusters`, behind the opaque ones'.
@group(0) @binding(5) var<storage, read_write> raster_rects: array<vec2<u32>>;

/// A packed rectangle around every page a level can have (`pack_rect` in `virtual_shadow_cull.wesl`).
const ALL_PAGES = vec2(0u, 0xFFFFFFFFu);

@group(1) @binding(0) var<storage, read_write> state: array<atomic<u32>, 27>;
@group(1) @binding(1) var<storage, read> software_count: u32;
@group(1) @binding(2) var<storage, read_write> draw_args: array<DrawIndirectArgs>;
@group(1) @binding(3) var<storage, read_write> software_args: array<DispatchIndirectArgs>;
@group(1) @binding(4) var<storage, read_write> scatter_dispatch: DispatchIndirectArgs;

/// A dispatch of `workgroups` workgroups within the per-dimension limit (2D past it); the shader skips
/// the workgroups at or past the count.
fn dispatch_2d(workgroups: u32) -> DispatchIndirectArgs {
    let x = min(workgroups, constants.dispatch_width);
    var y = 1u;
    if x > 0u {
        y = (workgroups + x - 1u) / x;
    }
    return DispatchIndirectArgs(x, y, 1u);
}

/// One thread: a running sum over the bins.
@compute
@workgroup_size(1, 1, 1)
fn reserve_masked_bins() {
    // `prepare_raster` left these two at most as large together as the list.
    var software_offset = software_count;
    var offset = atomicLoad(&state[STATE_HARDWARE_COUNT]);
    var free = constants.rightmost_slot + 1u - software_offset - offset;
    var queued = 0u;
    var kept = 0u;
    var software_kept = 0u;
    for (var bin = 1u; bin < constants.bin_count; bin += 1u) {
        let bin_software = atomicLoad(&masked_bins.bins[bin].software_count);
        let software_total = min(bin_software, free);
        free -= software_total;
        masked_bins.bins[bin].software_offset = software_offset;
        masked_bins.bins[bin].software_total = software_total;
        atomicStore(&masked_bins.bins[bin].software_cursor, software_offset);
        // One workgroup per cluster, as the opaque software raster.
        software_args[bin] = dispatch_2d(software_total);
        software_offset += software_total;

        let bin_hardware = atomicLoad(&masked_bins.bins[bin].count);
        let total = min(bin_hardware, free);
        free -= total;
        masked_bins.bins[bin].offset = offset;
        masked_bins.bins[bin].total = total;
        atomicStore(&masked_bins.bins[bin].cursor, offset);
        draw_args[bin] = DrawIndirectArgs(128u * 3u, total, 0u, 0u);
        offset += total;

        queued += bin_software + bin_hardware;
        kept += software_total + total;
        software_kept += software_total;
    }
    masked_bins.masked_total = queued;
    atomicAdd(&state[STATE_DROPPED], queued - kept);
    atomicAdd(&state[STATE_WINDOW_DROPPED], queued - kept);
    atomicAdd(&state[STATE_CLUSTERS], kept);
    atomicStore(&state[STATE_MASKED_SOFTWARE], software_kept);
    // Every queued cluster, also those that find their bin's range full.
    scatter_dispatch = dispatch_2d((queued + SCATTER_WORKGROUP_SIZE - 1u) / SCATTER_WORKGROUP_SIZE);
}

@compute
@workgroup_size(64, 1, 1)
fn scatter_masked_bins(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
) {
    let staging_slot = (workgroup_id.y * num_workgroups.x + workgroup_id.x) * SCATTER_WORKGROUP_SIZE
        + local_invocation_index;
    if staging_slot >= masked_bins.masked_total { return; }

    let queued = masked_staging[staging_slot];
    let cluster = InstancedOffset(queued.instance_id, queued.offset & ~MASKED_SOFTWARE_RASTER_BIT);
    let bin = instance_raster_bins[queued.instance_id & INSTANCE_MASK];
    if (queued.offset & MASKED_SOFTWARE_RASTER_BIT) != 0u {
        let slot = atomicAdd(&masked_bins.bins[bin].software_cursor, 1u);
        if slot < masked_bins.bins[bin].software_offset + masked_bins.bins[bin].software_total {
            raster_clusters[slot] = cluster;
        }
    } else {
        let slot = atomicAdd(&masked_bins.bins[bin].cursor, 1u);
        if slot < masked_bins.bins[bin].offset + masked_bins.bins[bin].total {
            raster_clusters[constants.rightmost_slot - slot] = cluster;
            if slot < arrayLength(&raster_rects) {
                var rect = ALL_PAGES;
                if staging_slot < arrayLength(&masked_rects) {
                    rect = masked_rects[staging_slot];
                }
                raster_rects[slot] = rect;
            }
        }
    }
}
