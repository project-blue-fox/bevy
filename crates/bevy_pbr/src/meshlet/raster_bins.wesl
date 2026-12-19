//! Raster bins (Nanite's programmable raster bins): after a cluster cull pass, gives every masked
//! bin a range of `meshlet_raster_clusters` and moves the pass's masked clusters there.
//!
//! The cluster cull counts the masked clusters of each bin and queues them in
//! `meshlet_masked_staging`. `reserve_raster_bins` places the bins one after the other behind this
//! pass's opaque hardware raster clusters (filled from the back of `meshlet_raster_clusters`, after
//! the clusters of earlier passes and views), writes one indirect draw per bin and the scatter's
//! dispatch. `scatter_raster_bins` writes each queued cluster into its bin's range. `fill_counts`
//! then adds the masked clusters to the running total of the hardware raster, so the next pass and
//! view append behind them.

import package::meshlet::bindings::{InstancedOffset, MeshletRasterBins};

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

/// Threads per workgroup of `scatter_raster_bins`.
const SCATTER_WORKGROUP_SIZE = 64u;

/// Index of the hardware raster's slot in `meshlet_previous_raster_counts`.
const HARDWARE = 1u;

@if(MESHLET_RESERVE_RASTER_BINS)
struct Constants { bin_count: u32, max_workgroups_per_dimension: u32 }
@if(MESHLET_RESERVE_RASTER_BINS) {
var<immediate> constants: Constants;

@group(0) @binding(0) var<storage, read> meshlet_hardware_raster_indirect_args: DrawIndirectArgs;
@group(0) @binding(1) var<storage, read> meshlet_previous_raster_counts: array<u32>;
@group(0) @binding(2) var<storage, read_write> meshlet_raster_bins: MeshletRasterBins;
@group(0) @binding(3) var<storage, read_write> meshlet_masked_raster_args: array<DrawIndirectArgs>;
@group(0) @binding(4) var<storage, read_write> meshlet_scatter_raster_bins_dispatch: DispatchIndirectArgs;
}

/// One thread: a running sum over the bins (a few dozen at most, one per mask shader and material
/// bind group).
@if(MESHLET_RESERVE_RASTER_BINS)
@compute
@workgroup_size(1, 1, 1)
fn reserve_raster_bins() {
    let start = meshlet_previous_raster_counts[HARDWARE] + meshlet_hardware_raster_indirect_args.instance_count;
    var offset = start;
    for (var bin = 1u; bin < constants.bin_count; bin++) {
        // Only written clusters were counted (`queue_write_fits` in the cluster cull).
        let count = atomicExchange(&meshlet_raster_bins.bins[bin].count, 0u);
        meshlet_raster_bins.bins[bin].offset = offset;
        atomicStore(&meshlet_raster_bins.bins[bin].cursor, offset);
        meshlet_masked_raster_args[bin] = DrawIndirectArgs(128u * 3u, count, 0u, 0u);
        offset += count;
    }
    let total = offset - start;
    meshlet_raster_bins.masked_total = total;
    atomicStore(&meshlet_raster_bins.staging_count, 0u);

    let workgroups = (total + SCATTER_WORKGROUP_SIZE - 1u) / SCATTER_WORKGROUP_SIZE;
    let x = min(workgroups, constants.max_workgroups_per_dimension);
    var y = 1u;
    if x > 0u {
        y = (workgroups + x - 1u) / x;
    }
    meshlet_scatter_raster_bins_dispatch = DispatchIndirectArgs(x, y, 1u);
}

@if(MESHLET_SCATTER_RASTER_BINS)
struct Constants { rightmost_slot: u32 }
@if(MESHLET_SCATTER_RASTER_BINS) {
var<immediate> constants: Constants;

@group(0) @binding(0) var<storage, read> meshlet_masked_staging: array<InstancedOffset>;
@group(0) @binding(1) var<storage, read> meshlet_instance_raster_bins: array<u32>;
@group(0) @binding(2) var<storage, read_write> meshlet_raster_bins: MeshletRasterBins;
@group(0) @binding(3) var<storage, read_write> meshlet_raster_clusters: array<InstancedOffset>;
@group(0) @binding(4) var<storage, read_write> meshlet_capacity_stats: array<atomic<u32>, 9>;
}

// As `queue_write_fits` in `bindings.wesl` (`CAPACITY_REFUSED_WRITES` 0, `CAPACITY_RASTER_BACK` 7).
@if(MESHLET_SCATTER_RASTER_BINS)
fn raster_back_write_fits(slot: u32) -> bool {
    atomicMax(&meshlet_capacity_stats[7u], slot + 1u);
    let fits = slot <= constants.rightmost_slot;
    if !fits {
        atomicAdd(&meshlet_capacity_stats[0u], 1u);
    }
    return fits;
}

@if(MESHLET_SCATTER_RASTER_BINS)
@compute
@workgroup_size(64, 1, 1)
fn scatter_raster_bins(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local_invocation_index: u32,
) {
    let staging_slot = (workgroup_id.y * num_workgroups.x + workgroup_id.x) * SCATTER_WORKGROUP_SIZE
        + local_invocation_index;
    if staging_slot >= meshlet_raster_bins.masked_total { return; }

    let cluster = meshlet_masked_staging[staging_slot];
    let bin = meshlet_instance_raster_bins[cluster.instance_id];
    let slot = atomicAdd(&meshlet_raster_bins.bins[bin].cursor, 1u);
    // A slot past the end is drawn as nothing by the masked raster's vertex shader.
    if raster_back_write_fits(slot) {
        meshlet_raster_clusters[constants.rightmost_slot - slot] = cluster;
    }
}
