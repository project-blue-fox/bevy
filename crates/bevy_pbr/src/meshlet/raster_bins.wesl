//! Raster bins (Nanite's programmable raster bins): after a cluster cull pass, gives every masked
//! bin its ranges of `meshlet_raster_clusters` and moves the pass's masked clusters there.
//!
//! The cluster cull counts the masked clusters of each bin, hardware and software raster apart (the
//! same size test as opaque clusters), and queues them in `meshlet_masked_staging`.
//! `reserve_raster_bins` places the bins' hardware ranges one after the other behind this pass's
//! opaque hardware raster clusters (filled from the back of `meshlet_raster_clusters`, after the
//! clusters of earlier passes and views) and their software ranges behind this pass's opaque
//! software raster clusters (from the front), writes one indirect draw and one indirect software
//! raster dispatch per bin and the scatter's dispatch. `scatter_raster_bins` writes each queued
//! cluster into its bin's range. `fill_counts` then adds the masked clusters to the running totals
//! of both rasters, so the next pass and view append behind them.

import package::meshlet::bindings::{InstancedOffset, MeshletRasterBins, MASKED_SOFTWARE_RASTER_BIT};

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

/// Indices of the software and hardware raster's slots in `meshlet_previous_raster_counts`.
const SOFTWARE = 0u;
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
@group(0) @binding(5) var<storage, read_write> meshlet_masked_software_raster_args: array<DispatchIndirectArgs>;
// The opaque software raster clusters of the pass: the dispatch's x, or, where `remap_1d_to_2d`
// turned the dispatch 2D, the count it saved.
@group(0) @binding(6) var<storage, read> meshlet_software_raster_indirect_args: DispatchIndirectArgs;
@group(0) @binding(7) var<storage, read> meshlet_software_raster_cluster_count: u32;
}

/// A dispatch of `workgroups` workgroups within the per-dimension limit (2D past it); the shader skips
/// the workgroups at or past the count.
@if(MESHLET_RESERVE_RASTER_BINS)
fn dispatch_2d(workgroups: u32) -> DispatchIndirectArgs {
    let x = min(workgroups, constants.max_workgroups_per_dimension);
    var y = 1u;
    if x > 0u {
        y = (workgroups + x - 1u) / x;
    }
    return DispatchIndirectArgs(x, y, 1u);
}

/// One thread: a running sum over the bins (a few dozen at most, one per mask shader and material
/// bind group).
@if(MESHLET_RESERVE_RASTER_BINS)
@compute
@workgroup_size(1, 1, 1)
fn reserve_raster_bins() {
    let start = meshlet_previous_raster_counts[HARDWARE] + meshlet_hardware_raster_indirect_args.instance_count;
    @if(MESHLET_2D_DISPATCH)
    let opaque_software = meshlet_software_raster_cluster_count;
    @else
    let opaque_software = meshlet_software_raster_indirect_args.x;
    let software_start = meshlet_previous_raster_counts[SOFTWARE] + opaque_software;
    var offset = start;
    var software_offset = software_start;
    for (var bin = 1u; bin < constants.bin_count; bin++) {
        // Only written clusters were counted (`queue_write_fits` in the cluster cull).
        let count = atomicExchange(&meshlet_raster_bins.bins[bin].count, 0u);
        meshlet_raster_bins.bins[bin].offset = offset;
        atomicStore(&meshlet_raster_bins.bins[bin].cursor, offset);
        meshlet_masked_raster_args[bin] = DrawIndirectArgs(128u * 3u, count, 0u, 0u);
        offset += count;

        // One workgroup per cluster, as the opaque software raster.
        let software_count = atomicExchange(&meshlet_raster_bins.bins[bin].software_count, 0u);
        meshlet_raster_bins.bins[bin].software_offset = software_offset;
        meshlet_raster_bins.bins[bin].software_total = software_count;
        atomicStore(&meshlet_raster_bins.bins[bin].software_cursor, software_offset);
        meshlet_masked_software_raster_args[bin] = dispatch_2d(software_count);
        software_offset += software_count;
    }
    let total = offset - start;
    let software_total = software_offset - software_start;
    meshlet_raster_bins.masked_total = total;
    meshlet_raster_bins.masked_software_total = software_total;
    atomicStore(&meshlet_raster_bins.staging_count, 0u);

    meshlet_scatter_raster_bins_dispatch =
        dispatch_2d((total + software_total + SCATTER_WORKGROUP_SIZE - 1u) / SCATTER_WORKGROUP_SIZE);
}

@if(MESHLET_SCATTER_RASTER_BINS)
struct Constants { rightmost_slot: u32 }
@if(MESHLET_SCATTER_RASTER_BINS) {
var<immediate> constants: Constants;

@group(0) @binding(0) var<storage, read> meshlet_masked_staging: array<InstancedOffset>;
@group(0) @binding(1) var<storage, read> meshlet_instance_raster_bins: array<u32>;
@group(0) @binding(2) var<storage, read_write> meshlet_raster_bins: MeshletRasterBins;
@group(0) @binding(3) var<storage, read_write> meshlet_raster_clusters: array<InstancedOffset>;
@group(0) @binding(4) var<storage, read_write> meshlet_capacity_stats: array<atomic<u32>, 10>;
}

// As `queue_write_fits` in `bindings.wesl` (`CAPACITY_REFUSED_WRITES` 0, `CAPACITY_RASTER_FRONT` 6,
// `CAPACITY_RASTER_BACK` 7, `CAPACITY_MASKED_SOFTWARE` 9).
@if(MESHLET_SCATTER_RASTER_BINS)
fn raster_write_fits(slot: u32, stat: u32) -> bool {
    atomicMax(&meshlet_capacity_stats[stat], slot + 1u);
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
    if staging_slot >= meshlet_raster_bins.masked_total + meshlet_raster_bins.masked_software_total { return; }

    let queued = meshlet_masked_staging[staging_slot];
    let instance_id = queued.instance_id & ~MASKED_SOFTWARE_RASTER_BIT;
    let cluster = InstancedOffset(instance_id, queued.offset);
    let bin = meshlet_instance_raster_bins[instance_id];
    if (queued.instance_id & MASKED_SOFTWARE_RASTER_BIT) != 0u {
        atomicAdd(&meshlet_capacity_stats[9u], 1u);
        let slot = atomicAdd(&meshlet_raster_bins.bins[bin].software_cursor, 1u);
        // A slot past the end is skipped by the bin's software raster.
        if raster_write_fits(slot, 6u) {
            meshlet_raster_clusters[slot] = cluster;
        }
    } else {
        let slot = atomicAdd(&meshlet_raster_bins.bins[bin].cursor, 1u);
        // A slot past the end is drawn as nothing by the masked raster's vertex shader.
        if raster_write_fits(slot, 7u) {
            meshlet_raster_clusters[constants.rightmost_slot - slot] = cluster;
        }
    }
}
