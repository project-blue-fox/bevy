//! Copies the counts of meshlets in the hardware and software buckets, resetting the counters in the process.
//! The masked raster bins of the pass (`raster_bins.wesl`) lie behind the opaque clusters of each
//! raster and are added to its count too.

struct DispatchIndirectArgs {
    x: u32,
    y: u32,
    z: u32,
}

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

/// The head of `MeshletRasterBins` (`bindings.wesl`); the bins after it are not read here.
struct MeshletRasterBinsHead {
    staging_count: u32,
    masked_total: u32,
    masked_software_total: u32,
    raster_requests: u32,
}

@group(0) @binding(0) var<storage, read_write> meshlet_software_raster_indirect_args: DispatchIndirectArgs;
@group(0) @binding(1) var<storage, read_write> meshlet_hardware_raster_indirect_args: DrawIndirectArgs;
@group(0) @binding(2) var<storage, read_write> meshlet_previous_raster_counts: array<u32>;
@group(0) @binding(3) var<storage, read_write> meshlet_raster_bins: MeshletRasterBinsHead;
@if(MESHLET_2D_DISPATCH)
@group(0) @binding(4) var<storage, read_write> meshlet_software_raster_cluster_count: u32;

@compute
@workgroup_size(1, 1, 1)
fn fill_counts() {
    @if(MESHLET_2D_DISPATCH)
    meshlet_previous_raster_counts[0] += meshlet_software_raster_cluster_count
        + meshlet_raster_bins.masked_software_total;
    @else
    meshlet_previous_raster_counts[0] += meshlet_software_raster_indirect_args.x
        + meshlet_raster_bins.masked_software_total;
    meshlet_software_raster_indirect_args.x = 0;
    // A remapped first pass set y; the second pass may not be remapped and must start 1D again.
    meshlet_software_raster_indirect_args.y = 1;

    meshlet_previous_raster_counts[1] += meshlet_hardware_raster_indirect_args.instance_count
        + meshlet_raster_bins.masked_total;
    meshlet_hardware_raster_indirect_args.instance_count = 0;
    meshlet_raster_bins.masked_total = 0;
    meshlet_raster_bins.masked_software_total = 0;
    // Slots asked for, refused ones included (`raster_slot_left` in `cull_clusters.wesl`).
    meshlet_previous_raster_counts[2] += meshlet_raster_bins.raster_requests;
    meshlet_raster_bins.raster_requests = 0;
}
