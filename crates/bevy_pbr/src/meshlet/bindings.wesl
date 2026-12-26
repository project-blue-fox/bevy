import package::render::mesh_types::Mesh;
import bevy_render::view::View;
import package::prepass::bindings::PreviousViewUniforms;
import bevy_render::utils::octahedral_decode_signed;

struct BvhNode {
    aabbs: array<MeshletAabbErrorOffset, 8>,
    lod_bounds: array<vec4<f32>, 8>,
    child_counts: array<u32, 2>,
    _padding: vec2<u32>,
}

/// `PagedCluster` in `pages.rs`: where the payload of a meshlet lies in `meshlet_pool`, and how wide its
/// values are. The payload is `[positions][normals][uvs][indices]`, each part on a word boundary.
struct Meshlet {
    /// The word of `meshlet_pool` the payload begins in, written when its page lands.
    payload_word: u32,
    /// The smallest U and V of the meshlet on the mesh's UV grid.
    min_u: i32,
    min_v: i32,
    /// Vertex count less one (8 bits), triangle count (8), bits per U (5), bits per V (5), grid exponent (6).
    counts_and_uv: u32,
    /// The bits per position channel (8 each) and the position quantization factor.
    packed_positions: u32,
    min_vertex_position_channel_x: f32,
    min_vertex_position_channel_y: f32,
    min_vertex_position_channel_z: f32,
}

fn get_meshlet_vertex_count(meshlet: ptr<function, Meshlet>) -> u32 {
    return extractBits((*meshlet).counts_and_uv, 0u, 8u) + 1u;
}

fn get_meshlet_triangle_count(meshlet: ptr<function, Meshlet>) -> u32 {
    return extractBits((*meshlet).counts_and_uv, 8u, 8u);
}

/// The word of `meshlet_pool` the normals begin in, after the positions.
fn get_meshlet_normal_word(meshlet: ptr<function, Meshlet>) -> u32 {
    let widths = unpack4xU8((*meshlet).packed_positions);
    let bits = get_meshlet_vertex_count(meshlet) * (widths.x + widths.y + widths.z);
    return (*meshlet).payload_word + (bits + 31u) / 32u;
}

/// The word of `meshlet_pool` the UVs begin in, after one word of normal per vertex.
fn get_meshlet_uv_word(meshlet: ptr<function, Meshlet>) -> u32 {
    return get_meshlet_normal_word(meshlet) + get_meshlet_vertex_count(meshlet);
}

/// The byte of `meshlet_pool` the indices begin at, one byte per triangle corner.
fn get_meshlet_start_index_id(meshlet: ptr<function, Meshlet>) -> u32 {
    let bits_per_uv = extractBits((*meshlet).counts_and_uv, 16u, 5u) + extractBits((*meshlet).counts_and_uv, 21u, 5u);
    let uv_bits = get_meshlet_vertex_count(meshlet) * bits_per_uv;
    return (get_meshlet_uv_word(meshlet) + (uv_bits + 31u) / 32u) * 4u;
}

struct MeshletCullData {
    aabb: MeshletAabbErrorOffset,
    lod_group_sphere: vec4<f32>,
}

struct MeshletAabb {
    center: vec3<f32>,
    half_extent: vec3<f32>,
}

/// `MeshletInstanceAabb::visibility_slot` of an instance no view draws itself: assemblies, their
/// templates, and the unused end of the GPU range (`instance_producers.rs`).
const INSTANCE_NOT_DRAWN = 0xffffffffu;

/// An instance's model-space AABB.
struct MeshletInstanceAabb {
    center: vec3<f32>,
    /// Whose bit of the view's instance visibility decides whether the instance is drawn: its own
    /// slot, for the parts of an assembly the assembly's, or `INSTANCE_NOT_DRAWN`.
    visibility_slot: u32,
    half_extent: vec3<f32>,
}

struct MeshletAabbErrorOffset {
    center_and_error: vec4<f32>,
    half_extent_and_child_offset: vec4<f32>,
}

fn get_aabb(aabb: ptr<function, MeshletAabbErrorOffset>) -> MeshletAabb {
    return MeshletAabb(
        (*aabb).center_and_error.xyz,
        (*aabb).half_extent_and_child_offset.xyz,
    );
}

fn get_aabb_error(aabb: ptr<function, MeshletAabbErrorOffset>) -> f32 {
    return (*aabb).center_and_error.w;
}

fn get_aabb_child_offset(aabb: ptr<function, MeshletAabbErrorOffset>) -> u32 {
    return bitcast<u32>((*aabb).half_extent_and_child_offset.w);
}

struct DispatchIndirectArgs {
    x: atomic<u32>,
    /// Rows of a cull dispatch past the workgroup limit per dimension, see `cull_shared.wesl`.
    y: atomic<u32>,
    z: u32,
}

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: atomic<u32>,
    first_vertex: u32,
    first_instance: u32,
}

/// Either a BVH node or a meshlet, along with the instance it is associated with.
/// Refers to BVH nodes in `meshlet_bvh_cull_queue` and `meshlet_second_pass_bvh_queue`, where `offset` is the index into `meshlet_bvh_nodes`.
/// Refers to meshlets in `meshlet_meshlet_cull_queue` and `meshlet_raster_clusters`.
/// In `meshlet_meshlet_cull_queue`, `offset` is the index into `meshlet_cull_data`.
/// In `meshlet_raster_clusters`, `offset` is the index into `meshlets`.
struct InstancedOffset {
    instance_id: u32,
    offset: u32,
}

/// A raster bin (Nanite's programmable raster bins): the clusters of the instances whose material
/// has a mask shader and one bind group. Bin 0 is the opaque path and does not use its entry; the
/// masked bins' clusters are counted by the cluster cull, given a range of `meshlet_raster_clusters`
/// by `reserve_raster_bins` and written there by `scatter_raster_bins` (`raster_bins.wesl`). Like the
/// opaque clusters, a bin has two ranges: its hardware raster clusters at the back of
/// `meshlet_raster_clusters`, its software raster clusters at the front.
struct MeshletRasterBin {
    /// Hardware raster clusters of the bin culled in this pass so far (cluster cull), reset by the
    /// reserve.
    count: atomic<u32>,
    /// First slot of the bin's hardware range in this pass, counted from the back of
    /// `meshlet_raster_clusters`.
    offset: u32,
    /// Next hardware slot the scatter writes.
    cursor: atomic<u32>,
    /// Software raster clusters of the bin culled in this pass so far, reset by the reserve.
    software_count: atomic<u32>,
    /// First slot of the bin's software range in this pass, from the front of `meshlet_raster_clusters`.
    software_offset: u32,
    /// Next software slot the scatter writes.
    software_cursor: atomic<u32>,
    /// Software raster clusters of the bin in this pass (the reserve's copy of `software_count`, read
    /// by the bin's software raster).
    software_total: u32,
    /// Hardware raster clusters of the bin in this pass (the reserve's copy of `count`).
    total: u32,
}

/// The raster bins of a view: the masked clusters of a pass first go to `meshlet_masked_staging`
/// (`staging_count`), then to their bins.
struct MeshletRasterBins {
    staging_count: atomic<u32>,
    /// Masked hardware raster clusters of this pass, written by the reserve: what `fill_counts` adds
    /// to the hardware raster's running total.
    masked_total: u32,
    /// Masked software raster clusters of this pass, written by the reserve: what `fill_counts` adds
    /// to the software raster's running total.
    masked_software_total: u32,
    /// Clusters of this pass that asked for a slot of `meshlet_raster_clusters`, opaque and masked,
    /// software and hardware raster together (cluster cull), reset by `fill_counts`: the list is filled
    /// from both ends, and this one count keeps the two ends from meeting.
    raster_requests: atomic<u32>,
    bins: array<MeshletRasterBin>,
}

/// [`MeshletRasterBin`] for the passes that only read it.
struct MeshletRasterBinRead {
    count: u32,
    offset: u32,
    cursor: u32,
    software_count: u32,
    software_offset: u32,
    software_cursor: u32,
    software_total: u32,
    total: u32,
}

/// [`MeshletRasterBins`] for the passes that only read it.
struct MeshletRasterBinsRead {
    staging_count: u32,
    masked_total: u32,
    masked_software_total: u32,
    raster_requests: u32,
    bins: array<MeshletRasterBinRead>,
}

/// Set in the `instance_id` of a cluster in `meshlet_masked_staging` that goes to its bin's software
/// raster (the cluster cull's size test), cleared when the scatter moves it to its bin.
const MASKED_SOFTWARE_RASTER_BIT = 0x80000000u;

/// The largest priority of a page request.
const MAX_REQUEST_PRIORITY = 16777216.0;

/// The word of a page request: `ratio`, the projected parent error over the threshold, in units of
/// `priority_one`. Never 0, which is no request. `request_priority` in `requests.rs` is the same.
fn request_priority(ratio: f32, priority_one: u32) -> u32 {
    return u32(min(max(ratio * f32(priority_one), 1.0), MAX_REQUEST_PRIORITY));
}

/// Set in the child offset of a BVH leaf whose group is not resident (`page_pool.rs`): the leaf hands
/// nothing on, and its meshlets are never read.
const CLOSED_LEAF = 0x80000000u;

const CENTIMETERS_PER_METER = 100.0;

/// Edge length in pixels of the screen tiles the material passes draw, see `material_tiles.wesl`.
const MESHLET_MATERIAL_TILE_SIZE = 64u;
/// The tile list offset of a material whose tiles did not fit in the list: it draws every tile.
const MESHLET_MATERIAL_TILES_ALL = 0xffffffffu;

@if(MESHLET_INSTANCE_CULLING_PASS)
struct Constants {
    /// Slots to cull from `first_instance` on.
    scene_instance_count: u32,
    dispatch_width: u32,
    /// 0 for the entities' slots, the start of the GPU range for the assemblies' parts.
    first_instance: u32,
    /// A point or spot light's range: instances farther from the view than this cast nothing.
    /// 0 for every other view.
    range: f32,
}
@if(MESHLET_INSTANCE_CULLING_PASS) {
var<immediate> constants: Constants;

// Cull data
@group(0) @binding(0) var depth_pyramid: texture_2d<f32>;
@group(0) @binding(1) var<uniform> view: View;
@group(0) @binding(2) var<uniform> previous_view: PreviousViewUniforms;

// Per entity instance data
@group(0) @binding(3) var<storage, read> meshlet_instance_uniforms: array<Mesh>;
@group(0) @binding(4) var<storage, read> meshlet_view_instance_visibility: array<u32>; // 1 bit per entity instance, packed as a bitmask (see MeshletInstanceAabb)
@group(0) @binding(5) var<storage, read> meshlet_instance_aabbs: array<MeshletInstanceAabb>;
@group(0) @binding(6) var<storage, read> meshlet_instance_bvh_root_nodes: array<u32>;

// BVH cull queue data: slot 0 (level 0) of the per-level count and dispatch arrays
@group(0) @binding(7) var<storage, read_write> meshlet_bvh_cull_count_write: atomic<u32>;
@group(0) @binding(8) var<storage, read_write> meshlet_bvh_cull_dispatch: DispatchIndirectArgs;
@group(0) @binding(9) var<storage, read_write> meshlet_bvh_cull_queue: array<InstancedOffset>;
}

// Second pass queue data
@if(MESHLET_INSTANCE_CULLING_PASS && MESHLET_FIRST_CULLING_PASS) {
@group(0) @binding(10) var<storage, read_write> meshlet_second_pass_instance_count: atomic<u32>;
@group(0) @binding(11) var<storage, read_write> meshlet_second_pass_instance_dispatch: DispatchIndirectArgs;
@group(0) @binding(12) var<storage, read_write> meshlet_second_pass_instance_candidates: array<u32>;
}
@if(MESHLET_INSTANCE_CULLING_PASS && !MESHLET_FIRST_CULLING_PASS) {
@group(0) @binding(10) var<storage, read> meshlet_second_pass_instance_count: u32;
@group(0) @binding(11) var<storage, read> meshlet_second_pass_instance_candidates: array<u32>;
}

// Capacity statistics of the culling queues, see `MeshletCapacity` (the last binding of each culling pass).
@if(MESHLET_INSTANCE_CULLING_PASS && MESHLET_FIRST_CULLING_PASS)
@group(0) @binding(13) var<storage, read_write> meshlet_capacity_stats: array<atomic<u32>, 11>;
@if(MESHLET_INSTANCE_CULLING_PASS && !MESHLET_FIRST_CULLING_PASS)
@group(0) @binding(12) var<storage, read_write> meshlet_capacity_stats: array<atomic<u32>, 11>;
// The BVH passes also write page requests (`requests.rs`) behind the statistics.
@if(MESHLET_BVH_CULLING_PASS && MESHLET_FIRST_CULLING_PASS)
@group(0) @binding(17) var<storage, read_write> meshlet_capacity_stats: array<atomic<u32>>;
@if(MESHLET_BVH_CULLING_PASS && !MESHLET_FIRST_CULLING_PASS)
@group(0) @binding(14) var<storage, read_write> meshlet_capacity_stats: array<atomic<u32>>;
@if(MESHLET_CLUSTER_CULLING_PASS && MESHLET_FIRST_CULLING_PASS)
@group(0) @binding(13) var<storage, read_write> meshlet_capacity_stats: array<atomic<u32>, 11>;
@if(MESHLET_CLUSTER_CULLING_PASS && !MESHLET_FIRST_CULLING_PASS)
@group(0) @binding(11) var<storage, read_write> meshlet_capacity_stats: array<atomic<u32>, 11>;

// Indices into `meshlet_capacity_stats` (keep in step with `MeshletCapacity::from_stats`).
const CAPACITY_REFUSED_WRITES = 0u;
const CAPACITY_INSTANCE_CANDIDATES = 1u;
const CAPACITY_BVH_FRONT = 2u;
const CAPACITY_BVH_BACK = 3u;
const CAPACITY_CLUSTER_CULL_FRONT = 4u;
const CAPACITY_CLUSTER_CULL_BACK = 5u;
/// Both ends of `meshlet_raster_clusters` together (`raster_slot_left` in `cull_clusters.wesl`); 7 is free.
const CAPACITY_RASTER = 6u;
const CAPACITY_MASKED_STAGING = 8u;
/// Not a queue: masked clusters the scatter moved to a software raster range, summed over the frame.
const CAPACITY_MASKED_SOFTWARE = 9u;
// Slot 10 is the frame's LOD threshold, written by the CPU and only read back (`capacity.rs`).

// Whether a queue write at a slot fits: `needed` slots of the queue in use from `stat`'s end. A write
// that does not fit is counted and must be skipped; Bevy's shaders run without bounds checks, so it
// would land in whatever buffer follows the queue.
@if(MESHLET_INSTANCE_CULLING_PASS || MESHLET_BVH_CULLING_PASS || MESHLET_CLUSTER_CULLING_PASS)
fn queue_write_fits(fits: bool, stat: u32, needed: u32) -> bool {
    atomicMax(&meshlet_capacity_stats[stat], needed);
    if !fits {
        atomicAdd(&meshlet_capacity_stats[CAPACITY_REFUSED_WRITES], 1u);
    }
    return fits;
}

@if(MESHLET_BVH_CULLING_PASS)
struct Constants {
    read_from_front: u32,
    rightmost_slot: u32,
    level: u32,
    dispatch_width: u32,
    lod_error_pixels: f32,
    /// The word of `meshlet_capacity_stats` the view's page request array begins at.
    requests_first: u32,
    /// The priority of a leaf whose parent error is exactly at the threshold.
    priority_one: u32,
}
@if(MESHLET_BVH_CULLING_PASS) {
var<immediate> constants: Constants;

// Cull data
@group(0) @binding(0) var depth_pyramid: texture_2d<f32>; // From the end of the last frame for the first culling pass, and from the first raster pass for the second culling pass
@group(0) @binding(1) var<uniform> view: View;
@group(0) @binding(2) var<uniform> previous_view: PreviousViewUniforms;

// Global mesh data
@group(0) @binding(3) var<storage, read> meshlet_bvh_nodes: array<BvhNode>;

// Per entity instance data
@group(0) @binding(4) var<storage, read> meshlet_instance_uniforms: array<Mesh>;

// BVH cull queue data, counts and dispatches indexed by BVH level (read at `level`, written at `level + 1`)
@group(0) @binding(5) var<storage, read> meshlet_bvh_cull_count_read: array<u32>;
@group(0) @binding(6) var<storage, read_write> meshlet_bvh_cull_count_write: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> meshlet_bvh_cull_dispatch: array<DispatchIndirectArgs>;
@group(0) @binding(8) var<storage, read_write> meshlet_bvh_cull_queue: array<InstancedOffset>;

// Meshlet cull queue data
@group(0) @binding(9) var<storage, read_write> meshlet_meshlet_cull_count_early: atomic<u32>;
@group(0) @binding(10) var<storage, read_write> meshlet_meshlet_cull_count_late: atomic<u32>;
@group(0) @binding(11) var<storage, read_write> meshlet_meshlet_cull_dispatch_early: DispatchIndirectArgs;
@group(0) @binding(12) var<storage, read_write> meshlet_meshlet_cull_dispatch_late: DispatchIndirectArgs;
@group(0) @binding(13) var<storage, read_write> meshlet_meshlet_cull_queue: array<InstancedOffset>;
}

// Second pass queue data: slot 0 (level 0) of the second pass's count and dispatch arrays
@if(MESHLET_BVH_CULLING_PASS && MESHLET_FIRST_CULLING_PASS) {
@group(0) @binding(14) var<storage, read_write> meshlet_second_pass_bvh_count: atomic<u32>;
@group(0) @binding(15) var<storage, read_write> meshlet_second_pass_bvh_dispatch: DispatchIndirectArgs;
@group(0) @binding(16) var<storage, read_write> meshlet_second_pass_bvh_queue: array<InstancedOffset>;
}

@if(MESHLET_CLUSTER_CULLING_PASS)
struct Constants { rightmost_slot: u32, masked_staging_slots: u32, dispatch_width: u32, lod_error_pixels: f32 }
@if(MESHLET_CLUSTER_CULLING_PASS) {
var<immediate> constants: Constants;

// Cull data
@group(0) @binding(0) var depth_pyramid: texture_2d<f32>; // From the end of the last frame for the first culling pass, and from the first raster pass for the second culling pass
@group(0) @binding(1) var<uniform> view: View;
@group(0) @binding(2) var<uniform> previous_view: PreviousViewUniforms;

// Global mesh data
@group(0) @binding(3) var<storage, read> meshlet_cull_data: array<MeshletCullData>;

// Per entity instance data
@group(0) @binding(4) var<storage, read> meshlet_instance_uniforms: array<Mesh>;

// Raster queue data
@group(0) @binding(5) var<storage, read_write> meshlet_software_raster_indirect_args: DispatchIndirectArgs;
@group(0) @binding(6) var<storage, read_write> meshlet_hardware_raster_indirect_args: DrawIndirectArgs;
@group(0) @binding(7) var<storage, read> meshlet_previous_raster_counts: array<u32>;
@group(0) @binding(8) var<storage, read_write> meshlet_raster_clusters: array<InstancedOffset>;

// Meshlet cull queue data
@group(0) @binding(9) var<storage, read> meshlet_meshlet_cull_count_read: u32;
}

// Second pass queue data
@if(MESHLET_CLUSTER_CULLING_PASS && MESHLET_FIRST_CULLING_PASS) {
@group(0) @binding(10) var<storage, read_write> meshlet_meshlet_cull_count_write: atomic<u32>;
@group(0) @binding(11) var<storage, read_write> meshlet_meshlet_cull_dispatch: DispatchIndirectArgs;
@group(0) @binding(12) var<storage, read_write> meshlet_meshlet_cull_queue: array<InstancedOffset>;
}
@if(MESHLET_CLUSTER_CULLING_PASS && !MESHLET_FIRST_CULLING_PASS)
@group(0) @binding(10) var<storage, read> meshlet_meshlet_cull_queue: array<InstancedOffset>;

// Raster bins (after the capacity statistics): the per-instance bin, the view's bins and the masked
// clusters waiting for their bin. A view without masked bins binds its own zeroed bins and an empty
// staging queue (`masked_staging_slots` 0); its instances are all in bin 0.
@if(MESHLET_CLUSTER_CULLING_PASS && MESHLET_FIRST_CULLING_PASS) {
@group(0) @binding(14) var<storage, read> meshlet_instance_raster_bins: array<u32>;
@group(0) @binding(15) var<storage, read_write> meshlet_raster_bins: MeshletRasterBins;
@group(0) @binding(16) var<storage, read_write> meshlet_masked_staging: array<InstancedOffset>;
}
@if(MESHLET_CLUSTER_CULLING_PASS && !MESHLET_FIRST_CULLING_PASS) {
@group(0) @binding(12) var<storage, read> meshlet_instance_raster_bins: array<u32>;
@group(0) @binding(13) var<storage, read_write> meshlet_raster_bins: MeshletRasterBins;
@group(0) @binding(14) var<storage, read_write> meshlet_masked_staging: array<InstancedOffset>;
}

@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS) {
@group(0) @binding(0) var<storage, read> meshlet_raster_clusters: array<InstancedOffset>; // Per cluster
@group(0) @binding(1) var<storage, read> meshlets: array<Meshlet>; // Per meshlet
@group(0) @binding(2) var<storage, read> meshlet_pool: array<u32>; // The payload of all resident meshlets
@group(0) @binding(3) var<storage, read> meshlet_instance_uniforms: array<Mesh>; // Per entity instance
@group(0) @binding(4) var<storage, read> meshlet_previous_raster_counts: array<u32>;
@group(0) @binding(5) var<storage, read> meshlet_software_raster_cluster_count: u32;
}
@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS && MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
@group(0) @binding(6) var meshlet_visibility_buffer: texture_storage_2d<r64uint, atomic>;
@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS && !MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT)
@group(0) @binding(6) var meshlet_visibility_buffer: texture_storage_2d<r32uint, atomic>;
@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS)
@group(0) @binding(7) var<uniform> view: View;
// The masked rasters (a bin's pipelines, `MESHLET_MASKED_RASTER`: the hardware raster and the
// software raster of the material type's mask shader) also read their bin's ranges of
// `meshlet_raster_clusters`.
@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS && MESHLET_MASKED_RASTER)
@group(0) @binding(8) var<storage, read> meshlet_raster_bins: MeshletRasterBinsRead;

@if(MESHLET_MESH_MATERIAL_PASS) {
@group(2) @binding(0) var meshlet_visibility_buffer: texture_storage_2d<r64uint, read>;
@group(2) @binding(1) var<storage, read> meshlet_raster_clusters: array<InstancedOffset>; // Per cluster
@group(2) @binding(2) var<storage, read> meshlets: array<Meshlet>; // Per meshlet
@group(2) @binding(3) var<storage, read> meshlet_pool: array<u32>; // The payload of all resident meshlets
@group(2) @binding(4) var<storage, read> meshlet_instance_uniforms: array<Mesh>; // Per entity instance
@group(2) @binding(5) var<storage, read> meshlet_material_tile_offsets: array<u32>; // Per material
@group(2) @binding(6) var<storage, read> meshlet_material_tiles: array<u32>; // Many per material
}

// The payload of a meshlet, read by the rasters and the material passes.

// TODO: Load only twice, instead of 3x in cases where you load 3 indices per thread?
@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS || MESHLET_MESH_MATERIAL_PASS)
fn get_meshlet_vertex_id(index_id: u32) -> u32 {
    let packed_index = meshlet_pool[index_id / 4u];
    let bit_offset = (index_id % 4u) * 8u;
    return extractBits(packed_index, bit_offset, 8u);
}

@if(MESHLET_VISIBILITY_BUFFER_RASTER_PASS || MESHLET_MESH_MATERIAL_PASS)
fn get_meshlet_vertex_position(meshlet: ptr<function, Meshlet>, vertex_id: u32) -> vec3<f32> {
    // Get bitstream start for the vertex
    let unpacked = unpack4xU8((*meshlet).packed_positions);
    let bits_per_channel = unpacked.xyz;
    let bits_per_vertex = bits_per_channel.x + bits_per_channel.y + bits_per_channel.z;
    // Counted from the meshlet's first word, so it stays small wherever the meshlet lies.
    var start_bit = vertex_id * bits_per_vertex;

    // Read each vertex channel from the bitstream
    var vertex_position_packed = vec3(0u);
    for (var i = 0u; i < 3u; i++) {
        let lower_word_index = (*meshlet).payload_word + start_bit / 32u;
        let lower_word_bit_offset = start_bit & 31u;
        var next_32_bits = meshlet_pool[lower_word_index] >> lower_word_bit_offset;
        if lower_word_bit_offset + bits_per_channel[i] > 32u {
            next_32_bits |= meshlet_pool[lower_word_index + 1u] << (32u - lower_word_bit_offset);
        }
        vertex_position_packed[i] = extractBits(next_32_bits, 0u, bits_per_channel[i]);
        start_bit += bits_per_channel[i];
    }

    // Remap [0, range_max - range_min] vec3<u32> to [range_min, range_max] vec3<f32>
    var vertex_position = vec3<f32>(vertex_position_packed) + vec3(
        (*meshlet).min_vertex_position_channel_x,
        (*meshlet).min_vertex_position_channel_y,
        (*meshlet).min_vertex_position_channel_z,
    );

    // Reverse vertex quantization
    let vertex_position_quantization_factor = unpacked.w;
    vertex_position /= f32(1u << vertex_position_quantization_factor) * CENTIMETERS_PER_METER;

    return vertex_position;
}

@if(MESHLET_MESH_MATERIAL_PASS)
fn get_meshlet_vertex_normal(meshlet: ptr<function, Meshlet>, vertex_id: u32) -> vec3<f32> {
    let packed_normal = meshlet_pool[get_meshlet_normal_word(meshlet) + vertex_id];
    return octahedral_decode_signed(unpack2x16snorm(packed_normal));
}

/// `width` bits, at most 31, from the bit `bit` after the word `word` of the pool on.
@if((MESHLET_VISIBILITY_BUFFER_RASTER_PASS && MESHLET_MASKED_RASTER) || MESHLET_MESH_MATERIAL_PASS)
fn get_meshlet_pool_bits(word: u32, bit: u32, width: u32) -> u32 {
    let lower_word_index = word + bit / 32u;
    let lower_word_bit_offset = bit & 31u;
    var next_32_bits = meshlet_pool[lower_word_index] >> lower_word_bit_offset;
    if lower_word_bit_offset + width > 32u {
        next_32_bits |= meshlet_pool[lower_word_index + 1u] << (32u - lower_word_bit_offset);
    }
    return extractBits(next_32_bits, 0u, width);
}

/// A UV is a point of the mesh's grid of `2^-exponent`: the meshlet's smallest one plus an offset.
@if((MESHLET_VISIBILITY_BUFFER_RASTER_PASS && MESHLET_MASKED_RASTER) || MESHLET_MESH_MATERIAL_PASS)
fn get_meshlet_vertex_uv(meshlet: ptr<function, Meshlet>, vertex_id: u32) -> vec2<f32> {
    let bits_u = extractBits((*meshlet).counts_and_uv, 16u, 5u);
    let bits_v = extractBits((*meshlet).counts_and_uv, 21u, 5u);
    let uv_word = get_meshlet_uv_word(meshlet);
    let bit = vertex_id * (bits_u + bits_v);
    let offset = vec2(
        get_meshlet_pool_bits(uv_word, bit, bits_u),
        get_meshlet_pool_bits(uv_word, bit + bits_u, bits_v),
    );
    let grid = vec2((*meshlet).min_u, (*meshlet).min_v) + vec2<i32>(offset);
    // 2^-exponent, exact.
    let step = bitcast<f32>((127u - ((*meshlet).counts_and_uv >> 26u)) << 23u);
    return vec2<f32>(grid) * step;
}
