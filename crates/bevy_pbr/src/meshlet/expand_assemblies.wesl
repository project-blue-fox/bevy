//! Writes the parts of all assemblies (`MeshletAssembly3d`) as meshlet instances into the GPU range,
//! the slots behind the entities' own in the per-instance buffers (`instance_producers.rs`). Runs once per
//! frame, before every view, as the dispatches below in this order:
//!
//! 1. `measure`: how large each assembly's far error is on screen, and a histogram of the parts the
//!    near representations need, by that size.
//! 2. `find_cut`: the smallest size at which the near representations still fit the budget.
//! 3. `decide`: near or far per assembly, and one work item per part.
//! 4. `write_args`: the workgroups the parts need, here and in every view's instance cull.
//! 5. `expand`: the instances, one thread each.
//!
//! The histogram makes the budget independent of the order threads run in: the same scene and
//! camera give the same decisions every frame, and the smallest assemblies go far first. The
//! decision is mirrored in Rust, with its tests (`gpu_instances.rs`).

import package::meshlet::instance_producers::{
    hide_meshlet_instance, meshlet_dispatch_args, producer_instance_uniforms, write_meshlet_instance_of,
};
import package::render::mesh_types::Mesh;

const NO_PROTOTYPE: u32 = 0xffffffffu;
/// Histogram buckets, [`BUCKETS_PER_OCTAVE`] per doubling of the size on screen.
const BUCKETS: u32 = 128u;
const BUCKETS_PER_OCTAVE: f32 = 8.0;

struct Camera {
    position: vec3<f32>,
    near: f32,
    /// Pixels a length of 1 covers at distance 1 (perspective) or anywhere (orthographic).
    pixels_per_unit: f32,
    orthographic: u32,
}

struct Params {
    /// Slots of the GPU range.
    reserved: u32,
    /// How many of them this frame may use.
    limit: u32,
    /// Instances all assemblies need when each uses its smallest choice (far, or near without one).
    mandatory: u32,
    /// Entries of `assemblies`.
    assembly_count: u32,
    /// The device's `max_compute_workgroups_per_dimension`.
    dispatch_width: u32,
    /// `MeshletLodError::pixels`.
    lod_error_pixels: f32,
    camera_count: u32,
    cameras: array<Camera>,
}

struct Assembly {
    instance_slot: u32,
    /// Index into `prototypes`, or `NO_PROTOTYPE`.
    prototype: u32,
}

struct Prototype {
    /// Bounding sphere of the parts, in the assembly's space.
    center: vec3<f32>,
    radius: f32,
    far_error: f32,
    /// Ranges of `parts`. A representation that is not loaded, or that there is none of, is empty.
    near_first: u32,
    near_count: u32,
    far_first: u32,
    far_count: u32,
}

struct Part {
    /// In the assembly's space, transposed as `Mesh::world_from_local`.
    assembly_from_part: mat3x4<f32>,
    /// The template's instance slot.
    template_slot: u32,
}

struct State {
    // Read back with the capacity statistics (`capacity.rs`).
    instance_count: atomic<u32>,
    near_count: atomic<u32>,
    far_count: atomic<u32>,
    demoted_count: atomic<u32>,
    /// Assemblies in lower buckets are drawn far.
    cut: u32,
    near_parts: array<atomic<u32>, BUCKETS>,
}

struct DispatchArgs {
    x: u32,
    y: u32,
    z: u32,
}

struct WorkItem {
    assembly: u32,
    part: u32,
}

@group(0) @binding(0) var<storage, read> params: Params;
@group(0) @binding(1) var<storage, read> assemblies: array<Assembly>;
@group(0) @binding(2) var<storage, read> prototypes: array<Prototype>;

// The decision (steps 1 to 4)
@group(0) @binding(3) var<storage, read> assembly_uniforms: array<Mesh>;
/// Per assembly: 0 when it wants to be far, else 1 + its bucket.
@group(0) @binding(4) var<storage, read_write> wishes: array<u32>;
@group(0) @binding(5) var<storage, read_write> state: State;
@group(0) @binding(6) var<storage, read_write> new_work_items: array<WorkItem>;
/// The indirect arguments of `expand` and of the views' instance culls over the GPU range.
@group(0) @binding(7) var<storage, read_write> dispatch_args: DispatchArgs;

// The expansion (step 5)
@group(0) @binding(3) var<storage, read> parts: array<Part>;
@group(0) @binding(4) var<storage, read> work_items: array<WorkItem>;
@group(0) @binding(5) var<storage, read> instance_count: u32;

/// The index of the calling thread in a dispatch of `threads`-wide workgroups, in rows past the
/// workgroup limit (`cull_shared.wesl`).
fn thread_index(workgroup_id: vec3<u32>, num_workgroups: vec3<u32>, local: u32, threads: u32) -> u32 {
    return (workgroup_id.y * num_workgroups.x + workgroup_id.x) * threads + local;
}

/// How large the far representation's error is on the camera's screen, in pixels: as
/// `lod_error_is_imperceptible` (`cull_shared.wesl`), with the assembly's scale.
fn projected_error(camera: Camera, prototype: Prototype, world_from_assembly: mat3x4<f32>) -> f32 {
    let m = world_from_assembly;
    let scale = max(
        length(vec3(m[0].x, m[1].x, m[2].x)),
        max(length(vec3(m[0].y, m[1].y, m[2].y)), length(vec3(m[0].z, m[1].z, m[2].z))),
    );
    let pixels = prototype.far_error * scale * camera.pixels_per_unit;
    if camera.orthographic != 0u {
        return pixels;
    }
    let center = vec4(prototype.center, 1.0) * m;
    let distance = length(center - camera.position) - prototype.radius * scale;
    return pixels / max(distance, camera.near);
}

/// 0 for an assembly drawn far whatever the budget, else 1 + the bucket of its size: how many times
/// larger than the threshold its far error is.
fn wish(ratio: f32) -> u32 {
    if ratio < 1.0 {
        return 0u;
    }
    return 1u + u32(clamp(log2(ratio) * BUCKETS_PER_OCTAVE, 0.0, f32(BUCKETS - 1u)));
}

@compute
@workgroup_size(64)
fn measure(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let id = thread_index(workgroup_id, num_workgroups, local, 64u);
    if id >= params.assembly_count { return; }
    wishes[id] = 0u;
    let assembly = assemblies[id];
    if assembly.prototype == NO_PROTOTYPE { return; }
    let prototype = prototypes[assembly.prototype];
    // Nothing to choose from.
    if prototype.near_count == 0u || prototype.far_count == 0u { return; }

    let world_from_assembly = assembly_uniforms[assembly.instance_slot].world_from_local;
    var pixels = 0.0;
    for (var i = 0u; i < params.camera_count; i += 1u) {
        pixels = max(pixels, projected_error(params.cameras[i], prototype, world_from_assembly));
    }
    let own = wish(pixels / params.lod_error_pixels);
    wishes[id] = own;
    if own != 0u && prototype.near_count > prototype.far_count {
        atomicAdd(&state.near_parts[own - 1u], prototype.near_count - prototype.far_count);
    }
}

@compute
@workgroup_size(1)
fn find_cut() {
    // From the largest on screen down, whole buckets at a time, while they fit.
    var left = params.limit - min(params.limit, params.mandatory);
    var cut = 0u;
    for (var bucket = BUCKETS; bucket > 0u; bucket -= 1u) {
        let parts = atomicLoad(&state.near_parts[bucket - 1u]);
        if parts > left {
            cut = bucket;
            break;
        }
        left -= parts;
    }
    state.cut = cut;
}

@compute
@workgroup_size(64)
fn decide(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let id = thread_index(workgroup_id, num_workgroups, local, 64u);
    if id >= params.assembly_count { return; }
    let assembly = assemblies[id];
    if assembly.prototype == NO_PROTOTYPE { return; }
    let prototype = prototypes[assembly.prototype];

    let own = wishes[id];
    let near = prototype.far_count == 0u || own > state.cut;
    let first = select(prototype.far_first, prototype.near_first, near);
    let count = select(prototype.far_count, prototype.near_count, near);
    if count == 0u { return; }
    if near {
        atomicAdd(&state.near_count, 1u);
    } else {
        atomicAdd(&state.far_count, 1u);
        if own != 0u {
            atomicAdd(&state.demoted_count, 1u);
        }
    }

    let start = atomicAdd(&state.instance_count, count);
    // The limit holds what `find_cut` let through (the CPU raises it to the mandatory instances).
    for (var i = 0u; i < count && start + i < params.reserved; i += 1u) {
        new_work_items[start + i] = WorkItem(id, first + i);
    }
}

@compute
@workgroup_size(1)
fn write_args() {
    let count = min(atomicLoad(&state.instance_count), params.reserved);
    atomicStore(&state.instance_count, count);
    let args = meshlet_dispatch_args(count, params.dispatch_width);
    dispatch_args = DispatchArgs(args.x, args.y, args.z);
}

/// `a * b` for affine transforms stored as the transposed 3x4 of `Mesh::world_from_local`: each vector
/// is a row of the matrix, the translation in w.
fn affine_mul(a: mat3x4<f32>, b: mat3x4<f32>) -> mat3x4<f32> {
    return mat3x4(
        a[0].x * b[0] + a[0].y * b[1] + a[0].z * b[2] + vec4(0.0, 0.0, 0.0, a[0].w),
        a[1].x * b[0] + a[1].y * b[1] + a[1].z * b[2] + vec4(0.0, 0.0, 0.0, a[1].w),
        a[2].x * b[0] + a[2].y * b[1] + a[2].z * b[2] + vec4(0.0, 0.0, 0.0, a[2].w),
    );
}

@compute
@workgroup_size(128)
fn expand(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(num_workgroups) num_workgroups: vec3<u32>,
    @builtin(local_invocation_index) local: u32,
) {
    let index = thread_index(workgroup_id, num_workgroups, local, 128u);
    if index >= instance_count {
        hide_meshlet_instance(index);
        return;
    }

    let item = work_items[index];
    let part = parts[item.part];
    let assembly_slot = assemblies[item.assembly].instance_slot;
    let world_from_assembly = producer_instance_uniforms[assembly_slot].world_from_local;
    let previous_world_from_assembly = producer_instance_uniforms[assembly_slot].previous_world_from_local;
    write_meshlet_instance_of(
        index,
        part.template_slot,
        assembly_slot,
        affine_mul(world_from_assembly, part.assembly_from_part),
        affine_mul(previous_world_from_assembly, part.assembly_from_part),
    );
}
