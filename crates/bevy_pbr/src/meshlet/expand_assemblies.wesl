//! Writes the parts of all assemblies (`MeshletAssembly3d`) as meshlet instances into the GPU range,
//! the slots behind the entities' own in the per-instance buffers (`instance_producers.rs`). Runs once per
//! frame, before every view, as the dispatches below in this order:
//!
//! 1. `measure`: how large each assembly's far error is on screen, and a histogram of the parts the
//!    near representations need, by that size.
//! 2. `find_cut`: the smallest size at which the near representations still fit the budget.
//! 3. `decide`: near or far per assembly, and one work item per part.
//! 4. `write_args`: the workgroups the parts need, here and in every view's instance cull.
//! 5. `expand`: the instances, one thread each, where the wind has moved them.
//!
//! The histogram makes the budget independent of the order threads run in: the same scene and
//! camera give the same decisions every frame, and the smallest assemblies go far first. The
//! decision is mirrored in Rust, with its tests (`gpu_instances.rs`), and so is the wind
//! (`assembly_wind.rs`).

import package::meshlet::instance_producers::{
    hide_meshlet_instance, meshlet_dispatch_args, producer_instance_uniforms, producer_range,
    write_meshlet_instance_of,
};
import package::meshlet::virtual_shadow_pages::ShadowPoses;
import package::render::mesh_types::{Mesh, MESH_FLAGS_MESHLET_SWAYS_BIT, MESH_FLAGS_VSM_DYNAMIC_BIT};

const NO_PROTOTYPE: u32 = 0xffffffffu;
/// Histogram buckets, [`BUCKETS_PER_OCTAVE`] per doubling of the size on screen.
const BUCKETS: u32 = 128u;
const BUCKETS_PER_OCTAVE: f32 = 8.0;
const NO_BONE: u32 = 0xffffffffu;
/// `FADE_ERROR` of `assembly_wind.rs`: at rest up to the first, swaying fully from the second on, as
/// multiples of the far error at which an assembly is drawn far.
const FADE_ERROR: vec2<f32> = vec2(1.1, 1.6);
/// `SAG` of `assembly_wind.rs`.
const SAG: f32 = 0.3;

struct Camera {
    position: vec3<f32>,
    near: f32,
    /// Pixels a length of 1 covers at distance 1 (perspective) or anywhere (orthographic).
    pixels_per_unit: f32,
    orthographic: u32,
}

/// `GpuWind` of `assembly_wind.rs`.
struct Wind {
    /// World x and z, of length 1.
    direction: vec2<f32>,
    /// 0 without wind.
    amplitude: f32,
    gust: f32,
    time: f32,
    frequency: f32,
    sway: f32,
    branch: f32,
    flutter: f32,
    /// Assemblies this far from every camera are at rest.
    distance: f32,
    /// Those this far cast the shadow of an assembly at rest.
    shadow_distance: f32,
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
    /// 1 when a virtual shadow map reads `shadow_poses`.
    shadow_poses: u32,
    wind: Wind,
    /// The last frame's, for the motion vectors.
    previous_wind: Wind,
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
    /// Index into `bones`, or `NO_BONE`.
    bone: u32,
    flutter: f32,
}

struct Bone {
    /// The joint, in the assembly's space.
    pivot: vec3<f32>,
    /// Index into `bones`, below this one's own, or `NO_BONE`.
    parent: u32,
    /// Where it points from its joint, in the assembly's space.
    direction: vec3<f32>,
    /// How far it gives way to the wind, 0 to 1.
    give: f32,
}

struct Wish {
    /// 0 when the assembly wants to be far, else 1 + its bucket.
    bucket: u32,
    /// How many times its far error on screen is the one at which it is drawn far.
    ratio: f32,
    /// How much it sways, 0 to 1. After `decide` 0 for one that is drawn far.
    sway: f32,
    /// How much of its sway its shadow shows, 0 to 1.
    shadow_share: f32,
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
/// Per assembly.
@group(0) @binding(4) var<storage, read_write> wishes: array<Wish>;
@group(0) @binding(5) var<storage, read_write> state: State;
@group(0) @binding(6) var<storage, read_write> new_work_items: array<WorkItem>;
/// The indirect arguments of `expand` and of the views' instance culls over the GPU range.
@group(0) @binding(7) var<storage, read_write> dispatch_args: DispatchArgs;

// The expansion (step 5)
@group(0) @binding(3) var<storage, read> parts: array<Part>;
@group(0) @binding(4) var<storage, read> work_items: array<WorkItem>;
@group(0) @binding(5) var<storage, read> instance_count: u32;
@group(0) @binding(6) var<storage, read> decided_wishes: array<Wish>;
@group(0) @binding(7) var<storage, read> bones: array<Bone>;
@group(0) @binding(8) var<storage, read_write> shadow_poses: ShadowPoses;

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

/// 0 to 1, flat at both ends.
fn ease(x: f32) -> f32 {
    let t = clamp(x, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

/// 1 near, falling to 0 over the last quarter before `end`.
fn fade(distance: f32, end: f32) -> f32 {
    return ease((end - distance) / max(end * 0.25, 1e-6));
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
    wishes[id] = Wish(0u, 0.0, 0.0, 0.0);
    let assembly = assemblies[id];
    if assembly.prototype == NO_PROTOTYPE { return; }
    let prototype = prototypes[assembly.prototype];
    if prototype.near_count == 0u { return; }

    let world_from_assembly = assembly_uniforms[assembly.instance_slot].world_from_local;
    let m = world_from_assembly;
    let center = vec4(prototype.center, 1.0) * m;
    var pixels = 0.0;
    var sway = 0.0;
    var shadow_share = 0.0;
    for (var i = 0u; i < params.camera_count; i += 1u) {
        let camera = params.cameras[i];
        pixels = max(pixels, projected_error(camera, prototype, world_from_assembly));
        let distance = length(center - camera.position);
        sway = max(sway, fade(distance, params.wind.distance));
        // From the origin or the middle, whichever is farther: `classify_animated_shadow_casters` measures
        // from either, and a caster that becomes static must have come to rest.
        let to_origin = length(vec3(m[0].w, m[1].w, m[2].w) - camera.position);
        shadow_share = max(shadow_share, fade(max(distance, to_origin), params.wind.shadow_distance));
    }
    // Nothing to choose from.
    if prototype.far_count == 0u {
        wishes[id].sway = sway;
        wishes[id].shadow_share = shadow_share;
        return;
    }
    let ratio = pixels / params.lod_error_pixels;
    let own = wish(ratio);
    wishes[id] = Wish(own, ratio, sway, shadow_share);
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

    let own = wishes[id].bucket;
    let near = prototype.far_count == 0u || own > state.cut;
    // At rest before the switch, wherever the budget puts it, so that the switch does not show.
    if !near {
        wishes[id].sway = 0.0;
    } else if prototype.far_count != 0u {
        let error = wishes[id].ratio / exp2(f32(state.cut) / BUCKETS_PER_OCTAVE);
        wishes[id].sway *= ease((error - FADE_ERROR.x) / (FADE_ERROR.y - FADE_ERROR.x));
    }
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

/// The sway with its gusts at `at` (x), and the flutter, -1 to 1 (y).
fn waves(wind: Wind, at: vec3<f32>) -> vec2<f32> {
    let t = wind.time * wind.frequency;
    let phase = dot(at.xz, vec2(0.37, 0.21));
    let sway = sin(t + phase) * 0.6 + sin(t * 2.3 + phase * 1.7) * 0.3;
    let gust = 0.5 + 0.5 * sin(wind.time * 0.37 + at.x * 0.05 + at.z * 0.03);
    return vec2(0.4 + 0.5 * sway + wind.gust * gust, sin(t * 5.1 + phase * 3.3));
}

/// Turns the affine transform `m` (as `affine_mul`) by the rotation vector `turn` about `pivot`.
fn turn_about(m: mat3x4<f32>, pivot: vec3<f32>, turn: vec3<f32>) -> mat3x4<f32> {
    let angle = length(turn);
    if angle < 1e-6 { return m; }
    let k = turn / angle;
    let s = sin(angle);
    let c = cos(angle);
    let t = k * (1.0 - c);
    let x = m[0] - vec4(0.0, 0.0, 0.0, pivot.x);
    let y = m[1] - vec4(0.0, 0.0, 0.0, pivot.y);
    let z = m[2] - vec4(0.0, 0.0, 0.0, pivot.z);
    return mat3x4(
        (c + t.x * k.x) * x + (t.x * k.y - s * k.z) * y + (t.x * k.z + s * k.y) * z + vec4(0.0, 0.0, 0.0, pivot.x),
        (t.y * k.x + s * k.z) * x + (c + t.y * k.y) * y + (t.y * k.z - s * k.x) * z + vec4(0.0, 0.0, 0.0, pivot.y),
        (t.z * k.x - s * k.y) * x + (t.z * k.y + s * k.x) * y + (c + t.z * k.z) * z + vec4(0.0, 0.0, 0.0, pivot.z),
    );
}

/// Where `wind` has moved the part at `rest` of an assembly that sways by `sway`: see
/// `assembly_wind.rs`. `rest` itself, bit for bit, without wind or sway.
fn swayed(
    wind: Wind,
    sway: f32,
    world_from_assembly: mat3x4<f32>,
    part: Part,
    rest: mat3x4<f32>,
) -> mat3x4<f32> {
    let amplitude = wind.amplitude * sway;
    if amplitude == 0.0 { return rest; }
    let push = vec3(wind.direction.x, -SAG, wind.direction.y);
    var m = rest;
    if part.flutter != 0.0 {
        let origin = vec3(rest[0].w, rest[1].w, rest[2].w);
        let angle = wind.flutter * part.flutter * amplitude * waves(wind, origin).y;
        m = turn_about(m, origin, cross(vec3(0.0, 1.0, 0.0), push) * angle);
    }
    for (var i = part.bone; i != NO_BONE; i = bones[i].parent) {
        let bone = bones[i];
        let direction = vec4(bone.direction, 0.0) * world_from_assembly;
        if bone.give == 0.0 || all(direction == vec3(0.0)) { continue; }
        let joint = vec4(bone.pivot, 1.0) * world_from_assembly;
        let wave = waves(wind, joint);
        let angle = wind.branch * bone.give * amplitude * (wave.x + 0.15 * wave.y);
        m = turn_about(m, joint, cross(normalize(direction), push) * angle);
    }
    let root = vec3(world_from_assembly[0].w, world_from_assembly[1].w, world_from_assembly[2].w);
    let lean = push * (wind.sway * amplitude * waves(wind, root).x);
    let height = m[1] - vec4(0.0, 0.0, 0.0, root.y);
    return mat3x4(m[0] + lean.x * height, m[1] + lean.y * height, m[2] + lean.z * height);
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
    let sway = decided_wishes[item.assembly].sway;
    let rest = affine_mul(world_from_assembly, part.assembly_from_part);
    let previous_rest = affine_mul(previous_world_from_assembly, part.assembly_from_part);
    let moved = swayed(params.wind, sway, world_from_assembly, part, rest);
    write_meshlet_instance_of(
        index,
        part.template_slot,
        assembly_slot,
        moved,
        // With this frame's `sway`: from one frame to the next it changes by a sliver of the motion.
        swayed(params.previous_wind, sway, previous_world_from_assembly, part, previous_rest),
    );
    // The moved ones only (`swayed` returns the others as they are).
    if params.shadow_poses != 0u && params.wind.amplitude * sway != 0.0 {
        producer_instance_uniforms[producer_range.first_instance + index].flags |= MESH_FLAGS_MESHLET_SWAYS_BIT;
        let dynamic = (producer_instance_uniforms[assembly_slot].flags & MESH_FLAGS_VSM_DYNAMIC_BIT) != 0u;
        let share = select(0.0, decided_wishes[item.assembly].shadow_share, dynamic);
        // Between two poses this close a blend of the matrices is as good as rigid.
        shadow_poses.world_from_local[index] = rest * (1.0 - share) + moved * share;
    }
    if index == 0u {
        shadow_poses.first_instance = producer_range.first_instance;
    }
}
