//! Compute passes that write meshlet instances: each has a range of slots behind the entities' own in
//! the per-instance buffers, which every view culls and draws like any other instance. The assemblies
//! are one ([`MeshletAssembly3d`](super::MeshletAssembly3d), `assembly_manager.rs`).

use super::{instance_manager::InstanceManager, shadow_changes::ReportedShadowBoxes};
use bevy_ecs::{prelude::*, schedule::SystemSet, system::SystemParam};
use bevy_light::WorldBox;
use bevy_math::{UVec4, Vec3};
use bevy_render::{
    render_resource::{binding_types::*, *},
    renderer::{PendingCommandBuffers, RenderDevice, RenderQueue},
    sync_world::MainEntity,
};

/// Threads per workgroup of the instance culls: ranges are multiples of it.
const WORKGROUP: u32 = 128;

/// When a producer of meshlet instances runs, in the render app. See [`MeshletInstanceProducers`].
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MeshletProducerSystems {
    /// `Render` schedule: the materials of this frame are known, the instance buffers not made yet.
    /// Look up templates and [`MeshletInstanceProducers::reserve`] slots here.
    Reserve,
    /// `RenderGraph` schedule, before the first view: write the instances here.
    Write,
}

/// A producer registered with [`MeshletInstanceProducers::register`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshletProducerId(usize);

/// This frame's slots of a producer.
#[derive(Clone)]
pub struct MeshletProducerRange {
    /// The instance slot of the producer's index 0. It can change from frame to frame.
    pub first_instance: u32,
    /// How many instances the producer may write: what it reserved, rounded up to 128.
    pub slots: u32,
    /// The workgroups of 128 the views look at, as indirect dispatch arguments. The producer writes
    /// `meshlet_dispatch_args(count)` here; until it does, the range draws nothing. Not part of
    /// [`Self::bind_group`]: a dispatch cannot bind a buffer writable that it also takes its arguments from.
    pub dispatch_args: Buffer,
    /// Group 1 of `bevy_pbr::meshlet::instance_producers`
    /// ([`MeshletInstanceProducers::bind_group_layout`]).
    pub bind_group: BindGroup,
}

struct Producer {
    label: &'static str,
    reserved: u32,
    dispatch_args: Option<Buffer>,
    uniform: UniformBuffer<UVec4>,
    range: Option<MeshletProducerRange>,
}

/// Render world: the compute passes that write meshlet instances, for geometry the CPU should not
/// place one by one (grass, debris).
///
/// What an instance looks like comes from a template, an ordinary meshlet entity with
/// [`MeshletInstanceTemplate`](super::MeshletInstanceTemplate); the pass gives it a transform. The
/// smallest producer, with one template:
///
/// ```ignore
/// #[derive(Resource)]
/// struct Tufts { producer: MeshletProducerId, template: Entity /* main world */, /* pipeline, buffers */ }
///
/// // RenderStartup, after `MeshletPlugin` was built:
/// //     let producer = producers.register("tufts");
/// //     pipeline layout: [your own group 0, producers.bind_group_layout().clone()]
///
/// // Render, in MeshletProducerSystems::Reserve
/// fn reserve(tufts: Res<Tufts>, scene: MeshletProducerScene, mut producers: ResMut<MeshletInstanceProducers>) {
///     // `template.slot` goes to the shader. None while its mesh or material is loading.
///     let template = scene.template(tufts.template);
///     producers.reserve(tufts.producer, if template.is_some() { TUFTS } else { 0 });
/// }
///
/// // RenderGraph, in MeshletProducerSystems::Write
/// fn write(tufts: Res<Tufts>, producers: Res<MeshletInstanceProducers>, /* device, pending buffers */) {
///     let Some(range) = producers.range(tufts.producer) else { return };
///     // pass.set_bind_group(0, own_group); pass.set_bind_group(1, &range.bind_group);
///     // pass.dispatch_workgroups(TUFTS.div_ceil(128), 1, 1);
/// }
/// ```
///
/// ```wgsl
/// import bevy_pbr::meshlet::instance_producers::{write_meshlet_instance, hide_meshlet_instance, meshlet_dispatch_args,
///     producer_range};
/// @group(0) @binding(0) var<storage, read_write> args: array<u32, 3>; // range.dispatch_args
/// @group(0) @binding(1) var<uniform> template_slot: u32;
///
/// @compute @workgroup_size(128)
/// fn write(@builtin(global_invocation_id) id: vec3<u32>) {
///     if id.x == 0u {
///         let a = meshlet_dispatch_args(TUFTS, producer_range.dispatch_width);
///         args = array(a.x, a.y, a.z);
///     }
///     if id.x >= TUFTS { hide_meshlet_instance(id.x); return; }
///     let m = mat3x4(vec4(1.0, 0.0, 0.0, f32(id.x)), vec4(0.0, 1.0, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0));
///     write_meshlet_instance(id.x, template_slot, m, m);
/// }
/// ```
///
/// - Write every instance every frame: a range moves when an earlier one changes its size or the
///   entities need more slots, and its old contents do not come along. That is safe for occlusion
///   culling and motion vectors: the culls keep nothing per instance slot from one frame to the next
///   (only each view's depth pyramid), and where an instance was is what the pass writes as
///   `previous_world_from_local`.
/// - Reserve what the scene can need and keep it: another size makes all instance buffers again.
/// - `Visibility`, `RenderLayers` and `NotShadowCaster` of a template hold for its instances.
/// - Shadows kept from earlier frames (virtual shadow map pages, staggered cascades) do not notice
///   what a pass writes. Mark the templates `NotShadowCaster`, or report the boxes that change with
///   [`MeshletProducerScene::invalidate_shadows`].
#[derive(Resource)]
pub struct MeshletInstanceProducers {
    producers: Vec<Producer>,
    layout: BindGroupLayoutDescriptor,
}

impl Default for MeshletInstanceProducers {
    fn default() -> Self {
        let write = || storage_buffer_sized(false, None);
        Self {
            producers: Vec::new(),
            layout: BindGroupLayoutDescriptor::new(
                "meshlet_instance_producer_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        uniform_buffer::<UVec4>(false),
                        write(),
                        write(),
                        write(),
                        write(),
                        write(),
                        write(),
                    ),
                ),
            ),
        }
    }
}

/// The first index of each producer's range behind the entities' slots, and the slots of all.
fn stack(reserved: impl Iterator<Item = u32>) -> (Vec<u32>, u32) {
    let mut end = 0;
    let firsts = reserved
        .map(|slots| {
            let first = end;
            end += slots;
            first
        })
        .collect();
    (firsts, end)
}

impl MeshletInstanceProducers {
    /// Adds a producer, without slots. `label` names its buffers.
    pub fn register(&mut self, label: &'static str) -> MeshletProducerId {
        self.producers.push(Producer {
            label,
            reserved: 0,
            dispatch_args: None,
            uniform: UniformBuffer::default(),
            range: None,
        });
        MeshletProducerId(self.producers.len() - 1)
    }

    /// Asks for `slots` instances (rounded up to 128) from this frame on, until the next call. In
    /// [`MeshletProducerSystems::Reserve`].
    pub fn reserve(&mut self, producer: MeshletProducerId, slots: u32) {
        self.producers[producer.0].reserved = slots.next_multiple_of(WORKGROUP);
    }

    /// The producer's slots in this frame, from `RenderSystems::PrepareBindGroups` on. `None` while it
    /// reserved none.
    pub fn range(&self, producer: MeshletProducerId) -> Option<&MeshletProducerRange> {
        self.producers[producer.0].range.as_ref()
    }

    /// Layout of [`MeshletProducerRange::bind_group`].
    pub fn bind_group_layout(&self) -> &BindGroupLayoutDescriptor {
        &self.layout
    }

    /// The ranges the views cull after the entities' slots.
    pub(crate) fn ranges(&self) -> impl Iterator<Item = &MeshletProducerRange> {
        self.producers
            .iter()
            .filter_map(|producer| producer.range.as_ref())
    }

    /// Slots of all producers.
    pub(crate) fn reserved(&self) -> u32 {
        stack(self.producers.iter().map(|producer| producer.reserved)).1
    }

    /// Before the instance buffers are made: no producer has a range.
    pub(crate) fn clear_ranges(&mut self) {
        for producer in &mut self.producers {
            producer.range = None;
        }
    }

    /// After the instance buffers are made with room for [`Self::reserved`]: this frame's ranges.
    pub(crate) fn prepare_ranges(
        &mut self,
        instances: &InstanceManager,
        pipeline_cache: &PipelineCache,
        device: &RenderDevice,
        queue: &RenderQueue,
    ) {
        let Some(capacity) = instances.gpu_range() else {
            return;
        };
        let (firsts, _) = stack(self.producers.iter().map(|producer| producer.reserved));
        for (producer, first) in self.producers.iter_mut().zip(firsts) {
            if producer.reserved == 0 {
                continue;
            }
            let first_instance = capacity.cpu + first;
            let uniform = UVec4::new(
                first_instance,
                producer.reserved,
                device.limits().max_compute_workgroups_per_dimension,
                0,
            );
            if *producer.uniform.get() != uniform || producer.uniform.buffer().is_none() {
                producer.uniform.set(uniform);
                producer.uniform.write_buffer(device, queue);
            }
            let dispatch_args = producer.dispatch_args.get_or_insert_with(|| {
                device.create_buffer(&BufferDescriptor {
                    label: Some(producer.label),
                    size: 12,
                    usage: BufferUsages::STORAGE | BufferUsages::INDIRECT | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            producer.range = Some(MeshletProducerRange {
                first_instance,
                slots: producer.reserved,
                dispatch_args: dispatch_args.clone(),
                bind_group: device.create_bind_group(
                    producer.label,
                    &pipeline_cache.get_bind_group_layout(&self.layout),
                    &BindGroupEntries::sequential((
                        producer.uniform.binding().unwrap(),
                        instances.instance_uniforms.binding().unwrap(),
                        instances.instance_aabbs.binding().unwrap(),
                        instances.instance_material_ids.binding().unwrap(),
                        instances.instance_raster_bins.binding().unwrap(),
                        instances.instance_stand_in_groups.binding().unwrap(),
                        instances.instance_bvh_root_nodes.binding().unwrap(),
                    )),
                ),
            });
        }
    }
}

/// A template as a producer's instances are drawn from it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletProducerTemplate {
    /// Its instance slot, for `write_meshlet_instance`. Fixed while the template exists.
    pub slot: u32,
    /// The mesh's box, in the template's space.
    pub center: Vec3,
    pub half_extent: Vec3,
}

/// What a producer needs to know from, and tell, the scene, in [`MeshletProducerSystems::Reserve`].
#[derive(SystemParam)]
pub struct MeshletProducerScene<'w> {
    instances: ResMut<'w, InstanceManager>,
    reported: Res<'w, ReportedShadowBoxes>,
}

impl MeshletProducerScene<'_> {
    /// The template of a main world entity, or `None` while it cannot be drawn from: hidden, or its
    /// mesh, material or mask is not ready.
    pub fn template(&self, template: Entity) -> Option<MeshletProducerTemplate> {
        let drawn = self.instances.template(MainEntity::from(template))?;
        Some(MeshletProducerTemplate {
            slot: drawn.slot,
            center: drawn.center,
            half_extent: drawn.half_extent,
        })
    }

    /// Shadow casters a producer writes came, left, moved or changed their mask in `world_box`:
    /// shadows kept from earlier frames are drawn again there. For a move report the old and the new
    /// box.
    ///
    /// The pages of a virtual shadow map follow in this frame, staggered cascades
    /// ([`bevy_light::StaggeredCascades`]) one or two frames later: the main world decides which are
    /// drawn. A main world system that knows of the change can push the box to
    /// [`bevy_light::ShadowCasterChanges`] itself and lose no frame.
    pub fn invalidate_shadows(&mut self, world_box: WorldBox) {
        self.instances.shadow_box_changes.push(world_box);
        self.reported.push(world_box);
    }
}

/// Before the producers write: a range whose producer writes nothing this frame draws nothing, instead
/// of what older arguments say.
pub(crate) fn clear_meshlet_producer_dispatches(
    producers: Res<MeshletInstanceProducers>,
    device: Res<RenderDevice>,
    mut pending: ResMut<PendingCommandBuffers>,
) {
    let mut ranges = producers.ranges().peekable();
    if ranges.peek().is_none() {
        return;
    }
    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("meshlet_clear_producer_dispatches"),
    });
    for range in ranges {
        encoder.clear_buffer(&range.dispatch_args, 0, None);
    }
    pending.push_encoder(encoder, "meshlet_clear_producer_dispatches");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_whole_workgroups_and_do_not_overlap() {
        let mut producers = MeshletInstanceProducers::default();
        let ids = ["a", "b", "c"].map(|label| producers.register(label));
        assert_eq!(producers.reserved(), 0, "no slots without a reservation");
        for (id, slots) in ids.into_iter().zip([1, 0, 300]) {
            producers.reserve(id, slots);
        }
        assert_eq!(producers.reserved(), 128 + 384);
        let (firsts, _) = stack(producers.producers.iter().map(|p| p.reserved));
        assert_eq!(firsts, [0, 128, 128], "an empty range takes no room");
        producers.reserve(ids[0], 0);
        assert_eq!(producers.reserved(), 384, "slots are given back");
        assert!(
            producers.range(ids[2]).is_none(),
            "the buffers are not made"
        );
    }
}
