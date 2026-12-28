//! Assemblies in the render world: which there are, what their prototypes are made of, and the
//! compute pass that writes their parts into the GPU range of the instances
//! (`expand_assemblies.wesl`).
//!
//! An assembly has an ordinary instance slot for its transform, visibility and shadow flags
//! ([`SlotKind::Assembly`]), but is not drawn itself; its parts look up the assembly's visibility
//! bit. The parts copy what they look like from the slots of their templates. So the CPU uploads an
//! assembly when it changes, as any instance, and nothing for its parts.

use super::{
    assembly_wind::{AssemblyWinds, GpuWind},
    asset::MeshletAabb,
    gpu_instances::{GpuRangePlan, PartCounts},
    instance_manager::{DrawnTemplate, ExtractedInstance, InstanceManager, SlotKind},
    instance_producers::{MeshletInstanceProducers, MeshletProducerId},
    instance_slots::{SlotBuffer, SlotTable},
    MeshletAssembly, MeshletAssembly3d, MeshletGpuInstanceBudget, MeshletLodError,
    MeshletPartPlacement, NoMeshletRendering,
};
use crate::{virtual_shadows::ViewVirtualShadowMap, PreviousGlobalTransform, StandInGroup};
use alloc::sync::Arc;
use bevy_asset::{load_embedded_asset, AssetServer};
use bevy_camera::{
    primitives::Aabb,
    visibility::{InheritedVisibility, RenderLayers},
    Camera3d, MainPassResolutionOverride,
};
use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_light::{DynamicShadowCaster, NotShadowCaster, NotShadowReceiver, WorldBox};
use bevy_math::{Affine3, Affine3A, Affine3Ext, Vec3, Vec3A, Vec4, Vec4Swizzles};
use bevy_platform::sync::Mutex;
use bevy_render::{
    render_resource::{binding_types::*, *},
    renderer::{PendingCommandBuffers, RenderDevice, RenderQueue},
    sync_world::{MainEntity, MainEntityHashMap},
    view::ExtractedView,
    Extract,
};
use bevy_transform::components::GlobalTransform;
use bevy_utils::default;
use core::mem;

/// `Assembly` of the shader.
#[derive(ShaderType, Clone, Copy, Debug, PartialEq)]
struct GpuAssembly {
    instance_slot: u32,
    prototype: u32,
}

impl GpuAssembly {
    const NO_PROTOTYPE: u32 = u32::MAX;
    const NONE: Self = Self {
        instance_slot: 0,
        prototype: Self::NO_PROTOTYPE,
    };
}

/// `Prototype` of the shader.
#[derive(ShaderType, Clone, Copy, Debug, Default, PartialEq)]
struct GpuPrototype {
    center: Vec3,
    radius: f32,
    far_error: f32,
    near_first: u32,
    near_count: u32,
    far_first: u32,
    far_count: u32,
}

/// `Part` of the shader.
#[derive(ShaderType, Clone, Copy, Debug, PartialEq)]
struct GpuPart {
    assembly_from_part: [Vec4; 3],
    template_slot: u32,
    /// Index into the shader's `bones`, or [`GpuBone::NO_BONE`].
    bone: u32,
    flutter: f32,
}

/// `Bone` of the shader.
#[derive(ShaderType, Clone, Copy, Debug, PartialEq)]
struct GpuBone {
    pivot: Vec3,
    /// As [`GpuPart::bone`].
    parent: u32,
    /// Of length 1, or 0.
    direction: Vec3,
    give: f32,
}

impl GpuBone {
    const NO_BONE: u32 = u32::MAX;
}

/// The bones of an assembly, whose first gets the index `first`.
fn gpu_bones(assembly: &MeshletAssembly, first: u32) -> impl Iterator<Item = GpuBone> + '_ {
    assembly
        .bones
        .iter()
        .enumerate()
        .map(move |(i, bone)| GpuBone {
            pivot: bone.pivot,
            // A parent that is not before its child would make the shader's walk to the root a circle.
            parent: match bone.parent {
                Some(parent) if usize::from(parent) < i => first + u32::from(parent),
                _ => GpuBone::NO_BONE,
            },
            direction: bone.direction.normalize_or_zero(),
            give: bone.give(),
        })
}

/// `Camera` of the shader.
#[derive(ShaderType, Clone, Copy, Debug, PartialEq)]
struct GpuCamera {
    position: Vec3,
    near: f32,
    pixels_per_unit: f32,
    orthographic: u32,
}

/// `Params` of the shader.
#[derive(ShaderType, Clone, Debug, Default, PartialEq)]
struct GpuParams {
    reserved: u32,
    limit: u32,
    mandatory: u32,
    assembly_count: u32,
    dispatch_width: u32,
    lod_error_pixels: f32,
    camera_count: u32,
    rest_transforms: u32,
    wind: GpuWind,
    previous_wind: GpuWind,
    #[shader(size(runtime))]
    cameras: Vec<GpuCamera>,
}

/// Bytes of the shader's `State`, and of its counters, which are read back.
const STATE_SIZE: u64 = (5 + 128) * 4;
/// Bytes of the shader's `Wish`.
const WISH_SIZE: u64 = 3 * 4;
pub(crate) const COUNTERS_SIZE: u64 = 4 * 4;

/// Bytes of the shader's `RestTransforms` for `instances`.
pub(crate) const fn rest_transforms_size(instances: u32) -> u64 {
    16 + 48 * instances as u64
}

/// A prototype in the render world.
struct Prototype {
    assembly: MeshletAssembly,
    /// The templates of each representation, without repeats, as they were when the tables were
    /// built.
    near: Vec<(MainEntity, Option<DrawnTemplate>)>,
    far: Vec<(MainEntity, Option<DrawnTemplate>)>,
    /// The parts' box in the assembly's space, while a representation is loaded.
    bounds: Option<Aabb>,
    /// Index into the shader's `prototypes`.
    index: u32,
    /// The slots of the assemblies that use this prototype, at most once each.
    assemblies: Vec<u32>,
    counts: PartCounts,
    /// The component changed since the tables were built.
    changed: bool,
}

/// Whether every template of a representation is loaded (`false` when it has none).
fn loaded(templates: &[(MainEntity, Option<DrawnTemplate>)]) -> bool {
    !templates.is_empty() && templates.iter().all(|(_, drawn)| drawn.is_some())
}

impl Prototype {
    fn new(assembly: MeshletAssembly) -> Self {
        let unique = |entities: &mut dyn Iterator<Item = Entity>| {
            let mut entities: Vec<Entity> = entities.collect();
            entities.sort_unstable();
            entities.dedup();
            entities
                .into_iter()
                .map(|entity| (MainEntity::from(entity), None))
                .collect()
        };
        Self {
            near: unique(&mut assembly.placements.iter().map(|part| part.template)),
            far: unique(&mut assembly.far.iter().copied()),
            assembly,
            bounds: None,
            index: 0,
            assemblies: Vec::new(),
            counts: PartCounts::default(),
            changed: true,
        }
    }

    /// Adds `slot` to the prototype's assemblies; the caller checked it was not there yet.
    fn add_assembly(&mut self, slot: u32) {
        self.assemblies.push(slot);
        self.counts.assemblies = self.assemblies.len() as u32;
    }

    /// Drops `slot` from the prototype's assemblies, if it is there.
    fn remove_assembly(&mut self, slot: u32) {
        if let Some(index) = self
            .assemblies
            .iter()
            .position(|&assembly| assembly == slot)
        {
            self.assemblies.swap_remove(index);
            self.counts.assemblies = self.assemblies.len() as u32;
        }
    }

    /// Looks at the templates again; whether the prototype has to be built again.
    fn refresh(&mut self, template: &impl Fn(MainEntity) -> Option<DrawnTemplate>) -> bool {
        let mut changed = mem::take(&mut self.changed);
        for (entity, drawn) in self.near.iter_mut().chain(&mut self.far) {
            let now = template(*entity);
            if *drawn != now {
                *drawn = now;
                changed = true;
            }
        }
        changed
    }

    /// Appends the loaded representations' parts, and makes the shader's prototype and the bounds.
    fn build(&mut self, parts: &mut Vec<GpuPart>, bones: &mut Vec<GpuBone>) -> GpuPrototype {
        let first_bone = bones.len() as u32;
        bones.extend(gpu_bones(&self.assembly, first_bone));
        let bone_count = self.assembly.bones.len();
        let (mut min, mut max) = (Vec3A::INFINITY, Vec3A::NEG_INFINITY);
        let mut add = |templates: &[(MainEntity, Option<DrawnTemplate>)],
                       placements: &mut dyn Iterator<Item = MeshletPartPlacement>|
         -> (u32, u32) {
            let first = parts.len() as u32;
            if !loaded(templates) {
                return (first, 0);
            }
            for part in placements {
                let transform = part.transform;
                let found = templates
                    .binary_search_by_key(&part.template, |(entity, _)| entity.id())
                    .ok();
                let Some(drawn) = found.and_then(|i| templates[i].1) else {
                    continue;
                };
                let part_box = WorldBox::from_aabb(
                    &Aabb {
                        center: drawn.center.into(),
                        half_extents: drawn.half_extent.into(),
                    },
                    &GlobalTransform::from(transform),
                );
                min = min.min(part_box.min);
                max = max.max(part_box.max);
                parts.push(GpuPart {
                    assembly_from_part: Affine3::from(transform).to_transpose(),
                    template_slot: drawn.slot,
                    bone: if usize::from(part.bone) < bone_count {
                        first_bone + u32::from(part.bone)
                    } else {
                        GpuBone::NO_BONE
                    },
                    flutter: part.flutter,
                });
            }
            (first, parts.len() as u32 - first)
        };
        let assembly = &self.assembly;
        let (near_first, near_count) = add(&self.near, &mut assembly.placements.iter().copied());
        let (far_first, far_count) = add(
            &self.far,
            &mut assembly.far.iter().map(|template| MeshletPartPlacement {
                template: *template,
                bone: u16::MAX,
                flutter: 0.0,
                transform: Affine3A::IDENTITY,
            }),
        );
        self.counts.near = near_count;
        self.counts.far = far_count;
        self.bounds =
            (near_count + far_count > 0).then(|| Aabb::from_min_max(min.into(), max.into()));
        let sphere = self.bounds.unwrap_or_default();
        GpuPrototype {
            center: sphere.center.into(),
            radius: sphere.half_extents.length(),
            far_error: self.assembly.far_error,
            near_first,
            near_count,
            far_first,
            far_count,
        }
    }
}

/// An assembly that is not hidden.
#[derive(Clone, Copy)]
struct Assembly {
    prototype: MainEntity,
    instance_slot: u32,
    transform: GlobalTransform,
}

/// The box around the parts of each prototype while it is drawn, for the main world, which does not
/// know the templates' bounds (`shadow_changes.rs`). The number counts up when the parts changed.
#[derive(Resource, Clone, Default)]
pub(crate) struct MeshletAssemblyBounds(pub(crate) Arc<Mutex<EntityHashMap<(u32, Aabb)>>>);

/// The assemblies and prototypes of the scene. See the module's documentation.
#[derive(Resource)]
pub(crate) struct AssemblyManager {
    /// Whose range the parts are written into.
    producer: MeshletProducerId,
    slots: SlotTable,
    /// Per slot of `slots`.
    assemblies: Vec<Option<Assembly>>,
    gpu_assemblies: SlotBuffer<GpuAssembly>,
    prototypes: MainEntityHashMap<Prototype>,
    /// An assembly or the set of prototypes changed: the counts and references are stale.
    changed: bool,
    prototypes_removed: bool,
    /// Counts up when the prototypes' tables are built; `uploaded` is the count last uploaded.
    built: u32,
    uploaded: u32,
    plan: GpuRangePlan,

    gpu_prototypes: StorageBuffer<Vec<GpuPrototype>>,
    gpu_parts: StorageBuffer<Vec<GpuPart>>,
    gpu_bones: StorageBuffer<Vec<GpuBone>>,
    params: StorageBuffer<GpuParams>,
    /// Per assembly, its size on screen and how much it sways (`wishes`).
    wishes: Option<Buffer>,
    /// Per instance of the GPU range, its assembly and part.
    work_items: Option<Buffer>,
    state: Option<Buffer>,
    /// Per instance of the GPU range, where it rests while the wind has moved it: written for virtual
    /// shadow maps only, whose cached pages hold the rest pose (`virtual_shadow_pages.wesl`).
    rest_transforms: Option<Buffer>,
    bind_groups: Option<(BindGroup, BindGroup)>,
}

impl AssemblyManager {
    pub(crate) fn new(producer: MeshletProducerId) -> Self {
        let mut gpu_prototypes = StorageBuffer::<Vec<GpuPrototype>>::default();
        gpu_prototypes.set_label(Some("meshlet_assembly_prototypes"));
        let mut gpu_parts = StorageBuffer::<Vec<GpuPart>>::default();
        gpu_parts.set_label(Some("meshlet_assembly_parts"));
        let mut gpu_bones = StorageBuffer::<Vec<GpuBone>>::default();
        gpu_bones.set_label(Some("meshlet_assembly_bones"));
        let mut params = StorageBuffer::<GpuParams>::default();
        params.set_label(Some("meshlet_assembly_params"));
        Self {
            producer,
            slots: SlotTable::default(),
            assemblies: Vec::new(),
            gpu_assemblies: SlotBuffer::new("meshlet_assemblies"),
            prototypes: default(),
            changed: false,
            prototypes_removed: false,
            built: 0,
            uploaded: 0,
            plan: GpuRangePlan::default(),
            gpu_prototypes,
            gpu_parts,
            gpu_bones,
            params,
            wishes: None,
            work_items: None,
            state: None,
            rest_transforms: None,
            bind_groups: None,
        }
    }

    fn set(&mut self, entity: MainEntity, assembly: Assembly) {
        let slot = self.slots.insert(entity);
        let index = slot as usize;
        if index == self.assemblies.len() {
            self.assemblies.push(None);
            self.gpu_assemblies.set(slot, GpuAssembly::NONE);
        }
        let old = self.assemblies[index].replace(assembly);
        if old.is_none_or(|old| old.prototype != assembly.prototype) {
            if let Some(old) = old
                && let Some(prototype) = self.prototypes.get_mut(&old.prototype)
            {
                prototype.remove_assembly(slot);
            }
            if let Some(prototype) = self.prototypes.get_mut(&assembly.prototype) {
                prototype.add_assembly(slot);
            }
            self.changed = true;
        }
        let gpu = GpuAssembly {
            instance_slot: assembly.instance_slot,
            prototype: self
                .prototypes
                .get(&assembly.prototype)
                .map_or(GpuAssembly::NO_PROTOTYPE, |prototype| prototype.index),
        };
        if *self.gpu_assemblies.get(slot) != gpu {
            self.gpu_assemblies.set(slot, gpu);
        }
        self.changed |= old.is_none_or(|old| old.instance_slot != assembly.instance_slot);
    }

    fn remove(&mut self, entity: MainEntity) {
        let Some(slot) = self.slots.remove(entity) else {
            return;
        };
        if let Some(old) = self.assemblies[slot as usize].take()
            && let Some(prototype) = self.prototypes.get_mut(&old.prototype)
        {
            prototype.remove_assembly(slot);
        }
        self.gpu_assemblies.set(slot, GpuAssembly::NONE);
        let len = self.slots.len();
        self.assemblies.truncate(len as usize);
        self.gpu_assemblies.truncate(len);
        self.changed = true;
    }

    /// Puts a prototype in place, keeping the assemblies that point at its entity.
    fn insert_prototype(&mut self, entity: MainEntity, mut prototype: Prototype) {
        prototype.assemblies = match self.prototypes.get_mut(&entity) {
            Some(old) => mem::take(&mut old.assemblies),
            None => (0..self.assemblies.len() as u32)
                .filter(|&slot| {
                    self.assemblies[slot as usize]
                        .is_some_and(|assembly| assembly.prototype == entity)
                })
                .collect(),
        };
        prototype.counts.assemblies = prototype.assemblies.len() as u32;
        self.prototypes.insert(entity, prototype);
    }

    /// Removes the prototype of `entity`: its assemblies lose their parts and the shadows kept
    /// under them.
    fn remove_prototype(&mut self, entity: MainEntity, instances: &mut InstanceManager) {
        let Some(prototype) = self.prototypes.remove(&entity) else {
            return;
        };
        self.prototypes_removed = true;
        for &slot in &prototype.assemblies {
            let Some(assembly) = self.assemblies[slot as usize] else {
                continue;
            };
            instances.assembly_parts_changed(assembly.instance_slot, None);
            let gpu = GpuAssembly {
                instance_slot: assembly.instance_slot,
                prototype: GpuAssembly::NO_PROTOTYPE,
            };
            if *self.gpu_assemblies.get(slot) != gpu {
                self.gpu_assemblies.set(slot, gpu);
            }
        }
    }

    /// The caster box of an assembly at `transform`, while its prototype is drawn.
    fn world_box(&self, prototype: MainEntity, transform: &GlobalTransform) -> Option<WorldBox> {
        let bounds = self.prototypes.get(&prototype)?.bounds?;
        Some(WorldBox::from_aabb(&bounds, transform))
    }

    /// Rebuilds the prototypes that changed and the assemblies' references to them, and sizes the
    /// GPU range. `can_draw` is whether the pass can run: until then no prototype counts as loaded, so
    /// that shadows cached meanwhile are drawn again once it does.
    fn update(
        &mut self,
        instances: &mut InstanceManager,
        bounds: &MeshletAssemblyBounds,
        budget: u32,
        can_draw: bool,
    ) {
        let template = |entity| can_draw.then(|| instances.template(entity)).flatten();
        let rebuilt: Vec<MainEntity> = self
            .prototypes
            .iter_mut()
            .filter_map(|(entity, prototype)| prototype.refresh(&template).then_some(*entity))
            .collect();

        if !rebuilt.is_empty() || mem::take(&mut self.prototypes_removed) {
            // Everything is packed again: prototypes are few and change rarely.
            let indices: MainEntityHashMap<u32> = self
                .prototypes
                .iter()
                .map(|(entity, prototype)| (*entity, prototype.index))
                .collect();
            let parts = self.gpu_parts.get_mut();
            let prototypes = self.gpu_prototypes.get_mut();
            let bones = self.gpu_bones.get_mut();
            parts.clear();
            prototypes.clear();
            bones.clear();
            let mut order: Vec<MainEntity> = self.prototypes.keys().copied().collect();
            order.sort_unstable();
            for entity in &order {
                let prototype = self.prototypes.get_mut(entity).unwrap();
                prototype.index = prototypes.len() as u32;
                prototypes.push(prototype.build(parts, bones));
            }
            if bones.is_empty() {
                // A buffer cannot be empty.
                bones.push(GpuBone {
                    pivot: Vec3::ZERO,
                    parent: GpuBone::NO_BONE,
                    direction: Vec3::ZERO,
                    give: 0.0,
                });
            }
            self.changed = true;

            self.built = self.built.wrapping_add(1);
            let mut shared = bounds.0.lock().unwrap();
            shared.retain(|entity, _| self.prototypes.contains_key(&MainEntity::from(*entity)));
            for entity in &rebuilt {
                match self.prototypes[entity].bounds {
                    Some(aabb) => shared.insert(entity.id(), (self.built, aabb)),
                    None => shared.remove(&entity.id()),
                };
            }
            drop(shared);

            // Only the assemblies of prototypes whose index moved or whose parts were built again
            // have a new GPU entry; the others keep theirs.
            for (entity, prototype) in &self.prototypes {
                let built_again = rebuilt.contains(entity);
                if !built_again && indices.get(entity) == Some(&prototype.index) {
                    continue;
                }
                for &slot in &prototype.assemblies {
                    let Some(assembly) = self.assemblies[slot as usize] else {
                        continue;
                    };
                    let gpu = GpuAssembly {
                        instance_slot: assembly.instance_slot,
                        prototype: prototype.index,
                    };
                    if *self.gpu_assemblies.get(slot) != gpu {
                        self.gpu_assemblies.set(slot, gpu);
                    }
                    if built_again {
                        let box_ = prototype
                            .bounds
                            .map(|aabb| WorldBox::from_aabb(&aabb, &assembly.transform));
                        instances.assembly_parts_changed(assembly.instance_slot, box_);
                    }
                }
            }
        }

        self.plan = GpuRangePlan::new(
            budget,
            self.plan.reserved,
            self.prototypes.values().map(|prototype| prototype.counts),
        );
        self.changed = false;
    }

    /// The counters of this frame's expansion (`MeshletCapacity`), if it runs.
    pub(crate) fn counters(&self) -> Option<&Buffer> {
        self.bind_groups.as_ref()?;
        self.state.as_ref()
    }

    /// The rest transforms this frame's expansion writes, if it runs.
    pub(crate) fn rest_transforms(&self) -> Option<&Buffer> {
        self.bind_groups.as_ref()?;
        self.rest_transforms.as_ref()
    }

    /// Slots of the GPU range the assemblies may use.
    pub(crate) fn instance_limit(&self) -> u32 {
        self.plan.limit
    }
}

type ChangedAssembly = Or<(
    Changed<MeshletAssembly3d>,
    Changed<InheritedVisibility>,
    Changed<GlobalTransform>,
    // Also set in the frame after an assembly stopped moving, as for an instance.
    Changed<PreviousGlobalTransform>,
    Changed<RenderLayers>,
    Added<NotShadowReceiver>,
    Added<NotShadowCaster>,
    Added<DynamicShadowCaster>,
    Changed<StandInGroup>,
)>;

/// Extracts the prototypes and assemblies that changed. Runs after the instances' extraction, which
/// clears the frame's shadow box changes.
pub(crate) fn extract_meshlet_assemblies(
    mut manager: ResMut<AssemblyManager>,
    mut instances: ResMut<InstanceManager>,
    changed_prototypes: Extract<Query<(Entity, &MeshletAssembly), Changed<MeshletAssembly>>>,
    prototypes: Extract<Query<(), With<MeshletAssembly>>>,
    mut removed_prototypes: Extract<RemovedComponents<MeshletAssembly>>,
    changed: Extract<Query<Entity, (With<MeshletAssembly3d>, ChangedAssembly)>>,
    assemblies: Extract<
        Query<(
            &MeshletAssembly3d,
            &InheritedVisibility,
            &GlobalTransform,
            Option<&PreviousGlobalTransform>,
            Option<&RenderLayers>,
            Has<NotShadowReceiver>,
            Has<NotShadowCaster>,
            Has<DynamicShadowCaster>,
            Option<&StandInGroup>,
        )>,
    >,
    mut removed: Extract<RemovedComponents<MeshletAssembly3d>>,
    mut removed_layers: Extract<RemovedComponents<RenderLayers>>,
    mut removed_not_receivers: Extract<RemovedComponents<NotShadowReceiver>>,
    mut removed_not_casters: Extract<RemovedComponents<NotShadowCaster>>,
    mut removed_dynamic_casters: Extract<RemovedComponents<DynamicShadowCaster>>,
    mut removed_stand_in_groups: Extract<RemovedComponents<StandInGroup>>,
) {
    let (manager, instances) = (manager.as_mut(), instances.as_mut());
    for (entity, assembly) in &changed_prototypes {
        // The box stays what it was until the prototype is built again, so that is invalidated too.
        let entity = MainEntity::from(entity);
        let bounds = manager.prototypes.get(&entity).and_then(|old| old.bounds);
        let mut prototype = Prototype::new(assembly.clone());
        prototype.bounds = bounds;
        manager.insert_prototype(entity, prototype);
    }
    for entity in removed_prototypes.read() {
        if !prototypes.contains(entity) {
            manager.remove_prototype(MainEntity::from(entity), instances);
        }
    }

    let mut touched = false;
    for entity in removed.read() {
        if assemblies.contains(entity) {
            continue;
        }
        let entity = MainEntity::from(entity);
        manager.remove(entity);
        // The entity may be an ordinary instance by now.
        if matches!(instances.slot(entity), Some((_, SlotKind::Assembly))) {
            instances.remove_instance(entity);
            touched = true;
        }
    }

    let mut again: Vec<Entity> = removed_layers
        .read()
        .chain(removed_not_receivers.read())
        .chain(removed_not_casters.read())
        .chain(removed_dynamic_casters.read())
        .chain(removed_stand_in_groups.read())
        .filter(|entity| assemblies.contains(*entity))
        .chain(&changed)
        .collect();
    again.sort_unstable();
    again.dedup();
    for entity in again {
        let Ok((
            assembly,
            visibility,
            transform,
            previous_transform,
            render_layers,
            not_shadow_receiver,
            not_shadow_caster,
            dynamic_shadow_caster,
            stand_in_group,
        )) = assemblies.get(entity)
        else {
            continue;
        };
        let entity = MainEntity::from(entity);
        touched = true;
        // A hidden one keeps its instance slot, but the GPU does not expand it.
        if !visibility.get() {
            instances.hide_instance(entity);
            manager.remove(entity);
            continue;
        }
        let prototype = MainEntity::from(assembly.0);
        let affine = transform.affine();
        instances.set_instance(
            entity,
            ExtractedInstance {
                kind: SlotKind::Assembly,
                root_bvh_node: 0,
                aabb: MeshletAabb {
                    center: Vec3::ZERO,
                    half_extent: Vec3::ZERO,
                },
                bvh_depth: 0,
                transform: affine,
                previous_transform: previous_transform.map_or(affine, |t| t.0),
                world_box: manager.world_box(prototype, transform),
                layers: render_layers.cloned().unwrap_or_default(),
                not_shadow_receiver,
                // Vegetation: decals keep drawing on it.
                not_decal_receiver: false,
                not_shadow_caster,
                dynamic_shadow_caster,
                stand_in_group: StandInGroup::gpu_value(stand_in_group),
            },
        );
        let (instance_slot, _) = instances.slot(entity).unwrap();
        manager.set(
            entity,
            Assembly {
                prototype,
                instance_slot,
                transform: *transform,
            },
        );
    }
    if touched {
        instances.finish_extraction();
    }
}

#[derive(Resource)]
pub(crate) struct AssemblyPipelines {
    decide_layout: BindGroupLayoutDescriptor,
    expand_layout: BindGroupLayoutDescriptor,
    measure: CachedComputePipelineId,
    find_cut: CachedComputePipelineId,
    decide: CachedComputePipelineId,
    write_args: CachedComputePipelineId,
    expand: CachedComputePipelineId,
}

impl AssemblyPipelines {
    fn get<'a>(&self, cache: &'a PipelineCache) -> Option<[&'a ComputePipeline; 5]> {
        Some([
            cache.get_compute_pipeline(self.measure)?,
            cache.get_compute_pipeline(self.find_cut)?,
            cache.get_compute_pipeline(self.decide)?,
            cache.get_compute_pipeline(self.write_args)?,
            cache.get_compute_pipeline(self.expand)?,
        ])
    }
}

fn queue_pipelines(
    asset_server: &AssetServer,
    cache: &PipelineCache,
    producer_layout: &BindGroupLayoutDescriptor,
) -> AssemblyPipelines {
    let shader = load_embedded_asset!(asset_server, "expand_assemblies.wesl");
    let read = || storage_buffer_read_only_sized(false, None);
    let write = || storage_buffer_sized(false, None);
    let decide_layout = BindGroupLayoutDescriptor::new(
        "meshlet_assembly_decide_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                read(),
                read(),
                read(),
                read(),
                write(),
                write(),
                write(),
                write(),
            ),
        ),
    );
    let expand_layout = BindGroupLayoutDescriptor::new(
        "meshlet_assembly_expand_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                read(),
                read(),
                read(),
                read(),
                read(),
                read(),
                read(),
                read(),
                write(),
            ),
        ),
    );
    let pipeline = |entry: &'static str, layout: &[&BindGroupLayoutDescriptor]| {
        cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("meshlet_assembly_{entry}").into()),
            layout: layout.iter().map(|layout| (*layout).clone()).collect(),
            shader: shader.clone(),
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    AssemblyPipelines {
        measure: pipeline("measure", &[&decide_layout]),
        find_cut: pipeline("find_cut", &[&decide_layout]),
        decide: pipeline("decide", &[&decide_layout]),
        write_args: pipeline("write_args", &[&decide_layout]),
        expand: pipeline("expand", &[&expand_layout, producer_layout]),
        decide_layout,
        expand_layout,
    }
}

/// After the instances' materials are known, before the upload: the prototypes, and the size of the
/// GPU range. The pipelines are only queued once the scene has a prototype.
pub(crate) fn update_meshlet_assemblies(
    mut commands: Commands,
    mut manager: ResMut<AssemblyManager>,
    mut instances: ResMut<InstanceManager>,
    mut producers: ResMut<MeshletInstanceProducers>,
    pipelines: Option<Res<AssemblyPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
    budget: Res<MeshletGpuInstanceBudget>,
    bounds: Res<MeshletAssemblyBounds>,
    device: Res<RenderDevice>,
) {
    let manager = manager.as_mut();
    if manager.prototypes.is_empty() && !manager.prototypes_removed && !manager.changed {
        return;
    }
    let can_draw = match &pipelines {
        Some(pipelines) => pipelines.get(&pipeline_cache).is_some(),
        None => {
            commands.insert_resource(queue_pipelines(
                &asset_server,
                &pipeline_cache,
                producers.bind_group_layout(),
            ));
            false
        }
    };
    manager.update(&mut instances, &bounds, budget.0, can_draw);
    producers.reserve(manager.producer, manager.plan.reserved);
    if manager.plan.reserved > 0 && manager.state.is_none() {
        manager.state = Some(device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_assembly_state"),
            size: STATE_SIZE,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
}

/// After the instances' upload: the expansion's own buffers and bind groups.
pub(crate) fn prepare_meshlet_assembly_bind_groups(
    mut manager: ResMut<AssemblyManager>,
    instances: Res<InstanceManager>,
    producers: Res<MeshletInstanceProducers>,
    pipelines: Option<Res<AssemblyPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    lod_error: Res<MeshletLodError>,
    winds: Res<AssemblyWinds>,
    cameras: Query<
        (&ExtractedView, Option<&MainPassResolutionOverride>),
        (With<Camera3d>, Without<NoMeshletRendering>),
    >,
    virtual_shadows: Query<(), With<ViewVirtualShadowMap>>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
) {
    let manager = manager.as_mut();
    manager.bind_groups = None;
    let (Some(pipelines), Some(range)) = (pipelines, producers.range(manager.producer)) else {
        return;
    };

    let mut uploaded = manager.gpu_assemblies.write_buffer(&device, &queue);
    if manager.gpu_prototypes.buffer().is_none() || manager.built != manager.uploaded {
        manager.gpu_prototypes.write_buffer(&device, &queue);
        manager.gpu_parts.write_buffer(&device, &queue);
        manager.gpu_bones.write_buffer(&device, &queue);
        uploaded += manager.gpu_prototypes.get().size().get()
            + manager.gpu_parts.get().size().get()
            + manager.gpu_bones.get().size().get();
        manager.uploaded = manager.built;
    }
    instances.add_upload_bytes(uploaded);

    let mut cameras: Vec<GpuCamera> = cameras
        .iter()
        .map(|(view, resolution)| camera(view, resolution.map(|r| r.0.y)))
        .collect();
    // The query's order may change; the largest error over all cameras does not depend on it.
    cameras.sort_unstable_by(|a, b| {
        a.position
            .to_array()
            .partial_cmp(&b.position.to_array())
            .unwrap_or(core::cmp::Ordering::Equal)
    });
    let rest_transforms = !virtual_shadows.is_empty();
    let params = GpuParams {
        reserved: range.slots,
        limit: manager.plan.limit.min(range.slots),
        mandatory: manager.plan.mandatory,
        assembly_count: manager.slots.len(),
        dispatch_width: device.limits().max_compute_workgroups_per_dimension,
        lod_error_pixels: lod_error.pixels,
        camera_count: cameras.len() as u32,
        rest_transforms: u32::from(rest_transforms),
        wind: winds.now,
        previous_wind: winds.previous,
        cameras,
    };
    if *manager.params.get() != params || manager.params.buffer().is_none() {
        manager.params.set(params);
        manager.params.write_buffer(&device, &queue);
    }

    let grown = |buffer: &mut Option<Buffer>, label, size: u64| {
        if buffer.as_ref().is_none_or(|buffer| buffer.size() < size) {
            *buffer = Some(device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: size.next_power_of_two(),
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }));
        }
    };
    grown(
        &mut manager.wishes,
        "meshlet_assembly_wishes",
        WISH_SIZE * u64::from(manager.slots.len()),
    );
    grown(
        &mut manager.work_items,
        "meshlet_assembly_work_items",
        8 * u64::from(range.slots),
    );
    grown(
        &mut manager.rest_transforms,
        "meshlet_assembly_rest_transforms",
        rest_transforms_size(if rest_transforms { range.slots } else { 1 }),
    );

    let (
        Some(params),
        Some(assemblies),
        Some(prototypes),
        Some(parts),
        Some(bones),
        Some(wishes),
        Some(work_items),
        Some(state),
        Some(rest_transforms),
    ) = (
        manager.params.binding(),
        manager.gpu_assemblies.binding(),
        manager.gpu_prototypes.binding(),
        manager.gpu_parts.binding(),
        manager.gpu_bones.binding(),
        &manager.wishes,
        &manager.work_items,
        &manager.state,
        &manager.rest_transforms,
    )
    else {
        return;
    };
    let decide = device.create_bind_group(
        "meshlet_assembly_decide",
        &pipeline_cache.get_bind_group_layout(&pipelines.decide_layout),
        &BindGroupEntries::sequential((
            params.clone(),
            assemblies.clone(),
            prototypes.clone(),
            instances.instance_uniforms.binding().unwrap(),
            wishes.as_entire_binding(),
            state.as_entire_binding(),
            work_items.as_entire_binding(),
            range.dispatch_args.as_entire_binding(),
        )),
    );
    let expand = device.create_bind_group(
        "meshlet_assembly_expand",
        &pipeline_cache.get_bind_group_layout(&pipelines.expand_layout),
        &BindGroupEntries::sequential((
            params,
            assemblies,
            prototypes,
            parts,
            work_items.as_entire_binding(),
            state.as_entire_binding(),
            wishes.as_entire_binding(),
            bones,
            rest_transforms.as_entire_binding(),
        )),
    );
    manager.bind_groups = Some((decide, expand));
}

/// What the level of detail of an assembly needs to know about a camera, as
/// `lod_error_is_imperceptible` (`cull_shared.wesl`).
fn camera(view: &ExtractedView, main_pass_height: Option<u32>) -> GpuCamera {
    let height = main_pass_height.unwrap_or(view.viewport.zw().y) as f32;
    let projection = view.clip_from_view;
    GpuCamera {
        position: view.world_from_view.translation(),
        near: projection.w_axis.z,
        pixels_per_unit: projection.y_axis.y * 0.5 * height,
        orthographic: u32::from(projection.w_axis.w == 1.0),
    }
}

/// Writes the parts of all assemblies into the GPU range, before the first view culls.
pub(crate) fn expand_meshlet_assemblies(
    manager: Res<AssemblyManager>,
    producers: Res<MeshletInstanceProducers>,
    pipelines: Option<Res<AssemblyPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    timers: Option<Res<crate::virtual_shadows::VirtualShadowTimerState>>,
    device: Res<RenderDevice>,
    mut pending: ResMut<PendingCommandBuffers>,
) {
    let (Some(pipelines), Some((decide_group, expand_group)), Some(state), Some(range)) = (
        pipelines,
        &manager.bind_groups,
        &manager.state,
        producers.range(manager.producer),
    ) else {
        return;
    };
    let Some([measure, find_cut, decide, write_args, expand]) = pipelines.get(&pipeline_cache)
    else {
        return;
    };
    let width = device.limits().max_compute_workgroups_per_dimension;
    let groups = manager.slots.len().div_ceil(64);
    let groups = (groups.min(width), groups.div_ceil(width));

    let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("meshlet_expand_assemblies"),
    });
    encoder.clear_buffer(state, 0, None);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("meshlet_expand_assemblies"),
            timestamp_writes: crate::virtual_shadows::timed_compute_pass(
                timers.as_deref(),
                "meshlet_expand_assemblies",
            ),
        });
        pass.set_bind_group(0, decide_group, &[]);
        pass.set_pipeline(measure);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
        pass.set_pipeline(find_cut);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(decide);
        pass.dispatch_workgroups(groups.0, groups.1, 1);
        pass.set_pipeline(write_args);
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_bind_group(0, expand_group, &[]);
        pass.set_bind_group(1, &range.bind_group, &[]);
        pass.set_pipeline(expand);
        pass.dispatch_workgroups_indirect(&range.dispatch_args, 0);
    }
    pending.push_encoder(encoder, "meshlet_expand_assemblies");
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUDGET: u32 = 1 << 18;

    fn entity(index: u32) -> MainEntity {
        MainEntity::from(Entity::from_raw_u32(index).unwrap())
    }

    fn prototype() -> Prototype {
        Prototype::new(MeshletAssembly::default())
    }

    fn assembly(prototype: MainEntity, instance_slot: u32) -> Assembly {
        Assembly {
            prototype,
            instance_slot,
            transform: GlobalTransform::default(),
        }
    }

    /// Adds `entity` to `instances` as an assembly whose parts do not cast shadows, and returns its
    /// instance slot. `box_` is the box its parts were last reported to cast.
    fn add_instance(
        instances: &mut InstanceManager,
        entity: MainEntity,
        box_: Option<WorldBox>,
    ) -> u32 {
        instances.set_instance(
            entity,
            ExtractedInstance {
                kind: SlotKind::Assembly,
                root_bvh_node: 0,
                aabb: MeshletAabb {
                    center: Vec3::ZERO,
                    half_extent: Vec3::ZERO,
                },
                bvh_depth: 0,
                transform: Affine3A::IDENTITY,
                previous_transform: Affine3A::IDENTITY,
                world_box: box_,
                layers: RenderLayers::default(),
                not_shadow_receiver: false,
                not_decal_receiver: false,
                not_shadow_caster: false,
                dynamic_shadow_caster: false,
                stand_in_group: 0,
            },
        );
        instances.slot(entity).unwrap().0
    }

    fn box_at_origin() -> WorldBox {
        WorldBox::from_aabb(
            &Aabb {
                center: Vec3::ZERO.into(),
                half_extents: Vec3::ONE.into(),
            },
            &GlobalTransform::default(),
        )
    }

    fn manager() -> (AssemblyManager, InstanceManager, MeshletAssemblyBounds) {
        let mut producers = MeshletInstanceProducers::default();
        let producer = producers.register("test_assemblies");
        (
            AssemblyManager::new(producer),
            InstanceManager::new(),
            MeshletAssemblyBounds::default(),
        )
    }

    /// Checks the incremental state against a walk over all assemblies: every prototype's count and
    /// slot list, every GPU entry, and the range plan.
    fn assert_state(manager: &AssemblyManager) {
        let mut expected: MainEntityHashMap<Vec<u32>> = manager
            .prototypes
            .keys()
            .map(|entity| (*entity, Vec::new()))
            .collect();
        let mut counted = 0;
        for (slot, assembly) in manager.assemblies.iter().enumerate() {
            let Some(assembly) = assembly else {
                continue;
            };
            let prototype = manager.prototypes.get(&assembly.prototype);
            assert_eq!(
                *manager.gpu_assemblies.get(slot as u32),
                GpuAssembly {
                    instance_slot: assembly.instance_slot,
                    prototype: prototype
                        .map_or(GpuAssembly::NO_PROTOTYPE, |prototype| prototype.index),
                },
                "GPU entry of slot {slot}"
            );
            if let Some(slots) = expected.get_mut(&assembly.prototype) {
                slots.push(slot as u32);
                counted += 1;
            }
        }
        let mut total = 0;
        for (entity, prototype) in &manager.prototypes {
            let mut slots = prototype.assemblies.clone();
            slots.sort_unstable();
            assert_eq!(slots, expected[entity], "assemblies of {entity:?}");
            assert_eq!(prototype.counts.assemblies, slots.len() as u32);
            total += prototype.counts.assemblies;
        }
        assert_eq!(total, counted, "every assembly is counted once");
        assert_eq!(
            manager.plan,
            GpuRangePlan::new(
                BUDGET,
                manager.plan.reserved,
                manager
                    .prototypes
                    .values()
                    .map(|prototype| prototype.counts),
            )
        );
    }

    #[test]
    fn counts_and_gpu_entries_follow_assembly_sets_and_removes() {
        let (mut manager, mut instances, bounds) = manager();
        let (p1, p2) = (entity(5), entity(10));
        manager.insert_prototype(p1, prototype());
        manager.insert_prototype(p2, prototype());

        let (a1, a2, a3) = (entity(100), entity(101), entity(102));
        let (s1, s2, s3) = (
            add_instance(&mut instances, a1, None),
            add_instance(&mut instances, a2, None),
            add_instance(&mut instances, a3, None),
        );
        manager.set(a1, assembly(p1, s1));
        manager.set(a2, assembly(p1, s2));
        manager.set(a3, assembly(p2, s3));
        manager.update(&mut instances, &bounds, BUDGET, false);
        assert_state(&manager);
        assert_eq!(manager.prototypes[&p1].counts.assemblies, 2);
        assert_eq!(manager.prototypes[&p2].counts.assemblies, 1);

        // A loaded representation's parts: the counts carry into the range plan.
        manager.prototypes.get_mut(&p1).unwrap().counts.near = 10;
        manager.prototypes.get_mut(&p1).unwrap().counts.far = 2;
        manager.prototypes.get_mut(&p2).unwrap().counts.near = 4;
        manager.update(&mut instances, &bounds, BUDGET, false);
        assert_state(&manager);
        assert!(manager.plan.reserved >= 128);

        // Moving one assembly to the other prototype moves its count and its GPU entry.
        manager.set(a2, assembly(p2, s2));
        manager.update(&mut instances, &bounds, BUDGET, false);
        assert_state(&manager);
        assert_eq!(manager.prototypes[&p1].counts.assemblies, 1);
        assert_eq!(manager.prototypes[&p2].counts.assemblies, 2);

        // Removing one drops it from its prototype and from the GPU.
        manager.remove(a1);
        instances.remove_instance(a1);
        manager.update(&mut instances, &bounds, BUDGET, false);
        assert_state(&manager);
        assert_eq!(manager.prototypes[&p1].counts.assemblies, 0);
        assert_eq!(*manager.gpu_assemblies.get(s1), GpuAssembly::NONE);

        // A new assembly takes the freed slot and is counted; a later one sorts after it.
        let a4 = entity(103);
        let s4 = add_instance(&mut instances, a4, None);
        assert_eq!(s4, s1, "the freed slot is reused");
        manager.set(a4, assembly(p1, s4));
        let a5 = entity(104);
        let s5 = add_instance(&mut instances, a5, None);
        manager.set(a5, assembly(p1, s5));
        manager.update(&mut instances, &bounds, BUDGET, false);
        assert_state(&manager);
        assert_eq!(manager.prototypes[&p1].counts.assemblies, 2);
        assert_eq!(manager.prototypes[&p2].counts.assemblies, 2);
    }

    #[test]
    fn a_new_rebuilt_or_removed_prototype_updates_its_assemblies_gpu_entries() {
        let (mut manager, mut instances, bounds) = manager();
        let (p1, p2) = (entity(5), entity(10));
        manager.insert_prototype(p1, prototype());
        manager.insert_prototype(p2, prototype());

        let (a1, a2, a3) = (entity(100), entity(101), entity(102));
        let (s1, s2, s3) = (
            add_instance(&mut instances, a1, None),
            add_instance(&mut instances, a2, None),
            add_instance(&mut instances, a3, None),
        );
        manager.set(a1, assembly(p1, s1));
        manager.set(a2, assembly(p1, s2));
        manager.set(a3, assembly(p2, s3));
        manager.update(&mut instances, &bounds, BUDGET, false);
        assert_state(&manager);

        // Replacing a prototype keeps its assemblies and count.
        manager.insert_prototype(p1, prototype());
        manager.update(&mut instances, &bounds, BUDGET, false);
        assert_state(&manager);
        assert_eq!(manager.prototypes[&p1].counts.assemblies, 2);

        // The packed order follows the prototypes' entity order.
        assert_eq!(manager.prototypes[&p2].index, 0);
        assert_eq!(manager.prototypes[&p1].index, 1);

        // An assembly whose prototype appears later is taken over by it. The new prototype also
        // sorts before the others, so their indices move.
        let (p0, a4) = (entity(20), entity(103));
        let s4 = add_instance(&mut instances, a4, None);
        manager.set(a4, assembly(p0, s4));
        assert_eq!(
            manager.gpu_assemblies.get(s4).prototype,
            GpuAssembly::NO_PROTOTYPE
        );
        manager.insert_prototype(p0, prototype());

        // Arm the shadows of p1's assemblies, which the rebuild invalidates; p0's parts are built
        // for the first time and have no box yet.
        let box_ = box_at_origin();
        for a in [a1, a2] {
            add_instance(&mut instances, a, Some(box_));
        }
        instances.begin_extraction();
        manager.prototypes.get_mut(&p1).unwrap().changed = true;
        manager.update(&mut instances, &bounds, BUDGET, false);
        assert_state(&manager);
        assert_eq!(manager.prototypes[&p0].index, 0);
        assert_eq!(manager.prototypes[&p2].index, 1);
        assert_eq!(manager.prototypes[&p1].index, 2);
        assert_eq!(manager.prototypes[&p0].counts.assemblies, 1);
        assert_eq!(manager.gpu_assemblies.get(s1).prototype, 2);
        assert_eq!(manager.gpu_assemblies.get(s2).prototype, 2);
        assert_eq!(
            manager.gpu_assemblies.get(s4).prototype,
            0,
            "a new prototype takes its assembly"
        );
        assert_eq!(
            manager.gpu_assemblies.get(s3).prototype,
            1,
            "p2 was not rebuilt; its index moved"
        );
        assert_eq!(
            instances.shadow_box_changes().count(),
            2,
            "p1's rebuilt parts invalidate their shadows"
        );

        // Removing a prototype drops its assemblies' GPU entries and invalidates their shadows; the
        // remaining prototypes move up in the packed table.
        add_instance(&mut instances, a4, Some(box_));
        instances.begin_extraction();
        manager.remove_prototype(p0, &mut instances);
        assert_eq!(
            instances.shadow_box_changes().count(),
            1,
            "the removed prototype invalidates its shadows"
        );
        assert_eq!(
            *manager.gpu_assemblies.get(s4),
            GpuAssembly {
                instance_slot: s4,
                prototype: GpuAssembly::NO_PROTOTYPE,
            }
        );
        manager.update(&mut instances, &bounds, BUDGET, false);
        assert_state(&manager);
        assert_eq!(manager.prototypes[&p2].index, 0);
        assert_eq!(manager.prototypes[&p1].index, 1);
        assert_eq!(manager.gpu_assemblies.get(s1).prototype, 1);
        assert_eq!(manager.gpu_assemblies.get(s2).prototype, 1);
        assert_eq!(manager.gpu_assemblies.get(s3).prototype, 0);
        assert_eq!(manager.prototypes[&p2].counts.assemblies, 1);
        assert_eq!(manager.prototypes[&p1].counts.assemblies, 2);
    }
}
