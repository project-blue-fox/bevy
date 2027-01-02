use super::{
    capacity::{MeshletCapacityReport, MeshletInstanceStats},
    instance_slots::{DepthCounts, SlotBuffer, SlotCapacity, SlotChanges, SlotTable},
    material_pipeline_prepare::MeshletMaterialEntities,
    material_readiness::{MeshletMaterialReadiness, MeshletMaterialVerdicts},
    meshlet_mesh_manager::MeshletMeshManager,
    page_state::{MeshletPageBudget, MeshletPages},
    raster_bins::MeshletRasterBins,
    resource_manager::{
        follow_instance_visibility_words, instance_visibility_words, InstanceView, ShadowCasting,
    },
    MeshletInstanceTemplate, MeshletMesh, MeshletMesh3d,
};
use crate::{
    decal::NotDecalReceiver, meshlet::asset::MeshletAabb,
    virtual_shadows::material_changes::ShadowCutoutChanges, MeshFlags, MeshTransforms, MeshUniform,
    PreviousGlobalTransform, RenderMaterialInstances, StandInGroup,
};
use bevy_asset::{AssetEvent, AssetId, AssetServer, Assets, UntypedAssetId};
use bevy_camera::visibility::{InheritedVisibility, RenderLayers};
use bevy_ecs::{
    entity::{Entities, Entity, EntityHashMap},
    lifecycle::RemovedComponents,
    message::MessageReader,
    query::{Added, Changed, Has, Or},
    resource::Resource,
    system::{Local, Query, Res, ResMut, SystemState},
};
use bevy_light::{NotShadowCaster, NotShadowReceiver, WorldBox};
use bevy_math::{Affine3A, Vec3};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    material_bind_groups::RenderMaterialBindings,
    render_resource::{Buffer, Face, ShaderType},
    renderer::{RenderDevice, RenderQueue},
    sync_world::{MainEntity, MainEntityHashSet},
    MainWorld,
};
use bevy_transform::components::GlobalTransform;
use core::{
    mem,
    sync::atomic::{AtomicU64, Ordering},
};
use tracing::info_span;

/// A [`MeshletInstanceAabb::visibility_slot`] of an instance no view draws itself
/// (`INSTANCE_NOT_DRAWN` in `bindings.wesl`).
const NOT_DRAWN: u32 = u32::MAX;

/// An instance's model-space AABB, as the instance culls read it (`bindings.wesl`).
#[derive(ShaderType, Clone, Copy, Debug, PartialEq)]
pub struct MeshletInstanceAabb {
    center: Vec3,
    /// Whose visibility bit the instance has: its own slot, or [`NOT_DRAWN`]. The parts the GPU
    /// writes have their assembly's (`expand_assemblies.wesl`).
    visibility_slot: u32,
    half_extent: Vec3,
    padding: u32,
}

/// What a slot is for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) enum SlotKind {
    /// An instance of its own.
    #[default]
    Instance,
    /// A [`MeshletInstanceTemplate`]: drawn by the assemblies that use it only.
    Template,
    /// A [`MeshletAssembly3d`](super::MeshletAssembly3d): its transform, visibility and shadow flags
    /// are those of its parts, which the GPU writes.
    Assembly,
}

/// Manages data for each entity with a [`MeshletMesh`].
///
/// Every instance keeps one slot (its instance ID on the GPU) while it is in the scene, and the
/// per-instance buffers persist across frames: extraction only looks at instances whose components
/// changed, and only the slots written are uploaded (`instance_slots.rs`). A frame in which nothing
/// changed uploads no instance data. Free slots and hidden instances are hidden in every view by
/// their visibility bit.
///
/// Behind the slots, the buffers can have a range compute passes write (`instance_producers.rs`).
#[derive(Resource)]
pub struct InstanceManager {
    /// Instance slots up to the highest one in use, free ones included: the instance count of the
    /// GPU passes. Zero, which skips them, until the first mesh is uploaded: an assembly has its slot
    /// while its parts are still loading, and a bind group of empty mesh buffers is invalid.
    pub scene_instance_count: u32,
    /// Some mesh was uploaded. It stays set: the mesh buffers never shrink.
    mesh_uploaded: bool,
    /// The max BVH depth of any instance in the scene. This is used to control the number of
    /// dependent dispatches emitted for BVH traversal.
    pub max_bvh_depth: u32,

    /// Per-slot [`MainEntity`], effective [`RenderLayers`] (none for free slots, hidden instances,
    /// and masked ones whose bin is not ready), and in which shadow views it casts.
    pub instances: Vec<(MainEntity, RenderLayers, ShadowCasting)>,
    /// Per-instance [`MeshUniform`].
    pub instance_uniforms: SlotBuffer<MeshUniform>,
    /// Per-instance model-space AABB.
    pub instance_aabbs: SlotBuffer<MeshletInstanceAabb>,
    /// Per-instance material ID.
    pub instance_material_ids: SlotBuffer<u32>,
    /// Per-instance raster bin (0: opaque, see `raster_bins.rs`).
    pub instance_raster_bins: SlotBuffer<u32>,
    /// Per-instance [`StandInGroup`](crate::StandInGroup) (0 for none), resolved per pixel for views
    /// with [`RequestStandInGroups`](crate::RequestStandInGroups).
    pub instance_stand_in_groups: SlotBuffer<u32>,
    /// Per-instance index to the root node of the instance's BVH.
    pub instance_bvh_root_nodes: SlotBuffer<u32>,
    /// Per-view per-instance visibility bit. Used for [`RenderLayers`] and [`NotShadowCaster`] support.
    pub view_instance_visibility: EntityHashMap<InstanceVisibilityBits>,

    slots: SlotTable,
    /// What extraction recorded per slot.
    slot_states: Vec<SlotState>,
    /// Instances whose [`MeshletMesh`] is not loaded yet, checked again every frame.
    pending: MainEntityHashSet,
    /// Slots extraction wrote: their material state is refreshed in the queue systems.
    extracted_slots: Vec<u32>,
    /// Slots whose effective visibility (layers, shadow flag, free or hidden) changed, and new and
    /// freed ones: the per-view visibility bits follow them.
    visibility_changes: SlotChanges,
    /// Slots per BVH depth, for `max_bvh_depth`.
    bvh_depths: DepthCounts,
    /// World boxes of meshlet shadow casters that changed in the last extraction (the old and the
    /// new box), for invalidating virtual shadow map pages.
    pub(crate) shadow_box_changes: Vec<WorldBox>,
    /// The same of dynamic casters, which are not in what a virtual shadow map caches.
    pub(crate) dynamic_shadow_box_changes: Vec<WorldBox>,
    /// Instance data uploaded this frame, in bytes (buffers and visibility bits).
    frame_upload_bytes: AtomicU64,

    /// Material IDs handed out, kept while the material is prepared every frame.
    material_id_lookup: HashMap<UntypedAssetId, u32>,
    /// Materials whose ID was asked for this frame.
    material_ids_requested: HashSet<UntypedAssetId>,
    free_material_ids: alloc::collections::BTreeSet<u32>,
    /// Highest material ID handed out.
    next_material_id: u32,
    /// Set of material IDs used in the scene.
    material_ids_present_in_scene: HashSet<u32>,
    /// Instances per material in the scene.
    material_slots: HashMap<UntypedAssetId, u32>,
    /// What the instances of each material got the last time: refreshed when it changes.
    material_states: HashMap<UntypedAssetId, MaterialSlotState>,
    /// Materials the passes cannot shade yet: their instances are in no view
    /// (see [`super::material_readiness`]).
    unshadable: HashSet<UntypedAssetId>,
    /// `RenderMaterialInstances::current_change_tick` at the last refresh.
    material_tick_seen: u32,
    /// Materials whose pipeline does not cull back faces, found by the material prepare systems,
    /// with the flags their instances get ([`MeshFlags::MESHLET_TWO_SIDED`] or
    /// [`MeshFlags::MESHLET_CULL_FRONT`]).
    material_face_flags: HashMap<UntypedAssetId, MeshFlags>,
}

/// A view's instance visibility bits. They follow the slots that changed since the view was last
/// drawn; a new view, one with other layers or one that missed too many changes is built whole.
pub struct InstanceVisibilityBits {
    words: SlotBuffer<u32>,
    /// The generation the bits are at, and the view they are for.
    built_for: Option<(u64, RenderLayers, InstanceView)>,
}

impl Default for InstanceVisibilityBits {
    fn default() -> Self {
        Self {
            words: SlotBuffer::new("meshlet_view_instance_visibility"),
            built_for: None,
        }
    }
}

impl InstanceVisibilityBits {
    /// Brings the CPU's words up to date for `layers` in a `view`.
    fn follow(
        &mut self,
        instance_manager: &InstanceManager,
        layers: &RenderLayers,
        view: InstanceView,
    ) {
        let changes = &instance_manager.visibility_changes;
        let instances = &instance_manager.instances;
        let generation = changes.generation();
        let changed = match &self.built_for {
            Some((seen, seen_layers, seen_view)) if seen_layers == layers && *seen_view == view => {
                if *seen == generation {
                    return;
                }
                changes
                    .since(*seen)
                    .filter(|changed| changed.len() <= follow_limit(instances.len()))
            }
            _ => None,
        };
        match changed {
            Some(changed) => {
                follow_instance_visibility_words(&mut self.words, instances, changed, layers, view);
            }
            None => self
                .words
                .replace(instance_visibility_words(instances, layers, view)),
        }
        self.built_for = Some((generation, layers.clone(), view));
    }

    /// The bits for `layers` in a `view`, the words that changed uploaded.
    pub(crate) fn update(
        &mut self,
        instance_manager: &InstanceManager,
        layers: &RenderLayers,
        view: InstanceView,
        device: &RenderDevice,
        queue: &RenderQueue,
    ) -> Buffer {
        self.follow(instance_manager, layers, view);
        instance_manager.add_upload_bytes(self.words.write_buffer(device, queue));
        self.words.buffer().unwrap().clone()
    }
}

#[derive(Clone)]
struct SlotState {
    kind: SlotKind,
    layers: RenderLayers,
    not_shadow_caster: bool,
    hidden: bool,
    bvh_depth: u32,
    /// [`MeshFlags`] of the instance itself, before the material's face flags.
    flags: u32,
    material: Option<UntypedAssetId>,
    /// The world box while the instance casts a meshlet shadow.
    caster_box: Option<WorldBox>,
    /// How often the material changed the shape of its shadow in place ([`ShadowCutoutChanges`]).
    cutout_changes: u32,
    /// In no view because its material cannot be shaded, at the last refresh.
    unshadable: bool,
}

impl SlotState {
    const FREE: Self = Self {
        kind: SlotKind::Instance,
        layers: RenderLayers::none(),
        not_shadow_caster: true,
        hidden: true,
        bvh_depth: 0,
        flags: 0,
        material: None,
        caster_box: None,
        cutout_changes: 0,
        unshadable: false,
    };
}

#[derive(Clone, PartialEq, Debug)]
struct MaterialSlotState {
    id: Option<u32>,
    bin: Option<Option<u32>>,
    binding_slot: Option<u32>,
    face_flags: Option<u32>,
    unshadable: bool,
}

/// What extraction takes from an instance.
pub(crate) struct ExtractedInstance {
    pub(crate) kind: SlotKind,
    pub(crate) root_bvh_node: u32,
    pub(crate) aabb: MeshletAabb,
    pub(crate) bvh_depth: u32,
    pub(crate) transform: Affine3A,
    pub(crate) previous_transform: Affine3A,
    /// `None` while the instance draws nothing that casts a shadow (templates always).
    pub(crate) world_box: Option<WorldBox>,
    pub(crate) layers: RenderLayers,
    pub(crate) not_shadow_receiver: bool,
    pub(crate) not_decal_receiver: bool,
    pub(crate) not_shadow_caster: bool,
    /// Assemblies only: a virtual shadow map draws the parts every frame instead of caching them.
    pub(crate) dynamic_shadow_caster: bool,
    pub(crate) stand_in_group: u32,
}

/// What the parts drawn from a template look like (see [`InstanceManager::template`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DrawnTemplate {
    pub(crate) slot: u32,
    root_bvh_node: u32,
    pub(crate) center: Vec3,
    pub(crate) half_extent: Vec3,
    material_id: u32,
    raster_bin: u32,
    /// Where a masked material's bindings are, 0 for an opaque one: with other bindings the mask, and
    /// so the shadow, can be another one.
    mask_binding_slot: u32,
    /// Counts the changes of its cutoff or alpha texture in place, with the same bindings.
    cutout_changes: u32,
    flags: u32,
}

impl InstanceManager {
    pub fn new() -> Self {
        Self {
            scene_instance_count: 0,
            mesh_uploaded: false,
            max_bvh_depth: 0,

            instances: Vec::new(),
            instance_uniforms: SlotBuffer::new("meshlet_instance_uniforms"),
            instance_aabbs: SlotBuffer::new("meshlet_instance_aabbs"),
            instance_material_ids: SlotBuffer::new("meshlet_instance_material_ids"),
            instance_raster_bins: SlotBuffer::new("meshlet_instance_raster_bins"),
            instance_stand_in_groups: SlotBuffer::new("meshlet_instance_stand_in_groups"),
            instance_bvh_root_nodes: SlotBuffer::new("meshlet_instance_bvh_root_nodes"),
            view_instance_visibility: EntityHashMap::default(),

            slots: SlotTable::default(),
            slot_states: Vec::new(),
            pending: MainEntityHashSet::default(),
            extracted_slots: Vec::new(),
            visibility_changes: SlotChanges::default(),
            bvh_depths: DepthCounts::default(),
            shadow_box_changes: Vec::new(),
            dynamic_shadow_box_changes: Vec::new(),
            frame_upload_bytes: AtomicU64::new(0),

            material_id_lookup: HashMap::default(),
            material_ids_requested: HashSet::default(),
            free_material_ids: Default::default(),
            next_material_id: 0,
            material_ids_present_in_scene: HashSet::default(),
            material_slots: HashMap::default(),
            material_states: HashMap::default(),
            unshadable: HashSet::default(),
            material_tick_seen: 0,
            material_face_flags: HashMap::default(),
        }
    }

    /// Writes a visible instance into its slot (a new one if it has none).
    pub(crate) fn set_instance(&mut self, entity: MainEntity, instance: ExtractedInstance) {
        self.pending.remove(&entity);
        // All other kinds come with a mesh, uploaded before.
        self.mesh_uploaded |= instance.kind != SlotKind::Assembly;
        let slot = self.slots.insert(entity);
        let index = slot as usize;
        let new_slot = index == self.slot_states.len();
        if new_slot {
            self.slot_states.push(SlotState::FREE);
            self.instances.push((
                MainEntity::from(Entity::PLACEHOLDER),
                RenderLayers::none(),
                ShadowCasting::None,
            ));
            self.visibility_changes.push(slot);
        }
        let mut flags = if instance.not_shadow_receiver {
            MeshFlags::empty()
        } else {
            MeshFlags::SHADOW_RECEIVER
        };
        if instance.transform.matrix3.determinant().is_sign_positive() {
            flags |= MeshFlags::SIGN_DETERMINANT_MODEL_3X3;
        }
        if instance.dynamic_shadow_caster {
            flags |= MeshFlags::VSM_DYNAMIC_CASTER;
        }
        if instance.not_decal_receiver {
            flags |= MeshFlags::NOT_DECAL_RECEIVER;
        }
        let transforms = MeshTransforms {
            world_from_local: instance.transform.into(),
            previous_world_from_local: instance.previous_transform.into(),
            flags: flags.bits(),
            visibility_range_center: Vec3::ZERO,
        };
        // The material slot, the face flags and the material ID are the queue systems' part.
        let mut uniform = MeshUniform::new(
            &transforms,
            0,
            Default::default(),
            None,
            None,
            None,
            None,
            None,
        );
        if !new_slot {
            let old = self.instance_uniforms.get(slot);
            uniform.material_and_lightmap_bind_group_slot =
                old.material_and_lightmap_bind_group_slot;
            uniform.flags = old.flags;
        }
        self.instance_uniforms.set(slot, uniform);
        let aabb = MeshletInstanceAabb {
            center: instance.aabb.center,
            visibility_slot: match instance.kind {
                SlotKind::Instance => slot,
                SlotKind::Template | SlotKind::Assembly => NOT_DRAWN,
            },
            half_extent: instance.aabb.half_extent,
            padding: 0,
        };
        self.instance_aabbs.set(slot, aabb);
        self.instance_bvh_root_nodes
            .set(slot, instance.root_bvh_node);
        self.instance_stand_in_groups
            .set(slot, instance.stand_in_group);
        if new_slot {
            self.instance_material_ids.set(slot, 0);
            self.instance_raster_bins.set(slot, 0);
        }

        let caster_box = instance.world_box.filter(|_| !instance.not_shadow_caster);
        let state = &mut self.slot_states[index];
        // On other render layers other lights see it. A dynamic caster is not in what a virtual shadow
        // map caches, a static one is.
        let switched = (state.flags ^ flags.bits()) & MeshFlags::VSM_DYNAMIC_CASTER.bits() != 0;
        if state.caster_box != caster_box || state.layers != instance.layers || switched {
            for (caster_box, flags) in [(state.caster_box, state.flags), (caster_box, flags.bits())]
            {
                if flags & MeshFlags::VSM_DYNAMIC_CASTER.bits() != 0 {
                    self.dynamic_shadow_box_changes.extend(caster_box);
                } else {
                    self.shadow_box_changes.extend(caster_box);
                }
            }
        }
        self.bvh_depths.replace(state.bvh_depth, instance.bvh_depth);
        *state = SlotState {
            kind: instance.kind,
            layers: instance.layers,
            not_shadow_caster: instance.not_shadow_caster,
            hidden: false,
            bvh_depth: instance.bvh_depth,
            flags: flags.bits(),
            material: state.material,
            caster_box,
            cutout_changes: state.cutout_changes,
            unshadable: state.unshadable,
        };
        self.instances[index].0 = entity;
        self.extracted_slots.push(slot);
    }

    /// The slot of an entity's instance and what it is for.
    pub(crate) fn slot(&self, entity: MainEntity) -> Option<(u32, SlotKind)> {
        let slot = self.slots.get(entity)?;
        Some((slot, self.slot_states[slot as usize].kind))
    }

    /// An assembly's parts changed (its prototype was built or changed): its caster box is `now`, and
    /// shadows cached under the old and the new one are stale even if the box is the same.
    pub(crate) fn assembly_parts_changed(&mut self, slot: u32, now: Option<WorldBox>) {
        let state = &mut self.slot_states[slot as usize];
        let now = now.filter(|_| !state.not_shadow_caster && !state.hidden);
        self.shadow_box_changes.extend(
            mem::replace(&mut state.caster_box, now)
                .into_iter()
                .chain(now),
        );
    }

    /// A template as its parts will be drawn, or `None` while it is not ready: hidden, or its mesh,
    /// material or raster bin is still loading. Call it after [`queue_material_meshlet_meshes`].
    pub(crate) fn template(&self, entity: MainEntity) -> Option<DrawnTemplate> {
        let slot = self.slots.get(entity)?;
        let state = &self.slot_states[slot as usize];
        let layers = &self.instances[slot as usize].1;
        if state.kind != SlotKind::Template || *layers == RenderLayers::none() {
            return None;
        }
        let material = self.material_states.get(state.material.as_ref()?)?;
        let binding_slot = material.binding_slot?;
        let aabb = self.instance_aabbs.get(slot);
        let raster_bin = *self.instance_raster_bins.get(slot);
        Some(DrawnTemplate {
            slot,
            root_bvh_node: *self.instance_bvh_root_nodes.get(slot),
            center: aabb.center,
            half_extent: aabb.half_extent,
            material_id: material.id?,
            raster_bin,
            mask_binding_slot: if raster_bin == 0 { 0 } else { binding_slot },
            cutout_changes: state.cutout_changes,
            flags: self.instance_uniforms.get(slot).flags,
        })
    }

    /// The first slot of the GPU range and its slots, once the buffers have one.
    pub(crate) fn gpu_range(&self) -> Option<SlotCapacity> {
        self.instance_uniforms
            .capacity()
            .filter(|capacity| capacity.gpu > 0)
    }

    /// Slots of the GPU range from this frame's upload on.
    pub(crate) fn reserve_gpu_slots(&mut self, slots: u32) {
        self.instance_uniforms.reserve_gpu_slots(slots);
        self.instance_aabbs.reserve_gpu_slots(slots);
        self.instance_material_ids.reserve_gpu_slots(slots);
        self.instance_raster_bins.reserve_gpu_slots(slots);
        self.instance_stand_in_groups.reserve_gpu_slots(slots);
        self.instance_bvh_root_nodes.reserve_gpu_slots(slots);
    }

    /// Hides an instance, keeping its slot.
    pub(crate) fn hide_instance(&mut self, entity: MainEntity) {
        self.pending.remove(&entity);
        let Some(slot) = self.slots.get(entity) else {
            return;
        };
        let state = &mut self.slot_states[slot as usize];
        if let Some(caster_box) = state.caster_box.take() {
            self.shadow_box_changes.push(caster_box);
        }
        state.hidden = true;
        self.extracted_slots.push(slot);
    }

    /// Frees an instance's slot (and forgets it if its mesh was loading).
    pub(crate) fn remove_instance(&mut self, entity: MainEntity) {
        self.pending.remove(&entity);
        let Some(slot) = self.slots.remove(entity) else {
            return;
        };
        let state = mem::replace(&mut self.slot_states[slot as usize], SlotState::FREE);
        self.shadow_box_changes.extend(state.caster_box);
        self.bvh_depths.replace(state.bvh_depth, 0);
        if let Some(material) = state.material {
            self.forget_material_slot(material);
        }
        self.instances[slot as usize] = (
            MainEntity::from(Entity::PLACEHOLDER),
            RenderLayers::none(),
            ShadowCasting::None,
        );
        self.visibility_changes.push(slot);
        let len = self.slots.len();
        if (len as usize) < self.slot_states.len() {
            self.slot_states.truncate(len as usize);
            self.instances.truncate(len as usize);
            self.instance_uniforms.truncate(len);
            self.instance_aabbs.truncate(len);
            self.instance_material_ids.truncate(len);
            self.instance_raster_bins.truncate(len);
            self.instance_stand_in_groups.truncate(len);
            self.instance_bvh_root_nodes.truncate(len);
        }
    }

    fn forget_material_slot(&mut self, material: UntypedAssetId) {
        if let Some(count) = self.material_slots.get_mut(&material) {
            *count -= 1;
            if *count == 0 {
                self.material_slots.remove(&material);
            }
        }
    }

    /// Where shadow casters appeared, left or changed since last frame's extraction, static or dynamic.
    pub(crate) fn shadow_box_changes(&self) -> impl Iterator<Item = &WorldBox> + Clone {
        self.shadow_box_changes
            .iter()
            .chain(&self.dynamic_shadow_box_changes)
    }

    /// Before extraction: forgets last frame's changes. A view that missed more of the visibility
    /// ones than are worth following is built whole anyway.
    pub(crate) fn begin_extraction(&mut self) {
        self.shadow_box_changes.clear();
        self.dynamic_shadow_box_changes.clear();
        self.visibility_changes
            .trim(follow_limit(self.instances.len()));
    }

    /// After extraction: the slot count and the deepest BVH.
    pub(crate) fn finish_extraction(&mut self) {
        self.scene_instance_count = if self.mesh_uploaded {
            self.slots.len()
        } else {
            0
        };
        self.max_bvh_depth = self.bvh_depths.max();
    }

    /// Get the material ID for a [`crate::Material`]. A material keeps its ID while a meshlet
    /// instance uses it or it is asked for every frame; after that the ID is reused.
    pub fn get_material_id(&mut self, material_asset_id: UntypedAssetId) -> u32 {
        self.material_ids_requested.insert(material_asset_id);
        if let Some(id) = self.material_id_lookup.get(&material_asset_id) {
            return *id;
        }
        let id = self.free_material_ids.pop_first().unwrap_or_else(|| {
            self.next_material_id += 1;
            self.next_material_id
        });
        self.material_id_lookup.insert(material_asset_id, id);
        id
    }

    /// Records the cull mode of a material's specialized pipeline, so the meshlet raster passes
    /// keep the faces the standard path keeps. Called every frame by the material prepare systems,
    /// before [`queue_material_meshlet_meshes`].
    pub fn set_material_cull_mode(
        &mut self,
        material_asset_id: UntypedAssetId,
        cull_mode: Option<Face>,
    ) {
        let flags = match cull_mode {
            None => MeshFlags::MESHLET_TWO_SIDED,
            Some(Face::Front) => MeshFlags::MESHLET_CULL_FRONT,
            Some(Face::Back) => {
                self.material_face_flags.remove(&material_asset_id);
                return;
            }
        };
        self.material_face_flags.insert(material_asset_id, flags);
    }

    /// The entities whose meshlet mesh is still loading: they have no instance yet.
    pub(crate) fn loading(&self) -> impl Iterator<Item = MainEntity> + '_ {
        self.pending.iter().copied()
    }

    /// The materials whose instances are in no view until the passes can shade them.
    pub(crate) fn set_unshadable(&mut self, materials: impl Iterator<Item = UntypedAssetId>) {
        self.unshadable.clear();
        self.unshadable.extend(materials);
    }

    /// The instances of the materials in `materials`.
    pub(crate) fn instances_of<'a>(
        &'a self,
        materials: impl Iterator<Item = &'a UntypedAssetId>,
    ) -> u32 {
        materials
            .filter_map(|material| self.material_slots.get(material))
            .sum()
    }

    /// One more than the highest material ID handed out (ID 0 is no material).
    pub fn material_id_count(&self) -> u32 {
        self.next_material_id + 1
    }

    pub fn material_present_in_scene(&self, material_id: &u32) -> bool {
        self.material_ids_present_in_scene.contains(material_id)
    }

    /// The materials of the instances in the scene.
    pub(crate) fn materials(&self) -> impl Iterator<Item = UntypedAssetId> + '_ {
        self.material_slots.keys().copied()
    }

    pub(crate) fn add_upload_bytes(&self, bytes: u64) {
        self.frame_upload_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Uploads the slots written since the last upload.
    pub(crate) fn write_buffers(&mut self, device: &RenderDevice, queue: &RenderQueue) {
        let bytes = self.instance_uniforms.write_buffer(device, queue)
            + self.instance_aabbs.write_buffer(device, queue)
            + self.instance_material_ids.write_buffer(device, queue)
            + self.instance_stand_in_groups.write_buffer(device, queue)
            + self.instance_bvh_root_nodes.write_buffer(device, queue)
            + self.instance_raster_bins.write_buffer(device, queue);
        self.add_upload_bytes(bytes);
    }

    /// The slot counts, and the bytes uploaded since the last call.
    fn take_stats(&self) -> MeshletInstanceStats {
        MeshletInstanceStats {
            slots: self.slots.len(),
            live: self.slots.live(),
            uploaded_bytes: self.frame_upload_bytes.swap(0, Ordering::Relaxed),
        }
    }

    /// The caster boxes of all instances (for a virtual shadow map that starts).
    pub(crate) fn caster_boxes(&self) -> impl Iterator<Item = WorldBox> + '_ {
        self.slot_states.iter().filter_map(|state| state.caster_box)
    }

    /// Before the raster bins: the material of each slot extraction wrote and of each entity whose
    /// material instance changed since the last call. Those slots are refreshed in the queue.
    fn track_materials(&mut self, material_instances: &RenderMaterialInstances) {
        let mut slots = mem::take(&mut self.extracted_slots);
        let since = self.material_tick_seen;
        for (entity, instance) in &material_instances.instances {
            if instance.last_change_tick.get() >= since
                && let Some(slot) = self.slots.get(*entity)
            {
                slots.push(slot);
            }
        }
        self.material_tick_seen = material_instances.current_change_tick.get();
        slots.sort_unstable();
        slots.dedup();
        for &slot in &slots {
            let Some(entity) = self.slots.entity(slot) else {
                continue;
            };
            let material = material_instances
                .instances
                .get(&entity)
                .map(|instance| instance.asset_id);
            let old = mem::replace(&mut self.slot_states[slot as usize].material, material);
            if old != material {
                if let Some(old) = old {
                    self.forget_material_slot(old);
                }
                if let Some(material) = material {
                    *self.material_slots.entry(material).or_default() += 1;
                }
            }
        }
        self.extracted_slots = slots;
    }

    /// Frees the IDs of materials not asked for this frame, and refreshes the slots whose material
    /// changed or whose material's ID, bin, binding or face flags did.
    fn refresh_materials(
        &mut self,
        raster_bins: &MeshletRasterBins,
        render_material_bindings: &RenderMaterialBindings,
        cutout_changes: &HashSet<UntypedAssetId>,
    ) {
        // A material keeps its ID while a meshlet instance uses it, or else while the prepare
        // systems ask for it: those of hidden, loading and marked meshes.
        let requested = mem::take(&mut self.material_ids_requested);
        let free_material_ids = &mut self.free_material_ids;
        let material_slots = &self.material_slots;
        self.material_id_lookup.retain(|material, id| {
            let keep = requested.contains(material) || material_slots.contains_key(material);
            if !keep {
                free_material_ids.insert(*id);
            }
            keep
        });
        self.material_ids_requested = requested;
        self.material_ids_requested.clear();

        let mut changed_materials = HashSet::<UntypedAssetId>::default();
        let mut states = HashMap::default();
        self.material_ids_present_in_scene.clear();
        for material in self.material_slots.keys() {
            let state = MaterialSlotState {
                id: self.material_id_lookup.get(material).copied(),
                bin: raster_bins.material_bins.get(material).copied(),
                binding_slot: render_material_bindings
                    .get(material)
                    .map(|binding| u32::from(binding.slot)),
                face_flags: self.material_face_flags.get(material).map(MeshFlags::bits),
                unshadable: self.unshadable.contains(material),
            };
            if let Some(id) = state.id {
                self.material_ids_present_in_scene.insert(id);
            }
            if self.material_states.get(material) != Some(&state) {
                changed_materials.insert(*material);
            }
            states.insert(*material, state);
        }
        self.material_states = states;
        // Prepared again in the same slot (another cutoff or alpha texture): only the shadow differs.
        changed_materials.extend(cutout_changes);

        let mut slots = mem::take(&mut self.extracted_slots);
        if !changed_materials.is_empty() {
            slots.extend(
                self.slot_states
                    .iter()
                    .enumerate()
                    .filter(|(_, state)| {
                        state
                            .material
                            .is_some_and(|material| changed_materials.contains(&material))
                    })
                    .map(|(slot, _)| slot as u32),
            );
            slots.sort_unstable();
            slots.dedup();
        }
        for slot in slots {
            self.refresh_slot(slot, raster_bins, render_material_bindings, cutout_changes);
        }
    }

    /// Writes a slot's material ID, raster bin, material bind group slot, face flags and effective
    /// visibility, marking only what changed for upload.
    fn refresh_slot(
        &mut self,
        slot: u32,
        raster_bins: &MeshletRasterBins,
        render_material_bindings: &RenderMaterialBindings,
        cutout_changes: &HashSet<UntypedAssetId>,
    ) {
        let index = slot as usize;
        if self.slots.entity(slot).is_none() {
            return;
        }
        let state = &mut self.slot_states[index];
        if state
            .material
            .is_some_and(|material| cutout_changes.contains(&material))
        {
            state.cutout_changes = state.cutout_changes.wrapping_add(1);
        }
        let state = &self.slot_states[index];
        let mut layers = if state.hidden {
            RenderLayers::none()
        } else {
            state.layers.clone()
        };
        let casting = if state.not_shadow_caster {
            ShadowCasting::None
        } else {
            ShadowCasting::All
        };
        let mut raster_bin = 0;
        let mut masked = false;
        let mut material_id = 0;
        let mut binding_slot = 0;
        let mut flags = state.flags;
        // Drawn but not shaded, it would be a flat blank shape that casts a shadow.
        let unshadable = state
            .material
            .is_some_and(|material| self.unshadable.contains(&material));
        if unshadable {
            layers = RenderLayers::none();
        }
        if let Some(material) = state.material {
            // Masked materials rasterize through their bin (`raster_bins.rs`), in every view. One
            // whose bin is not ready is not drawn at all (no render layer), rather than drawn
            // without its mask.
            if let Some(bin) = raster_bins.material_bins.get(&material) {
                raster_bin = masked_instance_state(*bin, &mut layers);
                masked = true;
            }
            if let Some(binding) = render_material_bindings.get(&material) {
                binding_slot = u32::from(binding.slot);
            }
            // Two-sided materials keep their back faces in the raster passes (and shade them with
            // the flipped normal, `visibility_buffer_resolve`); front-culling ones keep only those.
            if let Some(face_flags) = self.material_face_flags.get(&material) {
                flags |= face_flags.bits();
            }
            material_id = self.material_id_lookup.get(&material).copied().unwrap_or(0);
        }

        // The bin and the material decide the shape of a masked instance's shadow: virtual shadow map
        // pages drawn while the bin was not ready (no shadow), before the material was prepared (an
        // opaque shadow), with its old binding or with its old cutoff or texture are drawn again, and so
        // are pages drawn without an instance that could not be shaded.
        let old_bin = *self.instance_raster_bins.get(slot);
        let old_binding_slot = self
            .instance_uniforms
            .get(slot)
            .material_and_lightmap_bind_group_slot
            & 0xffff;
        if let Some(caster_box) = state.caster_box
            && (raster_bin != old_bin
                || state
                    .material
                    .is_some_and(|material| cutout_changes.contains(&material))
                || unshadable != state.unshadable
                || masked
                    && (self.instances[index].1 != layers || binding_slot != old_binding_slot))
        {
            self.shadow_box_changes.push(caster_box);
        }

        self.slot_states[index].unshadable = unshadable;
        let effective = &mut self.instances[index];
        if effective.1 != layers || effective.2 != casting {
            effective.1 = layers;
            effective.2 = casting;
            self.visibility_changes.push(slot);
        }
        if *self.instance_raster_bins.get(slot) != raster_bin {
            self.instance_raster_bins.set(slot, raster_bin);
        }
        if *self.instance_material_ids.get(slot) != material_id {
            self.instance_material_ids.set(slot, material_id);
        }
        let uniform = self.instance_uniforms.get(slot);
        let material_and_lightmap =
            (uniform.material_and_lightmap_bind_group_slot & 0xffff_0000) | binding_slot;
        if uniform.material_and_lightmap_bind_group_slot != material_and_lightmap
            || uniform.flags != flags
        {
            let uniform = self.instance_uniforms.get_mut(slot);
            uniform.material_and_lightmap_bind_group_slot = material_and_lightmap;
            uniform.flags = flags;
        }
    }
}

/// Changes a view follows one by one; with more, building its bits whole is cheaper.
fn follow_limit(slots: usize) -> usize {
    slots / 4 + 64
}

/// The raster bin of an instance whose material has a masked bin (`None` while it is not ready); no
/// render layer while the bin is not ready. It casts as an opaque instance does: the bins have rasters
/// for the per-view shadow views and for the virtual shadow map's chain.
fn masked_instance_state(bin: Option<u32>, layers: &mut RenderLayers) -> u32 {
    match bin {
        Some(bin) => bin,
        None => {
            *layers = RenderLayers::none();
            0
        }
    }
}

/// Before the raster bins: which instance uses which material.
pub fn track_meshlet_instance_materials(
    mut instance_manager: ResMut<InstanceManager>,
    render_material_instances: Res<RenderMaterialInstances>,
) {
    instance_manager.track_materials(&render_material_instances);
}

/// Records the material ID, raster bin, material bind group slot and face flags of each instance
/// whose material changed or whose material's state did, and notes which material IDs are used by
/// at least one instance in the scene.
///
/// The material bind group slot is refreshed whenever the material's binding moves (when its
/// textures change, for example as they finish loading): the material pass binds the material's
/// current bind group, and with an old slot it read another material's data, or past the end of
/// the bind group's arrays.
pub fn queue_material_meshlet_meshes(
    mut instance_manager: ResMut<InstanceManager>,
    render_material_bindings: Res<RenderMaterialBindings>,
    raster_bins: Res<MeshletRasterBins>,
    cutout_changes: Res<ShadowCutoutChanges>,
    mut verdicts: ResMut<MeshletMaterialVerdicts>,
    on_their_way: Res<MeshletMaterialEntities>,
    render_material_instances: Res<RenderMaterialInstances>,
    readiness: Res<MeshletMaterialReadiness>,
) {
    instance_manager.set_unshadable(verdicts.waiting.iter().chain(&verdicts.failed).copied());
    // Nothing is shown before a camera looked at the materials: its first pipelines compile without
    // a frame waiting for them.
    let shown: HashSet<UntypedAssetId> = instance_manager
        .materials()
        .filter(|material| {
            verdicts.judged
                && !verdicts.waiting.contains(material)
                && !verdicts.failed.contains(material)
        })
        .collect();
    verdicts.shown = shown;
    // A mesh that no view draws has no material instance, and nothing to wait for. Nor has a failed
    // pipeline.
    let ready = on_their_way.0.iter().copied().filter(|entity| {
        render_material_instances
            .instances
            .get(entity)
            .is_none_or(|instance| !verdicts.waiting.contains(&instance.asset_id))
    });
    readiness.publish(
        verdicts.judged,
        ready,
        if verdicts.judged {
            instance_manager.instances_of(verdicts.waiting.iter())
        } else {
            0
        },
    );
    instance_manager.refresh_materials(
        &raster_bins,
        &render_material_bindings,
        cutout_changes.changed_materials(),
    );
}

/// Instances whose extracted data changed.
type ChangedInstance = Or<(
    Changed<MeshletMesh3d>,
    Changed<InheritedVisibility>,
    Changed<GlobalTransform>,
    // Also set in the frame after an instance stopped moving: its motion vectors catch up then.
    Changed<PreviousGlobalTransform>,
    Changed<RenderLayers>,
    Added<NotShadowReceiver>,
    Added<NotShadowCaster>,
    Added<NotDecalReceiver>,
    Changed<StandInGroup>,
    Added<MeshletInstanceTemplate>,
)>;

type InstanceData = (
    Entity,
    &'static MeshletMesh3d,
    &'static InheritedVisibility,
    &'static GlobalTransform,
    Option<&'static PreviousGlobalTransform>,
    Option<&'static RenderLayers>,
    Has<NotShadowReceiver>,
    Has<NotShadowCaster>,
    Option<&'static StandInGroup>,
    Has<MeshletInstanceTemplate>,
    Has<NotDecalReceiver>,
);

type ExtractState = SystemState<(
    Query<'static, 'static, InstanceData, ChangedInstance>,
    Query<'static, 'static, InstanceData>,
    Res<'static, AssetServer>,
    ResMut<'static, Assets<MeshletMesh>>,
    MessageReader<'static, 'static, AssetEvent<MeshletMesh>>,
    RemovedComponents<'static, 'static, MeshletMesh3d>,
    RemovedComponents<'static, 'static, RenderLayers>,
    RemovedComponents<'static, 'static, NotShadowReceiver>,
    RemovedComponents<'static, 'static, NotShadowCaster>,
    RemovedComponents<'static, 'static, StandInGroup>,
    RemovedComponents<'static, 'static, NotDecalReceiver>,
)>;

fn is_loading(asset_server: &AssetServer, mesh: AssetId<MeshletMesh>) -> bool {
    asset_server.is_managed(mesh) && !asset_server.is_loaded_with_dependencies(mesh)
}

/// Extracts the meshlet instances that changed (all of them in the first frame and after a
/// [`MeshletMesh`] was modified), the removed ones, and those whose mesh finished loading.
pub fn extract_meshlet_mesh_entities(
    (mut meshlet_mesh_manager, mut meshlet_pages): (
        ResMut<MeshletMeshManager>,
        ResMut<MeshletPages>,
    ),
    mut instance_manager: ResMut<InstanceManager>,
    // TODO: Replace main_world and system_state when Extract<ResMut<Assets<MeshletMesh>>> is possible
    mut main_world: ResMut<MainWorld>,
    report: Res<MeshletCapacityReport>,
    mut system_state: Local<Option<ExtractState>>,
    render_entities: &Entities,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let instance_manager = instance_manager.as_mut();
    report.set_instances(instance_manager.take_stats());
    instance_manager.begin_extraction();
    instance_manager
        .view_instance_visibility
        .retain(|view_entity, _| render_entities.contains(*view_entity));

    if let Some(budget) = main_world.get_resource::<MeshletPageBudget>() {
        meshlet_pages.set_budget(budget.0);
    }

    let first_run = system_state.is_none();
    if first_run {
        *system_state = Some(SystemState::new(&mut main_world));
    }
    let system_state = system_state.as_mut().unwrap();
    let (
        changed_instances,
        all_instances,
        asset_server,
        mut assets,
        mut asset_events,
        mut removed_meshes,
        mut removed_layers,
        mut removed_not_receivers,
        mut removed_not_casters,
        mut removed_stand_in_groups,
        mut removed_not_decal_receivers,
    ) = system_state.get_mut(&mut main_world).unwrap();

    // Free GPU buffer space for any modified or dropped MeshletMesh assets. All instances are
    // extracted again after a modified one, whose BVH root moves. No instance shows an unused one,
    // and the roots of the others stay where they are.
    let mut full_rescan = first_run;
    for asset_event in asset_events.read() {
        if let AssetEvent::Unused { id } | AssetEvent::Modified { id } = asset_event {
            meshlet_mesh_manager.remove(id, &mut meshlet_pages);
            full_rescan |= matches!(asset_event, AssetEvent::Modified { .. });
        }
    }

    // Instances that left the scene, and those read again: components removed, meshes still
    // loading. A full rescan reads them all.
    let mut gone: Vec<MainEntity> = Vec::new();
    let mut again: Vec<Entity> = Vec::new();
    if full_rescan {
        removed_meshes.clear();
        removed_layers.clear();
        removed_not_receivers.clear();
        removed_not_casters.clear();
        removed_stand_in_groups.clear();
        removed_not_decal_receivers.clear();
        let present: MainEntityHashSet = all_instances
            .iter()
            .map(|item| MainEntity::from(item.0))
            .collect();
        gone.extend(
            (0..instance_manager.slots.len())
                // Assemblies are extracted on their own (`assembly_manager.rs`).
                .filter(|slot| {
                    instance_manager.slot_states[*slot as usize].kind != SlotKind::Assembly
                })
                .filter_map(|slot| instance_manager.slots.entity(slot))
                .chain(instance_manager.pending.iter().copied())
                .filter(|entity| !present.contains(entity)),
        );
    } else {
        gone.extend(
            removed_meshes
                .read()
                .filter(|entity| all_instances.get(*entity).is_err())
                .map(MainEntity::from),
        );
        again.extend(
            removed_layers
                .read()
                .chain(removed_not_receivers.read())
                .chain(removed_not_casters.read())
                .chain(removed_stand_in_groups.read())
                .chain(removed_not_decal_receivers.read())
                .chain(instance_manager.pending.iter().map(|entity| entity.id())),
        );
        again.sort_unstable();
        again.dedup();
    }
    let _rescan_span = full_rescan.then(|| info_span!("read_all_meshlet_instances").entered());
    let read: Vec<_> = if full_rescan {
        all_instances.iter().collect()
    } else {
        changed_instances
            .iter()
            .chain(
                again
                    .iter()
                    .filter(|entity| !changed_instances.contains(**entity))
                    .filter_map(|entity| all_instances.get(*entity).ok()),
            )
            .collect()
    };
    // The meshes of all of them are uploaded first, so that the shared buffers grow once a frame.
    meshlet_mesh_manager.upload(
        read.iter()
            .filter(|(_, meshlet_mesh, visibility, ..)| {
                visibility.get() && !is_loading(&asset_server, meshlet_mesh.id())
            })
            .map(|(_, meshlet_mesh, ..)| meshlet_mesh.id()),
        &mut assets,
        &mut meshlet_pages,
        &render_device,
        &render_queue,
    );

    let mut extract = |(
        entity,
        meshlet_mesh,
        visibility,
        transform,
        previous_transform,
        render_layers,
        not_shadow_receiver,
        not_shadow_caster,
        stand_in_group,
        template,
        not_decal_receiver,
    ): (
        Entity,
        &MeshletMesh3d,
        &InheritedVisibility,
        &GlobalTransform,
        Option<&PreviousGlobalTransform>,
        Option<&RenderLayers>,
        bool,
        bool,
        Option<&StandInGroup>,
        bool,
        bool,
    )| {
        let entity = MainEntity::from(entity);
        // Hidden instances keep their slot; without one they need none.
        if !visibility.get() {
            instance_manager.hide_instance(entity);
            return;
        }
        // Instances with an unloaded MeshletMesh asset wait, without a slot.
        if is_loading(&asset_server, meshlet_mesh.id()) {
            instance_manager.remove_instance(entity);
            instance_manager.pending.insert(entity);
            return;
        }
        // Without room for its mesh the instance waits like one whose asset is loading.
        let Some((root_bvh_node, aabb, bvh_depth)) = meshlet_mesh_manager.get(meshlet_mesh.id())
        else {
            instance_manager.remove_instance(entity);
            instance_manager.pending.insert(entity);
            return;
        };
        let world_box = WorldBox::from_aabb(
            &bevy_camera::primitives::Aabb {
                center: aabb.center.into(),
                half_extents: aabb.half_extent.into(),
            },
            transform,
        );
        let affine = transform.affine();
        instance_manager.set_instance(
            entity,
            ExtractedInstance {
                kind: if template {
                    SlotKind::Template
                } else {
                    SlotKind::Instance
                },
                root_bvh_node,
                aabb,
                bvh_depth,
                transform: affine,
                previous_transform: previous_transform.map_or(affine, |t| t.0),
                world_box: (!template).then_some(world_box),
                layers: render_layers.cloned().unwrap_or_default(),
                not_shadow_receiver,
                not_decal_receiver,
                not_shadow_caster,
                dynamic_shadow_caster: false,
                stand_in_group: StandInGroup::gpu_value(stand_in_group),
            },
        );
    };

    read.into_iter().for_each(&mut extract);
    for entity in gone {
        instance_manager.remove_instance(entity);
    }
    instance_manager.finish_extraction();
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meshlet::instance_slots::{plan_upload, UploadPlan};

    fn visible(words: &[u32], index: usize) -> bool {
        words[index / 32] & (1 << (index % 32)) == 0
    }

    fn words(layers: RenderLayers, casting: ShadowCasting, view: InstanceView) -> Vec<u32> {
        let instances = [(MainEntity::from(Entity::PLACEHOLDER), layers, casting)];
        instance_visibility_words(&instances, &RenderLayers::default(), view)
    }

    #[test]
    fn a_masked_caster_draws_in_every_view_through_its_bin() {
        let mut layers = RenderLayers::default();
        assert_eq!(masked_instance_state(Some(2), &mut layers), 2);
        for view in [InstanceView::Camera, InstanceView::Shadow] {
            assert!(visible(&words(layers.clone(), ShadowCasting::All, view), 0));
        }
        assert!(
            !visible(&words(layers, ShadowCasting::None, InstanceView::Shadow), 0),
            "NotShadowCaster"
        );
    }

    #[test]
    fn a_masked_instance_whose_bin_is_not_ready_is_not_drawn() {
        let mut layers = RenderLayers::default();
        assert_eq!(masked_instance_state(None, &mut layers), 0);
        for view in [InstanceView::Camera, InstanceView::Shadow] {
            assert!(
                !visible(&words(layers.clone(), ShadowCasting::All, view), 0),
                "drawn without its mask"
            );
        }
    }

    /// Pages of a virtual shadow map are cached: what was drawn before the mask was ready must not stay.
    #[test]
    fn a_bin_that_becomes_ready_redraws_the_shadow_pages_under_its_instances() {
        let material = UntypedAssetId::Uuid {
            type_id: core::any::TypeId::of::<u32>(),
            uuid: bevy_asset::uuid::Uuid::from_u128(3),
        };
        let other = UntypedAssetId::Uuid {
            type_id: core::any::TypeId::of::<u32>(),
            uuid: bevy_asset::uuid::Uuid::from_u128(4),
        };
        let mut manager = InstanceManager::new();
        manager.set_instance(entity(0), instance(0.0, 0.0));
        manager.set_instance(entity(1), instance(4.0, 4.0));
        let mut materials = RenderMaterialInstances::default();
        materials.instances.insert(
            entity(0),
            crate::RenderMaterialInstance {
                asset_id: material,
                last_change_tick: Default::default(),
            },
        );
        let mut redrawn = |bin: Option<Option<u32>>, prepared_again: &[UntypedAssetId]| {
            manager.track_materials(&materials);
            manager.finish_extraction();
            manager.shadow_box_changes.clear();
            let mut bins = MeshletRasterBins::default();
            if let Some(bin) = bin {
                bins.material_bins.insert(material, bin);
            }
            manager.refresh_materials(
                &bins,
                &RenderMaterialBindings::default(),
                &prepared_again.iter().copied().collect(),
            );
            manager.shadow_box_changes.len()
        };
        assert_eq!(redrawn(None, &[]), 0, "not prepared: drawn as opaque");
        assert_eq!(redrawn(Some(None), &[]), 1, "hidden while its bin compiles");
        assert_eq!(redrawn(Some(None), &[]), 0);
        assert_eq!(redrawn(Some(Some(1)), &[]), 1, "ready");
        assert_eq!(
            redrawn(Some(Some(1)), &[]),
            0,
            "still frames keep their pages"
        );
        assert_eq!(redrawn(Some(Some(2)), &[]), 1, "another bin");
        // Another cutoff or alpha texture in place: the bin and the bind group slot stay.
        assert_eq!(redrawn(Some(Some(2)), &[material]), 1, "prepared again");
        assert_eq!(redrawn(Some(Some(2)), &[other]), 0, "another material");
        assert_eq!(redrawn(Some(Some(2)), &[]), 0);
    }

    /// Drawn but not shaded it would be a flat blank shape with a shadow.
    #[test]
    fn an_instance_whose_material_cannot_be_shaded_is_in_no_view() {
        let material = UntypedAssetId::Uuid {
            type_id: core::any::TypeId::of::<u32>(),
            uuid: bevy_asset::uuid::Uuid::from_u128(6),
        };
        let mut manager = InstanceManager::new();
        manager.set_instance(entity(0), instance(0.0, 0.0));
        let mut materials = RenderMaterialInstances::default();
        materials.instances.insert(
            entity(0),
            crate::RenderMaterialInstance {
                asset_id: material,
                last_change_tick: Default::default(),
            },
        );
        let mut state = |unshadable: &[UntypedAssetId]| {
            manager.track_materials(&materials);
            manager.finish_extraction();
            manager.shadow_box_changes.clear();
            manager.set_unshadable(unshadable.iter().copied());
            manager.refresh_materials(
                &MeshletRasterBins::default(),
                &RenderMaterialBindings::default(),
                &HashSet::default(),
            );
            let (_, layers, casting) = manager.instances[0].clone();
            let shown = [InstanceView::Camera, InstanceView::Shadow]
                .map(|view| visible(&words(layers.clone(), casting, view), 0));
            (
                shown,
                manager.shadow_box_changes.len(),
                manager.instances_of(unshadable.iter()),
            )
        };
        assert_eq!(state(&[material]), ([false, false], 1, 1));
        // Shadow pages drawn without it are drawn again.
        assert_eq!(state(&[]), ([true, true], 1, 0));
        assert_eq!(state(&[]), ([true, true], 0, 0));
        assert_eq!(state(&[material]), ([false, false], 1, 1));
    }

    #[test]
    fn a_material_arriving_late_redraws_the_shadow_drawn_without_it() {
        let material = UntypedAssetId::Uuid {
            type_id: core::any::TypeId::of::<u32>(),
            uuid: bevy_asset::uuid::Uuid::from_u128(5),
        };
        let mut manager = InstanceManager::new();
        manager.set_instance(entity(0), instance(0.0, 0.0));
        let mut materials = RenderMaterialInstances::default();
        let mut bins = MeshletRasterBins::default();
        let mut redrawn = |materials: &RenderMaterialInstances, bins: &MeshletRasterBins| {
            manager.track_materials(materials);
            manager.finish_extraction();
            manager.shadow_box_changes.clear();
            manager.refresh_materials(
                bins,
                &RenderMaterialBindings::default(),
                &HashSet::default(),
            );
            manager.shadow_box_changes.len()
        };
        redrawn(&materials, &bins);
        materials.instances.insert(
            entity(0),
            crate::RenderMaterialInstance {
                asset_id: material,
                last_change_tick: materials.current_change_tick,
            },
        );
        bins.material_bins.insert(material, Some(1));
        assert_eq!(redrawn(&materials, &bins), 1, "it cast opaque before");
        assert_eq!(redrawn(&materials, &bins), 0);
    }

    fn entity(index: u32) -> MainEntity {
        MainEntity::from(Entity::from_raw_u32(index).unwrap())
    }

    fn instance(x: f32, previous_x: f32) -> ExtractedInstance {
        let transform = Affine3A::from_translation(Vec3::X * x);
        let previous_transform = Affine3A::from_translation(Vec3::X * previous_x);
        let aabb = MeshletAabb {
            center: Vec3::ZERO,
            half_extent: Vec3::ONE,
        };
        ExtractedInstance {
            kind: SlotKind::Instance,
            root_bvh_node: 0,
            aabb,
            bvh_depth: 1,
            transform,
            previous_transform,
            world_box: Some(WorldBox::from_aabb(
                &bevy_camera::primitives::Aabb {
                    center: aabb.center.into(),
                    half_extents: aabb.half_extent.into(),
                },
                &GlobalTransform::from(transform),
            )),
            layers: RenderLayers::default(),
            not_shadow_receiver: false,
            not_decal_receiver: false,
            not_shadow_caster: false,
            dynamic_shadow_caster: false,
            stand_in_group: 0,
        }
    }

    /// One frame after extraction: the queue refresh, then the slots each buffer uploads (as if into
    /// large enough buffers).
    fn frame(manager: &mut InstanceManager) -> u32 {
        manager.finish_extraction();
        manager.refresh_materials(
            &MeshletRasterBins::default(),
            &RenderMaterialBindings::default(),
            &HashSet::default(),
        );
        let len = manager.scene_instance_count;
        let mut total = 0;
        for dirty in [
            manager.instance_uniforms.dirty_mut(),
            manager.instance_aabbs.dirty_mut(),
            manager.instance_material_ids.dirty_mut(),
            manager.instance_raster_bins.dirty_mut(),
            manager.instance_stand_in_groups.dirty_mut(),
            manager.instance_bvh_root_nodes.dirty_mut(),
        ] {
            if let UploadPlan::Ranges(ranges) = plan_upload(len, Some(1 << 20), dirty) {
                total += ranges.iter().map(|r| r.end - r.start).sum::<u32>();
            }
        }
        total
    }

    /// Median CPU time of the deepest BVH and of one camera view's visibility bits while some
    /// instances are hidden or shown each frame (warm caches). Run by hand:
    /// `cargo test --release -p bevy_pbr --lib --features meshlet,meshlet_processor instance_timings -- --ignored --nocapture`
    #[test]
    #[ignore = "a timing, not a check"]
    #[expect(clippy::print_stdout, reason = "its numbers are read")]
    fn instance_timings() {
        use std::time::Instant;
        const FRAMES: usize = 201;
        let layers = RenderLayers::default();
        for total in [10_000u32, 50_000, 130_000] {
            for changed in [0, 1, 100, total] {
                let of = |i: u32| {
                    let mut extracted = instance(i as f32, i as f32);
                    extracted.bvh_depth = 1 + i % 12;
                    extracted
                };
                let mut manager = InstanceManager::new();
                for i in 0..total {
                    manager.set_instance(entity(i), of(i));
                }
                frame(&mut manager);
                let mut view = InstanceVisibilityBits::default();
                view.follow(&manager, &layers, InstanceView::Camera);
                view.words.dirty_mut().clear();
                let (mut depth, mut bits) = (Vec::new(), Vec::new());
                for n in 0..FRAMES {
                    manager.begin_extraction();
                    for i in (0..changed).map(|j| j * (total / changed.max(1))) {
                        if n % 2 == 0 {
                            manager.hide_instance(entity(i));
                        } else {
                            manager.set_instance(entity(i), of(i));
                        }
                    }
                    let start = Instant::now();
                    manager.finish_extraction();
                    depth.push(start.elapsed());
                    manager.refresh_materials(
                        &MeshletRasterBins::default(),
                        &RenderMaterialBindings::default(),
                        &HashSet::default(),
                    );
                    // The words and what is encoded for the upload, without the queue's copy.
                    let start = Instant::now();
                    view.follow(&manager, &layers, InstanceView::Camera);
                    let len = view.words.values().len() as u32;
                    if let UploadPlan::Ranges(ranges) =
                        plan_upload(len, Some(len), view.words.dirty_mut())
                    {
                        for range in ranges {
                            let words =
                                &view.words.values()[range.start as usize..range.end as usize];
                            let mut data = bevy_render::render_resource::encase::StorageBuffer::new(
                                Vec::<u8>::new(),
                            );
                            data.write(&words.to_vec()).unwrap();
                            core::hint::black_box(data);
                        }
                    }
                    bits.push(start.elapsed());
                }
                depth.sort_unstable();
                bits.sort_unstable();
                println!(
                    "instances {total:>6} changed {changed:>6}: depth {:>8.4} ms, bits {:>8.4} ms",
                    depth[FRAMES / 2].as_secs_f64() * 1e3,
                    bits[FRAMES / 2].as_secs_f64() * 1e3,
                );
            }
        }
    }

    /// Uploads the bits as the GPU gets them: into `gpu`, a buffer of `capacity` words.
    fn upload(bits: &mut InstanceVisibilityBits, gpu: &mut Vec<u32>) {
        let values = bits.words.values().to_vec();
        let capacity = (!gpu.is_empty()).then_some(gpu.len() as u32);
        match plan_upload(values.len() as u32, capacity, bits.words.dirty_mut()) {
            UploadPlan::Nothing => {}
            UploadPlan::Grow { capacity } => {
                *gpu = values.clone();
                gpu.resize(capacity as usize, 0);
            }
            UploadPlan::Ranges(ranges) => {
                for range in ranges {
                    let range = range.start as usize..range.end as usize;
                    gpu[range.clone()].copy_from_slice(&values[range]);
                }
            }
        }
    }

    /// Random shows, hides, removals, layer, caster, kind, depth and material bin changes over many
    /// frames: what each view's buffer holds equals a full rebuild, and the deepest BVH is the
    /// deepest of all slots. The views are drawn every frame, rarely, or from a later frame on; one
    /// changes its layers.
    #[test]
    fn view_bits_follow_random_changes_like_a_rebuild() {
        let material = UntypedAssetId::Uuid {
            type_id: core::any::TypeId::of::<u32>(),
            uuid: bevy_asset::uuid::Uuid::from_u128(9),
        };
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut random = move |below: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % u64::from(below)) as u32
        };
        let mut manager = InstanceManager::new();
        let mut materials = RenderMaterialInstances::default();
        // Camera, shadow, rare camera, late shadow, and one whose layers change.
        let mut views: Vec<(InstanceVisibilityBits, Vec<u32>)> =
            (0..5).map(|_| Default::default()).collect();
        let (mut followed, mut largest) = (0, 0);
        for frame_number in 0..600_u32 {
            manager.begin_extraction();
            // Entities the frame picks from: few, then past several word buffer capacities, then
            // few again, so the slot count grows and shrinks.
            let (pool, edits, remove_share) = match frame_number {
                0..100 => (90, random(8), 2),
                100..250 => (9000, 200, 1),
                250..400 => (9000, random(4), 3),
                400..450 => (9000, 300, 9),
                _ => (400, random(30), 4),
            };
            for _ in 0..edits {
                let id = entity(random(pool));
                match random(10) {
                    n if n < remove_share => manager.remove_instance(id),
                    9 => manager.hide_instance(id),
                    _ => {
                        let mut extracted = instance(0.0, 0.0);
                        extracted.bvh_depth = 1 + random(1 + frame_number % 13);
                        extracted.layers = RenderLayers::layer(random(3) as usize);
                        extracted.not_shadow_caster = random(4) == 0;
                        if random(20) == 0 {
                            extracted.kind = SlotKind::Assembly;
                        }
                        manager.set_instance(id, extracted);
                        if random(4) == 0 {
                            materials.instances.insert(
                                id,
                                crate::RenderMaterialInstance {
                                    asset_id: material,
                                    last_change_tick: materials.current_change_tick,
                                },
                            );
                        }
                    }
                }
            }
            // As an unchanged slot: the last ones removed lower the count past free ones.
            if frame_number % 37 == 36 {
                for i in (0..pool).rev().take(pool as usize / 2) {
                    manager.remove_instance(entity(i));
                }
            }
            manager.finish_extraction();
            manager.track_materials(&materials);
            let mut bins = MeshletRasterBins::default();
            match random(12) {
                0 => {
                    bins.material_bins.insert(material, None);
                }
                1..6 => {
                    bins.material_bins.insert(material, Some(1));
                }
                _ => {}
            }
            manager.refresh_materials(
                &bins,
                &RenderMaterialBindings::default(),
                &HashSet::default(),
            );
            largest = largest.max(manager.instances.len());

            assert_eq!(
                manager.max_bvh_depth,
                manager
                    .slot_states
                    .iter()
                    .map(|state| state.bvh_depth)
                    .max()
                    .unwrap_or(0),
                "frame {frame_number}"
            );
            for (index, (bits, gpu)) in views.iter_mut().enumerate() {
                let drawn = match index {
                    2 => random(9) == 0,
                    3 => frame_number >= 300,
                    _ => true,
                };
                if !drawn {
                    continue;
                }
                let layers = match index {
                    4 => RenderLayers::layer((frame_number / 50) as usize % 3),
                    _ => RenderLayers::from_layers(&[0, 1]),
                };
                let view = if index % 2 == 0 {
                    InstanceView::Camera
                } else {
                    InstanceView::Shadow
                };
                if let Some((seen, ..)) = &bits.built_for {
                    followed += usize::from(
                        *seen != manager.visibility_changes.generation()
                            && manager.visibility_changes.since(*seen).is_some(),
                    );
                }
                bits.follow(&manager, &layers, view);
                upload(bits, gpu);
                let rebuilt = instance_visibility_words(&manager.instances, &layers, view);
                assert_eq!(
                    bits.words.values(),
                    rebuilt,
                    "frame {frame_number} view {index}"
                );
                assert_eq!(
                    gpu[..rebuilt.len()],
                    rebuilt,
                    "uploaded, frame {frame_number} view {index}"
                );
            }
        }
        assert!(
            largest > 4096,
            "the word buffer grew past its first sizes: {largest}"
        );
        assert!(followed > 200, "views followed the log: {followed}");
    }

    #[test]
    fn view_bits_follow_the_changed_slots_only() {
        let mut manager = InstanceManager::new();
        for i in 0..200 {
            manager.set_instance(entity(i), instance(0.0, 0.0));
        }
        frame(&mut manager);
        let layers = RenderLayers::default();
        let mut bits = InstanceVisibilityBits::default();
        let mut gpu = Vec::new();
        bits.follow(&manager, &layers, InstanceView::Camera);
        upload(&mut bits, &mut gpu);
        bits.follow(&manager, &layers, InstanceView::Camera);
        assert!(bits.words.dirty_mut().is_empty(), "a still frame");

        // Hidden behind the log's back: only a look at every slot would see it.
        manager.instances[5].1 = RenderLayers::none();
        manager.begin_extraction();
        manager.hide_instance(entity(70));
        frame(&mut manager);
        bits.follow(&manager, &layers, InstanceView::Camera);
        assert!(!visible(bits.words.values(), 70));
        assert!(visible(bits.words.values(), 5), "slot 5 was not read");
        assert_eq!(*bits.words.dirty_mut(), [2], "slot 70's word");
    }

    #[test]
    fn a_still_frame_uploads_nothing() {
        let mut manager = InstanceManager::new();
        for i in 0..3 {
            manager.set_instance(entity(i), instance(i as f32, i as f32));
        }
        assert_eq!(frame(&mut manager), 6 * 3);
        assert_eq!(manager.scene_instance_count, 3);
        assert_eq!(frame(&mut manager), 0, "nothing changed");
    }

    #[test]
    fn a_moved_instance_uploads_its_own_slot_once_more_after_it_stopped() {
        let mut manager = InstanceManager::new();
        for i in 0..3 {
            manager.set_instance(entity(i), instance(i as f32, i as f32));
        }
        frame(&mut manager);
        manager.set_instance(entity(1), instance(5.0, 1.0));
        // Uniform, AABB, stand-in group and BVH root of slot 1.
        assert_eq!(frame(&mut manager), 4);
        // The frame after it stopped: only the previous transform changed, and it is uploaded.
        manager.set_instance(entity(1), instance(5.0, 5.0));
        assert_eq!(frame(&mut manager), 4);
        let uniform = manager.instance_uniforms.get(1);
        assert_eq!(uniform.previous_world_from_local, uniform.world_from_local);
        assert_eq!(frame(&mut manager), 0);
        assert_eq!(
            manager.shadow_box_changes.len(),
            5,
            "three new casters, then the old and the new box of the moved one"
        );
    }

    #[test]
    fn hidden_and_freed_slots_are_invisible_in_every_view() {
        let mut manager = InstanceManager::new();
        for i in 0..4 {
            manager.set_instance(entity(i), instance(0.0, 0.0));
        }
        frame(&mut manager);
        let generation = manager.visibility_changes.generation();
        manager.hide_instance(entity(1));
        manager.remove_instance(entity(2));
        frame(&mut manager);
        assert!(manager.visibility_changes.generation() > generation);
        assert_eq!(manager.scene_instance_count, 4, "slot 3 is still in use");
        let all = RenderLayers::from_layers(&[0, 1, 2, 3]);
        let words = instance_visibility_words(&manager.instances, &all, InstanceView::Shadow);
        assert!(visible(&words, 0) && visible(&words, 3));
        assert!(!visible(&words, 1), "hidden");
        assert!(!visible(&words, 2), "freed");

        // A new instance takes the free slot; the hidden one keeps its own.
        manager.set_instance(entity(9), instance(0.0, 0.0));
        frame(&mut manager);
        let words = instance_visibility_words(&manager.instances, &all, InstanceView::Camera);
        assert!(visible(&words, 2));
        manager.set_instance(entity(1), instance(0.0, 0.0));
        frame(&mut manager);
        let words = instance_visibility_words(&manager.instances, &all, InstanceView::Camera);
        assert!(visible(&words, 1), "shown again in its old slot");

        // Freeing the last slots lowers the instance count.
        manager.remove_instance(entity(3));
        manager.remove_instance(entity(9));
        frame(&mut manager);
        assert_eq!(manager.scene_instance_count, 2);
        assert_eq!(manager.instances.len(), 2);
    }

    #[test]
    fn a_caster_on_other_render_layers_invalidates_its_shadow() {
        let mut manager = InstanceManager::new();
        let on = |layer| {
            let mut extracted = instance(0.0, 0.0);
            extracted.layers = RenderLayers::layer(layer);
            extracted
        };
        manager.set_instance(entity(0), on(0));
        manager.shadow_box_changes.clear();
        manager.set_instance(entity(0), on(0));
        assert!(manager.shadow_box_changes.is_empty(), "nothing changed");
        manager.set_instance(entity(0), on(3));
        assert!(
            !manager.shadow_box_changes.is_empty(),
            "the light may not see it any more"
        );
    }

    #[test]
    fn assemblies_alone_draw_nothing_before_the_first_mesh_is_uploaded() {
        let mut manager = InstanceManager::new();
        let of_kind = |kind| ExtractedInstance {
            kind,
            ..instance(0.0, 0.0)
        };
        manager.set_instance(entity(0), of_kind(SlotKind::Assembly));
        manager.finish_extraction();
        assert_eq!(
            manager.scene_instance_count, 0,
            "the mesh buffers are still empty, a bind group of them is invalid"
        );
        manager.set_instance(entity(1), of_kind(SlotKind::Template));
        manager.finish_extraction();
        assert_eq!(manager.scene_instance_count, 2);
        // The buffers keep their size.
        manager.remove_instance(entity(1));
        manager.finish_extraction();
        assert_eq!(manager.scene_instance_count, 1);
    }

    #[test]
    fn an_instance_that_decals_leave_out_carries_the_flag() {
        let mut manager = InstanceManager::new();
        for left_out in [true, false] {
            let mut extracted = instance(0.0, 0.0);
            extracted.not_decal_receiver = left_out;
            manager.set_instance(entity(0), extracted);
            // The queue refresh of the frame writes the flags the GPU reads.
            frame(&mut manager);
            let flags = MeshFlags::from_bits_retain(manager.instance_uniforms.get(0).flags);
            assert_eq!(flags.contains(MeshFlags::NOT_DECAL_RECEIVER), left_out);
        }
    }

    #[test]
    fn an_assembly_that_starts_or_stops_swaying_in_the_shadow_invalidates_it() {
        let mut manager = InstanceManager::new();
        let assembly = |dynamic_shadow_caster| {
            let mut extracted = instance(0.0, 0.0);
            extracted.kind = SlotKind::Assembly;
            extracted.dynamic_shadow_caster = dynamic_shadow_caster;
            extracted
        };
        manager.set_instance(entity(0), assembly(false));
        frame(&mut manager);
        for dynamic in [true, false] {
            manager.shadow_box_changes.clear();
            manager.set_instance(entity(0), assembly(dynamic));
            assert!(
                !manager.shadow_box_changes.is_empty(),
                "cached pages have the parts, or lack them"
            );
            frame(&mut manager);
            let flags = MeshFlags::from_bits_retain(manager.instance_uniforms.get(0).flags);
            assert_eq!(flags.contains(MeshFlags::VSM_DYNAMIC_CASTER), dynamic);
            manager.shadow_box_changes.clear();
            manager.set_instance(entity(0), assembly(dynamic));
            assert!(manager.shadow_box_changes.is_empty(), "nothing changed");
        }
    }

    #[test]
    fn a_dynamic_instance_that_moves_leaves_the_static_casters_alone() {
        let mut manager = InstanceManager::new();
        let at = |x, dynamic_shadow_caster| {
            let mut extracted = instance(0.0, 0.0);
            extracted.world_box = Some(WorldBox {
                min: Vec3::splat(x).into(),
                max: Vec3::splat(x + 1.0).into(),
            });
            extracted.dynamic_shadow_caster = dynamic_shadow_caster;
            extracted
        };
        manager.set_instance(entity(0), at(0.0, false));
        frame(&mut manager);
        // The steps of a caster that turns dynamic with the second one and static with the fourth:
        // boxes of static casters and of dynamic ones.
        let steps = [
            (1.0, false, 2, 0),
            (2.0, true, 1, 1),
            (3.0, true, 0, 2),
            (4.0, false, 1, 1),
        ];
        for (x, dynamic, stale, moved) in steps {
            manager.begin_extraction();
            manager.set_instance(entity(0), at(x, dynamic));
            assert_eq!(manager.shadow_box_changes.len(), stale, "step to {x}");
            assert_eq!(
                manager.dynamic_shadow_box_changes.len(),
                moved,
                "step to {x}"
            );
            assert_eq!(manager.shadow_box_changes().count(), 2);
            frame(&mut manager);
        }
    }

    #[test]
    fn a_masked_template_with_another_binding_looks_different() {
        let material = UntypedAssetId::Uuid {
            type_id: core::any::TypeId::of::<u32>(),
            uuid: bevy_asset::uuid::Uuid::from_u128(3),
        };
        let mut manager = InstanceManager::new();
        let mut extracted = instance(0.0, 0.0);
        extracted.kind = SlotKind::Template;
        manager.set_instance(entity(0), extracted);
        let mut materials = RenderMaterialInstances::default();
        materials.instances.insert(
            entity(0),
            crate::RenderMaterialInstance {
                asset_id: material,
                last_change_tick: Default::default(),
            },
        );
        let mut drawn = |bin: Option<u32>, slot: u32, prepared_again: &[UntypedAssetId]| {
            manager.track_materials(&materials);
            manager.get_material_id(material);
            manager.finish_extraction();
            let mut bins = MeshletRasterBins::default();
            if let Some(bin) = bin {
                bins.material_bins.insert(material, Some(bin));
            }
            let mut bindings = RenderMaterialBindings::default();
            bindings.insert(
                material,
                bevy_render::material_bind_groups::MaterialBindingId {
                    group: bevy_render::material_bind_groups::MaterialBindGroupIndex(0),
                    slot: bevy_render::material_bind_groups::MaterialBindGroupSlot(slot),
                },
            );
            manager.refresh_materials(&bins, &bindings, &prepared_again.iter().copied().collect());
            manager.template(entity(0)).expect("a loaded template")
        };
        assert_eq!(
            drawn(None, 1, &[]),
            drawn(None, 2, &[]),
            "opaque: the same shape"
        );
        assert_eq!(drawn(Some(1), 1, &[]), drawn(Some(1), 1, &[]));
        assert_ne!(
            drawn(Some(1), 1, &[]),
            drawn(Some(1), 2, &[]),
            "its mask may be another one: shadows of its parts are redrawn"
        );
        // Another cutoff or alpha texture in place: the bin and the bind group slot stay.
        assert_ne!(
            drawn(Some(1), 2, &[]),
            drawn(Some(1), 2, &[material]),
            "prepared again"
        );
        assert_eq!(drawn(Some(1), 2, &[]), drawn(Some(1), 2, &[]));
    }

    #[test]
    fn templates_and_assemblies_are_not_drawn_themselves() {
        let mut manager = InstanceManager::new();
        for (i, kind) in [SlotKind::Instance, SlotKind::Template, SlotKind::Assembly]
            .into_iter()
            .enumerate()
        {
            let mut extracted = instance(0.0, 0.0);
            extracted.kind = kind;
            manager.set_instance(entity(i as u32), extracted);
        }
        frame(&mut manager);
        let visibility_slots: Vec<u32> = (0..3)
            .map(|slot| manager.instance_aabbs.get(slot).visibility_slot)
            .collect();
        assert_eq!(visibility_slots, [0, NOT_DRAWN, NOT_DRAWN]);
        assert_eq!(manager.slot(entity(2)), Some((2, SlotKind::Assembly)));
    }

    #[test]
    fn new_parts_invalidate_the_shadows_of_an_assembly_that_casts() {
        let mut manager = InstanceManager::new();
        let assembly = |not_shadow_caster| {
            let mut extracted = instance(0.0, 0.0);
            extracted.kind = SlotKind::Assembly;
            extracted.not_shadow_caster = not_shadow_caster;
            extracted
        };
        let parts = assembly(false).world_box;
        manager.set_instance(entity(0), assembly(false));
        manager.set_instance(entity(1), assembly(true));
        manager.shadow_box_changes.clear();
        manager.assembly_parts_changed(0, parts);
        assert_eq!(
            manager.shadow_box_changes.len(),
            2,
            "the parts inside the box changed, so the box is stale even if it stayed the same"
        );
        manager.assembly_parts_changed(1, parts);
        manager.hide_instance(entity(0));
        manager.shadow_box_changes.clear();
        manager.assembly_parts_changed(0, parts);
        assert!(
            manager.shadow_box_changes.is_empty(),
            "neither a hidden assembly nor one that casts no shadow has anything to invalidate"
        );
    }

    #[test]
    fn material_ids_stay_while_their_material_is_prepared() {
        let material = |n| UntypedAssetId::Uuid {
            type_id: core::any::TypeId::of::<u32>(),
            uuid: bevy_asset::uuid::Uuid::from_u128(n),
        };
        let (a, b) = (material(1), material(2));
        let mut manager = InstanceManager::new();
        let mut prepare = |materials: &[UntypedAssetId]| {
            let ids: Vec<u32> = materials
                .iter()
                .map(|m| manager.get_material_id(*m))
                .collect();
            manager.refresh_materials(
                &MeshletRasterBins::default(),
                &RenderMaterialBindings::default(),
                &HashSet::default(),
            );
            ids
        };
        assert_eq!(prepare(&[a, b]), vec![1, 2]);
        assert_eq!(prepare(&[b, a]), vec![2, 1], "stable, whatever the order");
        assert_eq!(prepare(&[b]), vec![2]);
        assert_eq!(prepare(&[a]), vec![1], "a's freed ID is reused");
        assert_eq!(manager.material_id_count(), 3);
    }

    #[test]
    fn a_material_keeps_its_id_while_an_instance_uses_it() {
        let material = UntypedAssetId::Uuid {
            type_id: core::any::TypeId::of::<u32>(),
            uuid: bevy_asset::uuid::Uuid::from_u128(7),
        };
        let mut manager = InstanceManager::new();
        manager.set_instance(entity(0), instance(0.0, 0.0));
        let mut materials = RenderMaterialInstances::default();
        materials.instances.insert(
            entity(0),
            crate::RenderMaterialInstance {
                asset_id: material,
                last_change_tick: Default::default(),
            },
        );
        manager.track_materials(&materials);
        let id = manager.get_material_id(material);
        assert_eq!(
            frame(&mut manager),
            6,
            "the new slot, its material ID included"
        );
        assert_eq!(*manager.instance_material_ids.get(0), id);
        // The entity left the camera's view: the prepare systems do not ask for its material.
        manager.track_materials(&materials);
        assert_eq!(frame(&mut manager), 0);
        assert_eq!(manager.get_material_id(material), id);
    }

    #[cfg(feature = "meshlet_processor")]
    mod extraction {
        use super::*;
        use crate::meshlet::{pages::tests::terrain, test_device::with_buffers_up_to};
        use bevy_app::{App, TaskPoolPlugin};
        use bevy_asset::{AssetApp, AssetPlugin};
        use bevy_ecs::{change_detection::DetectChangesMut, system::SystemId, world::World};
        use bevy_transform::components::Transform;
        use std::sync::LazyLock;

        /// A root block of 512 KiB and several pages.
        static MESH: LazyLock<MeshletMesh> =
            LazyLock::new(|| MeshletMesh::from_flat(&terrain(220, 40.0)).unwrap());

        /// A render world with its main world, and the extraction between them.
        struct Fixture {
            render: World,
            extract: SystemId,
        }

        /// Meshes have `pool` bytes of room.
        fn fixture(pool: u64) -> Fixture {
            let mut app = App::new();
            app.add_plugins((TaskPoolPlugin::default(), AssetPlugin::default()))
                .init_asset::<MeshletMesh>();
            let (device, queue) = with_buffers_up_to(256 << 20);
            let mut pages = MeshletPages::new(256 << 20, &device);
            pages.set_budget(pool);
            let mut render = World::new();
            let mut main = MainWorld::default();
            *main = mem::take(app.world_mut());
            render.insert_resource(main);
            render.insert_resource(MeshletMeshManager::new(
                256 << 20,
                Default::default(),
                &device,
            ));
            render.insert_resource(pages);
            render.insert_resource(InstanceManager::new());
            render.insert_resource(MeshletCapacityReport::default());
            render.insert_resource(device);
            render.insert_resource(queue);
            let extract = render.register_system(extract_meshlet_mesh_entities);
            Fixture { render, extract }
        }

        impl Fixture {
            fn main(&mut self) -> &mut World {
                self.render.resource_mut::<MainWorld>().into_inner()
            }

            /// An instance of a mesh of its own, at `x`.
            fn spawn(&mut self, x: f32) -> (Entity, AssetId<MeshletMesh>) {
                let main = self.main();
                let mesh = main.resource_mut::<Assets<MeshletMesh>>().add(MESH.clone());
                let id = mesh.id();
                let at = GlobalTransform::from(Transform::from_xyz(x, 0.0, 0.0));
                let entity = main
                    .spawn((MeshletMesh3d(mesh), InheritedVisibility::VISIBLE, at))
                    .id();
                (entity, id)
            }

            /// Moves an instance behind the back of change detection: only who reads it without a
            /// change sees it.
            fn move_unseen(&mut self, entity: Entity, x: f32) {
                let mut entity = self.main().entity_mut(entity);
                let mut at = entity.get_mut::<GlobalTransform>().unwrap();
                *at.bypass_change_detection() = Transform::from_xyz(x, 0.0, 0.0).into();
            }

            fn event(&mut self, event: AssetEvent<MeshletMesh>) {
                self.main().write_message(event);
            }

            fn frame(&mut self) {
                self.render.run_system(self.extract).unwrap();
                self.main().clear_trackers();
            }

            /// Where the renderer has an instance, or `None` without a slot.
            fn x(&self, entity: Entity) -> Option<f32> {
                let manager = self.render.resource::<InstanceManager>();
                let (slot, _) = manager.slot(entity.into())?;
                let state = &manager.slot_states[slot as usize];
                Some(state.caster_box.as_ref().unwrap().min.x)
            }
        }

        #[test]
        fn an_unused_mesh_goes_and_no_other_instance_is_read_again() {
            let mut f = fixture(64 << 20);
            let (stays, kept) = f.spawn(0.0);
            let (goes, unused) = f.spawn(0.0);
            f.frame();
            let at = f.x(stays).expect("it is drawn");
            f.move_unseen(stays, 100.0);
            f.main().despawn(goes);
            f.event(AssetEvent::Unused { id: unused });
            f.frame();
            assert_eq!(f.x(goes), None);
            assert_eq!(f.x(stays), Some(at), "nobody read it");
            let meshes = f.render.resource::<MeshletMeshManager>();
            assert!(meshes.get(unused).is_none(), "its room is free");
            assert!(meshes.get(kept).is_some());
        }

        #[test]
        fn a_modified_mesh_has_every_instance_read_again() {
            let mut f = fixture(64 << 20);
            let (stays, _) = f.spawn(0.0);
            let (_, modified) = f.spawn(0.0);
            f.frame();
            let at = f.x(stays).expect("it is drawn");
            f.move_unseen(stays, 100.0);
            f.main()
                .resource_mut::<Assets<MeshletMesh>>()
                .insert(modified, MESH.clone())
                .unwrap();
            f.event(AssetEvent::Modified { id: modified });
            f.frame();
            assert_eq!(f.x(stays), Some(at + 100.0));
            let meshes = f.render.resource::<MeshletMeshManager>();
            assert!(meshes.get(modified).is_some(), "uploaded again");
        }

        #[test]
        fn an_instance_without_room_gets_its_mesh_after_an_unused_one_went() {
            // Room for one root block.
            let mut f = fixture(768 << 10);
            let (first, unused) = f.spawn(0.0);
            f.frame();
            let (waits, _) = f.spawn(0.0);
            f.frame();
            assert!(f.x(first).is_some() && f.x(waits).is_none());
            f.main().despawn(first);
            f.event(AssetEvent::Unused { id: unused });
            f.frame();
            assert!(f.x(waits).is_some());
        }
    }
}
