use super::{
    allocator::{IndexAllocator, RetainedBindingArray},
    assets::AssetState,
    lights::{GpuLightSource, LightSourceId, LightState, MAX_EMISSIVE_TRIANGLES},
    BlasManager, RaytracingMesh3d, RaytracingSceneBindings,
};
use crate::scene::{
    range::{Bounds, RangeFilter, Viewer},
    RaytracingStandIn,
};
use bevy_asset::AssetId;
use bevy_ecs::{
    entity::{Entity, EntityHashMap, EntityHashSet},
    name::Name,
    query::{Changed, Or, With},
    system::Query,
};
use bevy_math::{Affine3, Affine3Ext, Vec3, Vec4};
use bevy_mesh::Mesh;
use bevy_pbr::{MeshMaterial3d, PreviousGlobalTransform, StandardMaterial};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    impl_atomic_pod,
    mesh::allocator::MeshAllocator,
    render_resource::{AtomicPod, AtomicSparseBufferVec, Buffer, BufferId, BufferUsages},
};
use bevy_transform::components::GlobalTransform;
use bevy_utils::{once, Parallel};
use bytemuck::{Pod, Zeroable};
use core::{hash::Hash, num::NonZeroU32};
use tracing::{info_span, warn};

/// Length of the scene bind group's vertex and index slab binding arrays.
pub const MAX_MESH_SLAB_COUNT: NonZeroU32 = NonZeroU32::new(500).unwrap();

#[derive(Clone, Copy, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GpuInstanceGeometryIds {
    vertex_buffer_id: u32,
    vertex_buffer_offset: u32,
    index_buffer_id: u32,
    index_buffer_offset: u32,
    triangle_count: u32,
    /// [`RaytracingStandIn::max_error`] (local units), negative for meshes that are drawn as traced.
    stand_in_error: f32,
    /// [`RaytracingStandIn::group`], 0 for meshes that are drawn as traced.
    stand_in_group: u32,
}

/// A world-from-local affine transform, stored transposed as three rows.
#[derive(Clone, Copy, Default, PartialEq, Pod, Zeroable)]
#[repr(C)]
pub struct GpuTransform([Vec4; 3]);

impl GpuTransform {
    /// The three rows as the flat row-major 3x4 a [`TlasInstance`] wants.
    ///
    /// [`TlasInstance`]: bevy_render::render_resource::TlasInstance
    fn rows(self) -> [f32; 12] {
        bytemuck::cast(self)
    }

    /// The bounding sphere of what has the bounding sphere `local` in its own space.
    fn transform_bounds(&self, local: Bounds) -> Bounds {
        let rows = self.0;
        let axis = |i: usize| Vec3::new(rows[0][i], rows[1][i], rows[2][i]);
        let scale = axis(0).length().max(axis(1).length()).max(axis(2).length());
        Bounds {
            center: Vec3::from_array(rows.map(|row| row.dot(local.center.extend(1.0)))),
            radius: local.radius * scale,
        }
    }
}

/// The device address of a slot's acceleration structure. Zero marks an inactive slot.
#[derive(Clone, Copy, Default, PartialEq, Pod, Zeroable)]
#[repr(transparent)]
pub struct GpuBlasRef(u64);

impl GpuBlasRef {
    const NONE: Self = Self(0);
}

impl_atomic_pod!(GpuInstanceGeometryIds, GpuInstanceGeometryIdsBlob);
impl_atomic_pod!(GpuTransform, GpuTransformBlob);
impl_atomic_pod!(GpuBlasRef, GpuBlasRefBlob);

fn storage_buffer<T: AtomicPod>(label: &str) -> AtomicSparseBufferVec<T> {
    AtomicSparseBufferVec::new(BufferUsages::STORAGE, label.into())
}

/// Everything tracked per raytracing instance.
#[derive(Clone, Copy)]
struct Instance {
    slot: u32,
    mesh: AssetId<Mesh>,
    material: AssetId<StandardMaterial>,
    stand_in_error: f32,
    stand_in_group: u32,
    buffers: Option<(BufferId, BufferId)>,
}

/// What decides whether the TLAS holds the instance in a slot. The default is a free slot.
#[derive(Clone, Copy, Default)]
struct Presence {
    /// The mesh's acceleration structure, or [`GpuBlasRef::NONE`] while the instance is not drawable.
    blas: GpuBlasRef,
    /// Bounding spheres in the mesh's own space and in the world.
    local_bounds: Bounds,
    bounds: Bounds,
    is_emissive: bool,
    in_range: bool,
}

/// Stable slots, reverse dependency indices and GPU data owned by raytracing instances.
pub struct InstanceState {
    pub vertex_buffers: RetainedBindingArray<BufferId, Buffer>,
    pub index_buffers: RetainedBindingArray<BufferId, Buffer>,
    pub transforms: AtomicSparseBufferVec<GpuTransform>,
    pub previous_frame_transforms: AtomicSparseBufferVec<GpuTransform>,
    pub geometry_ids: AtomicSparseBufferVec<GpuInstanceGeometryIds>,
    pub material_ids: AtomicSparseBufferVec<u32>,
    /// What the TLAS holds in each slot: nothing for an instance that is out of range.
    pub blas_refs: AtomicSparseBufferVec<GpuBlasRef>,
    pub slots: IndexAllocator,
    records: EntityHashMap<Instance>,
    /// By slot, as long as [`Self::blas_refs`].
    presence: Vec<Presence>,
    range: RangeFilter,
    /// Slots whose transform changed since [`Self::update_range`].
    moved: Parallel<Vec<u32>>,
    /// Whether something the TLAS is built from changed since its last build.
    pub tlas_stale: bool,
    /// Drawable instances, in range or not.
    pub live_count: u32,
    /// Instances the TLAS holds.
    pub traced_count: u32,
    pub pending_refresh: EntityHashSet,
    /// Emissive meshes already named in a warning for having too many triangles.
    oversized_emissive: HashSet<AssetId<Mesh>>,
    mesh_instances: HashMap<AssetId<Mesh>, EntityHashSet>,
    pub material_instances: HashMap<AssetId<StandardMaterial>, EntityHashSet>,
}

impl InstanceState {
    pub fn new() -> Self {
        Self {
            vertex_buffers: RetainedBindingArray::new(),
            index_buffers: RetainedBindingArray::new(),
            transforms: storage_buffer("solari_transforms"),
            previous_frame_transforms: storage_buffer("solari_previous_frame_transforms"),
            geometry_ids: storage_buffer("solari_geometry_ids"),
            material_ids: storage_buffer("solari_material_ids"),
            blas_refs: storage_buffer("solari_blas_refs"),
            slots: IndexAllocator::new(),
            records: EntityHashMap::default(),
            presence: Vec::new(),
            range: RangeFilter::default(),
            moved: Parallel::default(),
            tlas_stale: false,
            live_count: 0,
            traced_count: 0,
            pending_refresh: EntityHashSet::default(),
            oversized_emissive: HashSet::default(),
            mesh_instances: HashMap::default(),
            material_instances: HashMap::default(),
        }
    }

    /// The slot, mesh and world-from-local transform of every instance the TLAS holds.
    ///
    /// Only the `wgpu-core` TLAS build path needs this, to fill in the instance descriptors that
    /// the raw path sets up on the GPU. Slots with a null acceleration structure reference are not
    /// currently drawable or not in range, and are left out.
    pub fn traced(&self) -> impl Iterator<Item = (u32, AssetId<Mesh>, [f32; 12])> + '_ {
        self.records.values().filter_map(|instance| {
            let slot = instance.slot;
            (self.blas_refs.get(slot) != GpuBlasRef::NONE)
                .then(|| (slot, instance.mesh, self.transforms.get(slot).rows()))
        })
    }

    /// Queues every instance using `material_id` to be re-resolved.
    pub fn invalidate_material(&mut self, material_id: AssetId<StandardMaterial>) {
        if let Some(instances) = self.material_instances.get(&material_id) {
            self.pending_refresh.extend(instances.iter().copied());
        }
    }
}

pub type InstanceQueryData<'w> = (
    &'w RaytracingMesh3d,
    &'w MeshMaterial3d<StandardMaterial>,
    &'w GlobalTransform,
    &'w PreviousGlobalTransform,
    Option<&'w RaytracingStandIn>,
    Option<&'w Name>,
);

pub type ChangedInstanceFilter = (
    With<RaytracingMesh3d>,
    Or<(
        Changed<RaytracingMesh3d>,
        Changed<MeshMaterial3d<StandardMaterial>>,
        Changed<RaytracingStandIn>,
    )>,
);

/// The scene state an instance resolves its GPU data against.
pub struct InstanceInputs<'a> {
    pub assets: &'a AssetState,
    pub blas_manager: &'a BlasManager,
    pub mesh_allocator: &'a MeshAllocator,
}

fn unlink<K: Eq + Hash>(map: &mut HashMap<K, EntityHashSet>, key: &K, entity: Entity) {
    let now_empty = map.get_mut(key).is_some_and(|instances| {
        instances.remove(&entity);
        instances.is_empty()
    });
    if now_empty {
        map.remove(key);
    }
}

fn relink<K: Copy + Eq + Hash>(
    map: &mut HashMap<K, EntityHashSet>,
    entity: Entity,
    previous: Option<K>,
    key: K,
) {
    if previous == Some(key) {
        return;
    }
    if let Some(previous) = previous {
        unlink(map, &previous, entity);
    }
    map.entry(key).or_default().insert(entity);
}

impl InstanceState {
    pub fn remove_instances(
        &mut self,
        lights: &mut LightState,
        removed: impl IntoIterator<Item = Entity>,
    ) {
        let _span = info_span!("remove_instances").entered();
        for entity in removed {
            self.remove_instance(lights, entity);
        }
    }

    pub fn refresh_instances(
        &mut self,
        inputs: &InstanceInputs,
        lights: &mut LightState,
        instances: &Query<InstanceQueryData>,
        changed_instances: &Query<Entity, ChangedInstanceFilter>,
    ) {
        let _span = info_span!("refresh_instances").entered();

        let mut refresh = core::mem::take(&mut self.pending_refresh);
        refresh.extend(changed_instances.iter());

        let moved_meshes = inputs.mesh_allocator.meshes_displaced_by_slab_growth();
        for mesh_id in inputs
            .blas_manager
            .changed_meshes()
            .iter()
            .copied()
            .chain(moved_meshes)
        {
            if let Some(mesh_instances) = self.mesh_instances.get(&mesh_id) {
                refresh.extend(mesh_instances.iter().copied());
            }
        }

        crate::scene::diag::count("refreshed", refresh.len() as u64);
        crate::scene::diag::name_moved(|e| instances.get(e).ok().and_then(|d| d.5.map(|n| n.to_string())));
        for entity in refresh {
            match instances.get(entity) {
                Ok(data) => self.refresh_instance(inputs, lights, entity, data),
                Err(_) => self.remove_instance(lights, entity),
            }
        }
    }

    fn reserve_slot(&mut self, slot: u32) {
        let len = slot + 1;
        self.transforms.grow(len);
        self.previous_frame_transforms.grow(len);
        self.blas_refs.grow(len);
        if self.presence.len() < len as usize {
            self.presence.resize(len as usize, Presence::default());
        }
    }

    fn refresh_instance(
        &mut self,
        inputs: &InstanceInputs,
        lights: &mut LightState,
        entity: Entity,
        (mesh, material, transform, previous_frame_transform, stand_in, name): InstanceQueryData,
    ) {
        let mesh_id = mesh.id();
        let material_id = material.id();
        let previous = self.records.get(&entity).copied();

        relink(
            &mut self.mesh_instances,
            entity,
            previous.map(|instance| instance.mesh),
            mesh_id,
        );
        relink(
            &mut self.material_instances,
            entity,
            previous.map(|instance| instance.material),
            material_id,
        );

        let slot = match previous {
            Some(previous) => previous.slot,
            None => self.slots.allocate(),
        };
        self.reserve_slot(slot);

        // Seed only once. Later refreshes must not overwrite transforms written by extraction.
        if previous.is_none() {
            self.write_transforms(slot, transform, previous_frame_transform);
        }

        let mut instance = Instance {
            slot,
            mesh: mesh_id,
            material: material_id,
            // The render world's stand-in is negative for instances that are none (extract.rs).
            stand_in_error: stand_in.map_or(-1.0, |s| s.max_error),
            stand_in_group: stand_in
                .filter(|s| s.max_error >= 0.0)
                .map_or(0, |s| s.group.0.get()),
            buffers: previous.and_then(|instance| instance.buffers),
        };
        let retry = self.resolve_instance(inputs, lights, entity, &mut instance, || {
            let mesh_name = mesh
                .path()
                .map_or_else(|| format!("{mesh_id}"), ToString::to_string);
            match name {
                Some(name) => format!("{mesh_name} of \"{name}\""),
                None => mesh_name,
            }
        });

        self.records.insert(entity, instance);
        if retry {
            self.pending_refresh.insert(entity);
        }
    }

    /// Writes what the shaders read about the instance, or takes it out of the scene while it lacks
    /// something.
    ///
    /// Returns whether to try again next frame. A missing mesh or material needs no retry: its arrival
    /// refreshes the instances that use it.
    fn resolve_instance(
        &mut self,
        inputs: &InstanceInputs,
        lights: &mut LightState,
        entity: Entity,
        instance: &mut Instance,
        describe: impl FnOnce() -> String,
    ) -> bool {
        let slot = instance.slot;
        let (Some(vertex_slice), Some(index_slice), Some(material_slot), Some(blas_address)) = (
            inputs.mesh_allocator.mesh_vertex_slice(&instance.mesh),
            inputs.mesh_allocator.mesh_index_slice(&instance.mesh),
            inputs.assets.material_slots.get(&instance.material),
            inputs.blas_manager.device_address(&instance.mesh),
        ) else {
            self.deactivate_instance(lights, entity, instance);
            let blas = inputs.blas_manager.get(&instance.mesh);
            return blas.is_some_and(|blas| blas.handle().is_none());
        };

        let vertex_buffer_key = vertex_slice.buffer.id();
        let index_buffer_key = index_slice.buffer.id();
        let capacity = MAX_MESH_SLAB_COUNT.get();
        if !self.vertex_buffers.has_room(&vertex_buffer_key, capacity)
            || !self.index_buffers.has_room(&index_buffer_key, capacity)
        {
            once!(warn!(
                "Solari scene needs more than {} mesh slabs. Instances past that limit will \
                 not be rendered.",
                MAX_MESH_SLAB_COUNT.get()
            ));
            self.deactivate_instance(lights, entity, instance);
            return true;
        }

        let previous_buffers = instance.buffers.take();
        let vertex_buffer_id = self
            .vertex_buffers
            .acquire(vertex_buffer_key, capacity, || vertex_slice.buffer.clone())
            .expect("vertex slab binding array had room but handed out no slot");
        let index_buffer_id = self
            .index_buffers
            .acquire(index_buffer_key, capacity, || index_slice.buffer.clone())
            .expect("index slab binding array had room but handed out no slot");
        instance.buffers = Some((vertex_buffer_key, index_buffer_key));
        self.release_buffers(previous_buffers);

        let triangle_count = (index_slice.range.len() / 3) as u32;
        self.geometry_ids.grow_and_set(
            slot,
            GpuInstanceGeometryIds {
                vertex_buffer_id,
                vertex_buffer_offset: vertex_slice.range.start,
                index_buffer_id,
                index_buffer_offset: index_slice.range.start,
                triangle_count,
                stand_in_error: instance.stand_in_error,
                stand_in_group: instance.stand_in_group,
            },
        );
        self.material_ids.grow_and_set(slot, material_slot);

        let is_emissive = inputs
            .assets
            .emissive_materials
            .contains(&instance.material);
        let presence = &mut self.presence[slot as usize];
        presence.local_bounds = inputs
            .blas_manager
            .bounds(&instance.mesh)
            .unwrap_or_default();
        presence.is_emissive = is_emissive;
        self.set_blas(slot, GpuBlasRef(blas_address));

        let light = is_emissive
            .then(|| GpuLightSource::new_emissive_mesh_light(slot, triangle_count))
            .flatten();
        match light {
            Some(light) => lights.add_light(LightSourceId::EmissiveMesh(entity), light),
            None => {
                if is_emissive && self.oversized_emissive.insert(instance.mesh) {
                    warn!(
                        "Solari: the emissive mesh {} has {triangle_count} triangles, over the \
                         {MAX_EMISSIVE_TRIANGLES} a light can have; it is drawn and traced but not \
                         sampled as a light",
                        describe()
                    );
                }
                lights.remove_light(LightSourceId::EmissiveMesh(entity));
            }
        }
        false
    }

    fn write_transforms(
        &self,
        slot: u32,
        transform: &GlobalTransform,
        previous_frame_transform: &PreviousGlobalTransform,
    ) {
        let transform = GpuTransform(Affine3::from(transform.affine()).to_transpose());
        if self.transforms.get(slot) != transform {
            self.transforms.set(slot, transform);
            self.moved.borrow_local_mut().push(slot);
        }
        self.previous_frame_transforms.set_if_changed(
            slot,
            GpuTransform(Affine3::from(previous_frame_transform.0).to_transpose()),
        );
    }

    /// Takes this frame's cameras and moved instances, and lets instances in and out of the TLAS.
    pub fn update_range(&mut self, viewers: &[Viewer]) {
        let _span = info_span!("update_range").entered();

        let mut moved = Vec::new();
        self.moved.drain_into(&mut moved);
        let look_at_all = self.range.update(viewers);

        for slot in moved {
            // The TLAS holds a copy of the transform
            self.tlas_stale |= self.blas_refs.get(slot) != GpuBlasRef::NONE;
            self.place(slot);
        }
        if look_at_all {
            for slot in 0..self.presence.len() as u32 {
                self.update_presence(slot);
            }
        }
    }

    /// Points a slot at its mesh's acceleration structure, or at nothing, keeping `live_count` in step.
    fn set_blas(&mut self, slot: u32, blas: GpuBlasRef) {
        let presence = &mut self.presence[slot as usize];
        match (presence.blas != GpuBlasRef::NONE, blas != GpuBlasRef::NONE) {
            (false, true) => self.live_count += 1,
            (true, false) => self.live_count -= 1,
            _ => {}
        }
        presence.blas = blas;
        self.place(slot);
    }

    /// Takes over the slot's transform and local bounds.
    fn place(&mut self, slot: u32) {
        let presence = &mut self.presence[slot as usize];
        presence.bounds = self
            .transforms
            .get(slot)
            .transform_bounds(presence.local_bounds);
        self.update_presence(slot);
    }

    /// Decides whether the TLAS holds the slot's instance.
    fn update_presence(&mut self, slot: u32) {
        let presence = &mut self.presence[slot as usize];
        // Out of range from the start, so that a slot's next instance has to come in like any other.
        presence.in_range = presence.blas != GpuBlasRef::NONE
            && (presence.is_emissive || self.range.contains(&presence.bounds, presence.in_range));
        let reference = if presence.in_range {
            presence.blas
        } else {
            GpuBlasRef::NONE
        };

        let previous = self.blas_refs.get(slot);
        if previous == reference {
            return;
        }
        self.blas_refs.set(slot, reference);
        self.tlas_stale = true;
        match (previous != GpuBlasRef::NONE, reference != GpuBlasRef::NONE) {
            (false, true) => self.traced_count += 1,
            (true, false) => self.traced_count -= 1,
            _ => {}
        }
    }

    /// Whether the GPU still lacks some of what the raw TLAS build reads.
    pub fn are_tlas_uploads_pending(&self) -> bool {
        self.transforms.is_upload_pending() || self.blas_refs.is_upload_pending()
    }

    fn deactivate_instance(
        &mut self,
        lights: &mut LightState,
        entity: Entity,
        instance: &mut Instance,
    ) {
        self.set_blas(instance.slot, GpuBlasRef::NONE);
        lights.remove_light(LightSourceId::EmissiveMesh(entity));
        self.release_buffers(instance.buffers.take());
    }

    fn release_buffers(&mut self, buffers: Option<(BufferId, BufferId)>) {
        if let Some((vertex_key, index_key)) = buffers {
            self.vertex_buffers.release(&vertex_key);
            self.index_buffers.release(&index_key);
        }
    }

    fn remove_instance(&mut self, lights: &mut LightState, entity: Entity) {
        let Some(mut instance) = self.records.remove(&entity) else {
            return;
        };

        self.deactivate_instance(lights, entity, &mut instance);
        self.slots.release(instance.slot);
        self.pending_refresh.remove(&entity);
        unlink(&mut self.mesh_instances, &instance.mesh, entity);
        unlink(&mut self.material_instances, &instance.material, entity);
    }
}

impl RaytracingSceneBindings {
    /// Parallel hot path: one entity lookup, then two allocation-free sparse writes.
    pub fn move_instance(
        &self,
        entity: Entity,
        transform: &GlobalTransform,
        previous_frame_transform: &PreviousGlobalTransform,
    ) {
        if let Some(instance) = self.instances.records.get(&entity) {
            if self.instances.transforms.get(instance.slot) != GpuTransform(Affine3::from(transform.affine()).to_transpose()) {
                crate::scene::diag::count("moved", 1);
                crate::scene::diag::moved(entity);
            }
            self.instances
                .write_transforms(instance.slot, transform, previous_frame_transform);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::RaytracingRange;

    const BLAS: GpuBlasRef = GpuBlasRef(1);

    fn viewer(x: f32) -> Viewer {
        Viewer {
            position: Vec3::new(x, 0.0, 0.0),
            range: RaytracingRange {
                max_distance: 100.0,
                min_size: 0.0,
            },
        }
    }

    /// Moves a slot as extraction does.
    fn move_to(state: &InstanceState, slot: u32, x: f32) {
        let transform = GlobalTransform::from_xyz(x, 0.0, 0.0);
        let previous = PreviousGlobalTransform(transform.affine());
        state.write_transforms(slot, &transform, &previous);
    }

    /// Instances with a radius of 1, seen from the origin.
    fn scene(at: &[f32]) -> InstanceState {
        let mut state = InstanceState::new();
        for &x in at {
            let slot = state.slots.allocate();
            state.reserve_slot(slot);
            move_to(&state, slot, x);
            state.presence[slot as usize].local_bounds.radius = 1.0;
            state.set_blas(slot, BLAS);
        }
        state.update_range(&[viewer(0.0)]);
        state
    }

    /// Whether the TLAS would be built in a frame with this camera.
    fn frame(state: &mut InstanceState, camera: f32) -> bool {
        state.update_range(&[viewer(camera)]);
        core::mem::take(&mut state.tlas_stale)
    }

    fn traced(state: &InstanceState) -> Vec<bool> {
        (0..state.slots.high_water_mark())
            .map(|slot| state.blas_refs.get(slot) != GpuBlasRef::NONE)
            .collect()
    }

    #[test]
    fn a_scene_at_rest_needs_no_build() {
        let mut state = scene(&[0.0, 50.0]);
        assert!(frame(&mut state, 0.0), "the first build");
        for _ in 0..5 {
            move_to(&state, 1, 50.0);
            assert!(!frame(&mut state, 0.0));
        }
    }

    #[test]
    fn a_moved_instance_needs_one_build() {
        let mut state = scene(&[0.0, 50.0, 500.0]);
        frame(&mut state, 0.0);
        move_to(&state, 1, 51.0);
        assert!(frame(&mut state, 0.0));
        assert!(!frame(&mut state, 0.0));

        move_to(&state, 2, 400.0);
        assert!(!frame(&mut state, 0.0), "it stays out of range");
        move_to(&state, 2, 60.0);
        assert!(frame(&mut state, 0.0), "it came into range");
        assert_eq!(traced(&state), [true, true, true]);
        move_to(&state, 1, 500.0);
        assert!(frame(&mut state, 0.0), "it left the range");
        assert_eq!(traced(&state), [true, false, true]);
        assert_eq!((state.live_count, state.traced_count), (3, 2));
    }

    #[test]
    fn an_instance_at_the_edge_does_not_come_and_go() {
        let mut state = scene(&[0.0, 101.0]);
        frame(&mut state, 0.0);
        assert_eq!(traced(&state), [true, true]);
        for i in 0..20 {
            let jitter = if i % 2 == 0 { -0.05 } else { 0.05 };
            assert!(!frame(&mut state, jitter));
        }
        // Steps large enough to look at every instance again
        for i in 0..20 {
            let step = if i % 2 == 0 { -3.0 } else { 0.0 };
            assert!(!frame(&mut state, step));
        }
        assert!(frame(&mut state, -12.0), "far enough beyond the edge");
        assert_eq!(traced(&state), [true, false]);
        assert!(!frame(&mut state, -3.0), "not yet near enough");
        assert!(frame(&mut state, 0.0));
    }

    #[test]
    fn an_emissive_instance_is_always_in_range() {
        let mut state = scene(&[500.0]);
        assert_eq!(traced(&state), [false]);
        state.presence[0].is_emissive = true;
        state.set_blas(0, BLAS);
        assert_eq!(traced(&state), [true]);
    }

    #[test]
    fn a_reused_slot_starts_out_of_range() {
        // Within the distance at which an instance stays, beyond the one at which it comes in
        let mut state = scene(&[50.0]);
        move_to(&state, 0, 105.0);
        frame(&mut state, 0.0);
        assert_eq!(traced(&state), [true]);
        state.set_blas(0, GpuBlasRef::NONE);
        assert!(frame(&mut state, 0.0), "a removed instance needs a build");
        state.set_blas(0, BLAS);
        assert_eq!(traced(&state), [false]);
    }

    #[test]
    fn a_new_acceleration_structure_needs_a_build() {
        let mut state = scene(&[0.0, 500.0]);
        frame(&mut state, 0.0);
        state.set_blas(1, GpuBlasRef(2));
        assert!(!frame(&mut state, 0.0), "the instance is out of range");
        state.set_blas(0, GpuBlasRef(2));
        assert!(frame(&mut state, 0.0));
    }

    #[test]
    fn bounds_follow_the_transform() {
        let transform = GlobalTransform::from(
            bevy_transform::components::Transform::from_xyz(1.0, 2.0, 3.0)
                .with_rotation(bevy_math::Quat::from_rotation_z(
                    core::f32::consts::FRAC_PI_2,
                ))
                .with_scale(Vec3::new(1.0, 4.0, 2.0)),
        );
        let bounds = GpuTransform(Affine3::from(transform.affine()).to_transpose())
            .transform_bounds(Bounds {
                center: Vec3::new(1.0, 1.0, 0.0),
                radius: 0.5,
            });
        assert!(bounds.center.distance(Vec3::new(-3.0, 3.0, 3.0)) < 1e-5);
        assert!((bounds.radius - 2.0).abs() < 1e-5);
    }
}
