use super::{
    asset::{BvhNode, Meshlet, MeshletAabb, MeshletCullData},
    capacity::{MeshletBufferStats, MeshletBufferUse, MeshletCapacityReport},
    persistent_buffer::{BufferRefused, ElementPlanner, GrowableBuffer, PersistentGpuBuffer},
    persistent_buffer_impls::MeshletDataStart,
    MeshletMesh,
};
use alloc::sync::Arc;
use bevy_asset::{AssetId, Assets};
use bevy_ecs::{
    resource::Resource,
    system::{Commands, Res, ResMut},
};
use bevy_math::Vec2;
use bevy_platform::{
    collections::{HashMap, HashSet},
    sync::Mutex,
};
use bevy_render::{
    render_resource::{BufferAddress, CommandEncoderDescriptor},
    renderer::{RenderDevice, RenderQueue},
};
use core::ops::Range;
use thiserror::Error;
use tracing::error;

/// Manages uploading [`MeshletMesh`] asset data to the GPU.
#[derive(Resource)]
pub struct MeshletMeshManager {
    pub vertex_positions: PersistentGpuBuffer<Arc<[u32]>>,
    pub vertex_normals: PersistentGpuBuffer<Arc<[u32]>>,
    pub vertex_uvs: PersistentGpuBuffer<Arc<[Vec2]>>,
    pub indices: PersistentGpuBuffer<Arc<[u8]>>,
    pub bvh_nodes: PersistentGpuBuffer<Arc<[BvhNode]>>,
    pub meshlets: PersistentGpuBuffer<Arc<[Meshlet]>>,
    pub meshlet_cull_data: PersistentGpuBuffer<Arc<[MeshletCullData]>>,
    planners: MeshPlanners,
    meshlet_mesh_slices: HashMap<AssetId<MeshletMesh>, (MeshRanges, MeshletAabb, u32)>,
    /// Meshes there was no room for. Their instances wait, and ask again every frame.
    refused: HashSet<AssetId<MeshletMesh>>,
    /// Meshes the device had no memory for. Asked for again once a mesh is unloaded: until then
    /// the answer would be the same, at the price of an allocation every frame.
    out_of_memory: HashSet<AssetId<MeshletMesh>>,
    uploaded_bounds: UploadedMeshletBounds,
}

/// The fewest bytes a growth adds to a planner's buffer with the largest elements. Above eight times
/// this, a buffer grows by an eighth, so that little memory lies unused.
const GROWTH_STEP: u64 = 16 << 20;

/// Bytes per element of the index planner: a mesh's indices are padded to whole words.
const INDEX_ELEMENT: u64 = size_of::<u32>() as u64;

/// What the buffers of a planner hold: the one with the largest elements reaches a limit in bytes first.
#[derive(Clone)]
struct PlannedBuffers {
    planner: ElementPlanner,
    largest: &'static str,
    largest_element: u64,
}

impl PlannedBuffers {
    /// `max_bytes` is what the device allows for a buffer, `addressable` how many elements the offsets
    /// in the shaders reach.
    fn new(
        largest: &'static str,
        largest_element: usize,
        max_bytes: BufferAddress,
        addressable: u64,
    ) -> Self {
        let largest_element = largest_element as u64;
        Self {
            planner: ElementPlanner::new(
                (max_bytes / largest_element).min(addressable),
                GROWTH_STEP / largest_element,
            ),
            largest,
            largest_element,
        }
    }

    fn check(&mut self, elements: u64) -> Result<(), MeshletBufferFull> {
        if self.planner.fits(elements) {
            return Ok(());
        }
        Err(MeshletBufferFull {
            buffer: self.largest,
            needed: elements * self.largest_element,
            used: self.planner.used() * self.largest_element,
            limit: self.planner.max_elements() * self.largest_element,
        })
    }

    /// Only for a size that [`Self::check`] passed.
    fn allocate(&mut self, elements: u64) -> Range<u64> {
        self.planner
            .allocate(elements)
            .expect("checked before that it fits")
    }
}

/// A mesh does not fit into one of the buffers all meshlet meshes share.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
#[error(
    "the buffer `{buffer}` has no room: the mesh needs {needed} bytes in one piece, {used} of at most {limit} bytes are in use"
)]
struct MeshletBufferFull {
    buffer: &'static str,
    needed: u64,
    used: u64,
    limit: u64,
}

/// Where each mesh lies in the shared buffers. Buffers the shaders read with the same index are planned
/// together: normals with UVs, and meshlets with their cull data.
#[derive(Clone)]
struct MeshPlanners {
    vertex_positions: PlannedBuffers,
    vertex_attributes: PlannedBuffers,
    indices: PlannedBuffers,
    bvh_nodes: PlannedBuffers,
    meshlets: PlannedBuffers,
}

/// The sizes or places of a mesh, in elements of each planner.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PerPlanner<T> {
    vertex_positions: T,
    vertex_attributes: T,
    indices: T,
    bvh_nodes: T,
    meshlets: T,
}

type MeshRanges = PerPlanner<Range<u64>>;

/// What became of one mesh of a batch.
enum Placement<E> {
    Placed(MeshRanges),
    /// A buffer is at the most it can hold.
    Full(MeshletBufferFull),
    /// The buffers did not grow to hold the mesh.
    NoMemory(E),
}

impl PerPlanner<u64> {
    fn of(mesh: &MeshletMesh) -> Self {
        debug_assert_eq!(mesh.vertex_normals.len(), mesh.vertex_uvs.len());
        debug_assert_eq!(mesh.meshlets.len(), mesh.meshlet_cull_data.len());
        Self {
            vertex_positions: mesh.vertex_positions.len() as u64,
            vertex_attributes: mesh.vertex_normals.len() as u64,
            indices: (mesh.indices.len() as u64).div_ceil(INDEX_ELEMENT),
            bvh_nodes: mesh.bvh.len() as u64,
            meshlets: mesh.meshlets.len() as u64,
        }
    }
}

impl MeshPlanners {
    /// `max_bytes` is what the device allows for one buffer.
    fn new(max_bytes: BufferAddress) -> Self {
        // All offsets are `u32`, those of the indices in bytes.
        let addressable = u64::from(u32::MAX);
        Self {
            vertex_positions: PlannedBuffers::new(
                "meshlet_vertex_positions",
                size_of::<u32>(),
                max_bytes,
                addressable,
            ),
            vertex_attributes: PlannedBuffers::new(
                "meshlet_vertex_uvs",
                size_of::<Vec2>(),
                max_bytes,
                addressable,
            ),
            indices: PlannedBuffers::new(
                "meshlet_indices",
                INDEX_ELEMENT as usize,
                max_bytes,
                addressable / INDEX_ELEMENT,
            ),
            bvh_nodes: PlannedBuffers::new(
                "meshlet_bvh_nodes",
                size_of::<BvhNode>(),
                max_bytes,
                addressable,
            ),
            meshlets: PlannedBuffers::new(
                "meshlet_cull_data",
                size_of::<MeshletCullData>(),
                max_bytes,
                addressable,
            ),
        }
    }

    /// Room for a mesh in every buffer, or in none.
    fn allocate(&mut self, sizes: &PerPlanner<u64>) -> Result<MeshRanges, MeshletBufferFull> {
        self.vertex_positions.check(sizes.vertex_positions)?;
        self.vertex_attributes.check(sizes.vertex_attributes)?;
        self.indices.check(sizes.indices)?;
        self.bvh_nodes.check(sizes.bvh_nodes)?;
        self.meshlets.check(sizes.meshlets)?;
        Ok(PerPlanner {
            vertex_positions: self.vertex_positions.allocate(sizes.vertex_positions),
            vertex_attributes: self.vertex_attributes.allocate(sizes.vertex_attributes),
            indices: self.indices.allocate(sizes.indices),
            bvh_nodes: self.bvh_nodes.allocate(sizes.bvh_nodes),
            meshlets: self.meshlets.allocate(sizes.meshlets),
        })
    }

    /// Places meshes in order. `grow` makes the buffers as large as planned, given the planned
    /// sizes, or leaves all of them as they are. When it fails, nothing of the batch is planned and
    /// both halves are tried on their own, so every mesh that there is memory for finds its place.
    fn place<E>(
        &mut self,
        meshes: &[PerPlanner<u64>],
        grow: &mut impl FnMut(&PerPlanner<u64>) -> Result<(), E>,
        placements: &mut Vec<Placement<E>>,
    ) {
        if meshes.is_empty() {
            return;
        }
        let before = self.clone();
        let planned: Vec<_> = meshes.iter().map(|sizes| self.allocate(sizes)).collect();
        match grow(&self.capacities()) {
            Ok(()) => placements.extend(planned.into_iter().map(|result| match result {
                Ok(ranges) => Placement::Placed(ranges),
                Err(full) => Placement::Full(full),
            })),
            Err(error) => {
                *self = before;
                if meshes.len() == 1 {
                    placements.push(Placement::NoMemory(error));
                } else {
                    let (first, second) = meshes.split_at(meshes.len() / 2);
                    self.place(first, grow, placements);
                    self.place(second, grow, placements);
                }
            }
        }
    }

    fn capacities(&self) -> PerPlanner<u64> {
        PerPlanner {
            vertex_positions: self.vertex_positions.planner.capacity(),
            vertex_attributes: self.vertex_attributes.planner.capacity(),
            indices: self.indices.planner.capacity(),
            bvh_nodes: self.bvh_nodes.planner.capacity(),
            meshlets: self.meshlets.planner.capacity(),
        }
    }

    fn free(&mut self, ranges: MeshRanges) {
        self.vertex_positions.planner.free(ranges.vertex_positions);
        self.vertex_attributes
            .planner
            .free(ranges.vertex_attributes);
        self.indices.planner.free(ranges.indices);
        self.bvh_nodes.planner.free(ranges.bvh_nodes);
        self.meshlets.planner.free(ranges.meshlets);
    }

    fn buffers(&self) -> [MeshletBufferUse; 5] {
        [
            &self.vertex_positions,
            &self.vertex_attributes,
            &self.indices,
            &self.bvh_nodes,
            &self.meshlets,
        ]
        .map(|buffers| MeshletBufferUse {
            name: buffers.largest,
            used_bytes: buffers.planner.used() * buffers.largest_element,
            limit_bytes: buffers.planner.max_elements() * buffers.largest_element,
        })
    }
}

/// The boxes of the uploaded meshes, whose assets left the main world. Shared by both worlds: the
/// main world reports the boxes of shadow casters (`shadow_changes.rs`).
#[derive(Resource, Clone, Default)]
pub(crate) struct UploadedMeshletBounds(Arc<Mutex<HashMap<AssetId<MeshletMesh>, MeshletAabb>>>);

impl UploadedMeshletBounds {
    /// Takes a mesh out of the main world for its upload, and keeps its box.
    pub(crate) fn take_mesh(
        &self,
        asset_id: AssetId<MeshletMesh>,
        assets: &mut Assets<MeshletMesh>,
    ) -> Option<MeshletMesh> {
        let mesh = assets.remove_untracked(asset_id)?;
        self.0.lock().unwrap().insert(asset_id, mesh.aabb);
        Some(mesh)
    }

    /// The box of a mesh, uploaded or not, or `None` while it is loading.
    pub(crate) fn get(
        &self,
        asset_id: AssetId<MeshletMesh>,
        assets: &Assets<MeshletMesh>,
    ) -> Option<MeshletAabb> {
        match assets.get(asset_id) {
            Some(mesh) => Some(mesh.aabb),
            None => self.0.lock().unwrap().get(&asset_id).copied(),
        }
    }
}

pub fn init_meshlet_mesh_manager(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    uploaded_bounds: Res<UploadedMeshletBounds>,
) {
    let limits = render_device.limits();
    let max_bytes = limits
        .max_storage_buffer_binding_size
        .min(limits.max_buffer_size);
    commands.insert_resource(MeshletMeshManager::new(
        max_bytes,
        uploaded_bounds.clone(),
        &render_device,
    ));
}

impl MeshletMeshManager {
    /// `max_bytes` is what the device allows for one buffer.
    fn new(
        max_bytes: BufferAddress,
        uploaded_bounds: UploadedMeshletBounds,
        render_device: &RenderDevice,
    ) -> Self {
        Self {
            vertex_positions: PersistentGpuBuffer::new("meshlet_vertex_positions", render_device),
            vertex_normals: PersistentGpuBuffer::new("meshlet_vertex_normals", render_device),
            vertex_uvs: PersistentGpuBuffer::new("meshlet_vertex_uvs", render_device),
            indices: PersistentGpuBuffer::new("meshlet_indices", render_device),
            bvh_nodes: PersistentGpuBuffer::new("meshlet_bvh_nodes", render_device),
            meshlets: PersistentGpuBuffer::new("meshlets", render_device),
            meshlet_cull_data: PersistentGpuBuffer::new("meshlet_cull_data", render_device),
            planners: MeshPlanners::new(max_bytes),
            meshlet_mesh_slices: HashMap::default(),
            refused: HashSet::default(),
            out_of_memory: HashSet::default(),
            uploaded_bounds,
        }
    }

    /// Plans a place for each of `meshes` that has none yet, grows the shared buffers once for all
    /// of them and queues their data. A mesh without room, in a buffer at its limit or in the
    /// device's memory, is reported once and stays an asset.
    pub fn upload(
        &mut self,
        meshes: impl IntoIterator<Item = AssetId<MeshletMesh>>,
        assets: &mut Assets<MeshletMesh>,
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
    ) {
        let mut asked = HashSet::<AssetId<MeshletMesh>>::default();
        let new: Vec<_> = meshes
            .into_iter()
            .filter(|id| {
                !self.meshlet_mesh_slices.contains_key(id)
                    && !self.out_of_memory.contains(id)
                    && asked.insert(*id)
            })
            .collect();
        if new.is_empty() {
            return;
        }
        let sizes: Vec<_> = new
            .iter()
            .map(|id| {
                PerPlanner::of(assets.get(*id).expect(
                    "MeshletMesh asset was already unloaded but is not registered with MeshletMeshManager",
                ))
            })
            .collect();

        let mut planners = self.planners.clone();
        let mut placements = Vec::with_capacity(new.len());
        planners.place(
            &sizes,
            &mut |capacities| self.grow(capacities, render_device, render_queue),
            &mut placements,
        );
        self.planners = planners;

        for (asset_id, placement) in new.into_iter().zip(placements) {
            match placement {
                Placement::Placed(ranges) => {
                    self.refused.remove(&asset_id);
                    let mesh = self.uploaded_bounds.take_mesh(asset_id, assets).unwrap();
                    self.queue_writes(&mesh, &ranges);
                    self.meshlet_mesh_slices
                        .insert(asset_id, (ranges, mesh.aabb, mesh.bvh_depth));
                }
                Placement::Full(full) => {
                    if self.refused.insert(asset_id) {
                        error!(
                            "Meshlet mesh {asset_id} is not drawn: {full}. It is uploaded once other meshlet meshes are unloaded."
                        );
                    }
                }
                Placement::NoMemory(refused) => {
                    self.refused.remove(&asset_id);
                    self.out_of_memory.insert(asset_id);
                    error!(
                        "Meshlet mesh {asset_id} is not drawn, out of GPU memory: {refused}. It is tried again once another meshlet mesh is unloaded."
                    );
                }
            }
        }
    }

    /// The index of the root BVH node, the box and the depth of the BVH of an uploaded mesh, or
    /// `None` while the shared buffers have no room for it.
    pub fn get(&self, asset_id: AssetId<MeshletMesh>) -> Option<(u32, MeshletAabb, u32)> {
        let (ranges, aabb, bvh_depth) = self.meshlet_mesh_slices.get(&asset_id)?;
        Some((ranges.bvh_nodes.start as u32, *aabb, *bvh_depth))
    }

    /// Grows the buffers to the planned sizes, in elements: all of those that have to, or none.
    fn grow(
        &mut self,
        capacities: &PerPlanner<u64>,
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
    ) -> Result<(), BufferRefused> {
        let PerPlanner {
            vertex_positions,
            vertex_attributes,
            indices,
            bvh_nodes,
            meshlets,
        } = *capacities;
        let buffers: [(&mut dyn GrowableBuffer, u64); 7] = [
            (
                &mut self.vertex_positions,
                vertex_positions * size_of::<u32>() as u64,
            ),
            (
                &mut self.vertex_normals,
                vertex_attributes * size_of::<u32>() as u64,
            ),
            (
                &mut self.vertex_uvs,
                vertex_attributes * size_of::<Vec2>() as u64,
            ),
            (&mut self.indices, indices * INDEX_ELEMENT),
            (&mut self.bvh_nodes, bvh_nodes * size_of::<BvhNode>() as u64),
            (&mut self.meshlets, meshlets * size_of::<Meshlet>() as u64),
            (
                &mut self.meshlet_cull_data,
                meshlets * size_of::<MeshletCullData>() as u64,
            ),
        ];
        // All new buffers first: if one is refused, the others are dropped unused.
        let mut grown = Vec::with_capacity(buffers.len());
        for (buffer, size) in buffers {
            if let Some(new_buffer) = buffer.larger(size, render_device)? {
                grown.push((buffer, new_buffer));
            }
        }
        if grown.is_empty() {
            return Ok(());
        }
        let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("persistent_gpu_buffer_expand"),
        });
        for (buffer, new_buffer) in grown {
            buffer.grow_into(new_buffer, &mut command_encoder);
        }
        render_queue.submit([command_encoder.finish()]);
        Ok(())
    }

    fn queue_writes(&mut self, mesh: &MeshletMesh, ranges: &MeshRanges) {
        // The planners keep every offset within `u32`.
        let positions = ranges.vertex_positions.start;
        let attributes = ranges.vertex_attributes.start;
        let indices = ranges.indices.start * INDEX_ELEMENT;
        let meshlets = ranges.meshlets.start;
        self.vertex_positions.queue_write(
            Arc::clone(&mesh.vertex_positions),
            (),
            positions * size_of::<u32>() as u64,
        );
        self.vertex_normals.queue_write(
            Arc::clone(&mesh.vertex_normals),
            (),
            attributes * size_of::<u32>() as u64,
        );
        self.vertex_uvs.queue_write(
            Arc::clone(&mesh.vertex_uvs),
            (),
            attributes * size_of::<Vec2>() as u64,
        );
        self.indices
            .queue_write(Arc::clone(&mesh.indices), (), indices);
        self.meshlets.queue_write(
            Arc::clone(&mesh.meshlets),
            MeshletDataStart {
                vertex_position_word: positions as u32,
                vertex_attribute: attributes as u32,
                index: indices as u32,
            },
            meshlets * size_of::<Meshlet>() as u64,
        );
        self.meshlet_cull_data.queue_write(
            Arc::clone(&mesh.meshlet_cull_data),
            (),
            meshlets * size_of::<MeshletCullData>() as u64,
        );
        self.bvh_nodes.queue_write(
            Arc::clone(&mesh.bvh),
            meshlets as u32,
            ranges.bvh_nodes.start * size_of::<BvhNode>() as u64,
        );
    }

    pub fn remove(&mut self, asset_id: &AssetId<MeshletMesh>) {
        self.uploaded_bounds.0.lock().unwrap().remove(asset_id);
        self.refused.remove(asset_id);
        self.out_of_memory.remove(asset_id);
        if let Some((ranges, _, _)) = self.meshlet_mesh_slices.remove(asset_id) {
            self.planners.free(ranges);
            self.out_of_memory.clear();
        }
    }

    /// Writes what [`Self::upload`] queued.
    fn write(&mut self, render_queue: &RenderQueue) {
        for written in [
            self.vertex_positions.perform_writes(render_queue),
            self.vertex_normals.perform_writes(render_queue),
            self.vertex_uvs.perform_writes(render_queue),
            self.indices.perform_writes(render_queue),
            self.bvh_nodes.perform_writes(render_queue),
            self.meshlets.perform_writes(render_queue),
            self.meshlet_cull_data.perform_writes(render_queue),
        ] {
            if let Err(refused) = written {
                error!("Meshlet data is missing: {refused}");
            }
        }
    }

    fn stats(&self) -> MeshletBufferStats {
        MeshletBufferStats {
            meshes: self.meshlet_mesh_slices.len() as u32,
            refused_meshes: (self.refused.len() + self.out_of_memory.len()) as u32,
            buffers: self.planners.buffers(),
            allocated_bytes: self.vertex_positions.size()
                + self.vertex_normals.size()
                + self.vertex_uvs.size()
                + self.indices.size()
                + self.bvh_nodes.size()
                + self.meshlets.size()
                + self.meshlet_cull_data.size(),
        }
    }
}

/// Upload all newly queued [`MeshletMesh`] asset data to the GPU.
pub fn perform_pending_meshlet_mesh_writes(
    mut meshlet_mesh_manager: ResMut<MeshletMeshManager>,
    render_queue: Res<RenderQueue>,
    report: Res<MeshletCapacityReport>,
) {
    meshlet_mesh_manager.write(&render_queue);
    report.set_buffers(meshlet_mesh_manager.stats());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meshlet::test_device::with_buffers_up_to;
    use bytemuck::Zeroable;

    /// The binding limit of wgpu on Vulkan.
    const VULKAN: u64 = 2147483644;
    /// The binding limit of wgpu on an M5 Pro. `maxBufferLength` is `METAL_BUFFER`, but while indirect calls are
    /// validated (`InstanceFlags::VALIDATION_INDIRECT_CALL`) wgpu caps it at what a `u32` holds.
    const METAL: u64 = 4294967292;
    const METAL_BUFFER: u64 = 41747087360;

    /// A mesh with the shares measured on baked high-poly models (engine #860).
    fn mesh(source_triangles: u64) -> PerPlanner<u64> {
        PerPlanner {
            vertex_positions: source_triangles * 1021 / 1000,
            vertex_attributes: source_triangles * 1555 / 1000,
            indices: source_triangles * 1485 / 1000,
            bvh_nodes: source_triangles / 3700 + 1,
            meshlets: source_triangles / 62 + 1,
        }
    }

    #[test]
    fn many_large_meshes_fit_until_a_buffer_is_at_its_limit() {
        for (limit, buffer, at_least) in [
            (VULKAN, "meshlet_vertex_uvs", 115),
            (METAL, "meshlet_vertex_uvs", 230),
            (METAL_BUFFER, "meshlet_indices", 480),
        ] {
            let mut planners = MeshPlanners::new(limit);
            let mut meshes = 0;
            let full = loop {
                match planners.allocate(&mesh(1_500_000)) {
                    Ok(ranges) => {
                        meshes += 1;
                        let last_byte = ranges.indices.end * INDEX_ELEMENT - 1;
                        assert!(u32::try_from(last_byte).is_ok(), "index offsets are bytes");
                    }
                    Err(full) => break full,
                }
            };
            assert_eq!(full.buffer, buffer);
            assert!(meshes >= at_least, "{meshes} meshes at a limit of {limit}");
            assert!(full.used <= full.limit && full.used + full.needed > full.limit);
            let text = full.to_string();
            for number in [full.needed, full.used, full.limit] {
                assert!(text.contains(&number.to_string()), "{text}");
            }
            assert!(text.contains(buffer), "{text}");
            let stats = MeshletBufferStats {
                buffers: planners.buffers(),
                ..Default::default()
            };
            assert_eq!(stats.fullest().name, buffer);
            assert_eq!(stats.fullest().used_bytes, full.used);
        }
    }

    #[test]
    fn a_refused_mesh_takes_no_room_and_fits_once_another_is_gone() {
        let mut planners = MeshPlanners::new(VULKAN);
        let mut live = Vec::new();
        while let Ok(ranges) = planners.allocate(&mesh(20_000_000)) {
            live.push(ranges);
        }
        let used = planners.vertex_positions.planner.used();
        assert!(planners.allocate(&mesh(20_000_000)).is_err());
        assert_eq!(
            planners.vertex_positions.planner.used(),
            used,
            "positions fit, but the mesh did not"
        );
        let freed = live.swap_remove(2);
        planners.free(freed.clone());
        assert_eq!(planners.allocate(&mesh(20_000_000)), Ok(freed));
    }

    #[test]
    fn no_buffer_is_planned_past_the_limit_while_meshes_come_and_go() {
        let mut planners = MeshPlanners::new(VULKAN);
        let mut live = Vec::new();
        let mut random = 1u32;
        let mut refused = 0;
        for _ in 0..4000 {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            match planners.allocate(&mesh(250_000 + u64::from(random >> 8) % 2_000_000)) {
                Ok(ranges) => live.push(ranges),
                Err(_) => {
                    refused += 1;
                    for _ in 0..3 {
                        planners.free(live.swap_remove((random >> 5) as usize % live.len()));
                    }
                }
            }
            let attributes = planners.vertex_attributes.planner.capacity();
            assert!(attributes * size_of::<Vec2>() as u64 <= VULKAN);
            let meshlets = planners.meshlets.planner.capacity();
            assert!(meshlets * size_of::<MeshletCullData>() as u64 <= VULKAN);
        }
        assert!(refused > 100, "the limit was reached {refused} times");
        for ranges in live {
            planners.free(ranges);
        }
        assert!(
            planners.buffers().iter().all(|b| b.used_bytes == 0),
            "everything was given back"
        );
    }

    #[test]
    fn a_mesh_is_measured_in_the_elements_of_each_buffer() {
        let vertices = 1000;
        let sizes = PerPlanner::of(&MeshletMesh {
            vertex_positions: vec![0u32; 700].into(),
            vertex_normals: vec![0u32; vertices].into(),
            vertex_uvs: vec![Vec2::ZERO; vertices].into(),
            indices: vec![0u8; 300].into(),
            bvh: vec![BvhNode::default(); 2].into(),
            meshlets: vec![Meshlet::zeroed(); 3].into(),
            meshlet_cull_data: vec![MeshletCullData::zeroed(); 3].into(),
            aabb: MeshletAabb::default(),
            bvh_depth: 1,
        });
        assert_eq!(
            sizes,
            PerPlanner {
                vertex_positions: 700,
                vertex_attributes: 1000,
                indices: 75,
                bvh_nodes: 2,
                meshlets: 3,
            }
        );
        // The UVs, 8 bytes each, are the largest of the vertex attributes.
        let full = MeshPlanners::new(7996).allocate(&sizes).unwrap_err();
        assert_eq!((full.buffer, full.needed), ("meshlet_vertex_uvs", 8000));
        assert!(MeshPlanners::new(8000).allocate(&sizes).is_ok());
    }

    /// A mesh whose UVs take `8 * vertices` bytes, more than any other of its parts.
    fn mesh_of(vertices: usize) -> MeshletMesh {
        MeshletMesh {
            vertex_positions: vec![0u32; 64].into(),
            vertex_normals: vec![0u32; vertices].into(),
            vertex_uvs: vec![Vec2::ZERO; vertices].into(),
            indices: vec![0u8; 64].into(),
            bvh: vec![BvhNode::default()].into(),
            meshlets: vec![Meshlet::zeroed()].into(),
            meshlet_cull_data: vec![MeshletCullData::zeroed()].into(),
            aabb: MeshletAabb::default(),
            bvh_depth: 1,
        }
    }

    /// 80 MB of UVs, more than a device of 64 MiB gives.
    const TOO_LARGE: usize = 10_000_000;

    #[test]
    fn a_mesh_the_device_has_no_memory_for_waits_and_the_others_stay() {
        let (device, queue) = with_buffers_up_to(64 << 20);
        let mut assets = Assets::<MeshletMesh>::default();
        let mut manager = MeshletMeshManager::new(VULKAN, Default::default(), &device);
        let small = assets.add(mesh_of(1000)).id();
        manager.upload([small], &mut assets, &device, &queue);
        manager.write(&queue);
        let placed = manager.get(small).map(|mesh| mesh.0);
        assert!(placed.is_some(), "the small mesh fits");
        let before = manager.stats();

        let large = assets.add(mesh_of(TOO_LARGE)).id();
        manager.upload([large], &mut assets, &device, &queue);
        manager.write(&queue);
        assert!(manager.get(large).is_none());
        assert!(assets.get(large).is_some(), "the mesh stays an asset");
        assert_eq!(manager.get(small).map(|mesh| mesh.0), placed);
        assert_eq!(
            manager.stats(),
            MeshletBufferStats {
                refused_meshes: 1,
                ..before
            },
            "a failed growth keeps the buffers and what is planned in them"
        );

        // Room freed by another mesh is a reason to ask again.
        manager.remove(&small);
        assert_eq!(manager.stats().refused_meshes, 0, "to be asked again");
        manager.upload([large], &mut assets, &device, &queue);
        assert!(manager.get(large).is_none(), "the device still has no room");
        assert_eq!(manager.stats().refused_meshes, 1);
    }

    #[test]
    fn a_batch_keeps_every_mesh_the_device_has_memory_for() {
        let (device, queue) = with_buffers_up_to(64 << 20);
        let mut assets = Assets::<MeshletMesh>::default();
        let mut manager = MeshletMeshManager::new(VULKAN, Default::default(), &device);
        let meshes =
            [1000, TOO_LARGE, 2000, 3000].map(|vertices| assets.add(mesh_of(vertices)).id());
        manager.upload(meshes, &mut assets, &device, &queue);
        manager.write(&queue);
        assert_eq!(
            meshes.map(|id| manager.get(id).is_some()),
            [true, false, true, true]
        );
        assert_eq!(manager.stats().meshes, 3);
        assert_eq!(manager.stats().refused_meshes, 1);
    }
}
