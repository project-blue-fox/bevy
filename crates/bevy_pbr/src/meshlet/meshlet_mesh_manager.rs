use super::{
    asset::{BvhNode, MeshletAabb, MeshletCullData},
    capacity::{MeshletBufferStats, MeshletBufferUse},
    page_pool::TableBases,
    page_state::{MeshletPages, NoRoot},
    pages::PagedCluster,
    pages::PAGE_BYTES,
    persistent_buffer::{BufferRefused, ElementPlanner, GrowableBuffer, PersistentGpuBuffer},
    MeshletMesh,
};
use alloc::sync::Arc;
use bevy_asset::{AssetId, Assets};
use bevy_ecs::{
    resource::Resource,
    system::{Commands, Res, ResMut},
};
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
use tracing::{error, info_span};

/// Manages uploading [`MeshletMesh`] asset data to the GPU: the tables of each mesh in buffers that grow
/// with them. The payload goes to the page pool ([`MeshletPages`]).
#[derive(Resource)]
pub struct MeshletMeshManager {
    pub bvh_nodes: PersistentGpuBuffer<Arc<[u32]>>,
    pub meshlets: PersistentGpuBuffer<Arc<[u32]>>,
    pub meshlet_cull_data: PersistentGpuBuffer<Arc<[u32]>>,
    planners: MeshPlanners,
    meshlet_mesh_slices: HashMap<AssetId<MeshletMesh>, UploadedMesh>,
    /// Meshes there was no room for. Their instances wait, and ask again every frame.
    refused: HashSet<AssetId<MeshletMesh>>,
    /// Meshes the device had no memory for. Asked for again once a mesh is unloaded: until then
    /// the answer would be the same, at the price of an allocation every frame.
    out_of_memory: HashSet<AssetId<MeshletMesh>>,
    uploaded_bounds: UploadedMeshletBounds,
}

struct UploadedMesh {
    ranges: MeshRanges,
    aabb: MeshletAabb,
    bvh_depth: u32,
    /// The number of this upload in [`MeshletPages`].
    pages: u32,
}

/// The fewest bytes a growth adds to a planner's buffer with the largest elements. Above eight times
/// this, a buffer grows by an eighth, so that little memory lies unused.
const GROWTH_STEP: u64 = 16 << 20;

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

/// Where each mesh's tables lie in the shared buffers. Buffers the shaders read with the same index are
/// planned together: cluster records with their cull data.
#[derive(Clone)]
struct MeshPlanners {
    bvh_nodes: PlannedBuffers,
    meshlets: PlannedBuffers,
}

/// The sizes or places of a mesh, in elements of each planner.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PerPlanner<T> {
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
        debug_assert_eq!(mesh.paged.clusters.len(), mesh.paged.cull_data.len());
        Self {
            bvh_nodes: mesh.paged.bvh.len() as u64,
            meshlets: mesh.paged.clusters.len() as u64,
        }
    }
}

impl MeshPlanners {
    /// `max_bytes` is what the device allows for one buffer.
    fn new(max_bytes: BufferAddress) -> Self {
        // All offsets are `u32`, and a leaf's offset keeps its top bit for "not resident".
        let addressable = u64::from(u32::MAX >> 1);
        Self {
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
        self.bvh_nodes.check(sizes.bvh_nodes)?;
        self.meshlets.check(sizes.meshlets)?;
        Ok(PerPlanner {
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
            bvh_nodes: self.bvh_nodes.planner.capacity(),
            meshlets: self.meshlets.planner.capacity(),
        }
    }

    fn free(&mut self, ranges: MeshRanges) {
        self.bvh_nodes.planner.free(ranges.bvh_nodes);
        self.meshlets.planner.free(ranges.meshlets);
    }

    fn buffers(&self) -> [MeshletBufferUse; 2] {
        [&self.bvh_nodes, &self.meshlets].map(|buffers| MeshletBufferUse {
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
        self.0.lock().unwrap().insert(asset_id, mesh.paged.aabb);
        Some(mesh)
    }

    /// The box of a mesh, uploaded or not, or `None` while it is loading.
    pub(crate) fn get(
        &self,
        asset_id: AssetId<MeshletMesh>,
        assets: &Assets<MeshletMesh>,
    ) -> Option<MeshletAabb> {
        match assets.get(asset_id) {
            Some(mesh) => Some(mesh.paged.aabb),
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
    commands.insert_resource(MeshletPages::new(max_bytes, &render_device));
}

impl MeshletMeshManager {
    /// `max_bytes` is what the device allows for one buffer.
    pub(super) fn new(
        max_bytes: BufferAddress,
        uploaded_bounds: UploadedMeshletBounds,
        render_device: &RenderDevice,
    ) -> Self {
        Self {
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
    /// of them, takes their root blocks and as many pages as there is room for into the pool and
    /// queues their tables. A mesh without room, in a buffer at its limit, in the pool or in the
    /// device's memory, is reported once and stays an asset.
    pub fn upload(
        &mut self,
        meshes: impl IntoIterator<Item = AssetId<MeshletMesh>>,
        assets: &mut Assets<MeshletMesh>,
        pages: &mut MeshletPages,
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
        let _span = info_span!("upload_meshlet_meshes", meshes = new.len()).entered();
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

        // All root blocks of the batch first, then the pages: a mesh is drawn with its root block
        // alone, but not without it.
        let mut added = Vec::new();
        for (asset_id, placement) in new.into_iter().zip(placements) {
            match placement {
                Placement::Placed(ranges) => {
                    let mesh = assets.get(asset_id).unwrap();
                    let bases = TableBases {
                        bvh_node: ranges.bvh_nodes.start as u32,
                        meshlet: ranges.meshlets.start as u32,
                    };
                    let upload = match pages.add(asset_id, &mesh.paged, bases, render_device) {
                        Ok(upload) => upload,
                        Err(no_root) => {
                            self.planners.free(ranges);
                            if let NoRoot::Full {
                                pool_bytes,
                                root_bytes,
                            } = no_root
                                && self.refused.insert(asset_id)
                            {
                                error!(
                                    "Meshlet mesh {asset_id} is not drawn: its root block of {} bytes does not fit the page pool of {pool_bytes} bytes, of which the root blocks of other meshes take {root_bytes}. It is uploaded once other meshlet meshes are unloaded.",
                                    mesh.paged.root.len() * 4
                                );
                            }
                            continue;
                        }
                    };
                    self.refused.remove(&asset_id);
                    let mesh = self.uploaded_bounds.take_mesh(asset_id, assets).unwrap();
                    self.meshlet_mesh_slices.insert(
                        asset_id,
                        UploadedMesh {
                            ranges,
                            aabb: mesh.paged.aabb,
                            bvh_depth: mesh.paged.bvh_depth,
                            pages: upload,
                        },
                    );
                    added.push(asset_id);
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
        pages.fill();
        for asset_id in added {
            self.queue_tables(asset_id, pages);
        }
    }

    /// The index of the root BVH node, the box and the depth of the BVH of an uploaded mesh, or
    /// `None` while the shared buffers have no room for it.
    pub fn get(&self, asset_id: AssetId<MeshletMesh>) -> Option<(u32, MeshletAabb, u32)> {
        let mesh = self.meshlet_mesh_slices.get(&asset_id)?;
        Some((
            mesh.ranges.bvh_nodes.start as u32,
            mesh.aabb,
            mesh.bvh_depth,
        ))
    }

    /// Grows the buffers to the planned sizes, in elements: all of those that have to, or none.
    fn grow(
        &mut self,
        capacities: &PerPlanner<u64>,
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
    ) -> Result<(), BufferRefused> {
        let PerPlanner {
            bvh_nodes,
            meshlets,
        } = *capacities;
        let buffers: [(&mut dyn GrowableBuffer, u64); 3] = [
            (&mut self.bvh_nodes, bvh_nodes * size_of::<BvhNode>() as u64),
            (
                &mut self.meshlets,
                meshlets * size_of::<PagedCluster>() as u64,
            ),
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

    fn queue_tables(&mut self, asset_id: AssetId<MeshletMesh>, pages: &mut MeshletPages) {
        let mesh = &self.meshlet_mesh_slices[&asset_id];
        let tables = pages
            .tables(mesh.pages)
            .expect("the pages of a mesh just added are in memory");
        let (bvh_start, meshlet_start) = (mesh.ranges.bvh_nodes.start, mesh.ranges.meshlets.start);
        self.bvh_nodes.queue_write(
            tables.bvh.into(),
            (),
            bvh_start * size_of::<BvhNode>() as u64,
        );
        self.meshlets.queue_write(
            tables.records.into(),
            (),
            meshlet_start * size_of::<PagedCluster>() as u64,
        );
        self.meshlet_cull_data.queue_write(
            tables.cull_data.into(),
            (),
            meshlet_start * size_of::<MeshletCullData>() as u64,
        );
    }

    pub fn remove(&mut self, asset_id: &AssetId<MeshletMesh>, pages: &mut MeshletPages) {
        self.uploaded_bounds.0.lock().unwrap().remove(asset_id);
        self.refused.remove(asset_id);
        self.out_of_memory.remove(asset_id);
        if let Some(mesh) = self.meshlet_mesh_slices.remove(asset_id) {
            pages.remove(mesh.pages);
            self.planners.free(mesh.ranges);
            self.out_of_memory.clear();
        }
    }

    /// Writes what [`Self::upload`] queued.
    pub(super) fn write(&mut self, render_queue: &RenderQueue) {
        for written in [
            self.bvh_nodes.perform_writes(render_queue),
            self.meshlets.perform_writes(render_queue),
            self.meshlet_cull_data.perform_writes(render_queue),
        ] {
            if let Err(refused) = written {
                error!("Meshlet data is missing: {refused}");
            }
        }
    }

    pub(crate) fn stats(&self, pages: &MeshletPages) -> MeshletBufferStats {
        let pool = pages.pool();
        let [bvh_nodes, cull_data] = self.planners.buffers();
        let pool_use = MeshletBufferUse {
            name: "meshlet_pool",
            used_bytes: pool.root_bytes + u64::from(pool.used_slots) * PAGE_BYTES as u64,
            limit_bytes: if pool.bytes > 0 {
                pool.bytes
            } else {
                pages.limit_bytes()
            },
        };
        MeshletBufferStats {
            meshes: self.meshlet_mesh_slices.len() as u32,
            refused_meshes: (self.refused.len() + self.out_of_memory.len()) as u32,
            resident_pages: pool.resident_pages,
            waiting_pages: pool.waiting_pages,
            buffers: [pool_use, bvh_nodes, cull_data],
            allocated_bytes: pool.bytes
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
) {
    meshlet_mesh_manager.write(&render_queue);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meshlet::test_device::with_buffers_up_to;

    /// The binding limit of wgpu on Vulkan.
    const VULKAN: u64 = 2147483644;

    /// The tables of a mesh with the shares measured on baked high-poly models.
    fn mesh(source_triangles: u64) -> PerPlanner<u64> {
        PerPlanner {
            bvh_nodes: source_triangles / 3700 + 1,
            meshlets: source_triangles / 62 + 1,
        }
    }

    #[test]
    fn the_tables_fill_up_to_their_limit_and_a_refused_mesh_takes_no_room() {
        let mut planners = MeshPlanners::new(1 << 20);
        let mut live = Vec::new();
        let full = loop {
            match planners.allocate(&mesh(150_000)) {
                Ok(ranges) => live.push(ranges),
                Err(full) => break full,
            }
        };
        assert_eq!(full.buffer, "meshlet_cull_data");
        assert!(full.used <= full.limit && full.used + full.needed > full.limit);
        let text = full.to_string();
        for number in [full.needed, full.used, full.limit] {
            assert!(text.contains(&number.to_string()), "{text}");
        }
        let used = planners.bvh_nodes.planner.used();
        assert!(planners.allocate(&mesh(150_000)).is_err());
        assert_eq!(
            planners.bvh_nodes.planner.used(),
            used,
            "the nodes fit, but the mesh did not"
        );
        let freed = live.swap_remove(2);
        planners.free(freed.clone());
        assert_eq!(planners.allocate(&mesh(150_000)), Ok(freed));
    }

    #[test]
    fn no_buffer_is_planned_past_the_limit_while_meshes_come_and_go() {
        let limit = 64 << 20;
        let mut planners = MeshPlanners::new(limit);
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
            let meshlets = planners.meshlets.planner.capacity();
            assert!(meshlets * size_of::<MeshletCullData>() as u64 <= limit);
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

    #[cfg(feature = "meshlet_processor")]
    mod uploads {
        use super::*;
        use crate::meshlet::{
            page_state::{MeshletPageError, MeshletPageId, MeshletPagePolicy},
            pages::tests::terrain,
        };
        use alloc::{collections::BTreeSet, sync::Arc as SharedArc};
        use std::sync::LazyLock;

        /// A root block of 512 KiB and several pages.
        static LARGE: LazyLock<MeshletMesh> =
            LazyLock::new(|| MeshletMesh::from_flat(&terrain(220, 40.0)).unwrap());
        static SMALL: LazyLock<MeshletMesh> =
            LazyLock::new(|| MeshletMesh::from_flat(&terrain(32, 6.0)).unwrap());

        struct Fixture {
            device: RenderDevice,
            queue: RenderQueue,
            assets: Assets<MeshletMesh>,
            manager: MeshletMeshManager,
            pages: MeshletPages,
        }

        /// A renderer on a device that gives no buffer above `buffer_mib`, with a pool of `pool`
        /// bytes.
        fn fixture(buffer_mib: u64, pool: u64) -> Fixture {
            let (device, queue) = with_buffers_up_to(buffer_mib << 20);
            let manager = MeshletMeshManager::new(VULKAN, Default::default(), &device);
            let mut pages = MeshletPages::new(buffer_mib << 20, &device);
            pages.set_budget(pool);
            Fixture {
                device,
                queue,
                assets: Assets::default(),
                manager,
                pages,
            }
        }

        impl Fixture {
            fn add(&mut self, mesh: &MeshletMesh) -> AssetId<MeshletMesh> {
                self.assets.add(mesh.clone()).id()
            }

            fn upload(&mut self, meshes: &[AssetId<MeshletMesh>]) {
                self.manager.upload(
                    meshes.iter().copied(),
                    &mut self.assets,
                    &mut self.pages,
                    &self.device,
                    &self.queue,
                );
                self.manager.write(&self.queue);
                self.pages.write(&self.queue);
            }

            fn stats(&self) -> MeshletBufferStats {
                self.manager.stats(&self.pages)
            }
        }

        fn page_count(mesh: &MeshletMesh) -> u32 {
            mesh.paged.pages.len() as u32
        }

        #[test]
        fn a_mesh_that_fits_is_resident_as_a_whole() {
            let mut f = fixture(256, 64 << 20);
            let large = f.add(&LARGE);
            f.upload(&[large]);
            assert!(f.manager.get(large).is_some());
            assert!(f.assets.get(large).is_none(), "the mesh left the assets");
            let stats = f.stats();
            assert_eq!(
                (stats.meshes, stats.resident_pages, stats.waiting_pages),
                (1, page_count(&LARGE), 0)
            );
            assert_eq!(stats.buffers[0].name, "meshlet_pool");
            assert_eq!(stats.buffers[0].limit_bytes, 64 << 20);
            let mesh = f.pages.meshes().next().unwrap();
            assert_eq!(mesh.asset(), large);
            assert!(mesh.memory(0).is_none(), "loaded whole, its bytes are gone");
            assert!(
                !f.pages.has_patches(),
                "its tables were written as they are"
            );
        }

        #[test]
        fn a_mesh_without_its_pages_takes_them_from_who_reads_the_file() {
            let file = LARGE.to_file_bytes().unwrap();
            let offset = crate::meshlet::meshlet_mesh_pages_offset(&file).unwrap() as usize;
            let mesh = MeshletMesh::from_file_start(&file[..offset]).unwrap();
            let mut f = fixture(256, 64 << 20);
            f.pages.set_policy(MeshletPagePolicy::Manual);
            let id = f.add(&mesh);
            f.upload(&[id]);
            let paged = f.pages.meshes().next().unwrap();
            assert!(paged.memory(0).is_none());
            let page = MeshletPageId {
                mesh: paged.id(),
                page: 0,
            };
            let start = offset + 4 * paged.first_word(0) as usize;
            let words: Vec<u32> =
                bytemuck::pod_collect_to_vec(&file[start..start + 4 * paged.words(0) as usize]);
            assert_eq!(
                f.pages.load_from_memory(page),
                Err(MeshletPageError::NotInMemory)
            );
            // Its tables are on the GPU: a change waits for the patch pass, which this has not.
            assert_eq!(
                f.pages.load(page, words.into()),
                Err(MeshletPageError::NotReady)
            );
        }

        #[test]
        fn a_pool_too_small_takes_coarse_pages_first_and_refuses_nothing() {
            // Room for the root block and two pages.
            let mut f = fixture(256, 1 << 20);
            let meshes = [f.add(&LARGE), f.add(&SMALL)];
            f.upload(&meshes);
            assert!(meshes.iter().all(|&mesh| f.manager.get(mesh).is_some()));
            let stats = f.stats();
            assert_eq!(stats.refused_meshes, 0);
            assert!(stats.resident_pages > 0 && stats.waiting_pages > 0);
            assert_eq!(
                stats.resident_pages + stats.waiting_pages,
                page_count(&LARGE)
            );
            let mesh = f.pages.meshes().next().unwrap();
            let resident: Vec<_> = (0..mesh.page_count())
                .map(|page| mesh.is_resident(page))
                .collect();
            assert!(
                resident.windows(2).all(|pair| pair[0] >= pair[1]),
                "the coarse pages at the front: {resident:?}"
            );
            assert!(mesh.memory(mesh.page_count() - 1).is_some());
        }

        #[test]
        fn the_warning_about_a_full_pool_keeps_up_with_the_waiting_pages() {
            let mut f = fixture(256, 16 << 20);
            for _ in 0..24 {
                let mesh = f.add(&LARGE);
                f.upload(&[mesh]);
                let waiting = f.stats().waiting_pages;
                let reported = f.pages.reported_waiting();
                assert!(
                    waiting < 2 * reported.max(1),
                    "{waiting} pages wait, the last warning counted {reported}"
                );
            }
            assert!(f.stats().waiting_pages > 0, "they do not all fit");
        }

        #[test]
        fn a_removed_mesh_gives_its_pages_to_those_that_wait() {
            let mut f = fixture(256, 4 << 20);
            let first = f.add(&LARGE);
            f.upload(&[first]);
            assert_eq!(f.stats().waiting_pages, 0, "one fits");
            let one = f.stats();
            let meshes: Vec<_> = (0..4).map(|_| f.add(&LARGE)).collect();
            f.upload(&meshes);
            assert!(f.stats().waiting_pages > 0, "five do not");
            let waiting = f.stats().waiting_pages;

            // Without the patch pass nothing that is on the GPU may change.
            f.manager.remove(&first, &mut f.pages);
            f.pages.fill();
            assert_eq!(f.stats().waiting_pages, waiting);
            assert!(!f.pages.has_patches());

            f.pages.set_patch_ready(true);
            f.pages.fill();
            assert!(f.stats().waiting_pages < waiting);
            assert!(f.pages.has_patches());
            f.pages.write(&f.queue);

            for mesh in meshes {
                f.manager.remove(&mesh, &mut f.pages);
            }
            let empty = f.stats();
            assert_eq!(
                (empty.resident_pages, empty.waiting_pages, empty.meshes),
                (0, 0, 0)
            );
            assert_eq!(empty.buffers[0].used_bytes, 0);
            assert!(!f.pages.has_patches(), "no patch for a mesh that is gone");
            assert!(one.buffers[0].used_bytes > 0);
        }

        #[test]
        fn a_mesh_whose_root_block_has_no_room_waits_and_the_others_stay() {
            let mut f = fixture(256, 768 << 10);
            let meshes = [f.add(&LARGE), f.add(&LARGE)];
            f.upload(&meshes);
            assert!(f.manager.get(meshes[0]).is_some());
            assert!(f.manager.get(meshes[1]).is_none());
            assert!(f.assets.get(meshes[1]).is_some(), "the mesh stays an asset");
            assert_eq!(f.stats().refused_meshes, 1);
            let used = f.stats().buffers;

            f.upload(&meshes[1..]);
            assert_eq!(f.stats().buffers, used, "asking again takes no room");

            f.manager.remove(&meshes[0], &mut f.pages);
            f.upload(&meshes[1..]);
            assert!(f.manager.get(meshes[1]).is_some());
            assert_eq!(f.stats().refused_meshes, 0);
        }

        /// The resident pages as (mesh, page).
        fn resident(pages: &MeshletPages) -> BTreeSet<(u32, u32)> {
            pages
                .meshes()
                .flat_map(|mesh| {
                    (0..mesh.page_count())
                        .filter(move |&page| mesh.is_resident(page))
                        .map(move |page| (mesh.id(), page))
                })
                .collect()
        }

        /// Loads every page there is room for, parents first, and notes it as a planner would.
        fn load_all(pages: &mut MeshletPages, view: &mut BTreeSet<(u32, u32)>) {
            let meshes: Vec<_> = pages
                .meshes()
                .map(|mesh| (mesh.id(), mesh.page_count()))
                .collect();
            for (mesh, count) in meshes {
                for page in 0..count {
                    if pages.load_from_memory(MeshletPageId { mesh, page }).is_ok() {
                        view.insert((mesh, page));
                    }
                }
            }
        }

        /// A pool of 4 MiB under the manual policy: two root blocks of [`LARGE`] fit the reserve.
        fn streaming_fixture() -> Fixture {
            let mut f = fixture(256, 4 << 20);
            f.pages.set_policy(MeshletPagePolicy::Manual);
            f.pages.set_patch_ready(true);
            f
        }

        #[test]
        fn a_root_block_past_the_reserve_takes_pages_out_and_the_mesh_is_drawn() {
            let mut f = streaming_fixture();
            let mut view = BTreeSet::new();
            let mut left = 0;
            for _ in 0..6 {
                let mesh = f.add(&LARGE);
                f.upload(&[mesh]);
                assert!(f.manager.get(mesh).is_some(), "drawn");
                for page in f.pages.take_displaced() {
                    assert!(view.remove(&(page.mesh, page.page)), "{page:?}");
                    left += 1;
                }
                load_all(&mut f.pages, &mut view);
                f.pages.assert_sound();
                assert_eq!(view, resident(&f.pages), "the planner's view");
            }
            assert_eq!(f.stats().refused_meshes, 0);
            assert!(left > 0, "the roots passed the reserve");
        }

        #[test]
        fn a_mesh_is_refused_only_when_the_root_blocks_alone_pass_the_pool() {
            let mut f = streaming_fixture();
            let mut view = BTreeSet::new();
            let root = LARGE.paged.root.len() as u64 * 4;
            let refused = (0..16).find_map(|_| {
                let mesh = f.add(&LARGE);
                f.upload(&[mesh]);
                for page in f.pages.take_displaced() {
                    view.remove(&(page.mesh, page.page));
                }
                load_all(&mut f.pages, &mut view);
                f.pages.assert_sound();
                f.manager.get(mesh).is_none().then_some(mesh)
            });
            assert!(refused.is_some(), "sixteen do not fit");
            assert!(f.pages.pool().root_bytes + root > 4 << 20);
            assert_eq!(f.stats().refused_meshes, 1);
            assert_eq!(view, resident(&f.pages));
        }

        #[test]
        fn until_the_tables_can_be_patched_a_root_block_waits_for_its_room() {
            let mut f = streaming_fixture();
            let mut view = BTreeSet::new();
            let first = [f.add(&LARGE), f.add(&LARGE)];
            f.upload(&first);
            load_all(&mut f.pages, &mut view);

            f.pages.set_patch_ready(false);
            let third = f.add(&LARGE);
            f.upload(&[third]);
            assert!(f.manager.get(third).is_none());
            assert_eq!(f.stats().refused_meshes, 0, "it only waits");
            assert_eq!(view, resident(&f.pages));
            assert!(f.pages.take_displaced().is_empty());

            f.pages.set_patch_ready(true);
            f.upload(&[third]);
            assert!(f.manager.get(third).is_some());
            assert!(!f.pages.take_displaced().is_empty());
            f.pages.assert_sound();
        }

        #[test]
        fn under_the_everything_policy_pages_that_gave_way_wait_again() {
            let mut f = fixture(256, 4 << 20);
            f.pages.set_patch_ready(true);
            let first = [f.add(&LARGE), f.add(&LARGE)];
            f.upload(&first);
            let third = f.add(&LARGE);
            f.upload(&[third]);
            assert!(f.manager.get(third).is_some());
            f.pages.assert_sound();
            let stats = f.stats();
            assert_eq!(
                stats.resident_pages + stats.waiting_pages,
                3 * page_count(&LARGE)
            );
        }

        #[test]
        fn under_the_manual_policy_no_page_waits() {
            let mut f = streaming_fixture();
            let large = f.add(&LARGE);
            f.upload(&[large]);
            assert_eq!(f.stats().waiting_pages, 0);
            f.pages.set_policy(MeshletPagePolicy::Everything);
            assert_eq!(f.stats().waiting_pages, page_count(&LARGE));
            f.pages.set_policy(MeshletPagePolicy::Manual);
            assert_eq!(f.stats().waiting_pages, 0);
        }

        #[test]
        fn a_mesh_without_its_pages_keeps_nothing_in_memory_after_its_upload() {
            let mut f = streaming_fixture();
            let mut paged = (*LARGE.paged).clone();
            paged.without_pages = true;
            paged.page_words = Default::default();
            let left_in_file = f.assets.add(MeshletMesh {
                paged: SharedArc::new(paged),
            });
            let large = f.add(&LARGE);
            f.upload(&[left_in_file.id(), large]);
            let held: Vec<_> = f
                .pages
                .meshes()
                .map(|mesh| (mesh.asset() == large, f.pages.holds_memory(mesh.id())))
                .collect();
            assert_eq!(held, [(false, false), (true, true)]);
        }

        #[test]
        fn a_refused_pool_is_made_at_half_the_size() {
            // The device gives 160 MiB at most, less than the pool is told it may have.
            let mut f = fixture(160, 0);
            f.pages = MeshletPages::new(VULKAN, &f.device);
            f.pages.set_budget(1 << 30);
            let small = f.add(&SMALL);
            f.upload(&[small]);
            assert!(f.manager.get(small).is_some());
            assert_eq!(f.stats().buffers[0].limit_bytes, 128 << 20);
        }

        #[test]
        fn without_a_pool_no_mesh_is_drawn() {
            let mut f = fixture(1, 64 << 20);
            f.pages = MeshletPages::new(VULKAN, &f.device);
            let small = f.add(&SMALL);
            f.upload(&[small]);
            assert!(f.manager.get(small).is_none());
            assert_eq!(f.stats().refused_meshes, 1);
        }

        #[test]
        fn a_page_is_resident_only_while_its_parents_are() {
            let mut f = fixture(256, 64 << 20);
            f.pages.set_policy(MeshletPagePolicy::Manual);
            f.pages.set_patch_ready(true);
            let large = f.add(&LARGE);
            f.upload(&[large]);
            assert_eq!(f.stats().resident_pages, 0, "nothing on its own");

            let mesh = f.pages.meshes().next().unwrap();
            let child = (0..mesh.page_count())
                .find(|&page| !mesh.parents(page).is_empty())
                .expect("a page under another");
            let parent = mesh.parents(child)[0];
            let words: Vec<SharedArc<[u32]>> = (0..mesh.page_count())
                .map(|page| mesh.memory(page).unwrap().into())
                .collect();
            let id = |page| MeshletPageId {
                mesh: mesh.id(),
                page,
            };
            let (child_id, parent_id) = (id(child), id(parent));
            let unknown = MeshletPageId { mesh: 7, page: 0 };
            let pages = &mut f.pages;
            assert_eq!(
                pages.load(child_id, words[child as usize].clone()),
                Err(MeshletPageError::ParentMissing(parent))
            );
            assert_eq!(
                pages.load(unknown, words[0].clone()),
                Err(MeshletPageError::UnknownPage)
            );
            assert!(matches!(
                pages.load(parent_id, [0].into()),
                Err(MeshletPageError::WrongLength { got: 1, .. })
            ));
            // In the order of the file every parent comes first.
            for page in 0..=child {
                let id = MeshletPageId {
                    mesh: child_id.mesh,
                    page,
                };
                pages.load(id, words[page as usize].clone()).unwrap();
            }
            assert_eq!(
                pages.load(child_id, words[child as usize].clone()),
                Err(MeshletPageError::AlreadyResident)
            );
            assert_eq!(pages.evict(parent_id), Err(MeshletPageError::ChildResident));
            for page in (0..=child).rev() {
                let id = MeshletPageId {
                    mesh: child_id.mesh,
                    page,
                };
                pages.evict(id).unwrap();
            }
            assert_eq!(pages.evict(parent_id), Err(MeshletPageError::NotResident));
            assert_eq!(pages.pool().used_slots, 0);
        }

        #[test]
        fn a_leaf_names_its_page() {
            let mut f = fixture(256, 64 << 20);
            let meshes = [f.add(&SMALL), f.add(&LARGE)];
            f.upload(&meshes);
            let large = f.pages.meshes().nth(1).unwrap().id();
            let first = f.manager.get(meshes[1]).unwrap().0;
            assert_eq!(
                f.pages.node_count(),
                first + LARGE.paged.bvh.len() as u32,
                "one past the last node"
            );
            let mut named = BTreeSet::new();
            for node in first..f.pages.node_count() {
                for child in 0..8 {
                    if let Some(page) = f.pages.page_of_leaf(node, child) {
                        assert_eq!(page.mesh, large);
                        named.insert(page.page);
                    }
                }
            }
            assert_eq!(named.len() as u32, page_count(&LARGE));
        }

        #[test]
        fn a_mesh_the_device_has_no_memory_for_waits_and_the_others_stay() {
            // The pool fits the device, the tables of the large mesh do not.
            let mut f = fixture(64, 512 << 10);
            f.pages.set_policy(MeshletPagePolicy::Manual);
            let small = f.add(&SMALL);
            f.upload(&[small]);
            let placed = f.manager.get(small).map(|mesh| mesh.0);
            assert!(placed.is_some(), "the small mesh fits");
            let before = f.stats();

            let large = f.add(&huge_tables());
            f.upload(&[large]);
            assert!(f.manager.get(large).is_none());
            assert!(f.assets.get(large).is_some(), "the mesh stays an asset");
            assert_eq!(f.manager.get(small).map(|mesh| mesh.0), placed);
            assert_eq!(
                f.stats(),
                MeshletBufferStats {
                    refused_meshes: 1,
                    ..before
                },
                "a failed growth keeps the buffers and what is planned in them"
            );

            // Room freed by another mesh is a reason to ask again.
            f.manager.remove(&small, &mut f.pages);
            assert_eq!(f.stats().refused_meshes, 0, "to be asked again");
            f.upload(&[large]);
            assert!(
                f.manager.get(large).is_none(),
                "the device still has no room"
            );
            assert_eq!(f.stats().refused_meshes, 1);
        }

        /// The small mesh with 180 000 BVH nodes more in its tables: more than 64 MiB of them.
        fn huge_tables() -> MeshletMesh {
            let mut mesh = SMALL.clone();
            let paged = SharedArc::make_mut(&mut mesh.paged);
            let node = paged.bvh[0];
            paged.bvh.extend((0..180_000).map(|_| node));
            mesh
        }
    }
}
