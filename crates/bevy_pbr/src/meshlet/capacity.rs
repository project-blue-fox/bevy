//! Capacity statistics of the meshlet culling queues.
//!
//! The culling shaders append to queues at indices taken from atomic counters. Every such write
//! checks its slot against the queue's capacity (`queue_write_fits` in `bindings.wesl`): a write
//! that does not fit is skipped and counted instead of landing in whatever buffer follows the queue
//! (Bevy's shaders run without bounds checks). The shaders also record how many slots of each queue
//! were needed. The numbers are read back one or more frames late and published as
//! [`MeshletCapacity`] through [`MeshletCapacityReport`], which the main world can read.

use alloc::sync::Arc;
use bevy_ecs::{
    resource::Resource,
    system::{Res, ResMut},
};
use bevy_platform::sync::Mutex;
use bevy_reflect::Reflect;
use bevy_render::{
    render_resource::{Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode},
    renderer::{PendingCommandBuffers, RenderDevice, RenderQueue},
};
use core::sync::atomic::{AtomicU8, Ordering};
use tracing::warn;

use super::{
    assembly_manager::{AssemblyManager, COUNTERS_SIZE},
    requests::{RequestClass, REQUEST_CLASSES},
    resource_manager::ResourceManager,
    MeshletLodError,
};

/// Number of statistics the shaders write (see the `CAPACITY_*` constants in `bindings.wesl`).
const STATS: usize = 11;
/// The slot of the frame's [`MeshletLodError::pixels`](super::MeshletLodError), written by the CPU.
const STAT_LOD_ERROR: usize = 10;
const STATS_SIZE: u64 = (STATS * size_of::<u32>()) as u64;
/// The expansion's counters (`State` in `expand_assemblies.wesl`), read back behind the statistics.
const ASSEMBLY_COUNTERS: usize = COUNTERS_SIZE as usize / size_of::<u32>();
const READBACK_SIZE: u64 = STATS_SIZE + COUNTERS_SIZE;

/// How much of each meshlet culling queue the busiest view of a frame needed, against its capacity.
///
/// The queues that hold clusters have [`MeshletPlugin::cluster_buffer_slots`](super::MeshletPlugin)
/// slots each and are filled from both ends; a sum over that capacity means the two ends met (the
/// raster list refuses the excess instead). When
/// [`Self::refused_writes`] is not zero, some clusters or instances were not drawn that frame: raise
/// `cluster_buffer_slots`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Reflect)]
pub struct MeshletCapacity {
    /// Slots of each cluster queue (`MeshletPlugin::cluster_buffer_slots`).
    pub cluster_slots: u32,
    /// Slots of the second-pass instance candidate queue (one per instance in the scene).
    pub instance_candidate_slots: u32,
    /// Instances queued for the second culling pass.
    pub instance_candidates: u32,
    /// BVH nodes queued at once, both ends of the queue together.
    pub bvh_nodes: u32,
    /// Clusters queued for culling, early and late together.
    pub cluster_candidates: u32,
    /// Clusters that asked for a rasterization slot, software and hardware together (past
    /// [`Self::cluster_slots`], the excess was refused).
    pub raster_clusters: u32,
    /// Slots of the queue the masked clusters wait in for their raster bin (0 while no instance
    /// has a masked material).
    pub masked_slots: u32,
    /// Masked clusters queued for their raster bins at once (one culling pass of one view).
    pub masked_clusters: u32,
    /// Masked clusters drawn by their bins' software rasters in the frame (all passes and views
    /// summed; not a queue, the rest are in the hardware rasters).
    pub masked_software_clusters: u32,
    /// Queue writes skipped because they did not fit.
    pub refused_writes: u32,
    /// [`MeshletLodError::pixels`](super::MeshletLodError) of the frame the numbers are from.
    pub lod_error_pixels: f32,
    /// Instances of the parts of assemblies ([`MeshletAssembly3d`](super::MeshletAssembly3d)) the GPU
    /// wrote.
    pub gpu_instances: u32,
    /// How many of them it may write (see
    /// [`MeshletGpuInstanceBudget`](super::MeshletGpuInstanceBudget)); 0 while the scene has none.
    pub gpu_instance_slots: u32,
    /// Assemblies drawn with their near parts.
    pub assemblies_near: u32,
    /// Assemblies drawn with their far representation, those demoted included.
    pub assemblies_far: u32,
    /// Assemblies that should have been drawn near, but did not fit the budget.
    pub assemblies_demoted: u32,
    /// Counts up with every frame read back, so a reader can tell new numbers from old ones.
    pub readback: u64,
}

impl MeshletCapacity {
    fn from_stats(
        stats: &[u32; STATS],
        assemblies: [u32; ASSEMBLY_COUNTERS],
        gpu_instance_slots: u32,
        cluster_slots: u32,
        instance_candidate_slots: u32,
        masked_slots: u32,
    ) -> Self {
        Self {
            cluster_slots,
            instance_candidate_slots,
            masked_slots,
            masked_clusters: stats[8],
            masked_software_clusters: stats[9],
            instance_candidates: stats[1],
            bvh_nodes: stats[2].saturating_add(stats[3]),
            cluster_candidates: stats[4].saturating_add(stats[5]),
            raster_clusters: stats[6],
            refused_writes: stats[0],
            lod_error_pixels: f32::from_bits(stats[STAT_LOD_ERROR]),
            gpu_instances: assemblies[0],
            gpu_instance_slots,
            assemblies_near: assemblies[1],
            assemblies_far: assemblies[2],
            assemblies_demoted: assemblies[3],
            readback: 0,
        }
    }

    /// Whether a queue ran out of slots, or both ends of a cluster queue met.
    pub fn exceeded(&self) -> bool {
        self.refused_writes > 0
            || self.instance_candidates > self.instance_candidate_slots
            || self.masked_clusters > self.masked_slots
            || [
                self.bvh_nodes,
                self.cluster_candidates,
                self.raster_clusters,
            ]
            .iter()
            .any(|&n| n > self.cluster_slots)
    }
}

/// The meshlet instance slots and what their upload cost in one frame (CPU side, no readback).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
pub struct MeshletInstanceStats {
    /// Instance slots up to the highest one in use (the GPU's instance count).
    pub slots: u32,
    /// Slots in use.
    pub live: u32,
    /// Bytes of instance data uploaded in the frame: the per-instance buffers (only slots that
    /// changed) and the per-view visibility bits (only when an instance's visibility changed).
    /// 0 on a frame in which no instance changed.
    pub uploaded_bytes: u64,
}

/// How full a buffer is that holds data of all loaded meshlet meshes, see [`MeshletBufferStats`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
pub struct MeshletBufferUse {
    /// The buffer's label.
    pub name: &'static str,
    /// Bytes in use.
    pub used_bytes: u64,
    /// The most it can hold: what the device can bind at once, or what the shaders' offsets reach.
    pub limit_bytes: u64,
}

/// How full the buffers are that hold the data of all loaded meshlet meshes (CPU side, no readback).
///
/// A mesh that does not fit is not drawn until others are unloaded. A full page pool alone does not do
/// that: the mesh is drawn coarser.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
pub struct MeshletBufferStats {
    /// Meshes in the buffers.
    pub meshes: u32,
    /// Meshes that wait because there is no room for them: their instances are not drawn.
    pub refused_meshes: u32,
    /// GPU memory of all these buffers, the room they grew ahead included.
    pub allocated_bytes: u64,
    /// Pages of positions, normals, UVs and indices in the pool.
    pub resident_pages: u32,
    /// Pages the pool has no room for: their meshes are drawn coarser.
    pub waiting_pages: u32,
    /// The page pool, the BVH nodes and the cull data. The cluster records always hold two thirds of
    /// the cull data, with the same limit in elements.
    pub buffers: [MeshletBufferUse; 3],
}

impl MeshletBufferStats {
    /// The buffer closest to its limit.
    pub fn fullest(&self) -> MeshletBufferUse {
        let share =
            |buffer: &MeshletBufferUse| buffer.used_bytes as f64 / buffer.limit_bytes.max(1) as f64;
        self.buffers
            .into_iter()
            .max_by(|a, b| share(a).total_cmp(&share(b)))
            .unwrap_or_default()
    }
}

/// The last [`MeshletCapacity`] read back from the GPU, shared between the main and the render world
/// (`None` until the first readback), and the last frame's [`MeshletInstanceStats`] and
/// [`MeshletBufferStats`].
/// `MeshletPlugin` inserts it into both.
#[derive(Resource, Clone, Default)]
pub struct MeshletCapacityReport {
    capacity: Arc<Mutex<Option<MeshletCapacity>>>,
    instances: Arc<Mutex<MeshletInstanceStats>>,
    buffers: Arc<Mutex<MeshletBufferStats>>,
}

impl MeshletCapacityReport {
    /// The numbers of the last frame read back.
    pub fn get(&self) -> Option<MeshletCapacity> {
        *self.capacity.lock().unwrap()
    }

    fn set(&self, mut capacity: MeshletCapacity) {
        let mut published = self.capacity.lock().unwrap();
        capacity.readback = published.map_or(0, |p| p.readback) + 1;
        *published = Some(capacity);
    }

    /// The instance slots and uploads of the last finished frame.
    pub fn instances(&self) -> MeshletInstanceStats {
        *self.instances.lock().unwrap()
    }

    pub(crate) fn set_instances(&self, stats: MeshletInstanceStats) {
        *self.instances.lock().unwrap() = stats;
    }

    /// How full the mesh buffers were in the last finished frame.
    pub fn buffers(&self) -> MeshletBufferStats {
        *self.buffers.lock().unwrap()
    }

    pub(crate) fn set_buffers(&self, stats: MeshletBufferStats) {
        *self.buffers.lock().unwrap() = stats;
    }
}

const IDLE: u8 = 0;
const COPIED: u8 = 1;
const MAPPING: u8 = 2;
const MAPPED: u8 = 3;

/// The statistics buffer the culling shaders write, and its readback. The page requests of the BVH culls
/// follow the statistics in the same buffer (`requests.rs`).
pub(crate) struct CapacityStats {
    pub(crate) stats: Buffer,
    readback: Buffer,
    state: Arc<AtomicU8>,
    /// Slots of each request array of this frame.
    request_slots: u32,
    /// Request arrays of this frame.
    request_classes: u32,
}

/// The request arrays grow in steps from this many slots.
const MIN_REQUEST_WORDS: u64 = 1 << 16;

fn stats_buffer(render_device: &RenderDevice, size: u64) -> Buffer {
    render_device.create_buffer(&BufferDescriptor {
        label: Some("meshlet_capacity_stats"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

impl CapacityStats {
    pub(crate) fn new(render_device: &RenderDevice) -> Self {
        Self {
            stats: stats_buffer(render_device, STATS_SIZE),
            request_slots: 0,
            request_classes: 1,
            readback: render_device.create_buffer(&BufferDescriptor {
                label: Some("meshlet_capacity_stats_readback"),
                size: READBACK_SIZE,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            state: Arc::new(AtomicU8::new(IDLE)),
        }
    }

    /// Makes room for `classes` request arrays of `slots` words behind the statistics. Call it before
    /// the frame's bind groups are made: growing replaces the buffer.
    pub(crate) fn size_request_arrays(
        &mut self,
        slots: u32,
        classes: u32,
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
    ) {
        let words = u64::from(slots) * u64::from(classes);
        // Arrays of several classes move when the slots change: what they hold is dropped with them.
        let moved = classes > 1 && (slots, classes) != (self.request_slots, self.request_classes);
        if STATS_SIZE + words * 4 > self.stats.size() || moved {
            let words = words.max(MIN_REQUEST_WORDS).next_power_of_two();
            let old = core::mem::replace(
                &mut self.stats,
                stats_buffer(render_device, STATS_SIZE + words * 4),
            );
            // Requests not copied out yet stay where they are: a cached shadow page asks only once.
            let kept = old.size().min(self.stats.size()) - STATS_SIZE;
            if !moved && kept > 0 {
                let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
                    label: Some("meshlet_page_requests_grow"),
                });
                encoder.copy_buffer_to_buffer(&old, STATS_SIZE, &self.stats, STATS_SIZE, kept);
                render_queue.submit([encoder.finish()]);
            }
        }
        self.request_slots = slots;
        self.request_classes = classes;
    }

    /// Forgets the requests that were not copied out.
    pub(crate) fn clear_request_arrays(
        &self,
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
    ) {
        if self.stats.size() == STATS_SIZE {
            return;
        }
        let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("meshlet_page_requests_clear"),
        });
        encoder.clear_buffer(&self.stats, STATS_SIZE, None);
        render_queue.submit([encoder.finish()]);
    }

    /// The buffer, the byte the request arrays begin at, the slots of each and their number.
    pub(crate) fn request_arrays(&self) -> (&Buffer, u64, u32, u32) {
        (
            &self.stats,
            STATS_SIZE,
            self.request_slots,
            self.request_classes,
        )
    }

    /// What a BVH cull of a view of `class` gets as immediates: the word of the buffer its request
    /// array begins at, and the priority of a leaf at exactly the threshold.
    pub(crate) fn request_immediates(&self, class: RequestClass) -> [u32; 2] {
        let array = if self.request_classes == REQUEST_CLASSES {
            class as u32
        } else {
            0
        };
        [
            STATS as u32 + array * self.request_slots,
            class.priority_one(),
        ]
    }
}

/// Publishes a finished readback and, for this frame's culling passes, zeroes the statistics and
/// notes the LOD threshold they run with, so the numbers come back together with it.
pub(crate) fn prepare_meshlet_capacity_stats(
    mut resource_manager: ResMut<ResourceManager>,
    report: Res<MeshletCapacityReport>,
    render_queue: Res<RenderQueue>,
    lod_error: Res<MeshletLodError>,
    assembly_manager: Res<AssemblyManager>,
) {
    let cluster_slots = resource_manager.cull_queue_rightmost_slot() + 1;
    let instance_candidate_slots = resource_manager.second_pass_candidate_slots();
    let masked_slots = resource_manager.masked_staging_slots();
    let capacity = &mut resource_manager.capacity;
    if capacity.state.load(Ordering::Acquire) == MAPPED {
        let stats: Option<([u32; STATS], [u32; ASSEMBLY_COUNTERS])> = capacity
            .readback
            .slice(..)
            .get_mapped_range()
            .ok()
            .map(|view| {
                (
                    bytemuck::pod_read_unaligned(&view[..STATS_SIZE as usize]),
                    bytemuck::pod_read_unaligned(
                        &view[STATS_SIZE as usize..READBACK_SIZE as usize],
                    ),
                )
            });
        capacity.readback.unmap();
        capacity.state.store(IDLE, Ordering::Release);
        if let Some((stats, assemblies)) = stats {
            report.set(MeshletCapacity::from_stats(
                &stats,
                assemblies,
                assembly_manager.instance_limit(),
                cluster_slots,
                instance_candidate_slots,
                masked_slots,
            ));
        }
    }
    let mut zeroed = [0_u32; STATS];
    zeroed[STAT_LOD_ERROR] = lod_error.pixels.to_bits();
    render_queue.write_buffer(&capacity.stats, 0, bytemuck::cast_slice(&zeroed));
}

/// After this frame's passes: copies the statistics to the readback buffer, unless it is still busy.
pub(crate) fn copy_meshlet_capacity_stats(
    resource_manager: Option<Res<ResourceManager>>,
    assembly_manager: Res<AssemblyManager>,
    render_device: Res<RenderDevice>,
    mut pending: ResMut<PendingCommandBuffers>,
) {
    let Some(resource_manager) = resource_manager else {
        return;
    };
    let capacity = &resource_manager.capacity;
    if capacity
        .state
        .compare_exchange(IDLE, COPIED, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("meshlet_capacity_stats_copy"),
    });
    encoder.copy_buffer_to_buffer(&capacity.stats, 0, &capacity.readback, 0, STATS_SIZE);
    match assembly_manager.counters() {
        Some(counters) => encoder.copy_buffer_to_buffer(
            counters,
            0,
            &capacity.readback,
            STATS_SIZE,
            COUNTERS_SIZE,
        ),
        None => encoder.clear_buffer(&capacity.readback, STATS_SIZE, Some(COUNTERS_SIZE)),
    }
    pending.push_encoder(encoder, "meshlet_capacity_stats_copy");
}

/// After submission: maps the copied statistics; `prepare_meshlet_capacity_stats` reads them once mapped.
pub(crate) fn map_meshlet_capacity_stats(resource_manager: Option<Res<ResourceManager>>) {
    let Some(resource_manager) = resource_manager else {
        return;
    };
    let capacity = &resource_manager.capacity;
    if capacity
        .state
        .compare_exchange(COPIED, MAPPING, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return;
    }
    let state = capacity.state.clone();
    capacity
        .readback
        .slice(..)
        .map_async(MapMode::Read, move |result| match result {
            Ok(()) => state.store(MAPPED, Ordering::Release),
            Err(error) => {
                warn!("Failed to read back the meshlet capacity statistics: {error}");
                state.store(IDLE, Ordering::Release);
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_ends_of_a_queue_add_up() {
        let stats = [0, 10, 300, 200, 700, 400, 110, 0, 0, 0, 0];
        let numbers = MeshletCapacity::from_stats(&stats, [0; 4], 0, 1024, 64, 0);
        assert_eq!(numbers.bvh_nodes, 500);
        assert_eq!(numbers.cluster_candidates, 1100);
        assert_eq!(numbers.raster_clusters, 110, "one count over both ends");
        assert!(numbers.exceeded(), "the cluster cull queue's ends met");
        let fine = MeshletCapacity::from_stats(
            &[0, 10, 1, 1, 1, 1, 1, 1, 0, 0, 0],
            [0; 4],
            0,
            1024,
            64,
            0,
        );
        assert!(!fine.exceeded());
        let refused =
            MeshletCapacity::from_stats(&[3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], [0; 4], 0, 1024, 64, 0);
        assert!(refused.exceeded());
    }

    #[test]
    fn masked_clusters_count_against_their_own_queue() {
        let stats = [0, 0, 1, 1, 1, 1, 1, 1, 300, 0, 0];
        let fits = MeshletCapacity::from_stats(&stats, [0; 4], 0, 1024, 64, 512);
        assert_eq!(fits.masked_clusters, 300);
        assert!(!fits.exceeded());
        let over = MeshletCapacity::from_stats(&stats, [0; 4], 0, 1024, 64, 256);
        assert!(over.exceeded(), "more masked clusters than staging slots");
        let software = MeshletCapacity::from_stats(
            &[0, 0, 1, 1, 1, 1, 1, 1, 300, 5000, 0],
            [0; 4],
            0,
            1024,
            64,
            512,
        );
        assert_eq!(software.masked_software_clusters, 5000);
        assert!(!software.exceeded(), "a frame's sum, not a queue");
    }

    #[test]
    fn the_threshold_of_the_frame_comes_back_with_its_numbers() {
        let mut stats = [0; STATS];
        stats[STAT_LOD_ERROR] = 2.5_f32.to_bits();
        let numbers = MeshletCapacity::from_stats(&stats, [0; 4], 0, 1024, 64, 0);
        assert_eq!(numbers.lod_error_pixels, 2.5);
    }

    #[test]
    fn the_assembly_counters_are_published() {
        let numbers = MeshletCapacity::from_stats(&[0; STATS], [340, 3, 20, 5], 512, 1024, 64, 0);
        assert_eq!(
            (numbers.gpu_instances, numbers.gpu_instance_slots),
            (340, 512)
        );
        assert_eq!(
            (
                numbers.assemblies_near,
                numbers.assemblies_far,
                numbers.assemblies_demoted
            ),
            (3, 20, 5)
        );
        assert!(
            !numbers.exceeded(),
            "demoted assemblies are drawn, only coarser"
        );
    }

    #[test]
    fn every_published_readback_counts_up() {
        let report = MeshletCapacityReport::default();
        report.set(MeshletCapacity::default());
        assert_eq!(report.get().unwrap().readback, 1);
        report.set(MeshletCapacity::default());
        assert_eq!(report.get().unwrap().readback, 2);
    }
}

#[cfg(test)]
mod request_tests {
    use super::*;
    use crate::meshlet::test_device::with_buffers_up_to;
    use alloc::vec::Vec;
    use bevy_render::render_resource::PollType;

    fn read(
        device: &RenderDevice,
        queue: &RenderQueue,
        buffer: &Buffer,
        offset: u64,
        words: u64,
    ) -> Vec<u32> {
        let copy = device.create_buffer(&BufferDescriptor {
            label: None,
            size: words * 4,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, offset, &copy, 0, words * 4);
        queue.submit([encoder.finish()]);
        copy.slice(..).map_async(MapMode::Read, Result::unwrap);
        device.poll(PollType::wait_indefinitely()).unwrap();
        bytemuck::cast_slice(&copy.slice(..).get_mapped_range().unwrap()).to_vec()
    }

    /// A cached shadow page asks once: a request not copied yet has to survive the growth.
    #[test]
    fn growing_the_request_array_keeps_what_was_asked_for() {
        let (device, queue) = with_buffers_up_to(1 << 26);
        let mut capacity = CapacityStats::new(&device);
        capacity.size_request_arrays(100, 1, &device, &queue);
        let (buffer, offset, ..) = capacity.request_arrays();
        queue.write_buffer(buffer, offset + 7 * 4, bytemuck::cast_slice(&[9_u32]));
        queue.submit([]);
        capacity.size_request_arrays(MIN_REQUEST_WORDS as u32 + 1, 1, &device, &queue);
        let (buffer, offset, ..) = capacity.request_arrays();
        assert_eq!(read(&device, &queue, buffer, offset, 10)[7], 9);
    }
}
