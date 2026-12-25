//! What the culls ask the page pool for (geometry streaming P3, engine
//! `docs/superpowers/specs/2026-12-24-geometry-streaming-design.md`, section 3).
//!
//! A BVH cull that finds the parent error of a leaf visible wants the leaf's group, whether its page is
//! resident or not: it raises the leaf's slot (`node * 8 + child`) of the request array, behind the
//! capacity statistics, to the priority (`atomicMax`). After the frame's passes the array is copied into
//! one of three staging buffers and cleared; while all three are busy it is not cleared, so no request
//! is lost. A task turns the mapped slots into pages ([`MeshletPageRequests`]). The answer is one to
//! three frames old.

use alloc::{sync::Arc, vec::Vec};
use bevy_ecs::{
    resource::Resource,
    system::{Res, ResMut},
};
use bevy_platform::sync::Mutex;
use bevy_render::{
    render_resource::{Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, MapMode},
    renderer::{PendingCommandBuffers, RenderDevice, RenderQueue},
};
use bevy_tasks::ComputeTaskPool;
use core::sync::atomic::{AtomicU8, Ordering};
use tracing::{info, warn};

use super::{
    page_state::{MeshletPageId, MeshletPageRequests, MeshletPages, MESHLET_PAGE_PRIORITY_ONE},
    pages::NONE,
    random_pages::MeshletPageDebugState,
    resource_manager::ResourceManager,
};

/// The request arrays of a measured frame, one per [`RequestClass`]; otherwise all views share one.
pub(crate) const REQUEST_CLASSES: u32 = 3;
/// The largest priority word, far above anything a loader tells apart.
#[cfg(test)]
const MAX_PRIORITY: f32 = (1 << 24) as f32;
const STAGING_BUFFERS: usize = 3;

/// Which views a request comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RequestClass {
    /// A camera.
    Camera,
    /// The sun's virtual shadow map and directional cascades.
    Sun,
    /// The shadow views of point and spot lights.
    OtherShadows,
}

impl RequestClass {
    /// Shadows count half.
    pub fn priority_one(self) -> u32 {
        match self {
            Self::Camera => MESHLET_PAGE_PRIORITY_ONE,
            Self::Sun | Self::OtherShadows => MESHLET_PAGE_PRIORITY_ONE / 2,
        }
    }
}

/// The word a cull writes for a leaf whose parent error covers `error_pixels` against a threshold of
/// `threshold_pixels`. The same as `request_priority` in `bindings.wesl`.
#[cfg(test)]
pub(crate) fn request_priority(error_pixels: f32, threshold_pixels: f32, priority_one: u32) -> u32 {
    (error_pixels / threshold_pixels.max(1.0e-6) * priority_one as f32).clamp(1.0, MAX_PRIORITY)
        as u32
}

/// What the task needs to know of one uploaded mesh.
struct MeshSlots {
    mesh: u32,
    /// The mesh's first slot in a request array: 8 times its first BVH node.
    first_slot: u32,
    /// The page of each of the mesh's slots, [`NONE`] for the root block and what is no leaf.
    leaf_pages: Arc<[u32]>,
    /// Per page its bytes and parents, only while the wanted bytes are logged.
    sizes: Option<Arc<[(u32, Vec<u32>)]>>,
}

/// Where the slots of a request array belong, as of the frame that wrote it.
#[derive(Default)]
struct RequestSlots {
    /// In the order of the mesh ids.
    meshes: Vec<Arc<MeshSlots>>,
}

impl RequestSlots {
    /// Whether a mesh of these slots is not among `now`: its slots may be another mesh's since.
    fn lost_a_mesh(&self, now: &RequestSlots) -> bool {
        self.meshes.iter().any(|slots| {
            now.meshes
                .binary_search_by_key(&slots.mesh, |other| other.mesh)
                .is_err()
        })
    }

    /// The pages of a request array and their priorities, sorted by page: a page has the largest
    /// priority of its groups.
    fn pages(&self, requests: &[u32]) -> Vec<(MeshletPageId, u32)> {
        let mut pages = Vec::new();
        let mut priorities = Vec::new();
        for mesh in &self.meshes {
            let Some(slots) = requests.get(mesh.first_slot as usize..) else {
                continue;
            };
            priorities.clear();
            for (&priority, &page) in slots.iter().zip(mesh.leaf_pages.iter()) {
                if priority != 0 && page != NONE {
                    if priorities.len() <= page as usize {
                        priorities.resize(page as usize + 1, 0);
                    }
                    priorities[page as usize] = priority.max(priorities[page as usize]);
                }
            }
            pages.extend(
                priorities
                    .iter()
                    .enumerate()
                    .filter(|&(_, &priority)| priority != 0)
                    .map(|(page, &priority)| {
                        let id = MeshletPageId {
                            mesh: mesh.mesh,
                            page: page as u32,
                        };
                        (id, priority)
                    }),
            );
        }
        pages
    }

    /// The bytes of `pages`, and of `pages` together with all their parent pages: what has to be
    /// resident to draw them.
    fn wanted(&self, pages: &[(MeshletPageId, u32)]) -> WantedPages {
        let mut wanted = WantedPages::default();
        let mut marked = Vec::new();
        for mesh in &self.meshes {
            let Some(sizes) = &mesh.sizes else {
                continue;
            };
            let start = pages.partition_point(|(id, _)| id.mesh < mesh.mesh);
            let own = pages[start..]
                .iter()
                .take_while(|(id, _)| id.mesh == mesh.mesh);
            marked.clear();
            marked.resize(sizes.len(), false);
            for (id, _) in own {
                marked[id.page as usize] = true;
                wanted.pages += 1;
                wanted.bytes += u64::from(sizes[id.page as usize].0);
            }
            // Parents come before their children.
            for page in (0..sizes.len()).rev() {
                if !marked[page] {
                    continue;
                }
                wanted.closed_pages += 1;
                wanted.closed_bytes += u64::from(sizes[page].0);
                for &parent in &sizes[page].1 {
                    marked[parent as usize] = true;
                }
            }
        }
        wanted
    }
}

/// Two lists of pages, each sorted by page and naming none twice, as one: a page of both with its larger
/// priority. A frame with two readbacks runs this on a system's thread, so it walks the lists once.
fn merge(pages: AskedPages, other: AskedPages) -> AskedPages {
    // Most frames have one readback and most readbacks one array: nothing to merge.
    if pages.is_empty() {
        return other;
    }
    if other.is_empty() {
        return pages;
    }
    let mut merged = Vec::with_capacity(pages.len().max(other.len()));
    let mut pages = pages.into_iter().peekable();
    let mut other = other.into_iter().peekable();
    while let (Some(&(page, priority)), Some(&(next, larger))) = (pages.peek(), other.peek()) {
        if page <= next {
            pages.next();
        }
        if next <= page {
            other.next();
        }
        merged.push(match page.cmp(&next) {
            core::cmp::Ordering::Less => (page, priority),
            core::cmp::Ordering::Greater => (next, larger),
            core::cmp::Ordering::Equal => (page, priority.max(larger)),
        });
    }
    merged.extend(pages);
    merged.extend(other);
    merged
}

/// How much the views asked for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct WantedPages {
    pages: u32,
    bytes: u64,
    /// With all their parent pages.
    closed_pages: u32,
    closed_bytes: u64,
}

impl core::fmt::Display for WantedPages {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "{} pages {:.1} MB, with parents {} pages {:.1} MB",
            self.pages,
            self.bytes as f64 / 1.0e6,
            self.closed_pages,
            self.closed_bytes as f64 / 1.0e6
        )
    }
}

/// The pages asked for and their priorities, sorted by page.
type AskedPages = Vec<(MeshletPageId, u32)>;

/// One finished readback.
struct Readback {
    pages: AskedPages,
    /// The pages of each [`RequestClass`], while the wanted bytes are logged.
    classes: Option<[AskedPages; REQUEST_CLASSES as usize]>,
}

const IDLE: u8 = 0;
const COPIED: u8 = 1;
const MAPPING: u8 = 2;

/// One staging buffer of the ring.
#[derive(Default)]
struct Staging {
    buffer: Option<Buffer>,
    /// Back to [`IDLE`] once the task has read and unmapped the buffer.
    state: Arc<AtomicU8>,
    /// What was copied: `classes` arrays of `slots` words.
    slots: u32,
    classes: u32,
    meshes: Arc<RequestSlots>,
}

/// The CPU side of the request arrays.
#[derive(Resource, Default)]
pub(crate) struct MeshletRequestReadback {
    staging: [Staging; STAGING_BUFFERS],
    /// Of the meshes uploaded now.
    meshes: Arc<RequestSlots>,
    finished: Arc<Mutex<Vec<Readback>>>,
    /// While the wanted bytes are logged: the pages of each class since the last log, and the readbacks
    /// taken in since then.
    window: [AskedPages; REQUEST_CLASSES as usize],
    logged: u32,
    /// What [`Self::meshes`] was made of: the uploads and whether it holds the pages' sizes.
    signature: Option<((u32, usize), bool)>,
}

/// Takes in finished readbacks and sizes the request arrays for the meshes of this frame, before the
/// frame's bind groups are made.
pub(crate) fn prepare_meshlet_page_requests(
    mut readback: ResMut<MeshletRequestReadback>,
    mut requests: ResMut<MeshletPageRequests>,
    mut resource_manager: ResMut<ResourceManager>,
    pages: Res<MeshletPages>,
    debug: Res<MeshletPageDebugState>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let finished = core::mem::take(&mut *readback.finished.lock().unwrap());
    if !finished.is_empty() {
        let count = finished.len();
        let mut asked = Vec::new();
        for new in finished {
            asked = merge(asked, new.pages);
            if let Some(classes) = new.classes {
                for (window, pages) in readback.window.iter_mut().zip(classes) {
                    *window = merge(core::mem::take(window), pages);
                }
            }
        }
        requests.pages = asked;
        requests.readbacks += count as u64;
        readback.logged += count as u32;
        let every = debug.log_wanted_every();
        if every != 0 && readback.logged >= every {
            readback.logged = 0;
            log_wanted(&mut readback, &pages);
        }
    }

    let sizes = debug.log_wanted_every() != 0;
    // Asked every frame, so it must not walk the meshes.
    let signature = Some((pages.upload_signature(), sizes));
    let mut lost = false;
    if readback.signature != signature {
        readback.signature = signature;
        let known = &readback.meshes.meshes;
        let meshes = pages
            .request_leaves()
            .map(|(id, first_node, leaf_pages)| {
                let known = known
                    .binary_search_by_key(&id, |slots| slots.mesh)
                    .ok()
                    .map(|index| &known[index])
                    .filter(|slots| slots.sizes.is_some() == sizes);
                if let Some(slots) = known {
                    return slots.clone();
                }
                let sizes = sizes.then(|| {
                    let mesh = pages.mesh(id).unwrap();
                    (0..mesh.page_count())
                        .map(|page| (mesh.words(page) * 4, mesh.parents(page).to_vec()))
                        .collect()
                });
                Arc::new(MeshSlots {
                    mesh: id,
                    first_slot: first_node * 8,
                    leaf_pages: leaf_pages.into(),
                    sizes,
                })
            })
            .collect();
        let meshes = RequestSlots { meshes };
        lost = readback.meshes.lost_a_mesh(&meshes);
        readback.meshes = Arc::new(meshes);
    }

    let classes = if sizes { REQUEST_CLASSES } else { 1 };
    resource_manager.capacity.size_request_arrays(
        pages.node_count() * 8,
        classes,
        &render_device,
        &render_queue,
    );
    // Marks that waited for a free staging buffer would be read as those of the mesh that has their slots now.
    if lost {
        resource_manager
            .capacity
            .clear_request_arrays(&render_device, &render_queue);
    }
}

/// Logs what each kind of view asked for since the last log, which is what a loader that holds pages
/// that long would keep resident for them, and starts anew.
fn log_wanted(readback: &mut MeshletRequestReadback, pages: &MeshletPages) {
    let [camera, sun, other] = core::mem::take(&mut readback.window);
    let meshes = &readback.meshes;
    let all = merge(merge(camera.clone(), sun.clone()), other.clone());
    let pool = pages.pool();
    info!(
        "Meshlet page requests: camera {}; sun shadow {}; other shadows {}; all views {}; root blocks {:.1} MB; resident {} pages",
        meshes.wanted(&camera),
        meshes.wanted(&sun),
        meshes.wanted(&other),
        meshes.wanted(&all),
        pool.root_bytes as f64 / 1.0e6,
        pool.resident_pages,
    );
}

/// After this frame's passes: copies the request arrays into a free staging buffer and clears them. With
/// none free they are left to collect the next frame's requests too.
pub(crate) fn copy_meshlet_page_requests(
    resource_manager: Option<Res<ResourceManager>>,
    readback: Option<ResMut<MeshletRequestReadback>>,
    render_device: Res<RenderDevice>,
    mut pending: ResMut<PendingCommandBuffers>,
) {
    let (Some(resource_manager), Some(mut readback)) = (resource_manager, readback) else {
        return;
    };
    let (stats, offset, slots, classes) = resource_manager.capacity.request_arrays();
    if slots == 0 {
        return;
    }
    let size = u64::from(slots) * u64::from(classes) * 4;
    let meshes = readback.meshes.clone();
    let Some(staging) = readback
        .staging
        .iter_mut()
        .find(|staging| staging.state.load(Ordering::Acquire) == IDLE)
    else {
        return;
    };
    if staging
        .buffer
        .as_ref()
        .is_none_or(|buffer| buffer.size() < size)
    {
        staging.buffer = Some(render_device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_page_requests_readback"),
            size: size.next_power_of_two(),
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        }));
    }
    staging.slots = slots;
    staging.classes = classes;
    staging.meshes = meshes;
    staging.state.store(COPIED, Ordering::Release);
    let buffer = staging.buffer.as_ref().unwrap();
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("meshlet_page_requests_copy"),
    });
    encoder.copy_buffer_to_buffer(stats, offset, buffer, 0, size);
    encoder.clear_buffer(stats, offset, Some(size));
    pending.push_encoder(encoder, "meshlet_page_requests_copy");
}

/// After submission: maps what was copied. Once mapped, a task reads it.
pub(crate) fn map_meshlet_page_requests(readback: Option<Res<MeshletRequestReadback>>) {
    let Some(readback) = readback else {
        return;
    };
    for staging in &readback.staging {
        if staging
            .state
            .compare_exchange(COPIED, MAPPING, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            continue;
        }
        let buffer = staging.buffer.clone().unwrap();
        let (slots, classes) = (staging.slots as usize, staging.classes as usize);
        let size = (slots * classes) as u64 * 4;
        let meshes = staging.meshes.clone();
        let state = staging.state.clone();
        let finished = readback.finished.clone();
        let mapped = buffer.clone();
        buffer
            .slice(..size)
            .map_async(MapMode::Read, move |result| {
                if let Err(error) = result {
                    warn!("Failed to read back the meshlet page requests: {error}");
                    state.store(IDLE, Ordering::Release);
                    return;
                }
                ComputeTaskPool::get_or_init(Default::default)
                    .spawn(async move {
                        let result =
                            mapped.slice(..size).get_mapped_range().ok().map(|view| {
                                read(&meshes, bytemuck::cast_slice(&view), slots, classes)
                            });
                        mapped.unmap();
                        if let Some(result) = result {
                            finished.lock().unwrap().push(result);
                        }
                        state.store(IDLE, Ordering::Release);
                    })
                    .detach();
            });
    }
}

/// The task: the pages of `classes` request arrays of `slots` words each.
fn read(meshes: &RequestSlots, words: &[u32], slots: usize, classes: usize) -> Readback {
    if classes != REQUEST_CLASSES as usize {
        return Readback {
            pages: meshes.pages(&words[..slots]),
            classes: None,
        };
    }
    let classes: [AskedPages; REQUEST_CLASSES as usize] =
        core::array::from_fn(|class| meshes.pages(&words[class * slots..(class + 1) * slots]));
    let pages = classes
        .iter()
        .fold(Vec::new(), |pages, own| merge(pages, own.clone()));
    Readback {
        pages,
        classes: Some(classes),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(mesh: u32, page: u32) -> MeshletPageId {
        MeshletPageId { mesh, page }
    }

    fn mesh(id: u32, first_node: u32, leaf_pages: &[u32]) -> Arc<MeshSlots> {
        Arc::new(MeshSlots {
            mesh: id,
            first_slot: first_node * 8,
            leaf_pages: leaf_pages.into(),
            sizes: Some(
                [(10, Vec::new()), (20, alloc::vec![0]), (30, alloc::vec![1])]
                    .into_iter()
                    .collect(),
            ),
        })
    }

    #[test]
    fn the_priority_packs_monotonically() {
        let priority = |ratio: f32| request_priority(ratio * 1.5, 1.5, MESHLET_PAGE_PRIORITY_ONE);
        assert_eq!(priority(1.0), MESHLET_PAGE_PRIORITY_ONE);
        assert_eq!(priority(2.0), 2 * MESHLET_PAGE_PRIORITY_ONE);
        let mut last = 0;
        for step in 0..4000 {
            let now = priority(bevy_math::ops::powf(1.01, step as f32) * 0.5);
            assert!(now >= last, "{step}: {now} < {last}");
            last = now;
        }
        assert_eq!(priority(f32::MAX), MAX_PRIORITY as u32, "a root's error");
        assert_eq!(priority(f32::INFINITY), MAX_PRIORITY as u32);
        assert_eq!(priority(0.0), 1, "0 is no request");
        assert_eq!(
            request_priority(3.0, 1.0, RequestClass::Sun.priority_one()),
            3 * MESHLET_PAGE_PRIORITY_ONE / 2
        );
    }

    #[test]
    fn a_slot_belongs_to_the_page_of_its_group() {
        // Mesh 4 at node 2 (slots 16..), mesh 7 at node 0; slots of the root block and of inner nodes
        // have no page.
        let slots = RequestSlots {
            meshes: alloc::vec![
                mesh(4, 2, &[NONE, 1, 1, 0, NONE, 2, NONE, NONE]),
                mesh(7, 0, &[0, NONE, NONE, NONE, NONE, NONE, NONE, 1]),
            ],
        };
        let mut requests = alloc::vec![0; 24];
        requests[16] = 99; // mesh 4, the root block
        requests[17] = 5;
        requests[18] = 8;
        requests[19] = 3;
        requests[0] = 7;
        requests[7] = 6;
        requests[9] = 50; // nobody's slot
        let pages = slots.pages(&requests);
        assert_eq!(
            pages,
            [
                (page(4, 0), 3),
                (page(4, 1), 8),
                (page(7, 0), 7),
                (page(7, 1), 6),
            ]
        );
        assert_eq!(
            slots.pages(&requests[..4]),
            [(page(7, 0), 7)],
            "a short array"
        );
        let wanted = slots.wanted(&[(page(4, 2), 1), (page(7, 0), 1)]);
        assert_eq!((wanted.pages, wanted.bytes), (2, 40));
        assert_eq!(
            (wanted.closed_pages, wanted.closed_bytes),
            (4, 70),
            "with the parents of mesh 4's page 2"
        );
    }

    /// Marks of an unloaded mesh must not be read as those of the mesh that gets its slots.
    #[test]
    fn a_mesh_that_left_the_slots_is_noticed() {
        let slots = |ids: &[u32]| RequestSlots {
            meshes: ids.iter().map(|&id| mesh(id, 0, &[0])).collect(),
        };
        assert!(slots(&[1, 2]).lost_a_mesh(&slots(&[2])));
        assert!(slots(&[1]).lost_a_mesh(&slots(&[2])));
        assert!(!slots(&[1, 2]).lost_a_mesh(&slots(&[1, 2, 3])));
        assert!(!slots(&[]).lost_a_mesh(&slots(&[1])));
    }

    #[test]
    fn readbacks_merge_to_the_larger_priority() {
        let first = alloc::vec![(page(1, 0), 4), (page(1, 2), 9), (page(3, 0), 1)];
        let second = alloc::vec![(page(1, 0), 6), (page(1, 1), 2), (page(3, 0), 1)];
        assert_eq!(merge(Vec::new(), first.clone()), first);
        assert_eq!(merge(first.clone(), Vec::new()), first);
        // A list that goes on after the other has ended.
        assert_eq!(
            merge(alloc::vec![(page(0, 1), 3)], first.clone())[1..],
            first[..]
        );
        assert_eq!(
            merge(first, second),
            [
                (page(1, 0), 6),
                (page(1, 1), 2),
                (page(1, 2), 9),
                (page(3, 0), 1)
            ]
        );
    }

    #[test]
    fn a_readback_of_measured_arrays_keeps_the_classes_apart() {
        let slots = RequestSlots {
            meshes: alloc::vec![mesh(0, 0, &[0, 1, 2, NONE, NONE, NONE, NONE, NONE])],
        };
        let mut words = alloc::vec![0; 24];
        words[0] = 5; // camera: page 0
        words[8 + 2] = 2; // sun: page 2
        let readback = read(&slots, &words, 8, 3);
        assert_eq!(readback.pages, [(page(0, 0), 5), (page(0, 2), 2)]);
        let [camera, sun, other] = readback.classes.unwrap().map(|pages| slots.wanted(&pages));
        let all = slots.wanted(&readback.pages);
        assert_eq!((camera.pages, camera.closed_pages), (1, 1));
        assert_eq!((sun.pages, sun.closed_pages, sun.closed_bytes), (1, 3, 60));
        assert_eq!(other, WantedPages::default());
        assert_eq!((all.pages, all.closed_pages), (2, 3));
    }
}

/// A CPU mirror of the leaf test of `cull_bvh.wesl` and the cluster test of `cull_clusters.wesl`, run on
/// the tables as the GPU gets them: whatever closed set of pages is resident, every piece of the surface
/// is drawn exactly once.
#[cfg(all(test, feature = "meshlet_processor"))]
mod mirror {
    use super::*;
    use crate::meshlet::{
        asset::{BvhNode, MeshletBoundingSphere, MeshletCullData},
        page_pool::{PagePatches, Table, TableBases, CLOSED_LEAF},
        page_state::{MeshTables, MeshletPagePolicy},
        pages::{tests::terrain, PagedCluster},
        random_pages::{closed_set, MeshletRandomPages},
        test_device::with_buffers_up_to,
        MeshletMesh,
    };
    use bevy_asset::AssetId;
    use bevy_math::{ops, Vec3};
    use std::sync::LazyLock;

    static MESH: LazyLock<MeshletMesh> =
        LazyLock::new(|| MeshletMesh::from_flat(&terrain(220, 40.0)).unwrap());

    const BASES: TableBases = TableBases {
        bvh_node: 5,
        meshlet: 70,
    };

    struct Random(u64);

    impl Random {
        /// In `0..1`.
        fn next(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 40) as f32 / (1u64 << 24) as f32
        }

        fn between(&mut self, low: f32, high: f32) -> f32 {
            low + (high - low) * self.next()
        }
    }

    struct Camera {
        position: Vec3,
        /// `lod_error_pixels` of the frame.
        threshold: f32,
    }

    impl Camera {
        fn random(random: &mut Random) -> Self {
            let position = Vec3::new(
                random.between(-20.0, 60.0),
                random.between(0.5, 25.0),
                random.between(-20.0, 60.0),
            );
            // From 0.3 to about 80 pixels, so that the cut lies on all levels.
            let threshold = 0.3 * ops::exp2(random.between(0.0, 8.0));
            Self {
                position,
                threshold,
            }
        }

        /// `lod_error_pixels` in `cull_shared.wesl`, for a perspective view of 1440 rows with a vertical
        /// field of view of 47 degrees and the instance at the origin.
        fn pixels(&self, sphere: MeshletBoundingSphere, error: f32) -> f32 {
            let (near, projection, rows) = (0.1, 2.3, 1440.0);
            let distance = sphere.center.distance(self.position) - sphere.radius;
            error / distance.max(near) * projection * 0.5 * rows
        }
    }

    /// What a view does with the tables of the one mesh.
    struct View {
        /// How often each cluster of the mesh is drawn.
        drawn: Vec<u32>,
        /// The request array, by slot of the node table.
        requests: Vec<u32>,
    }

    fn cull(tables: &MeshTables, camera: &Camera) -> View {
        let bvh: Vec<BvhNode> = bytemuck::pod_collect_to_vec(&tables.bvh);
        let cull_data: Vec<MeshletCullData> = bytemuck::pod_collect_to_vec(&tables.cull_data);
        let mut view = View {
            drawn: alloc::vec![0; cull_data.len()],
            requests: alloc::vec![0; (BASES.bvh_node as usize + bvh.len()) * 8],
        };
        let mut nodes = alloc::vec![BASES.bvh_node];
        while let Some(node) = nodes.pop() {
            let bvh_node = &bvh[(node - BASES.bvh_node) as usize];
            for child in 0..8 {
                let count = bvh_node.child_counts[child];
                let aabb = bvh_node.aabbs[child];
                let parent_pixels = camera.pixels(bvh_node.lod_bounds[child], aabb.error);
                if count == 0 || parent_pixels < camera.threshold {
                    continue;
                }
                if count == u8::MAX {
                    nodes.push(aabb.child_offset);
                    continue;
                }
                view.requests[node as usize * 8 + child] =
                    request_priority(parent_pixels, camera.threshold, MESHLET_PAGE_PRIORITY_ONE);
                if aabb.child_offset & CLOSED_LEAF != 0 {
                    continue;
                }
                let first = (aabb.child_offset - BASES.meshlet) as usize;
                for cluster in first..first + count as usize {
                    let data = &cull_data[cluster];
                    if camera.pixels(data.lod_group_sphere, data.aabb.error) < camera.threshold {
                        view.drawn[cluster] += 1;
                    }
                }
            }
        }
        view
    }

    /// The fewest and the most clusters drawn on any way from the finest level up to the root, over all
    /// finest clusters: how often a piece of the surface is drawn.
    fn coverage(drawn: &[u32]) -> (u32, u32) {
        let paged = &MESH.paged;
        let mut unit_of = alloc::vec![NONE; paged.clusters.len()];
        for group in &paged.groups {
            let first = group.first_cluster as usize;
            unit_of[first..first + group.cluster_count as usize].fill(group.unit);
        }
        let units = 1 + unit_of.iter().copied().max().unwrap() as usize;
        let mut made_from = alloc::vec![Vec::new(); units];
        for (cluster, &source) in paged.sources.iter().enumerate() {
            if source != NONE {
                made_from[source as usize].push(cluster);
            }
        }
        fn ways(
            cluster: usize,
            drawn: &[u32],
            unit_of: &[u32],
            made_from: &[Vec<usize>],
            known: &mut [Option<(u32, u32)>],
        ) -> (u32, u32) {
            if let Some(known) = known[cluster] {
                return known;
            }
            let above = made_from[unit_of[cluster] as usize]
                .iter()
                .map(|&next| ways(next, drawn, unit_of, made_from, known))
                .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
                .unwrap_or_default();
            let result = (above.0 + drawn[cluster], above.1 + drawn[cluster]);
            known[cluster] = Some(result);
            result
        }
        let mut known = alloc::vec![None; paged.clusters.len()];
        (0..paged.clusters.len())
            .filter(|&cluster| paged.sources[cluster] == NONE)
            .map(|cluster| ways(cluster, drawn, &unit_of, &made_from, &mut known))
            .reduce(|a, b| (a.0.min(b.0), a.1.max(b.1)))
            .unwrap()
    }

    /// The pool of the renderer with the mesh uploaded and none of its pages resident.
    fn pool() -> (MeshletPages, u32) {
        let (device, _) = with_buffers_up_to(256 << 20);
        let mut pages = MeshletPages::new(256 << 20, &device);
        pages.set_policy(MeshletPagePolicy::Manual);
        pages.set_patch_ready(true);
        let id = pages
            .add(AssetId::default(), &MESH.paged, BASES, &device)
            .unwrap();
        (pages, id)
    }

    /// Makes `held` the resident pages, through the calls the loader uses.
    fn hold(pages: &mut MeshletPages, mesh: u32, held: &[bool]) {
        for page in (0..held.len()).rev() {
            let id = MeshletPageId {
                mesh,
                page: page as u32,
            };
            if !held[page] && pages.mesh(mesh).unwrap().is_resident(id.page) {
                pages.evict(id).unwrap();
            }
        }
        for page in (0..held.len()).filter(|&page| held[page]) {
            let id = MeshletPageId {
                mesh,
                page: page as u32,
            };
            let state = pages.mesh(mesh).unwrap();
            if !state.is_resident(id.page) {
                let words = state.memory(id.page).unwrap().into();
                pages.load(id, words).unwrap();
            }
        }
    }

    #[test]
    fn any_closed_page_set_draws_every_piece_of_the_surface_once() {
        let (mut pages, mesh) = pool();
        let count = pages.mesh(mesh).unwrap().page_count() as usize;
        assert!(count >= 4, "only {count} pages");
        hold(&mut pages, mesh, &alloc::vec![true; count]);
        let everything = pages.tables(mesh).unwrap();
        let mut random = Random(1);
        let mut coarser = 0;
        let mut levels = alloc::collections::BTreeSet::new();
        for set in 0..60 {
            let sets = MeshletRandomPages {
                seed: set,
                keep: [0.0, 0.5, 0.8, 0.95][set as usize % 4],
                frames: 0,
            };
            let state = pages.mesh(mesh).unwrap();
            let held = closed_set(
                sets,
                0,
                mesh,
                (0..count as u32).map(|page| state.parents(page)),
            );
            hold(&mut pages, mesh, &held);
            let tables = pages.tables(mesh).unwrap();
            for view in 0..8 {
                let camera = Camera::random(&mut random);
                let seen = cull(&tables, &camera);
                let loaded = cull(&everything, &camera);
                assert_eq!(coverage(&seen.drawn), (1, 1), "set {set}, view {view}");
                assert_eq!(coverage(&loaded.drawn), (1, 1), "all loaded, view {view}");
                assert!(
                    seen.requests == loaded.requests,
                    "set {set}, view {view}: what is asked for depends on what is resident"
                );
                coarser += u32::from(seen.drawn != loaded.drawn);
                levels.insert(seen.drawn.iter().filter(|&&n| n != 0).count());
            }
        }
        assert!(
            coarser > 50,
            "only {coarser} views drew coarser: the sets prove little"
        );
        assert!(levels.len() > 50, "only {} different cuts", levels.len());
    }

    #[test]
    fn a_page_set_that_is_not_closed_tears_the_surface() {
        let (mut pages, mesh) = pool();
        let count = pages.mesh(mesh).unwrap().page_count() as usize;
        hold(&mut pages, mesh, &alloc::vec![true; count]);
        let everything = pages.tables(mesh).unwrap();
        let patches = PagePatches::new(&MESH.paged);
        let words = |size: usize| size as u32 / 4;
        let mut random = Random(2);
        let mut torn = 0;
        for _ in 0..30 {
            let mut tables = MeshTables {
                bvh: everything.bvh.clone(),
                cull_data: everything.cull_data.clone(),
                records: everything.records.clone(),
            };
            // Each page by chance, whatever its parents.
            for page in 0..count as u32 {
                if random.next() < 0.5 {
                    for patch in patches.evict(page, BASES) {
                        let (table, first) = match patch.table {
                            Table::Bvh => (
                                &mut tables.bvh,
                                BASES.bvh_node * words(size_of::<BvhNode>()),
                            ),
                            Table::CullData => (
                                &mut tables.cull_data,
                                BASES.meshlet * words(size_of::<MeshletCullData>()),
                            ),
                            Table::Meshlets => (
                                &mut tables.records,
                                BASES.meshlet * words(size_of::<PagedCluster>()),
                            ),
                        };
                        table[(patch.word - first) as usize] = patch.value;
                    }
                }
            }
            for _ in 0..8 {
                let view = cull(&tables, &Camera::random(&mut random));
                torn += u32::from(coverage(&view.drawn) != (1, 1));
            }
        }
        assert!(torn > 20, "only {torn} torn views: the test proves nothing");
    }

    #[test]
    fn every_requested_slot_is_read_back_as_the_page_of_its_group() {
        let (pages, mesh) = pool();
        let slots = RequestSlots {
            meshes: pages
                .request_leaves()
                .map(|(mesh, first_node, leaf_pages)| {
                    Arc::new(MeshSlots {
                        mesh,
                        first_slot: first_node * 8,
                        leaf_pages: leaf_pages.into(),
                        sizes: None,
                    })
                })
                .collect(),
        };
        let paged = &MESH.paged;
        let camera = Camera {
            position: Vec3::new(20.0, 1.0, 20.0),
            threshold: 0.05,
        };
        let (mut pages, _) = pool();
        let view = cull(&pages.tables(mesh).unwrap(), &camera);
        // The page of each requested leaf, found by its first cluster.
        let mut expected = alloc::collections::BTreeMap::new();
        for (node, bvh_node) in paged.bvh.iter().enumerate() {
            for child in 0..8 {
                let priority = view.requests[(BASES.bvh_node as usize + node) * 8 + child];
                if priority == 0 {
                    continue;
                }
                let first = bvh_node.aabbs[child].child_offset;
                let group = paged
                    .groups
                    .iter()
                    .find(|g| g.first_cluster == first)
                    .unwrap();
                if group.page != NONE {
                    let id = MeshletPageId {
                        mesh,
                        page: group.page,
                    };
                    let held: &mut u32 = expected.entry(id).or_default();
                    *held = priority.max(*held);
                }
            }
        }
        assert_eq!(
            expected.len(),
            paged.pages.len(),
            "a near view at a small threshold wants every page"
        );
        assert_eq!(
            slots.pages(&view.requests),
            expected.into_iter().collect::<Vec<_>>()
        );
    }
}
