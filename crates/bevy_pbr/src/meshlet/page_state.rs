//! What lies in the page pool: the one buffer the payload of all meshlet meshes is in, which pages of
//! which mesh are resident, and what the BVH, cull data and cluster record tables have to say about
//! it. The design of geometry streaming and the interface of this module are in engine
//! `docs/superpowers/specs/2026-12-24-geometry-streaming-design.md`.
//!
//! The resident pages of a mesh are always *closed*: a page is only resident while all its parent
//! pages are. [`MeshletPages::load`] and [`MeshletPages::evict`] refuse anything else, so no caller can
//! open a hole in the surface.

use alloc::{collections::BTreeMap, collections::BTreeSet, sync::Arc, vec, vec::Vec};
use bevy_asset::AssetId;
use bevy_ecs::{resource::Resource, schedule::SystemSet};
use bevy_render::{
    render_resource::{Buffer, BufferDescriptor, BufferUsages},
    renderer::{RenderDevice, RenderQueue},
};
use core::{cmp::Reverse, num::NonZero, ops::Range};
use thiserror::Error;
use tracing::{error, warn};

use super::{
    asset::{BvhNode, MeshletCullData},
    page_pool::{
        pool_sizes, PagePatches, PagePool, Patch, Table, TableBases, MAX_POOL_BYTES, MIN_POOL_BYTES,
    },
    pages::{PagedCluster, PagedMeshletMesh, NONE},
    MeshletMesh,
};

/// Words of a BVH node, the cull data of a cluster and a cluster record.
const BVH_NODE_WORDS: u32 = (size_of::<BvhNode>() / 4) as u32;
const CULL_WORDS: u32 = (size_of::<MeshletCullData>() / 4) as u32;
const RECORD_WORDS: u32 = (size_of::<PagedCluster>() / 4) as u32;

/// The priority of a page wanted at exactly the LOD threshold, see [`MeshletPageRequests`].
pub const MESHLET_PAGE_PRIORITY_ONE: u32 = 1 << 10;

/// One page of one uploaded mesh. `mesh` numbers the uploads and is never used twice, so a page read for
/// a mesh that has been unloaded meanwhile is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct MeshletPageId {
    pub mesh: u32,
    pub page: u32,
}

/// Who decides which pages are resident.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MeshletPagePolicy {
    /// Every page is loaded, coarse ones first, while there is room.
    #[default]
    Everything,
    /// Only [`MeshletPages::load`] and [`MeshletPages::evict`].
    Manual,
}

/// Why a page was not loaded or evicted. Nothing has changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Error)]
pub enum MeshletPageError {
    #[error("there is no such page, or its mesh has been unloaded")]
    UnknownPage,
    #[error("the page has {expected} words, not {got}")]
    WrongLength { expected: u32, got: u32 },
    #[error("the page is resident already")]
    AlreadyResident,
    #[error("the page is not resident")]
    NotResident,
    #[error("parent page {0} is not resident")]
    ParentMissing(u32),
    #[error("a resident page needs this one as its parent")]
    ChildResident,
    #[error("the page pool is full")]
    PoolFull,
    #[error("the pass that patches the tables is not compiled yet")]
    NotReady,
    #[error("the pages of the mesh were left in its file")]
    NotInMemory,
}

/// The size of the page pool in bytes, in the main world. Read once, when the pool is made, which is
/// when the first meshlet mesh is uploaded. The default is the largest pool there is.
#[derive(Resource, Clone, Copy, Debug)]
pub struct MeshletPageBudget(pub u64);

impl Default for MeshletPageBudget {
    fn default() -> Self {
        Self(MAX_POOL_BYTES)
    }
}

/// What the culls asked for, the latest readback (`requests.rs`).
#[derive(Resource, Default)]
pub struct MeshletPageRequests {
    /// Counts up with every readback, so that a reader knows a new one.
    pub readbacks: u64,
    /// The pages asked for and their priorities: the projected error over the threshold in units of
    /// [`MESHLET_PAGE_PRIORITY_ONE`].
    pub pages: Vec<(MeshletPageId, u32)>,
}

/// The order of the systems of the `Render` schedule that deal with pages.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum MeshletPageSystems {
    /// The requests of the culls are read back.
    Requests,
    /// The pages to load and evict are decided: [`MeshletPages::load`] and [`MeshletPages::evict`].
    Plan,
    /// The bytes of the loaded pages are written and the tables patched.
    Flush,
}

/// How full the page pool is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshletPoolUse {
    /// The size of the pool, 0 before the first mesh.
    pub bytes: u64,
    /// Bytes of root blocks.
    pub root_bytes: u64,
    /// Slots of one page each that hold one.
    pub used_slots: u32,
    /// Slots that pages can still take.
    pub free_slots: u32,
    pub resident_pages: u32,
    /// Pages that wait for room under [`MeshletPagePolicy::Everything`].
    pub waiting_pages: u32,
}

/// Bytes to write into the pool.
pub(crate) enum PageWords {
    Root(Arc<PagedMeshletMesh>),
    Page(Arc<PagedMeshletMesh>, u32),
    Given(Arc<[u32]>),
}

impl PageWords {
    pub fn words(&self) -> &[u32] {
        match self {
            Self::Root(mesh) => &mesh.root,
            Self::Page(mesh, page) => page_words(mesh, *page),
            Self::Given(words) => words,
        }
    }
}

fn page_words(mesh: &PagedMeshletMesh, page: u32) -> &[u32] {
    let page = &mesh.pages[page as usize];
    &mesh.page_words[page.first_word as usize..][..page.words as usize]
}

struct PageState {
    words: u32,
    first_word: u32,
    checksum: u32,
    parents: Range<u32>,
    /// Coarse pages load first: the largest parent error among the page and those before it.
    order: Reverse<u32>,
    /// The first word of the page's slot in the pool.
    slot: Option<u32>,
    /// Resident pages that need this one.
    children: u32,
}

struct Uploaded {
    asset: AssetId<MeshletMesh>,
    bases: TableBases,
    nodes: u32,
    clusters: u32,
    /// Where the root block lies in the pool, in words.
    root: Range<u32>,
    pages: Vec<PageState>,
    parents: Vec<u32>,
    patches: PagePatches,
    /// The tables and the payload, until every page is loaded under [`MeshletPagePolicy::Everything`].
    memory: Option<Arc<PagedMeshletMesh>>,
    /// Whether the tables have been written. From then on a change of residency goes through patches.
    on_gpu: bool,
}

enum Pool {
    NotYet,
    Ready {
        buffer: Buffer,
        plan: PagePool,
    },
    /// The device gave no pool: no meshlet mesh is drawn.
    Off,
}

/// The tables of a mesh as they go to the GPU when it is uploaded.
pub(crate) struct MeshTables {
    pub bvh: Vec<u32>,
    pub cull_data: Vec<u32>,
    pub records: Vec<u32>,
}

/// Why a mesh got no room for its root block.
#[derive(Clone, Copy, Debug)]
pub(crate) enum NoRoot {
    /// The root blocks alone would pass the pool, or there is no pool (both 0).
    Full { pool_bytes: u64, root_bytes: u64 },
    /// Pages have to leave for it, and the tables cannot be patched yet: ask again.
    NotYet,
}

/// The pages of all uploaded meshlet meshes, in the render world.
#[derive(Resource)]
pub struct MeshletPages {
    /// The largest binding the device takes.
    max_bytes: u64,
    budget: u64,
    pool: Pool,
    /// Bound while there is no pool.
    placeholder: Buffer,
    policy: MeshletPagePolicy,
    meshes: BTreeMap<u32, Uploaded>,
    /// The first BVH node of each mesh, to find the mesh of a node.
    nodes: BTreeMap<u32, u32>,
    next_mesh: u32,
    /// Pages to load under [`MeshletPagePolicy::Everything`], in the order to load them.
    waiting: BTreeSet<(Reverse<u32>, u32, u32)>,
    resident_pages: u32,
    /// Pages landed since the start: a reader knows from a new number that there is finer geometry.
    landed: u64,
    /// Pages that left for a root block under [`MeshletPagePolicy::Manual`], until
    /// [`MeshletPages::take_displaced`] fetches them.
    displaced: Vec<MeshletPageId>,
    /// Words to write into the pool, by their first word.
    writes: Vec<(u32, PageWords)>,
    /// Words to patch into the tables on the GPU, by table and word.
    patches: [BTreeMap<u32, u32>; 3],
    /// Whether the patch pass can run.
    patch_ready: bool,
    /// The waiting pages as the last warning about a full pool counted them, zero while none waits.
    reported_waiting: usize,
}

impl MeshletPages {
    pub(crate) fn new(max_bytes: u64, render_device: &RenderDevice) -> Self {
        Self {
            max_bytes: max_bytes.min(MAX_POOL_BYTES),
            budget: MAX_POOL_BYTES,
            pool: Pool::NotYet,
            placeholder: render_device.create_buffer(&pool_descriptor(16)),
            policy: MeshletPagePolicy::default(),
            meshes: BTreeMap::new(),
            nodes: BTreeMap::new(),
            next_mesh: 0,
            waiting: BTreeSet::new(),
            resident_pages: 0,
            landed: 0,
            displaced: Vec::new(),
            writes: Vec::new(),
            patches: Default::default(),
            patch_ready: false,
            reported_waiting: 0,
        }
    }

    pub fn policy(&self) -> MeshletPagePolicy {
        self.policy
    }

    /// Set it before the meshes are uploaded: under [`MeshletPagePolicy::Manual`] their pages stay in
    /// memory and none of them is loaded on its own.
    pub fn set_policy(&mut self, policy: MeshletPagePolicy) {
        if policy == self.policy {
            return;
        }
        self.policy = policy;
        self.waiting.clear();
        if policy != MeshletPagePolicy::Everything {
            return;
        }
        for (&id, mesh) in &self.meshes {
            if mesh.memory.as_ref().is_some_and(|m| !m.without_pages) {
                self.waiting.extend(
                    mesh.pages
                        .iter()
                        .enumerate()
                        .filter(|(_, state)| state.slot.is_none())
                        .map(|(page, state)| (state.order, id, page as u32)),
                );
            }
        }
    }

    /// Whether pages can be loaded and evicted. Not while the pipeline that patches the tables is not
    /// compiled: [`MeshletPageError::NotReady`].
    pub fn is_ready(&self) -> bool {
        self.patch_ready
    }

    /// Changes whenever a mesh is uploaded or unloaded, so that whoever follows the meshes does not have
    /// to list them each frame.
    pub fn mesh_set(&self) -> (u32, usize) {
        (self.next_mesh, self.meshes.len())
    }

    /// Takes effect if the pool has not been made.
    pub(crate) fn set_budget(&mut self, bytes: u64) {
        self.budget = bytes;
    }

    /// The uploaded meshes, in the order of their upload.
    pub fn meshes(&self) -> impl Iterator<Item = MeshletPagedMesh<'_>> {
        self.meshes
            .iter()
            .map(|(&id, mesh)| MeshletPagedMesh { id, mesh })
    }

    pub fn mesh(&self, id: u32) -> Option<MeshletPagedMesh<'_>> {
        self.meshes
            .get(&id)
            .map(|mesh| MeshletPagedMesh { id, mesh })
    }

    /// The page of a BVH leaf, by its place in the node table all meshes share. `None` for the root
    /// block and for what is no leaf.
    pub fn page_of_leaf(&self, node: u32, child: u32) -> Option<MeshletPageId> {
        let (&first, &id) = self.nodes.range(..=node).next_back()?;
        let mesh = &self.meshes[&id];
        let page = mesh.patches.page_of_leaf(node - first, child)?;
        Some(MeshletPageId { mesh: id, page })
    }

    /// One more than the highest BVH node any mesh uses: a request array holds 8 slots per node.
    pub fn node_count(&self) -> u32 {
        self.nodes
            .last_key_value()
            .map_or(0, |(&first, id)| first + self.meshes[id].nodes)
    }

    pub fn pool(&self) -> MeshletPoolUse {
        let mut pool = match &self.pool {
            Pool::Ready { plan, .. } => MeshletPoolUse {
                bytes: u64::from(plan.words()) * 4,
                root_bytes: u64::from(plan.root_words()) * 4,
                used_slots: plan.used_slots(),
                free_slots: plan.free_slots(),
                ..Default::default()
            },
            Pool::NotYet | Pool::Off => MeshletPoolUse::default(),
        };
        pool.resident_pages = self.resident_pages;
        pool.waiting_pages = self.waiting.len() as u32;
        pool
    }

    /// Loads a page: `words` are its bytes as the file holds them.
    pub fn load(&mut self, page: MeshletPageId, words: Arc<[u32]>) -> Result<(), MeshletPageError> {
        let (mesh, state) = self.page(page)?;
        if state.slot.is_some() {
            return Err(MeshletPageError::AlreadyResident);
        }
        let expected = state.words;
        if words.len() != expected as usize {
            return Err(MeshletPageError::WrongLength {
                expected,
                got: words.len() as u32,
            });
        }
        if let Some(parent) = missing_parent(mesh, page.page) {
            return Err(MeshletPageError::ParentMissing(parent));
        }
        if mesh.on_gpu && !self.patch_ready {
            return Err(MeshletPageError::NotReady);
        }
        self.land(page, PageWords::Given(words))
    }

    /// Loads a page of a mesh that holds its pages, from where they are: no copy of them is made.
    pub fn load_from_memory(&mut self, page: MeshletPageId) -> Result<(), MeshletPageError> {
        let (mesh, state) = self.page(page)?;
        if state.slot.is_some() {
            return Err(MeshletPageError::AlreadyResident);
        }
        if let Some(parent) = missing_parent(mesh, page.page) {
            return Err(MeshletPageError::ParentMissing(parent));
        }
        let Some(memory) = mesh.memory.clone().filter(|memory| !memory.without_pages) else {
            return Err(MeshletPageError::NotInMemory);
        };
        if mesh.on_gpu && !self.patch_ready {
            return Err(MeshletPageError::NotReady);
        }
        self.land(page, PageWords::Page(memory, page.page))
    }

    /// Evicts a page. The pages that need it have to leave first.
    pub fn evict(&mut self, page: MeshletPageId) -> Result<(), MeshletPageError> {
        let (mesh, state) = self.page(page)?;
        let slot = state.slot.ok_or(MeshletPageError::NotResident)?;
        if state.children > 0 {
            return Err(MeshletPageError::ChildResident);
        }
        if mesh.on_gpu && !self.patch_ready {
            return Err(MeshletPageError::NotReady);
        }
        let mesh = self.meshes.get_mut(&page.mesh).unwrap();
        mesh.pages[page.page as usize].slot = None;
        for parent in parents(mesh, page.page) {
            mesh.pages[parent as usize].children -= 1;
        }
        if mesh.on_gpu {
            queue_patches(&mut self.patches, mesh.patches.evict(page.page, mesh.bases));
        }
        self.resident_pages -= 1;
        if let Pool::Ready { plan, .. } = &mut self.pool {
            plan.free_slot(slot);
        }
        Ok(())
    }

    /// The pages that left the pool to make room for root blocks since the last call. Nothing else evicts
    /// on its own: whoever plans residency under [`MeshletPagePolicy::Manual`] hears of them here, and may
    /// load them again into other slots.
    pub fn take_displaced(&mut self) -> Vec<MeshletPageId> {
        core::mem::take(&mut self.displaced)
    }

    /// Room for a root block of `words`. Root blocks come before pages: where there is none, the pages in
    /// the slots it needs leave the pool, with all that need them.
    fn make_root(&mut self, words: u32) -> Result<Range<u32>, NoRoot> {
        let Pool::Ready { plan, .. } = &mut self.pool else {
            return Err(NoRoot::Full {
                pool_bytes: 0,
                root_bytes: 0,
            });
        };
        if let Some(root) = plan.allocate_root(words) {
            return Ok(root);
        }
        let full = NoRoot::Full {
            pool_bytes: u64::from(plan.words()) * 4,
            root_bytes: u64::from(plan.root_words()) * 4,
        };
        let floor = plan.floor_for_root(words).ok_or(full)?;
        let leaving = self.pages_below(floor);
        if !self.patch_ready && leaving.iter().any(|page| self.meshes[&page.mesh].on_gpu) {
            return Err(NoRoot::NotYet);
        }
        let mut lost = 0;
        for &page in &leaving {
            let evicted = self.evict(page);
            debug_assert!(evicted.is_ok(), "{page:?}: {evicted:?}");
            match self.policy {
                MeshletPagePolicy::Manual => self.displaced.push(page),
                MeshletPagePolicy::Everything => {
                    let mesh = &self.meshes[&page.mesh];
                    if mesh.memory.is_some() {
                        let order = mesh.pages[page.page as usize].order;
                        self.waiting.insert((order, page.mesh, page.page));
                    } else {
                        lost += 1;
                    }
                }
            }
        }
        if lost > 0 {
            warn!(
                "{lost} meshlet pages gave way to a root block, and their meshes keep no copy of them: they are drawn coarser until they are loaded again."
            );
        }
        let Pool::Ready { plan, .. } = &mut self.pool else {
            return Err(full);
        };
        plan.raise_floor(floor);
        plan.allocate_root(words).ok_or(full)
    }

    /// The resident pages in slots below `floor` and all resident pages that need them, those that need
    /// others first.
    fn pages_below(&self, floor: u32) -> Vec<MeshletPageId> {
        let mut leaving = Vec::new();
        for (&id, mesh) in &self.meshes {
            let first = leaving.len();
            let mut gone = vec![false; mesh.pages.len()];
            // Every parent comes before its children.
            for (page, state) in mesh.pages.iter().enumerate() {
                let Some(slot) = state.slot else { continue };
                let parents =
                    &mesh.parents[state.parents.start as usize..state.parents.end as usize];
                if slot < floor || parents.iter().any(|&parent| gone[parent as usize]) {
                    gone[page] = true;
                    leaving.push(MeshletPageId {
                        mesh: id,
                        page: page as u32,
                    });
                }
            }
            leaving[first..].reverse();
        }
        leaving
    }

    #[cfg(test)]
    pub(crate) fn holds_memory(&self, mesh: u32) -> bool {
        self.meshes[&mesh].memory.is_some()
    }

    /// Root blocks and slots lie apart, and no page is resident without its parents.
    #[cfg(test)]
    pub(crate) fn assert_sound(&self) {
        let mut used: Vec<(u32, u32)> = Vec::new();
        for mesh in self.meshes.values() {
            used.push((mesh.root.start, mesh.root.end));
            for (page, state) in mesh.pages.iter().enumerate() {
                let Some(slot) = state.slot else { continue };
                used.push((slot, slot + super::page_pool::SLOT_WORDS));
                assert_eq!(missing_parent(mesh, page as u32), None, "page {page}");
            }
        }
        used.sort_unstable();
        assert!(
            used.windows(2).all(|pair| pair[0].1 <= pair[1].0),
            "{used:?}"
        );
    }

    fn page(&self, id: MeshletPageId) -> Result<(&Uploaded, &PageState), MeshletPageError> {
        let mesh = self
            .meshes
            .get(&id.mesh)
            .ok_or(MeshletPageError::UnknownPage)?;
        let state = mesh
            .pages
            .get(id.page as usize)
            .ok_or(MeshletPageError::UnknownPage)?;
        Ok((mesh, state))
    }

    /// Puts a page that is known, not resident and whose parents are, into a slot.
    fn land(&mut self, id: MeshletPageId, words: PageWords) -> Result<(), MeshletPageError> {
        let Pool::Ready { plan, .. } = &mut self.pool else {
            return Err(MeshletPageError::PoolFull);
        };
        let slot = plan.allocate_slot().ok_or(MeshletPageError::PoolFull)?;
        let mesh = self.meshes.get_mut(&id.mesh).unwrap();
        mesh.pages[id.page as usize].slot = Some(slot);
        for parent in parents(mesh, id.page) {
            mesh.pages[parent as usize].children += 1;
        }
        if mesh.on_gpu {
            queue_patches(
                &mut self.patches,
                mesh.patches.land(id.page, slot, mesh.bases),
            );
        }
        self.resident_pages += 1;
        self.landed += 1;
        self.waiting
            .remove(&(mesh.pages[id.page as usize].order, id.mesh, id.page));
        self.writes.push((slot, words));
        Ok(())
    }

    /// The buffer the shaders read the payload from.
    pub(crate) fn buffer(&self) -> &Buffer {
        match &self.pool {
            Pool::Ready { buffer, .. } => buffer,
            Pool::NotYet | Pool::Off => &self.placeholder,
        }
    }

    /// The bytes the pool can have.
    pub(crate) fn limit_bytes(&self) -> u64 {
        self.budget.min(self.max_bytes)
    }

    /// Makes the pool if there is none yet: half the size, and half again, if the device refuses.
    fn ensure_pool(&mut self, render_device: &RenderDevice) {
        if !matches!(self.pool, Pool::NotYet) {
            return;
        }
        let wanted = self.limit_bytes();
        let mut refused = None;
        for bytes in pool_sizes(wanted).take_while(|&bytes| bytes > 0) {
            match render_device.try_create_buffer(&pool_descriptor(bytes)) {
                Ok(buffer) => {
                    if bytes < wanted & !3 {
                        warn!(
                            "The device gives no meshlet page pool of {wanted} bytes, it has {bytes} bytes instead."
                        );
                    }
                    self.pool = Pool::Ready {
                        buffer,
                        plan: PagePool::new((bytes / 4) as u32),
                    };
                    return;
                }
                Err(reason) => refused = Some(reason),
            }
        }
        error!(
            "Meshlet meshes are not drawn: the device gives no page pool, not even of {} bytes: {}",
            wanted.min(MIN_POOL_BYTES),
            refused.unwrap_or_default()
        );
        self.pool = Pool::Off;
    }

    /// Takes in a mesh whose tables are planned at `bases`: room for its root block, its pages to
    /// wait for [`Self::fill`].
    pub(crate) fn add(
        &mut self,
        asset: AssetId<MeshletMesh>,
        mesh: &Arc<PagedMeshletMesh>,
        bases: TableBases,
        render_device: &RenderDevice,
    ) -> Result<u32, NoRoot> {
        self.ensure_pool(render_device);
        let root = self.make_root(u32::try_from(mesh.root.len()).unwrap_or(u32::MAX))?;

        let id = self.next_mesh;
        self.next_mesh += 1;
        let mut order = 0u32;
        // The largest error of each page and the pages after it, so that a page never loads before
        // one that comes before it in the file, as all its parents do.
        let mut pages: Vec<PageState> = mesh
            .pages
            .iter()
            .rev()
            .map(|page| {
                let groups = &mesh.groups[page.first_group as usize..][..page.group_count as usize];
                for group in groups {
                    order = order.max(group.parent_error.to_bits());
                }
                PageState {
                    words: page.words,
                    first_word: page.first_word,
                    checksum: page.checksum,
                    parents: page.first_parent..page.first_parent + page.parent_count,
                    order: Reverse(order),
                    slot: None,
                    children: 0,
                }
            })
            .collect();
        pages.reverse();
        // Pages left in the file never load on their own.
        if self.policy == MeshletPagePolicy::Everything {
            if !mesh.without_pages {
                self.waiting.extend(
                    pages
                        .iter()
                        .enumerate()
                        .map(|(page, state)| (state.order, id, page as u32)),
                );
            } else if !pages.is_empty() {
                warn!("A meshlet mesh without its pages is drawn coarse: only the manual page policy loads them.");
            }
        }
        if !root.is_empty() {
            self.writes
                .push((root.start, PageWords::Root(mesh.clone())));
        }
        self.nodes.insert(bases.bvh_node, id);
        self.meshes.insert(
            id,
            Uploaded {
                asset,
                bases,
                nodes: mesh.bvh.len() as u32,
                clusters: mesh.clusters.len() as u32,
                root,
                pages,
                parents: mesh.parents.clone(),
                patches: PagePatches::new(mesh),
                memory: Some(mesh.clone()),
                on_gpu: false,
            },
        );
        Ok(id)
    }

    /// Loads waiting pages, in their order, while there is room.
    pub(crate) fn fill(&mut self) {
        if self.policy != MeshletPagePolicy::Everything || self.waiting.is_empty() {
            if self.waiting.is_empty() {
                self.reported_waiting = 0;
            }
            return;
        }
        let mut full = false;
        let mut next = self.waiting.first().copied();
        while let Some(key) = next {
            let (_, id, page) = key;
            let mesh = &self.meshes[&id];
            let possible =
                (!mesh.on_gpu || self.patch_ready) && missing_parent(mesh, page).is_none();
            if possible && let Some(memory) = mesh.memory.clone() {
                let words = PageWords::Page(memory, page);
                if self.land(MeshletPageId { mesh: id, page }, words).is_err() {
                    full = true;
                    break;
                }
            }
            next = self
                .waiting
                .range((core::ops::Bound::Excluded(key), core::ops::Bound::Unbounded))
                .next()
                .copied();
        }
        // Meshes load one after another: again only when the backlog has doubled, so that the last
        // line is never off by more than that and the log stays a few lines.
        if full && self.waiting.len() >= (2 * self.reported_waiting).max(1) {
            let meshes = self.waiting.iter().map(|w| w.1).collect::<BTreeSet<_>>();
            warn!(
                "The meshlet page pool of {} bytes is full: {} pages of {} meshes are not loaded, and these meshes are drawn coarser.",
                self.pool().bytes,
                self.waiting.len(),
                meshes.len()
            );
            self.reported_waiting = self.waiting.len();
        }
        if self.waiting.is_empty() {
            self.reported_waiting = 0;
        }
    }

    #[cfg(test)]
    pub(crate) fn reported_waiting(&self) -> u32 {
        self.reported_waiting as u32
    }

    /// The tables of a mesh that is being uploaded, as its residency has them now. From now on they
    /// change by patches, and a mesh lets go of its memory unless pages can still be loaded from it.
    pub(crate) fn tables(&mut self, id: u32) -> Option<MeshTables> {
        let everything = self.policy == MeshletPagePolicy::Everything;
        let mesh = self.meshes.get_mut(&id)?;
        let paged = mesh.memory.clone()?;
        let bases = mesh.bases;

        let mut bvh = paged.bvh.clone();
        for node in &mut bvh {
            for child in 0..node.child_counts.len() {
                node.aabbs[child].child_offset += if node.child_counts[child] == u8::MAX {
                    bases.bvh_node
                } else {
                    bases.meshlet
                };
            }
        }
        let mut records = paged.clusters.clone();
        for group in paged.groups.iter().filter(|group| group.page == NONE) {
            let first = group.first_cluster as usize;
            for record in &mut records[first..first + group.cluster_count as usize] {
                record.payload_word += mesh.root.start;
            }
        }
        let mut tables = MeshTables {
            bvh: bytemuck::pod_collect_to_vec(&bvh),
            cull_data: bytemuck::pod_collect_to_vec(&paged.cull_data),
            records: bytemuck::pod_collect_to_vec(&records),
        };
        // Everything closed, then what is resident opened: the same words the patch pass writes.
        for page in 0..mesh.pages.len() as u32 {
            apply(&mut tables, bases, &mesh.patches.evict(page, bases));
        }
        for (page, state) in mesh.pages.iter().enumerate() {
            if let Some(slot) = state.slot {
                apply(
                    &mut tables,
                    bases,
                    &mesh.patches.land(page as u32, slot, bases),
                );
            }
        }
        mesh.on_gpu = true;
        let loaded_whole = everything && mesh.pages.iter().all(|page| page.slot.is_some());
        if paged.without_pages || mesh.pages.is_empty() || loaded_whole {
            mesh.memory = None;
        }
        Some(tables)
    }

    /// Gives back what a mesh holds in the pool.
    pub(crate) fn remove(&mut self, id: u32) {
        let Some(mesh) = self.meshes.remove(&id) else {
            return;
        };
        self.nodes.remove(&mesh.bases.bvh_node);
        if let Pool::Ready { plan, .. } = &mut self.pool {
            for state in &mesh.pages {
                if let Some(slot) = state.slot {
                    plan.free_slot(slot);
                    self.resident_pages -= 1;
                }
            }
            plan.free_root(mesh.root.clone());
        }
        self.waiting.retain(|&(_, mesh, _)| mesh != id);
        self.displaced.retain(|page| page.mesh != id);
        // Its places in the tables go to other meshes.
        let ranges = [
            (mesh.bases.bvh_node, mesh.nodes, BVH_NODE_WORDS),
            (mesh.bases.meshlet, mesh.clusters, CULL_WORDS),
            (mesh.bases.meshlet, mesh.clusters, RECORD_WORDS),
        ];
        for (patches, (first, count, words)) in self.patches.iter_mut().zip(ranges) {
            let range = first * words..(first + count) * words;
            patches.retain(|word, _| !range.contains(word));
        }
    }

    pub(crate) fn set_patch_ready(&mut self, ready: bool) {
        self.patch_ready = ready;
    }

    /// Writes the words of the pages loaded since the last time into the pool.
    pub(crate) fn write(&mut self, render_queue: &RenderQueue) {
        let Pool::Ready { buffer, .. } = &self.pool else {
            self.writes.clear();
            return;
        };
        for (first, words) in self.writes.drain(..) {
            let bytes: &[u8] = bytemuck::cast_slice(words.words());
            let Some(size) = NonZero::new(bytes.len() as u64) else {
                continue;
            };
            let start = u64::from(first) * 4;
            match render_queue.write_buffer_with(buffer, start, size) {
                Some(mut view) => view.copy_from_slice(bytes),
                None => error!(
                    "Meshlet data is missing: {size} bytes at byte {start} of the page pool were not written"
                ),
            }
        }
        if self.writes.capacity() > 1024 {
            self.writes = Vec::new();
        }
    }

    /// The patches for one table, as (word, value) pairs, which this forgets.
    pub(crate) fn take_patches(&mut self, table: Table) -> Vec<[u32; 2]> {
        core::mem::take(&mut self.patches[table as usize])
            .into_iter()
            .map(|(word, value)| [word, value])
            .collect()
    }

    pub(crate) fn has_patches(&self) -> bool {
        self.patches.iter().any(|patches| !patches.is_empty())
    }
}

impl MeshletPages {
    /// Counts up with every page that lands.
    pub(crate) fn landed(&self) -> u64 {
        self.landed
    }

    /// Changes whenever a mesh is uploaded or goes: numbers are never given twice.
    pub(crate) fn upload_signature(&self) -> (u32, usize) {
        (self.next_mesh, self.meshes.len())
    }

    /// Per uploaded mesh, in the order of the upload: its number, its first BVH node in the node table
    /// all meshes share and the page of each of its slots, to map page requests (`requests.rs`).
    pub(crate) fn request_leaves(&self) -> impl Iterator<Item = (u32, u32, &[u32])> {
        self.meshes
            .iter()
            .map(|(&id, mesh)| (id, mesh.bases.bvh_node, mesh.patches.leaf_pages()))
    }
}

/// Of one uploaded mesh.
#[derive(Clone, Copy)]
pub struct MeshletPagedMesh<'a> {
    id: u32,
    mesh: &'a Uploaded,
}

impl<'a> MeshletPagedMesh<'a> {
    /// The number of this upload, as in [`MeshletPageId`].
    pub fn id(&self) -> u32 {
        self.id
    }

    pub fn asset(&self) -> AssetId<MeshletMesh> {
        self.mesh.asset
    }

    pub fn page_count(&self) -> u32 {
        self.mesh.pages.len() as u32
    }

    /// The length of a page in words. Panics for a page the mesh does not have.
    pub fn words(&self, page: u32) -> u32 {
        self.mesh.pages[page as usize].words
    }

    /// Where a page begins in the pages section of the file, in words.
    pub fn first_word(&self, page: u32) -> u32 {
        self.mesh.pages[page as usize].first_word
    }

    /// The [`meshlet_page_checksum`](super::meshlet_page_checksum) of a page, to check what was read.
    pub fn checksum(&self, page: u32) -> u32 {
        self.mesh.pages[page as usize].checksum
    }

    /// The pages that have to be resident for this one to be. All of them come before it.
    pub fn parents(&self, page: u32) -> &'a [u32] {
        let range = &self.mesh.pages[page as usize].parents;
        &self.mesh.parents[range.start as usize..range.end as usize]
    }

    pub fn is_resident(&self, page: u32) -> bool {
        self.mesh.pages[page as usize].slot.is_some()
    }

    /// The words of a page, while the mesh's pages are in memory.
    pub fn memory(&self, page: u32) -> Option<&'a [u32]> {
        self.mesh
            .memory
            .as_deref()
            .filter(|memory| !memory.without_pages)
            .map(|memory| page_words(memory, page))
    }
}

fn parents(mesh: &Uploaded, page: u32) -> Vec<u32> {
    let range = &mesh.pages[page as usize].parents;
    mesh.parents[range.start as usize..range.end as usize].to_vec()
}

fn missing_parent(mesh: &Uploaded, page: u32) -> Option<u32> {
    parents(mesh, page)
        .into_iter()
        .find(|&parent| mesh.pages[parent as usize].slot.is_none())
}

fn queue_patches(queue: &mut [BTreeMap<u32, u32>; 3], patches: Vec<Patch>) {
    for patch in patches {
        queue[patch.table as usize].insert(patch.word, patch.value);
    }
}

/// Writes patches of a mesh into its own tables, which begin at `bases`.
fn apply(tables: &mut MeshTables, bases: TableBases, patches: &[Patch]) {
    for patch in patches {
        let (table, first) = match patch.table {
            Table::Bvh => (&mut tables.bvh, bases.bvh_node * BVH_NODE_WORDS),
            Table::CullData => (&mut tables.cull_data, bases.meshlet * CULL_WORDS),
            Table::Meshlets => (&mut tables.records, bases.meshlet * RECORD_WORDS),
        };
        table[(patch.word - first) as usize] = patch.value;
    }
}

fn pool_descriptor(size: u64) -> BufferDescriptor<'static> {
    BufferDescriptor {
        label: Some("meshlet_pool"),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }
}
