//! The arithmetic of the page pool of geometry streaming (engine
//! `docs/superpowers/specs/2026-12-24-geometry-streaming-design.md`): where root blocks and
//! pages lie in the one payload buffer, and which words of the BVH, cull data and cluster record tables
//! change when a page lands or leaves. No GPU work happens here; `page_state.rs` does that.

use alloc::{collections::BTreeSet, vec, vec::Vec};
use core::ops::Range;
use range_alloc::RangeAllocator;

use super::pages::{PagedMeshletMesh, NONE, PAGE_BYTES};

/// The words of one page slot.
pub(crate) const SLOT_WORDS: u32 = (PAGE_BYTES / 4) as u32;

/// Halving stops here: a device that does not even give this much draws no meshlets.
pub(crate) const MIN_POOL_BYTES: u64 = 128 << 20;

/// The largest pool: one binding is at most 2 GiB less 1 byte on Vulkan, and Metal and DirectX 12 take the
/// same so that there is one behaviour.
pub(crate) const MAX_POOL_BYTES: u64 = (1 << 31) - PAGE_BYTES as u64;

/// How much of the pool pages leave to root blocks, so that a mesh mostly gets its root block without a page
/// having to leave: a quarter, at most this much (the roots of the 339 meshes of one game are 171 MB).
const MAX_ROOT_RESERVE_BYTES: u64 = 256 << 20;

/// The sizes to ask the device for, in the order to try them: the budget, then halves of it down to
/// [`MIN_POOL_BYTES`]. A smaller budget is tried as it is.
pub(crate) fn pool_sizes(budget: u64) -> impl Iterator<Item = u64> {
    core::iter::successors(Some(budget.max(PAGE_BYTES as u64)), |&size| {
        (size > MIN_POOL_BYTES).then(|| (size / 2).max(MIN_POOL_BYTES))
    })
    .map(|size| size & !3)
}

/// The pool, in words. Root blocks, of any size, fill it from the start; page slots, all of one size,
/// from the end. They meet where the pool is full, and from there on root blocks come first: the slots at
/// the floor are given up for them ([`Self::floor_for_root`]).
pub(crate) struct PagePool {
    words: u32,
    /// Holds the root blocks in `0..root_end`.
    roots: RangeAllocator<u32>,
    root_end: u32,
    /// Words of the root blocks, without the holes between them.
    root_words: u32,
    /// Pages take no slot below this word.
    reserve: u32,
    /// The lowest word any slot has used.
    slot_floor: u32,
    free_slots: BTreeSet<u32>,
}

impl PagePool {
    pub fn new(words: u32) -> Self {
        Self {
            words,
            reserve: (u64::from(words / 4)).min(MAX_ROOT_RESERVE_BYTES / 4) as u32,
            roots: RangeAllocator::new(0..0),
            root_end: 0,
            root_words: 0,
            slot_floor: words,
            free_slots: BTreeSet::new(),
        }
    }

    /// Room for a root block, or `None` when the pool is full.
    pub fn allocate_root(&mut self, words: u32) -> Option<Range<u32>> {
        if words == 0 {
            return Some(0..0);
        }
        if let Ok(range) = self.roots.allocate_range(words) {
            self.root_words += words;
            return Some(range);
        }
        let end = self.root_end.checked_add(words)?;
        if end > self.slot_floor {
            return None;
        }
        self.roots.grow_to(end);
        self.root_end = end;
        let range = self.roots.allocate_range(words).ok()?;
        self.root_words += words;
        Some(range)
    }

    /// The word the slots have to begin at for a root block of `words` that has no room now. `None` when
    /// the root blocks alone would pass the pool.
    pub fn floor_for_root(&self, words: u32) -> Option<u32> {
        let end = self.root_end.checked_add(words)?;
        let above = self.words.checked_sub(end)?;
        Some(self.words - above / SLOT_WORDS * SLOT_WORDS)
    }

    /// Takes the slots below `floor` away from pages. No page may be in one of them any more.
    pub fn raise_floor(&mut self, floor: u32) {
        self.free_slots = self.free_slots.split_off(&floor);
        self.slot_floor = self.slot_floor.max(floor);
        self.compact_floor();
    }

    pub fn free_root(&mut self, range: Range<u32>) {
        if range.is_empty() {
            return;
        }
        self.root_words -= range.end - range.start;
        self.roots.free_range(range);
        // Give what is free at the end back to the slots.
        let end = self
            .roots
            .allocated_ranges()
            .last()
            .map_or(0, |range| range.end);
        if end < self.root_end {
            let mut roots = RangeAllocator::new(0..end);
            if end > 0 {
                let all = roots.allocate_range(end);
                debug_assert!(all.is_ok());
                let mut free_from = 0;
                for used in self.roots.allocated_ranges() {
                    if used.start > free_from {
                        roots.free_range(free_from..used.start);
                    }
                    free_from = used.end;
                }
            }
            self.roots = roots;
            self.root_end = end;
        }
    }

    /// The first word of a slot for one page, or `None` when the pool is full.
    pub fn allocate_slot(&mut self) -> Option<u32> {
        // The highest one: the slots at the floor empty first, for the root blocks.
        if let Some(slot) = self.free_slots.pop_last() {
            return Some(slot);
        }
        let floor = self.slot_floor.checked_sub(SLOT_WORDS)?;
        if floor < self.root_end.max(self.reserve) {
            return None;
        }
        self.slot_floor = floor;
        Some(floor)
    }

    pub fn free_slot(&mut self, slot: u32) {
        self.free_slots.insert(slot);
        self.compact_floor();
    }

    /// Free slots at the floor go back to the roots.
    fn compact_floor(&mut self) {
        while self.free_slots.remove(&self.slot_floor) {
            self.slot_floor += SLOT_WORDS;
        }
    }

    /// Nothing is allocated.
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.root_end == 0 && self.slot_floor == self.words
    }

    pub fn words(&self) -> u32 {
        self.words
    }

    /// Words of the root blocks.
    pub fn root_words(&self) -> u32 {
        self.root_words
    }

    /// Slots that hold a page.
    pub fn used_slots(&self) -> u32 {
        (self.words - self.slot_floor) / SLOT_WORDS - self.free_slots.len() as u32
    }

    /// Slots that pages can still take.
    pub fn free_slots(&self) -> u32 {
        let untouched = self
            .slot_floor
            .saturating_sub(self.root_end.max(self.reserve))
            / SLOT_WORDS;
        untouched + self.free_slots.len() as u32
    }
}

/// A table the patch pass writes into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Table {
    Bvh,
    CullData,
    Meshlets,
}

/// One word to write: `table[word] = value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Patch {
    pub table: Table,
    pub word: u32,
    pub value: u32,
}

/// Set in a BVH leaf's child offset while its group is not resident.
pub(crate) const CLOSED_LEAF: u32 = 1 << 31;

/// Where a mesh's tables lie in the buffers all meshes share, in nodes and meshlets.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TableBases {
    pub bvh_node: u32,
    pub meshlet: u32,
}

const BVH_NODE_WORDS: u32 = (size_of::<super::asset::BvhNode>() / 4) as u32;
const BVH_CHILD_WORDS: u32 = (size_of::<super::asset::MeshletAabbErrorOffset>() / 4) as u32;
/// `MeshletAabbErrorOffset::child_offset` and `error`.
const CHILD_OFFSET_WORD: u32 = 7;
const ERROR_WORD: u32 = 3;
const CULL_WORDS: u32 = (size_of::<super::asset::MeshletCullData>() / 4) as u32;
const RECORD_WORDS: u32 = (size_of::<super::pages::PagedCluster>() / 4) as u32;

/// What each page of a mesh changes in the tables, worked out once per mesh.
pub(crate) struct PagePatches {
    pages: Vec<PageEntries>,
    /// The page of each leaf, by `node * 8 + child`, [`NONE`] for the root block and for what is no leaf.
    leaf_pages: Vec<u32>,
}

#[derive(Default)]
struct PageEntries {
    /// Cluster and its word offset in the page.
    records: Vec<(u32, u32)>,
    /// BVH node, child, and the first cluster of the leaf.
    leaves: Vec<(u32, u32, u32)>,
    /// Clusters made from the page's groups, and their error.
    errors: Vec<(u32, u32)>,
}

impl PagePatches {
    pub fn new(mesh: &PagedMeshletMesh) -> Self {
        // The leaf of each group, found by its first cluster.
        let mut leaf_of = alloc::collections::BTreeMap::new();
        for (node, bvh) in mesh.bvh.iter().enumerate() {
            for (child, &count) in bvh.child_counts.iter().enumerate() {
                if count != 0 && count != u8::MAX {
                    leaf_of.insert(bvh.aabbs[child].child_offset, (node as u32, child as u32));
                }
            }
        }
        let mut pages: Vec<PageEntries> = (0..mesh.pages.len())
            .map(|_| PageEntries::default())
            .collect();
        let mut page_of_unit = alloc::collections::BTreeMap::new();
        let mut leaf_pages = vec![NONE; mesh.bvh.len() * 8];
        for group in &mesh.groups {
            page_of_unit.insert(group.unit, group.page);
            if group.page == NONE {
                continue;
            }
            let page = &mut pages[group.page as usize];
            for cluster in group.first_cluster..group.first_cluster + group.cluster_count {
                page.records
                    .push((cluster, mesh.clusters[cluster as usize].payload_word));
            }
            let (node, child) = leaf_of[&group.first_cluster];
            page.leaves.push((node, child, group.first_cluster));
            leaf_pages[(node * 8 + child) as usize] = group.page;
        }
        for (cluster, (&source, cull)) in mesh.sources.iter().zip(&mesh.cull_data).enumerate() {
            let Some(&page) = page_of_unit.get(&source) else {
                continue;
            };
            if page != NONE {
                pages[page as usize]
                    .errors
                    .push((cluster as u32, cull.aabb.error.to_bits()));
            }
        }
        Self { pages, leaf_pages }
    }

    /// The page of each slot (`node * 8 + child`) of this mesh, [`NONE`] for the root block and for what
    /// is no leaf.
    pub fn leaf_pages(&self) -> &[u32] {
        &self.leaf_pages
    }

    /// The page of a leaf of this mesh, `None` for the root block and for what is no leaf.
    pub fn page_of_leaf(&self, node: u32, child: u32) -> Option<u32> {
        let &page = self.leaf_pages.get((node * 8 + child) as usize)?;
        (page != NONE).then_some(page)
    }

    /// What to write once the bytes of `page` are in the slot at word `slot`: its clusters' payload
    /// addresses, its leaves opened, and the error of the clusters made from it.
    pub fn land(&self, page: u32, slot: u32, bases: TableBases) -> Vec<Patch> {
        let entries = &self.pages[page as usize];
        entries
            .record_patches(bases, slot)
            .chain(entries.leaf_patches(bases, 0))
            .chain(entries.error_patches(bases, true))
            .collect()
    }

    /// What to write to close `page`: its leaves shut, and the clusters made from it as fine as it
    /// gets. The records go back to their place in the page, as in a mesh whose page never landed.
    pub fn evict(&self, page: u32, bases: TableBases) -> Vec<Patch> {
        let entries = &self.pages[page as usize];
        entries
            .record_patches(bases, 0)
            .chain(entries.leaf_patches(bases, CLOSED_LEAF))
            .chain(entries.error_patches(bases, false))
            .collect()
    }
}

impl PageEntries {
    fn record_patches(&self, bases: TableBases, slot: u32) -> impl Iterator<Item = Patch> + '_ {
        self.records.iter().map(move |&(cluster, offset)| Patch {
            table: Table::Meshlets,
            word: (bases.meshlet + cluster) * RECORD_WORDS,
            value: slot + offset,
        })
    }

    fn leaf_patches(&self, bases: TableBases, closed: u32) -> impl Iterator<Item = Patch> + '_ {
        self.leaves
            .iter()
            .map(move |&(node, child, first_cluster)| Patch {
                table: Table::Bvh,
                word: (bases.bvh_node + node) * BVH_NODE_WORDS
                    + child * BVH_CHILD_WORDS
                    + CHILD_OFFSET_WORD,
                value: (bases.meshlet + first_cluster) | closed,
            })
    }

    fn error_patches(&self, bases: TableBases, open: bool) -> impl Iterator<Item = Patch> + '_ {
        self.errors.iter().map(move |&(cluster, error)| Patch {
            table: Table::CullData,
            word: (bases.meshlet + cluster) * CULL_WORDS + ERROR_WORD,
            value: if open { error } else { 0 },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn roots_and_slots_never_overlap_and_give_their_room_back() {
        let words = 40 * SLOT_WORDS;
        let mut pool = PagePool::new(words);
        let mut random = 7u32;
        let mut roots: Vec<Range<u32>> = Vec::new();
        let mut slots: Vec<u32> = Vec::new();
        let mut refused = 0;
        for _ in 0..4000 {
            random = random.wrapping_mul(1664525).wrapping_add(1013904223);
            match (random >> 16) % 4 {
                0 => match pool.allocate_root(1 + (random >> 3) % (3 * SLOT_WORDS)) {
                    Some(range) => roots.push(range),
                    None => refused += 1,
                },
                1 => match pool.allocate_slot() {
                    Some(slot) => slots.push(slot),
                    None => refused += 1,
                },
                2 if !roots.is_empty() => {
                    pool.free_root(roots.swap_remove((random >> 5) as usize % roots.len()));
                }
                3 if !slots.is_empty() => {
                    pool.free_slot(slots.swap_remove((random >> 5) as usize % slots.len()));
                }
                _ => {}
            }
            let mut used: Vec<Range<u32>> = roots.clone();
            used.extend(slots.iter().map(|&slot| slot..slot + SLOT_WORDS));
            used.sort_by_key(|range| range.start);
            assert!(used.windows(2).all(|pair| pair[0].end <= pair[1].start));
            assert!(used.last().is_none_or(|range| range.end <= words));
        }
        assert!(refused > 0, "the pool was never full");
        assert_eq!(pool.used_slots() as usize, slots.len());
        assert_eq!(
            pool.root_words(),
            roots
                .iter()
                .map(|range| range.end - range.start)
                .sum::<u32>()
        );
        roots.drain(..).for_each(|range| pool.free_root(range));
        slots.drain(..).for_each(|slot| pool.free_slot(slot));
        assert!(pool.is_empty());
        // All of it is one piece again for a root block, and all but the reserve for pages.
        assert_eq!(pool.allocate_root(words), Some(0..words));
        assert_eq!(pool.allocate_slot(), None);
        pool.free_root(0..words);
        assert_eq!(pool.free_slots(), 30);
        assert_eq!((0..).map_while(|_| pool.allocate_slot()).count(), 30);
        assert_eq!((pool.used_slots(), pool.free_slots()), (30, 0));
    }

    #[test]
    fn pages_leave_room_for_the_root_blocks_of_meshes_still_to_come() {
        let mut pool = PagePool::new(8 * SLOT_WORDS);
        while pool.allocate_slot().is_some() {}
        assert_eq!(pool.used_slots(), 6);
        assert_eq!(pool.allocate_root(2 * SLOT_WORDS), Some(0..2 * SLOT_WORDS));
        assert_eq!(pool.allocate_root(1), None);
    }

    #[test]
    fn root_blocks_past_the_reserve_take_the_slots_at_the_floor() {
        const MIB: u32 = (1 << 20) / 4;
        // The Low preset with every slot taken, then the root blocks of a large forest (97 MiB) and on to those
        // of every mesh of a game (171 MiB).
        let mut pool = PagePool::new(512 * MIB);
        let mut slots: BTreeSet<u32> = core::iter::from_fn(|| pool.allocate_slot()).collect();
        let all = slots.len();
        for n in 0..171 {
            let root = match pool.allocate_root(MIB) {
                Some(root) => root,
                None => {
                    let floor = pool
                        .floor_for_root(MIB)
                        .expect("the roots alone fit the pool");
                    let below: Vec<u32> = slots.range(..floor).copied().collect();
                    for slot in below {
                        slots.remove(&slot);
                        pool.free_slot(slot);
                    }
                    pool.raise_floor(floor);
                    pool.allocate_root(MIB).expect("the slots gave way")
                }
            };
            assert!(slots.first().is_none_or(|&slot| root.end <= slot));
            if n == 96 {
                assert_eq!(slots.len(), all, "the forest's roots fit the reserve");
            }
        }
        // 43 MiB past the reserve of 128 MiB: that many slots left, no more.
        assert_eq!(all - slots.len(), (43 << 20) / PAGE_BYTES);
        assert_eq!(pool.used_slots() as usize, slots.len());
        assert_eq!(pool.root_words(), 171 * MIB);
        assert_eq!(pool.floor_for_root(512 * MIB), None, "more than the pool");
    }

    #[test]
    fn a_refused_pool_is_asked_for_at_half_the_size() {
        let mb = |sizes: &[u64]| sizes.iter().map(|s| s << 20).collect::<Vec<_>>();
        assert_eq!(
            pool_sizes(1024 << 20).collect::<Vec<_>>(),
            mb(&[1024, 512, 256, 128])
        );
        assert_eq!(pool_sizes(200 << 20).collect::<Vec<_>>(), mb(&[200, 128]));
        assert_eq!(pool_sizes(64 << 20).collect::<Vec<_>>(), mb(&[64]));
    }

    #[cfg(feature = "meshlet_processor")]
    mod patches {
        use super::*;
        use crate::meshlet::pages::tests::large;

        const BASES: TableBases = TableBases {
            bvh_node: 3,
            meshlet: 1000,
        };

        /// The BVH and cull data of a mesh as the buffers hold them at `BASES`, everything open, and a
        /// record table of its payload offsets.
        fn tables(mesh: &PagedMeshletMesh) -> [Vec<u32>; 3] {
            let mut bvh = mesh.bvh.clone();
            for node in &mut bvh {
                for child in 0..node.child_counts.len() {
                    node.aabbs[child].child_offset += match node.child_counts[child] {
                        u8::MAX => BASES.bvh_node,
                        _ => BASES.meshlet,
                    };
                }
            }
            let mut words = [
                vec![0; (BASES.bvh_node * BVH_NODE_WORDS) as usize],
                vec![0; (BASES.meshlet * CULL_WORDS) as usize],
                vec![0; (BASES.meshlet * RECORD_WORDS) as usize],
            ];
            words[0].extend_from_slice(bytemuck::cast_slice(&bvh));
            words[1].extend_from_slice(bytemuck::cast_slice(&mesh.cull_data));
            words[2].extend_from_slice(bytemuck::cast_slice(&mesh.clusters));
            words
        }

        fn apply(tables: &mut [Vec<u32>; 3], patches: &[Patch]) {
            for patch in patches {
                tables[patch.table as usize][patch.word as usize] = patch.value;
            }
        }

        #[test]
        fn landing_and_evicting_a_page_undo_each_other() {
            let mesh = large();
            let patches = PagePatches::new(&mesh);
            let open = tables(&mesh);
            let mut closed = open.clone();
            for page in 0..mesh.pages.len() as u32 {
                apply(&mut closed, &patches.evict(page, BASES));
            }
            assert_ne!(closed[0], open[0]);
            assert_ne!(closed[1], open[1]);
            for page in 0..mesh.pages.len() as u32 {
                let mut tables = closed.clone();
                apply(&mut tables, &patches.land(page, 5 * SLOT_WORDS, BASES));
                apply(&mut tables, &patches.evict(page, BASES));
                assert_eq!(tables[..2], closed[..2], "page {page}");
            }
            // All pages landed: the tables are those of a mesh that is loaded whole.
            let mut landed = closed;
            for page in 0..mesh.pages.len() as u32 {
                apply(&mut landed, &patches.land(page, 0, BASES));
            }
            assert_eq!(landed[..2], open[..2]);
        }

        #[test]
        fn a_closed_page_closes_exactly_its_own_groups() {
            let mesh = large();
            let patches = PagePatches::new(&mesh);
            for (index, page) in mesh.pages.iter().enumerate() {
                let written = patches.land(index as u32, 2 * SLOT_WORDS, BASES);
                let groups = &mesh.groups[page.first_group as usize..][..page.group_count as usize];
                let leaves = written.iter().filter(|p| p.table == Table::Bvh).count();
                assert_eq!(leaves, groups.len());
                let records: Vec<_> = written
                    .iter()
                    .filter(|p| p.table == Table::Meshlets)
                    .collect();
                assert_eq!(
                    records.len(),
                    groups.iter().map(|g| g.cluster_count as usize).sum()
                );
                assert!(records
                    .iter()
                    .all(|p| { (2 * SLOT_WORDS..2 * SLOT_WORDS + page.words).contains(&p.value) }));
            }
        }
    }
}
