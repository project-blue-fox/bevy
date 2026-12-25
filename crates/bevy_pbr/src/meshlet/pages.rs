//! The paged form of a mesh: what a [`MeshletMesh`](super::MeshletMesh) holds, what a file of format 5
//! holds, and what geometry streaming loads (engine `docs/superpowers/specs/2026-12-24-geometry-streaming-design.md`).
//!
//! The *tables* (BVH, cull data, cluster records) always go together. The *payload* of the clusters
//! (positions, normals, UVs, indices) lies in a root block, which always stays loaded, and in pages of
//! at most [`PAGE_BYTES`]. A group of clusters is never split. Groups with a coarser error come first,
//! and the groups of one band of errors lie together by place.
//!
//! A *residency unit* is what is loaded and switched as one: the groups that a coarser cluster cannot
//! tell apart, because they have the same sphere and error. A unit's *parents* are the units holding
//! the clusters made from it; they are coarser, and a page is only of use while the pages of its units'
//! parents are loaded too.
//!
//! UVs are stored on a grid of `2^-exponent`, one for the whole mesh, so that a vertex two clusters
//! share decodes to the same value in both.

use alloc::{collections::BTreeMap, vec, vec::Vec};
use bevy_math::Vec2;
use bytemuck::{Pod, Zeroable};
use lz4_flex::frame::{FrameDecoder, FrameEncoder, FrameInfo};
use std::io::{Read, Write};

use super::asset::{
    read_slice, write_slice, BvhNode, FlatMeshletMesh, Meshlet, MeshletAabb, MeshletCullData,
    MeshletMeshSaveOrLoadError as Error,
};

/// The most a page holds. A cluster record finds its payload by a word offset inside its page.
pub(crate) const PAGE_BYTES: usize = 128 << 10;

/// What the root block holds at least, if the mesh has that much: a mesh with no more is all root
/// block and never streams.
pub(crate) const ROOT_BYTES: usize = 512 << 10;

/// The finest UV grid: a sixteenth of a texel on a 4096 texture.
const UV_EXPONENT: u32 = 16;

/// "No unit" for a cluster made from no group, "the root block" for a group's page.
pub(crate) const NONE: u32 = u32::MAX;

/// A meshlet as the file holds it, and as the shaders will read it once its page address is added to
/// `payload_word`. The payload is `[positions][normals][uvs][indices]`, each part on a word boundary.
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct PagedCluster {
    /// Where the payload begins in its block (page or root block), in words.
    pub payload_word: u32,
    /// The smallest U and V of the cluster on the mesh's grid.
    pub min_u: i32,
    pub min_v: i32,
    /// `vertex_count - 1` (8 bits), triangle count (8), bits per U (5), bits per V (5), grid exponent (6).
    pub counts_and_uv: u32,
    pub position_bits: [u8; 3],
    pub position_factor: u8,
    pub min_position: [f32; 3],
}

impl PagedCluster {
    pub fn vertex_count(&self) -> usize {
        (self.counts_and_uv & 0xff) as usize + 1
    }

    pub fn triangle_count(&self) -> usize {
        ((self.counts_and_uv >> 8) & 0xff) as usize
    }

    fn uv_bits(&self) -> [u32; 2] {
        [
            (self.counts_and_uv >> 16) & 0x1f,
            (self.counts_and_uv >> 21) & 0x1f,
        ]
    }

    fn uv_exponent(&self) -> u32 {
        self.counts_and_uv >> 26
    }

    /// The words of the positions, normals, UVs and indices.
    fn part_words(&self) -> [usize; 4] {
        let vertices = self.vertex_count();
        let position_bits: usize = self.position_bits.iter().map(|&b| b as usize).sum();
        let [u, v] = self.uv_bits();
        [
            (vertices * position_bits).div_ceil(32),
            vertices,
            (vertices * (u + v) as usize).div_ceil(32),
            (self.triangle_count() * 3).div_ceil(4),
        ]
    }

    pub fn payload_words(&self) -> usize {
        self.part_words().iter().sum()
    }
}

/// A group of clusters: what a BVH leaf hands on.
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct PageGroup {
    /// The page, or [`NONE`] for the root block.
    pub page: u32,
    pub first_cluster: u32,
    pub cluster_count: u32,
    /// The error of the level that replaces this group, `f32::MAX` when there is none.
    pub parent_error: f32,
    /// The residency unit.
    pub unit: u32,
}

#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub(crate) struct Page {
    /// Where the page begins in the pages section, in words.
    pub first_word: u32,
    pub words: u32,
    /// The page's groups, a range of the group table.
    pub first_group: u32,
    pub group_count: u32,
    /// The pages its groups' parents lie on, a range of the parent list. All of them come before it.
    pub first_parent: u32,
    pub parent_count: u32,
    /// [`meshlet_page_checksum`] of the page's words.
    pub checksum: u32,
}

/// The checksum a meshlet mesh file keeps of each of its pages and of its root block (FNV-1a over the
/// words): whoever reads a page on its own compares it with
/// [`MeshletPagedMesh::checksum`](super::MeshletPagedMesh::checksum). Every change within one word
/// changes it.
pub fn meshlet_page_checksum(words: &[u32]) -> u32 {
    words.iter().fold(0x811c_9dc5, |sum, &word| {
        (sum ^ word).wrapping_mul(0x0100_0193)
    })
}

/// The paged form of a mesh.
#[derive(Clone)]
pub(crate) struct PagedMeshletMesh {
    pub aabb: MeshletAabb,
    pub bvh_depth: u32,
    pub bvh: Vec<BvhNode>,
    pub cull_data: Vec<MeshletCullData>,
    pub clusters: Vec<PagedCluster>,
    /// Per cluster, the residency unit it was made from, or [`NONE`] for the finest level.
    pub sources: Vec<u32>,
    /// The groups of the root block, then those of each page in turn.
    pub groups: Vec<PageGroup>,
    pub pages: Vec<Page>,
    pub parents: Vec<u32>,
    pub root: Vec<u32>,
    pub page_words: Vec<u32>,
    /// The pages were left in the file ([`Self::read_without_pages`]): `page_words` is empty, and the
    /// payload of a page comes from whoever reads it.
    pub without_pages: bool,
}

/// The grid of the UVs of a mesh: `2^-16`, coarser only when a channel would need more than 31 bits.
fn uv_exponent(uvs: &[Vec2]) -> u32 {
    let (min, max) = uvs
        .iter()
        .filter(|uv| uv.is_finite())
        .fold((Vec2::ZERO, Vec2::ZERO), |(min, max), &uv| {
            (min.min(uv), max.max(uv))
        });
    let fits = |exponent: u32| {
        let scale = f64::from(1u32 << exponent);
        [(min.x, max.x), (min.y, max.y)].iter().all(|&(min, max)| {
            let (min, max) = (
                (f64::from(min) * scale).round(),
                (f64::from(max) * scale).round(),
            );
            min >= f64::from(i32::MIN)
                && max <= f64::from(i32::MAX)
                && max - min < f64::from(1u32 << 31)
        })
    };
    (0..=UV_EXPONENT).rev().find(|&e| fits(e)).unwrap_or(0)
}

/// The nearest point of the grid. `as` keeps what does not fit at the ends of the grid, and turns a
/// NaN into 0.
fn quantize(value: f32, exponent: u32) -> i32 {
    (f64::from(value) * f64::from(1u32 << exponent)).round() as i32
}

fn dequantize(value: i32, exponent: u32) -> f32 {
    (f64::from(value) / f64::from(1u32 << exponent)) as f32
}

/// Appends the UVs of a cluster, read from its UV words. The same values as [`dequantize`] gives, without
/// a division per value: the step is a power of two, so multiplying by it is exact.
fn unpack_uvs(cluster: &PagedCluster, exponent: u32, words: &[u32], out: &mut Vec<Vec2>) {
    let step = 1.0 / f64::from(1u32 << exponent);
    let [width_u, width_v] = cluster.uv_bits();
    let (mask_u, mask_v) = ((1u64 << width_u) - 1, (1u64 << width_v) - 1);
    let (min_u, min_v) = (cluster.min_u, cluster.min_v);
    let mut words = words.iter();
    // The bits read from the words and not yet used.
    let (mut held, mut count) = (0u64, 0u32);
    let mut take = |width: u32, mask: u64| {
        if count < width {
            held |= u64::from(*words.next().unwrap_or(&0)) << count;
            count += 32;
        }
        let value = (held & mask) as u32;
        held >>= width;
        count -= width;
        value
    };
    out.extend((0..cluster.vertex_count()).map(|_| {
        let u = min_u.wrapping_add(take(width_u, mask_u) as i32);
        let v = min_v.wrapping_add(take(width_v, mask_v) as i32);
        Vec2::new((f64::from(u) * step) as f32, (f64::from(v) * step) as f32)
    }));
}

/// Puts the UVs of a freshly built mesh on the grid its file will store them on, so that a mesh just
/// built and the same mesh read from its file are equal.
#[cfg_attr(
    not(feature = "meshlet_processor"),
    expect(dead_code, reason = "only the builder makes new meshes")
)]
pub(super) fn snap_uvs(uvs: &mut [Vec2]) {
    let exponent = uv_exponent(uvs);
    for uv in uvs {
        *uv = Vec2::from_array(
            uv.to_array()
                .map(|c| dequantize(quantize(c, exponent), exponent)),
        );
    }
}

/// Appends values of up to 32 bits to a stream of words, lowest bit first.
#[derive(Default)]
struct BitWriter {
    words: Vec<u32>,
    bits: usize,
}

impl BitWriter {
    fn push(&mut self, value: u32, width: u32) {
        if width == 0 {
            return;
        }
        let value = u64::from(value) & ((1u64 << width) - 1);
        let shift = self.bits % 32;
        if shift == 0 {
            self.words.push(0);
        }
        *self.words.last_mut().unwrap() |= (value << shift) as u32;
        if shift + width as usize > 32 {
            self.words.push((value >> (32 - shift)) as u32);
        }
        self.bits += width as usize;
    }

    /// Appends the first `bits` bits of `words`, a word at a time: the same as pushing the values
    /// that are in them one by one, and much faster.
    fn append(&mut self, words: &[u32], bits: usize) {
        let (whole, rest) = (bits / 32, bits % 32);
        let shift = self.bits % 32;
        if shift == 0 {
            self.words.extend_from_slice(&words[..whole]);
        } else if whole > 0 {
            let mut last = self.words.pop().unwrap();
            self.words.extend(words[..whole].iter().map(|&word| {
                let full = last | (word << shift);
                last = word >> (32 - shift);
                full
            }));
            self.words.push(last);
        }
        self.bits += whole * 32;
        if rest != 0 {
            self.push(words[whole], rest as u32);
        }
    }
}

/// The `width` bits of `words` from the bit `at` on. The caller has checked that they are there.
fn read_bits(words: &[u32], at: usize, width: u32) -> u32 {
    if width == 0 {
        return 0;
    }
    let (word, shift) = (at / 32, at % 32);
    let mut value = u64::from(words[word]) >> shift;
    if shift + width as usize > 32 {
        value |= u64::from(words[word + 1]) << (32 - shift);
    }
    (value & ((1u64 << width) - 1)) as u32
}

/// The bits a channel with values `0..=range` needs.
fn bits_for(range: u32) -> u32 {
    u32::BITS - range.leading_zeros()
}

/// A leaf of the BVH: its clusters, and the sphere and error they are replaced at.
#[derive(Clone, Copy)]
struct Leaf {
    first: u32,
    count: u32,
    sphere: [u32; 4],
    error: f32,
}

/// The leaves of the BVH in the order of their clusters, which they cover once each.
fn leaves(bvh: &[BvhNode], clusters: usize) -> Result<Vec<Leaf>, Error> {
    let mut leaves = Vec::new();
    for (index, node) in bvh.iter().enumerate() {
        for i in 0..node.child_counts.len() {
            let child = node.aabbs[i].child_offset;
            match node.child_counts[i] {
                0 => {}
                u8::MAX => {
                    // Children come after their parent, so walking the tree ends.
                    if child as usize <= index || child as usize >= bvh.len() {
                        return Err(Error::Damaged("a BVH child is out of place"));
                    }
                }
                count => leaves.push(Leaf {
                    first: child,
                    count: u32::from(count),
                    sphere: sphere_bits(&node.lod_bounds[i]),
                    error: node.aabbs[i].error,
                }),
            }
        }
    }
    leaves.sort_unstable_by_key(|leaf| leaf.first);
    let mut next = 0u64;
    for leaf in &leaves {
        if u64::from(leaf.first) != next {
            return Err(Error::Damaged("the groups do not cover the clusters"));
        }
        next += u64::from(leaf.count);
    }
    if next != clusters as u64 {
        return Err(Error::Damaged("the groups do not cover the clusters"));
    }
    Ok(leaves)
}

fn sphere_bits(sphere: &super::asset::MeshletBoundingSphere) -> [u32; 4] {
    let [x, y, z] = sphere.center.to_array().map(f32::to_bits);
    [x, y, z, sphere.radius.to_bits()]
}

/// The half-octave band of an error, coarser bands first: `floor(-2 * log2(error))`, without a
/// logarithm, whose last bit differs between machines.
fn error_band(error: f32) -> i32 {
    if error >= f32::MAX {
        return i32::MIN;
    }
    if error <= 0.0 {
        return i32::MAX;
    }
    let squared = f64::from(error) * f64::from(error);
    let bits = squared.to_bits();
    let exponent = (bits >> 52) as i32 - 1023;
    let above = bits & ((1 << 52) - 1) != 0;
    -(exponent + i32::from(above))
}

/// Where a point lies along a Morton curve through the box.
fn morton(point: [f32; 3], aabb: &MeshletAabb) -> u32 {
    let mut code = 0;
    for axis in 0..3 {
        let extent = 2.0 * aabb.half_extent[axis];
        let along = (point[axis] - (aabb.center[axis] - aabb.half_extent[axis])) / extent;
        // A flat box (or a point outside it) stays at the ends.
        let cell = (along * 1023.0).clamp(0.0, 1023.0) as u32;
        for bit in 0..10 {
            code |= ((cell >> bit) & 1) << (3 * bit + axis as u32);
        }
    }
    code
}

/// What is loaded as one: groups, their size, and the units they need.
#[derive(Default)]
struct Unit {
    groups: Vec<usize>,
    bytes: usize,
    error: f32,
    center: [f32; 3],
    parents: Vec<usize>,
}

/// `unit` and all it needs that `taken` does not hold yet, parents before children.
fn with_parents(units: &[Unit], unit: usize, taken: &[bool]) -> Vec<usize> {
    let mut list = Vec::new();
    let mut listed = vec![false; units.len()];
    let mut walk = vec![(unit, 0)];
    listed[unit] = true;
    while let Some(&(node, next)) = walk.last() {
        if taken[node] {
            walk.pop();
            continue;
        }
        if let Some(&parent) = units[node].parents.get(next) {
            walk.last_mut().unwrap().1 += 1;
            if !listed[parent] {
                listed[parent] = true;
                walk.push((parent, 0));
            }
            continue;
        }
        walk.pop();
        list.push(node);
    }
    list
}

impl PagedMeshletMesh {
    /// Lays out the pages of a mesh: the one way there is to do it, for a fresh build as for a file
    /// of format 3, which give the same bytes.
    pub fn lay_out(mesh: &FlatMeshletMesh) -> Result<Self, Error> {
        let count = mesh.meshlets.len();
        if mesh.meshlet_cull_data.len() != count
            || mesh.vertex_normals.len() != mesh.vertex_uvs.len()
        {
            return Err(Error::Damaged("the parts of the mesh do not fit together"));
        }
        let leaves = leaves(&mesh.bvh, count)?;
        let exponent = uv_exponent(&mesh.vertex_uvs);

        // The records of the clusters; where their payload goes is decided below.
        let mut clusters = Vec::with_capacity(count);
        for meshlet in mesh.meshlets.iter() {
            clusters.push(paged_cluster(mesh, meshlet, exponent)?);
        }

        // Residency units: groups with one sphere and error are one, as a cluster made from any of
        // them cannot tell them apart.
        let mut keys = BTreeMap::new();
        let unit_of_leaf: Vec<u32> = leaves
            .iter()
            .map(|leaf| {
                let next = keys.len() as u32;
                *keys
                    .entry((leaf.sphere, leaf.error.to_bits()))
                    .or_insert(next)
            })
            .collect();
        // Which unit each coarser cluster was made from. A group's sphere and error are copied bit
        // for bit into the clusters made from it. A cluster without an error is of the finest level,
        // unless a group has its key; then it replaces that group losslessly.
        let mut own = vec![NONE; count];
        for (leaf, &unit) in leaves.iter().zip(&unit_of_leaf) {
            own[leaf.first as usize..(leaf.first + leaf.count) as usize].fill(unit);
        }
        let sources = mesh
            .meshlet_cull_data
            .iter()
            .zip(own)
            .map(|(cull, own)| {
                let finest = cull.aabb.error <= 0.0;
                let key = (
                    sphere_bits(&cull.lod_group_sphere),
                    cull.aabb.error.to_bits(),
                );
                match keys.get(&key) {
                    Some(&unit) if !(finest && unit == own) => Ok(unit),
                    _ if finest => Ok(NONE),
                    _ => Err(Error::Damaged("a cluster was made from no group")),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut units: Vec<Unit> = keys.iter().map(|_| Unit::default()).collect();
        for (group, (leaf, &unit)) in leaves.iter().zip(&unit_of_leaf).enumerate() {
            let unit = &mut units[unit as usize];
            if unit.groups.is_empty() {
                let [x, y, z, _] = leaf.sphere.map(f32::from_bits);
                unit.center = [x, y, z];
                unit.error = leaf.error;
            }
            unit.error = unit.error.max(leaf.error);
            unit.groups.push(group);
            unit.bytes += clusters[leaf.first as usize..(leaf.first + leaf.count) as usize]
                .iter()
                .map(|c| c.payload_words() * 4)
                .sum::<usize>();
        }
        // Parents never lead back to their children: errors only grow upwards, and groups with one
        // error and sphere are one unit.
        for (leaf, &unit) in leaves.iter().zip(&unit_of_leaf) {
            for &source in &sources[leaf.first as usize..(leaf.first + leaf.count) as usize] {
                if source != NONE && source != unit {
                    units[source as usize].parents.push(unit as usize);
                }
            }
        }
        for unit in &mut units {
            unit.parents.sort_unstable();
            unit.parents.dedup();
        }

        // The root block: everything of a small mesh; else what has no coarser level, then the
        // coarsest groups while they fit, and what is too large for a page.
        let mut in_root = vec![false; units.len()];
        let mut root_units = Vec::new();
        let mut root_bytes = 0;
        let mut take = |list: Vec<usize>, in_root: &mut Vec<bool>, bytes: &mut usize| {
            for unit in list {
                in_root[unit] = true;
                *bytes += units[unit].bytes;
                root_units.push(unit);
            }
        };
        let total: usize = units.iter().map(|u| u.bytes).sum();
        let mut by_error: Vec<usize> = (0..units.len()).collect();
        by_error.sort_by(|&a, &b| units[b].error.total_cmp(&units[a].error));
        for &unit in &by_error {
            let required = total <= ROOT_BYTES
                || units[unit].error >= f32::MAX
                || units[unit].bytes > PAGE_BYTES;
            if required && !in_root[unit] {
                take(
                    with_parents(&units, unit, &in_root),
                    &mut in_root,
                    &mut root_bytes,
                );
            }
        }
        for &unit in &by_error {
            if in_root[unit] {
                continue;
            }
            let list = with_parents(&units, unit, &in_root);
            let bytes: usize = list.iter().map(|&u| units[u].bytes).sum();
            if root_bytes + bytes > ROOT_BYTES {
                break;
            }
            take(list, &mut in_root, &mut root_bytes);
        }

        // The pages: the rest by band of error and place, with every parent before its children.
        let mut order: Vec<usize> = (0..units.len()).filter(|&u| !in_root[u]).collect();
        order.sort_by_cached_key(|&u| {
            (
                error_band(units[u].error),
                morton(units[u].center, &mesh.aabb),
                units[u].groups[0],
            )
        });
        let mut placed = in_root.clone();
        let mut pages_of_units: Vec<Vec<usize>> = Vec::new();
        let mut page_bytes = 0;
        for &unit in &order {
            for unit in with_parents(&units, unit, &placed) {
                placed[unit] = true;
                if pages_of_units.is_empty() || page_bytes + units[unit].bytes > PAGE_BYTES {
                    pages_of_units.push(Vec::new());
                    page_bytes = 0;
                }
                page_bytes += units[unit].bytes;
                pages_of_units.last_mut().unwrap().push(unit);
            }
        }
        let mut page_of_unit = vec![NONE; units.len()];
        for (page, members) in pages_of_units.iter().enumerate() {
            for &unit in members {
                page_of_unit[unit] = page as u32;
            }
        }

        // Write the blocks.
        let mut groups = Vec::with_capacity(leaves.len());
        let mut write = |members: &[usize], page: u32, block: &mut Vec<u32>| -> Result<(), Error> {
            let start = block.len();
            for &unit in members {
                for &group in &units[unit].groups {
                    let leaf = &leaves[group];
                    groups.push(PageGroup {
                        page,
                        first_cluster: leaf.first,
                        cluster_count: leaf.count,
                        parent_error: leaf.error,
                        unit: unit as u32,
                    });
                    for id in leaf.first as usize..(leaf.first + leaf.count) as usize {
                        clusters[id].payload_word = (block.len() - start) as u32;
                        pack_payload(mesh, &mesh.meshlets[id], &clusters[id], block)?;
                    }
                }
            }
            Ok(())
        };
        let mut root = Vec::new();
        write(&root_units, NONE, &mut root)?;
        let mut page_words = Vec::new();
        let mut pages = Vec::with_capacity(pages_of_units.len());
        let mut parents = Vec::new();
        let mut first_group = root_units
            .iter()
            .map(|&u| units[u].groups.len())
            .sum::<usize>();
        for (index, members) in pages_of_units.iter().enumerate() {
            let first_word = page_words.len();
            write(members, index as u32, &mut page_words)?;
            let mut needs: Vec<u32> = members
                .iter()
                .flat_map(|&unit| &units[unit].parents)
                .map(|&parent| page_of_unit[parent])
                .filter(|&page| page != NONE && page != index as u32)
                .collect();
            needs.sort_unstable();
            needs.dedup();
            let group_count = members
                .iter()
                .map(|&u| units[u].groups.len())
                .sum::<usize>();
            pages.push(Page {
                first_word: first_word as u32,
                words: (page_words.len() - first_word) as u32,
                first_group: first_group as u32,
                group_count: group_count as u32,
                first_parent: parents.len() as u32,
                parent_count: needs.len() as u32,
                checksum: meshlet_page_checksum(&page_words[first_word..]),
            });
            first_group += group_count;
            parents.extend(needs);
        }

        Ok(Self {
            aabb: mesh.aabb,
            bvh_depth: mesh.bvh_depth,
            bvh: mesh.bvh.to_vec(),
            cull_data: mesh.meshlet_cull_data.to_vec(),
            clusters,
            sources,
            groups,
            pages,
            parents,
            root,
            page_words,
            without_pages: false,
        })
    }

    /// The payload block of a group, checked to lie within the pages section.
    fn block(&self, group: &PageGroup) -> Result<&[u32], Error> {
        if group.page == NONE {
            return Ok(&self.root);
        }
        let page = self
            .pages
            .get(group.page as usize)
            .ok_or(Error::Damaged("a group names a page there is not"))?;
        self.page_words
            .get(page.first_word as usize..)
            .and_then(|rest| rest.get(..page.words as usize))
            .ok_or(Error::Damaged("a page reaches past the pages"))
    }

    /// What the renderer relies on, so that a damaged file is an error at load and not a panic or a
    /// hole later: every cluster lies in one group, every group is a leaf of the BVH and lies with
    /// its payload inside the root block or its page, and a page lists every page that its groups'
    /// parents lie on, all of them before it.
    pub fn validate(&self) -> Result<(), Error> {
        let count = self.clusters.len();
        if self.cull_data.len() != count || self.sources.len() != count {
            return Err(Error::Damaged("the tables do not fit together"));
        }
        let leaves = leaves(&self.bvh, count)?;

        let mut next_word = 0u64;
        for (index, page) in self.pages.iter().enumerate() {
            if u64::from(page.first_word) != next_word || page.words as usize > PAGE_BYTES / 4 {
                return Err(Error::Damaged("the pages do not follow each other"));
            }
            next_word += u64::from(page.words);
            let parents = self
                .parents
                .get(page.first_parent as usize..)
                .and_then(|rest| rest.get(..page.parent_count as usize))
                .ok_or(Error::Damaged("a page names parents there are not"))?;
            if parents.iter().any(|&parent| parent as usize >= index) {
                return Err(Error::Damaged("a page comes before one it needs"));
            }
        }
        if !self.without_pages && next_word != self.page_words.len() as u64 {
            return Err(Error::Damaged("the pages do not fill their section"));
        }

        // Each group is a leaf, and each leaf a group.
        if self.groups.len() != leaves.len() {
            return Err(Error::Damaged("the groups are not those of the BVH"));
        }
        let mut grouped = vec![false; count];
        let mut unit_pages = BTreeMap::new();
        for group in &self.groups {
            let leaf = leaves
                .binary_search_by_key(&group.first_cluster, |leaf| leaf.first)
                .map_err(|_| Error::Damaged("a group begins at no leaf"))?;
            if leaves[leaf].count != group.cluster_count || group.unit == NONE {
                return Err(Error::Damaged("a group is not its leaf"));
            }
            if *unit_pages.entry(group.unit).or_insert(group.page) != group.page {
                return Err(Error::Damaged("a unit lies on two pages"));
            }
            // A page left in the file is not there to look into: its length has to do.
            let (block, length) = if self.without_pages && group.page != NONE {
                let page = self
                    .pages
                    .get(group.page as usize)
                    .ok_or(Error::Damaged("a group names a page there is not"))?;
                (None, page.words as usize)
            } else {
                let block = self.block(group)?;
                (Some(block), block.len())
            };
            let clusters = group.first_cluster as usize..;
            for (cluster, seen) in self.clusters[clusters.clone()]
                .iter()
                .zip(&mut grouped[clusters])
                .take(group.cluster_count as usize)
            {
                if core::mem::replace(seen, true) {
                    return Err(Error::Damaged("two groups share a cluster"));
                }
                let end = cluster.payload_word as usize + cluster.payload_words();
                if end > length {
                    return Err(Error::Damaged("a cluster reaches past its block"));
                }
                if cluster.uv_exponent() > UV_EXPONENT
                    || cluster.position_bits.iter().any(|&width| width > 32)
                {
                    return Err(Error::Damaged("a cluster's widths are out of range"));
                }
                let Some(block) = block else { continue };
                let index_words = cluster.part_words()[3];
                let bytes: &[u8] = bytemuck::cast_slice(&block[end - index_words..end]);
                if bytes[..cluster.triangle_count() * 3]
                    .iter()
                    .any(|&i| usize::from(i) >= cluster.vertex_count())
                {
                    return Err(Error::Damaged("a triangle names a vertex there is not"));
                }
            }
        }

        // A coarser cluster is drawn while its source is not: the source's page needs the cluster's.
        for group in &self.groups {
            let first = group.first_cluster as usize;
            for &source in &self.sources[first..first + group.cluster_count as usize] {
                if source == NONE || source == group.unit {
                    continue;
                }
                let &page = unit_pages
                    .get(&source)
                    .ok_or(Error::Damaged("a cluster was made from no group"))?;
                let listed = group.page == NONE
                    || page == group.page
                    || (page != NONE && {
                        let page = &self.pages[page as usize];
                        self.parents[page.first_parent as usize..][..page.parent_count as usize]
                            .contains(&group.page)
                    });
                if !listed || (page == NONE && group.page != NONE) {
                    return Err(Error::Damaged("a page does not list a page it needs"));
                }
            }
        }
        Ok(())
    }

    /// Everything unpacked into flat arrays, the payload in the order of the clusters.
    pub fn to_flat(&self) -> Result<FlatMeshletMesh, Error> {
        if self.without_pages {
            return Err(Error::PagesLeftOut);
        }
        let count = self.clusters.len();
        if self.cull_data.len() != count || self.sources.len() != count {
            return Err(Error::Damaged("the tables do not fit together"));
        }
        // Where each cluster's payload is.
        let mut payloads: Vec<Option<&[u32]>> = vec![None; count];
        for group in &self.groups {
            let block = self.block(group)?;
            let first = group.first_cluster as usize;
            let range = first..first.saturating_add(group.cluster_count as usize);
            let (clusters, slots) = self
                .clusters
                .get(range.clone())
                .zip(payloads.get_mut(range))
                .ok_or(Error::Damaged("a group names a cluster there is not"))?;
            for (cluster, slot) in clusters.iter().zip(slots) {
                *slot = Some(
                    block
                        .get(cluster.payload_word as usize..)
                        .and_then(|rest| rest.get(..cluster.payload_words()))
                        .ok_or(Error::Damaged("a cluster reaches past its block"))?,
                );
            }
        }

        // How long the arrays get, so that none of them grows on the way.
        let (mut position_words, mut vertex_count, mut index_bytes) = (0, 0, 0);
        for cluster in &self.clusters {
            position_words += cluster.part_words()[0];
            vertex_count += cluster.vertex_count();
            index_bytes += (cluster.triangle_count() * 3).next_multiple_of(4);
        }
        let mut positions = BitWriter::default();
        positions.words.reserve(position_words);
        let mut normals = Vec::with_capacity(vertex_count);
        let mut uvs: Vec<Vec2> = Vec::with_capacity(vertex_count);
        let mut indices = Vec::<u8>::with_capacity(index_bytes);
        let mut meshlets = Vec::with_capacity(count);
        for (cluster, payload) in self.clusters.iter().zip(payloads) {
            let payload = payload.ok_or(Error::Damaged("a cluster is in no group"))?;
            let vertices = cluster.vertex_count();
            let [position_words, normal_words, uv_words, _] = cluster.part_words();
            let (position_part, rest) = payload.split_at(position_words);
            let (normal_part, rest) = rest.split_at(normal_words);
            let (uv_part, index_part) = rest.split_at(uv_words);

            let too_large = Error::Damaged("the mesh is too large for 32-bit offsets");
            let meshlet = Meshlet {
                start_vertex_position_bit: u32::try_from(positions.bits).map_err(|_| too_large)?,
                start_vertex_attribute_id: normals.len() as u32,
                start_index_id: indices.len() as u32,
                vertex_count_minus_one: (vertices - 1) as u8,
                triangle_count: cluster.triangle_count() as u8,
                padding: 0,
                bits_per_vertex_position_channel_x: cluster.position_bits[0],
                bits_per_vertex_position_channel_y: cluster.position_bits[1],
                bits_per_vertex_position_channel_z: cluster.position_bits[2],
                vertex_position_quantization_factor: cluster.position_factor,
                min_vertex_position_channel_x: cluster.min_position[0],
                min_vertex_position_channel_y: cluster.min_position[1],
                min_vertex_position_channel_z: cluster.min_position[2],
            };
            meshlets.push(meshlet);

            // The positions are packed in the page as in the flat mesh.
            let widths = cluster.position_bits.map(usize::from);
            if widths.iter().any(|&width| width > 32) {
                return Err(Error::Damaged("a position is wider than a word"));
            }
            positions.append(position_part, widths.iter().sum::<usize>() * vertices);
            normals.extend_from_slice(normal_part);

            let exponent = cluster.uv_exponent();
            if exponent > UV_EXPONENT {
                return Err(Error::Damaged("a UV grid finer than any written"));
            }
            unpack_uvs(cluster, exponent, uv_part, &mut uvs);

            let bytes: &[u8] = bytemuck::cast_slice(index_part);
            let corners = &bytes[..cluster.triangle_count() * 3];
            if corners.iter().any(|&i| usize::from(i) >= vertices) {
                return Err(Error::Damaged("a triangle names a vertex there is not"));
            }
            indices.extend_from_slice(corners);
            // Whole words per cluster, as the builder pads them.
            indices.resize(indices.len().next_multiple_of(4), 0);
        }

        leaves(&self.bvh, count)?;
        Ok(FlatMeshletMesh {
            vertex_positions: positions.words.into(),
            vertex_normals: normals.into(),
            vertex_uvs: uvs.into(),
            indices: indices.into(),
            bvh: self.bvh.clone().into(),
            meshlets: meshlets.into(),
            meshlet_cull_data: self.cull_data.clone().into(),
            aabb: self.aabb,
            bvh_depth: self.bvh_depth,
        })
    }

    /// Writes what follows the magic number and the version: the header, the tables as one LZ4
    /// frame, the root block and the pages.
    pub fn write(&self, out: &mut Vec<u8>) -> Result<(), Error> {
        if self.without_pages {
            return Err(Error::PagesLeftOut);
        }
        let info = FrameInfo::new().content_checksum(true);
        let mut tables = FrameEncoder::with_frame_info(info, Vec::new());
        write_slice(&self.bvh, &mut tables)?;
        write_slice(&self.cull_data, &mut tables)?;
        write_slice(&self.clusters, &mut tables)?;
        write_slice(&self.sources, &mut tables)?;
        write_slice(&self.groups, &mut tables)?;
        write_slice(&self.pages, &mut tables)?;
        write_slice(&self.parents, &mut tables)?;
        let tables = tables.finish()?;

        let length = |len: usize| {
            u32::try_from(len).map_err(|_| Error::Damaged("the mesh is too large for one file"))
        };
        let header = Header {
            aabb: self.aabb,
            bvh_depth: self.bvh_depth,
            table_bytes: length(tables.len())?,
            root_words: length(self.root.len())?,
            page_words: length(self.page_words.len())?,
            root_checksum: meshlet_page_checksum(&self.root),
        };
        out.write_all(bytemuck::bytes_of(&header))?;
        out.write_all(&tables)?;
        out.write_all(bytemuck::cast_slice(&self.root))?;
        out.write_all(bytemuck::cast_slice(&self.page_words))?;
        Ok(())
    }

    /// Reads what [`Self::write`] wrote, and nothing less or more.
    pub fn read(bytes: &[u8]) -> Result<Self, Error> {
        let header = read_header(bytes)?;
        let before = length_of(&header);
        if before + u64::from(header.page_words) * 4 != bytes.len() as u64 {
            return Err(Error::Damaged("the file is not as long as it says"));
        }
        let (start, pages) = bytes.split_at(before as usize);
        let mut mesh = Self::read_without_pages(start)?;
        mesh.page_words = bytemuck::pod_collect_to_vec(pages);
        mesh.without_pages = false;
        for page in &mesh.pages {
            let words = mesh
                .page_words
                .get(page.first_word as usize..)
                .and_then(|rest| rest.get(..page.words as usize));
            if words.map(meshlet_page_checksum) != Some(page.checksum) {
                return Err(Error::Damaged("a page does not have its checksum"));
            }
        }
        Ok(mesh)
    }

    /// Reads the header, the tables and the root block: `bytes` is what [`Self::write`] wrote up to the
    /// pages, [`length_before_pages`] long.
    pub fn read_without_pages(bytes: &[u8]) -> Result<Self, Error> {
        let header = read_header(bytes)?;
        if length_of(&header) != bytes.len() as u64 {
            return Err(Error::Damaged("the file is cut short"));
        }
        let rest = &bytes[size_of::<Header>()..];
        let (tables, root) = rest.split_at(header.table_bytes as usize);

        let mut tables = FrameDecoder::new(tables);
        let mesh = Self {
            aabb: header.aabb,
            bvh_depth: header.bvh_depth,
            bvh: read_slice(&mut tables)?,
            cull_data: read_slice(&mut tables)?,
            clusters: read_slice(&mut tables)?,
            sources: read_slice(&mut tables)?,
            groups: read_slice(&mut tables)?,
            pages: read_slice(&mut tables)?,
            parents: read_slice(&mut tables)?,
            root: bytemuck::pod_collect_to_vec(root),
            page_words: Vec::new(),
            without_pages: true,
        };
        if meshlet_page_checksum(&mesh.root) != header.root_checksum {
            return Err(Error::Damaged("the root block does not have its checksum"));
        }
        // The frame ends here, and its checksum holds.
        if tables.read(&mut [0])? != 0 {
            return Err(Error::Damaged("the tables are longer than their contents"));
        }
        // What the pages section of the file holds is what the page table says.
        let words: u64 = mesh.pages.iter().map(|page| u64::from(page.words)).sum();
        if words != u64::from(header.page_words) {
            return Err(Error::Damaged("the pages do not fill their section"));
        }
        Ok(mesh)
    }
}

fn read_header(bytes: &[u8]) -> Result<Header, Error> {
    let bytes = bytes
        .get(..size_of::<Header>())
        .ok_or(Error::Damaged("the file is cut short"))?;
    Ok(bytemuck::pod_read_unaligned(bytes))
}

/// Header, tables and root block, in bytes.
fn length_of(header: &Header) -> u64 {
    size_of::<Header>() as u64 + u64::from(header.table_bytes) + u64::from(header.root_words) * 4
}

/// The bytes of a file of format 5 from the version's end to the pages, from the header at the start
/// of `bytes`.
pub(crate) fn length_before_pages(bytes: &[u8]) -> Option<u64> {
    Some(length_of(&read_header(bytes).ok()?))
}

/// What a file of format 5 says before its tables.
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
struct Header {
    aabb: MeshletAabb,
    bvh_depth: u32,
    table_bytes: u32,
    root_words: u32,
    page_words: u32,
    root_checksum: u32,
}

/// The record of a meshlet of a flat mesh, with the widths of its UVs on the grid.
fn paged_cluster(
    mesh: &FlatMeshletMesh,
    meshlet: &Meshlet,
    exponent: u32,
) -> Result<PagedCluster, Error> {
    let vertices = usize::from(meshlet.vertex_count_minus_one) + 1;
    let uvs = mesh
        .vertex_uvs
        .get(meshlet.start_vertex_attribute_id as usize..)
        .and_then(|rest| rest.get(..vertices))
        .ok_or(Error::Damaged("a cluster reaches past the vertices"))?;
    let [(min_u, bits_u), (min_v, bits_v)] = [0, 1].map(|channel| {
        let values = uvs.iter().map(|uv| quantize(uv[channel], exponent));
        let min = values.clone().min().unwrap_or(0);
        let max = values.max().unwrap_or(0);
        (min, bits_for(max.wrapping_sub(min) as u32))
    });
    if bits_u > 31 || bits_v > 31 {
        return Err(Error::Damaged("a UV range does not fit its grid"));
    }
    Ok(PagedCluster {
        payload_word: 0,
        min_u,
        min_v,
        counts_and_uv: u32::from(meshlet.vertex_count_minus_one)
            | u32::from(meshlet.triangle_count) << 8
            | bits_u << 16
            | bits_v << 21
            | exponent << 26,
        position_bits: [
            meshlet.bits_per_vertex_position_channel_x,
            meshlet.bits_per_vertex_position_channel_y,
            meshlet.bits_per_vertex_position_channel_z,
        ],
        position_factor: meshlet.vertex_position_quantization_factor,
        min_position: [
            meshlet.min_vertex_position_channel_x,
            meshlet.min_vertex_position_channel_y,
            meshlet.min_vertex_position_channel_z,
        ],
    })
}

/// Appends the payload of one meshlet of a flat mesh to a block.
fn pack_payload(
    mesh: &FlatMeshletMesh,
    meshlet: &Meshlet,
    cluster: &PagedCluster,
    block: &mut Vec<u32>,
) -> Result<(), Error> {
    let vertices = cluster.vertex_count();
    let past = Error::Damaged("a cluster reaches past the mesh's data");

    let widths = cluster.position_bits.map(u32::from);
    let start = meshlet.start_vertex_position_bit as usize;
    let bits = vertices * widths.iter().sum::<u32>() as usize;
    if widths.iter().any(|&w| w > 32) || start + bits > mesh.vertex_positions.len() * 32 {
        return Err(past);
    }
    let mut positions = BitWriter::default();
    let mut at = start;
    for _ in 0..vertices {
        for width in widths {
            positions.push(read_bits(&mesh.vertex_positions, at, width), width);
            at += width as usize;
        }
    }
    block.append(&mut positions.words);

    let first = meshlet.start_vertex_attribute_id as usize;
    let normals = mesh
        .vertex_normals
        .get(first..first + vertices)
        .ok_or(Error::Damaged("a cluster reaches past the vertices"))?;
    block.extend_from_slice(normals);

    let exponent = cluster.uv_exponent();
    let mut uvs = BitWriter::default();
    for uv in &mesh.vertex_uvs[first..first + vertices] {
        for (channel, min) in [cluster.min_u, cluster.min_v].into_iter().enumerate() {
            let offset = quantize(uv[channel], exponent).wrapping_sub(min) as u32;
            uvs.push(offset, cluster.uv_bits()[channel]);
        }
    }
    block.append(&mut uvs.words);

    let first = meshlet.start_index_id as usize;
    let corners = mesh
        .indices
        .get(first..first + cluster.triangle_count() * 3)
        .ok_or(Error::Damaged("a cluster reaches past the indices"))?;
    block.extend(corners.chunks(4).map(|chunk| {
        let mut word = [0; 4];
        word[..chunk.len()].copy_from_slice(chunk);
        u32::from_le_bytes(word)
    }));
    Ok(())
}

#[cfg(all(test, feature = "meshlet_processor"))]
pub(super) mod tests {
    use super::*;
    use crate::meshlet::MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR as FACTOR;
    use crate::meshlet::{meshlet_mesh_pages_offset, MeshletMesh};
    use bevy_asset::RenderAssetUsages;
    use bevy_math::ops;
    use bevy_mesh::{Indices, Mesh};
    use bevy_render::render_resource::PrimitiveTopology;
    use std::sync::LazyLock;

    /// A bumpy square of `side` x `side` cells, `size` metres wide.
    pub(crate) fn terrain(side: u32, size: f32) -> FlatMeshletMesh {
        let step = size / side as f32;
        let (mut positions, mut normals, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
        for z in 0..=side {
            for x in 0..=side {
                let (px, pz) = (x as f32 * step, z as f32 * step);
                let height =
                    ops::sin(px * 1.7) * ops::cos(pz * 1.3) + 0.15 * ops::sin(px * 11.0 + pz * 7.0);
                positions.push([px, height, pz]);
                normals.push([0.0, 1.0, 0.0]);
                uvs.push([px / 3.0, pz / 3.0]);
            }
        }
        let mut indices = Vec::new();
        for z in 0..side {
            for x in 0..side {
                let a = z * (side + 1) + x;
                let b = a + side + 1;
                indices.extend([a, b, a + 1, a + 1, b, b + 1]);
            }
        }
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices));
        bevy_tasks::AsyncComputeTaskPool::get_or_init(Default::default);
        MeshletMesh::from_mesh(&mesh, FACTOR).unwrap().flat()
    }

    /// Large enough for a root block and several pages.
    static LARGE: LazyLock<FlatMeshletMesh> = LazyLock::new(|| terrain(220, 40.0));
    static SMALL: LazyLock<FlatMeshletMesh> = LazyLock::new(|| terrain(32, 6.0));

    pub(crate) fn large() -> PagedMeshletMesh {
        let paged = PagedMeshletMesh::lay_out(&LARGE).unwrap();
        assert!(paged.pages.len() >= 4, "only {} pages", paged.pages.len());
        paged
    }

    /// The file format 3 of a mesh, as the version before wrote it.
    fn flat_file(mesh: &FlatMeshletMesh) -> Vec<u8> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1717551717668u64.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        bytes.extend_from_slice(bytemuck::bytes_of(&mesh.aabb));
        bytes.extend_from_slice(&mesh.bvh_depth.to_le_bytes());
        let mut frame = FrameEncoder::new(bytes);
        write_slice(&mesh.vertex_positions, &mut frame).unwrap();
        write_slice(&mesh.vertex_normals, &mut frame).unwrap();
        write_slice(&mesh.vertex_uvs, &mut frame).unwrap();
        write_slice(&mesh.indices, &mut frame).unwrap();
        write_slice(&mesh.bvh, &mut frame).unwrap();
        write_slice(&mesh.meshlets, &mut frame).unwrap();
        write_slice(&mesh.meshlet_cull_data, &mut frame).unwrap();
        frame.finish().unwrap()
    }

    /// Everything a cluster draws: per corner its position bits, normal and UV.
    fn corners(mesh: &FlatMeshletMesh, meshlet: &Meshlet) -> (Vec<[u32; 4]>, Vec<Vec2>) {
        let widths = [
            meshlet.bits_per_vertex_position_channel_x,
            meshlet.bits_per_vertex_position_channel_y,
            meshlet.bits_per_vertex_position_channel_z,
        ]
        .map(u32::from);
        let stride = widths.iter().sum::<u32>() as usize;
        let first = meshlet.start_index_id as usize;
        mesh.indices[first..first + usize::from(meshlet.triangle_count) * 3]
            .iter()
            .map(|&i| {
                let mut at = meshlet.start_vertex_position_bit as usize + usize::from(i) * stride;
                let [x, y, z] = widths.map(|width| {
                    let value = read_bits(&mesh.vertex_positions, at, width);
                    at += width as usize;
                    value
                });
                let vertex = meshlet.start_vertex_attribute_id as usize + usize::from(i);
                (
                    [x, y, z, mesh.vertex_normals[vertex]],
                    mesh.vertex_uvs[vertex],
                )
            })
            .unzip()
    }

    /// The file format 5 of a freshly built mesh.
    fn file(mesh: &FlatMeshletMesh) -> Vec<u8> {
        MeshletMesh::from_flat(mesh)
            .unwrap()
            .to_file_bytes()
            .unwrap()
    }

    fn cluster_range(group: &PageGroup) -> core::ops::Range<usize> {
        group.first_cluster as usize..(group.first_cluster + group.cluster_count) as usize
    }

    #[test]
    fn appending_bits_is_pushing_their_values() {
        let values: Vec<(u32, u32)> = (0..200u32)
            .map(|i| (i.wrapping_mul(0x9e37_79b9), 1 + (i * 7) % 32))
            .collect();
        for (start, end) in [(0, 200), (1, 1), (3, 4), (5, 60), (17, 200)] {
            let mut part = BitWriter::default();
            for &(value, width) in &values[start..end] {
                part.push(value, width);
            }
            let (mut one_by_one, mut appended) = (BitWriter::default(), BitWriter::default());
            for &(value, width) in &values[..start] {
                one_by_one.push(value, width);
                appended.push(value, width);
            }
            for &(value, width) in &values[start..end] {
                one_by_one.push(value, width);
            }
            appended.append(&part.words, part.bits);
            assert_eq!(appended.words, one_by_one.words, "{start}..{end}");
            assert_eq!(appended.bits, one_by_one.bits);
        }
    }

    #[test]
    fn every_group_lies_in_one_page_or_the_root_block() {
        let paged = large();
        let mut seen = vec![0; paged.clusters.len()];
        for group in &paged.groups {
            cluster_range(group).for_each(|c| seen[c] += 1);
        }
        assert!(seen.iter().all(|&n| n == 1));
        let mut next = paged.groups.iter().take_while(|g| g.page == NONE).count();
        assert!(next > 0, "no group in the root block");
        for (index, page) in paged.pages.iter().enumerate() {
            assert_eq!(page.first_group as usize, next);
            next += page.group_count as usize;
            for group in &paged.groups[page.first_group as usize..next] {
                assert_eq!(group.page as usize, index);
            }
        }
        assert_eq!(next, paged.groups.len());
    }

    #[test]
    fn no_page_is_above_128_kib() {
        let paged = large();
        for page in &paged.pages {
            assert!(
                page.words as usize * 4 <= PAGE_BYTES,
                "{} words",
                page.words
            );
        }
    }

    #[test]
    fn the_root_block_holds_what_has_no_coarser_level_up_to_512_kib() {
        let paged = large();
        for group in &paged.groups {
            if group.parent_error == f32::MAX {
                assert_eq!(group.page, NONE);
            }
        }
        let bytes = paged.root.len() * 4;
        assert!(
            bytes <= ROOT_BYTES && bytes > ROOT_BYTES - PAGE_BYTES,
            "{bytes}"
        );

        let small = PagedMeshletMesh::lay_out(&SMALL).unwrap();
        assert!(small.pages.is_empty() && small.page_words.is_empty());
    }

    #[test]
    fn a_page_lists_every_page_its_groups_need() {
        let paged = large();
        let mut needs = 0;
        for parent in &paged.groups {
            for c in cluster_range(parent) {
                let source = paged.sources[c];
                if source == NONE || source == parent.unit {
                    continue;
                }
                for child in paged.groups.iter().filter(|g| g.unit == source) {
                    if child.page == NONE {
                        assert_eq!(parent.page, NONE, "the root block needs a page");
                    } else if parent.page != NONE && parent.page != child.page {
                        let page = &paged.pages[child.page as usize];
                        let list = &paged.parents[page.first_parent as usize..]
                            [..page.parent_count as usize];
                        assert!(
                            list.contains(&parent.page),
                            "{list:?} lacks {}",
                            parent.page
                        );
                        assert!(parent.page < child.page, "a parent after its child");
                        needs += 1;
                    }
                }
            }
        }
        assert!(needs > 0);
    }

    #[test]
    fn a_coarser_cluster_names_the_group_it_replaces() {
        let paged = large();
        for (c, cull) in paged.cull_data.iter().enumerate() {
            if cull.aabb.error > 0.0 {
                let source = paged.sources[c];
                assert!(paged
                    .groups
                    .iter()
                    .any(|g| g.unit == source && g.parent_error == cull.aabb.error));
            }
        }
        assert!(paged.sources.iter().any(|&s| s != NONE));
    }

    #[test]
    fn groups_with_one_sphere_and_error_are_loaded_as_one() {
        // Give one group the key of another, as the builder now and then does.
        let mut bvh = LARGE.bvh.to_vec();
        let mut cull = LARGE.meshlet_cull_data.to_vec();
        let mut picked = Vec::new();
        for (n, node) in bvh.iter().enumerate() {
            for i in 0..8 {
                if node.child_counts[i] != 0
                    && node.child_counts[i] != u8::MAX
                    && node.aabbs[i].error < f32::MAX
                {
                    picked.push((n, i));
                }
            }
        }
        let (a, b) = (picked[0], picked[picked.len() / 2]);
        let (sphere, error) = (bvh[a.0].lod_bounds[a.1], bvh[a.0].aabbs[a.1].error);
        let old = (
            sphere_bits(&bvh[b.0].lod_bounds[b.1]),
            bvh[b.0].aabbs[b.1].error,
        );
        bvh[b.0].lod_bounds[b.1] = sphere;
        bvh[b.0].aabbs[b.1].error = error;
        for cull in &mut cull {
            if (sphere_bits(&cull.lod_group_sphere), cull.aabb.error) == old {
                (cull.lod_group_sphere, cull.aabb.error) = (sphere, error);
            }
        }
        let first = [a, b].map(|(n, i)| bvh[n].aabbs[i].child_offset);
        let mut mesh = LARGE.clone();
        mesh.bvh = bvh.into();
        mesh.meshlet_cull_data = cull.into();

        let paged = PagedMeshletMesh::lay_out(&mesh).unwrap();

        let [a, b] = first.map(|f| *paged.groups.iter().find(|g| g.first_cluster == f).unwrap());
        assert_eq!((a.unit, a.page), (b.unit, b.page));
    }

    #[test]
    fn a_uv_is_at_most_half_a_grid_step_off_and_shared_vertices_stay_together() {
        let mut mesh = LARGE.clone();
        mesh.vertex_uvs = mesh
            .vertex_uvs
            .iter()
            .map(|&uv| uv * 1.234_567 - 3.3)
            .collect();

        let flat = PagedMeshletMesh::lay_out(&mesh).unwrap().to_flat().unwrap();

        let mut decoded = bevy_platform::collections::HashMap::<[u32; 2], Vec2>::default();
        for (&old, &new) in mesh.vertex_uvs.iter().zip(flat.vertex_uvs.iter()) {
            assert!(
                (old - new).abs().max_element() <= 1.0 / 131072.0 + 1e-6,
                "{old} {new}"
            );
            let first = *decoded
                .entry(old.to_array().map(f32::to_bits))
                .or_insert(new);
            assert_eq!(first, new);
        }
        assert!(decoded.len() < mesh.vertex_uvs.len(), "no vertex is shared");
    }

    #[test]
    fn the_uv_grid_is_coarser_only_for_uvs_that_do_not_fit() {
        assert_eq!(uv_exponent(&[Vec2::ZERO, Vec2::new(1.0, -8.0)]), 16);
        assert_eq!(uv_exponent(&[Vec2::ZERO, Vec2::new(100_000.0, 0.0)]), 14);
        assert_eq!(uv_exponent(&[Vec2::new(f32::NAN, f32::INFINITY)]), 16);
    }

    #[test]
    fn a_file_of_format_3_becomes_format_4_with_the_same_triangles() {
        // A file of the version before: UVs off the grid.
        let mut old = LARGE.clone();
        old.vertex_uvs = old.vertex_uvs.iter().map(|&uv| uv * 1.000_123).collect();
        let v3 = flat_file(&old);
        assert_eq!(super::super::meshlet_mesh_file_version(&v3), Some(3));

        let v4 = MeshletMesh::from_file_bytes(&v3)
            .unwrap()
            .to_file_bytes()
            .unwrap();
        let new = MeshletMesh::from_file_bytes(&v4).unwrap().flat();

        assert_eq!(super::super::meshlet_mesh_file_version(&v4), Some(5));
        assert_eq!(new.meshlets.len(), old.meshlets.len());
        for (a, b) in old.meshlets.iter().zip(new.meshlets.iter()) {
            let (old_corners, old_uvs) = corners(&old, a);
            let (new_corners, new_uvs) = corners(&new, b);
            assert_eq!(old_corners, new_corners);
            for (a, b) in old_uvs.iter().zip(&new_uvs) {
                assert!((*a - *b).abs().max_element() <= 1.0 / 131072.0 + 1e-6);
            }
        }
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&old.bvh),
            bytemuck::cast_slice::<_, u8>(&new.bvh)
        );
        assert_eq!(
            bytemuck::cast_slice::<_, u8>(&old.meshlet_cull_data),
            bytemuck::cast_slice::<_, u8>(&new.meshlet_cull_data)
        );
        // And once more gives the same file.
        assert!(
            MeshletMesh::from_flat(&new)
                .unwrap()
                .to_file_bytes()
                .unwrap()
                == v4
        );
    }

    #[test]
    fn a_converted_file_is_the_file_of_a_fresh_bake() {
        let converted = MeshletMesh::from_file_bytes(&flat_file(&LARGE))
            .unwrap()
            .to_file_bytes()
            .unwrap();
        assert!(converted == file(&LARGE));
    }

    #[test]
    fn a_cut_or_damaged_file_is_an_error_and_never_a_panic() {
        for file in [file(&SMALL), flat_file(&SMALL)] {
            let cuts = (0..64).chain((64..file.len() - 8).step_by(131));
            for length in cuts {
                assert!(
                    MeshletMesh::from_file_bytes(&file[..length]).is_err(),
                    "cut at {length} of {}",
                    file.len()
                );
            }
            for at in (0..96).chain((96..file.len()).step_by(61)) {
                let mut damaged = file.clone();
                damaged[at] ^= 0xa5;
                // Damage in the payload cannot be told; what reads must also unpack.
                if let Ok(mesh) = MeshletMesh::from_file_bytes(&damaged) {
                    mesh.flat();
                }
            }
        }
        let mut v4 = file(&SMALL);
        v4.push(0);
        assert!(
            MeshletMesh::from_file_bytes(&v4).is_err(),
            "one byte too many"
        );
        v4[8] = 9;
        assert!(matches!(
            MeshletMesh::from_file_bytes(&v4),
            Err(Error::WrongVersion { found: 9 })
        ));
    }

    #[test]
    fn one_flipped_bit_in_the_root_block_or_a_page_is_an_error() {
        let file = file(&LARGE);
        let paged = MeshletMesh::from_file_bytes(&file).unwrap();
        let pages = meshlet_mesh_pages_offset(&file[..64]).unwrap() as usize;
        let root = pages - paged.paged.root.len() * 4;
        assert!(paged.paged.pages.len() > 1);
        for at in [root, pages - 1, pages, file.len() - 1] {
            let mut damaged = file.clone();
            damaged[at] ^= 1;
            assert!(
                MeshletMesh::from_file_bytes(&damaged).is_err(),
                "byte {at} of {}",
                file.len()
            );
        }
    }

    #[test]
    fn the_pages_of_a_file_are_where_its_start_says() {
        let paged = MeshletMesh::from_flat(&LARGE).unwrap();
        let file = paged.to_file_bytes().unwrap();
        let offset = meshlet_mesh_pages_offset(&file[..64]).unwrap() as usize;
        assert_eq!(
            bytemuck::cast_slice::<u32, u8>(&paged.paged.page_words),
            &file[offset..]
        );
        assert_eq!(meshlet_mesh_pages_offset(&file[..20]), None);
        assert_eq!(meshlet_mesh_pages_offset(&flat_file(&LARGE)), None);
    }

    #[test]
    fn a_file_is_read_without_its_pages() {
        let whole = MeshletMesh::from_flat(&LARGE).unwrap();
        let file = whole.to_file_bytes().unwrap();
        let start = &file[..meshlet_mesh_pages_offset(&file).unwrap() as usize];
        let mesh = MeshletMesh::from_file_start(start).unwrap();
        assert!(!mesh.has_pages() && whole.has_pages());
        assert!(mesh.paged.page_words.is_empty());
        assert_eq!(mesh.paged.root, whole.paged.root);
        assert_eq!(mesh.paged.pages.len(), whole.paged.pages.len());
        assert_eq!(mesh.lod_errors(), whole.lod_errors());
        // Nothing that needs the pages works on it.
        assert!(mesh.to_file_bytes().is_err());
        assert!(mesh.paged.to_flat().is_err());
        // A start cut short, one too long and a damaged one are errors.
        for length in [0, 40, start.len() - 1] {
            assert!(MeshletMesh::from_file_start(&start[..length]).is_err());
        }
        assert!(MeshletMesh::from_file_start(&file[..start.len() + 4]).is_err());
        for at in (16..start.len()).step_by(61) {
            let mut damaged = start.to_vec();
            damaged[at] ^= 0xa5;
            let _ = MeshletMesh::from_file_start(&damaged);
        }
    }

    #[test]
    fn a_page_list_that_lacks_a_parent_is_an_error() {
        let mut paged = large();
        paged.validate().unwrap();
        let page = paged
            .pages
            .iter_mut()
            .find(|page| page.parent_count > 0)
            .expect("a page under another page");
        page.parent_count -= 1;
        assert!(paged.validate().is_err());
    }
}
