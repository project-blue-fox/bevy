use crate::meshlet::aggregate;
use crate::meshlet::asset::{MeshletAabb, MeshletAabbErrorOffset, MeshletCullData};

use super::{
    asset::{BvhNode, FlatMeshletMesh, Meshlet, MeshletBoundingSphere, MeshletMesh},
    pages::snap_uvs,
};
use alloc::borrow::Cow;
use bevy_asset::RenderAssetUsages;
use bevy_math::{ops::log2, IVec3, Isometry3d, Vec2, Vec3, Vec3A, Vec3Swizzles};
use bevy_mesh::{Indices, Mesh, MeshVertexAttribute};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::render_resource::PrimitiveTopology;
use bevy_shape::{Aabb3d, BoundingSphere, BoundingVolume};
use bevy_tasks::{AsyncComputeTaskPool, ParallelSlice};
use bitvec::{field::BitField, order::Lsb0, vec::BitVec, view::BitView};
use core::{f32, ops::Range};
use itertools::Itertools;
use meshopt::{
    build_meshlets, ffi::meshopt_Meshlet, generate_position_remap,
    simplify_with_attributes_and_locks, Meshlets, SimplifyOptions, VertexDataAdapter,
};
use smallvec::SmallVec;
use thiserror::Error;
use tracing::debug_span;

// Aim to have 8 meshlets per group
const TARGET_MESHLETS_PER_GROUP: usize = 8;
/// The most meshlets groups joined by position hold: bundles that hold more than half a group should
/// still find a partner.
const LARGEST_JOINED_GROUP: usize = TARGET_MESHLETS_PER_GROUP + TARGET_MESHLETS_PER_GROUP / 4;
/// Triangles to aim for per meshlet of cards: a little below the 128 a meshlet holds.
const TRIANGLES_PER_MESHLET: usize = 126;
/// Cards up to this many triangles stay in one meshlet; larger connected pieces are split by where
/// their triangles are, so that meshlets fill up.
const MAX_WHOLE_PIECE: usize = TRIANGLES_PER_MESHLET / 4;
// Reject groups that keep over 60% of their original triangles. We'd much rather render a few
// extra triangles than create too many meshlets, increasing cull overhead.
const SIMPLIFICATION_FAILURE_PERCENTAGE: f32 = 0.60;

/// The cosine of the largest angle between two normals at one position that the coarser levels of a
/// solid mesh may merge (60 degrees). Normals farther apart are a hard edge, which stays.
const HARD_EDGE_COS: f32 = 0.5;

/// A group of a solid mesh that loses more than this share of its surface in one step has the loss
/// counted into its error (see [`lost_area_error`]). A closed surface loses a few percent at most.
const LOST_AREA_SHARE: f32 = 0.1;

/// A solid mesh with at most this share of its positions on open edges has an outline, which is kept at
/// every level (see [`lock_outline`]). With more, it is made of strips and loose pieces.
const OUTLINE_SHARE: f32 = 0.5;

/// Thin parts ([`MeshletBuildOptions::aggregate_thin_parts`]): a simplification that keeps less than
/// this share of a group's surface is replaced by rhombi.
const THIN_AREA_KEPT: f32 = 0.98;

/// A triangle of a coarser level whose texture is guessed (see [`simplify_across_charts`]) may be as large
/// as the group's error asks in any case, or this many times the side of a square of the area of the
/// group's mean triangle.
const GUESSED_SIDE: f32 = 2.0;

/// How often a group is simplified again to make its guessed triangles smaller.
const ANCHOR_ROUNDS: usize = 4;

/// Default vertex position quantization factor for use with [`MeshletMesh::from_mesh`].
///
/// Snaps vertices to the nearest 1/16th of a centimeter (1/2^4).
pub const MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR: u8 = 4;

const CENTIMETERS_PER_METER: f32 = 100.0;

/// The most a card may grow in one level (linear scale), see
/// [`MeshletBuildOptions::preserve_card_area`].
const MAX_CARD_GROWTH: f32 = 2.0;

/// A level of cards that covers less than this share of the area it replaces is not built. A masked
/// sheet too large for one group cannot grow and loses a little area as its bumps flatten: that is
/// no reason to stop.
const MIN_CARD_AREA: f32 = 0.95;

/// Options of [`MeshletMesh::from_mesh_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MeshletBuildOptions {
    /// For alpha-masked foliage made of cards (separate quads). Simplifying a group of cards can only
    /// collapse or drop whole cards, so a coarser level covers less area and the foliage thins out
    /// with distance. With this option, after each group is simplified the connected pieces that
    /// survive (and touch no locked vertex) grow about their centres so the group's summed triangle
    /// area stays what it was, at most [`MAX_CARD_GROWTH`] per level. The growth is added to the
    /// group's error, so the coarser level is chosen only where the growth is small on screen. A
    /// group whose area cannot be kept gets no coarser level.
    ///
    /// Cards share no vertex, so clusters and groups are formed by where the cards are, not by what
    /// they share (which would put cards from all over a crown into one cluster). A card that is cut
    /// between two groups could not simplify, so cards that fit into a group are never cut between
    /// groups.
    ///
    /// The coarser levels use one vertex per position and UV, with the mean normal of the vertices
    /// it replaces, as cards with a normal per triangle would not simplify. The finest level keeps
    /// the normals of the mesh.
    pub preserve_card_area: bool,
    /// For closed meshes of thin parts (grass tufts, bushes). Collapsing edges keeps thin parts or
    /// takes their surface away, so their levels stay large far into the distance. With this option a
    /// group whose simplification fails or takes surface away becomes a level of another kind: the
    /// surface that faces one way in a cell of a grid becomes one rhombus of its area, with cells as
    /// small as leave about half the triangles. Half the cell is the error of that level, so the area
    /// of the mesh stays and a rhombus is a few LOD thresholds large where it is drawn. Groups that
    /// simplification keeps are not touched. Not used together with [`Self::preserve_card_area`].
    pub aggregate_thin_parts: bool,
}

impl MeshletMesh {
    /// Process a [`Mesh`] to generate a [`MeshletMesh`].
    ///
    /// Coarser levels merge vertices at one position whose normals are less than 60 degrees apart. UV
    /// seams and harder edges stay until keeping them costs more than giving them up: a triangle that
    /// reaches over one shows the texture of one side and counts as an error of its own size, so it is
    /// drawn where it covers about a pixel at most; such triangles are kept from growing far larger than
    /// the others of their level. The outline of a mesh that is not closed always stays, so that tiles
    /// that share an edge do not part.
    ///
    /// This process is very slow, and should be done ahead of time, and not at runtime. It uses no
    /// random numbers: the same build of the program makes the same bytes from the same input.
    ///
    /// # Requirements
    ///
    /// This function requires the `meshlet_processor` cargo feature.
    ///
    /// The input mesh must:
    /// 1. Use [`PrimitiveTopology::TriangleList`]
    /// 2. Use indices
    /// 3. Have the exact following set of vertex attributes: `{POSITION, NORMAL, UV_0}` (tangents can be used in material shaders, but are calculated at runtime and are not stored in the mesh)
    ///
    /// # Vertex precision
    ///
    /// `vertex_position_quantization_factor` is the amount of precision to use when quantizing vertex positions.
    ///
    /// Vertices are snapped to the nearest (1/2^x)th of a centimeter, where x = `vertex_position_quantization_factor`.
    /// E.g. if x = 4, then vertices are snapped to the nearest 1/2^4 = 1/16th of a centimeter.
    ///
    /// Use [`MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR`] as a default, adjusting lower to save memory and disk space, and higher to prevent artifacts if needed.
    ///
    /// To ensure that two different meshes do not have cracks between them when placed directly next to each other:
    ///   * Use the same quantization factor when converting each mesh to a meshlet mesh
    ///   * Ensure that their [`bevy_transform::components::Transform::translation`]s are a multiple of 1/2^x centimeters (note that translations are in meters)
    ///   * Ensure that their [`bevy_transform::components::Transform::scale`]s are the same
    ///   * Ensure that their [`bevy_transform::components::Transform::rotation`]s are a multiple of 90 degrees
    pub fn from_mesh(
        mesh: &Mesh,
        vertex_position_quantization_factor: u8,
    ) -> Result<Self, MeshToMeshletMeshConversionError> {
        Self::from_mesh_with_locks(mesh, vertex_position_quantization_factor, &[])
    }

    /// Like [`MeshletMesh::from_mesh`], but the vertices marked in `locked_vertices` (one entry per
    /// vertex of `mesh`, or empty for none) are kept at every level of detail: simplification never
    /// moves or removes them, nor any vertex at the same position.
    ///
    /// Two meshes that meet along a shared edge (terrain tiles, modular pieces) crack apart if either
    /// simplifies that edge. The outline of a mesh, its edges with a single triangle, stays without the
    /// caller's locks, unless more than half of the mesh's positions are on such edges (strips and loose
    /// pieces). Lock other vertices that must match in both meshes, with the same quantization and
    /// transforms as described on [`MeshletMesh::from_mesh`]. Locked vertices cost triangles at the
    /// coarse levels, so lock only what must match.
    pub fn from_mesh_with_locks(
        mesh: &Mesh,
        vertex_position_quantization_factor: u8,
        locked_vertices: &[bool],
    ) -> Result<Self, MeshToMeshletMeshConversionError> {
        Self::from_mesh_with_options(
            mesh,
            vertex_position_quantization_factor,
            locked_vertices,
            MeshletBuildOptions::default(),
        )
    }

    /// Like [`MeshletMesh::from_mesh_with_locks`], with [`MeshletBuildOptions`].
    pub fn from_mesh_with_options(
        mesh: &Mesh,
        vertex_position_quantization_factor: u8,
        locked_vertices: &[bool],
        options: MeshletBuildOptions,
    ) -> Result<Self, MeshToMeshletMeshConversionError> {
        let s = debug_span!("build meshlet mesh");
        let _e = s.enter();

        // Validate mesh format
        let indices = validate_input_mesh(mesh)?;
        if !locked_vertices.is_empty() && locked_vertices.len() != mesh.count_vertices() {
            return Err(MeshToMeshletMeshConversionError::WrongLockCount {
                vertices: mesh.count_vertices(),
                locks: locked_vertices.len(),
            });
        }

        // Get meshlet vertices
        // Grows when cards grow (`MeshletBuildOptions::preserve_card_area`): a grown card gets new
        // vertices, the finer levels keep the old ones.
        let mut vertex_buffer = mesh.create_packed_vertex_buffer_data();
        let vertex_stride = mesh.get_vertex_size() as usize;

        // Generate a position-only vertex buffer for determining triangle/meshlet connectivity
        let mut position_only_vertex_remap = generate_position_remap(
            &VertexDataAdapter::new(&vertex_buffer, vertex_stride, 0).unwrap(),
        );

        // Split the mesh into an initial list of meshlets (LOD 0)
        let (mut meshlets, mut cull_data) = compute_meshlets(
            &indices,
            &VertexDataAdapter::new(&vertex_buffer, vertex_stride, 0).unwrap(),
            &position_only_vertex_remap,
            None,
            options.preserve_card_area,
        );

        // Cards with a front and a back at the same positions simplify one side at a time
        let two_sided = options.preserve_card_area
            && opposite_faces(&indices, &position_only_vertex_remap)
                .iter()
                .any(Option::is_some);

        // The coarser levels of cards draw welded vertices
        let welded = if options.preserve_card_area {
            weld_card_vertices(
                &indices,
                &mut vertex_buffer,
                vertex_stride,
                &mut position_only_vertex_remap,
            )
        } else {
            Vec::new()
        };

        // Solid meshes may simplify across vertices that share a position, but not across these
        let mut protected = (!options.preserve_card_area)
            .then(|| protected_splits(&vertex_buffer, vertex_stride, &position_only_vertex_remap));

        let mut vertex_locks = vec![false; position_only_vertex_remap.len()];

        // The caller's locks, by position: a vertex shares the lock of every vertex at its position
        let mut position_user_locks = vec![false; position_only_vertex_remap.len()];
        for (vertex_id, _) in locked_vertices
            .iter()
            .enumerate()
            .filter(|(_, locked)| **locked)
        {
            position_user_locks[position_only_vertex_remap[vertex_id] as usize] = true;
        }
        if !options.preserve_card_area {
            lock_outline(
                &indices,
                &position_only_vertex_remap,
                &mut position_user_locks,
            );
        }

        // Build further LODs
        let mut bvh = BvhBuilder::default();
        let mut all_groups = Vec::new();
        let mut simplification_queue: Vec<_> = (0..meshlets.len() as u32).collect();
        let mut stuck = Vec::new();
        while !simplification_queue.is_empty() {
            let s = debug_span!("simplify lod", meshlets = simplification_queue.len());
            let _e = s.enter();

            // Group meshlets into roughly groups of size TARGET_MESHLETS_PER_GROUP,
            // grouping meshlets with a high number of shared vertices (cards: near ones)
            let groups = group_meshlets(
                &simplification_queue,
                &meshlets,
                &position_only_vertex_remap,
                &cull_data,
                options.preserve_card_area,
            );
            simplification_queue.clear();

            // Lock borders between groups to prevent cracks when simplifying
            lock_group_borders(
                &mut vertex_locks,
                &groups,
                &meshlets,
                &position_only_vertex_remap,
                &position_user_locks,
            );

            let vertices = VertexDataAdapter::new(&vertex_buffer, vertex_stride, 0).unwrap();
            let split_flags = protected
                .as_deref()
                .map(|protected| split_flags(&vertex_locks, protected));
            let simplified = groups.par_chunk_map(AsyncComputeTaskPool::get(), 1, |_, groups| {
                let mut group = groups[0].clone();

                // If the group only has a single meshlet we can't simplify it
                if group.meshlets.len() == 1 {
                    return Err(group);
                }

                let s = debug_span!("simplify group", meshlets = group.meshlets.len());
                let _e = s.enter();

                // Simplify the group to ~50% triangle count
                let mut moved = Vec::new();
                let simplify = |indices: &[u32]| {
                    simplify_meshlet_group(
                        indices,
                        &vertices,
                        &vertex_buffer,
                        vertex_stride,
                        &vertex_locks,
                        split_flags.as_deref(),
                    )
                };
                let indices = group_indices(&group, &meshlets, &welded);
                let mut simplified = if two_sided {
                    simplify_one_side(
                        &indices,
                        &position_only_vertex_remap,
                        &vertex_locks,
                        simplify,
                    )
                } else {
                    simplify(&indices)
                };
                if !options.preserve_card_area
                    && let Some(joined) = simplify_across_charts(
                        &indices,
                        &vertex_buffer,
                        vertex_stride,
                        &position_only_vertex_remap,
                        &vertex_locks,
                    )
                    && simplified
                        .as_ref()
                        .is_none_or(|&(_, error)| joined.error < error)
                {
                    simplified = Some((joined.indices, joined.error));
                    moved = joined.vertices;
                }
                // Thin parts get a level of rhombi where simplification fails or takes surface away
                // (parts that lose a little on every level are gone after a few).
                let thin = options.aggregate_thin_parts && !options.preserve_card_area;
                let lost = thin
                    && simplified.as_ref().is_none_or(|(kept, _)| {
                        let position = |index: &u32| {
                            let at = index
                                .checked_sub(NEW_VERTEX)
                                .map_or(*index, |new| moved[new as usize].position_of);
                            let at = at as usize * vertex_stride;
                            bytemuck::pod_read_unaligned::<Vec3>(&vertex_buffer[at..at + 12])
                        };
                        let after: f32 = kept
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|[a, b, c]| {
                                let a = position(a);
                                (position(b) - a).cross(position(c) - a).length() * 0.5
                            })
                            .sum();
                        after
                            < triangle_area(&indices, &vertex_buffer, vertex_stride)
                                * THIN_AREA_KEPT
                    });
                let rhombi = lost
                    .then(|| aggregate::half(&corners(&indices, &vertex_buffer, vertex_stride)))
                    .flatten();
                if let Some(rhombi) = rhombi {
                    group.parent_error = group.meshlets.iter().fold(rhombi.error, |error, &id| {
                        error.max(cull_data[id as usize].error)
                    });
                    return Ok((group, rhombi.indices, Vec::new(), rhombi.vertices));
                }
                let Some((simplified_group_indices, mut group_error)) = simplified else {
                    // Couldn't simplify the group enough
                    return Err(group);
                };

                // Force the group error to be atleast as large as all of its constituent meshlet's
                // individual errors.
                for &id in group.meshlets.iter() {
                    group_error = group_error.max(cull_data[id as usize].error);
                }
                group.parent_error = group_error;

                Ok((group, simplified_group_indices, moved, Vec::new()))
            });

            // Append the new vertices of each group (serial): of the cards that grow, and of the solid
            // triangles that reach over a chart's edge.
            let mut grown = Vec::with_capacity(simplified.len());
            for result in simplified {
                let (mut group, mut indices, moved, rhombi) = match result {
                    Ok(ok) => ok,
                    Err(group) => {
                        grown.push(Err(group));
                        continue;
                    }
                };
                if !rhombi.is_empty() {
                    let first_new = (vertex_buffer.len() / vertex_stride) as u32;
                    for (i, vertex) in rhombi.iter().enumerate() {
                        vertex_buffer.extend_from_slice(bytemuck::cast_slice(&vertex.to_floats()));
                        position_only_vertex_remap.push(first_new + i as u32);
                        vertex_locks.push(false);
                        position_user_locks.push(false);
                    }
                    if let Some(protected) = &mut protected {
                        protected.resize(position_only_vertex_remap.len(), false);
                    }
                    for index in &mut indices {
                        *index += first_new;
                    }
                    // Rhombi share no vertex with one another: their meshlets go by place, as cards do.
                    grown.push(Ok((group, indices, true)));
                    continue;
                }
                if let Some(protected) = &mut protected {
                    let first_new = (vertex_buffer.len() / vertex_stride) as u32;
                    for vertex in &moved {
                        let start = vertex.position_of as usize * vertex_stride;
                        vertex_buffer.extend_from_within(start..start + vertex_stride);
                        let at = vertex_buffer.len() - vertex_stride;
                        vertex_buffer[at + 12..at + 24]
                            .copy_from_slice(bytemuck::bytes_of(&vertex.normal));
                        vertex_buffer[at + 24..at + 32]
                            .copy_from_slice(bytemuck::bytes_of(&vertex.uv));
                        position_only_vertex_remap
                            .push(position_only_vertex_remap[vertex.position_of as usize]);
                        vertex_locks.push(false);
                        position_user_locks.push(false);
                        protected.push(true);
                    }
                    for index in &mut indices {
                        if let Some(new) = index.checked_sub(NEW_VERTEX) {
                            *index = first_new + new;
                        }
                    }
                } else {
                    let original = group_indices(&group, &meshlets, &welded);
                    let Some(growth) = grow_cards(
                        &original,
                        &indices,
                        &vertex_buffer,
                        vertex_stride,
                        &vertex_locks,
                    ) else {
                        // The group stays the coarsest one
                        group.parent_error = f32::MAX;
                        grown.push(Err(group));
                        continue;
                    };
                    if !growth.vertices.is_empty() {
                        let first_new = (vertex_buffer.len() / vertex_stride) as u32;
                        let mut new_ids = HashMap::<u32, u32>::default();
                        let mut new_positions = HashMap::<u32, u32>::default();
                        for (k, (source, position)) in growth.vertices.iter().enumerate() {
                            let id = first_new + k as u32;
                            new_ids.insert(*source, id);
                            let start = *source as usize * vertex_stride;
                            vertex_buffer.extend_from_within(start..start + vertex_stride);
                            let at = id as usize * vertex_stride;
                            vertex_buffer[at..at + 12]
                                .copy_from_slice(bytemuck::bytes_of(position));
                            // Vertices at one position before still share one after.
                            let shared = *new_positions
                                .entry(position_only_vertex_remap[*source as usize])
                                .or_insert(id);
                            position_only_vertex_remap.push(shared);
                            vertex_locks.push(false);
                            position_user_locks.push(false);
                        }
                        for index in &mut indices {
                            if let Some(id) = new_ids.get(index) {
                                *index = *id;
                            }
                        }
                        group.parent_error += growth.extra_error;
                    }
                }
                grown.push(Ok((group, indices, options.preserve_card_area)));
            }
            let vertices = VertexDataAdapter::new(&vertex_buffer, vertex_stride, 0).unwrap();
            let simplified = grown.par_chunk_map(AsyncComputeTaskPool::get(), 1, |_, grown| {
                let (group, indices, by_place) = match &grown[0] {
                    Ok(ok) => ok,
                    Err(group) => return Err(group.clone()),
                };
                Ok((
                    group.clone(),
                    compute_meshlets(
                        indices,
                        &vertices,
                        &position_only_vertex_remap,
                        Some((group.lod_bounds, group.parent_error)),
                        *by_place,
                    ),
                ))
            });

            let first_group = all_groups.len() as u32;
            let mut passed_tris = 0;
            let mut stuck_tris = 0;
            for group in simplified {
                match group {
                    Ok((group, (new_meshlets, new_cull_data))) => {
                        let start = meshlets.len();
                        merge_meshlets(&mut meshlets, new_meshlets);
                        cull_data.extend(new_cull_data);
                        let end = meshlets.len();
                        let new_meshlet_ids = start as u32..end as u32;

                        passed_tris += triangles_in_meshlets(&meshlets, new_meshlet_ids.clone());
                        simplification_queue.extend(new_meshlet_ids);
                        all_groups.push(group);
                    }
                    Err(group) => {
                        stuck_tris +=
                            triangles_in_meshlets(&meshlets, group.meshlets.iter().copied());
                        stuck.push(group);
                    }
                }
            }

            // If we have enough triangles that passed, we can retry simplifying the stuck
            // meshlets.
            if passed_tris > stuck_tris / 3 {
                simplification_queue.extend(stuck.drain(..).flat_map(|group| group.meshlets));
            }

            bvh.add_lod(first_group, &all_groups);
        }

        // If there's any stuck meshlets left, add another LOD level with only them
        if !stuck.is_empty() {
            let first_group = all_groups.len() as u32;
            all_groups.extend(stuck);
            bvh.add_lod(first_group, &all_groups);
        }

        let (bvh, aabb, depth) = bvh.build(&mut meshlets, all_groups, &mut cull_data);

        // Copy vertex attributes per meshlet and compress
        let mut vertex_positions = BitVec::<u32, Lsb0>::new();
        let mut vertex_normals = Vec::new();
        let mut vertex_uvs = Vec::new();
        let mut bevy_meshlets = Vec::with_capacity(meshlets.len());
        for (i, meshlet) in meshlets.meshlets.iter().enumerate() {
            build_and_compress_per_meshlet_vertex_data(
                meshlet,
                meshlets.get(i).vertices,
                &vertex_buffer,
                vertex_stride,
                &mut vertex_positions,
                &mut vertex_normals,
                &mut vertex_uvs,
                &mut bevy_meshlets,
                vertex_position_quantization_factor,
            );
        }
        check_vertex_position_bits(vertex_positions.len())?;
        // As the file will store them.
        snap_uvs(&mut vertex_uvs);
        vertex_positions.set_uninitialized(false);

        let flat = FlatMeshletMesh {
            vertex_positions: vertex_positions.into_vec().into(),
            vertex_normals: vertex_normals.into(),
            vertex_uvs: vertex_uvs.into(),
            indices: meshlets.triangles.into(),
            bvh: bvh.into(),
            meshlets: bevy_meshlets.into(),
            meshlet_cull_data: cull_data
                .into_iter()
                .map(|cull_data| MeshletCullData {
                    aabb: aabb_to_meshlet(cull_data.aabb, cull_data.error, 0),
                    lod_group_sphere: sphere_to_meshlet(cull_data.lod_group_sphere),
                })
                .collect(),
            aabb,
            bvh_depth: depth,
        };
        Ok(Self::from_flat(&flat).expect("the builder's output lays out in pages"))
    }
}

impl MeshletMesh {
    /// The errors of the mesh's levels of detail, ascending and without repeats, in the mesh's units
    /// (metres). The first is 0.0, the source mesh. Every value is a different cut of
    /// [`Self::coarse_mesh`].
    pub fn lod_errors(&self) -> Vec<f32> {
        let mut errors: Vec<f32> = self
            .paged
            .cull_data
            .iter()
            .map(|cull_data| cull_data.aabb.error)
            .collect();
        errors.sort_unstable_by(f32::total_cmp);
        errors.dedup();
        errors
    }

    /// The coarsest cut through the levels of detail whose error is at most `max_error`, as a plain
    /// indexed [`Mesh`] with positions, normals and UVs, and the error it really has (the largest of
    /// its clusters, never above `max_error`). Both in the mesh's units (metres); an instance scales
    /// them with its transform.
    ///
    /// It is the surface the renderer draws where `max_error` is the level of detail threshold, so it
    /// has no cracks. `max_error` 0.0 gives the source mesh back (quantized as in the meshlet mesh),
    /// `f32::MAX` the coarsest level. For building the far mesh of a
    /// [`MeshletAssembly`](super::MeshletAssembly) from its parts' coarse levels: merge the cuts,
    /// placed, and take the largest error times its placement's scale.
    pub fn coarse_mesh(&self, max_error: f32) -> (Mesh, f32) {
        self.flat().coarse_mesh(max_error)
    }
}

impl FlatMeshletMesh {
    /// [`MeshletMesh::coarse_mesh`] of the flat arrays.
    fn coarse_mesh(&self, max_error: f32) -> (Mesh, f32) {
        // `f32::MAX` is the "no coarser level" parent error, which must stay above the threshold.
        let max_error = max_error.clamp(0.0, f32::MAX.next_down());
        let (mut positions, mut normals, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
        let mut indices = Vec::new();
        // Meshlets repeat the vertices along their borders: weld those that agree in every attribute.
        let mut welded = HashMap::<[u32; 6], u32>::default();
        let mut error = 0.0f32;

        // The BVH's leaves are groups of meshlets with the error of the level that replaces them.
        for node in self.bvh.iter() {
            for (bounds, &count) in node.aabbs.iter().zip(&node.child_counts) {
                // No child, a child node (visited on its own), or a group a coarser level replaces.
                if count == 0 || count == u8::MAX || bounds.error <= max_error {
                    continue;
                }
                let first = bounds.child_offset as usize;
                for id in first..first + count as usize {
                    let own_error = self.meshlet_cull_data[id].aabb.error;
                    if own_error > max_error {
                        continue;
                    }
                    error = error.max(own_error);
                    let meshlet = &self.meshlets[id];
                    let ids: SmallVec<[u32; 256]> = self
                        .meshlet_positions(meshlet)
                        .enumerate()
                        .map(|(i, position)| {
                            let attribute = meshlet.start_vertex_attribute_id as usize + i;
                            let (normal, uv) =
                                (self.vertex_normals[attribute], self.vertex_uvs[attribute]);
                            let [x, y, z] = position.to_array().map(f32::to_bits);
                            let key = [x, y, z, normal, uv.x.to_bits(), uv.y.to_bits()];
                            *welded.entry(key).or_insert_with(|| {
                                positions.push(position.to_array());
                                normals.push(octahedral_decode(unpack2x16snorm(normal)).to_array());
                                uvs.push(uv.to_array());
                                positions.len() as u32 - 1
                            })
                        })
                        .collect();
                    let start = meshlet.start_index_id as usize;
                    let end = start + meshlet.triangle_count as usize * 3;
                    indices.extend(self.indices[start..end].iter().map(|&i| ids[i as usize]));
                }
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
        (mesh, error)
    }

    /// The vertex positions of a meshlet, as `get_meshlet_vertex_position` in `bindings.wesl` decodes
    /// them.
    fn meshlet_positions<'a>(&'a self, meshlet: &Meshlet) -> impl Iterator<Item = Vec3> + 'a {
        let widths = [
            meshlet.bits_per_vertex_position_channel_x,
            meshlet.bits_per_vertex_position_channel_y,
            meshlet.bits_per_vertex_position_channel_z,
        ];
        let min = Vec3::new(
            meshlet.min_vertex_position_channel_x,
            meshlet.min_vertex_position_channel_y,
            meshlet.min_vertex_position_channel_z,
        );
        let quantization_factor =
            (1u32 << meshlet.vertex_position_quantization_factor) as f32 * CENTIMETERS_PER_METER;
        let bits = self.vertex_positions.view_bits::<Lsb0>();
        let mut at = meshlet.start_vertex_position_bit as usize;
        (0..=meshlet.vertex_count_minus_one).map(move |_| {
            let channels = widths.map(|width| {
                let channel = &bits[at..at + width as usize];
                at += width as usize;
                if channel.is_empty() {
                    0.0
                } else {
                    channel.load_le::<u32>() as f32
                }
            });
            (Vec3::from_array(channels) + min) / quantization_factor
        })
    }
}

fn validate_input_mesh(mesh: &Mesh) -> Result<Cow<'_, [u32]>, MeshToMeshletMeshConversionError> {
    if mesh.primitive_topology() != PrimitiveTopology::TriangleList {
        return Err(MeshToMeshletMeshConversionError::WrongMeshPrimitiveTopology);
    }

    let required_attributes = [
        Mesh::ATTRIBUTE_POSITION,
        Mesh::ATTRIBUTE_NORMAL,
        Mesh::ATTRIBUTE_UV_0,
    ];
    if mesh
        .attributes()
        .map(|(attribute, _)| (attribute.id, attribute.format))
        .ne(required_attributes
            .iter()
            .map(|attribute| (attribute.id, attribute.format)))
    {
        return Err(
            MeshToMeshletMeshConversionError::WrongMeshVertexAttributes {
                required: required_attributes,
                provided: mesh.attributes().map(|(attribute, _)| *attribute).collect(),
            },
        );
    }

    match mesh.indices() {
        Some(Indices::U32(indices)) => Ok(Cow::Borrowed(indices.as_slice())),
        Some(Indices::U16(indices)) => Ok(indices.iter().map(|i| *i as u32).collect()),
        _ => Err(MeshToMeshletMeshConversionError::MeshMissingIndices),
    }
}

fn triangles_in_meshlets(meshlets: &Meshlets, ids: impl IntoIterator<Item = u32>) -> u32 {
    ids.into_iter()
        .map(|id| meshlets.get(id as _).triangles.len() as u32 / 3)
        .sum()
}

/// The meshlet of every triangle and the number of meshlets: `meshopt_buildMeshlets` over the
/// vertices by position, so that seams in the normals or UVs do not separate neighbors.
fn connected_partition(
    indices: &[u32],
    vertices: &VertexDataAdapter,
    position_only_vertex_remap: &[u32],
) -> (Vec<i32>, usize) {
    let by_position: Vec<u32> = indices
        .iter()
        .map(|&i| position_only_vertex_remap[i as usize])
        .collect();
    let meshlets = build_meshlets(&by_position, vertices, 256, 128, 0.0);

    // meshopt reorders the triangles and rotates their corners: find each one again by its corners
    // in one rotation (not sorted: the two sides of a sheet stay apart).
    let key = |[a, b, c]: [u32; 3]| [a, b, c].min([b, c, a]).min([c, a, b]);
    let mut meshlets_of = HashMap::<[u32; 3], SmallVec<[i32; 1]>>::default();
    for (id, meshlet) in meshlets.iter().enumerate() {
        for triangle in meshlet.triangles.as_chunks::<3>().0 {
            let corners = triangle.map(|i| meshlet.vertices[i as usize]);
            meshlets_of.entry(key(corners)).or_default().push(id as i32);
        }
    }
    let meshlet_per_triangle = by_position
        .as_chunks::<3>()
        .0
        .iter()
        .map(|&corners| {
            meshlets_of
                .get_mut(&key(corners))
                .and_then(SmallVec::pop)
                .expect("every triangle is in a meshlet")
        })
        .collect();

    (meshlet_per_triangle, meshlets.meshlets.len())
}

/// The connected pieces of `items` things with vertices, each a list of things; `vertices_of` calls
/// back with the vertices of a thing. In the order of their first things.
fn connected_pieces(
    items: usize,
    vertex_count: usize,
    vertices_of: impl Fn(usize, &mut dyn FnMut(u32)),
) -> Vec<Vec<usize>> {
    // Vertices of one piece share a root.
    fn find(parent: &mut [u32], mut v: u32) -> u32 {
        while parent[v as usize] != v {
            parent[v as usize] = parent[parent[v as usize] as usize];
            v = parent[v as usize];
        }
        v
    }
    let mut parent: Vec<u32> = (0..vertex_count as u32).collect();
    let mut first_vertex = vec![0; items];
    for (item, first_vertex) in first_vertex.iter_mut().enumerate() {
        let mut root = None;
        vertices_of(item, &mut |vertex| {
            let other = find(&mut parent, vertex);
            let root = *root.get_or_insert(other);
            parent[other as usize] = root;
            *first_vertex = root;
        });
    }
    let mut piece_of_root = HashMap::<u32, usize>::default();
    let mut pieces: Vec<Vec<usize>> = Vec::new();
    for (item, &vertex) in first_vertex.iter().enumerate() {
        let root = find(&mut parent, vertex);
        let piece = *piece_of_root.entry(root).or_insert_with(|| {
            pieces.push(Vec::new());
            pieces.len() - 1
        });
        pieces[piece].push(item);
    }
    pieces
}

/// [`connected_partition`] for cards: triangles that are near go together, and cards (connected
/// pieces) are kept together.
///
/// A group can only simplify (and grow) a card it holds as a whole: where a card is cut between two
/// groups its vertices are locked. So the mesh is first cut into bundles of whole cards that fit into
/// a group, as small as they can be while they still fill their meshlets; [`card_group_ids`] never
/// cuts a bundle. Inside a bundle, a card larger than [`MAX_WHOLE_PIECE`] may go to several meshlets.
fn card_partition(
    indices: &[u32],
    position_only_vertex_remap: &[u32],
    position: impl Fn(&u32) -> Vec3,
) -> (Vec<i32>, usize) {
    let triangles = indices.as_chunks::<3>().0;
    let pieces = connected_pieces(
        triangles.len(),
        position_only_vertex_remap.len(),
        |triangle, visit| {
            for &vertex in &triangles[triangle] {
                visit(position_only_vertex_remap[vertex as usize]);
            }
        },
    );
    let centre = |triangle: usize| triangles[triangle].iter().map(&position).sum::<Vec3>() / 3.0;
    let item = |piece: &Vec<usize>| {
        let sum: Vec3 = piece.iter().map(|&triangle| centre(triangle)).sum();
        (sum / piece.len() as f32, piece.len())
    };

    // A piece no group can hold is a bundle of its own.
    const LARGEST: usize = TRIANGLES_PER_MESHLET * TARGET_MESHLETS_PER_GROUP;
    let (cards, too_large): (Vec<_>, Vec<_>) =
        pieces.into_iter().partition(|piece| piece.len() <= LARGEST);
    // The meshlets of a bundle, each a list of triangles.
    let cut_bundle = |bundle: &[&Vec<usize>]| -> Vec<Vec<usize>> {
        if bundle.iter().map(|card| card.len()).sum::<usize>() <= TRIANGLES_PER_MESHLET {
            return vec![bundle
                .iter()
                .flat_map(|card| card.iter().copied())
                .collect()];
        }
        // The pieces to place: whole cards, and the triangles of the large ones.
        let mut pieces: Vec<Vec<usize>> = Vec::new();
        for card in bundle {
            if card.len() <= MAX_WHOLE_PIECE {
                pieces.push(card.to_vec());
            } else {
                pieces.extend(card.iter().map(|&triangle| vec![triangle]));
            }
        }
        let items: Vec<(Vec3, usize)> = pieces.iter().map(item).collect();
        spatial_partition(&items, TRIANGLES_PER_MESHLET)
            .iter()
            .map(|part| {
                part.iter()
                    .flat_map(|&i| pieces[i].iter().copied())
                    .collect()
            })
            .collect()
    };

    let items: Vec<(Vec3, usize)> = cards.iter().map(item).collect();
    let largest = items.iter().map(|item| item.1).max().unwrap_or(1);
    let total: usize = items.iter().map(|item| item.1).sum();
    let mut parts: Vec<Vec<usize>> = Vec::new();
    let mut capacity = TRIANGLES_PER_MESHLET;
    while !cards.is_empty() && capacity <= LARGEST {
        if capacity >= largest {
            let cut: Vec<Vec<usize>> = spatial_partition(&items, capacity)
                .iter()
                .flat_map(|bundle| {
                    cut_bundle(&bundle.iter().map(|&card| &cards[card]).collect::<Vec<_>>())
                })
                .collect();
            if parts.is_empty() || cut.len() < parts.len() {
                parts = cut;
            }
            // Full to nine tenths is good enough, and small cards fill a meshlet as well as they can.
            if largest <= MAX_WHOLE_PIECE || parts.len() * TRIANGLES_PER_MESHLET * 9 <= total * 10 {
                break;
            }
        }
        capacity *= 2;
    }
    parts.extend(too_large.iter().flat_map(|piece| cut_bundle(&[piece])));

    let mut meshlet_per_triangle = vec![0; triangles.len()];
    for (meshlet, part) in parts.iter().enumerate() {
        for &triangle in part {
            meshlet_per_triangle[triangle] = meshlet as i32;
        }
    }
    (meshlet_per_triangle, parts.len())
}

/// Splits `items` (a centre and a weight of at most `capacity`) into parts of at most `capacity`
/// summed weight that are compact in space, by cutting across the longest axis again and again, each
/// time into two sides with their share of the parts. Uses no random numbers: ties go by the items'
/// order.
fn spatial_partition(items: &[(Vec3, usize)], capacity: usize) -> Vec<Vec<usize>> {
    // Items are not divisible: a part holds a multiple of what all weights are a multiple of, and
    // the cuts need room to miss their mark by up to the largest item. A part that still comes out
    // too heavy is cut once more below.
    let largest = items.iter().map(|item| item.1).max().unwrap_or(1);
    let step = items.iter().fold(0, |a, item| {
        let (mut a, mut b) = (a, item.1);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    });
    let step = step.max(1);
    let fill = (capacity / step * step)
        .saturating_sub(largest - step)
        .max(capacity - capacity / 8);

    let total: usize = items.iter().map(|item| item.1).sum();
    let mut parts = Vec::new();
    let mut stack = vec![(
        (0..items.len()).collect::<Vec<usize>>(),
        total.div_ceil(fill),
    )];
    while let Some((mut set, count)) = stack.pop() {
        let total: usize = set.iter().map(|&i| items[i].1).sum();
        if (count <= 1 && total <= capacity) || set.len() <= 1 {
            parts.push(set);
            continue;
        }
        let count = count.max(2);
        let low = set.iter().fold(Vec3::MAX, |m, &i| m.min(items[i].0));
        let high = set.iter().fold(Vec3::MIN, |m, &i| m.max(items[i].0));
        let extent = high - low;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };
        set.sort_unstable_by(|&a, &b| {
            items[a].0[axis]
                .total_cmp(&items[b].0[axis])
                .then(a.cmp(&b))
        });
        // Cut at the item boundary nearest to the left side's share of the weight.
        let target = total * (count / 2) / count;
        let mut cut = 0;
        let mut weight = 0;
        while cut + 1 < set.len() && weight + items[set[cut]].1 / 2 < target {
            weight += items[set[cut]].1;
            cut += 1;
        }
        let right = set.split_off(cut.max(1));
        // The left one comes off the stack first: the parts stay in the order of the cuts.
        stack.push((right, count - count / 2));
        stack.push((set, count / 2));
    }
    parts
}

fn compute_meshlets(
    indices: &[u32],
    vertices: &VertexDataAdapter,
    position_only_vertex_remap: &[u32],
    prev_lod_data: Option<(BoundingSphere, f32)>,
    cards: bool,
) -> (Meshlets, Vec<TempMeshletCullData>) {
    let get_vertex = |&v: &u32| {
        *bytemuck::from_bytes::<Vec3>(
            &vertices.reader.get_ref()
                [vertices.position_offset + v as usize * vertices.vertex_stride..][..12],
        )
    };
    let (meshlet_per_triangle, partition_count) = if cards {
        card_partition(indices, position_only_vertex_remap, get_vertex)
    } else {
        connected_partition(indices, vertices, position_only_vertex_remap)
    };

    let mut indices_per_meshlet = vec![Vec::new(); partition_count];
    for (triangle_id, meshlet) in meshlet_per_triangle.into_iter().enumerate() {
        let meshlet_indices = &mut indices_per_meshlet[meshlet as usize];
        let base_index = triangle_id * 3;
        meshlet_indices.extend_from_slice(&indices[base_index..(base_index + 3)]);
    }

    // Use meshopt to build meshlets from the sets of triangles
    let mut meshlets = Meshlets {
        meshlets: Vec::new(),
        vertices: Vec::new(),
        triangles: Vec::new(),
    };
    let mut cull_data = Vec::new();
    for meshlet_indices in &indices_per_meshlet {
        let meshlet = build_meshlets(meshlet_indices, vertices, 256, 128, 0.0);
        for meshlet in meshlet.iter() {
            let (lod_group_sphere, error) = prev_lod_data.unwrap_or_else(|| {
                let bounds = meshopt::compute_meshlet_bounds(meshlet, vertices);
                (BoundingSphere::new(bounds.center, bounds.radius), 0.0)
            });

            cull_data.push(TempMeshletCullData {
                aabb: Aabb3d::from_point_cloud(
                    Isometry3d::IDENTITY,
                    meshlet.vertices.iter().map(get_vertex),
                ),
                lod_group_sphere,
                error,
            });
        }
        merge_meshlets(&mut meshlets, meshlet);
    }
    (meshlets, cull_data)
}

/// The group of every queued meshlet and the number of groups: meshlets that share vertices go
/// together (`meshopt_partitionClusters`). Pieces that touch nothing leave groups too small to
/// simplify well; those are joined with the small groups near them.
fn connected_group_ids(
    simplification_queue: &[u32],
    meshlets: &Meshlets,
    position_only_vertex_remap: &[u32],
    meshlet_cull_data: &[TempMeshletCullData],
) -> (Vec<i32>, usize) {
    let mut vertices = Vec::new();
    let mut vertex_counts = Vec::with_capacity(simplification_queue.len());
    for &meshlet_id in simplification_queue {
        let meshlet = meshlets.get(meshlet_id as usize);
        vertex_counts.push(meshlet.vertices.len() as u32);
        vertices.extend(
            meshlet
                .vertices
                .iter()
                .map(|&v| position_only_vertex_remap[v as usize]),
        );
    }
    let mut partition = vec![0; simplification_queue.len()];
    let partition_count = meshopt::partition_clusters(
        &mut partition,
        &vertices,
        &vertex_counts,
        position_only_vertex_remap.len(),
        TARGET_MESHLETS_PER_GROUP,
    );

    let mut groups = vec![Vec::new(); partition_count];
    for (i, group) in partition.into_iter().enumerate() {
        groups[group as usize].push(i);
    }
    let (small, mut groups): (Vec<_>, Vec<_>) = groups
        .into_iter()
        .partition(|group| group.len() <= TARGET_MESHLETS_PER_GROUP / 2);
    if !small.is_empty() {
        groups.extend(join_near(
            &small,
            simplification_queue,
            meshlet_cull_data,
            LARGEST_JOINED_GROUP,
        ));
    }
    group_ids(simplification_queue.len(), &groups)
}

/// Joins `bundles` of queued meshlets (each at most `capacity`, never cut) into groups of at most
/// `capacity` meshlets that are near each other.
fn join_near(
    bundles: &[Vec<usize>],
    simplification_queue: &[u32],
    meshlet_cull_data: &[TempMeshletCullData],
    capacity: usize,
) -> Vec<Vec<usize>> {
    let items: Vec<(Vec3, usize)> = bundles
        .iter()
        .map(|bundle| {
            let sum: Vec3A = bundle
                .iter()
                .map(|&i| {
                    let aabb = meshlet_cull_data[simplification_queue[i] as usize].aabb;
                    (aabb.min + aabb.max) * 0.5
                })
                .sum();
            (Vec3::from(sum / bundle.len() as f32), bundle.len())
        })
        .collect();
    spatial_partition(&items, capacity)
        .iter()
        .map(|part| {
            part.iter()
                .flat_map(|&bundle| bundles[bundle].iter().copied())
                .collect()
        })
        .collect()
}

/// The group of each of `meshlet_count` queued meshlets, and the number of groups.
fn group_ids(meshlet_count: usize, groups: &[Vec<usize>]) -> (Vec<i32>, usize) {
    let mut group_per_meshlet = vec![0; meshlet_count];
    for (group, meshlets) in groups.iter().enumerate() {
        for &i in meshlets {
            group_per_meshlet[i] = group as i32;
        }
    }
    (group_per_meshlet, groups.len())
}

/// [`connected_group_ids`] for cards: meshlets that are near go together, and meshlets that share a
/// card stay together (unless they are too many for a group), as a cut card cannot simplify.
fn card_group_ids(
    simplification_queue: &[u32],
    meshlets: &Meshlets,
    position_only_vertex_remap: &[u32],
    meshlet_cull_data: &[TempMeshletCullData],
) -> (Vec<i32>, usize) {
    let bundles: Vec<Vec<usize>> = connected_pieces(
        simplification_queue.len(),
        position_only_vertex_remap.len(),
        |i, visit| {
            let meshlet = meshlets.get(simplification_queue[i] as usize);
            for &vertex in meshlet.vertices {
                visit(position_only_vertex_remap[vertex as usize]);
            }
        },
    )
    .into_iter()
    .flat_map(|bundle| {
        if bundle.len() <= LARGEST_JOINED_GROUP {
            vec![bundle]
        } else {
            bundle.into_iter().map(|i| vec![i]).collect()
        }
    })
    .collect();
    let largest = bundles.iter().map(Vec::len).max().unwrap_or(1);
    let capacity = (largest * 2).clamp(TARGET_MESHLETS_PER_GROUP, LARGEST_JOINED_GROUP);
    let groups = join_near(&bundles, simplification_queue, meshlet_cull_data, capacity);
    group_ids(simplification_queue.len(), &groups)
}

fn group_meshlets(
    simplification_queue: &[u32],
    meshlets: &Meshlets,
    position_only_vertex_remap: &[u32],
    meshlet_cull_data: &[TempMeshletCullData],
    cards: bool,
) -> Vec<TempMeshletGroup> {
    let group_ids_of = if cards {
        card_group_ids
    } else {
        connected_group_ids
    };
    let (group_per_meshlet, partition_count) = group_ids_of(
        simplification_queue,
        meshlets,
        position_only_vertex_remap,
        meshlet_cull_data,
    );

    let mut groups = vec![TempMeshletGroup::default(); partition_count];
    for (i, meshlet_group) in group_per_meshlet.into_iter().enumerate() {
        let group = &mut groups[meshlet_group as usize];
        let meshlet_id = simplification_queue[i];
        let data = &meshlet_cull_data[meshlet_id as usize];

        group.aabb = group.aabb.merge(&data.aabb);
        // The default group's zero-radius sphere is no empty accumulator: a meshlet whose
        // triangles are all degenerate has exactly such a sphere (see `merge_spheres`).
        group.lod_bounds = if group.meshlets.is_empty() {
            data.lod_group_sphere
        } else {
            merge_spheres(group.lod_bounds, data.lod_group_sphere)
        };
        group.meshlets.push(meshlet_id);
    }
    groups
}

/// Locks the outline of a solid mesh: the positions on edges that only one triangle uses.
///
/// Two tiles that share an edge choose their levels on their own, so each has to keep that edge as it
/// is, else they part. A closed mesh has no such edge. In strips and loose pieces nearly every vertex is
/// on one: locked, they would have no coarser level, so they stay free.
fn lock_outline(
    indices: &[u32],
    position_only_vertex_remap: &[u32],
    position_user_locks: &mut [bool],
) {
    let mut edges = HashMap::<(u32, u32), u32>::default();
    let mut used = vec![false; position_user_locks.len()];
    for triangle in indices.as_chunks::<3>().0 {
        let [a, b, c] = triangle.map(|v| position_only_vertex_remap[v as usize]);
        for (a, b) in [(a, b), (b, c), (c, a)] {
            used[a as usize] = true;
            if a != b {
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
    }
    let mut outline = vec![false; position_user_locks.len()];
    for ((a, b), triangles) in edges {
        if triangles == 1 {
            outline[a as usize] = true;
            outline[b as usize] = true;
        }
    }
    let count = |flags: &[bool]| flags.iter().filter(|&&flag| flag).count() as f32;
    if count(&outline) <= count(&used) * OUTLINE_SHARE {
        for (lock, outline) in position_user_locks.iter_mut().zip(outline) {
            *lock |= outline;
        }
    }
}

fn lock_group_borders(
    vertex_locks: &mut [bool],
    groups: &[TempMeshletGroup],
    meshlets: &Meshlets,
    position_only_vertex_remap: &[u32],
    position_user_locks: &[bool],
) {
    let mut position_only_locks = vec![-1; position_only_vertex_remap.len()];

    // Iterate over position-only based vertices of all meshlets in all groups
    for (group_id, group) in groups.iter().enumerate() {
        for &meshlet_id in group.meshlets.iter() {
            let meshlet = meshlets.get(meshlet_id as usize);
            for index in meshlet.triangles {
                let vertex_id =
                    position_only_vertex_remap[meshlet.vertices[*index as usize] as usize] as usize;

                // If the vertex is not yet claimed by any group, or was already claimed by this group
                if position_only_locks[vertex_id] == -1
                    || position_only_locks[vertex_id] == group_id as i32
                {
                    position_only_locks[vertex_id] = group_id as i32; // Then claim the vertex for this group
                } else {
                    position_only_locks[vertex_id] = -2; // Else vertex was already claimed by another group or was already locked, lock it
                }
            }
        }
    }

    // Lock vertices used by more than 1 group, and those the caller locked
    for i in 0..vertex_locks.len() {
        let vertex_id = position_only_vertex_remap[i] as usize;
        vertex_locks[i] = position_only_locks[vertex_id] == -2 || position_user_locks[vertex_id];
    }
}

/// The vertex that stands for each vertex of a card mesh from the first coarser level on: one for all
/// vertices with the same position and UV whose normals point to the same side, with their mean normal.
///
/// Leaves are often faceted: every triangle has its own normals and nearly every position several
/// vertices. meshopt never moves a position with more than two, so such cards would not simplify at
/// all. The finest level keeps the vertices it came with. A vertex that stands for several is appended
/// to `vertex_buffer` (and to `position_only_vertex_remap`).
fn weld_card_vertices(
    indices: &[u32],
    vertex_buffer: &mut Vec<u8>,
    vertex_stride: usize,
    position_only_vertex_remap: &mut Vec<u32>,
) -> Vec<u32> {
    let vertex_count = position_only_vertex_remap.len();
    let read = |buffer: &[u8], v: usize| -> [f32; 8] {
        bytemuck::pod_read_unaligned(&buffer[v * vertex_stride..][..32])
    };
    let position = |buffer: &[u8], v: u32| Vec3::from_slice(&read(buffer, v as usize)[0..3]);

    // The larger a triangle, the more its normal counts.
    let mut weights = vec![0.0f32; vertex_count];
    for &[a, b, c] in indices.as_chunks::<3>().0 {
        let origin = position(vertex_buffer, a);
        let area = (position(vertex_buffer, b) - origin)
            .cross(position(vertex_buffer, c) - origin)
            .length();
        for v in [a, b, c] {
            weights[v as usize] += area;
        }
    }

    struct Weld {
        uv: [u32; 2],
        first_normal: Vec3,
        normal: Vec3,
        members: SmallVec<[u32; 4]>,
    }
    let mut welds_at: Vec<SmallVec<[Weld; 1]>> = Vec::new();
    welds_at.resize_with(vertex_count, SmallVec::new);
    for v in 0..vertex_count {
        let [_, _, _, x, y, z, s, t] = read(vertex_buffer, v);
        let (normal, uv) = (Vec3::new(x, y, z), [s.to_bits(), t.to_bits()]);
        let welds = &mut welds_at[position_only_vertex_remap[v] as usize];
        match welds
            .iter_mut()
            .find(|weld| weld.uv == uv && weld.first_normal.dot(normal) > 0.0)
        {
            Some(weld) => {
                weld.normal += normal * weights[v];
                weld.members.push(v as u32);
            }
            None => welds.push(Weld {
                uv,
                first_normal: normal,
                normal: normal * weights[v],
                members: SmallVec::from_slice(&[v as u32]),
            }),
        }
    }

    let mut welded: Vec<u32> = (0..vertex_count as u32).collect();
    for (root, welds) in welds_at.iter().enumerate() {
        for weld in welds.iter().filter(|weld| weld.members.len() > 1) {
            let id = position_only_vertex_remap.len() as u32;
            let start = weld.members[0] as usize * vertex_stride;
            vertex_buffer.extend_from_within(start..start + vertex_stride);
            let at = id as usize * vertex_stride + 12;
            let normal = weld.normal.normalize_or(weld.first_normal);
            vertex_buffer[at..at + 12].copy_from_slice(bytemuck::bytes_of(&normal));
            position_only_vertex_remap.push(root as u32);
            for &member in &weld.members {
                welded[member as usize] = id;
            }
        }
    }
    welded
}

/// The triangles of `indices` with their positions, normals and UVs.
fn corners(
    indices: &[u32],
    vertex_buffer: &[u8],
    vertex_stride: usize,
) -> Vec<[aggregate::Vertex; 3]> {
    let vertex = |index: u32| {
        let at = index as usize * vertex_stride;
        aggregate::Vertex::from_floats(bytemuck::pod_read_unaligned(&vertex_buffer[at..at + 32]))
    };
    let triangles = indices.as_chunks::<3>().0.iter();
    triangles.map(|triangle| triangle.map(vertex)).collect()
}

/// A new index buffer into the mesh vertex data combining all meshlet data in the group, with the
/// vertices of the mesh replaced by what they are `welded` to (empty: not welded).
fn group_indices(group: &TempMeshletGroup, meshlets: &Meshlets, welded: &[u32]) -> Vec<u32> {
    group
        .meshlets
        .iter()
        .flat_map(|&meshlet_id| {
            let meshlet = meshlets.get(meshlet_id as _);
            meshlet
                .triangles
                .iter()
                .map(|&meshlet_index| meshlet.vertices[meshlet_index as usize])
                .map(|vertex| *welded.get(vertex as usize).unwrap_or(&vertex))
        })
        .collect()
}

/// `simplify` for cards that have a front and a back at the same positions.
///
/// meshopt cannot move a position where two surfaces meet, so such cards would get no coarser level.
/// Only one side is simplified, and the other side made from the result: both stay the same surface.
/// `positions` is the position remap.
fn simplify_one_side(
    indices: &[u32],
    positions: &[u32],
    vertex_locks: &[bool],
    simplify: impl Fn(&[u32]) -> Option<(Vec<u32>, f32)>,
) -> Option<(Vec<u32>, f32)> {
    let sides = split_sides(indices, positions, vertex_locks);
    let (mut simplified, error) = simplify(&sides.fronts)?;
    for i in (0..simplified.len()).step_by(3) {
        let [a, b, c] = [simplified[i], simplified[i + 1], simplified[i + 2]];
        if sides.single.contains(&smallest_first([a, b, c])) {
            continue;
        }
        let behind = [b, a, c].map(|vertex| sides.back_of.get(&vertex).copied());
        if let [Some(a), Some(b), Some(c)] = behind {
            simplified.extend([a, b, c]);
        }
    }
    Some((simplified, error))
}

/// The two sides of the faces of an index buffer, see [`split_sides`].
struct Sides {
    /// The triangles to simplify.
    fronts: Vec<u32>,
    /// The faces of two-sided cards in `fronts` without a back, each from its smallest vertex on.
    single: HashSet<[u32; 3]>,
    /// For every vertex of a front with a back, the vertex behind it.
    back_of: HashMap<u32, u32>,
}

/// The corners of a triangle from its smallest one on: the same for every corner it starts with, and
/// another for the triangle turned over.
fn smallest_first([a, b, c]: [u32; 3]) -> [u32; 3] {
    [a, b, c].min([b, c, a]).min([c, a, b])
}

/// For every triangle, the one at the same positions that faces the other way, one to one.
fn opposite_faces(indices: &[u32], positions: &[u32]) -> Vec<Option<usize>> {
    let triangles = indices.as_chunks::<3>().0;
    let mut opposite = vec![None; triangles.len()];
    let mut unpaired = HashMap::<[u32; 3], SmallVec<[usize; 1]>>::default();
    for (t, triangle) in triangles.iter().enumerate() {
        let [a, b, c] = triangle.map(|v| positions[v as usize]);
        // A degenerate triangle has no side.
        if a == b || b == c || c == a {
            continue;
        }
        match unpaired
            .get_mut(&smallest_first([b, a, c]))
            .and_then(SmallVec::pop)
        {
            Some(u) => {
                opposite[t] = Some(u);
                opposite[u] = Some(t);
            }
            None => unpaired
                .entry(smallest_first([a, b, c]))
                .or_default()
                .push(t),
        }
    }
    opposite
}

/// Takes one face of each pair of [`opposite_faces`] as the front, the same side all over a connected
/// surface.
///
/// A card (triangles connected through positions) keeps both sides as they are when a face that can
/// still change has no back, or a front vertex has two different vertices behind it.
fn split_sides(indices: &[u32], positions: &[u32], vertex_locks: &[bool]) -> Sides {
    let triangles = indices.as_chunks::<3>().0;
    let corners = |t: usize| triangles[t].map(|v| positions[v as usize]);
    let edges = |[a, b, c]: [u32; 3]| [(a, b), (b, c), (c, a)];
    let opposite = opposite_faces(indices, positions);

    // A front's neighbour on its own side runs along their edge the other way. So does the front's own
    // back, which is taken by then.
    let mut along = HashMap::<(u32, u32), SmallVec<[usize; 2]>>::default();
    for t in (0..triangles.len()).filter(|&t| opposite[t].is_some()) {
        for edge in edges(corners(t)) {
            along.entry(edge).or_default().push(t);
        }
    }
    let mut is_front = vec![None; triangles.len()];
    let mut stack = Vec::new();
    for seed in 0..triangles.len() {
        stack.push(seed);
        while let Some(t) = stack.pop() {
            let Some(back) = opposite[t] else {
                continue;
            };
            if is_front[t].is_some() {
                continue;
            }
            is_front[t] = Some(true);
            is_front[back] = Some(false);
            for (a, b) in edges(corners(t)) {
                stack.extend(along.get(&(b, a)).into_iter().flatten());
            }
        }
    }

    let cards = connected_pieces(triangles.len(), positions.len(), |t, visit| {
        corners(t).into_iter().for_each(visit);
    });
    let mut keep = vec![true; triangles.len()];
    let mut single = HashSet::<[u32; 3]>::default();
    let mut back_of = HashMap::<u32, u32>::default();
    'cards: for card in &cards {
        let mut behind = SmallVec::<[(u32, u32); 24]>::new();
        for &t in card {
            let Some(back) = opposite[t] else {
                // Locked corners (shared with another group) keep it as it is.
                let [a, b, c] = corners(t);
                let free = triangles[t].iter().any(|&v| !vertex_locks[v as usize]);
                if free && a != b && b != c && c != a {
                    continue 'cards;
                }
                continue;
            };
            if is_front[t] == Some(true) {
                for vertex in triangles[t] {
                    let at = positions[vertex as usize];
                    let twin = triangles[back]
                        .into_iter()
                        .find(|&v| positions[v as usize] == at);
                    behind.extend(twin.map(|twin| (vertex, twin)));
                }
            }
        }
        behind.sort_unstable();
        behind.dedup();
        if behind.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            continue;
        }
        back_of.extend(behind);
        for &t in card {
            match opposite[t] {
                None => drop(single.insert(smallest_first(triangles[t]))),
                Some(_) => keep[t] = is_front[t] == Some(true),
            }
        }
    }

    let fronts = triangles
        .iter()
        .zip(keep)
        .filter(|&(_, keep)| keep)
        .flat_map(|(&triangle, _)| triangle)
        .collect();
    Sides {
        fronts,
        single,
        back_of,
    }
}

/// What [`grow_cards`] does to a simplified group.
#[derive(Default)]
struct CardGrowth {
    /// One new vertex per vertex of a grown piece: the vertex it copies and its new position.
    /// Empty when no area was lost.
    vertices: Vec<(u32, Vec3)>,
    /// How far the farthest vertex moved, added to the group's error.
    extra_error: f32,
}

/// [`MeshletBuildOptions::preserve_card_area`] for one group: the pieces of `simplified` (triangles
/// connected through shared positions) that hold no locked vertex grow about their area-weighted
/// centres by one factor, so the summed area of `simplified` matches `original` again (the growth
/// capped at [`MAX_CARD_GROWTH`]). `None` when less than [`MIN_CARD_AREA`] of the area can be kept.
fn grow_cards(
    original: &[u32],
    simplified: &[u32],
    vertex_buffer: &[u8],
    vertex_stride: usize,
    vertex_locks: &[bool],
) -> Option<CardGrowth> {
    let position =
        |v: u32| *bytemuck::from_bytes::<Vec3>(&vertex_buffer[v as usize * vertex_stride..][..12]);
    let area = |t: &[u32; 3]| {
        let (a, b, c) = (position(t[0]), position(t[1]), position(t[2]));
        (b - a).cross(c - a).length() * 0.5
    };
    let original_area: f32 = original.as_chunks::<3>().0.iter().map(area).sum();
    let simplified_area: f32 = simplified.as_chunks::<3>().0.iter().map(area).sum();
    if simplified_area >= original_area * 0.999 {
        return Some(CardGrowth::default());
    }

    // Pieces by shared positions (quantized to the bit, like meshopt's position remap).
    let key = |v: u32| position(v).to_array().map(f32::to_bits);
    let mut parent: HashMap<[u32; 3], [u32; 3]> = HashMap::default();
    fn find(parent: &mut HashMap<[u32; 3], [u32; 3]>, mut k: [u32; 3]) -> [u32; 3] {
        while let Some(&p) = parent.get(&k) {
            if p == k {
                break;
            }
            k = p;
        }
        k
    }
    for t in simplified.as_chunks::<3>().0 {
        let roots = t.iter().map(|&v| {
            let k = key(v);
            parent.entry(k).or_insert(k);
            find(&mut parent, k)
        });
        let roots: SmallVec<[[u32; 3]; 3]> = roots.collect();
        for r in &roots[1..] {
            parent.insert(*r, roots[0]);
        }
    }

    #[derive(Default)]
    struct Piece {
        area: f32,
        weighted_centre: Vec3,
        locked: bool,
    }
    let mut pieces: HashMap<[u32; 3], Piece> = HashMap::default();
    for t in simplified.as_chunks::<3>().0 {
        let root = find(&mut parent, key(t[0]));
        let piece = pieces.entry(root).or_default();
        let a = area(t);
        piece.area += a;
        piece.weighted_centre += a * (position(t[0]) + position(t[1]) + position(t[2])) / 3.0;
        piece.locked |= t.iter().any(|&v| vertex_locks[v as usize]);
    }
    let (fixed, free) = pieces.values().fold((0.0, 0.0), |(fixed, free), p| {
        if p.locked || p.area <= 0.0 {
            (fixed + p.area, free)
        } else {
            (fixed, free + p.area)
        }
    });
    let scale = if free > 0.0 {
        ((original_area - fixed).max(free) / free)
            .sqrt()
            .min(MAX_CARD_GROWTH)
    } else {
        1.0
    };
    if fixed + free * scale * scale < original_area * MIN_CARD_AREA {
        return None;
    }

    let mut growth = CardGrowth::default();
    if scale <= 1.0 {
        return Some(growth);
    }
    let mut done = HashMap::<u32, ()>::default();
    for &v in simplified {
        if done.insert(v, ()).is_some() {
            continue;
        }
        let piece = &pieces[&find(&mut parent, key(v))];
        if piece.locked || piece.area <= 0.0 {
            continue;
        }
        let centre = piece.weighted_centre / piece.area;
        let offset = position(v) - centre;
        growth.vertices.push((v, centre + offset * scale));
        growth.extra_error = growth.extra_error.max(offset.length() * (scale - 1.0));
    }
    Some(growth)
}

/// For the solid meshes, per vertex, whether its position holds a split: two UVs, or two normals farther
/// apart than [`HARD_EDGE_COS`]. Levels keep them while that has the smaller error (see
/// [`simplify_across_charts`]).
///
/// Many solids have a normal per face or nearly so, thus several vertices at nearly every position.
/// meshopt does not move a position with more than two on its own, so such a mesh would get no
/// coarser level at all.
fn protected_splits(
    vertex_buffer: &[u8],
    vertex_stride: usize,
    position_only_vertex_remap: &[u32],
) -> Vec<bool> {
    let read = |v: u32| -> (Vec3, Vec2) {
        let v: [f32; 8] =
            bytemuck::pod_read_unaligned(&vertex_buffer[v as usize * vertex_stride..][..32]);
        (Vec3::new(v[3], v[4], v[5]), Vec2::new(v[6], v[7]))
    };
    let mut at_position: Vec<SmallVec<[u32; 4]>> = Vec::new();
    at_position.resize_with(position_only_vertex_remap.len(), SmallVec::new);
    for (vertex, &root) in position_only_vertex_remap.iter().enumerate() {
        at_position[root as usize].push(vertex as u32);
    }
    let mut protected = vec![false; position_only_vertex_remap.len()];
    for vertices in &at_position {
        let split = vertices
            .iter()
            .tuple_combinations()
            .any(|(&a, &b)| is_split(read(a), read(b)));
        if split {
            for &vertex in vertices {
                protected[vertex as usize] = true;
            }
        }
    }
    protected
}

/// The flags per vertex of [`simplify_across_splits`]: locked, and protected (see [`protected_splits`]).
fn split_flags(vertex_locks: &[bool], protected: &[bool]) -> Vec<u8> {
    const LOCK: u8 = 1; // meshopt_SimplifyVertex_Lock
    const PROTECT: u8 = 2; // meshopt_SimplifyVertex_Protect
    assert_eq!(vertex_locks.len(), protected.len());
    vertex_locks
        .iter()
        .zip(protected)
        .map(|(&lock, &protect)| if lock { LOCK } else { 0 } | if protect { PROTECT } else { 0 })
        .collect()
}

/// Simplifies to about half the triangles, as [`simplify_with_attributes_and_locks`], but may collapse
/// where the vertices at one position differ in their normals, unless `flags` protect them. Returns the
/// indices and the error in the mesh's units.
///
/// The vertices are packed as [`validate_input_mesh`] wants them: position, normal, UV.
#[expect(
    unsafe_code,
    reason = "the safe wrapper takes no flags per vertex other than the lock"
)]
fn simplify_across_splits(
    indices: &[u32],
    vertex_buffer: &[u8],
    vertex_stride: usize,
    flags: &[u8],
) -> (Vec<u32>, f32) {
    const NORMAL_OFFSET: usize = 12;
    const NORMAL_WEIGHTS: [f32; 3] = [0.5; 3];
    if indices.is_empty() {
        return (Vec::new(), 0.0);
    }
    assert!(indices.len().is_multiple_of(3), "not a triangle list");
    assert!(
        vertex_stride.is_multiple_of(size_of::<f32>())
            && (NORMAL_OFFSET + size_of_val(&NORMAL_WEIGHTS)..=256).contains(&vertex_stride),
        "a stride of {vertex_stride}"
    );
    assert_eq!(vertex_buffer.len(), flags.len() * vertex_stride);
    assert!(
        indices.iter().all(|&i| (i as usize) < flags.len()),
        "an index past the last vertex"
    );
    // Checks the alignment.
    let vertices: &[f32] = bytemuck::cast_slice(vertex_buffer);
    let normals = &vertices[NORMAL_OFFSET / size_of::<f32>()..];

    let mut simplified = vec![0; indices.len()];
    let mut error = 0.0;
    // SAFETY: meshopt reads `indices.len()` indices, all below `flags.len()`, the number of vertices. Of
    // each vertex it reads one flag, and 3 floats from the start of the vertex and 3 from its normal,
    // both within the stride checked above, in a buffer of that many strides. It writes at most
    // `indices.len()` indices to `simplified`, which has that length, and one float to `error`. It keeps
    // no pointer.
    let count = unsafe {
        meshopt::ffi::meshopt_simplifyWithAttributes(
            simplified.as_mut_ptr(),
            indices.as_ptr(),
            indices.len(),
            vertices.as_ptr(),
            flags.len(),
            vertex_stride,
            normals.as_ptr(),
            vertex_stride,
            NORMAL_WEIGHTS.as_ptr(),
            NORMAL_WEIGHTS.len(),
            flags.as_ptr(),
            indices.len() / 2,
            f32::MAX,
            (SimplifyOptions::Sparse
                | SimplifyOptions::ErrorAbsolute
                | SimplifyOptions::Permissive)
                .bits(),
            &mut error,
        )
    };
    simplified.truncate(count);
    (simplified, error)
}

/// Added to an index of [`JoinedCharts::indices`] that counts [`JoinedCharts::vertices`].
const NEW_VERTEX: u32 = 1 << 31;

/// A vertex for a triangle that reaches over the edge of its chart: at the position of `position_of`, with
/// the normal and the UV of the triangle's own chart.
struct ChartVertex {
    position_of: u32,
    normal: Vec3,
    uv: Vec2,
}

/// A group of a solid mesh, simplified across its UV seams and hard edges.
struct JoinedCharts {
    /// The triangles. An index from [`NEW_VERTEX`] on is one of `vertices`.
    indices: Vec<u32>,
    vertices: Vec<ChartVertex>,
    /// In the mesh's units: how far the surface moved, and at least the side of a square as large as the
    /// largest triangle that reaches over the edge of its chart.
    error: f32,
}

/// Whether two vertices at one position are on two sides of a UV seam or of a hard edge.
fn is_split((normal_a, uv_a): (Vec3, Vec2), (normal_b, uv_b): (Vec3, Vec2)) -> bool {
    uv_a.distance_squared(uv_b) > 1e-10 || normal_a.dot(normal_b) <= HARD_EDGE_COS
}

/// The charts of a group: the parts of its surface within which UVs and normals run on.
struct Charts {
    /// Per vertex of the group its chart.
    of: HashMap<u32, u32>,
    /// Per position and chart a vertex of the group.
    vertex_at: HashMap<(u32, u32), u32>,
    /// Per chart the smallest and the largest UV.
    bounds: Vec<(Vec2, Vec2)>,
    /// Per vertex its largest triangle.
    largest: HashMap<u32, (f32, [u32; 3])>,
}

impl Charts {
    fn new(
        indices: &[u32],
        position: impl Fn(u32) -> Vec3,
        surface: impl Fn(u32) -> (Vec3, Vec2),
        remap: &[u32],
    ) -> Self {
        fn find(parent: &mut [u32], mut v: u32) -> u32 {
            while parent[v as usize] != v {
                parent[v as usize] = parent[parent[v as usize] as usize];
                v = parent[v as usize];
            }
            v
        }
        // In the order of their first use, so that nothing hangs on the order of a map.
        let mut ids = HashMap::<u32, u32>::default();
        let mut vertices = Vec::new();
        for &v in indices {
            ids.entry(v).or_insert_with(|| {
                vertices.push(v);
                vertices.len() as u32 - 1
            });
        }
        let mut parent: Vec<u32> = (0..vertices.len() as u32).collect();
        let mut join = |a: u32, b: u32| {
            let (a, b) = (find(&mut parent, a), find(&mut parent, b));
            parent[a.max(b) as usize] = a.min(b);
        };
        let mut largest = HashMap::<u32, (f32, [u32; 3])>::default();
        for &t in indices.as_chunks::<3>().0 {
            let [a, b, c] = t.map(|v| ids[&v]);
            join(a, b);
            join(b, c);
            let [a, b, c] = t.map(&position);
            let area = (b - a).cross(c - a).length() * 0.5;
            for v in t {
                let of_vertex = largest.entry(v).or_insert((area, t));
                if area > of_vertex.0 {
                    *of_vertex = (area, t);
                }
            }
        }
        let mut at_position = HashMap::<u32, SmallVec<[u32; 4]>>::default();
        for (id, &v) in vertices.iter().enumerate() {
            let others = at_position.entry(remap[v as usize]).or_default();
            for &other in others.iter() {
                if !is_split(surface(v), surface(vertices[other as usize])) {
                    join(id as u32, other);
                }
            }
            others.push(id as u32);
        }

        let mut of = HashMap::default();
        let mut vertex_at = HashMap::default();
        let mut bounds = vec![(Vec2::MAX, Vec2::MIN); vertices.len()];
        for (id, &v) in vertices.iter().enumerate() {
            let chart = find(&mut parent, id as u32);
            of.insert(v, chart);
            vertex_at.entry((remap[v as usize], chart)).or_insert(v);
            let (min, max) = &mut bounds[chart as usize];
            let uv = surface(v).1;
            (*min, *max) = (min.min(uv), max.max(uv));
        }
        Self {
            of,
            vertex_at,
            bounds,
            largest,
        }
    }

    /// The chart a triangle shows, the first of those with the most of its corners, and per corner the
    /// vertex of that chart at its position. A corner without one has a guessed UV.
    fn of_triangle(&self, corners: [u32; 3], remap: &[u32]) -> (u32, [Option<u32>; 3]) {
        let of_corner = corners.map(|v| self.of[&v]);
        let in_chart =
            |chart: u32| corners.map(|v| self.vertex_at.get(&(remap[v as usize], chart)).copied());
        let mut chart = of_corner[0];
        let mut found = in_chart(chart);
        for other in [of_corner[1], of_corner[2]] {
            let of_other = in_chart(other);
            if of_other.iter().flatten().count() > found.iter().flatten().count() {
                (chart, found) = (other, of_other);
            }
        }
        (chart, found)
    }
}

/// Whether `point` lies over or under the triangle, no farther from its plane than `reach`, and farther
/// than `reach` from each of its corners.
fn under_triangle([a, b, c]: [Vec3; 3], point: Vec3, reach: f32) -> bool {
    if [a, b, c]
        .iter()
        .any(|corner| corner.distance(point) <= reach)
    {
        return false;
    }
    let normal = (b - a).cross(c - a);
    let twice_area = normal.length();
    if twice_area <= 0.0 {
        return false;
    }
    let normal = normal / twice_area;
    (point - a).dot(normal).abs() <= reach
        && [(a, b), (b, c), (c, a)]
            .iter()
            .all(|&(from, to)| (to - from).cross(point - from).dot(normal) >= 0.0)
}

/// Locks vertices of a group under `large` triangles of its simplification, one in each cell of `spacing`
/// units they reach through, so that the next simplification has to end at them. Whether it locked a new one.
fn anchor(
    flags: &mut [u8],
    indices: &[u32],
    position: impl Fn(u32) -> Vec3,
    remap: &[u32],
    large: &[[Vec3; 3]],
    spacing: f32,
) -> bool {
    let cell = |point: Vec3| (point / spacing).floor().as_ivec3().to_array();
    let mut taken = HashSet::<[i32; 3]>::default();
    for &v in indices {
        if flags[v as usize] != 0 {
            taken.insert(cell(position(v)));
        }
    }
    let mut chosen = HashSet::<u32>::default();
    // In the order of the indices, so that nothing hangs on the order of a set.
    for &v in indices {
        let point = position(v);
        if flags[v as usize] == 0
            && !taken.contains(&cell(point))
            && large
                .iter()
                .any(|&triangle| under_triangle(triangle, point, spacing * 0.5))
        {
            taken.insert(cell(point));
            chosen.insert(remap[v as usize]);
        }
    }
    for &v in indices {
        if chosen.contains(&remap[v as usize]) {
            flags[v as usize] = 1; // meshopt_SimplifyVertex_Lock
        }
    }
    !chosen.is_empty()
}

/// Simplifies a group of a solid mesh to about half its triangles, across UV seams and hard edges.
///
/// A generated texture atlas can have thousands of charts, some of a few triangles. If every level kept
/// their edges ([`protected_splits`]), the levels would end when little but edges is left, at a hundred
/// thousand triangles on a model of a metre: far away, all of them fall into a few pixels.
///
/// meshopt gives a vertex that moves onto a seam one of the vertices there, whatever its chart. So every
/// triangle gets the vertices of one chart, the one most of its corners have a vertex in. For a corner
/// that has none, the chart's UVs are drawn on from the triangle's first corner in it, within the
/// chart's bounds. What such a triangle shows is only near to what was there, so it counts as an
/// error: it is drawn where it covers about a pixel at most.
///
/// That error is the group's and that of every coarser one, so one large triangle of this kind would keep
/// them all fine. They come where a flat part collapses at no distance at all. Where one is larger than
/// [`GUESSED_SIDE`] asks, vertices under it are locked and the group is simplified again.
///
/// `None` if too much is left.
fn simplify_across_charts(
    indices: &[u32],
    vertex_buffer: &[u8],
    vertex_stride: usize,
    position_only_vertex_remap: &[u32],
    vertex_locks: &[bool],
) -> Option<JoinedCharts> {
    let read = |v: u32| -> [f32; 8] {
        bytemuck::pod_read_unaligned(&vertex_buffer[v as usize * vertex_stride..][..32])
    };
    let position = |v: u32| Vec3::from_slice(&read(v)[0..3]);
    let surface = |v: u32| {
        let vertex = read(v);
        (
            Vec3::from_slice(&vertex[3..6]),
            Vec2::from_slice(&vertex[6..8]),
        )
    };

    let mut flags: Vec<u8> = vertex_locks.iter().map(|&lock| u8::from(lock)).collect();
    let before = triangle_area(indices, vertex_buffer, vertex_stride);
    let charts = Charts::new(indices, position, surface, position_only_vertex_remap);
    // The triangles, the error of their surface, and the side of the largest one with a guessed texture.
    let mut best: Option<(Vec<u32>, f32, f32)> = None;
    for _ in 0..=ANCHOR_ROUNDS {
        let (simplified, error) =
            simplify_across_splits(indices, vertex_buffer, vertex_stride, &flags);
        if simplified.len() as f32 / indices.len() as f32 > SIMPLIFICATION_FAILURE_PERCENTAGE {
            break;
        }
        let after = triangle_area(&simplified, vertex_buffer, vertex_stride);
        let error = error.max(lost_area_error(before, after));
        let mean_side = (after / (simplified.len() / 3).max(1) as f32).sqrt();
        let limit = error.max(GUESSED_SIDE * mean_side);
        let (mut large, mut guessed) = (Vec::new(), 0.0f32);
        for &corners in simplified.as_chunks::<3>().0 {
            let (_, found) = charts.of_triangle(corners, position_only_vertex_remap);
            if found.iter().all(Option::is_some) {
                continue;
            }
            let [a, b, c] = corners.map(position);
            let side = ((b - a).cross(c - a).length() * 0.5).sqrt();
            guessed = guessed.max(side);
            if side > limit {
                large.push([a, b, c]);
            }
        }
        if best
            .as_ref()
            .is_none_or(|&(_, error_before, guessed_before)| {
                error.max(guessed) < error_before.max(guessed_before)
            })
        {
            best = Some((simplified, error, guessed));
        }
        let anchored = !large.is_empty()
            && anchor(
                &mut flags,
                indices,
                position,
                position_only_vertex_remap,
                &large,
                limit,
            );
        if !anchored {
            break;
        }
    }
    let (mut simplified, error, guessed) = best?;

    let mut vertices = Vec::new();
    let mut new_ids = HashMap::<(u32, u32), u32>::default();
    for t in simplified.as_chunks_mut::<3>().0 {
        let corners = *t;
        let (chart, found) = charts.of_triangle(corners, position_only_vertex_remap);
        let base = found.iter().flatten().next().copied().unwrap_or(corners[0]);
        for ((corner, vertex), found) in corners.into_iter().zip(t).zip(found) {
            *vertex = found.unwrap_or_else(|| {
                *new_ids
                    .entry((position_only_vertex_remap[corner as usize], chart))
                    .or_insert_with(|| {
                        let (min, max) = charts.bounds[chart as usize];
                        let uv = drawn_on_uv(
                            charts.largest[&base].1.map(|v| (position(v), surface(v).1)),
                            (position(base), surface(base).1),
                            position(corner),
                        );
                        vertices.push(ChartVertex {
                            position_of: corner,
                            normal: surface(base).0,
                            uv: uv.clamp(min, max),
                        });
                        NEW_VERTEX + vertices.len() as u32 - 1
                    })
            });
        }
    }
    Some(JoinedCharts {
        indices: simplified,
        vertices,
        error: error.max(guessed),
    })
}

/// The UV at `to`, from the UV at `from` and the way UVs run over `triangle`.
fn drawn_on_uv(triangle: [(Vec3, Vec2); 3], from: (Vec3, Vec2), to: Vec3) -> Vec2 {
    let [(a, uv_a), (b, uv_b), (c, uv_c)] = triangle;
    let (ab, ac, way) = (b - a, c - a, to - from.0);
    // `way` in the plane of the triangle, as shares of its two edges.
    let (bb, bc, cc) = (ab.dot(ab), ab.dot(ac), ac.dot(ac));
    let determinant = bb * cc - bc * bc;
    if determinant <= bb * cc * 1e-6 {
        return from.1;
    }
    let (wb, wc) = (way.dot(ab), way.dot(ac));
    let u = (wb * cc - wc * bc) / determinant;
    let v = (wc * bb - wb * bc) / determinant;
    from.1 + (uv_b - uv_a) * u + (uv_c - uv_a) * v
}

/// The error a loss of surface stands for: a quarter of the side of a square of the lost area.
///
/// meshopt's error is a distance. Twigs and berries thinner than it vanish as a whole, one by one, and
/// a bush gets see-through long before the distance shows. With this, a group is replaced where
/// what it loses covers about four by four pixels at most.
fn lost_area_error(before: f32, after: f32) -> f32 {
    let lost = before - after;
    if lost > before * LOST_AREA_SHARE {
        0.25 * lost.sqrt()
    } else {
        0.0
    }
}

fn triangle_area(indices: &[u32], vertex_buffer: &[u8], vertex_stride: usize) -> f32 {
    let position = |v: u32| -> Vec3 {
        bytemuck::pod_read_unaligned(&vertex_buffer[v as usize * vertex_stride..][..12])
    };
    let triangles = indices.as_chunks::<3>().0.iter();
    triangles
        .map(|&[a, b, c]| {
            let a = position(a);
            (position(b) - a).cross(position(c) - a).length() * 0.5
        })
        .sum()
}

/// `split_flags`: of a solid mesh, `None` for cards.
fn simplify_meshlet_group(
    group_indices: &[u32],
    vertices: &VertexDataAdapter<'_>,
    vertex_buffer: &[u8],
    vertex_stride: usize,
    vertex_locks: &[bool],
    split_flags: Option<&[u8]>,
) -> Option<(Vec<u32>, f32)> {
    // Simplify the group to ~50% triangle count
    let (simplified_group_indices, error) = if let Some(split_flags) = split_flags {
        let (indices, error) =
            simplify_across_splits(group_indices, vertex_buffer, vertex_stride, split_flags);
        let before = triangle_area(group_indices, vertex_buffer, vertex_stride);
        let after = triangle_area(&indices, vertex_buffer, vertex_stride);
        (indices, error.max(lost_area_error(before, after)))
    } else {
        let mut error = 0.0;
        let indices = simplify_with_attributes_and_locks(
            group_indices,
            vertices,
            bytemuck::cast_slice(&vertex_buffer[12..16]),
            &[0.5; 3],
            vertex_stride,
            vertex_locks,
            group_indices.len() / 2,
            f32::MAX,
            SimplifyOptions::Sparse | SimplifyOptions::ErrorAbsolute,
            Some(&mut error),
        );
        (indices, error)
    };

    // Check if we were able to simplify
    if simplified_group_indices.len() as f32 / group_indices.len() as f32
        > SIMPLIFICATION_FAILURE_PERCENTAGE
    {
        return None;
    }

    Some((simplified_group_indices, error))
}

/// `Meshlet::start_vertex_position_bit` counts the bits of one mesh in a `u32`.
fn check_vertex_position_bits(bits: usize) -> Result<(), MeshToMeshletMeshConversionError> {
    if u32::try_from(bits).is_err() {
        return Err(MeshToMeshletMeshConversionError::TooManyVertexPositionBits { bits });
    }
    Ok(())
}

fn merge_meshlets(meshlets: &mut Meshlets, merge: Meshlets) {
    let vertex_offset = meshlets.vertices.len() as u32;
    let triangle_offset = meshlets.triangles.len() as u32;
    meshlets.vertices.extend_from_slice(&merge.vertices);
    meshlets.triangles.extend_from_slice(&merge.triangles);
    meshlets
        .meshlets
        .extend(merge.meshlets.into_iter().map(|mut meshlet| {
            meshlet.vertex_offset += vertex_offset;
            meshlet.triangle_offset += triangle_offset;
            meshlet
        }));
}

fn build_and_compress_per_meshlet_vertex_data(
    meshlet: &meshopt_Meshlet,
    meshlet_vertex_ids: &[u32],
    vertex_buffer: &[u8],
    vertex_stride: usize,
    vertex_positions: &mut BitVec<u32, Lsb0>,
    vertex_normals: &mut Vec<u32>,
    vertex_uvs: &mut Vec<Vec2>,
    meshlets: &mut Vec<Meshlet>,
    vertex_position_quantization_factor: u8,
) {
    let start_vertex_position_bit = vertex_positions.len() as u32;
    let start_vertex_attribute_id = vertex_normals.len() as u32;

    let quantization_factor =
        (1 << vertex_position_quantization_factor) as f32 * CENTIMETERS_PER_METER;

    let mut min_quantized_position_channels = IVec3::MAX;
    let mut max_quantized_position_channels = IVec3::MIN;

    // Lossy vertex compression
    let mut quantized_positions = [IVec3::ZERO; 256];
    for (i, vertex_id) in meshlet_vertex_ids.iter().enumerate() {
        // Load source vertex attributes
        let vertex_id_byte = *vertex_id as usize * vertex_stride;
        let vertex_data = &vertex_buffer[vertex_id_byte..(vertex_id_byte + vertex_stride)];
        let position = Vec3::from_slice(bytemuck::cast_slice(&vertex_data[0..12]));
        let normal = Vec3::from_slice(bytemuck::cast_slice(&vertex_data[12..24]));
        let uv = Vec2::from_slice(bytemuck::cast_slice(&vertex_data[24..32]));

        // Copy uncompressed UV
        vertex_uvs.push(uv);

        // Compress normal
        vertex_normals.push(pack2x16snorm(octahedral_encode(normal)));

        // Quantize position to a fixed-point IVec3, to the nearest step on either side of zero.
        // `as_ivec3` alone cuts towards zero, which moved negative positions by up to a whole step:
        // two meshes with a shared edge on different sides of their origins parted there.
        let quantized_position = (position * quantization_factor + 0.5).floor().as_ivec3();
        quantized_positions[i] = quantized_position;

        // Compute per X/Y/Z-channel quantized position min/max for this meshlet
        min_quantized_position_channels = min_quantized_position_channels.min(quantized_position);
        max_quantized_position_channels = max_quantized_position_channels.max(quantized_position);
    }

    // Calculate bits needed to encode each quantized vertex position channel based on the range of each channel
    let range = max_quantized_position_channels - min_quantized_position_channels + 1;
    let bits_per_vertex_position_channel_x = log2(range.x as f32).ceil() as u8;
    let bits_per_vertex_position_channel_y = log2(range.y as f32).ceil() as u8;
    let bits_per_vertex_position_channel_z = log2(range.z as f32).ceil() as u8;

    // Lossless encoding of vertex positions in the minimum number of bits per channel
    for quantized_position in quantized_positions.iter().take(meshlet_vertex_ids.len()) {
        // Remap [range_min, range_max] IVec3 to [0, range_max - range_min] UVec3
        let position = (quantized_position - min_quantized_position_channels).as_uvec3();

        // Store as a packed bitstream
        vertex_positions.extend_from_bitslice(
            &position.x.view_bits::<Lsb0>()[..bits_per_vertex_position_channel_x as usize],
        );
        vertex_positions.extend_from_bitslice(
            &position.y.view_bits::<Lsb0>()[..bits_per_vertex_position_channel_y as usize],
        );
        vertex_positions.extend_from_bitslice(
            &position.z.view_bits::<Lsb0>()[..bits_per_vertex_position_channel_z as usize],
        );
    }

    meshlets.push(Meshlet {
        start_vertex_position_bit,
        start_vertex_attribute_id,
        start_index_id: meshlet.triangle_offset,
        vertex_count_minus_one: (meshlet.vertex_count - 1) as u8,
        triangle_count: meshlet.triangle_count as u8,
        padding: 0,
        bits_per_vertex_position_channel_x,
        bits_per_vertex_position_channel_y,
        bits_per_vertex_position_channel_z,
        vertex_position_quantization_factor,
        min_vertex_position_channel_x: min_quantized_position_channels.x as f32,
        min_vertex_position_channel_y: min_quantized_position_channels.y as f32,
        min_vertex_position_channel_z: min_quantized_position_channels.z as f32,
    });
}

fn merge_spheres(a: BoundingSphere, b: BoundingSphere) -> BoundingSphere {
    let sr = a.radius().min(b.radius());
    let br = a.radius().max(b.radius());
    let len = a.center.distance(b.center);
    // A sphere contains the other. `len == 0` is part of this (same center, bigger radius).
    // A radius of zero is a point, not an empty sphere: meshopt gives a meshlet whose triangles
    // are all degenerate a zero radius at the origin, and it must still be enclosed.
    if len + sr <= br {
        if a.radius() > b.radius() {
            a
        } else {
            b
        }
    } else {
        let radius = (sr + br + len) / 2.0;
        let center =
            (a.center + b.center + (a.radius() - b.radius()) * (a.center - b.center) / len) / 2.0;
        BoundingSphere::new(center, radius)
    }
}

#[derive(Copy, Clone)]
struct TempMeshletCullData {
    aabb: Aabb3d,
    lod_group_sphere: BoundingSphere,
    error: f32,
}

#[derive(Clone)]
struct TempMeshletGroup {
    aabb: Aabb3d,
    lod_bounds: BoundingSphere,
    parent_error: f32,
    meshlets: SmallVec<[u32; TARGET_MESHLETS_PER_GROUP]>,
}

impl Default for TempMeshletGroup {
    fn default() -> Self {
        Self {
            aabb: aabb_default(), // Default AABB to merge into
            lod_bounds: BoundingSphere::new(Vec3A::ZERO, 0.0),
            parent_error: f32::MAX,
            meshlets: SmallVec::new(),
        }
    }
}

// All the BVH build code was stolen from https://github.com/SparkyPotato/radiance/blob/4aa17a3a5be7a0466dc69713e249bbcee9f46057/crates/rad-renderer/src/assets/mesh/virtual_mesh.rs because it works and I'm lazy and don't want to reimplement it
struct TempBvhNode {
    group: u32,
    aabb: Aabb3d,
    children: SmallVec<[u32; 8]>,
}

#[derive(Default)]
struct BvhBuilder {
    nodes: Vec<TempBvhNode>,
    lods: Vec<Range<u32>>,
}

impl BvhBuilder {
    fn add_lod(&mut self, offset: u32, all_groups: &[TempMeshletGroup]) {
        let first = self.nodes.len() as u32;
        self.nodes.extend(
            all_groups
                .iter()
                .enumerate()
                .skip(offset as _)
                .map(|(i, group)| TempBvhNode {
                    group: i as u32,
                    aabb: group.aabb,
                    children: SmallVec::new(),
                }),
        );
        let end = self.nodes.len() as u32;
        if first != end {
            self.lods.push(first..end);
        }
    }

    fn surface_area(&self, nodes: &[u32]) -> f32 {
        nodes
            .iter()
            .map(|&x| self.nodes[x as usize].aabb)
            .reduce(|a, b| a.merge(&b))
            .expect("cannot find surface area of zero nodes")
            .visible_area()
    }

    fn sort_nodes_by_sah(&self, nodes: &mut [u32], splits: [usize; 8]) {
        // We use a BVH8, so just recursively binary split 3 times for near-optimal SAH
        for i in 0..3 {
            let parts = 1 << i; // 2^i
            let nodes_per_split = 8 >> i; // 8 / 2^i
            let half_count = nodes_per_split / 2;
            let mut offset = 0;
            for p in 0..parts {
                let first = p * nodes_per_split;
                let mut s0 = 0;
                let mut s1 = 0;
                for i in 0..half_count {
                    s0 += splits[first + i];
                    s1 += splits[first + half_count + i];
                }
                let c = s0 + s1;
                let nodes = &mut nodes[offset..(offset + c)];
                offset += c;

                let mut cost = f32::MAX;
                let mut axis = 0;
                let key = |x, ax| self.nodes[x as usize].aabb.center()[ax];
                for ax in 0..3 {
                    nodes.sort_unstable_by(|&x, &y| key(x, ax).partial_cmp(&key(y, ax)).unwrap());
                    let (left, right) = nodes.split_at(s0);
                    let c = self.surface_area(left) + self.surface_area(right);
                    if c < cost {
                        axis = ax;
                        cost = c;
                    }
                }
                if axis != 2 {
                    nodes.sort_unstable_by(|&x, &y| {
                        key(x, axis).partial_cmp(&key(y, axis)).unwrap()
                    });
                }
            }
        }
    }

    fn build_temp_inner(&mut self, nodes: &mut [u32], optimize: bool) -> u32 {
        let count = nodes.len();
        if count == 1 {
            nodes[0]
        } else if count <= 8 {
            let i = self.nodes.len();
            self.nodes.push(TempBvhNode {
                group: u32::MAX,
                aabb: aabb_default(),
                children: nodes.iter().copied().collect(),
            });
            i as _
        } else {
            // We need to split the nodes into 8 groups, with the smallest possible tree depth.
            // Additionally, no child should be more than one level deeper than the others.
            // At `l` levels, we can fit upto 8^l nodes.
            // The `max_child_size` is the largest power of 8 <= `count` (any larger and we'd have
            // unfilled nodes).
            // The `min_child_size` is thus 1 level (8 times) smaller.
            // After distributing `min_child_size` to all children, we have distributed
            // `min_child_size * 8` nodes (== `max_child_size`).
            // The remaining nodes are then distributed left to right.
            let max_child_size = 1 << ((count.ilog2() / 3) * 3);
            let min_child_size = max_child_size >> 3;
            let max_extra_per_node = max_child_size - min_child_size;
            let mut extra = count - max_child_size; // 8 * min_child_size
            let splits = core::array::from_fn(|_| {
                let size = extra.min(max_extra_per_node);
                extra -= size;
                min_child_size + size
            });

            if optimize {
                self.sort_nodes_by_sah(nodes, splits);
            }

            let mut offset = 0;
            let children = splits
                .into_iter()
                .map(|size| {
                    let i = self.build_temp_inner(&mut nodes[offset..(offset + size)], optimize);
                    offset += size;
                    i
                })
                .collect();

            let i = self.nodes.len();
            self.nodes.push(TempBvhNode {
                group: u32::MAX,
                aabb: aabb_default(),
                children,
            });
            i as _
        }
    }

    fn build_temp(&mut self) -> u32 {
        let mut lods = Vec::with_capacity(self.lods.len());
        for lod in core::mem::take(&mut self.lods) {
            let mut lod: Vec<_> = lod.collect();
            let root = self.build_temp_inner(&mut lod, true);
            let node = &self.nodes[root as usize];
            if node.group != u32::MAX || node.children.len() == 8 {
                lods.push(root);
            } else {
                lods.extend(node.children.iter().copied());
            }
        }
        self.build_temp_inner(&mut lods, false)
    }

    fn build_inner(
        &self,
        groups: &[TempMeshletGroup],
        out: &mut Vec<BvhNode>,
        max_depth: &mut u32,
        node: u32,
        depth: u32,
    ) -> u32 {
        *max_depth = depth.max(*max_depth);
        let node = &self.nodes[node as usize];
        let onode = out.len();
        out.push(BvhNode::default());

        for (i, &child_id) in node.children.iter().enumerate() {
            let child = &self.nodes[child_id as usize];
            if child.group != u32::MAX {
                let group = &groups[child.group as usize];
                let out = &mut out[onode];
                out.aabbs[i] = aabb_to_meshlet(group.aabb, group.parent_error, group.meshlets[0]);
                out.lod_bounds[i] = sphere_to_meshlet(group.lod_bounds);
                out.child_counts[i] = group.meshlets[1] as _;
            } else {
                let child_id = self.build_inner(groups, out, max_depth, child_id, depth + 1);
                let child = &out[child_id as usize];
                let mut aabb = aabb_default();
                let mut parent_error = 0.0f32;
                let mut lod_bounds: Option<BoundingSphere> = None;
                for i in 0..8 {
                    if child.child_counts[i] == 0 {
                        break;
                    }

                    aabb = aabb.merge(&Aabb3d::new(
                        child.aabbs[i].center,
                        child.aabbs[i].half_extent,
                    ));
                    let child_bounds =
                        BoundingSphere::new(child.lod_bounds[i].center, child.lod_bounds[i].radius);
                    lod_bounds = Some(match lod_bounds {
                        Some(lod_bounds) => merge_spheres(lod_bounds, child_bounds),
                        None => child_bounds,
                    });
                    parent_error = parent_error.max(child.aabbs[i].error);
                }

                let out = &mut out[onode];
                out.aabbs[i] = aabb_to_meshlet(aabb, parent_error, child_id);
                out.lod_bounds[i] =
                    sphere_to_meshlet(lod_bounds.unwrap_or(BoundingSphere::new(Vec3A::ZERO, 0.0)));
                out.child_counts[i] = u8::MAX;
            }
        }

        onode as _
    }

    fn build(
        mut self,
        meshlets: &mut Meshlets,
        mut groups: Vec<TempMeshletGroup>,
        cull_data: &mut Vec<TempMeshletCullData>,
    ) -> (Vec<BvhNode>, MeshletAabb, u32) {
        // The BVH requires group meshlets to be contiguous, so remap them first.
        let mut remap = Vec::with_capacity(meshlets.meshlets.len());
        let mut remapped_cull_data = Vec::with_capacity(cull_data.len());
        for group in groups.iter_mut() {
            let first = remap.len() as u32;
            let count = group.meshlets.len() as u32;
            remap.extend(
                group
                    .meshlets
                    .iter()
                    .map(|&m| meshlets.meshlets[m as usize]),
            );
            remapped_cull_data.extend(group.meshlets.iter().map(|&m| cull_data[m as usize]));
            group.meshlets.resize(2, 0);
            group.meshlets[0] = first;
            group.meshlets[1] = count;
        }
        meshlets.meshlets = remap;
        *cull_data = remapped_cull_data;

        let mut out = vec![];
        let mut aabb = aabb_default();
        let mut max_depth = 0;

        if self.nodes.len() == 1 {
            let mut o = BvhNode::default();
            let group = &groups[0];
            o.aabbs[0] = aabb_to_meshlet(group.aabb, group.parent_error, group.meshlets[0]);
            o.lod_bounds[0] = sphere_to_meshlet(group.lod_bounds);
            o.child_counts[0] = group.meshlets[1] as _;
            out.push(o);
            aabb = group.aabb;
            max_depth = 1;
        } else {
            let root = self.build_temp();
            let root = self.build_inner(&groups, &mut out, &mut max_depth, root, 1);
            assert_eq!(root, 0, "root must be 0");

            let root = &out[0];
            for i in 0..8 {
                if root.child_counts[i] == 0 {
                    break;
                }

                aabb = aabb.merge(&Aabb3d::new(
                    root.aabbs[i].center,
                    root.aabbs[i].half_extent,
                ));
            }
        }

        let mut reachable = vec![false; meshlets.meshlets.len()];
        verify_bvh(&out, cull_data, &mut reachable, 0);
        assert!(
            reachable.iter().all(|&x| x),
            "all meshlets must be reachable"
        );

        (
            out,
            MeshletAabb {
                center: aabb.center().into(),
                half_extent: aabb.half_size().into(),
            },
            max_depth,
        )
    }
}

/// The smallest slack [`verify_bvh`] gives a parent sphere over a child sphere.
const SPHERE_TOLERANCE_MIN: f32 = 0.0001;

/// How far a child sphere may stick out of its parent sphere (`verify_bvh`) and still count as
/// inside: the merged spheres are computed in `f32`, so their rounding grows with the distance of
/// the spheres from the mesh's origin. 64 f32 steps (`f32::EPSILON` is one step at 1.0) of the
/// largest coordinate or radius involved, at least [`SPHERE_TOLERANCE_MIN`]. At 40 000 units from
/// the origin (400 m in centimetres) that is 0.3 units, far below any level's error there.
fn sphere_tolerance(parent: BoundingSphere, child: BoundingSphere) -> f32 {
    let magnitude = parent
        .center
        .abs()
        .max_element()
        .max(child.center.abs().max_element())
        + parent.radius().max(child.radius());
    (64.0 * <f32>::EPSILON * magnitude).max(SPHERE_TOLERANCE_MIN)
}

fn verify_bvh(
    out: &[BvhNode],
    cull_data: &[TempMeshletCullData],
    reachable: &mut [bool],
    node: u32,
) {
    let node = &out[node as usize];
    for i in 0..8 {
        let sphere = node.lod_bounds[i];
        let error = node.aabbs[i].error;
        if node.child_counts[i] == u8::MAX {
            let child = &out[node.aabbs[i].child_offset as usize];
            for i in 0..8 {
                if child.child_counts[i] == 0 {
                    break;
                }
                assert!(
                    child.aabbs[i].error <= error,
                    "BVH errors are not monotonic"
                );
                let sphere_error = (sphere.center - child.lod_bounds[i].center).length()
                    - (sphere.radius - child.lod_bounds[i].radius);
                let tolerance = sphere_tolerance(
                    BoundingSphere::new(sphere.center, sphere.radius),
                    BoundingSphere::new(child.lod_bounds[i].center, child.lod_bounds[i].radius),
                );
                assert!(
                    sphere_error <= tolerance,
                    "BVH lod spheres are not monotonic ({sphere_error})"
                );
            }
            verify_bvh(out, cull_data, reachable, node.aabbs[i].child_offset);
        } else {
            for m in 0..node.child_counts[i] as u32 {
                let mid = (m + node.aabbs[i].child_offset) as usize;
                let meshlet = &cull_data[mid];
                assert!(meshlet.error <= error, "meshlet errors are not monotonic");
                let sphere_error = (Vec3A::from(sphere.center) - meshlet.lod_group_sphere.center)
                    .length()
                    - (sphere.radius - meshlet.lod_group_sphere.radius());
                let tolerance = sphere_tolerance(
                    BoundingSphere::new(sphere.center, sphere.radius),
                    meshlet.lod_group_sphere,
                );
                assert!(
                    sphere_error <= tolerance,
                    "meshlet lod spheres are not monotonic: ({sphere_error})"
                );
                reachable[mid] = true;
            }
        }
    }
}

fn aabb_default() -> Aabb3d {
    Aabb3d {
        min: Vec3A::INFINITY,
        max: Vec3A::NEG_INFINITY,
    }
}

fn aabb_to_meshlet(aabb: Aabb3d, error: f32, child_offset: u32) -> MeshletAabbErrorOffset {
    MeshletAabbErrorOffset {
        center: aabb.center().into(),
        error,
        half_extent: aabb.half_size().into(),
        child_offset,
    }
}

fn sphere_to_meshlet(sphere: BoundingSphere) -> MeshletBoundingSphere {
    MeshletBoundingSphere {
        center: sphere.center.into(),
        radius: sphere.radius(),
    }
}

// TODO: Precise encode variant
fn octahedral_encode(v: Vec3) -> Vec2 {
    let n = v / (v.x.abs() + v.y.abs() + v.z.abs());
    let octahedral_wrap = (1.0 - n.yx().abs())
        * Vec2::new(
            if n.x >= 0.0 { 1.0 } else { -1.0 },
            if n.y >= 0.0 { 1.0 } else { -1.0 },
        );
    if n.z >= 0.0 {
        n.xy()
    } else {
        octahedral_wrap
    }
}

/// The inverse of [`octahedral_encode`].
fn octahedral_decode(v: Vec2) -> Vec3 {
    let n = Vec3::new(v.x, v.y, 1.0 - v.x.abs() - v.y.abs());
    let t = (-n.z).max(0.0);
    let wrap = |c: f32| if c >= 0.0 { -t } else { t };
    (n + Vec3::new(wrap(n.x), wrap(n.y), 0.0)).normalize()
}

// https://www.w3.org/TR/WGSL/#unpack2x16snorm-builtin
fn unpack2x16snorm(v: u32) -> Vec2 {
    let v: [i16; 2] = bytemuck::cast(v);
    Vec2::new(v[0] as f32, v[1] as f32).max(Vec2::splat(-32767.0)) / 32767.0
}

// https://www.w3.org/TR/WGSL/#pack2x16snorm-builtin
fn pack2x16snorm(v: Vec2) -> u32 {
    let v = v.clamp(Vec2::NEG_ONE, Vec2::ONE);
    let v = (v * 32767.0 + 0.5).floor().as_i16vec2();
    bytemuck::cast(v)
}

/// An error produced by [`MeshletMesh::from_mesh`].
#[derive(Error, Debug)]
pub enum MeshToMeshletMeshConversionError {
    #[error("Mesh primitive topology is not TriangleList")]
    WrongMeshPrimitiveTopology,
    #[error("Mesh vertex attributes must be {required:?}, but got {provided:?}")]
    WrongMeshVertexAttributes {
        required: [MeshVertexAttribute; 3],
        provided: Vec<MeshVertexAttribute>,
    },
    #[error("Mesh has no indices")]
    MeshMissingIndices,
    #[error("Mesh has {vertices} vertices, but {locks} vertex locks were given")]
    WrongLockCount { vertices: usize, locks: usize },
    #[error(
        "Mesh is too large: its vertex positions need {bits} bits, one mesh can hold {}; split it",
        u32::MAX
    )]
    TooManyVertexPositionBits { bits: usize },
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_mesh::VertexAttributeValues;
    use std::collections::BTreeSet;

    const SPACING: f32 = 0.5;
    const SIDE: usize = 65;

    #[test]
    fn a_mesh_past_the_position_offsets_is_an_error() {
        assert!(check_vertex_position_bits(u32::MAX as usize).is_ok());
        let error = check_vertex_position_bits(u32::MAX as usize + 1).unwrap_err();
        assert!(error.to_string().contains("4294967296 bits"), "{error}");
    }

    /// A bumpy height field grid: `SIDE` x `SIDE` vertices, `SPACING` apart, so it simplifies.
    fn grid() -> Mesh {
        let height = |x: f32, z: f32| {
            bevy_math::ops::sin(x * 0.9) * 0.6
                + bevy_math::ops::cos(z * 1.3) * 0.4
                + bevy_math::ops::sin(x * z * 0.05)
        };
        let mut positions = Vec::new();
        let mut normals = Vec::new();
        let mut uvs = Vec::new();
        for j in 0..SIDE {
            for i in 0..SIDE {
                let (x, z) = (i as f32 * SPACING, j as f32 * SPACING);
                positions.push([x, height(x, z), z]);
                normals.push([0.0, 1.0, 0.0]);
                uvs.push([i as f32 / (SIDE - 1) as f32, j as f32 / (SIDE - 1) as f32]);
            }
        }
        let mut indices = Vec::new();
        for j in 0..SIDE - 1 {
            for i in 0..SIDE - 1 {
                let a = (j * SIDE + i) as u32;
                let (b, c) = (a + 1, a + SIDE as u32);
                indices.extend_from_slice(&[a, c, b, c, c + 1, b]);
            }
        }
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
    }

    fn border(i: usize, j: usize) -> bool {
        i == 0 || j == 0 || i == SIDE - 1 || j == SIDE - 1
    }

    /// The longest open edge (used by one triangle) along the grid's outer border, in grid steps, over every
    /// cut: all the mesh draws at one error. Longer than a step, it skips border vertices: a crack against
    /// a neighbour that keeps them.
    fn longest_border_edge(mesh: &FlatMeshletMesh) -> f32 {
        mesh.lod_errors()
            .into_iter()
            .flat_map(|error| open_edges(&mesh.coarse_mesh(error).0))
            .filter(|&(a, b)| on_grid_border(a, b))
            .map(|(a, b)| (a - b).xz().abs().max_element() / SPACING)
            .fold(0.0, f32::max)
    }

    #[test]
    fn locked_vertices_survive_every_level() {
        // A row in the middle: the grid's outline stays without the caller's locks.
        let mesh = grid();
        let row = SIDE / 2;
        let locks: Vec<bool> = (0..SIDE * SIDE).map(|k| k / SIDE == row).collect();
        let kept = |meshlets: &FlatMeshletMesh| {
            let z = row as f32 * SPACING;
            let row_at = |error| {
                let positions =
                    attribute3(&meshlets.coarse_mesh(error).0, Mesh::ATTRIBUTE_POSITION);
                let row = positions.into_iter().filter(|p| p.z == z);
                row.map(|p| p.x.to_bits()).collect::<BTreeSet<_>>().len()
            };
            meshlets.lod_errors().into_iter().map(row_at).min().unwrap()
        };
        let (free, locked) = (build_solid(&mesh, &[]), build_solid(&mesh, &locks));
        let level_0 = ((SIDE - 1) * (SIDE - 1) * 2).div_ceil(128);
        assert!(
            free.meshlets.len() > level_0 && locked.meshlets.len() > level_0,
            "the grid simplifies into coarser levels, locked or not"
        );
        assert!(kept(&free) < SIDE / 2, "without locks the row simplifies");
        assert_eq!(kept(&locked), SIDE, "with locks every level keeps the row");
        for meshlets in [&free, &locked] {
            assert_eq!(
                longest_border_edge(meshlets),
                1.0,
                "every level keeps the outline"
            );
        }
    }

    /// The part of [`grid`] between two columns, as a mesh of its own.
    fn tile(first: usize, last: usize) -> Mesh {
        let mut mesh = grid();
        let column = |v: usize| v % SIDE;
        let indices: Vec<u32> = mesh
            .indices()
            .unwrap()
            .iter()
            .collect::<Vec<_>>()
            .as_chunks::<3>()
            .0
            .iter()
            .filter(|t| t.iter().all(|&v| (first..=last).contains(&column(v))))
            .flatten()
            .map(|&v| v as u32)
            .collect();
        mesh.insert_indices(Indices::U32(indices));
        mesh
    }

    #[test]
    fn neighbouring_tiles_keep_their_shared_edge() {
        let middle = SIDE / 2;
        let edge = |mesh: &Mesh| {
            let x = middle as f32 * SPACING;
            let mut edges: Vec<[[u32; 3]; 2]> = open_edges(mesh)
                .into_iter()
                .filter(|(a, b)| a.x == x && b.x == x)
                .map(|(a, b)| {
                    let mut edge = [a, b].map(|p| p.to_array().map(f32::to_bits));
                    edge.sort();
                    edge
                })
                .collect();
            edges.sort();
            edges
        };
        let [left, right] = [tile(0, middle), tile(middle, SIDE - 1)].map(|t| build_solid(&t, &[]));
        let finest = edge(&left.coarse_mesh(0.0).0);
        assert_eq!(finest.len(), SIDE - 1);
        for tile in [&left, &right] {
            let coarsest = triangle_count(&tile.coarse_mesh(f32::MAX).0);
            assert!(
                coarsest * 3 < triangle_count(&tile.coarse_mesh(0.0).0),
                "the tile gets coarser levels: {coarsest} triangles"
            );
            for error in tile.lod_errors() {
                assert!(
                    edge(&tile.coarse_mesh(error).0) == finest,
                    "the shared edge moved at error {error}"
                );
            }
        }
    }

    #[test]
    fn a_closed_box_has_no_outline() {
        let mut mesh = hard_edged_box(48);
        let outline = |mesh: &Mesh| {
            let (_, _, remap, indices) = builder_input(mesh);
            let mut locks = vec![false; remap.len()];
            lock_outline(&indices, &remap, &mut locks);
            locks.into_iter().filter(|&lock| lock).count()
        };
        assert_eq!(outline(&mesh), 0);

        // The sides facing down an axis have -0.0 where the others have 0.0: the same place.
        let normals = attribute3(&mesh, Mesh::ATTRIBUTE_NORMAL);
        let mut positions = attribute3(&mesh, Mesh::ATTRIBUTE_POSITION);
        for (p, n) in positions.iter_mut().zip(normals) {
            if n.element_sum() < 0.0 {
                *p = Vec3::from(p.to_array().map(|c| if c == 0.0 { -0.0 } else { c }));
            }
        }
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        assert_eq!(outline(&mesh), 0, "0.0 and -0.0 are one place");
    }

    #[test]
    fn loose_strips_are_not_locked() {
        // Every vertex of a strip is on its open edges: locked, it would have no coarser level.
        let strips = 40;
        let (mut positions, mut indices) = (Vec::new(), Vec::new());
        for strip in 0..strips {
            let first = positions.len() as u32;
            for step in 0..=60 {
                for side in 0..2 {
                    positions.push([step as f32 * 0.1, 0.0, strip as f32 + side as f32 * 0.3]);
                }
            }
            for a in (0..60).map(|step| first + step * 2) {
                indices.extend([a, a + 1, a + 2, a + 1, a + 3, a + 2]);
            }
        }
        let count = positions.len();
        let mesh = solid(
            positions,
            vec![[0.0, 1.0, 0.0]; count],
            vec![[0.0, 0.0]; count],
            indices,
        );
        let coarsest = build_solid(&mesh, &[]).coarse_mesh(f32::MAX).0;
        assert!(
            triangle_count(&coarsest) * 4 < triangle_count(&mesh),
            "{} of {} triangles",
            triangle_count(&coarsest),
            triangle_count(&mesh)
        );
    }

    /// A field of `CARDS` x `CARDS` separate quads (leaf cards), each `CARD` wide, `SPACING` apart,
    /// sharing no vertex.
    const CARDS: usize = 40;
    const CARD: f32 = 0.3;
    fn card_field() -> Mesh {
        let (mut positions, mut normals, mut uvs, mut indices) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for j in 0..CARDS {
            for i in 0..CARDS {
                let (x, z) = (i as f32 * SPACING, j as f32 * SPACING);
                let y = bevy_math::ops::sin(x * 0.7 + z * 0.3) * 0.5;
                let first = positions.len() as u32;
                for (u, v) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
                    positions.push([x + u * CARD, y + v * 0.1, z + v * CARD]);
                    normals.push([0.0, 1.0, 0.0]);
                    uvs.push([u, v]);
                }
                indices.extend_from_slice(&[
                    first,
                    first + 2,
                    first + 1,
                    first,
                    first + 3,
                    first + 2,
                ]);
            }
        }
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
    }

    /// The summed triangle area of the LOD cut at every error the mesh has (a meshlet is in the cut
    /// at `t` when its own error is at most `t` and its group's parent error above `t`), coarsest
    /// last, with the number of triangles of each cut.
    fn cut_areas(mesh: &FlatMeshletMesh) -> Vec<(f32, f32, usize)> {
        let parent = parent_errors(mesh);
        let triangles = triangles_by_meshlet(mesh);
        let own: Vec<f32> = mesh
            .meshlet_cull_data
            .iter()
            .map(|c| c.aabb.error)
            .collect();
        let mut errors: Vec<f32> = own.clone();
        errors.sort_by(f32::total_cmp);
        errors.dedup();
        errors
            .into_iter()
            .map(|t| {
                let (mut area, mut count) = (0.0, 0);
                for (m, tris) in triangles.iter().enumerate() {
                    if own[m] <= t && parent[m] > t {
                        count += tris.len();
                        area += tris
                            .iter()
                            .map(|[a, b, c]| {
                                (b - a).as_vec3().cross((c - a).as_vec3()).length() * 0.5
                            })
                            .sum::<f32>();
                    }
                }
                (t, area, count)
            })
            .collect()
    }

    impl FlatMeshletMesh {
        /// Every error a meshlet of the mesh has, finest first.
        fn lod_errors(&self) -> Vec<f32> {
            self.lod_errors_for_test()
        }

        fn lod_errors_for_test(&self) -> Vec<f32> {
            let mut errors: Vec<f32> = self
                .meshlet_cull_data
                .iter()
                .map(|c| c.aabb.error)
                .collect();
            errors.sort_by(f32::total_cmp);
            errors.dedup();
            errors
        }
    }

    /// The triangles of every meshlet as quantized positions.
    fn triangles_by_meshlet(mesh: &FlatMeshletMesh) -> Vec<Vec<[IVec3; 3]>> {
        let bits = BitVec::<u32, Lsb0>::from_slice(&mesh.vertex_positions);
        mesh.meshlets
            .iter()
            .map(|meshlet| {
                let widths = [
                    meshlet.bits_per_vertex_position_channel_x as usize,
                    meshlet.bits_per_vertex_position_channel_y as usize,
                    meshlet.bits_per_vertex_position_channel_z as usize,
                ];
                let min = IVec3::new(
                    meshlet.min_vertex_position_channel_x as i32,
                    meshlet.min_vertex_position_channel_y as i32,
                    meshlet.min_vertex_position_channel_z as i32,
                );
                let mut at = meshlet.start_vertex_position_bit as usize;
                let mut read = |width: usize| {
                    let value = if width == 0 {
                        0
                    } else {
                        bits[at..at + width].load_le::<u32>()
                    };
                    at += width;
                    value as i32
                };
                let vertices: Vec<IVec3> = (0..meshlet.vertex_count_minus_one as usize + 1)
                    .map(|_| min + IVec3::new(read(widths[0]), read(widths[1]), read(widths[2])))
                    .collect();
                (0..meshlet.triangle_count as usize)
                    .map(|t| {
                        let index = |c: usize| {
                            vertices
                                [mesh.indices[meshlet.start_index_id as usize + t * 3 + c] as usize]
                        };
                        [index(0), index(1), index(2)]
                    })
                    .collect()
            })
            .collect()
    }

    const CROWN_RADIUS: f32 = 4.0;

    /// `count` small folded cards (two quads over one edge: four triangles, six vertices) scattered
    /// through a ball, as the leaves of a crown: no two share a vertex, and their order says nothing
    /// about where they are.
    fn card_crown(count: usize) -> Mesh {
        let mut state = 1u64;
        let mut random = move || {
            state = state * 48271 % 0x7fff_ffff;
            state as f32 / 0x7fff_ffff as f32 * 2.0 - 1.0
        };
        let mut point = move || loop {
            let p = Vec3::new(random(), random(), random());
            if p.length_squared() <= 1.0 {
                break p;
            }
        };
        let (mut positions, mut normals, mut uvs, mut indices) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..count {
            let centre = point() * CROWN_RADIUS;
            let normal = point().normalize_or(Vec3::Y);
            let (right, up) = normal.any_orthonormal_pair();
            let first = positions.len() as u32;
            let fold = right.cross(up) * 0.3;
            for (u, v) in [
                (0.0f32, 0.0f32),
                (0.5, 0.0),
                (1.0, 0.0),
                (0.0, 1.0),
                (0.5, 1.0),
                (1.0, 1.0),
            ] {
                let bent = if u == 0.5 { fold * 0.15 } else { Vec3::ZERO };
                let corner = centre + (right * (u - 0.5) + up * (v - 0.5)) * 0.15 + bent;
                positions.push(corner.to_array());
                normals.push(normal.to_array());
                uvs.push([u, v]);
            }
            indices.extend([0, 1, 4, 0, 4, 3, 1, 2, 5, 1, 5, 4].map(|i| first + i));
        }
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
    }

    fn build_cards(mesh: &Mesh) -> FlatMeshletMesh {
        AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        MeshletMesh::from_mesh_with_options(
            mesh,
            MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
            &[],
            MeshletBuildOptions {
                preserve_card_area: true,
                ..Default::default()
            },
        )
        .unwrap()
        .flat()
    }

    #[test]
    fn card_clusters_and_groups_stay_compact_at_every_level() {
        let mesh = build_cards(&card_crown(8000));
        let volume = |half: Vec3| 8.0 * half.x * half.y * half.z;
        let crown = volume(Vec3::splat(CROWN_RADIUS));
        // Parent error and group box per meshlet, from the BVH leaves.
        let mut group_of = vec![(0, -1.0f32, 0.0f32); mesh.meshlets.len()];
        let mut groups = 0;
        for node in mesh.bvh.iter() {
            for i in 0..8 {
                let count = node.child_counts[i];
                if count == 0 || count == u8::MAX {
                    continue;
                }
                let first = node.aabbs[i].child_offset as usize;
                for g in &mut group_of[first..first + count as usize] {
                    *g = (
                        groups,
                        node.aabbs[i].error,
                        volume(node.aabbs[i].half_extent),
                    );
                }
                groups += 1;
            }
        }
        // And the clusters are full: a card of four triangles does not divide the 126 they aim for.
        let finest = mesh
            .meshlet_cull_data
            .iter()
            .filter(|c| c.aabb.error == 0.0)
            .count();
        assert!(
            finest <= (8000usize * 4).div_ceil(124) * 21 / 20,
            "{finest}"
        );
        for t in mesh.lod_errors_for_test() {
            let cut: Vec<usize> = (0..mesh.meshlets.len())
                .filter(|&m| mesh.meshlet_cull_data[m].aabb.error <= t && group_of[m].1 > t)
                .collect();
            // Random clusters would each span the crown: their boxes would sum to many crowns.
            let clusters: f32 = cut
                .iter()
                .map(|&m| volume(mesh.meshlet_cull_data[m].aabb.half_extent))
                .sum();
            assert!(
                clusters < 2.0 * crown,
                "{} clusters at error {t} hold {:.1} crowns",
                cut.len(),
                clusters / crown
            );
            let mut boxes: Vec<(usize, f32)> = cut
                .iter()
                .map(|&m| (group_of[m].0, group_of[m].2))
                .collect();
            boxes.sort_unstable_by_key(|b| b.0);
            boxes.dedup_by_key(|b| b.0);
            let held: f32 = boxes.iter().map(|b| b.1).sum();
            assert!(
                held < 3.0 * crown,
                "{} groups at error {t} hold {:.1} crowns",
                boxes.len(),
                held / crown
            );
        }
    }

    #[test]
    fn card_clusters_stay_full_when_the_cards_differ_in_size() {
        // Ribbons of 1 to 70 quads: pieces from 2 to 140 triangles.
        let (mut positions, mut normals, mut uvs, mut indices) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for ribbon in 0..600u32 {
            let quads = ribbon * 37 % 70 + 1;
            let origin = Vec3::new((ribbon % 25) as f32, (ribbon / 25) as f32 * 0.3, 0.0);
            let first = positions.len() as u32;
            for i in 0..=quads {
                for side in [0.0, 0.1] {
                    let corner = origin + Vec3::new(side, 0.0, i as f32 * 0.02);
                    positions.push(corner.to_array());
                    normals.push([0.0, 1.0, 0.0]);
                    uvs.push([side, i as f32 / quads as f32]);
                }
            }
            for i in 0..quads {
                indices.extend([0, 2, 1, 1, 2, 3].map(|c| first + i * 2 + c));
            }
        }
        let triangles = indices.len() / 3;
        let mesh = Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices));
        let built = build_cards(&mesh);
        let finest = built
            .meshlet_cull_data
            .iter()
            .filter(|c| c.aabb.error == 0.0)
            .count();
        assert!(
            finest <= triangles.div_ceil(126) * 5 / 4,
            "{finest} clusters for {triangles} triangles"
        );
    }

    fn baked_bytes(m: &FlatMeshletMesh) -> [Vec<u8>; 7] {
        [
            bytemuck::cast_slice::<u32, u8>(&m.vertex_positions).to_vec(),
            bytemuck::cast_slice::<u32, u8>(&m.vertex_normals).to_vec(),
            bytemuck::cast_slice::<Vec2, u8>(&m.vertex_uvs).to_vec(),
            m.indices.to_vec(),
            bytemuck::cast_slice::<BvhNode, u8>(&m.bvh).to_vec(),
            bytemuck::cast_slice::<Meshlet, u8>(&m.meshlets).to_vec(),
            bytemuck::cast_slice::<MeshletCullData, u8>(&m.meshlet_cull_data).to_vec(),
        ]
    }

    #[test]
    fn solid_meshes_build_the_same_while_others_build() {
        AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        let mesh = grid();
        let build = || {
            baked_bytes(
                &MeshletMesh::from_mesh(&mesh, MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR)
                    .unwrap()
                    .flat(),
            )
        };
        let expected = build();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..4 {
                        assert!(build() == expected, "the same mesh gave other bytes");
                    }
                });
            }
        });
    }

    #[test]
    fn card_meshes_bake_the_same_every_time() {
        let mesh = card_crown(8000);
        let first = baked_bytes(&build_cards(&mesh));
        for again in 1..4 {
            assert!(
                baked_bytes(&build_cards(&mesh)) == first,
                "bake {again} differs from the first"
            );
        }
    }

    /// `count` large leaf cards scattered through a ball: strips two quads wide and `leaf_quads` (of
    /// the card's number) long: four triangles each. They are bent along their length, with a midrib. Every quad has its own normal, so all but the
    /// corner positions hold several vertices, like the faceted leaves of real trees. The whole part
    /// of a card's `u` is its number, `v` and the rest of `u` run from 0 to 1 over the card.
    fn leaf_crown(count: usize, leaf_quads: impl Fn(usize) -> usize) -> Mesh {
        let mut state = 7u64;
        let mut random = move || {
            state = state * 48271 % 0x7fff_ffff;
            state as f32 / 0x7fff_ffff as f32 * 2.0 - 1.0
        };
        let mut point = move || loop {
            let p = Vec3::new(random(), random(), random());
            if p.length_squared() <= 1.0 {
                break p;
            }
        };
        let (mut positions, mut normals, mut uvs, mut indices) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for card in 0..count {
            let quads = leaf_quads(card);
            let centre = point() * CROWN_RADIUS;
            let up = point().normalize_or(Vec3::Y);
            let (right, along) = up.any_orthonormal_pair();
            let corner = |i: usize, j: usize| {
                let (across, t) = (i as f32 * 0.5 - 0.5, j as f32 / quads as f32);
                centre
                    + right * across * 0.1
                    + along * (t - 0.5) * 0.4
                    + up * (0.08 * t * t + 0.02 * across.abs())
            };
            for j in 0..quads {
                for i in 0..2 {
                    let quad = [(i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)];
                    let [a, b, c, _] = quad.map(|(i, j)| corner(i, j));
                    let normal = (b - a).cross(c - a).normalize();
                    let first = positions.len() as u32;
                    for (i, j) in quad {
                        positions.push(corner(i, j).to_array());
                        normals.push(normal.to_array());
                        uvs.push([
                            card as f32 + i as f32 * 0.25 + 0.25,
                            j as f32 / quads as f32,
                        ]);
                    }
                    indices.extend([0, 1, 2, 1, 3, 2].map(|c| first + c));
                }
            }
        }
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
    }

    /// The error of the coarser meshlets that replace each meshlet, from the BVH leaves.
    fn parent_errors(mesh: &FlatMeshletMesh) -> Vec<f32> {
        let mut parent = vec![-1.0; mesh.meshlets.len()];
        for node in mesh.bvh.iter() {
            for i in 0..8 {
                let count = node.child_counts[i];
                if count == 0 || count == u8::MAX {
                    continue;
                }
                let first = node.aabbs[i].child_offset as usize;
                for p in &mut parent[first..first + count as usize] {
                    *p = node.aabbs[i].error;
                }
            }
        }
        parent
    }

    /// Bakes `count` cards of [`leaf_crown`] and checks every level: the area stays, the errors rise
    /// from child to parent, and the coarsest level is a few clusters.
    fn check_leaf_crown(count: usize, leaf_quads: impl Fn(usize) -> usize + Copy) {
        let mesh = build_cards(&leaf_crown(count, leaf_quads));
        let cuts = cut_areas(&mesh);
        let finest: usize = (0..count).map(|card| leaf_quads(card) * 4).sum();
        assert_eq!(cuts[0].2, finest, "the finest cut is the input");
        for (error, area, triangles) in &cuts {
            assert!(
                (area / cuts[0].1 - 1.0).abs() < 0.05,
                "{triangles} triangles at error {error} cover {:.3} of the area",
                area / cuts[0].1
            );
        }
        let parent = parent_errors(&mesh);
        let own = |m: usize| mesh.meshlet_cull_data[m].aabb.error;
        for (m, &parent) in parent.iter().enumerate() {
            assert!(own(m) <= parent, "{} above {parent}", own(m));
        }
        let clusters_at = |t: f32| {
            (0..mesh.meshlets.len())
                .filter(|&m| own(m) <= t && parent[m] > t)
                .count()
        };
        let coarsest = clusters_at(cuts.last().unwrap().0);
        assert!(coarsest <= 8, "{coarsest} clusters are left");
        let finest_clusters = clusters_at(0.0);
        assert!(
            finest_clusters <= finest.div_ceil(126) * 5 / 4,
            "{finest_clusters} clusters for {finest} triangles"
        );
    }

    #[test]
    fn large_cards_with_split_normals_reach_a_few_clusters() {
        check_leaf_crown(1500, |card| 6 + card * 7 % 5);
    }

    /// `count` crossed cards scattered through a ball: `blades` blades of `width` that share
    /// one long edge, two quads long, one vertex per position.
    fn crossed_crown(count: usize, blades: usize, width: f32) -> Mesh {
        let quads = 2;
        let mut state = 7u64;
        let mut random = move || {
            state = state * 48271 % 0x7fff_ffff;
            state as f32 / 0x7fff_ffff as f32 * 2.0 - 1.0
        };
        let mut point = move || loop {
            let p = Vec3::new(random(), random(), random());
            if p.length_squared() <= 1.0 {
                break p;
            }
        };
        let (mut positions, mut normals, mut uvs, mut indices) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..count {
            let centre = point() * CROWN_RADIUS;
            let along = point().normalize_or(Vec3::Y);
            let (right, up) = along.any_orthonormal_pair();
            let first = positions.len() as u32;
            for j in 0..=quads {
                let t = j as f32 / quads as f32;
                let stem = centre + along * (t - 0.5) * 0.3 + up * 0.05 * t * t;
                for blade in 0..=blades {
                    let angle = blade as f32 / blades as f32 * f32::consts::TAU;
                    let out = right * bevy_math::ops::cos(angle) + up * bevy_math::ops::sin(angle);
                    let across = if blade == blades { 0.0 } else { width };
                    positions.push((stem + out * across).to_array());
                    normals.push(up.to_array());
                    uvs.push([across / width, t]);
                }
            }
            let row = blades as u32 + 1;
            for j in 0..quads as u32 {
                for blade in 0..blades as u32 {
                    let (stem, edge) = (first + j * row + row - 1, first + j * row + blade);
                    indices.extend([stem, edge, stem + row, edge, edge + row, stem + row]);
                }
            }
        }
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
    }

    #[test]
    fn a_level_that_cannot_keep_the_area_is_not_built() {
        // Needle-thin crosses, which meshopt cannot drop (their stems have more than two blades),
        // between cards it can: once only the needles are left they cannot make up for the cards.
        let mut mesh = crossed_crown(300, 3, 0.0002);
        mesh.merge(&leaf_crown(1500, |_| 1)).unwrap();
        let cuts = cut_areas(&build_cards(&mesh));
        assert!(cuts.last().unwrap().2 * 2 < cuts[0].2, "it simplifies");
        for (error, area, triangles) in &cuts {
            assert!(
                (area / cuts[0].1 - 1.0).abs() < 0.05,
                "{triangles} triangles at error {error} cover {:.3} of the area",
                area / cuts[0].1
            );
        }
    }

    #[test]
    fn a_masked_sheet_larger_than_a_group_simplifies() {
        let cuts = cut_areas(&build_cards(&grid()));
        assert!(cuts.last().unwrap().2 * 16 < cuts[0].2, "{cuts:?}");
    }

    #[test]
    fn cards_larger_than_a_cluster_reach_a_few_clusters() {
        // The leaves of the palms in jungle-ruins: 244 and 136 triangles.
        check_leaf_crown(200, |_| 61);
        check_leaf_crown(300, |_| 34);
    }

    /// `mesh` with a back for every triangle: the same positions and UVs, the other way round.
    fn with_backs(mesh: &Mesh) -> Mesh {
        let mut back = mesh.clone();
        let Some(VertexAttributeValues::Float32x3(normals)) =
            back.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
        else {
            unreachable!()
        };
        for normal in normals {
            *normal = normal.map(|n| -n);
        }
        let Some(Indices::U32(indices)) = back.indices_mut() else {
            unreachable!()
        };
        for triangle in indices.as_chunks_mut::<3>().0 {
            triangle.swap(0, 1);
        }
        let mut both = mesh.clone();
        both.merge(&back).unwrap();
        both
    }

    #[test]
    fn the_front_and_the_back_of_a_card_keep_their_normals() {
        // Flat cards (one normal per side), each with a back that shares its positions and UVs.
        let mesh = with_backs(&leaf_crown(1500, |_| 6));
        let built = build_cards(&mesh);
        assert!(
            built.lod_errors_for_test().len() > 1,
            "there is a coarser level to look at"
        );
        for (meshlet, triangles) in built.meshlets.iter().zip(triangles_by_meshlet(&built)) {
            for (t, [a, b, c]) in triangles.iter().enumerate() {
                let face = (b - a).as_vec3().cross((c - a).as_vec3());
                if face.length() < 100.0 {
                    continue; // too thin to say where it faces
                }
                for corner in 0..3 {
                    let vertex = built.indices[meshlet.start_index_id as usize + t * 3 + corner];
                    let normal = octahedral_decode(unpack2x16snorm(
                        built.vertex_normals
                            [meshlet.start_vertex_attribute_id as usize + vertex as usize],
                    ));
                    // Simplified faces tilt against their normals, up to about a right angle. A
                    // normal of the other side would point straight away.
                    assert!(
                        normal.dot(face.normalize()) > -0.5,
                        "normal {normal} on a face towards {}",
                        face.normalize()
                    );
                }
            }
        }
    }

    /// The triangles of the cut at error `t`, each in one rotation, and the same turned over;
    /// both sorted. Equal where every face has its back.
    fn faces_and_backs(mesh: &FlatMeshletMesh, t: f32) -> [Vec<[[i32; 3]; 3]>; 2] {
        let parent = parent_errors(mesh);
        let turn = |[a, b, c]: [[i32; 3]; 3]| [a, b, c].min([b, c, a]).min([c, a, b]);
        let mut faces = [Vec::new(), Vec::new()];
        for (m, triangles) in triangles_by_meshlet(mesh).iter().enumerate() {
            if mesh.meshlet_cull_data[m].aabb.error <= t && parent[m] > t {
                for triangle in triangles {
                    let [a, b, c] = triangle.map(|p| p.to_array());
                    faces[0].push(turn([a, b, c]));
                    faces[1].push(turn([b, a, c]));
                }
            }
        }
        faces.iter_mut().for_each(|f| f.sort_unstable());
        faces
    }

    /// Bakes `mesh` alone and with backs: the backs must not keep it from getting coarser, and every
    /// level keeps the area and has a back behind every face.
    fn check_two_sided(mesh: &Mesh) {
        let single = cut_areas(&build_cards(mesh));
        let built = build_cards(&with_backs(mesh));
        let cuts = cut_areas(&built);
        assert_eq!(cuts[0].2, 2 * single[0].2, "the finest cut is the input");
        let (coarsest, single) = (cuts.last().unwrap().2, single.last().unwrap().2);
        assert!(
            coarsest * 4 <= 2 * single * 5,
            "{coarsest} triangles with backs, {single} without"
        );
        let errors = built.lod_errors_for_test();
        for &(error, area, triangles) in &cuts {
            assert!(
                (area / cuts[0].1 - 1.0).abs() < 0.05,
                "{triangles} triangles at error {error} cover {:.3} of the area",
                area / cuts[0].1
            );
        }
        // Looking at every error is slow: every fiftieth and the last.
        for &error in errors.iter().step_by(50).chain(errors.last()) {
            let [faces, backs] = faces_and_backs(&built, error);
            assert!(faces == backs, "a face without a back at error {error}");
        }
    }

    #[test]
    fn two_sided_cards_get_as_coarse_as_single_sided_ones() {
        check_two_sided(&leaf_crown(1500, |card| 6 + card * 7 % 5));
        check_two_sided(&leaf_crown(200, |_| 61));
        check_two_sided(&card_crown(8000));
        check_two_sided(&card_field());
    }

    #[test]
    fn a_two_sided_sheet_larger_than_a_group_simplifies() {
        check_two_sided(&grid());
    }

    #[test]
    fn two_sided_and_single_sided_cards_simplify_in_one_mesh() {
        let mut mesh = with_backs(&leaf_crown(750, |_| 8));
        mesh.merge(&moved(&card_crown(4000), 1.0, Vec3::X * 3.0))
            .unwrap();
        let cuts = cut_areas(&build_cards(&mesh));
        assert!(
            cuts.last().unwrap().2 * 100 < cuts[0].2,
            "{:?}",
            cuts.last()
        );
        for (error, area, triangles) in &cuts {
            assert!(
                (area / cuts[0].1 - 1.0).abs() < 0.05,
                "{triangles} triangles at error {error} cover {:.3} of the area",
                area / cuts[0].1
            );
        }
    }

    #[test]
    fn large_cards_keep_their_own_part_of_the_texture() {
        let mesh = build_cards(&leaf_crown(500, |card| 6 + card * 7 % 5));
        let mut coarser = 0;
        for (meshlet, cull) in mesh.meshlets.iter().zip(mesh.meshlet_cull_data.iter()) {
            coarser += (cull.aabb.error > 0.0) as usize;
            for t in 0..meshlet.triangle_count as usize {
                let uv = [0, 1, 2].map(|c| {
                    let vertex = mesh.indices[meshlet.start_index_id as usize + t * 3 + c];
                    mesh.vertex_uvs[meshlet.start_vertex_attribute_id as usize + vertex as usize]
                });
                for corner in uv {
                    assert_eq!(corner.x.floor(), uv[0].x.floor(), "one card per triangle");
                    assert!((0.25..=0.75).contains(&corner.x.fract()));
                    assert!((0.0..=1.0).contains(&corner.y));
                }
                assert!(
                    (uv[1] - uv[0]).perp_dot(uv[2] - uv[0]) >= 0.0,
                    "the texture is not mirrored: {uv:?}"
                );
            }
        }
        assert!(coarser > 0, "there are coarser levels to look at");
    }

    #[test]
    fn large_card_meshes_bake_the_same_every_time() {
        let mesh = leaf_crown(500, |card| if card % 2 == 0 { 7 } else { 61 });
        let built = build_cards(&mesh);
        assert!(
            built.lod_errors_for_test().len() > 3,
            "there are coarser levels to compare"
        );
        let first = baked_bytes(&built);
        for again in 1..4 {
            assert!(
                baked_bytes(&build_cards(&mesh)) == first,
                "bake {again} differs from the first"
            );
        }
        let mesh = with_backs(&mesh);
        let first = baked_bytes(&build_cards(&mesh));
        for again in 1..4 {
            assert!(
                baked_bytes(&build_cards(&mesh)) == first,
                "bake {again} with backs differs from the first"
            );
        }
    }

    #[test]
    fn card_simplification_keeps_the_covered_area() {
        AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        let mesh = card_field();
        let build = |cards| {
            MeshletMesh::from_mesh_with_options(
                &mesh,
                MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
                &[],
                MeshletBuildOptions {
                    preserve_card_area: cards,
                    ..Default::default()
                },
            )
            .unwrap()
            .flat()
        };
        let (plain, cards) = (build(false), build(true));
        let plain_cuts = cut_areas(&plain);
        let cuts = cut_areas(&cards);
        let level_0 = cuts[0];
        assert_eq!(level_0.2, CARDS * CARDS * 2, "the finest cut is the input");
        assert!(
            cuts.len() >= 3 && cuts.last().unwrap().2 * 4 <= level_0.2,
            "the cards simplify at least two levels: {cuts:?}"
        );
        let lost = |cuts: &[(f32, f32, usize)]| {
            cuts.iter()
                .map(|c| 1.0 - c.1 / cuts[0].1)
                .fold(0.0f32, |a, b| a.max(b.abs()))
        };
        assert!(
            lost(&plain_cuts) > 0.2,
            "plain simplification thins the cards: {plain_cuts:?}"
        );
        assert!(
            lost(&cuts) < 0.05,
            "card simplification keeps the area of every cut within 5 %: {cuts:?}"
        );
        // The cards left at the end hold the area of all: their corners moved that much away from their
        // centres, and the error says so.
        let grown = (level_0.2 as f32 / cuts.last().unwrap().2 as f32).sqrt();
        let moved = CARD * core::f32::consts::FRAC_1_SQRT_2 * (grown - 1.0);
        let max_error = cards
            .meshlet_cull_data
            .iter()
            .map(|c| c.aabb.error)
            .fold(0.0f32, f32::max);
        assert!(
            max_error > moved * 0.95,
            "error {max_error}, corners moved {moved}"
        );
    }

    fn attribute3(mesh: &Mesh, attribute: MeshVertexAttribute) -> Vec<Vec3> {
        match mesh.attribute(attribute).unwrap() {
            VertexAttributeValues::Float32x3(v) => v.iter().map(|&v| Vec3::from(v)).collect(),
            _ => unreachable!(),
        }
    }

    fn triangle_count(mesh: &Mesh) -> usize {
        mesh.indices().unwrap().len() / 3
    }

    /// The edges that only one triangle uses.
    fn open_edges(mesh: &Mesh) -> Vec<(Vec3, Vec3)> {
        let positions = attribute3(mesh, Mesh::ATTRIBUTE_POSITION);
        let indices: Vec<usize> = mesh.indices().unwrap().iter().collect();
        let key = |v: Vec3| v.to_array().map(f32::to_bits);
        let mut edges: HashMap<([u32; 3], [u32; 3]), (u32, Vec3, Vec3)> = HashMap::default();
        for t in indices.as_chunks::<3>().0 {
            for (a, b) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
                let (a, b) = (positions[a], positions[b]);
                let k = if key(a) < key(b) {
                    (key(a), key(b))
                } else {
                    (key(b), key(a))
                };
                edges.entry(k).or_insert((0, a, b)).0 += 1;
            }
        }
        edges
            .into_values()
            .filter(|&(count, _, _)| count == 1)
            .map(|(_, a, b)| (a, b))
            .collect()
    }

    /// Whether an edge runs along one side of the grid.
    fn on_grid_border(a: Vec3, b: Vec3) -> bool {
        let last = (SIDE - 1) as f32 * SPACING;
        [0.0, last]
            .iter()
            .any(|&e| (a.x == e && b.x == e) || (a.z == e && b.z == e))
    }

    /// Open edges that are not on the grid's outer border: cracks between groups.
    fn inner_open_edges(mesh: &Mesh) -> usize {
        open_edges(mesh)
            .into_iter()
            .filter(|&(a, b)| !on_grid_border(a, b))
            .count()
    }

    #[test]
    fn a_coarse_mesh_is_a_crack_free_cut_with_its_error() {
        AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        let source = grid();
        let locks: Vec<bool> = (0..SIDE * SIDE)
            .map(|k| border(k % SIDE, k / SIDE))
            .collect();
        let meshlets = MeshletMesh::from_mesh_with_locks(
            &source,
            MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
            &locks,
        )
        .unwrap()
        .flat();
        let errors = meshlets.lod_errors();
        assert_eq!(errors[0], 0.0);
        assert!(errors.len() > 3 && errors.is_sorted(), "{errors:?}");

        // Error 0 is the source mesh, welded as it was and quantized.
        let (fine, error) = meshlets.coarse_mesh(0.0);
        assert_eq!(error, 0.0);
        assert_eq!(triangle_count(&fine), triangle_count(&source));
        assert_eq!(fine.count_vertices(), source.count_vertices());
        let expected = attribute3(&source, Mesh::ATTRIBUTE_POSITION);
        for p in attribute3(&fine, Mesh::ATTRIBUTE_POSITION) {
            let nearest = expected
                .iter()
                .map(|e| e.distance(p))
                .fold(f32::MAX, f32::min);
            assert!(nearest < 0.0011, "off by {nearest} m, a step is 0.000625 m");
        }
        for n in attribute3(&fine, Mesh::ATTRIBUTE_NORMAL) {
            assert!(n.distance(Vec3::Y) < 1e-3, "{n}");
        }

        // Coarser cuts have fewer triangles, no cracks, and never more error than asked for.
        let mut last = usize::MAX;
        for &max_error in &errors {
            let (mesh, error) = meshlets.coarse_mesh(max_error);
            assert_eq!(
                error, max_error,
                "the cluster with this error is in the cut"
            );
            assert!(triangle_count(&mesh) <= last);
            last = triangle_count(&mesh);
            assert_eq!(inner_open_edges(&mesh), 0, "a crack at error {max_error}");
        }
        let (coarsest, error) = meshlets.coarse_mesh(f32::MAX);
        assert_eq!(error, *errors.last().unwrap());
        assert!(triangle_count(&coarsest) > 0);
        assert!(triangle_count(&coarsest) * 4 < triangle_count(&source));
    }

    #[test]
    fn octahedral_normals_survive_a_round_trip() {
        for n in [
            Vec3::X,
            Vec3::NEG_Y,
            Vec3::NEG_Z,
            Vec3::new(0.3, -0.8, -0.52),
            Vec3::new(-0.6, 0.1, 0.79),
        ] {
            let n = n.normalize();
            let decoded = octahedral_decode(unpack2x16snorm(pack2x16snorm(octahedral_encode(n))));
            assert!(decoded.distance(n) < 1e-3, "{n} became {decoded}");
        }
    }

    /// `mesh` with every position scaled by `scale` and moved by `offset`.
    fn moved(mesh: &Mesh, scale: f32, offset: Vec3) -> Mesh {
        let Some(VertexAttributeValues::Float32x3(positions)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            unreachable!()
        };
        let positions: Vec<[f32; 3]> = positions
            .iter()
            .map(|p| (Vec3::from(*p) * scale + offset).to_array())
            .collect();
        mesh.clone()
            .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
    }

    #[test]
    fn a_mesh_far_from_its_origin_builds() {
        // Content in centimetres with vertices at their world position (as the Amazon Lumberyard
        // Bistro's FBX): the BVH's bounding spheres sit 10^4..10^5 units from the origin, where
        // one f32 step is 10^-3..10^-2, far above an absolute tolerance of 10^-4.
        AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        for offset in [
            Vec3::new(-4_521.3, 812.7, 13_377.1),
            Vec3::new(31_007.9, -2_048.3, -57_119.4),
        ] {
            let mesh = moved(&grid(), 100.0, offset);
            let meshlets =
                MeshletMesh::from_mesh(&mesh, MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR)
                    .unwrap()
                    .flat();
            let level_0 = ((SIDE - 1) * (SIDE - 1) * 2).div_ceil(128);
            assert!(meshlets.meshlets.len() > level_0, "it simplifies");
        }
    }

    /// A flat square around the origin whose sides are `2 * half` long.
    fn square(half: f32) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(
            Mesh::ATTRIBUTE_POSITION,
            vec![
                [-half, -half, -half],
                [half, -half, -half],
                [-half, half, half],
                [half, half, half],
            ],
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 1.0, 0.0]; 4])
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0, 0.0]; 4])
        .with_inserted_indices(Indices::U32(vec![0, 2, 1, 1, 2, 3]))
    }

    /// The distinct x coordinates a meshlet mesh draws at its finest level.
    fn drawn_x(mesh: &Mesh) -> Vec<f32> {
        let meshlets = build_solid(mesh, &[]);
        let mut x: Vec<f32> = attribute3(&meshlets.coarse_mesh(0.0).0, Mesh::ATTRIBUTE_POSITION)
            .into_iter()
            .map(|p| p.x)
            .collect();
        x.sort_by(f32::total_cmp);
        x.dedup();
        x
    }

    #[test]
    fn positions_snap_to_the_nearest_grid_step_on_both_sides_of_zero() {
        let step = 1.0 / 1600.0;
        // 400 whole steps: on the grid already, so it must not move.
        assert_eq!(drawn_x(&square(0.25)), [-0.25, 0.25]);
        // 400.4 steps go back to 400, 400.6 steps on to 401, for either sign.
        assert_eq!(
            drawn_x(&square(400.4 * step)),
            [-400.0 / 1600.0, 400.0 / 1600.0]
        );
        assert_eq!(
            drawn_x(&square(400.6 * step)),
            [-401.0 / 1600.0, 401.0 / 1600.0]
        );
    }

    #[test]
    fn neighbours_meet_where_their_shared_edge_is_on_both_sides_of_zero() {
        // The right side of one square is the left side of the next: at +0.25 in the first mesh and at
        // -0.25 in the second, which is placed half a unit further.
        let (left, right) = (drawn_x(&square(0.25)), drawn_x(&square(0.25)));
        assert_eq!(left[1], right[0] + 0.5, "the shared edge parted");
    }

    #[test]
    fn neighbours_meet_where_their_shared_edge_falls_between_two_steps() {
        // 33/128 is exactly 412.5 steps. The second square is placed 825 whole steps further, so both halves
        // must go the same way: rounding away from zero (`round`) would not.
        let edges = drawn_x(&square(33.0 / 128.0));
        let steps = [edges[0], edges[1]].map(|x| (x * 1600.0).round());
        assert_eq!(steps, [-412.0, 413.0]);
        assert_eq!(steps[1], steps[0] + 825.0, "the shared edge parted");
    }

    #[test]
    fn sphere_tolerance_scales_with_the_distance_from_the_origin() {
        let near = BoundingSphere::new(Vec3A::new(1.0, 2.0, 3.0), 0.5);
        let far = BoundingSphere::new(Vec3A::new(40_000.0, 0.0, -30_000.0), 0.5);
        assert_eq!(sphere_tolerance(near, near), SPHERE_TOLERANCE_MIN);
        let t = sphere_tolerance(far, far);
        assert!(t > 1e-2 && t < 0.5, "{t}");
    }

    #[test]
    fn a_lock_list_of_the_wrong_length_is_refused() {
        AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        assert!(matches!(
            MeshletMesh::from_mesh_with_locks(&grid(), 4, &[true; 3]),
            Err(MeshToMeshletMeshConversionError::WrongLockCount { locks: 3, .. })
        ));
    }

    /// A copy of `mesh` with a connected strip of `triangles` collinear (zero-area) triangles far
    /// from it added. meshopt gives a meshlet made only of such triangles a zero-radius sphere at
    /// the origin (`meshopt_computeClusterBounds` returns its default bounds when every triangle
    /// is degenerate), which the builder must still enclose.
    fn with_degenerate_strip(mesh: &Mesh, triangles: usize) -> Mesh {
        let mut positions = match mesh.attribute(Mesh::ATTRIBUTE_POSITION).unwrap() {
            VertexAttributeValues::Float32x3(positions) => positions.clone(),
            _ => unreachable!(),
        };
        let mut normals = match mesh.attribute(Mesh::ATTRIBUTE_NORMAL).unwrap() {
            VertexAttributeValues::Float32x3(normals) => normals.clone(),
            _ => unreachable!(),
        };
        let mut uvs = match mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap() {
            VertexAttributeValues::Float32x2(uvs) => uvs.clone(),
            _ => unreachable!(),
        };
        let mut indices = match mesh.indices().unwrap() {
            Indices::U32(indices) => indices.clone(),
            _ => unreachable!(),
        };
        let start = positions.len() as u32;
        for i in 0..triangles as u32 + 2 {
            positions.push([i as f32 * 0.25, 1000.0, 1000.0]);
            normals.push([0.0, 1.0, 0.0]);
            uvs.push([0.0, 0.0]);
        }
        for i in 0..triangles as u32 {
            indices.extend_from_slice(&[start + i, start + i + 1, start + i + 2]);
        }
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
    }

    #[test]
    fn a_meshlet_of_only_degenerate_triangles_builds() {
        AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        let mesh = with_degenerate_strip(&moved(&grid(), 1.0, Vec3::new(1000.0, 0.0, 0.0)), 126);
        MeshletMesh::from_mesh(&mesh, MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR)
            .unwrap()
            .flat();
    }

    /// `side` x `side` bumpy patches of 8 x 8 quads (one cluster each) with a gap between them: pieces
    /// that touch nothing.
    fn patch_field(side: usize) -> Mesh {
        const QUADS: usize = 8;
        let (mut positions, mut normals, mut uvs, mut indices) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for patch in 0..side * side {
            let first = positions.len() as u32;
            let origin = Vec2::new((patch % side) as f32, (patch / side) as f32) * 5.0;
            for j in 0..=QUADS {
                for i in 0..=QUADS {
                    let x = origin.x + i as f32 * SPACING;
                    let z = origin.y + j as f32 * SPACING;
                    positions.push([x, bevy_math::ops::sin(x * 1.9 + z * 1.3) * 0.2, z]);
                    normals.push([0.0, 1.0, 0.0]);
                    uvs.push([i as f32 / QUADS as f32, j as f32 / QUADS as f32]);
                }
            }
            let row = QUADS as u32 + 1;
            for j in 0..QUADS as u32 {
                for i in 0..QUADS as u32 {
                    let a = first + j * row + i;
                    let (b, c) = (a + 1, a + row);
                    indices.extend_from_slice(&[a, c, b, c, c + 1, b]);
                }
            }
        }
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
    }

    #[test]
    fn loose_pieces_are_grouped_with_their_neighbors() {
        AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        let mesh = MeshletMesh::from_mesh(
            &patch_field(8),
            MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
        )
        .unwrap()
        .flat();
        // The group of every finest cluster, from the BVH leaves: its parent error and its size.
        let mut groups = 0;
        for node in mesh.bvh.iter() {
            for (bounds, &count) in node.aabbs.iter().zip(&node.child_counts) {
                if count == 0 || count == u8::MAX {
                    continue;
                }
                let first = bounds.child_offset as usize;
                if mesh.meshlet_cull_data[first].aabb.error != 0.0 {
                    continue;
                }
                groups += 1;
                assert!(
                    bounds.error < <f32>::MAX,
                    "{count} loose clusters stay as they are"
                );
                // The field is 39 wide: a group of near patches covers a small part of it.
                let area = 4.0 * bounds.half_extent.x * bounds.half_extent.z;
                assert!(area < 39.0 * 39.0 / 4.0, "a group covers {area}");
            }
        }
        assert!(groups >= 6, "{groups} groups for 64 patches");
    }

    #[test]
    fn merge_spheres_encloses_a_zero_radius_sphere() {
        let point = BoundingSphere::new(Vec3A::ZERO, 0.0);
        let near = BoundingSphere::new(Vec3A::new(2.4, 0.0, 2.3), 1.3);
        for (a, b) in [(point, near), (near, point)] {
            let merged = merge_spheres(a, b);
            for inner in [a, b] {
                let overflow =
                    (merged.center - inner.center).length() - (merged.radius() - inner.radius());
                assert!(overflow <= sphere_tolerance(merged, inner), "{overflow}");
            }
        }
    }

    /// `mesh` with three vertices of its own per triangle, all with the triangle's normal.
    fn faceted(mesh: &Mesh) -> Mesh {
        let positions = attribute3(mesh, Mesh::ATTRIBUTE_POSITION);
        let VertexAttributeValues::Float32x2(uvs) = mesh.attribute(Mesh::ATTRIBUTE_UV_0).unwrap()
        else {
            unreachable!()
        };
        let indices: Vec<usize> = mesh.indices().unwrap().iter().collect();
        let normals: Vec<[f32; 3]> = indices
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|t| {
                let [a, b, c] = t.map(|v| positions[v]);
                [(b - a).cross(c - a).normalize().to_array(); 3]
            })
            .collect();
        solid(
            indices.iter().map(|&v| positions[v].to_array()).collect(),
            normals,
            indices.iter().map(|&v| uvs[v]).collect(),
            (0..indices.len() as u32).collect(),
        )
    }

    fn solid(
        positions: Vec<[f32; 3]>,
        normals: Vec<[f32; 3]>,
        uvs: Vec<[f32; 2]>,
        indices: Vec<u32>,
    ) -> Mesh {
        Mesh::new(
            PrimitiveTopology::TriangleList,
            RenderAssetUsages::default(),
        )
        .with_inserted_attribute(Mesh::ATTRIBUTE_POSITION, positions)
        .with_inserted_attribute(Mesh::ATTRIBUTE_NORMAL, normals)
        .with_inserted_attribute(Mesh::ATTRIBUTE_UV_0, uvs)
        .with_inserted_indices(Indices::U32(indices))
    }

    /// A cube of 4 m with `side` x `side` quads per face and hard edges.
    fn hard_edged_box(side: usize) -> Mesh {
        let (mut positions, mut normals, mut uvs, mut indices) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for normal in [Vec3::X, Vec3::Y, Vec3::Z]
            .into_iter()
            .flat_map(|n| [n, -n])
        {
            let u = Vec3::new(normal.y.abs(), normal.z.abs(), normal.x.abs());
            let v = normal.cross(u);
            let first = positions.len() as u32;
            for j in 0..=side {
                for i in 0..=side {
                    let (s, t) = (i as f32 / side as f32, j as f32 / side as f32);
                    // From whole numbers, so that mirrored sides meet at the same bits.
                    let [x, y] = [i, j].map(|k| (2.0 * k as f32 - side as f32) / side as f32);
                    let at = normal + u * x + v * y;
                    positions.push((at * 2.0).to_array());
                    normals.push(normal.to_array());
                    uvs.push([s, t]);
                }
            }
            let row = side as u32 + 1;
            for j in 0..side as u32 {
                for i in 0..side as u32 {
                    let a = first + j * row + i;
                    indices.extend([a, a + 1, a + row, a + 1, a + row + 1, a + row]);
                }
            }
        }
        solid(positions, normals, uvs, indices)
    }

    fn build_solid(mesh: &Mesh, locks: &[bool]) -> FlatMeshletMesh {
        AsyncComputeTaskPool::get_or_init(bevy_tasks::TaskPool::new);
        MeshletMesh::from_mesh_with_locks(
            mesh,
            MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
            locks,
        )
        .unwrap()
        .flat()
    }

    #[test]
    fn a_faceted_mesh_gets_coarser_levels_without_cracks() {
        let source = faceted(&grid());
        let locks: Vec<bool> = attribute3(&source, Mesh::ATTRIBUTE_POSITION)
            .into_iter()
            .map(|p| on_grid_border(p, p))
            .collect();
        let meshlets = build_solid(&source, &locks);
        let coarsest = meshlets.coarse_mesh(f32::MAX).0;
        assert!(
            triangle_count(&coarsest) * 4 < triangle_count(&source),
            "{} of {} triangles",
            triangle_count(&coarsest),
            triangle_count(&source)
        );
        for error in meshlets.lod_errors() {
            assert_eq!(
                inner_open_edges(&meshlets.coarse_mesh(error).0),
                0,
                "a crack at error {error}"
            );
        }
        assert_eq!(longest_border_edge(&meshlets), 1.0);
    }

    #[test]
    fn a_hard_edged_box_keeps_its_normals_at_every_level() {
        let source = hard_edged_box(48);
        let meshlets = build_solid(&source, &[]);
        let coarsest = meshlets.coarse_mesh(f32::MAX).0;
        assert!(triangle_count(&coarsest) * 4 < triangle_count(&source));
        for error in meshlets.lod_errors() {
            let mesh = meshlets.coarse_mesh(error).0;
            // Along a straight edge one side may skip a vertex the other keeps, which opens no hole.
            for (a, b) in open_edges(&mesh) {
                let along = [a, b].map(|p| p.abs().to_array().map(|c| c > 1.998));
                let shared = along[0].iter().zip(along[1]).filter(|&(&a, b)| a && b);
                assert!(shared.count() >= 2, "a crack at {a} to {b}, error {error}");
            }
            let positions = attribute3(&mesh, Mesh::ATTRIBUTE_POSITION);
            let normals = attribute3(&mesh, Mesh::ATTRIBUTE_NORMAL);
            let indices: Vec<usize> = mesh.indices().unwrap().iter().collect();
            // Every triangle has the normal of the side of the box it lies on, and next to none of
            // the surface is turned around.
            let (mut area, mut turned) = (0.0, 0.0);
            for t in indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|v| positions[v]);
                let cross = (b - a).cross(c - a);
                area += cross.length();
                if cross.dot(normals[t[0]]) < 0.0 {
                    turned += cross.length();
                }
                for (&v, at) in t.iter().zip([a, b, c]) {
                    let normal = normals[v];
                    assert!(
                        normal.abs().max_element() > 0.9999
                            && normal.distance(normals[t[0]]) < 1e-3
                            && (at.dot(normal) - 2.0).abs() < 0.002,
                        "{normal} at {at}, error {error}"
                    );
                }
            }
            assert!((area / 2.0 / 96.0 - 1.0).abs() < 0.001, "area {area}");
            assert!(turned < area * 1e-3, "{turned} of {area}");
        }
    }

    /// The grid with a texture atlas of charts of `cell` x `cell` quads: chart `k` has the UVs around
    /// `chart_center(k)`, 0.0002 per step.
    fn atlas_grid(cell: usize) -> Mesh {
        atlas(&grid(), cell)
    }

    /// [`grid`] flat on one side of its middle and with low bumps on the other.
    fn half_flat_grid() -> Mesh {
        let mut mesh = grid();
        let positions: Vec<[f32; 3]> = attribute3(&mesh, Mesh::ATTRIBUTE_POSITION)
            .into_iter()
            .enumerate()
            .map(|(v, p)| {
                let (i, j) = (v % SIDE, v / SIDE);
                let bump = if i > SIDE / 4 {
                    ((i + j) % 2) as f32 * 0.2
                } else {
                    0.0
                };
                [p.x, bump, p.z]
            })
            .collect();
        mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
        mesh
    }

    /// `source`, made by [`grid`], with its texture cut into charts of `cell` by `cell` squares.
    fn atlas(source: &Mesh, cell: usize) -> Mesh {
        let positions = attribute3(source, Mesh::ATTRIBUTE_POSITION);
        let normals = attribute3(source, Mesh::ATTRIBUTE_NORMAL);
        let side = (SIDE - 1).div_ceil(cell);
        let mut ids = HashMap::<(usize, usize), u32>::default();
        let (mut at, mut normal, mut uvs) = (Vec::new(), Vec::new(), Vec::new());
        let indices = source.indices().unwrap().iter().collect::<Vec<_>>();
        let indices = indices
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|t| {
                let i = t.iter().map(|v| v % SIDE).min().unwrap() / cell;
                let j = t.iter().map(|v| v / SIDE).min().unwrap() / cell;
                let chart = j * side + i;
                t.map(|v| {
                    *ids.entry((v, chart)).or_insert_with(|| {
                        let middle = cell as f32 / 2.0;
                        let step =
                            |k: usize, first: usize| (k as f32 - middle) - (first * cell) as f32;
                        at.push(positions[v].to_array());
                        normal.push(normals[v].to_array());
                        let uv = chart_center(chart)
                            + Vec2::new(step(v % SIDE, i), step(v / SIDE, j)) * 0.0002;
                        uvs.push(uv.to_array());
                        at.len() as u32 - 1
                    })
                })
            })
            .collect();
        solid(at, normal, uvs, indices)
    }

    /// Scattered over a texture, 0.02 apart.
    fn chart_center(chart: usize) -> Vec2 {
        let cell = chart * 1009 % 2401;
        Vec2::new((cell % 49) as f32, (cell / 49) as f32) * 0.02 + 0.01
    }

    #[test]
    fn a_texture_of_small_charts_does_not_end_the_levels() {
        let source = atlas_grid(2);
        let meshlets = build_solid(&source, &[]);
        let coarsest = meshlets.coarse_mesh(1e9).0;
        let plain = build_solid(&grid(), &[]).coarse_mesh(1e9).0;
        assert!(
            triangle_count(&coarsest) <= triangle_count(&plain) * 2,
            "{} triangles, without charts {}",
            triangle_count(&coarsest),
            triangle_count(&plain)
        );
        for error in meshlets.lod_errors() {
            assert_eq!(
                inner_open_edges(&meshlets.coarse_mesh(error).0),
                0,
                "a crack at error {error}"
            );
        }
        assert_eq!(longest_border_edge(&meshlets), 1.0);
    }

    #[test]
    fn every_triangle_shows_one_chart_of_the_texture() {
        let meshlets = build_solid(&atlas_grid(2), &[]);
        for error in meshlets.lod_errors() {
            let mesh = meshlets.coarse_mesh(error).0;
            let Some(VertexAttributeValues::Float32x2(uvs)) = mesh.attribute(Mesh::ATTRIBUTE_UV_0)
            else {
                unreachable!()
            };
            let indices: Vec<usize> = mesh.indices().unwrap().iter().collect();
            for t in indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|v| Vec2::from(uvs[v]));
                // A chart is 0.0004 wide, the next one 0.02 away.
                let widest = a.distance(b).max(b.distance(c)).max(c.distance(a));
                assert!(widest < 0.001, "{a} {b} {c} at error {error}");
            }
        }
    }

    #[test]
    fn a_triangle_over_the_edge_of_its_chart_counts_with_its_size() {
        let (buffer, stride, remap, indices) = builder_input(&atlas_grid(2));
        let locks = vec![false; remap.len()];
        let joined = simplify_across_charts(&indices, &buffer, stride, &remap, &locks).unwrap();
        assert!(joined.indices.len() * 10 <= indices.len() * 6);
        assert!(!joined.vertices.is_empty());
        let position = |v: u32| -> Vec3 {
            let v = match v.checked_sub(NEW_VERTEX) {
                Some(new) => joined.vertices[new as usize].position_of,
                None => v,
            };
            bytemuck::pod_read_unaligned(&buffer[v as usize * stride..][..12])
        };
        for t in joined.indices.as_chunks::<3>().0 {
            if t.iter().any(|&v| v >= NEW_VERTEX) {
                let [a, b, c] = t.map(position);
                let area = (b - a).cross(c - a).length() * 0.5;
                assert!(
                    joined.error >= area.sqrt(),
                    "{} for {area} m2",
                    joined.error
                );
            }
        }
    }

    /// A flat part collapses at no distance at all, into triangles far larger than the rest of its group.
    /// Where such a triangle reaches over charts its size is the error of the group and of all coarser
    /// ones, so it has to stay near the size of the others.
    #[test]
    fn a_flat_part_of_many_charts_gets_no_guessed_triangle_far_larger_than_the_rest() {
        let (buffer, stride, remap, indices) = builder_input(&atlas(&half_flat_grid(), 2));
        let mut positions_locked = vec![false; remap.len()];
        lock_outline(&indices, &remap, &mut positions_locked);
        let locks: Vec<bool> = remap
            .iter()
            .map(|&p| positions_locked[p as usize])
            .collect();
        let joined = simplify_across_charts(&indices, &buffer, stride, &remap, &locks).unwrap();
        let mut simplified = joined.indices.clone();
        for index in &mut simplified {
            if let Some(new) = index.checked_sub(NEW_VERTEX) {
                *index = joined.vertices[new as usize].position_of;
            }
        }
        let area = triangle_area(&simplified, &buffer, stride);
        let mean_side = (area / (simplified.len() / 3) as f32).sqrt();
        assert!(
            joined.error <= 4.0 * mean_side,
            "error {}, mean triangle side {mean_side} of {} triangles",
            joined.error,
            simplified.len() / 3
        );
    }

    #[test]
    fn a_chart_is_drawn_on_the_way_its_triangle_runs() {
        let triangle = [
            (Vec3::ZERO, Vec2::new(0.5, 0.5)),
            (Vec3::X, Vec2::new(0.6, 0.5)),
            (Vec3::Z, Vec2::new(0.5, 0.7)),
        ];
        let uv = drawn_on_uv(triangle, triangle[1], Vec3::new(2.0, 5.0, 1.0));
        assert!(uv.distance(Vec2::new(0.7, 0.7)) < 1e-6, "{uv}");
        let flat = [triangle[0], triangle[1], (Vec3::X * 2.0, Vec2::ZERO)];
        assert_eq!(drawn_on_uv(flat, triangle[1], Vec3::Z), triangle[1].1);
    }

    #[test]
    fn fifty_bakes_of_a_faceted_mesh_at_once_are_one() {
        let source = faceted(&grid());
        let expected = baked_bytes(&build_solid(&source, &[]));
        std::thread::scope(|scope| {
            for _ in 0..10 {
                scope.spawn(|| {
                    for _ in 0..5 {
                        assert!(
                            baked_bytes(&build_solid(&source, &[])) == expected,
                            "the same mesh gave other bytes"
                        );
                    }
                });
            }
        });
    }

    /// The vertex buffer, stride, position remap and indices the builder makes of a mesh.
    fn builder_input(mesh: &Mesh) -> (Vec<u8>, usize, Vec<u32>, Vec<u32>) {
        let buffer = mesh.create_packed_vertex_buffer_data();
        let stride = mesh.get_vertex_size() as usize;
        let remap = generate_position_remap(&VertexDataAdapter::new(&buffer, stride, 0).unwrap());
        let indices = mesh.indices().unwrap().iter().map(|i| i as u32).collect();
        (buffer, stride, remap, indices)
    }

    #[test]
    fn simplifying_across_splits_takes_nothing_and_locks_everything() {
        let (buffer, stride, remap, indices) = builder_input(&faceted(&grid()));
        let vertices = remap.len();
        let free = split_flags(&vec![false; vertices], &vec![false; vertices]);
        assert_eq!(
            simplify_across_splits(&[], &buffer, stride, &free),
            (vec![], 0.0)
        );
        let (simplified, error) = simplify_across_splits(&indices, &buffer, stride, &free);
        assert!(simplified.len() <= indices.len() / 2 && error > 0.0);

        // Three or more normals meet at the grid's positions: protected, none of them can move.
        let protected = split_flags(&vec![false; vertices], &vec![true; vertices]);
        let (simplified, _) = simplify_across_splits(&indices, &buffer, stride, &protected);
        assert!(simplified.len() * 10 > indices.len() * 9);

        let locked = split_flags(&vec![true; vertices], &vec![false; vertices]);
        assert_eq!(
            simplify_across_splits(&indices, &buffer, stride, &locked),
            (indices, 0.0)
        );
    }

    #[test]
    #[should_panic(expected = "index past the last vertex")]
    fn simplifying_across_splits_refuses_an_index_past_the_vertices() {
        let (buffer, stride, remap, _) = builder_input(&grid());
        let flags = vec![0; remap.len()];
        simplify_across_splits(&[0, 1, remap.len() as u32], &buffer, stride, &flags);
    }

    #[test]
    fn only_uv_seams_and_hard_edges_are_protected() {
        // Two vertices at one position: normals `degrees` apart, and UVs `du` apart.
        let protected = |degrees: f32, du: f32| {
            let (sin, cos) = bevy_math::ops::sin_cos(degrees.to_radians());
            let mesh = solid(
                vec![[0.0; 3], [0.0; 3], [1.0, 0.0, 0.0]],
                vec![[0.0, 1.0, 0.0], [sin, cos, 0.0], [0.0, 1.0, 0.0]],
                vec![[0.2, 0.2], [0.2 + du, 0.2], [0.7, 0.7]],
                vec![0, 1, 2],
            );
            let (buffer, stride, remap, _) = builder_input(&mesh);
            let protected = protected_splits(&buffer, stride, &remap);
            assert_eq!(protected[0], protected[1], "both sides or none");
            assert!(!protected[2]);
            protected[0]
        };
        assert!(!protected(0.0, 0.0));
        assert!(!protected(55.0, 0.0));
        assert!(protected(65.0, 0.0));
        assert!(protected(0.0, 0.1));
    }

    /// Twigs of 40 cm and 4 mm thick, three-sided, in 8 segments, scattered in a cube of 2 m.
    fn brush(twigs: u32) -> Mesh {
        let (mut positions, mut normals, mut uvs, mut indices) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for twig in 0..twigs {
            let random = |k: u32| {
                let h = (twig * 7 + k).wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
                (h.wrapping_mul(0x85eb_ca6b) >> 8) as f32 / (1 << 24) as f32
            };
            let start = Vec3::new(random(0), random(1), random(2)) * 2.0;
            let along = (Vec3::new(random(3), random(4), random(5)) - 0.5).normalize();
            let side = along.any_orthonormal_vector();
            let first = positions.len() as u32;
            for ring in 0..=8 {
                for corner in 0..3 {
                    let angle = corner as f32 * core::f32::consts::TAU / 3.0;
                    let out = bevy_math::Quat::from_axis_angle(along, angle) * side;
                    let at = start + along * (0.05 * ring as f32) + out * 0.002;
                    positions.push(at.to_array());
                    normals.push(out.to_array());
                    uvs.push([corner as f32 / 3.0, ring as f32 / 8.0]);
                }
            }
            for ring in 0..8 {
                for corner in 0..3 {
                    let a = first + ring * 3 + corner;
                    let b = first + ring * 3 + (corner + 1) % 3;
                    indices.extend([a, b, a + 3, b, b + 3, a + 3]);
                }
            }
        }
        solid(positions, normals, uvs, indices)
    }

    #[test]
    fn thin_parts_that_get_stuck_get_far_levels_of_their_area() {
        let mesh = brush(400);
        AsyncComputeTaskPool::get_or_init(Default::default);
        let build = |aggregate_thin_parts| {
            MeshletMesh::from_mesh_with_options(
                &mesh,
                MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
                &[],
                MeshletBuildOptions {
                    aggregate_thin_parts,
                    ..Default::default()
                },
            )
            .unwrap()
            .flat()
        };
        let cut = |flat: &FlatMeshletMesh, max_error: f32| {
            let (mesh, _) = flat.coarse_mesh(max_error);
            let positions = mesh
                .attribute(Mesh::ATTRIBUTE_POSITION)
                .unwrap()
                .as_float3()
                .unwrap();
            let indices: Vec<usize> = mesh.indices().unwrap().iter().collect();
            let area: f32 = indices
                .as_chunks::<3>()
                .0
                .iter()
                .map(|&[a, b, c]| {
                    let a = Vec3::from(positions[a]);
                    (Vec3::from(positions[b]) - a)
                        .cross(Vec3::from(positions[c]) - a)
                        .length()
                        * 0.5
                })
                .sum();
            (indices.len() / 3, area)
        };
        let (plain, far) = (build(false), build(true));
        // Below the first far level both are the same surface.
        assert_eq!(cut(&plain, 0.0), cut(&far, 0.0));
        let (plain_triangles, plain_area) = cut(&plain, f32::MAX);
        let (far_triangles, far_area) = cut(&far, f32::MAX);
        assert!(
            far_triangles * 4 < plain_triangles,
            "{far_triangles} of {plain_triangles} triangles"
        );
        // And no surface is lost on the way: at most what the simplification before it lost.
        assert!(
            far_area >= plain_area * 0.95,
            "{far_area} of {plain_area} m2"
        );
        // A level is only drawn where its error is small on screen.
        let errors = far.lod_errors();
        assert!(errors.iter().any(|&e| e > 0.05), "{errors:?}");
    }

    #[test]
    fn a_surface_that_simplification_keeps_gets_no_rhombi() {
        AsyncComputeTaskPool::get_or_init(Default::default);
        let mesh = grid();
        let build = |aggregate_thin_parts| {
            let options = MeshletBuildOptions {
                aggregate_thin_parts,
                ..Default::default()
            };
            let flat = MeshletMesh::from_mesh_with_options(&mesh, 4, &[], options)
                .unwrap()
                .flat();
            // The finest levels, which the builder reaches without getting stuck.
            flat.lod_errors()
                .into_iter()
                .take(3)
                .map(|error| flat.coarse_mesh(error).0.indices().unwrap().len())
                .collect::<Vec<_>>()
        };
        assert_eq!(build(false), build(true));
    }

    #[test]
    fn a_step_that_loses_surface_has_the_loss_as_its_error() {
        let simplify = |mesh: &Mesh, indices: &[u32]| {
            let (buffer, stride, remap, _) = builder_input(mesh);
            let flags = split_flags(
                &vec![false; remap.len()],
                &protected_splits(&buffer, stride, &remap),
            );
            let vertices = VertexDataAdapter::new(&buffer, stride, 0).unwrap();
            let locks = vec![false; remap.len()];
            let (after, error) =
                simplify_meshlet_group(indices, &vertices, &buffer, stride, &locks, Some(&flags))
                    .unwrap();
            let area = |i: &[u32]| triangle_area(i, &buffer, stride);
            (area(indices), area(&after), error, after)
        };
        // Straight twigs lose no surface at first, then whole twigs.
        let mesh = brush(20);
        let mut indices: Vec<u32> = mesh.indices().unwrap().iter().map(|i| i as u32).collect();
        let mut lossy = 0;
        while indices.len() > 60 {
            let (before, after, error, next) = simplify(&mesh, &indices);
            if after < before * 0.9 {
                lossy += 1;
                assert!(
                    error >= 0.25 * (before - after).sqrt(),
                    "{before} to {after} m2, error {error}"
                );
            }
            indices = next;
        }
        assert!(lossy > 0, "the brush never lost surface");
        assert_eq!(lost_area_error(4.0, 0.0), 0.5, "a quarter of 2 m");
        assert_eq!(lost_area_error(4.0, 3.7), 0.0, "a small loss is no error");

        // A closed surface keeps its small error.
        let mesh = hard_edged_box(12);
        let indices: Vec<u32> = mesh.indices().unwrap().iter().map(|i| i as u32).collect();
        let (before, after, error, _) = simplify(&mesh, &indices);
        assert!(
            (after / before - 1.0).abs() < 0.01 && error < 0.01,
            "{error}"
        );
    }
}
