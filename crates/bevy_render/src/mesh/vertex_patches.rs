//! New vertices for meshes that keep their vertex count and layout.
//!
//! A mesh whose vertices move every frame, such as simulated cloth, would otherwise go through a whole
//! asset change each time: the mesh is cloned, its place in the slabs is freed and allocated again, its
//! vertices and indices are written, and everything that follows mesh changes does its work again.
//! [`MeshVertexPatches`] overwrites its vertices on the GPU where they are.

use alloc::sync::Arc;

use bevy_asset::AssetId;
use bevy_ecs::prelude::*;
use bevy_log::error_once;
use bevy_platform::collections::HashMap;

use crate::{
    mesh::{
        allocator::{ElementClass, MeshAllocationKey, MeshAllocator},
        Mesh,
    },
    renderer::RenderQueue,
    slab_allocator::OverwriteError,
    MainWorld,
};

/// The meshes that get new vertices this frame. A resource of the main world, there when the app renders.
///
/// The vertices are whole and packed as [`Mesh::write_packed_vertex_buffer_data`] packs them, with the vertex
/// count and layout the mesh was extracted with; others are refused with an error. The mesh is drawn with them
/// from this frame on, until the next patch or change of the asset.
///
/// A patch raises no [`AssetEvent`](bevy_asset::AssetEvent), so nothing that follows mesh changes sees it. The
/// asset has to be kept current by whoever patches it (`Assets::get_mut_untracked`): whenever the mesh is extracted
/// again, for whatever reason, its vertices come from the asset.
#[derive(Resource, Default)]
pub struct MeshVertexPatches {
    waiting: HashMap<AssetId<Mesh>, Arc<Vec<u8>>>,
}

impl MeshVertexPatches {
    /// Gives the mesh new vertices this frame, in place of any it was given before in this frame.
    ///
    /// The renderer lets go of `vertices` once they are written, so a caller that keeps a clone can fill the same
    /// memory again as soon as [`Arc::get_mut`] succeeds.
    pub fn set(&mut self, mesh: AssetId<Mesh>, vertices: Arc<Vec<u8>>) {
        self.waiting.insert(mesh, vertices);
    }

    /// The vertices the mesh is given this frame.
    pub fn get(&self, mesh: AssetId<Mesh>) -> Option<&Arc<Vec<u8>>> {
        self.waiting.get(&mesh)
    }

    /// Forgets all patches of this frame.
    pub fn clear(&mut self) {
        self.waiting.clear();
    }
}

/// This frame's patches in the render world.
#[derive(Resource, Default)]
pub(crate) struct ExtractedMeshVertexPatches(HashMap<AssetId<Mesh>, Arc<Vec<u8>>>);

pub(crate) fn extract_mesh_vertex_patches(
    mut main_world: ResMut<MainWorld>,
    mut extracted: ResMut<ExtractedMeshVertexPatches>,
) {
    extracted.0.clear();
    if let Some(mut patches) = main_world.get_resource_mut::<MeshVertexPatches>()
        && !patches.waiting.is_empty()
    {
        core::mem::swap(&mut extracted.0, &mut patches.waiting);
    }
}

/// Writes this frame's patches. After the meshes are allocated, so that a mesh that got another place this frame
/// is patched there.
pub(crate) fn write_mesh_vertex_patches(
    mesh_allocator: Res<MeshAllocator>,
    mut patches: ResMut<ExtractedMeshVertexPatches>,
    render_queue: Res<RenderQueue>,
) {
    patches.0.clear();
    for (mesh_id, vertices) in patches.0.drain() {
        if let Err(OverwriteError::WrongLength { expected, given }) =
            mesh_allocator.patch_vertices(mesh_id, &vertices, &render_queue)
        {
            error_once!(
                "A patch of {given} bytes for the vertices of {mesh_id:?} is refused: they take {expected} bytes"
            );
        }
    }
}

impl MeshAllocator {
    /// Overwrites the vertices of a mesh where they are.
    fn patch_vertices(
        &self,
        mesh_id: AssetId<Mesh>,
        vertices: &[u8],
        render_queue: &RenderQueue,
    ) -> Result<(), OverwriteError> {
        self.overwrite_element_data(
            &MeshAllocationKey::new(mesh_id, ElementClass::Vertex),
            vertices,
            render_queue,
        )
    }
}
