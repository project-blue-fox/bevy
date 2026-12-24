use alloc::{sync::Arc, vec::Vec};
use bevy_asset::{
    io::{Reader, Writer},
    saver::{AssetSaver, SavedAsset},
    Asset, AssetLoader, AssetPath, AsyncReadExt, AsyncWriteExt, LoadContext,
};
use bevy_math::{Vec2, Vec3};
use bevy_reflect::TypePath;
use bevy_render::render_resource::ShaderType;
use bytemuck::{Pod, Zeroable};
use lz4_flex::frame::FrameDecoder;
use std::io::{Read, Write};
use thiserror::Error;

use super::pages::{length_before_pages, PagedMeshletMesh};

/// Unique identifier for the [`MeshletMesh`] asset format.
const MESHLET_MESH_ASSET_MAGIC: u64 = 1717551717668;

/// The current version of the [`MeshletMesh`] asset format: the payload in pages (`pages.rs`).
pub const MESHLET_MESH_ASSET_VERSION: u64 = 4;

/// The format before pages, which is still read: the flat arrays as one LZ4 frame.
const MESHLET_MESH_FLAT_VERSION: u64 = 3;

/// The format version of a meshlet mesh file, from its first 16 bytes. `None` if it is no such file.
pub fn meshlet_mesh_file_version(start: &[u8]) -> Option<u64> {
    let (magic, rest) = start.split_first_chunk::<8>()?;
    let (version, _) = rest.split_first_chunk::<8>()?;
    (u64::from_le_bytes(*magic) == MESHLET_MESH_ASSET_MAGIC).then(|| u64::from_le_bytes(*version))
}

/// A mesh that has been pre-processed into multiple small clusters of triangles called meshlets.
///
/// A [`bevy_mesh::Mesh`] can be converted to a [`MeshletMesh`] using `MeshletMesh::from_mesh` when the `meshlet_processor` cargo feature is enabled.
/// The conversion step is very slow, and is meant to be ran once ahead of time, and not during runtime. This type of mesh is not suitable for
/// dynamically generated geometry.
///
/// There are restrictions on the [`Material`](`crate::Material`) functionality that can be used with this type of mesh.
/// * Materials have no control over the vertex shader or vertex attributes.
/// * Materials must be opaque. Transparent, alpha masked, and transmissive materials are not supported.
/// * Do not use normal maps baked from higher-poly geometry. Use the high-poly geometry directly and skip the normal map.
///   * If additional detail is needed, a smaller tiling normal map not baked from a mesh is ok.
/// * Material shaders must not use builtin functions that automatically calculate derivatives <https://gpuweb.github.io/gpuweb/wgsl/#derivatives>.
///   * Performing manual arithmetic on texture coordinates (UVs) is forbidden. Use the chain-rule version of arithmetic functions instead (TODO: not yet implemented).
/// * Limited control over [`bevy_render::render_resource::RenderPipelineDescriptor`] attributes.
/// * Materials must use the [`Material::meshlet_mesh_fragment_shader`](`crate::Material::meshlet_mesh_fragment_shader`) method (and similar variants for prepass/deferred shaders)
///   which requires certain shader patterns that differ from the regular material shaders.
///
/// See also [`MeshletMesh3d`](`super::MeshletMesh3d`) and [`MeshletPlugin`](`super::MeshletPlugin`).
#[derive(Asset, TypePath, Clone)]
pub struct MeshletMesh {
    /// The tables and the payload in pages, as the renderer takes them.
    pub(crate) paged: Arc<PagedMeshletMesh>,
}

/// The flat arrays of a mesh: what the builder makes, what format 3 held and what
/// [`MeshletMesh::coarse_mesh`] reads. The renderer takes the paged form.
#[derive(Clone)]
pub(crate) struct FlatMeshletMesh {
    /// Quantized and bitstream-packed vertex positions for meshlet vertices.
    pub vertex_positions: Arc<[u32]>,
    /// Octahedral-encoded and 2x16snorm packed normals for meshlet vertices.
    pub vertex_normals: Arc<[u32]>,
    /// Vertex texture coordinates for meshlet vertices, on the grid the pages store them on.
    pub vertex_uvs: Arc<[Vec2]>,
    /// Triangle indices for meshlets.
    pub indices: Arc<[u8]>,
    /// The BVH8 used for culling and LOD selection of the meshlets. The root is at index 0.
    pub bvh: Arc<[BvhNode]>,
    /// The list of meshlets making up this mesh.
    pub meshlets: Arc<[Meshlet]>,
    /// Spherical bounding volumes.
    pub meshlet_cull_data: Arc<[MeshletCullData]>,
    /// The tight AABB of the meshlet mesh, used for frustum and occlusion culling at the instance
    /// level.
    pub aabb: MeshletAabb,
    /// The depth of the culling BVH, used to determine the number of dispatches at runtime.
    pub bvh_depth: u32,
}

/// A single BVH8 node in the BVH used for culling and LOD selection of a [`MeshletMesh`].
#[derive(Copy, Clone, Default, Pod, Zeroable)]
#[repr(C)]
pub struct BvhNode {
    /// The tight AABBs of this node's children, used for frustum and occlusion during BVH
    /// traversal.
    pub aabbs: [MeshletAabbErrorOffset; 8],
    /// The LOD bounding spheres of this node's children, used for LOD selection during BVH
    /// traversal.
    pub lod_bounds: [MeshletBoundingSphere; 8],
    /// If `u8::MAX`, it indicates that the child of each children is a BVH node, otherwise it is the number of meshlets in the group.
    pub child_counts: [u8; 8],
    pub _padding: [u32; 2],
}

/// A single meshlet within a [`MeshletMesh`].
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct Meshlet {
    /// The bit offset within the parent mesh's [`MeshletMesh::vertex_positions`] buffer where the vertex positions for this meshlet begin.
    pub start_vertex_position_bit: u32,
    /// The offset within the parent mesh's [`MeshletMesh::vertex_normals`] and [`MeshletMesh::vertex_uvs`] buffers
    /// where non-position vertex attributes for this meshlet begin.
    pub start_vertex_attribute_id: u32,
    /// The offset within the parent mesh's [`MeshletMesh::indices`] buffer where the indices for this meshlet begin.
    pub start_index_id: u32,
    /// The amount of vertices in this meshlet (minus one to fit 256 in a `u8`).
    pub vertex_count_minus_one: u8,
    /// The amount of triangles in this meshlet.
    pub triangle_count: u8,
    /// Unused.
    pub padding: u16,
    /// Number of bits used to store the X channel of vertex positions within this meshlet.
    pub bits_per_vertex_position_channel_x: u8,
    /// Number of bits used to store the Y channel of vertex positions within this meshlet.
    pub bits_per_vertex_position_channel_y: u8,
    /// Number of bits used to store the Z channel of vertex positions within this meshlet.
    pub bits_per_vertex_position_channel_z: u8,
    /// Power of 2 factor used to quantize vertex positions within this meshlet.
    pub vertex_position_quantization_factor: u8,
    /// Minimum quantized X channel value of vertex positions within this meshlet.
    pub min_vertex_position_channel_x: f32,
    /// Minimum quantized Y channel value of vertex positions within this meshlet.
    pub min_vertex_position_channel_y: f32,
    /// Minimum quantized Z channel value of vertex positions within this meshlet.
    pub min_vertex_position_channel_z: f32,
}

/// Bounding spheres used for culling and choosing level of detail for a [`Meshlet`].
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
pub struct MeshletCullData {
    /// Tight bounding box, used for frustum and occlusion culling for this meshlet.
    pub aabb: MeshletAabbErrorOffset,
    /// Bounding sphere used for determining if this meshlet's group is at the correct level of detail for a given view.
    pub lod_group_sphere: MeshletBoundingSphere,
}

/// An axis-aligned bounding box used for a [`Meshlet`].
#[derive(Copy, Clone, Default, Pod, Zeroable, ShaderType)]
#[repr(C)]
pub struct MeshletAabb {
    pub center: Vec3,
    pub half_extent: Vec3,
}

// An axis-aligned bounding box used for a [`Meshlet`].
#[derive(Copy, Clone, Default, Pod, Zeroable, ShaderType)]
#[repr(C)]
pub struct MeshletAabbErrorOffset {
    pub center: Vec3,
    pub error: f32,
    pub half_extent: Vec3,
    pub child_offset: u32,
}

/// A spherical bounding volume used for a [`Meshlet`].
#[derive(Copy, Clone, Default, Pod, Zeroable)]
#[repr(C)]
pub struct MeshletBoundingSphere {
    pub center: Vec3,
    pub radius: f32,
}

impl MeshletMesh {
    /// Lays out the pages of a mesh: the one way there is from the flat arrays to the asset.
    pub(crate) fn from_flat(flat: &FlatMeshletMesh) -> Result<Self, MeshletMeshSaveOrLoadError> {
        Ok(Self {
            paged: Arc::new(PagedMeshletMesh::lay_out(flat)?),
        })
    }

    /// The pages unpacked into flat arrays.
    pub(crate) fn flat(&self) -> FlatMeshletMesh {
        self.paged
            .to_flat()
            .expect("checked when the mesh was made")
    }

    /// The bytes of this mesh's file, in format [`MESHLET_MESH_ASSET_VERSION`].
    pub fn to_file_bytes(&self) -> Result<Vec<u8>, MeshletMeshSaveOrLoadError> {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&MESHLET_MESH_ASSET_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&MESHLET_MESH_ASSET_VERSION.to_le_bytes());
        self.paged.write(&mut bytes)?;
        Ok(bytes)
    }

    /// Reads a file of format [`MESHLET_MESH_ASSET_VERSION`] or of format 3, its predecessor without
    /// pages. A damaged file is an error.
    pub fn from_file_bytes(bytes: &[u8]) -> Result<Self, MeshletMeshSaveOrLoadError> {
        match meshlet_mesh_file_version(bytes) {
            Some(MESHLET_MESH_ASSET_VERSION) => {
                let paged = PagedMeshletMesh::read(&bytes[16..])?;
                paged.validate()?;
                Ok(Self {
                    paged: Arc::new(paged),
                })
            }
            Some(MESHLET_MESH_FLAT_VERSION) => {
                let mesh = Self::from_flat(&read_flat(&bytes[16..])?)?;
                mesh.paged.validate()?;
                Ok(mesh)
            }
            Some(found) => Err(MeshletMeshSaveOrLoadError::WrongVersion { found }),
            None => Err(MeshletMeshSaveOrLoadError::WrongFileType),
        }
    }
}

impl MeshletMesh {
    /// The mesh of a file of format [`MESHLET_MESH_ASSET_VERSION`] without its pages, which stay in the
    /// file: `start` is the file up to [`meshlet_mesh_pages_offset`]. For geometry streaming, where pages
    /// are read one by one under [`MeshletPagePolicy::Manual`](super::MeshletPagePolicy::Manual); what
    /// needs the whole payload ([`Self::coarse_mesh`], [`Self::to_file_bytes`]) does not work on it.
    pub fn from_file_start(start: &[u8]) -> Result<Self, MeshletMeshSaveOrLoadError> {
        match meshlet_mesh_file_version(start) {
            Some(MESHLET_MESH_ASSET_VERSION) => {
                let paged = PagedMeshletMesh::read_without_pages(&start[16..])?;
                paged.validate()?;
                Ok(Self {
                    paged: Arc::new(paged),
                })
            }
            Some(found) => Err(MeshletMeshSaveOrLoadError::WrongVersion { found }),
            None => Err(MeshletMeshSaveOrLoadError::WrongFileType),
        }
    }

    /// Whether the mesh holds its pages. Without them only its root block is in memory.
    pub fn has_pages(&self) -> bool {
        !self.paged.without_pages
    }
}

/// The byte of a file of format [`MESHLET_MESH_ASSET_VERSION`] at which its pages begin, read from the
/// first bytes of the file (64 are enough). `None` for any other file and for fewer bytes. A page lies
/// `4 * first_word` bytes after it, see [`super::page_state::MeshletPagedMesh::first_word`].
pub fn meshlet_mesh_pages_offset(start: &[u8]) -> Option<u64> {
    (meshlet_mesh_file_version(start)? == MESHLET_MESH_ASSET_VERSION)
        .then(|| length_before_pages(start.get(16..)?))
        .flatten()
        .map(|length| 16 + length)
}

/// What follows the magic number and the version in a file of format 3.
fn read_flat(bytes: &[u8]) -> Result<FlatMeshletMesh, MeshletMeshSaveOrLoadError> {
    let short = MeshletMeshSaveOrLoadError::Damaged("the file is cut short");
    let (aabb, rest) = bytes
        .split_at_checked(size_of::<MeshletAabb>())
        .ok_or(short)?;
    let (bvh_depth, rest) = rest
        .split_first_chunk::<4>()
        .ok_or(MeshletMeshSaveOrLoadError::Damaged("the file is cut short"))?;
    let reader = &mut FrameDecoder::new(rest);
    Ok(FlatMeshletMesh {
        aabb: bytemuck::pod_read_unaligned(aabb),
        bvh_depth: u32::from_le_bytes(*bvh_depth),
        vertex_positions: read_slice(reader)?.into(),
        vertex_normals: read_slice(reader)?.into(),
        vertex_uvs: read_slice(reader)?.into(),
        indices: read_slice(reader)?.into(),
        bvh: read_slice(reader)?.into(),
        meshlets: read_slice(reader)?.into(),
        meshlet_cull_data: read_slice(reader)?.into(),
    })
}

/// An [`AssetSaver`] for `.meshlet_mesh` [`MeshletMesh`] assets.
#[derive(TypePath)]
pub struct MeshletMeshSaver;

impl AssetSaver for MeshletMeshSaver {
    type Asset = MeshletMesh;
    type Settings = ();
    type OutputLoader = MeshletMeshLoader;
    type Error = MeshletMeshSaveOrLoadError;

    async fn save(
        &self,
        writer: &mut Writer,
        asset: SavedAsset<'_, '_, MeshletMesh>,
        _settings: &(),
        _asset_path: AssetPath<'_>,
    ) -> Result<bool, MeshletMeshSaveOrLoadError> {
        writer.write_all(&asset.to_file_bytes()?).await?;
        // What is saved is read whole.
        Ok(false)
    }
}

/// An [`AssetLoader`] for `.meshlet_mesh` [`MeshletMesh`] assets.
#[derive(TypePath)]
pub struct MeshletMeshLoader;

impl AssetLoader for MeshletMeshLoader {
    type Asset = MeshletMesh;
    /// `true` leaves the pages in the file ([`MeshletMesh::from_file_start`]). A file of the format
    /// before pages is read whole either way.
    type Settings = bool;
    type Error = MeshletMeshSaveOrLoadError;

    async fn load(
        &self,
        reader: &mut dyn Reader,
        without_pages: &bool,
        _load_context: &mut LoadContext<'_>,
    ) -> Result<MeshletMesh, MeshletMeshSaveOrLoadError> {
        let mut bytes = Vec::new();
        if *without_pages {
            // Enough for the header of a file of format 4.
            bytes.resize(64, 0);
            reader.read_exact(&mut bytes).await?;
            if let Some(length) = meshlet_mesh_pages_offset(&bytes) {
                // Read in pieces: a damaged header must not ask for memory the file does not have.
                let mut piece = [0; 64 << 10];
                while (bytes.len() as u64) < length {
                    let wanted = (length - bytes.len() as u64).min(piece.len() as u64) as usize;
                    let read = reader.read(&mut piece[..wanted]).await?;
                    if read == 0 {
                        break;
                    }
                    bytes.extend_from_slice(&piece[..read]);
                }
                bytes.truncate(length as usize);
                return MeshletMesh::from_file_start(&bytes);
            }
        }
        reader.read_to_end(&mut bytes).await?;
        MeshletMesh::from_file_bytes(&bytes)
    }

    fn extensions(&self) -> &[&str] {
        &["meshlet_mesh"]
    }
}

#[derive(Error, Debug)]
pub enum MeshletMeshSaveOrLoadError {
    #[error("file was not a MeshletMesh asset")]
    WrongFileType,
    #[error("expected asset version {MESHLET_MESH_ASSET_VERSION} or {MESHLET_MESH_FLAT_VERSION} but found version {found}")]
    WrongVersion { found: u64 },
    #[error("the pages of the mesh were left in its file")]
    PagesLeftOut,
    #[error("the MeshletMesh file is damaged: {0}")]
    Damaged(&'static str),
    #[error("failed to compress or decompress asset data")]
    CompressionOrDecompression(#[from] lz4_flex::frame::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
}

fn read_u64(reader: &mut dyn Read) -> Result<u64, std::io::Error> {
    let mut bytes = [0u8; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

pub(super) fn write_slice<T: Pod>(
    field: &[T],
    writer: &mut dyn Write,
) -> Result<(), MeshletMeshSaveOrLoadError> {
    writer.write_all(&(field.len() as u64).to_le_bytes())?;
    writer.write_all(bytemuck::cast_slice(field))?;
    Ok(())
}

/// Reads what [`write_slice`] wrote. A length the data does not bear out is an error: memory is taken
/// for what is there, not for what a damaged length claims.
pub(super) fn read_slice<T: Pod>(
    mut reader: &mut dyn Read,
) -> Result<Vec<T>, MeshletMeshSaveOrLoadError> {
    let size = read_u64(reader)?.checked_mul(size_of::<T>() as u64).ok_or(
        MeshletMeshSaveOrLoadError::Damaged("a length past all memory"),
    )?;
    let mut bytes = Vec::new();
    Read::take(&mut reader, size).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != size {
        return Err(MeshletMeshSaveOrLoadError::Damaged("the data ends early"));
    }
    Ok(bytemuck::pod_collect_to_vec(&bytes))
}
