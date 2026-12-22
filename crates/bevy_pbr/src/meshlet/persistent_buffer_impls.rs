use crate::meshlet::asset::{BvhNode, MeshletCullData};

use super::{asset::Meshlet, persistent_buffer::PersistentGpuBufferable};
use alloc::sync::Arc;
use bevy_math::Vec2;
use bevy_render::render_resource::BufferAddress;
use bytemuck::{Pod, Zeroable};
use wgpu_types::WriteOnly;

impl PersistentGpuBufferable for Arc<[BvhNode]> {
    type Metadata = u32;

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<BvhNode>()
    }

    fn write_bytes_le(
        &self,
        base_meshlet_index: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        buffer_offset: BufferAddress,
    ) {
        const SIZE: usize = size_of::<BvhNode>();
        for (i, &node) in self.iter().enumerate() {
            let bytes: [u8; SIZE] =
                bytemuck::cast(node.offset_aabbs(base_meshlet_index, buffer_offset));
            buffer_slice
                .slice(i * SIZE..(i + 1) * SIZE)
                .copy_from_slice(&bytes);
        }
    }
}

impl BvhNode {
    fn offset_aabbs(mut self, base_meshlet_index: u32, buffer_offset: BufferAddress) -> Self {
        let size = size_of::<BvhNode>();
        let base_bvh_node_index = (buffer_offset / size as u64) as u32;
        for i in 0..self.aabbs.len() {
            self.aabbs[i].child_offset += if self.child_is_bvh_node(i) {
                base_bvh_node_index
            } else {
                base_meshlet_index
            };
        }
        self
    }

    fn child_is_bvh_node(&self, i: usize) -> bool {
        self.child_counts[i] == u8::MAX
    }
}

/// Where the data of a mesh begins in the buffers a [`GpuMeshlet`] points into.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshletDataStart {
    /// In `u32` words. A bit offset would end at 512 MiB of positions.
    pub vertex_position_word: u32,
    /// In vertices, for normals and UVs alike.
    pub vertex_attribute: u32,
    /// In bytes.
    pub index: u32,
}

/// A [`Meshlet`] as the shaders read it (`Meshlet` in `bindings.wesl`): with offsets into the buffers
/// all meshes share.
#[derive(Copy, Clone, Pod, Zeroable)]
#[repr(C)]
struct GpuMeshlet {
    start_vertex_position_word: u32,
    start_vertex_attribute_id: u32,
    start_index_id: u32,
    vertex_count_minus_one: u8,
    triangle_count: u8,
    /// The bit within the word at `start_vertex_position_word`.
    start_vertex_position_bit: u8,
    padding: u8,
    bits_per_vertex_position_channel_x: u8,
    bits_per_vertex_position_channel_y: u8,
    bits_per_vertex_position_channel_z: u8,
    vertex_position_quantization_factor: u8,
    min_vertex_position_channel_x: f32,
    min_vertex_position_channel_y: f32,
    min_vertex_position_channel_z: f32,
}

impl GpuMeshlet {
    fn new(meshlet: &Meshlet, start: MeshletDataStart) -> Self {
        Self {
            start_vertex_position_word: start.vertex_position_word
                + meshlet.start_vertex_position_bit / u32::BITS,
            start_vertex_attribute_id: start.vertex_attribute + meshlet.start_vertex_attribute_id,
            start_index_id: start.index + meshlet.start_index_id,
            vertex_count_minus_one: meshlet.vertex_count_minus_one,
            triangle_count: meshlet.triangle_count,
            start_vertex_position_bit: (meshlet.start_vertex_position_bit % u32::BITS) as u8,
            padding: 0,
            bits_per_vertex_position_channel_x: meshlet.bits_per_vertex_position_channel_x,
            bits_per_vertex_position_channel_y: meshlet.bits_per_vertex_position_channel_y,
            bits_per_vertex_position_channel_z: meshlet.bits_per_vertex_position_channel_z,
            vertex_position_quantization_factor: meshlet.vertex_position_quantization_factor,
            min_vertex_position_channel_x: meshlet.min_vertex_position_channel_x,
            min_vertex_position_channel_y: meshlet.min_vertex_position_channel_y,
            min_vertex_position_channel_z: meshlet.min_vertex_position_channel_z,
        }
    }
}

impl PersistentGpuBufferable for Arc<[Meshlet]> {
    type Metadata = MeshletDataStart;

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<GpuMeshlet>()
    }

    fn write_bytes_le(
        &self,
        start: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        _: BufferAddress,
    ) {
        const SIZE: usize = size_of::<GpuMeshlet>();
        for (i, meshlet) in self.iter().enumerate() {
            let bytes: [u8; SIZE] = bytemuck::cast(GpuMeshlet::new(meshlet, start));
            buffer_slice
                .slice(i * SIZE..(i + 1) * SIZE)
                .copy_from_slice(&bytes);
        }
    }
}

impl PersistentGpuBufferable for Arc<[MeshletCullData]> {
    type Metadata = ();

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<MeshletCullData>()
    }

    fn write_bytes_le(
        &self,
        _: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        _: BufferAddress,
    ) {
        buffer_slice.copy_from_slice(bytemuck::cast_slice(self));
    }
}

impl PersistentGpuBufferable for Arc<[u8]> {
    type Metadata = ();

    fn size_in_bytes(&self) -> usize {
        self.len()
    }

    fn write_bytes_le(
        &self,
        _: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        _: BufferAddress,
    ) {
        buffer_slice.copy_from_slice(self);
    }
}

impl PersistentGpuBufferable for Arc<[u32]> {
    type Metadata = ();

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<u32>()
    }

    fn write_bytes_le(
        &self,
        _: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        _: BufferAddress,
    ) {
        buffer_slice.copy_from_slice(bytemuck::cast_slice(self));
    }
}

impl PersistentGpuBufferable for Arc<[Vec2]> {
    type Metadata = ();

    fn size_in_bytes(&self) -> usize {
        self.len() * size_of::<Vec2>()
    }

    fn write_bytes_le(
        &self,
        _: Self::Metadata,
        mut buffer_slice: WriteOnly<[u8]>,
        _: BufferAddress,
    ) {
        buffer_slice.copy_from_slice(bytemuck::cast_slice(self));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A meshlet whose positions begin at `bit` of its mesh, and what is uploaded for it.
    fn uploaded(bit: u32, start: MeshletDataStart) -> GpuMeshlet {
        let mut meshlet = Meshlet::zeroed();
        meshlet.start_vertex_position_bit = bit;
        meshlet.start_vertex_attribute_id = 11;
        meshlet.start_index_id = 24;
        meshlet.vertex_count_minus_one = 254;
        meshlet.triangle_count = 127;
        let meshes: Arc<[Meshlet]> = [Meshlet::zeroed(), meshlet].into();
        let mut bytes = vec![0; meshes.size_in_bytes()];
        meshes.write_bytes_le(start, WriteOnly::from_mut(&mut bytes[..]), 0);
        bytemuck::pod_read_unaligned(&bytes[size_of::<GpuMeshlet>()..])
    }

    #[test]
    fn positions_are_found_wherever_the_buffer_holds_them() {
        // The first word, the last below 2^32 bits (512 MiB), the first above, and nearly 16 GiB.
        for word in [0, (1 << 27) - 1, 1 << 27, u32::MAX - 200] {
            for bit in [0, 1, 31, 32, 77, 6399] {
                let start = MeshletDataStart {
                    vertex_position_word: word,
                    vertex_attribute: 1000,
                    index: 4000,
                };
                let meshlet = uploaded(bit, start);
                assert!(meshlet.start_vertex_position_bit < 32);
                assert_eq!(
                    u64::from(meshlet.start_vertex_position_word) * 32
                        + u64::from(meshlet.start_vertex_position_bit),
                    u64::from(word) * 32 + u64::from(bit),
                    "word {word}, bit {bit}"
                );
                assert_eq!(meshlet.start_vertex_attribute_id, 1011);
                assert_eq!(meshlet.start_index_id, 4024);
            }
        }
    }

    #[test]
    fn the_shader_reads_the_counts_and_the_bit_from_one_word() {
        let start = MeshletDataStart {
            vertex_position_word: 0,
            vertex_attribute: 0,
            index: 0,
        };
        let words: [u32; 8] = bytemuck::cast(uploaded(29, start));
        // `packed_a` in `bindings.wesl`.
        assert_eq!(words[3] & 0xff, 254);
        assert_eq!((words[3] >> 8) & 0xff, 127);
        assert_eq!((words[3] >> 16) & 0x1f, 29);
    }
}
