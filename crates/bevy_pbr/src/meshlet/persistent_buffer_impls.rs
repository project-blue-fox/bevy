use super::persistent_buffer::PersistentGpuBufferable;
use alloc::sync::Arc;
use bevy_render::render_resource::BufferAddress;
use wgpu_types::WriteOnly;

/// The tables of the meshlet meshes, as the words the shaders read.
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
