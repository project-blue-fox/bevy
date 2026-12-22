use bevy_render::{
    render_resource::{
        BindingResource, Buffer, BufferAddress, BufferDescriptor, BufferUsages,
        CommandEncoderDescriptor, COPY_BUFFER_ALIGNMENT,
    },
    renderer::{RenderDevice, RenderQueue},
};
use core::{num::NonZero, ops::Range};
use range_alloc::RangeAllocator;
use wgpu_types::WriteOnly;

/// Wrapper for a GPU buffer holding a large amount of data that persists across frames.
pub struct PersistentGpuBuffer<T: PersistentGpuBufferable> {
    /// Debug label for the buffer.
    label: &'static str,
    /// Handle to the GPU buffer.
    buffer: Buffer,
    /// Tracks free slices of the buffer.
    allocation_planner: RangeAllocator<BufferAddress>,
    /// The largest size the whole buffer can still be bound at.
    max_binding_size: BufferAddress,
    /// Queue of pending writes, and associated metadata.
    write_queue: Vec<(T, T::Metadata, Range<BufferAddress>)>,
}

impl<T: PersistentGpuBufferable> PersistentGpuBuffer<T> {
    /// Create a new persistent buffer.
    pub fn new(label: &'static str, render_device: &RenderDevice) -> Self {
        Self {
            label,
            buffer: render_device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: 0,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            allocation_planner: RangeAllocator::new(0..0),
            max_binding_size: render_device.limits().max_storage_buffer_binding_size,
            write_queue: Vec::new(),
        }
    }

    /// Queue an item of type T to be added to the buffer, returning the byte range within the buffer that it will be located at.
    pub fn queue_write(&mut self, data: T, metadata: T::Metadata) -> Range<BufferAddress> {
        let data_size = data.size_in_bytes() as u64;
        debug_assert!(data_size.is_multiple_of(COPY_BUFFER_ALIGNMENT));
        let buffer_slice = allocate_or_grow(
            &mut self.allocation_planner,
            data_size,
            self.max_binding_size,
        );
        self.write_queue
            .push((data, metadata, buffer_slice.clone()));
        buffer_slice
    }

    /// Upload all pending data to the GPU buffer.
    pub fn perform_writes(&mut self, render_queue: &RenderQueue, render_device: &RenderDevice) {
        if self.allocation_planner.initial_range().end > self.buffer.size() {
            self.expand_buffer(render_device, render_queue);
        }

        let queue_count = self.write_queue.len();

        for (data, metadata, buffer_slice) in self.write_queue.drain(..) {
            let buffer_slice_size =
                NonZero::<u64>::new(buffer_slice.end - buffer_slice.start).unwrap();
            let mut buffer_view = render_queue
                .write_buffer_with(&self.buffer, buffer_slice.start, buffer_slice_size)
                .unwrap();
            data.write_bytes_le(metadata, buffer_view.slice(..), buffer_slice.start);
        }

        let queue_saturation = queue_count as f32 / self.write_queue.capacity() as f32;
        if queue_saturation < 0.3 {
            self.write_queue = Vec::new();
        }
    }

    /// Mark a section of the GPU buffer as no longer needed.
    pub fn mark_slice_unused(&mut self, buffer_slice: Range<BufferAddress>) {
        self.allocation_planner.free_range(buffer_slice);
    }

    pub fn binding(&self) -> BindingResource<'_> {
        self.buffer.as_entire_binding()
    }

    /// Expand the buffer by creating a new buffer and copying old data over.
    fn expand_buffer(&mut self, render_device: &RenderDevice, render_queue: &RenderQueue) {
        let size = self.allocation_planner.initial_range();
        let new_buffer = render_device.create_buffer(&BufferDescriptor {
            label: Some(self.label),
            size: size.end - size.start,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("persistent_gpu_buffer_expand"),
        });
        command_encoder.copy_buffer_to_buffer(&self.buffer, 0, &new_buffer, 0, self.buffer.size());
        render_queue.submit([command_encoder.finish()]);

        self.buffer = new_buffer;
    }
}

/// Finds room for `data_size` bytes, growing the planned buffer when there is none: to twice its size, so
/// that few growths copy it, but not past what can be bound while the data still fits below that.
fn allocate_or_grow(
    planner: &mut RangeAllocator<BufferAddress>,
    data_size: BufferAddress,
    max_binding_size: BufferAddress,
) -> Range<BufferAddress> {
    if let Ok(slice) = planner.allocate_range(data_size) {
        return slice;
    }
    let size = planner.initial_range().end;
    planner.grow_to((size * 2).min(max_binding_size).max(size + data_size));
    planner.allocate_range(data_size).unwrap()
}

/// A trait representing data that can be written to a [`PersistentGpuBuffer`].
pub trait PersistentGpuBufferable {
    /// Additional metadata associated with each item, made available during `write_bytes_le`.
    type Metadata;

    /// The size in bytes of `self`. This will determine the size of the buffer passed into
    /// `write_bytes_le`.
    ///
    /// All data written must be in a multiple of `wgpu::COPY_BUFFER_ALIGNMENT` bytes. Failure to do so will
    /// result in a panic when using [`PersistentGpuBuffer`].
    fn size_in_bytes(&self) -> usize;

    /// Convert `self` + `metadata` into bytes (little-endian), and write to the provided buffer slice.
    /// Any bytes not written to in the slice will be zeroed out when uploaded to the GPU.
    fn write_bytes_le(
        &self,
        metadata: Self::Metadata,
        buffer_slice: WriteOnly<[u8]>,
        buffer_offset: BufferAddress,
    );
}

#[cfg(test)]
mod tests {
    use super::allocate_or_grow;
    use range_alloc::RangeAllocator;

    /// The binding limit of NVIDIA and AMD on Vulkan.
    const LIMIT: u64 = 2147483644;
    const MIB: u64 = 1 << 20;

    /// The planned size after `sizes` were allocated one after the other.
    fn planned(sizes: impl IntoIterator<Item = u64>) -> u64 {
        let mut planner = RangeAllocator::new(0..0);
        let mut end = 0;
        for size in sizes {
            let slice = allocate_or_grow(&mut planner, size, LIMIT);
            assert_eq!(slice, end..end + size, "without gaps");
            end = slice.end;
        }
        planner.initial_range().end
    }

    #[test]
    fn the_buffer_never_grows_past_twice_its_data() {
        // Whatever the first size, and so whatever the order the meshes load in.
        for first in 1..40 {
            let data = first * MIB + 60 * 12 * MIB;
            let planned = planned([first * MIB].into_iter().chain([12 * MIB; 60]));
            assert!(
                planned <= 2 * data,
                "first {first} MiB: {planned} bytes for {data}"
            );
        }
        assert_eq!(planned([4, 4000, 8]), 8008, "a large item fits exactly");
    }

    #[test]
    fn the_buffer_stays_bindable_while_its_data_fits() {
        // 1.5 GiB in 128 meshes: doubling alone would end at 3 GiB for some first sizes.
        for first in 1..40 {
            let planned = planned([first * MIB].into_iter().chain([12 * MIB; 128]));
            assert!(planned <= LIMIT, "first {first} MiB: {planned} bytes");
        }
        assert_eq!(
            planned([LIMIT - 8, 4, 4]),
            LIMIT,
            "up to the last byte of the limit"
        );
        // Past the limit it grows by what is needed; binding it is then the device's error.
        assert_eq!(planned([LIMIT - 8, 12]), LIMIT + 4);
    }

    #[test]
    fn a_freed_slice_is_used_again_before_the_buffer_grows() {
        let mut planner = RangeAllocator::new(0..0);
        let first = allocate_or_grow(&mut planner, 64, LIMIT);
        allocate_or_grow(&mut planner, 64, LIMIT);
        let size = planner.initial_range().end;
        planner.free_range(first.clone());
        assert_eq!(allocate_or_grow(&mut planner, 64, LIMIT), first);
        assert_eq!(planner.initial_range().end, size);
    }
}
