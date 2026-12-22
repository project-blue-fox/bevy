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
///
/// Where each item goes is planned outside, by an [`ElementPlanner`]: several buffers can share one.
pub struct PersistentGpuBuffer<T: PersistentGpuBufferable> {
    /// Debug label for the buffer.
    label: &'static str,
    /// Handle to the GPU buffer.
    buffer: Buffer,
    /// Queue of pending writes: the data, its metadata and the byte it starts at.
    write_queue: Vec<(T, T::Metadata, BufferAddress)>,
}

impl<T: PersistentGpuBufferable> PersistentGpuBuffer<T> {
    /// Create a new persistent buffer.
    pub fn new(label: &'static str, render_device: &RenderDevice) -> Self {
        Self {
            label,
            buffer: create_buffer(label, 0, render_device),
            write_queue: Vec::new(),
        }
    }

    /// Queue an item of type T to be written at the byte `start`.
    pub fn queue_write(&mut self, data: T, metadata: T::Metadata, start: BufferAddress) {
        debug_assert!((data.size_in_bytes() as u64).is_multiple_of(COPY_BUFFER_ALIGNMENT));
        self.write_queue.push((data, metadata, start));
    }

    /// Upload all pending data to the GPU buffer, after growing it to `planned_size` bytes.
    pub fn perform_writes(
        &mut self,
        planned_size: BufferAddress,
        render_queue: &RenderQueue,
        render_device: &RenderDevice,
    ) {
        if planned_size > self.buffer.size() {
            self.expand_buffer(planned_size, render_device, render_queue);
        }

        let queue_count = self.write_queue.len();

        for (data, metadata, start) in self.write_queue.drain(..) {
            let size = NonZero::<u64>::new(data.size_in_bytes() as u64).unwrap();
            let mut buffer_view = render_queue
                .write_buffer_with(&self.buffer, start, size)
                .unwrap();
            data.write_bytes_le(metadata, buffer_view.slice(..), start);
        }

        let queue_saturation = queue_count as f32 / self.write_queue.capacity() as f32;
        if queue_saturation < 0.3 {
            self.write_queue = Vec::new();
        }
    }

    pub fn binding(&self) -> BindingResource<'_> {
        self.buffer.as_entire_binding()
    }

    /// The size of the buffer on the GPU in bytes.
    pub fn size(&self) -> BufferAddress {
        self.buffer.size()
    }

    /// Expand the buffer by creating a new buffer and copying old data over.
    fn expand_buffer(
        &mut self,
        size: BufferAddress,
        render_device: &RenderDevice,
        render_queue: &RenderQueue,
    ) {
        let new_buffer = create_buffer(self.label, size, render_device);

        let mut command_encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("persistent_gpu_buffer_expand"),
        });
        command_encoder.copy_buffer_to_buffer(&self.buffer, 0, &new_buffer, 0, self.buffer.size());
        render_queue.submit([command_encoder.finish()]);

        self.buffer = new_buffer;
    }
}

fn create_buffer(label: &'static str, size: BufferAddress, render_device: &RenderDevice) -> Buffer {
    render_device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    })
}

/// Plans where items lie in a buffer that grows, counted in elements.
///
/// Buffers read with the same index share one planner, so an item has the same place in all of them.
/// With a planner each, two buffers can choose different places as soon as one of them may not grow
/// as the other does.
pub struct ElementPlanner {
    /// Tracks the free ranges.
    ranges: RangeAllocator<u64>,
    /// How many elements the buffers may hold.
    max_elements: u64,
    used: u64,
}

impl ElementPlanner {
    pub fn new(max_elements: u64) -> Self {
        Self {
            ranges: RangeAllocator::new(0..0),
            max_elements,
            used: 0,
        }
    }

    /// Whether there is room for `elements` in one piece, after growing if need be.
    pub fn fits(&mut self, elements: u64) -> bool {
        if let Ok(range) = self.ranges.allocate_range(elements) {
            self.ranges.free_range(range);
            return true;
        }
        self.end_of_use() + elements <= self.max_elements
    }

    /// Takes a range of `elements`, growing the planned buffer when there is no room: to twice its
    /// size, so that few growths copy it, but never past the limit. `None` if it does not fit.
    pub fn allocate(&mut self, elements: u64) -> Option<Range<u64>> {
        let range = match self.ranges.allocate_range(elements) {
            Ok(range) => range,
            Err(_) => {
                let needed = self.end_of_use() + elements;
                if needed > self.max_elements {
                    return None;
                }
                let doubled = (self.capacity() * 2).min(self.max_elements);
                self.ranges.grow_to(doubled.max(needed));
                self.ranges.allocate_range(elements).ok()?
            }
        };
        self.used += elements;
        Some(range)
    }

    /// Mark a range as no longer needed.
    pub fn free(&mut self, range: Range<u64>) {
        self.used -= range.end - range.start;
        self.ranges.free_range(range);
    }

    /// The planned size of the buffers.
    pub fn capacity(&self) -> u64 {
        self.ranges.initial_range().end
    }

    /// The elements in use.
    pub fn used(&self) -> u64 {
        self.used
    }

    pub fn max_elements(&self) -> u64 {
        self.max_elements
    }

    /// Where the last range in use ends.
    fn end_of_use(&self) -> u64 {
        self.ranges
            .allocated_ranges()
            .last()
            .map_or(0, |range| range.end)
    }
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
    use super::ElementPlanner;

    /// The binding limit of NVIDIA and AMD on Vulkan.
    const LIMIT: u64 = 2147483644;
    const MIB: u64 = 1 << 20;

    /// The planned size after `sizes` were allocated one after the other.
    fn planned(sizes: impl IntoIterator<Item = u64>) -> u64 {
        let mut planner = ElementPlanner::new(LIMIT);
        let mut end = 0;
        for size in sizes {
            let range = planner.allocate(size).unwrap();
            assert_eq!(range, end..end + size, "without gaps");
            end = range.end;
        }
        assert_eq!(planner.used(), end);
        planner.capacity()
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
    }

    #[test]
    fn nothing_is_planned_past_the_limit() {
        let mut planner = ElementPlanner::new(LIMIT);
        let first = planner.allocate(LIMIT - 8).unwrap();
        assert!(!planner.fits(12));
        assert_eq!(planner.allocate(12), None);
        assert_eq!(planner.used(), LIMIT - 8, "a refusal takes nothing");
        assert!(planner.capacity() <= LIMIT);
        planner.free(first);
        assert!(planner.fits(12), "freed space counts again");
        assert_eq!(planner.allocate(12), Some(0..12));
    }

    #[test]
    fn asking_whether_an_item_fits_changes_nothing() {
        let mut planner = ElementPlanner::new(LIMIT);
        let first = planner.allocate(64).unwrap();
        planner.allocate(64).unwrap();
        planner.free(first.clone());
        let before = (planner.capacity(), planner.used());
        for elements in [1, 64, 65, LIMIT - 128, LIMIT] {
            assert_eq!(
                planner.fits(elements),
                elements <= LIMIT - 128,
                "{elements}"
            );
        }
        assert_eq!((planner.capacity(), planner.used()), before);
        assert_eq!(planner.allocate(64), Some(first));
    }

    #[test]
    fn a_freed_range_is_used_again_before_the_buffer_grows() {
        let mut planner = ElementPlanner::new(LIMIT);
        let first = planner.allocate(64).unwrap();
        planner.allocate(64).unwrap();
        let size = planner.capacity();
        planner.free(first.clone());
        assert_eq!(planner.allocate(64), Some(first));
        assert_eq!(planner.capacity(), size);
    }
}
