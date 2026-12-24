use alloc::string::String;
use bevy_render::{
    render_resource::{
        BindingResource, Buffer, BufferAddress, BufferDescriptor, BufferUsages, CommandEncoder,
        COPY_BUFFER_ALIGNMENT,
    },
    renderer::{RenderDevice, RenderQueue},
};
use core::{num::NonZero, ops::Range};
use range_alloc::RangeAllocator;
use thiserror::Error;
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
            buffer: render_device.create_buffer(&descriptor(label, 0)),
            write_queue: Vec::new(),
        }
    }

    /// Queue an item of type T to be written at the byte `start`.
    pub fn queue_write(&mut self, data: T, metadata: T::Metadata, start: BufferAddress) {
        debug_assert!((data.size_in_bytes() as u64).is_multiple_of(COPY_BUFFER_ALIGNMENT));
        self.write_queue.push((data, metadata, start));
    }

    /// Upload all pending data to the GPU buffer, which has to have grown to hold it.
    ///
    /// A write the device does not take is dropped. The device reports why to its error handler; the
    /// error returned names the buffer.
    pub fn perform_writes(&mut self, render_queue: &RenderQueue) -> Result<(), WriteRefused> {
        let queue_count = self.write_queue.len();
        let mut refused = None;

        for (data, metadata, start) in self.write_queue.drain(..) {
            let size = NonZero::<u64>::new(data.size_in_bytes() as u64).unwrap();
            let Some(mut buffer_view) = render_queue.write_buffer_with(&self.buffer, start, size)
            else {
                refused.get_or_insert(WriteRefused {
                    label: self.label,
                    size: size.get(),
                    start,
                });
                continue;
            };
            data.write_bytes_le(metadata, buffer_view.slice(..), start);
        }

        let queue_saturation = queue_count as f32 / self.write_queue.capacity() as f32;
        if queue_saturation < 0.3 {
            self.write_queue = Vec::new();
        }
        refused.map_or(Ok(()), Err)
    }

    #[cfg(test)]
    pub(super) fn buffer(&self) -> &Buffer {
        &self.buffer
    }

    pub fn binding(&self) -> BindingResource<'_> {
        self.buffer.as_entire_binding()
    }

    /// The size of the buffer on the GPU in bytes.
    pub fn size(&self) -> BufferAddress {
        self.buffer.size()
    }
}

/// What growing needs of a [`PersistentGpuBuffer`], whatever it holds. Growing is done in two steps,
/// so that several buffers grow together or not at all.
pub trait GrowableBuffer {
    /// A buffer of `size` bytes to grow into, or `None` if this one already holds as much.
    fn larger(
        &self,
        size: BufferAddress,
        render_device: &RenderDevice,
    ) -> Result<Option<Buffer>, BufferRefused>;

    /// Takes over the buffer [`Self::larger`] gave, with the old contents.
    fn grow_into(&mut self, new_buffer: Buffer, command_encoder: &mut CommandEncoder);
}

impl<T: PersistentGpuBufferable> GrowableBuffer for PersistentGpuBuffer<T> {
    fn larger(
        &self,
        size: BufferAddress,
        render_device: &RenderDevice,
    ) -> Result<Option<Buffer>, BufferRefused> {
        if size <= self.buffer.size() {
            return Ok(None);
        }
        render_device
            .try_create_buffer(&descriptor(self.label, size))
            .map(Some)
            .map_err(|reason| BufferRefused {
                label: self.label,
                size,
                reason,
            })
    }

    fn grow_into(&mut self, new_buffer: Buffer, command_encoder: &mut CommandEncoder) {
        command_encoder.copy_buffer_to_buffer(&self.buffer, 0, &new_buffer, 0, self.buffer.size());
        self.buffer = new_buffer;
    }
}

/// The device gave no buffer of this size.
#[derive(Debug, Error)]
#[error("the device gives no buffer of {size} bytes for `{label}`: {reason}")]
pub struct BufferRefused {
    label: &'static str,
    size: BufferAddress,
    reason: String,
}

/// The device took no write into a buffer: the buffer or the staging memory for it is missing.
#[derive(Debug, Error, PartialEq, Eq)]
#[error("{size} bytes at byte {start} of the buffer `{label}` were not written")]
pub struct WriteRefused {
    label: &'static str,
    size: u64,
    start: BufferAddress,
}

fn descriptor(label: &'static str, size: BufferAddress) -> BufferDescriptor<'static> {
    BufferDescriptor {
        label: Some(label),
        size,
        usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    }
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
    /// The fewest elements a growth adds.
    min_step: u64,
    used: u64,
}

/// An exact copy, to plan on and to go back to when the buffers do not grow as planned.
impl Clone for ElementPlanner {
    fn clone(&self) -> Self {
        let capacity = self.capacity();
        let mut ranges = RangeAllocator::new(0..capacity);
        if capacity > 0 {
            // The allocator cannot be copied: take everything, then give back what is free.
            let all = ranges.allocate_range(capacity);
            debug_assert!(all.is_ok());
            let mut free_from = 0;
            for used in self.ranges.allocated_ranges() {
                if used.start > free_from {
                    ranges.free_range(free_from..used.start);
                }
                free_from = used.end;
            }
            if capacity > free_from {
                ranges.free_range(free_from..capacity);
            }
        }
        Self { ranges, ..*self }
    }
}

impl ElementPlanner {
    pub fn new(max_elements: u64, min_step: u64) -> Self {
        Self {
            ranges: RangeAllocator::new(0..0),
            max_elements,
            min_step,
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

    /// Takes a range of `elements`, growing the planned buffer when there is no room: by an eighth
    /// of its size and at least by the smallest step, so that little memory lies unused, but never
    /// past the limit. `None` if it does not fit.
    pub fn allocate(&mut self, elements: u64) -> Option<Range<u64>> {
        let range = match self.ranges.allocate_range(elements) {
            Ok(range) => range,
            Err(_) => {
                let needed = self.end_of_use() + elements;
                if needed > self.max_elements {
                    return None;
                }
                let step = (self.capacity() / 8).max(self.min_step);
                let grown = (self.capacity() + step).min(self.max_elements);
                self.ranges.grow_to(grown.max(needed));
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
    use super::{ElementPlanner, GrowableBuffer, PersistentGpuBuffer, WriteRefused};
    use alloc::sync::Arc;
    use bevy_platform::future::block_on;

    /// The binding limit of NVIDIA and AMD on Vulkan.
    const LIMIT: u64 = 2147483644;
    const MIB: u64 = 1 << 20;

    /// The step of a buffer with elements of one byte.
    const STEP: u64 = 16 * MIB;

    /// The planned size after `sizes` were allocated one after the other.
    fn planned(sizes: impl IntoIterator<Item = u64>) -> u64 {
        let mut planner = ElementPlanner::new(LIMIT, STEP);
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
    fn the_buffer_grows_by_an_eighth_and_at_least_by_the_step() {
        let mut planner = ElementPlanner::new(LIMIT, STEP);
        planner.allocate(4).unwrap();
        assert_eq!(planner.capacity(), STEP, "the first growth is a whole step");
        planner.allocate(STEP - 4).unwrap();
        assert_eq!(planner.capacity(), STEP, "which is used before the next");
        planner.allocate(4).unwrap();
        assert_eq!(planner.capacity(), 2 * STEP);
        planner.allocate(63 * STEP - 4).unwrap();
        assert_eq!(planner.capacity(), 64 * STEP, "a large item fits exactly");
        planner.allocate(4).unwrap();
        assert_eq!(planner.capacity(), 72 * STEP, "an eighth of the size");
    }

    #[test]
    fn the_buffer_holds_little_more_than_its_data() {
        // Whatever the first size, and so whatever the order the meshes load in.
        for first in 1..40 {
            for item in [12 * MIB, 31 * MIB] {
                let data = first * MIB + 60 * item;
                let planned = planned([first * MIB].into_iter().chain([item; 60]));
                assert!(
                    planned <= data + (data / 8).max(STEP),
                    "first {first} MiB: {planned} bytes for {data}"
                );
            }
        }
    }

    #[test]
    fn the_buffer_stays_bindable_while_its_data_fits() {
        // 1.5 GiB in 128 meshes.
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
    fn a_write_the_buffer_cannot_take_is_an_error() {
        let (device, queue) = crate::meshlet::test_device::with_buffers_up_to(1 << 20);
        let mut buffer = PersistentGpuBuffer::<Arc<[u32]>>::new("small", &device);
        // Nothing grew the buffer: what a refused allocation would leave behind.
        buffer.queue_write([1u32, 2].into(), (), 8);
        let scope = device
            .wgpu_device()
            .push_error_scope(wgpu::ErrorFilter::Validation);
        assert_eq!(
            buffer.perform_writes(&queue),
            Err(WriteRefused {
                label: "small",
                size: 8,
                start: 8
            })
        );
        assert!(
            block_on(scope.pop()).is_some(),
            "the device hears of it too"
        );
        assert_eq!(
            buffer.perform_writes(&queue),
            Ok(()),
            "and it is not tried again"
        );
    }

    #[test]
    fn a_buffer_the_device_does_not_give_is_an_error_and_not_a_broken_buffer() {
        let (device, _) = crate::meshlet::test_device::with_buffers_up_to(1 << 20);
        let buffer = PersistentGpuBuffer::<Arc<[u32]>>::new("small", &device);
        let refused = buffer.larger(2 << 20, &device).unwrap_err().to_string();
        assert!(
            refused.contains("2097152") && refused.contains("small"),
            "{refused}"
        );
        assert!(buffer.larger(1 << 20, &device).unwrap().is_some());
        assert!(buffer.larger(0, &device).unwrap().is_none());
    }

    #[test]
    fn nothing_is_planned_past_the_limit() {
        let mut planner = ElementPlanner::new(LIMIT, STEP);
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
        let mut planner = ElementPlanner::new(LIMIT, STEP);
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
    fn a_copy_of_a_plan_has_the_same_ranges_and_leaves_the_original_alone() {
        let mut planner = ElementPlanner::new(LIMIT, STEP);
        let ranges = [64, 32, 64, 16, STEP].map(|size| planner.allocate(size).unwrap());
        for gone in [&ranges[1], &ranges[3]] {
            planner.free(gone.clone());
        }
        let mut copy = planner.clone();
        assert_eq!(
            (copy.capacity(), copy.used()),
            (planner.capacity(), planner.used())
        );
        // Both place the same items at the same places, holes first.
        for size in [16, 32, STEP, 8] {
            assert_eq!(copy.allocate(size), planner.allocate(size), "{size}");
        }
        assert_eq!(copy.capacity(), planner.capacity());
        let before = planner.capacity();
        copy.allocate(8 * STEP).unwrap();
        assert_eq!(planner.capacity(), before);

        let empty = ElementPlanner::new(LIMIT, STEP).clone();
        assert_eq!((empty.capacity(), empty.used()), (0, 0));
    }

    #[test]
    fn a_freed_range_is_used_again_before_the_buffer_grows() {
        let mut planner = ElementPlanner::new(LIMIT, STEP);
        let first = planner.allocate(64).unwrap();
        planner.allocate(64).unwrap();
        let size = planner.capacity();
        planner.free(first.clone());
        assert_eq!(planner.allocate(64), Some(first));
        assert_eq!(planner.capacity(), size);
    }

    /// Buffers are made on a system's thread while shaders are compiled on others, and both put error
    /// scopes around their calls. Without wgpu's `std` feature the scopes are one stack for all threads.
    #[test]
    fn the_error_scopes_of_one_thread_leave_those_of_another_alone() {
        use std::sync::mpsc::channel;
        let (device, _) = crate::meshlet::test_device::with_buffers_up_to(1 << 20);
        let device = device.wgpu_device().clone();
        let (pushed, other_has_pushed) = channel();
        let (popped, first_has_popped) = channel();

        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let other = std::thread::spawn({
            let device = device.clone();
            move || {
                let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
                pushed.send(()).unwrap();
                first_has_popped.recv().unwrap();
                drop(scope.pop());
            }
        });
        other_has_pushed.recv().unwrap();
        // Panics when the other thread's scope lies on top of this one.
        drop(scope.pop());
        popped.send(()).unwrap();
        other.join().unwrap();
    }
}
