//! Stable instance slots and the persistent GPU buffers indexed by them.
//!
//! Every meshlet instance keeps one slot (its instance ID on the GPU) from the frame it enters the
//! scene until it leaves; a freed slot is reused, lowest first. The per-instance buffers persist
//! across frames and only the slots written since the last upload go to the GPU, so a frame in which
//! nothing changed uploads nothing. `PersistentGpuBuffer` does not fit: it appends variable-size
//! slices and cannot overwrite one in place.

use alloc::collections::BTreeSet;
use bevy_render::{
    material_bind_groups::bf_diag,
    render_resource::{
        encase::{internal::WriteInto, StorageBuffer},
        BindingResource, Buffer, BufferDescriptor, BufferUsages, ShaderSize, ShaderType,
    },
    renderer::{RenderDevice, RenderQueue},
    sync_world::{MainEntity, MainEntityHashMap},
};
use core::ops::Range;

/// The slot of each instance, with a free list.
#[derive(Default)]
pub(crate) struct SlotTable {
    slot_of: MainEntityHashMap<u32>,
    entity_of: Vec<Option<MainEntity>>,
    free: BTreeSet<u32>,
}

impl SlotTable {
    pub(crate) fn get(&self, entity: MainEntity) -> Option<u32> {
        self.slot_of.get(&entity).copied()
    }

    /// The instance's slot: its own, else the lowest free one, else a new one past the end.
    pub(crate) fn insert(&mut self, entity: MainEntity) -> u32 {
        if let Some(slot) = self.get(entity) {
            return slot;
        }
        let slot = match self.free.pop_first() {
            Some(slot) => {
                self.entity_of[slot as usize] = Some(entity);
                slot
            }
            None => {
                self.entity_of.push(Some(entity));
                self.entity_of.len() as u32 - 1
            }
        };
        self.slot_of.insert(entity, slot);
        slot
    }

    /// Frees the instance's slot. Free slots at the end are dropped, so [`Self::len`] shrinks.
    pub(crate) fn remove(&mut self, entity: MainEntity) -> Option<u32> {
        let slot = self.slot_of.remove(&entity)?;
        self.entity_of[slot as usize] = None;
        self.free.insert(slot);
        while let Some(&last) = self.free.last() {
            if last as usize + 1 != self.entity_of.len() {
                break;
            }
            self.free.pop_last();
            self.entity_of.pop();
        }
        Some(slot)
    }

    pub(crate) fn entity(&self, slot: u32) -> Option<MainEntity> {
        self.entity_of.get(slot as usize).copied().flatten()
    }

    /// Slots up to the highest one in use (the GPU's instance count): live and free ones.
    pub(crate) fn len(&self) -> u32 {
        self.entity_of.len() as u32
    }

    /// Slots in use.
    pub(crate) fn live(&self) -> u32 {
        self.slot_of.len() as u32
    }
}

/// The slots whose visibility changed, in order, so a view's bits can follow them without looking
/// at the others. A view remembers the generation it is at.
#[derive(Default)]
pub(crate) struct SlotChanges {
    /// Changes dropped from the front of the log.
    dropped: u64,
    slots: Vec<u32>,
}

impl SlotChanges {
    pub(crate) fn push(&mut self, slot: u32) {
        self.slots.push(slot);
    }

    /// The changes ever pushed.
    pub(crate) fn generation(&self) -> u64 {
        self.dropped + self.slots.len() as u64
    }

    /// The slots changed after `generation`, `None` when the log no longer reaches back that far.
    pub(crate) fn since(&self, generation: u64) -> Option<&[u32]> {
        let skip = generation.checked_sub(self.dropped)?;
        self.slots.get(skip as usize..)
    }

    /// Drops the log once it holds more than `max` changes. A view that is up to date stays so.
    pub(crate) fn trim(&mut self, max: usize) {
        if self.slots.len() > max {
            self.dropped = self.generation();
            self.slots.clear();
        }
    }
}

/// The slots per BVH depth, so the deepest one is known without looking at every slot.
#[derive(Default)]
pub(crate) struct DepthCounts(
    /// Slots of depth 1, 2 and so on; the last count is not zero.
    Vec<u32>,
);

impl DepthCounts {
    /// A slot's depth changed from `old` to `new` (0: none).
    pub(crate) fn replace(&mut self, old: u32, new: u32) {
        if old == new {
            return;
        }
        if new > 0 {
            if self.0.len() < new as usize {
                self.0.resize(new as usize, 0);
            }
            self.0[new as usize - 1] += 1;
        }
        if old > 0 {
            self.0[old as usize - 1] -= 1;
            while self.0.last() == Some(&0) {
                self.0.pop();
            }
        }
    }

    /// The deepest slot's depth.
    pub(crate) fn max(&self) -> u32 {
        self.0.len() as u32
    }
}

/// What a [`SlotBuffer`] uploads next.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum UploadPlan {
    Nothing,
    /// A new buffer of `capacity` slots (the old one is too small or missing), filled from the start.
    Grow {
        capacity: u32,
    },
    /// Runs of written slots.
    Ranges(Vec<Range<u32>>),
}

/// Written slots closer than this are uploaded as one run.
const MERGE_GAP: u32 = 8;
const MIN_CAPACITY: u32 = 64;

/// Plans the upload of `len` slots into a buffer of `capacity` slots (`None`: no buffer yet), given
/// the slots written since the last upload (sorted and cleared).
pub(crate) fn plan_upload(len: u32, capacity: Option<u32>, dirty: &mut Vec<u32>) -> UploadPlan {
    if len == 0 {
        dirty.clear();
        return UploadPlan::Nothing;
    }
    if capacity.is_none_or(|capacity| capacity < len) {
        dirty.clear();
        return UploadPlan::Grow {
            capacity: len.next_power_of_two().max(MIN_CAPACITY),
        };
    }
    dirty.sort_unstable();
    dirty.dedup();
    let mut ranges: Vec<Range<u32>> = Vec::new();
    for &slot in dirty.iter().filter(|&&slot| slot < len) {
        match ranges.last_mut() {
            Some(run) if slot <= run.end + MERGE_GAP => run.end = slot + 1,
            _ => ranges.push(slot..slot + 1),
        }
    }
    dirty.clear();
    if ranges.is_empty() {
        UploadPlan::Nothing
    } else {
        UploadPlan::Ranges(ranges)
    }
}

/// A [`SlotBuffer`]'s size on the GPU: the slots the CPU writes, then those compute passes do.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SlotCapacity {
    pub(crate) cpu: u32,
    pub(crate) gpu: u32,
}

impl SlotCapacity {
    /// The CPU slots a buffer of this size (`None`: no buffer yet) can take, `None` when it has to be
    /// made again anyway because its GPU range should be `gpu` slots.
    fn usable(this: Option<Self>, gpu: u32) -> Option<u32> {
        this.filter(|capacity| capacity.gpu == gpu)
            .map(|capacity| capacity.cpu)
    }
}

/// One value per slot, kept on the CPU and in a GPU buffer that only receives written slots. Behind
/// the CPU's slots the buffer can have a range only the GPU writes ([`Self::reserve_gpu_slots`]).
pub struct SlotBuffer<T> {
    label: &'static str,
    values: Vec<T>,
    dirty: Vec<u32>,
    buffer: Option<(Buffer, SlotCapacity)>,
    gpu_slots: u32,
}

impl<T: ShaderType + ShaderSize + WriteInto + Clone> SlotBuffer<T> {
    pub(crate) fn new(label: &'static str) -> Self {
        Self {
            label,
            values: Vec::new(),
            dirty: Vec::new(),
            buffer: None,
            gpu_slots: 0,
        }
    }

    /// Writes a slot. A new slot must come right after the last one.
    pub(crate) fn set(&mut self, slot: u32, value: T) {
        let index = slot as usize;
        if index == self.values.len() {
            self.values.push(value);
        } else {
            self.values[index] = value;
        }
        self.dirty.push(slot);
    }

    pub(crate) fn get(&self, slot: u32) -> &T {
        &self.values[slot as usize]
    }

    /// The slot's value, marked for upload.
    pub(crate) fn get_mut(&mut self, slot: u32) -> &mut T {
        self.dirty.push(slot);
        &mut self.values[slot as usize]
    }

    /// Writes all slots, marking only those that differ for upload.
    pub(crate) fn replace(&mut self, values: Vec<T>)
    where
        T: PartialEq,
    {
        self.truncate(values.len() as u32);
        for (slot, value) in (0..).zip(values) {
            if slot >= self.len() || *self.get(slot) != value {
                self.set(slot, value);
            }
        }
    }

    pub(crate) fn truncate(&mut self, len: u32) {
        self.values.truncate(len as usize);
    }

    pub(crate) fn len(&self) -> u32 {
        self.values.len() as u32
    }

    /// Slots the GPU gets for itself behind the CPU's, from the next upload on. A change makes the
    /// buffer again and uploads every slot. The range moves when the CPU's slots outgrow theirs; its
    /// contents do not survive that.
    pub(crate) fn reserve_gpu_slots(&mut self, slots: u32) {
        self.gpu_slots = slots;
    }

    /// The buffer's size: the GPU range starts at `cpu`.
    pub(crate) fn capacity(&self) -> Option<SlotCapacity> {
        self.buffer.as_ref().map(|(_, capacity)| *capacity)
    }

    /// Uploads the written slots; returns the bytes uploaded.
    pub(crate) fn write_buffer(&mut self, device: &RenderDevice, queue: &RenderQueue) -> u64 {
        let stride = T::SHADER_SIZE.get();
        let plan = plan_upload(
            self.len(),
            SlotCapacity::usable(self.capacity(), self.gpu_slots),
            &mut self.dirty,
        );
        let ranges = match plan {
            UploadPlan::Nothing => return 0,
            UploadPlan::Grow { capacity } => {
                let buffer = device.create_buffer(&BufferDescriptor {
                    label: Some(self.label),
                    size: (u64::from(capacity) + u64::from(self.gpu_slots)) * stride,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | bf_diag::read_usage(),
                    mapped_at_creation: false,
                });
                let capacity = SlotCapacity {
                    cpu: capacity,
                    gpu: self.gpu_slots,
                };
                self.buffer = Some((buffer, capacity));
                vec![0..self.len()]
            }
            UploadPlan::Ranges(ranges) => ranges,
        };
        let buffer = &self.buffer.as_ref().unwrap().0;
        let mut bytes = 0;
        for range in ranges {
            let mut data = StorageBuffer::new(Vec::<u8>::new());
            data.write(&self.values[range.start as usize..range.end as usize].to_vec())
                .unwrap();
            let data = data.into_inner();
            debug_assert_eq!(
                data.len() as u64,
                u64::from(range.end - range.start) * stride
            );
            queue.write_buffer(buffer, u64::from(range.start) * stride, &data);
            bytes += data.len() as u64;
        }
        bytes
    }

    #[cfg(test)]
    pub(crate) fn dirty_mut(&mut self) -> &mut Vec<u32> {
        &mut self.dirty
    }

    /// Compares a slot with what the GPU holds (diagnostics).
    pub(crate) fn bf_read_back(&self, device: &RenderDevice, queue: &RenderQueue, slot: u32) {
        let Some((buffer, _)) = &self.buffer else {
            return;
        };
        let mut data = StorageBuffer::new(Vec::<u8>::new());
        data.write(&vec![self.get(slot).clone()]).unwrap();
        bf_diag::read_back(
            device,
            queue,
            buffer,
            u64::from(slot) * T::SHADER_SIZE.get(),
            data.into_inner(),
            format!("{} {slot}", self.label),
        );
    }

    /// The GPU buffer, once something was uploaded.
    pub(crate) fn buffer(&self) -> Option<&Buffer> {
        self.buffer.as_ref().map(|(buffer, _)| buffer)
    }

    #[cfg(test)]
    pub(crate) fn values(&self) -> &[T] {
        &self.values
    }

    pub fn binding(&self) -> Option<BindingResource<'_>> {
        self.buffer
            .as_ref()
            .map(|(buffer, _)| buffer.as_entire_binding())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::entity::Entity;

    fn entity(index: u32) -> MainEntity {
        MainEntity::from(Entity::from_raw_u32(index).unwrap())
    }

    #[test]
    fn slots_are_stable_and_reused_lowest_first() {
        let mut table = SlotTable::default();
        assert_eq!(table.insert(entity(10)), 0);
        assert_eq!(table.insert(entity(11)), 1);
        assert_eq!(table.insert(entity(12)), 2);
        assert_eq!(table.insert(entity(11)), 1, "an instance keeps its slot");
        assert_eq!(table.remove(entity(10)), Some(0));
        assert_eq!(table.remove(entity(11)), Some(1));
        assert_eq!(
            (table.len(), table.live()),
            (3, 1),
            "holes stay below the last slot"
        );
        assert_eq!(table.entity(0), None);
        assert_eq!(table.insert(entity(13)), 0, "the lowest free slot first");
        assert_eq!(table.insert(entity(14)), 1);
        assert_eq!(table.insert(entity(15)), 3);
        assert_eq!(table.entity(2), Some(entity(12)));
        assert_eq!(table.remove(entity(99)), None);
    }

    #[test]
    fn freeing_the_last_slots_lowers_the_high_water_mark() {
        let mut table = SlotTable::default();
        for i in 0..4 {
            table.insert(entity(i));
        }
        table.remove(entity(1));
        table.remove(entity(2));
        assert_eq!(table.len(), 4);
        table.remove(entity(3));
        assert_eq!(table.len(), 1, "slots 1..4 were all free");
        assert_eq!(table.insert(entity(7)), 1);
        assert_eq!(table.len(), 2);
    }

    #[test]
    fn the_first_upload_grows_the_buffer_and_a_still_frame_uploads_nothing() {
        let mut dirty = vec![0, 1, 2];
        assert_eq!(
            plan_upload(3, None, &mut dirty),
            UploadPlan::Grow { capacity: 64 }
        );
        assert!(dirty.is_empty());
        assert_eq!(plan_upload(3, Some(64), &mut dirty), UploadPlan::Nothing);
    }

    #[test]
    fn written_slots_upload_as_merged_runs() {
        let mut dirty = vec![40, 3, 5, 3, 4, 100];
        assert_eq!(
            plan_upload(64, Some(64), &mut dirty),
            UploadPlan::Ranges(vec![3..6, 40..41])
        );
        assert!(dirty.is_empty(), "slot 100 is past the end and dropped");
    }

    #[test]
    fn the_buffer_is_made_again_when_its_gpu_range_changes() {
        let built = Some(SlotCapacity { cpu: 64, gpu: 128 });
        let mut dirty = vec![2];
        let plan =
            |gpu, dirty: &mut Vec<u32>| plan_upload(3, SlotCapacity::usable(built, gpu), dirty);
        assert_eq!(plan(128, &mut dirty), UploadPlan::Ranges(vec![2..3]));
        assert_eq!(plan(256, &mut dirty), UploadPlan::Grow { capacity: 64 });
        assert_eq!(
            plan(0, &mut dirty),
            UploadPlan::Grow { capacity: 64 },
            "without a range the buffer holds the CPU's slots only"
        );
    }

    #[test]
    fn the_change_log_answers_what_changed_since_a_generation() {
        let mut changes = SlotChanges::default();
        assert_eq!(changes.since(0), Some(&[][..]));
        changes.push(4);
        changes.push(2);
        assert_eq!(changes.generation(), 2);
        assert_eq!(changes.since(1), Some(&[2][..]));
        changes.trim(2);
        assert_eq!(changes.since(0), Some(&[4, 2][..]), "not over the limit");
        changes.trim(1);
        assert_eq!(changes.generation(), 2, "dropping is no change");
        assert_eq!(changes.since(2), Some(&[][..]), "up to date stays so");
        assert_eq!(changes.since(1), None, "dropped");
        changes.push(7);
        assert_eq!(changes.since(2), Some(&[7][..]));
    }

    #[test]
    fn the_deepest_slot_is_known_from_counts() {
        let mut depths = DepthCounts::default();
        assert_eq!(depths.max(), 0);
        depths.replace(0, 3);
        depths.replace(0, 7);
        depths.replace(0, 7);
        assert_eq!(depths.max(), 7);
        depths.replace(7, 0);
        assert_eq!(depths.max(), 7, "one of them is left");
        depths.replace(7, 1);
        assert_eq!(depths.max(), 3);
        depths.replace(3, 3);
        depths.replace(3, 0);
        assert_eq!(depths.max(), 1);
        depths.replace(1, 0);
        assert_eq!(depths.max(), 0);
    }

    #[test]
    fn the_buffer_doubles_when_slots_outgrow_it() {
        let mut dirty = vec![64];
        assert_eq!(
            plan_upload(65, Some(64), &mut dirty),
            UploadPlan::Grow { capacity: 128 }
        );
        assert_eq!(plan_upload(0, Some(128), &mut vec![0]), UploadPlan::Nothing);
    }
}
