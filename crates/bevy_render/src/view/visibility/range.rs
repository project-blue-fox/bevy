//! Specific distances from the camera in which entities are visible, also known
//! as *hierarchical levels of detail* or *HLOD*s.

use super::VisibilityRange;
use alloc::collections::BTreeSet;
use bevy_app::{App, Plugin};
use bevy_ecs::{
    change_detection::DetectChangesMut as _,
    entity::Entity,
    entity_disabling::Disabled,
    lifecycle::RemovedComponents,
    query::{Allow, Changed},
    resource::Resource,
    schedule::IntoScheduleConfigs as _,
    system::{Query, Res, ResMut},
};
use bevy_log::warn_once;
use bevy_math::{vec4, Vec4};
use bevy_platform::collections::HashMap;
use bevy_utils::prelude::default;
use nonmax::NonMaxU16;
use wgpu::{BufferBindingType, BufferUsages};

use crate::{
    render_resource::BufferVec,
    renderer::{RenderDevice, RenderQueue},
    sync_world::{MainEntity, MainEntityHashMap},
    Extract, ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderSystems,
};

/// We need at least 4 storage buffer bindings available to enable the
/// visibility range buffer.
///
/// Even though we only use one storage buffer, the first 3 available storage
/// buffers will go to various light-related buffers. We will grab the fourth
/// buffer slot.
pub const VISIBILITY_RANGES_STORAGE_BUFFER_COUNT: u32 = 4;

/// The size of the visibility ranges buffer in elements (not bytes) when fewer
/// than 6 storage buffers are available and we're forced to use a uniform
/// buffer instead (most notably, on WebGL 2).
const VISIBILITY_RANGE_UNIFORM_BUFFER_SIZE: usize = 64;

/// How many extractions a slot without users is held back before another range
/// may take it.
///
/// The GPU-driven path bakes a slot's index into a mesh's `MeshInputUniform`
/// when it extracts the mesh. A mesh whose range changed or went away is
/// extracted again in the same frame, after this table, so it takes its new
/// index at once. The write of its uniform is put off, however, while its
/// material isn't prepared, and the old index stays in the GPU buffer until
/// then. Such a mesh has nothing to be drawn with, and it culls as before as long
/// as the slot is untouched; the delay is a margin for it. A full table takes a
/// held slot at once, which is better than sharing slot 0.
const SLOT_REUSE_DELAY: u64 = 4;

/// A plugin that enables [`RenderVisibilityRanges`]s, which allow entities to be
/// hidden or shown based on distance to the camera.
pub struct RenderVisibilityRangePlugin;

impl Plugin for RenderVisibilityRangePlugin {
    fn build(&self, app: &mut App) {
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        render_app
            .init_gpu_resource::<RenderVisibilityRanges>()
            .add_systems(ExtractSchedule, extract_visibility_ranges)
            .add_systems(
                Render,
                write_render_visibility_ranges.in_set(RenderSystems::PrepareResourcesFlush),
            );
    }
}

/// Stores information related to [`VisibilityRange`]s in the render world.
///
/// Equal ranges share one slot of the GPU buffer. An entity keeps its slot for
/// as long as its range stays the same, and a slot is given to another range
/// only after it has lost its last user.
#[derive(Resource)]
pub struct RenderVisibilityRanges {
    /// Information corresponding to each entity.
    entities: MainEntityHashMap<RenderVisibilityEntityInfo>,

    /// Maps a range to its index within `slots`, which is also its index within
    /// the `buffer`.
    ///
    /// A slot without users stays in this map until another range takes it, so
    /// that its own range can return to it.
    range_to_index: HashMap<RangeKey, NonMaxU16>,

    /// The ranges, by buffer index.
    slots: Vec<RangeSlot>,

    /// The slots without users, the longest unused first, each with the
    /// extraction in which it lost its last user.
    unused_slots: BTreeSet<(u64, NonMaxU16)>,

    /// The number of extractions so far.
    extraction: u64,

    /// True until the table has seen every entity that has a range, as a new
    /// table has to: one is also made when the renderer recovers.
    needs_every_entity: bool,

    /// The lowest slot whose range hasn't been copied into `buffer` yet.
    first_changed_slot: Option<usize>,

    /// The GPU buffer that stores [`VisibilityRange`]s.
    ///
    /// Each [`Vec4`] contains the start margin start, start margin end, end
    /// margin start, and end margin end distances, in that order.
    ///
    /// It is a copy of `slots`, padded or cut short for a uniform binding.
    buffer: BufferVec<Vec4>,

    /// True if the buffer has been changed since the last frame and needs to be
    /// reuploaded to the GPU.
    buffer_dirty: bool,
}

/// Per-entity information related to [`VisibilityRange`]s.
struct RenderVisibilityEntityInfo {
    /// The index of the range within the GPU buffer.
    buffer_index: NonMaxU16,
    /// True if the range is abrupt: i.e. has no crossfade.
    is_abrupt: bool,
    /// False if the table had no room for the range, so that the entity reads
    /// slot 0 without being one of its users.
    owns_slot: bool,
}

/// One range of the GPU buffer.
struct RangeSlot {
    /// The range in this slot.
    key: RangeKey,
    /// How many entities have this range.
    users: u32,
    /// The extraction in which the slot last lost its last user.
    unused_since: u64,
}

/// A [`VisibilityRange`] by the bits of its distances, so that any value, NaN
/// included, equals itself.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct RangeKey {
    distances: [u32; 4],
    use_aabb: bool,
}

impl From<&VisibilityRange> for RangeKey {
    fn from(range: &VisibilityRange) -> Self {
        Self {
            distances: [
                range.start_margin.start,
                range.start_margin.end,
                range.end_margin.start,
                range.end_margin.end,
            ]
            .map(f32::to_bits),
            use_aabb: range.use_aabb,
        }
    }
}

impl RangeKey {
    /// The distances as the GPU buffer holds them.
    fn to_vec4(self) -> Vec4 {
        let [x, y, z, w] = self.distances.map(f32::from_bits);
        vec4(x, y, z, w)
    }
}

impl Default for RenderVisibilityRanges {
    fn default() -> Self {
        Self {
            entities: default(),
            range_to_index: default(),
            slots: default(),
            unused_slots: default(),
            extraction: 0,
            needs_every_entity: true,
            first_changed_slot: None,
            buffer: BufferVec::new(
                BufferUsages::STORAGE | BufferUsages::UNIFORM | BufferUsages::VERTEX,
            ),
            buffer_dirty: true,
        }
    }
}

impl RenderVisibilityRanges {
    /// Records the range an entity now has.
    fn insert(&mut self, entity: MainEntity, visibility_range: &VisibilityRange) {
        let key = RangeKey::from(visibility_range);
        if self.entities.get(&entity).is_some_and(|info| {
            info.owns_slot && self.slots[usize::from(info.buffer_index.get())].key == key
        }) {
            return;
        }

        self.remove(entity);
        let slot = self.acquire(key);
        if slot.is_none() {
            warn_once!(
                "More than {} distinct `VisibilityRange`s are in use; \
                 additional ranges will share GPU slot 0 and may be \
                 culled or crossfaded incorrectly.",
                u16::MAX
            );
        }
        self.entities.insert(
            entity,
            RenderVisibilityEntityInfo {
                buffer_index: slot.unwrap_or_default(),
                is_abrupt: visibility_range.is_abrupt(),
                owns_slot: slot.is_some(),
            },
        );
    }

    /// Forgets an entity and, if it was the last user of its slot, marks the
    /// slot as unused.
    fn remove(&mut self, entity: MainEntity) {
        let Some(info) = self.entities.remove(&entity) else {
            return;
        };
        if !info.owns_slot {
            return;
        }
        let slot = &mut self.slots[usize::from(info.buffer_index.get())];
        slot.users -= 1;
        if slot.users == 0 {
            slot.unused_since = self.extraction;
            self.unused_slots
                .insert((self.extraction, info.buffer_index));
        }
    }

    /// Adds a user to the slot of a range, giving the range a slot if it has
    /// none. Returns `None` if every slot is in use.
    fn acquire(&mut self, key: RangeKey) -> Option<NonMaxU16> {
        if let Some(&index) = self.range_to_index.get(&key) {
            let slot = &mut self.slots[usize::from(index.get())];
            if slot.users == 0 {
                self.unused_slots.remove(&(slot.unused_since, index));
            }
            slot.users += 1;
            return Some(index);
        }

        let has_rested_slot = self
            .unused_slots
            .first()
            .is_some_and(|&(since, _)| self.extraction - since >= SLOT_REUSE_DELAY);
        // `None` once the indices are used up: `u16::MAX` isn't one.
        let appended = u16::try_from(self.slots.len())
            .ok()
            .and_then(NonMaxU16::new);
        let index = match appended {
            Some(index) if !has_rested_slot => {
                self.slots.push(RangeSlot {
                    key,
                    users: 1,
                    unused_since: 0,
                });
                index
            }
            _ => {
                let (_, index) = self.unused_slots.pop_first()?;
                let slot = &mut self.slots[usize::from(index.get())];
                self.range_to_index.remove(&slot.key);
                slot.key = key;
                slot.users = 1;
                index
            }
        };
        self.range_to_index.insert(key, index);
        let changed = usize::from(index.get());
        self.first_changed_slot = Some(
            self.first_changed_slot
                .map_or(changed, |first| first.min(changed)),
        );
        Some(index)
    }

    /// Copies the slots that changed into the buffer, from the first of them on.
    fn update_buffer(&mut self) {
        let Some(first) = self.first_changed_slot.take() else {
            return;
        };
        // An upload pads or cuts the buffer for a uniform binding, so it can be
        // longer or shorter than the table.
        let start = first.min(self.buffer.len()).min(self.slots.len());
        self.buffer.truncate(start);
        for slot in &self.slots[start..] {
            self.buffer.push(slot.key.to_vec4());
        }
        self.buffer_dirty = true;
    }

    /// Gives the buffer a length that can be bound as `binding_type`.
    fn fit_buffer_to(&mut self, binding_type: BufferBindingType) {
        match binding_type {
            // If we're using a uniform buffer, we must have *exactly*
            // `VISIBILITY_RANGE_UNIFORM_BUFFER_SIZE` elements.
            BufferBindingType::Uniform => {
                self.buffer.truncate(VISIBILITY_RANGE_UNIFORM_BUFFER_SIZE);
                while self.buffer.len() < VISIBILITY_RANGE_UNIFORM_BUFFER_SIZE {
                    self.buffer.push(default());
                }
            }
            // Otherwise, if we're using a storage buffer, just ensure there's
            // something in the buffer, or else it won't get allocated.
            BufferBindingType::Storage { .. } => {
                if self.buffer.is_empty() {
                    self.buffer.push(default());
                }
            }
        }
    }

    /// Returns the index in the GPU buffer corresponding to the visible range
    /// for the given entity.
    ///
    /// If the entity has no visible range, returns `None`.
    #[inline]
    pub fn lod_index_for_entity(&self, entity: MainEntity) -> Option<NonMaxU16> {
        self.entities.get(&entity).map(|info| info.buffer_index)
    }

    /// Returns true if the entity has a visibility range and it isn't abrupt:
    /// i.e. if it has a crossfade.
    #[inline]
    pub fn entity_has_crossfading_visibility_ranges(&self, entity: MainEntity) -> bool {
        self.entities
            .get(&entity)
            .is_some_and(|info| !info.is_abrupt)
    }

    /// Returns a reference to the GPU buffer that stores visibility ranges.
    #[inline]
    pub fn buffer(&self) -> &BufferVec<Vec4> {
        &self.buffer
    }
}

/// Brings [`RenderVisibilityRanges`] up to date with the [`VisibilityRange`]
/// components that were added, changed or removed in the main world.
pub fn extract_visibility_ranges(
    mut render_visibility_ranges: ResMut<RenderVisibilityRanges>,
    // A disabled entity still has its range: it isn't removed, and it must not
    // miss a change that is made while it is disabled.
    visibility_ranges_query: Extract<Query<(Entity, &VisibilityRange), Allow<Disabled>>>,
    changed_ranges_query: Extract<
        Query<(Entity, &VisibilityRange), (Changed<VisibilityRange>, Allow<Disabled>)>,
    >,
    mut removed_visibility_ranges: Extract<RemovedComponents<VisibilityRange>>,
) {
    // Counting doesn't mark the resource as changed: most frames do nothing else.
    let table = render_visibility_ranges.bypass_change_detection();
    table.extraction += 1;
    if !table.needs_every_entity
        && changed_ranges_query.is_empty()
        && removed_visibility_ranges.is_empty()
    {
        return;
    }

    let table = &mut *render_visibility_ranges;
    // Removals first, so that the slots they leave are free to be counted.
    for entity in removed_visibility_ranges.read() {
        // A range that was taken off and put back is a change, not a removal.
        if !visibility_ranges_query.contains(entity) {
            table.remove(entity.into());
        }
    }
    if core::mem::take(&mut table.needs_every_entity) {
        for (entity, visibility_range) in visibility_ranges_query.iter() {
            table.insert(entity.into(), visibility_range);
        }
    } else {
        for (entity, visibility_range) in changed_ranges_query.iter() {
            table.insert(entity.into(), visibility_range);
        }
    }
    table.update_buffer();
}

/// Writes the [`RenderVisibilityRanges`] table to the GPU.
pub fn write_render_visibility_ranges(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut render_visibility_ranges: ResMut<RenderVisibilityRanges>,
) {
    // If there haven't been any changes, early out.
    if !render_visibility_ranges.buffer_dirty {
        return;
    }

    // Mess with the length of the buffer to meet API requirements if necessary.
    render_visibility_ranges.fit_buffer_to(
        render_device.get_supported_read_only_binding_type(VISIBILITY_RANGES_STORAGE_BUFFER_COUNT),
    );

    // Schedule the write.
    render_visibility_ranges
        .buffer
        .write_buffer(&render_device, &render_queue);
    render_visibility_ranges.buffer_dirty = false;
}

#[cfg(test)]
mod tests {
    use bevy_ecs::{schedule::Schedule, world::World};
    use bevy_platform::{collections::HashSet, time::Instant};
    use core::time::Duration;

    use super::*;
    use crate::MainWorld;

    /// A main world and a render world that runs the extraction of the ranges.
    struct Worlds {
        main: World,
        render: World,
        schedule: Schedule,
    }

    impl Worlds {
        fn new() -> Self {
            let mut render = World::new();
            render.init_resource::<MainWorld>();
            render.init_resource::<RenderVisibilityRanges>();
            let mut schedule = Schedule::default();
            schedule.add_systems(extract_visibility_ranges);
            Worlds {
                main: World::new(),
                render,
                schedule,
            }
        }

        /// One frame's extraction; returns how long the system took.
        fn extract(&mut self) -> Duration {
            core::mem::swap(
                &mut **self.render.resource_mut::<MainWorld>(),
                &mut self.main,
            );
            let start = Instant::now();
            self.schedule.run(&mut self.render);
            let duration = start.elapsed();
            core::mem::swap(
                &mut **self.render.resource_mut::<MainWorld>(),
                &mut self.main,
            );
            self.main.clear_trackers();
            duration
        }

        fn table(&self) -> &RenderVisibilityRanges {
            self.render.resource::<RenderVisibilityRanges>()
        }

        fn spawn(&mut self, n: usize) -> Entity {
            self.main.spawn(range(n)).id()
        }

        fn set(&mut self, entity: Entity, n: usize) {
            self.main.entity_mut(entity).insert(range(n));
        }

        fn unset(&mut self, entity: Entity) {
            self.main.entity_mut(entity).remove::<VisibilityRange>();
        }

        fn index(&self, entity: Entity) -> Option<u16> {
            self.table()
                .lod_index_for_entity(entity.into())
                .map(|index| index.get())
        }
    }

    /// The `n`th of a family of distinct ranges, every third of them abrupt.
    fn range(n: usize) -> VisibilityRange {
        let near = n as f32;
        if n.is_multiple_of(3) {
            return VisibilityRange::abrupt(near, near + 10.0);
        }
        VisibilityRange {
            start_margin: near..near + 1.0,
            end_margin: near + 10.0..near + 11.0,
            use_aabb: false,
        }
    }

    /// The distances the buffer holds, by index.
    fn buffered(table: &RenderVisibilityRanges) -> Vec<Vec4> {
        table
            .buffer
            .data()
            .as_chunks()
            .0
            .iter()
            .map(|&bytes: &[u8; 16]| Vec4::from_array(bytemuck::cast(bytes)))
            .collect()
    }

    /// Checks the whole table against the range each entity should have.
    fn assert_matches(table: &RenderVisibilityRanges, expected: &[(Entity, VisibilityRange)]) {
        assert_eq!(table.entities.len(), expected.len());
        let buffered = buffered(table);
        let mut users = vec![0; table.slots.len()];
        for (entity, range) in expected {
            let index = table
                .lod_index_for_entity((*entity).into())
                .expect("an entity with a range has a slot");
            let index = usize::from(index.get());
            users[index] += 1;
            assert!(table.slots[index].key == RangeKey::from(range));
            assert_eq!(buffered[index], RangeKey::from(range).to_vec4());
            assert_eq!(
                table.entity_has_crossfading_visibility_ranges((*entity).into()),
                !range.is_abrupt()
            );
        }
        for (index, slot) in table.slots.iter().enumerate() {
            assert_eq!(slot.users, users[index], "users of slot {index}");
            let index = NonMaxU16::new(index as u16).unwrap();
            assert_eq!(
                table.unused_slots.contains(&(slot.unused_since, index)),
                slot.users == 0
            );
            assert_eq!(table.range_to_index.get(&slot.key), Some(&index));
        }
        assert_eq!(table.range_to_index.len(), table.slots.len());
    }

    #[test]
    fn added_and_changed_ranges_reach_the_table() {
        let mut worlds = Worlds::new();
        let first = worlds.spawn(1);
        worlds.extract();
        let second = worlds.spawn(2);
        worlds.extract();
        assert_matches(worlds.table(), &[(first, range(1)), (second, range(2))]);

        let kept = worlds.index(second);
        worlds.set(first, 3);
        worlds.extract();
        assert_eq!(worlds.index(second), kept);
        assert_matches(worlds.table(), &[(first, range(3)), (second, range(2))]);
    }

    #[test]
    fn a_removed_or_despawned_entity_leaves_the_table() {
        let mut worlds = Worlds::new();
        let removed = worlds.spawn(1);
        let despawned = worlds.spawn(2);
        worlds.extract();

        worlds.unset(removed);
        worlds.main.despawn(despawned);
        worlds.extract();
        assert_eq!(worlds.index(removed), None);
        assert_eq!(worlds.index(despawned), None);
        assert_matches(worlds.table(), &[]);
    }

    #[test]
    fn a_range_removed_and_inserted_in_one_frame_is_not_removed() {
        let mut worlds = Worlds::new();
        let same = worlds.spawn(1);
        let other = worlds.spawn(2);
        worlds.extract();
        let kept = worlds.index(same);

        worlds.unset(same);
        worlds.set(same, 1);
        worlds.unset(other);
        worlds.set(other, 3);
        worlds.extract();
        assert_eq!(worlds.index(same), kept);
        assert_matches(worlds.table(), &[(same, range(1)), (other, range(3))]);
    }

    #[test]
    fn an_entity_index_used_again_has_only_its_own_range() {
        let mut worlds = Worlds::new();
        let old = worlds.spawn(1);
        worlds.extract();

        // The same entity index in its next generation, as the allocator hands
        // one out again.
        let new = worlds.main.despawn_no_free(old).unwrap();
        worlds.main.spawn_at(new, range(2)).unwrap();
        assert_eq!(new.index(), old.index());
        assert_ne!(new, old);
        worlds.extract();
        assert_eq!(worlds.index(old), None);
        assert_matches(worlds.table(), &[(new, range(2))]);
    }

    #[test]
    fn setting_an_equal_range_keeps_the_slot() {
        let mut worlds = Worlds::new();
        let entity = worlds.spawn(1);
        worlds.extract();
        let kept = worlds.index(entity);

        worlds.set(entity, 1);
        worlds.extract();
        assert_eq!(worlds.index(entity), kept);
        assert_matches(worlds.table(), &[(entity, range(1))]);
    }

    #[test]
    fn a_disabled_entity_keeps_its_range_up_to_date() {
        let mut worlds = Worlds::new();
        let entity = worlds.spawn(1);
        worlds.extract();

        worlds.main.entity_mut(entity).insert(Disabled);
        worlds.set(entity, 2);
        worlds.extract();
        assert_matches(worlds.table(), &[(entity, range(2))]);
    }

    #[test]
    fn a_new_table_takes_every_range() {
        let mut worlds = Worlds::new();
        let first = worlds.spawn(1);
        let second = worlds.spawn(2);
        worlds.extract();

        worlds
            .render
            .insert_resource(RenderVisibilityRanges::default());
        worlds.extract();
        assert_matches(worlds.table(), &[(first, range(1)), (second, range(2))]);
    }

    #[test]
    fn a_slot_is_shared_until_its_last_user_leaves() {
        let mut worlds = Worlds::new();
        let first = worlds.spawn(1);
        let second = worlds.spawn(1);
        worlds.extract();
        assert_eq!(worlds.index(first), worlds.index(second));

        worlds.unset(first);
        worlds.extract();
        assert!(worlds.table().unused_slots.is_empty());
        assert_matches(worlds.table(), &[(second, range(1))]);

        worlds.unset(second);
        worlds.extract();
        assert_eq!(worlds.table().unused_slots.len(), 1);
    }

    #[test]
    fn an_unused_slot_is_held_back_before_another_range_takes_it() {
        let mut worlds = Worlds::new();
        let entity = worlds.spawn(1);
        worlds.extract();
        let freed = worlds.index(entity);
        worlds.unset(entity);
        worlds.extract();

        for n in 1..SLOT_REUSE_DELAY {
            let early = worlds.spawn(10 + n as usize);
            worlds.extract();
            assert_ne!(worlds.index(early), freed);
        }
        let late = worlds.spawn(100);
        worlds.extract();
        assert_eq!(worlds.index(late), freed);
        assert_eq!(
            buffered(worlds.table())[usize::from(freed.unwrap())],
            RangeKey::from(&range(100)).to_vec4()
        );
    }

    #[test]
    fn a_held_slot_takes_its_own_range_back() {
        let mut worlds = Worlds::new();
        let entity = worlds.spawn(1);
        worlds.extract();
        let slot = worlds.index(entity);

        worlds.set(entity, 2);
        worlds.extract();
        worlds.set(entity, 1);
        worlds.extract();
        assert_eq!(worlds.index(entity), slot);
        assert_eq!(worlds.table().slots.len(), 2);
        assert_matches(worlds.table(), &[(entity, range(1))]);
    }

    #[test]
    fn ranges_that_come_and_go_never_fill_the_table() {
        let mut worlds = Worlds::new();
        let entities: Vec<Entity> = (0..4).map(|n| worlds.spawn(n)).collect();
        worlds.extract();

        for n in 4..70_004 {
            worlds.set(entities[n % entities.len()], n);
            worlds.extract();
        }
        assert!(worlds.table().slots.len() <= entities.len() + SLOT_REUSE_DELAY as usize);
        let expected: Vec<_> = (70_000..70_004)
            .map(|n| (entities[n % entities.len()], range(n)))
            .collect();
        assert_matches(worlds.table(), &expected);
    }

    #[test]
    fn an_entity_without_room_is_no_user_of_slot_zero() {
        let slots = usize::from(u16::MAX);
        let mut table = RenderVisibilityRanges::default();
        let entity = |n: usize| MainEntity::from(Entity::from_raw_u32(n as u32 + 1).unwrap());
        for n in 0..slots {
            table.insert(entity(n), &range(n));
        }
        assert_eq!(table.slots.len(), slots);

        let extra = entity(slots);
        table.insert(extra, &range(slots));
        assert_eq!(table.lod_index_for_entity(extra), Some(NonMaxU16::ZERO));
        assert_eq!(table.slots[0].users, 1);
        table.remove(extra);
        assert_eq!(table.slots[0].users, 1);
        assert!(table.unused_slots.is_empty());

        // A held slot is better than none.
        table.insert(extra, &range(slots));
        table.remove(entity(7));
        table.insert(extra, &range(slots));
        assert_eq!(table.lod_index_for_entity(extra), NonMaxU16::new(7));
        assert_eq!(table.slots[7].users, 1);
    }

    #[test]
    fn the_buffer_fits_its_binding_without_changing_the_table() {
        let mut table = RenderVisibilityRanges::default();
        let entity = |n: usize| MainEntity::from(Entity::from_raw_u32(n as u32 + 1).unwrap());
        let storage = BufferBindingType::Storage { read_only: true };
        table.fit_buffer_to(storage);
        assert_eq!(table.buffer.len(), 1);

        for count in [10, 100, 120] {
            for n in table.slots.len()..count {
                table.insert(entity(n), &range(n));
            }
            table.update_buffer();
            let all: Vec<Vec4> = (0..count)
                .map(|n| RangeKey::from(&range(n)).to_vec4())
                .collect();
            assert_eq!(buffered(&table), all);

            table.fit_buffer_to(BufferBindingType::Uniform);
            let mut bound = all;
            bound.resize(VISIBILITY_RANGE_UNIFORM_BUFFER_SIZE, Vec4::ZERO);
            assert_eq!(buffered(&table), bound);
        }
    }

    #[test]
    fn random_changes_agree_with_a_table_built_from_scratch() {
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut random = |below: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state % below as u64) as usize
        };
        let mut worlds = Worlds::new();
        // The model: the entities that exist, with the range each has, if any.
        let mut model: Vec<(Entity, Option<usize>)> = Vec::new();

        for _ in 0..3000 {
            let kept: Vec<(Entity, usize, Option<u16>)> = model
                .iter()
                .filter_map(|&(entity, n)| Some((entity, n?, worlds.index(entity))))
                .collect();
            for _ in 0..random(6) {
                let n = random(24);
                if model.len() < 4 || random(5) == 0 {
                    model.push((worlds.spawn(n), Some(n)));
                    continue;
                }
                let at = random(model.len());
                let entity = model[at].0;
                match random(4) {
                    0 => {
                        worlds.unset(entity);
                        model[at].1 = None;
                    }
                    1 => {
                        worlds.main.despawn(entity);
                        model.swap_remove(at);
                    }
                    _ => {
                        worlds.set(entity, n);
                        model[at].1 = Some(n);
                    }
                }
            }
            worlds.extract();

            let expected: Vec<(Entity, VisibilityRange)> = model
                .iter()
                .filter_map(|&(entity, n)| Some((entity, range(n?))))
                .collect();
            assert_matches(worlds.table(), &expected);

            let now: HashSet<(Entity, Option<usize>)> = model.iter().copied().collect();
            for (entity, n, index) in kept {
                if now.contains(&(entity, Some(n))) {
                    assert_eq!(worlds.index(entity), index, "a live range moved");
                }
            }
        }
    }

    #[test]
    #[ignore = "a measurement: run in a release build with `--ignored --nocapture`"]
    #[expect(clippy::print_stdout, reason = "a measurement prints its result")]
    fn measure_extraction_with_few_changes() {
        const ENTITIES: usize = 100_000;
        const CHANGES: usize = 10;
        const FRAMES: usize = 200;

        let mut worlds = Worlds::new();
        let entities: Vec<Entity> = (0..ENTITIES)
            .map(|i| worlds.main.spawn(range(i % 100)).id())
            .collect();
        worlds.extract();

        let mut total = Duration::ZERO;
        for frame in 0..FRAMES {
            for change in 0..CHANGES {
                let entity = entities[(frame * CHANGES + change) * 97 % ENTITIES];
                worlds
                    .main
                    .entity_mut(entity)
                    .insert(range((frame + change) % 100));
            }
            total += worlds.extract();
        }
        println!(
            "{ENTITIES} ranged entities, {CHANGES} changes per frame: {:.4} ms per extraction",
            total.as_secs_f64() * 1000.0 / FRAMES as f64
        );
    }
}
