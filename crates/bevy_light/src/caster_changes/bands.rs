//! The [`VisibilityRange`] band of every ranged shadow caster, kept without computing all of them in every
//! frame.
//!
//! A band depends on the distance between a caster and an eye, and that distance changes by no more than the
//! eye travels. So a caster at rest keeps its band until an eye has travelled the gap between the caster's
//! distance and the nearest edge of its margins. [`Bands`] adds up the travel and hands a caster out again
//! once its gap can be used up: a still camera costs nothing, a moving one the casters near an edge.

#[cfg(test)]
extern crate std;

use alloc::vec::Vec;
use core::iter;

use bevy_camera::visibility::VisibilityRange;
use bevy_ecs::entity::{Entity, EntityHashMap};
use bevy_math::Vec3A;

/// The band of `distance` in `range`, 0 to 4: before the fade-in, fading in, fully visible,
/// fading out, beyond.
pub(super) fn band(range: &VisibilityRange, distance: f32) -> u32 {
    if distance < range.start_margin.start {
        0
    } else if distance < range.start_margin.end {
        1
    } else if distance < range.end_margin.start {
        2
    } else if distance < range.end_margin.end {
        3
    } else {
        4
    }
}

/// How far an eye may travel before the band of `distance` can be another one: the gap to the nearest edge of
/// the margins, less what rounding can hide in the distances and in the travel.
fn slack(range: &VisibilityRange, distance: f32) -> f64 {
    /// Several times the rounding error of a distance and of the summed travel, relative to them.
    const ROUNDING: f64 = 2e-6;
    let gap = [&range.start_margin, &range.end_margin]
        .into_iter()
        .flat_map(|margin| [margin.start, margin.end])
        // `min` passes over an edge that is not a number: no distance ever crosses it.
        .fold(f32::INFINITY, |gap, edge| gap.min((distance - edge).abs()));
    let gap = f64::from(gap);
    (gap - ROUNDING * (gap + f64::from(distance))).max(0.0)
}

struct Known {
    /// The band per eye, three bits each.
    key: u32,
    /// The travel at which the caster is looked at again; its entry in the queue holds the same number. Other
    /// entries of the caster are void.
    deadline: f64,
}

/// The casters [`Bands::advance`] asks to look at.
pub(super) enum Look {
    /// Every ranged caster, after [`Bands::start_over`].
    All,
    /// These; some may have despawned since.
    Due(Vec<Entity>),
}

#[cfg(test)]
std::thread_local! {
    /// How often [`Bands::look`] ran on this thread.
    pub(super) static LOOKS: core::cell::Cell<usize> = const { core::cell::Cell::new(0) };
}

/// The bands of the ranged casters as of the last look, and when to look again.
#[derive(Default)]
pub(super) struct Bands {
    known: EntityHashMap<Known>,
    eyes: Vec<Vec3A>,
    /// The sum over the frames of the longest way an eye went, in world units.
    travel: f64,
    queue: Queue,
}

impl Bands {
    pub(super) fn knows(&self, entity: Entity) -> bool {
        self.known.contains_key(&entity)
    }

    pub(super) fn len(&self) -> usize {
        self.known.len()
    }

    /// The eyes are at `eyes` now: which casters may have another band.
    pub(super) fn advance(&mut self, eyes: Vec<Vec3A>) -> Look {
        // Another camera in an eye's place is an eye that went from the one to the other.
        let step = iter::zip(&eyes, &self.eyes)
            .map(|(now, before)| now.distance(*before))
            // Not `max`, which would pass over a step that is not a number.
            .fold(
                0.0,
                |longest: f32, step| {
                    if step <= longest {
                        longest
                    } else {
                        step
                    }
                },
            );
        let known_eyes = eyes.len() == self.eyes.len();
        self.eyes = eyes;
        if !known_eyes || !step.is_finite() {
            return Look::All;
        }
        if step == 0.0 {
            return Look::Due(Vec::new());
        }
        self.travel += f64::from(step);
        let mut due = Vec::new();
        self.queue.take_due(self.travel, &mut due);
        // Going through all of them in order is cheaper than finding many of them one by one.
        if due.len() > self.known.len() / 4 {
            return Look::All;
        }
        due.retain(|&(entity, deadline)| match self.known.get_mut(&entity) {
            Some(known) if known.deadline == deadline => {
                known.deadline = f64::INFINITY;
                true
            }
            _ => false,
        });
        Look::Due(due.into_iter().map(|(entity, _)| entity).collect())
    }

    /// Forgets when to look at the casters, before a look at every one of them.
    pub(super) fn start_over(&mut self) {
        self.queue.clear();
        for known in self.known.values_mut() {
            known.deadline = f64::INFINITY;
        }
    }

    /// Forgets the casters `ranged` is false for.
    pub(super) fn retain(&mut self, ranged: impl Fn(Entity) -> bool) {
        self.known.retain(|&entity, _| ranged(entity));
    }

    /// Computes the caster's band for every eye and returns the bands it had at the last look and has now, one
    /// per eye in three bits each. `None` when the caster was not known.
    pub(super) fn look(
        &mut self,
        entity: Entity,
        range: &VisibilityRange,
        position: Vec3A,
    ) -> Option<(u32, u32)> {
        #[cfg(test)]
        LOOKS.with(|looks| looks.set(looks.get() + 1));
        let mut key = 0;
        let mut nearest = f64::INFINITY;
        for (i, eye) in self.eyes.iter().enumerate() {
            let distance = eye.distance(position);
            key |= band(range, distance) << (3 * i);
            nearest = nearest.min(slack(range, distance));
        }
        let deadline = self.queue.within_reach(self.travel + nearest);
        let mut old = None;
        let known = self
            .known
            .entry(entity)
            .and_modify(|known| {
                old = Some((known.key, key));
                known.key = key;
            })
            .or_insert(Known {
                key,
                deadline: f64::INFINITY,
            });
        // An earlier entry in the queue serves as well. A caster that moves in every frame would otherwise add
        // one each time, and only travel takes them out.
        if deadline < known.deadline {
            known.deadline = deadline;
            self.queue.push(entity, deadline);
        }
        if self.queue.len > 2 * self.known.len() + 1024 {
            self.queue.clear();
            for (&entity, known) in &self.known {
                if known.deadline.is_finite() {
                    self.queue.push(entity, known.deadline);
                }
            }
        }
        old
    }

    pub(super) fn forget(&mut self, entity: Entity) {
        self.known.remove(&entity);
    }
}

/// Casters by the travel at which they are due: a ring of buckets, each for [`BUCKET`] of travel.
struct Queue {
    buckets: Vec<Vec<(Entity, f64)>>,
    /// The bucket the travel is in, counted from travel 0.
    reached: u64,
    /// The number of entries in all buckets.
    len: usize,
}

/// In world units. The bucket the travel is in is searched in every frame in which an eye moves; the smaller
/// the buckets, the fewer entries it has.
const BUCKET: f64 = 0.25;

/// A caster whose deadline is further away than the ring reaches is looked at early, once per 1024 world units
/// of travel.
const BUCKETS: u64 = 4096;

impl Default for Queue {
    fn default() -> Self {
        Self {
            buckets: iter::repeat_with(Vec::new).take(BUCKETS as usize).collect(),
            reached: 0,
            len: 0,
        }
    }
}

impl Queue {
    /// `deadline`, or an earlier one the ring has a bucket for.
    fn within_reach(&self, deadline: f64) -> f64 {
        deadline.min((self.reached + BUCKETS - 1) as f64 * BUCKET)
    }

    /// `deadline` is not before the travel reached and comes from [`Queue::within_reach`].
    fn push(&mut self, entity: Entity, deadline: f64) {
        let bucket = (deadline / BUCKET) as u64;
        self.buckets[(bucket % BUCKETS) as usize].push((entity, deadline));
        self.len += 1;
    }

    /// Moves the entries with a deadline before `travel` to `due`.
    fn take_due(&mut self, travel: f64, due: &mut Vec<(Entity, f64)>) {
        let target = (travel / BUCKET) as u64;
        // All buckets when the travel went round the ring.
        for bucket in self.reached..target.min(self.reached + BUCKETS) {
            due.append(&mut self.buckets[(bucket % BUCKETS) as usize]);
        }
        self.reached = target;
        due.extend(
            self.buckets[(target % BUCKETS) as usize]
                .extract_if(.., |(_, deadline)| *deadline < travel),
        );
        self.len -= due.len();
    }

    fn clear(&mut self) {
        for bucket in &mut self.buckets {
            bucket.clear();
        }
        self.len = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entity(index: u32) -> Entity {
        Entity::from_raw_u32(index).unwrap()
    }

    fn range() -> VisibilityRange {
        VisibilityRange {
            start_margin: 10.0..12.0,
            end_margin: 50.0..50.0,
            use_aabb: false,
        }
    }

    fn eye(x: f32) -> Vec<Vec3A> {
        alloc::vec![Vec3A::new(x, 0.0, 0.0)]
    }

    fn due(look: Look) -> usize {
        match look {
            Look::All => panic!("a look at every caster"),
            Look::Due(due) => due.len(),
        }
    }

    /// Bands with an eye at the origin and casters at x = 30, 31 .. 49.
    fn row() -> Bands {
        let mut bands = Bands::default();
        assert!(matches!(bands.advance(eye(0.0)), Look::All));
        for i in 0..20 {
            let at = Vec3A::new(30.0 + i as f32, 0.0, 0.0);
            assert_eq!(bands.look(entity(i), &range(), at), None);
        }
        bands
    }

    #[test]
    fn a_caster_is_due_when_an_eye_can_have_reached_an_edge() {
        let mut bands = row();
        for _ in 0..10 {
            assert_eq!(due(bands.advance(eye(0.0))), 0, "a still eye");
        }
        // The nearest edge is 1 away, from the last caster at 49 to its end at 50.
        assert_eq!(due(bands.advance(eye(0.75))), 0);
        assert_eq!(due(bands.advance(eye(-0.25))), 1, "travel, not distance");
        // The caster at 49 is not queued until it is looked at.
        assert_eq!(due(bands.advance(eye(-0.25))), 0);
        let last = bands.look(entity(19), &range(), Vec3A::new(49.0, 0.0, 0.0));
        assert_eq!(last, Some((2, 2)));
    }

    #[test]
    fn a_jump_or_another_number_of_eyes_asks_for_every_caster() {
        let mut bands = row();
        assert!(matches!(bands.advance(eye(1e6)), Look::All));
        assert!(matches!(bands.advance(Vec::new()), Look::All));
        assert!(matches!(bands.advance(eye(f32::NAN)), Look::All));
        assert!(matches!(bands.advance(eye(f32::NAN)), Look::All));
        assert!(matches!(bands.advance(eye(0.0)), Look::All));
        assert_eq!(due(bands.advance(eye(0.0))), 0);
    }

    #[test]
    fn casters_that_move_under_a_still_eye_do_not_fill_the_queue() {
        let mut bands = row();
        for frame in 0..100_000 {
            let at = Vec3A::new(20.0 + (frame % 29) as f32, 0.0, 0.0);
            bands.look(entity(0), &range(), at);
            // One comes and goes.
            let guest = entity(100 + frame);
            bands.look(guest, &range(), at);
            bands.forget(guest);
        }
        assert_eq!(bands.known.len(), 20);
        assert!(bands.queue.len <= 2 * 20 + 1024, "{}", bands.queue.len);
        let entries: usize = bands.queue.buckets.iter().map(Vec::len).sum();
        assert_eq!(entries, bands.queue.len);
    }

    #[test]
    fn an_end_that_is_never_reached_does_not_break_the_queue() {
        let mut bands = Bands::default();
        bands.advance(eye(0.0));
        for (i, end) in [f32::MAX, f32::INFINITY, f32::NAN].into_iter().enumerate() {
            let range = VisibilityRange {
                start_margin: 0.0..0.0,
                end_margin: end..end,
                use_aabb: false,
            };
            bands.look(entity(i as u32), &range, Vec3A::new(5000.0, 0.0, 0.0));
        }
        assert_eq!(due(bands.advance(eye(1000.0))), 0);
    }
}
