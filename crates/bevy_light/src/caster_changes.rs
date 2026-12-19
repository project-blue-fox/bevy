//! Shadow casters that changed this frame, for [`StaggeredCascades`](crate::StaggeredCascades).
//!
//! A staggered cascade keeps its shadow map between redraws. When a shadow caster inside that map
//! changes (spawns, despawns, moves, is shown or hidden, gets another mesh or bounds, starts or stops
//! casting, or crosses an abrupt [`VisibilityRange`] boundary, by a camera move or a new range), the
//! kept map is wrong, so the cascade must be redrawn in this frame. [`collect_shadow_caster_changes`]
//! gathers the world-space boxes of such casters into [`ShadowCasterChanges`], and
//! `build_directional_light_cascades` redraws every kept cascade whose map one of them touches.
//!
//! Changes that only happen in a shader (wind, vertex animation) are not seen here.

use bevy_camera::{
    primitives::Aabb,
    visibility::{InheritedVisibility, VisibilityRange},
    Camera,
};
use bevy_ecs::{
    entity::{EntityHashMap, EntityHashSet},
    prelude::*,
};
use bevy_math::{Mat4, Vec3A};
use bevy_mesh::Mesh3d;
use bevy_transform::components::GlobalTransform;

use crate::NotShadowCaster;

/// A world-space axis-aligned box.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorldBox {
    /// The smallest corner.
    pub min: Vec3A,
    /// The largest corner.
    pub max: Vec3A,
}

impl WorldBox {
    /// The world-space box around `aabb` placed by `transform`.
    pub fn from_aabb(aabb: &Aabb, transform: &GlobalTransform) -> Self {
        let affine = transform.affine();
        let center = affine.transform_point3a(aabb.center);
        let m = affine.matrix3;
        let half = m.x_axis.abs() * aabb.half_extents.x
            + m.y_axis.abs() * aabb.half_extents.y
            + m.z_axis.abs() * aabb.half_extents.z;
        Self {
            min: center - half,
            max: center + half,
        }
    }

    /// The box's bounds in a light's space (`light_from_world`, rotation only).
    pub fn light_bounds(&self, light_from_world: &Mat4) -> (Vec3A, Vec3A) {
        let mut min = Vec3A::splat(f32::MAX);
        let mut max = Vec3A::splat(f32::MIN);
        for i in 0..8 {
            let corner = Vec3A::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            );
            let p = light_from_world.transform_point3a(corner);
            min = min.min(p);
            max = max.max(p);
        }
        (min, max)
    }
}

/// Whether a caster with light-space bounds `caster` can shade a receiver in a cascade's slice
/// of the view with light-space bounds `slice` (both from the same `light_from_world`).
///
/// The light looks along -z, so a caster shades a receiver when it lies over it in x and y and is
/// nearer the light (larger z). The slice is where the cascade is sampled: a caster whose shadow
/// falls only where another cascade is used does not matter to this one.
pub fn shades_slice(caster: (Vec3A, Vec3A), slice: (Vec3A, Vec3A)) -> bool {
    caster.0.x <= slice.1.x
        && caster.1.x >= slice.0.x
        && caster.0.y <= slice.1.y
        && caster.1.y >= slice.0.y
        && caster.1.z >= slice.0.z
}

/// Shadow casters that changed this frame, as world-space boxes (both where a moved caster was and
/// where it is now). Read by `build_directional_light_cascades` for lights with
/// [`StaggeredCascades`](crate::StaggeredCascades); cleared and refilled every frame by
/// [`collect_shadow_caster_changes`].
///
/// Other plugins whose casters change in ways this module does not see (a component they swap, a
/// mesh they edit in place) push boxes in `PostUpdate` before
/// [`SimulationLightSystems::UpdateDirectionalLightCascades`](crate::SimulationLightSystems), and
/// after [`SimulationLightSystems::CollectShadowCasterChanges`](crate::SimulationLightSystems).
#[derive(Resource, Default, Debug)]
pub struct ShadowCasterChanges {
    /// The boxes of this frame's changed casters.
    pub boxes: Vec<WorldBox>,
}

impl ShadowCasterChanges {
    /// Whether a changed caster can shade a receiver in a cascade's slice of the view, given as
    /// light-space bounds (see [`shades_slice`]).
    pub fn shade_slice(&self, light_from_world: &Mat4, slice: (Vec3A, Vec3A)) -> bool {
        self.boxes
            .iter()
            .any(|b| shades_slice(b.light_bounds(light_from_world), slice))
    }
}

/// What [`collect_shadow_caster_changes`] remembers per caster between frames.
#[derive(Default)]
pub struct CasterRecord {
    /// The caster's box while it casts; `None` while it is hidden or does not cast.
    casting: EntityHashMap<WorldBox>,
    /// The visibility range band per caster with a [`VisibilityRange`], per camera.
    bands: EntityHashMap<u32>,
}

/// The band of `distance` in `range`, 0 to 4: before the fade-in, fading in, fully visible,
/// fading out, beyond.
fn band(range: &VisibilityRange, distance: f32) -> u32 {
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

/// Whether a step change of `range`'s band, from `old` to `new`, changes the caster's shadow at
/// once. Crossing into or out of a fade band does not: a fade starts fully dithered in or ends
/// fully dithered out, and in between the dither moves with the camera's distance, which a kept
/// cascade shows with at most its interval of lag. Only an abrupt boundary (a margin of zero
/// width, so the band jumps over its fade band) switches the shadow in one frame.
fn band_step_switches(old: u32, new: u32) -> bool {
    old != new && !matches!(old, 1 | 3) && !matches!(new, 1 | 3)
}

/// The cameras whose distance decides visibility ranges (at most 8 are tracked).
fn eyes(cameras: &Query<(&Camera, &GlobalTransform)>) -> Vec<Vec3A> {
    cameras
        .iter()
        .filter(|(camera, _)| camera.is_active)
        .map(|(_, transform)| transform.translation_vec3a())
        .take(8)
        .collect()
}

/// The position a [`VisibilityRange`] measures from.
fn range_position(range: &VisibilityRange, transform: &GlobalTransform, aabb: &Aabb) -> Vec3A {
    if range.use_aabb {
        transform.affine().transform_point3a(aabb.center)
    } else {
        transform.translation_vec3a()
    }
}

/// Whether a caster with `range` is drawn at all for some camera (in its range or fading).
fn in_range(range: &VisibilityRange, position: Vec3A, eyes: &[Vec3A]) -> bool {
    eyes.is_empty()
        || eyes
            .iter()
            .any(|eye| matches!(band(range, eye.distance(position)), 1..=3))
}

/// Fills [`ShadowCasterChanges`] with the casters that changed since the last frame. Runs only
/// while some light has [`StaggeredCascades`](crate::StaggeredCascades) or a
/// [`VirtualShadowMap`](crate::VirtualShadowMap).
///
/// A caster counts while it casts: visible, without [`NotShadowCaster`], and, with a
/// [`VisibilityRange`], within or fading at that range for some camera. A change of a caster that
/// does not count before or after (a chunk spawned beyond its draw distance) changes no shadow.
///
/// A new [`VisibilityRange`] on an otherwise unchanged caster that had one before (a LOD system
/// moving its switch distances) counts like a camera move: the caster's band is compared under the
/// old and the new range, and only an abrupt step (over a margin of zero width, or past a whole
/// fade band) pushes its box. Entering or leaving a fade band does not, since a fade starts and
/// ends fully dithered out.
pub fn collect_shadow_caster_changes(
    mut changes: ResMut<ShadowCasterChanges>,
    mut record: Local<CasterRecord>,
    changed: Query<
        Entity,
        (
            With<Aabb>,
            Or<(
                Changed<GlobalTransform>,
                Changed<Aabb>,
                Changed<InheritedVisibility>,
                Changed<Mesh3d>,
                Added<VisibilityRange>,
                Added<NotShadowCaster>,
            )>,
        ),
    >,
    range_changed: Query<Entity, (With<Aabb>, Changed<VisibilityRange>)>,
    casters: Query<(
        &GlobalTransform,
        &Aabb,
        Option<&InheritedVisibility>,
        Option<&VisibilityRange>,
        Has<NotShadowCaster>,
    )>,
    mut stopped_hiding: RemovedComponents<NotShadowCaster>,
    mut removed: RemovedComponents<Aabb>,
    ranged: Query<(Entity, &GlobalTransform, &Aabb, &VisibilityRange), Without<NotShadowCaster>>,
    cameras: Query<(&Camera, &GlobalTransform)>,
) {
    changes.boxes.clear();
    let CasterRecord { casting, bands } = &mut *record;
    let eyes = eyes(&cameras);

    // Casters whose components changed (moved, shown or hidden, new mesh, shadow casting turned
    // on or off, removed); others only enter `todo` through their visibility range below.
    let mut component_changed: EntityHashSet = changed.iter().collect();
    component_changed.extend(stopped_hiding.read());
    component_changed.extend(removed.read());
    // A range that replaced another on an otherwise unchanged caster is judged by its band below,
    // as a camera move is. A caster without a band yet (it had no range or did not cast) changed.
    component_changed.extend(
        range_changed
            .iter()
            .filter(|entity| !bands.contains_key(entity)),
    );
    let mut todo = component_changed.clone();

    // Visibility ranges switch with the camera's distance, not with a component change.
    for (entity, transform, aabb, range) in &ranged {
        let position = range_position(range, transform, aabb);
        let key = eyes.iter().enumerate().fold(0u32, |key, (i, eye)| {
            key | band(range, eye.distance(position)) << (3 * i)
        });
        let Some(old) = bands.insert(entity, key) else {
            continue;
        };
        let switched =
            (0..eyes.len()).any(|i| band_step_switches((old >> (3 * i)) & 7, (key >> (3 * i)) & 7));
        if switched {
            changes.boxes.push(WorldBox::from_aabb(aabb, transform));
        }
        // Entering or leaving the range changes whether the caster counts.
        if old != key {
            todo.insert(entity);
        }
    }
    bands.retain(|entity, _| ranged.contains(*entity));

    for entity in todo {
        let now = casters.get(entity).ok().and_then(
            |(transform, aabb, visibility, range, not_caster)| {
                let casts = !not_caster
                    && visibility.is_none_or(|v| v.get())
                    && range.is_none_or(|range| {
                        in_range(range, range_position(range, transform, aabb), &eyes)
                    });
                casts.then(|| WorldBox::from_aabb(aabb, transform))
            },
        );
        let before = match now {
            Some(b) => casting.insert(entity, b),
            None => casting.remove(&entity),
        };
        if before == now {
            continue;
        }
        // A caster that starts or stops counting only through its range does so while fully
        // dithered out: no step in its shadow. Every other difference is one.
        if !component_changed.contains(&entity) && before.is_some() != now.is_some() {
            continue;
        }
        changes.boxes.extend(before);
        changes.boxes.extend(now);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::{Quat, Vec3};
    use bevy_transform::components::Transform;

    #[test]
    fn boxes_follow_rotation_and_scale() {
        let aabb = Aabb {
            center: Vec3A::new(1.0, 0.0, 0.0),
            half_extents: Vec3A::new(1.0, 2.0, 0.5),
        };
        let t = GlobalTransform::from(
            Transform::from_xyz(10.0, 0.0, 0.0)
                .with_rotation(Quat::from_rotation_z(core::f32::consts::FRAC_PI_2))
                .with_scale(Vec3::splat(2.0)),
        );
        let b = WorldBox::from_aabb(&aabb, &t);
        assert!(
            (b.min - Vec3A::new(6.0, 0.0, -1.0)).abs().max_element() < 1e-4,
            "{b:?}"
        );
        assert!(
            (b.max - Vec3A::new(14.0, 4.0, 1.0)).abs().max_element() < 1e-4,
            "{b:?}"
        );
    }

    #[test]
    fn bands_of_a_visibility_range() {
        let range = VisibilityRange {
            start_margin: 10.0..12.0,
            end_margin: 50.0..60.0,
            use_aabb: false,
        };
        let bands: Vec<u32> = [5.0, 11.0, 30.0, 55.0, 70.0]
            .iter()
            .map(|&d| band(&range, d))
            .collect();
        assert_eq!(bands, [0, 1, 2, 3, 4]);
        // Fades start and end dithered out: only an abrupt boundary switches a shadow at once.
        assert!(!band_step_switches(2, 3));
        assert!(!band_step_switches(3, 4));
        assert!(!band_step_switches(0, 1));
        assert!(band_step_switches(2, 4));
        assert!(band_step_switches(0, 2));
        assert!(!band_step_switches(2, 2));
    }

    fn range(start: core::ops::Range<f32>, end: core::ops::Range<f32>) -> VisibilityRange {
        VisibilityRange {
            start_margin: start,
            end_margin: end,
            use_aabb: true,
        }
    }

    /// A camera at the origin and one caster whose AABB center is 60 m ahead (its origin at 0, as
    /// a part of a scene whose meshes all keep the scene origin). Returns the boxes pushed when
    /// the caster's range changes from `before` to `after` with nothing else changing.
    fn boxes_for_range_change(before: VisibilityRange, after: VisibilityRange) -> usize {
        let mut world = World::new();
        world.init_resource::<ShadowCasterChanges>();
        world.spawn((Camera::default(), GlobalTransform::IDENTITY));
        let caster = world
            .spawn((
                GlobalTransform::IDENTITY,
                Aabb {
                    center: Vec3A::new(0.0, 0.0, -60.0),
                    half_extents: Vec3A::splat(1.0),
                },
                InheritedVisibility::VISIBLE,
                before,
            ))
            .id();
        let mut schedule = Schedule::default();
        schedule.add_systems(collect_shadow_caster_changes);
        for _ in 0..3 {
            schedule.run(&mut world);
        }
        assert!(world.resource::<ShadowCasterChanges>().boxes.is_empty());
        world.entity_mut(caster).insert(after);
        schedule.run(&mut world);
        let boxes = world.resource::<ShadowCasterChanges>().boxes.len();
        // The next frame is quiet again.
        schedule.run(&mut world);
        assert!(world.resource::<ShadowCasterChanges>().boxes.is_empty());
        boxes
    }

    #[test]
    fn ranges_measure_from_the_aabb_center() {
        let t = GlobalTransform::from(Transform::from_xyz(5.0, 0.0, 0.0));
        let aabb = Aabb {
            center: Vec3A::new(0.0, 0.0, -60.0),
            half_extents: Vec3A::splat(1.0),
        };
        assert_eq!(
            range_position(&range(0.0..0.0, 50.0..50.0), &t, &aabb),
            Vec3A::new(5.0, 0.0, -60.0)
        );
        let origin = VisibilityRange {
            use_aabb: false,
            ..range(0.0..0.0, 50.0..50.0)
        };
        assert_eq!(
            range_position(&origin, &t, &aabb),
            Vec3A::new(5.0, 0.0, 0.0)
        );
    }

    #[test]
    fn a_new_range_on_an_unchanged_caster_counts_like_a_camera_move() {
        let visible = range(0.0..0.0, 70.0..80.0);
        // The switch moves but the caster stays fully visible, or only starts fading out.
        assert_eq!(
            boxes_for_range_change(visible.clone(), range(0.0..0.0, 65.0..75.0)),
            0
        );
        assert_eq!(
            boxes_for_range_change(visible.clone(), range(0.0..0.0, 55.0..65.0)),
            0
        );
        // Fading out, then past the fade's end: the caster leaves while fully dithered out.
        assert_eq!(
            boxes_for_range_change(range(0.0..0.0, 55.0..65.0), range(0.0..0.0, 50.0..59.0)),
            0
        );
        // Out of range, then fading in.
        assert_eq!(
            boxes_for_range_change(range(0.0..0.0, 40.0..50.0), range(0.0..0.0, 55.0..65.0)),
            0
        );
        // An abrupt end before the caster: its shadow is gone at once.
        assert_eq!(
            boxes_for_range_change(visible.clone(), range(0.0..0.0, 50.0..50.0)),
            1
        );
        // A whole fade band jumped over: the same.
        assert_eq!(
            boxes_for_range_change(visible.clone(), range(0.0..0.0, 40.0..50.0)),
            1
        );
        // An abrupt start: the caster appears at once.
        assert_eq!(
            boxes_for_range_change(
                range(70.0..70.0, 90.0..100.0),
                range(50.0..50.0, 90.0..100.0)
            ),
            1
        );
    }

    #[test]
    fn a_first_range_on_a_caster_is_a_component_change() {
        let mut world = World::new();
        world.init_resource::<ShadowCasterChanges>();
        world.spawn((Camera::default(), GlobalTransform::IDENTITY));
        let caster = world
            .spawn((
                GlobalTransform::IDENTITY,
                Aabb {
                    center: Vec3A::new(0.0, 0.0, -60.0),
                    half_extents: Vec3A::splat(1.0),
                },
                InheritedVisibility::VISIBLE,
            ))
            .id();
        let mut schedule = Schedule::default();
        schedule.add_systems(collect_shadow_caster_changes);
        for _ in 0..3 {
            schedule.run(&mut world);
        }
        // A range that puts the casting caster out of range, even with a fade band: it vanished.
        world.entity_mut(caster).insert(range(0.0..0.0, 40.0..50.0));
        schedule.run(&mut world);
        assert_eq!(world.resource::<ShadowCasterChanges>().boxes.len(), 1);
    }
}
