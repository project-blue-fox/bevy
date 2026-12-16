//! Shadow casters that changed this frame, for [`StaggeredCascades`](crate::StaggeredCascades).
//!
//! A staggered cascade keeps its shadow map between redraws. When a shadow caster inside that map
//! changes (spawns, despawns, moves, is shown or hidden, gets another mesh or bounds, starts or stops
//! casting, or crosses a [`VisibilityRange`] boundary), the kept map is wrong, so the cascade must be
//! redrawn in this frame. [`collect_shadow_caster_changes`] gathers the world-space boxes of such
//! casters into [`ShadowCasterChanges`], and `build_directional_light_cascades` redraws every kept
//! cascade whose map one of them touches.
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

    /// Whether this box can cast a shadow into the map of a cascade with `clip_from_world`.
    ///
    /// Cascades use a reversed-depth orthographic projection: clip depth is 1 at the plane nearest
    /// the light and 0 at the far plane, and casters between the light and the near plane are
    /// clamped onto it. So the box matters when it overlaps the map in x and y and is not
    /// entirely beyond the far plane.
    pub fn touches_cascade(&self, clip_from_world: &Mat4) -> bool {
        let mut min = Vec3A::splat(f32::MAX);
        let mut max = Vec3A::splat(f32::MIN);
        for i in 0..8 {
            let corner = Vec3A::new(
                if i & 1 == 0 { self.min.x } else { self.max.x },
                if i & 2 == 0 { self.min.y } else { self.max.y },
                if i & 4 == 0 { self.min.z } else { self.max.z },
            );
            let clip = clip_from_world.transform_point3a(corner);
            min = min.min(clip);
            max = max.max(clip);
        }
        min.x <= 1.0 && max.x >= -1.0 && min.y <= 1.0 && max.y >= -1.0 && max.z >= 0.0
    }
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
    /// Whether a changed caster touches the map of a cascade with `clip_from_world`.
    pub fn touch(&self, clip_from_world: &Mat4) -> bool {
        self.boxes
            .iter()
            .any(|b| b.touches_cascade(clip_from_world))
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

/// Fills [`ShadowCasterChanges`] with the casters that changed since the last frame. Runs only
/// while some light has [`StaggeredCascades`](crate::StaggeredCascades).
pub fn collect_shadow_caster_changes(
    mut changes: ResMut<ShadowCasterChanges>,
    mut record: Local<CasterRecord>,
    changed: Query<
        (
            Entity,
            &GlobalTransform,
            &Aabb,
            Option<&InheritedVisibility>,
            Has<NotShadowCaster>,
        ),
        Or<(
            Changed<GlobalTransform>,
            Changed<Aabb>,
            Changed<InheritedVisibility>,
            Changed<Mesh3d>,
            Added<NotShadowCaster>,
        )>,
    >,
    casters: Query<(
        &GlobalTransform,
        &Aabb,
        Option<&InheritedVisibility>,
        Has<NotShadowCaster>,
    )>,
    mut stopped_hiding: RemovedComponents<NotShadowCaster>,
    mut removed: RemovedComponents<Aabb>,
    ranged: Query<(Entity, &GlobalTransform, &Aabb, &VisibilityRange), Without<NotShadowCaster>>,
    cameras: Query<(&Camera, &GlobalTransform)>,
) {
    changes.boxes.clear();
    let CasterRecord { casting, bands } = &mut *record;

    let mut seen = EntityHashSet::default();
    let mut update = |changes: &mut ShadowCasterChanges, entity: Entity, now: Option<WorldBox>| {
        let before = match now {
            Some(b) => casting.insert(entity, b),
            None => casting.remove(&entity),
        };
        if before != now {
            changes.boxes.extend(before);
            changes.boxes.extend(now);
        }
    };
    let casting_box = |transform: &GlobalTransform,
                       aabb: &Aabb,
                       visibility: Option<&InheritedVisibility>,
                       not_caster: bool| {
        (!not_caster && visibility.is_none_or(|v| v.get()))
            .then(|| WorldBox::from_aabb(aabb, transform))
    };

    for (entity, transform, aabb, visibility, not_caster) in &changed {
        seen.insert(entity);
        update(
            &mut changes,
            entity,
            casting_box(transform, aabb, visibility, not_caster),
        );
    }
    for entity in stopped_hiding.read().chain(removed.read()) {
        if !seen.insert(entity) {
            continue;
        }
        let now = casters
            .get(entity)
            .ok()
            .and_then(|(t, a, v, n)| casting_box(t, a, v, n));
        update(&mut changes, entity, now);
    }

    // Visibility ranges (LOD levels, distance fades) switch with the camera's distance, not with a
    // component change: a caster whose band changed for some camera changed its shadow.
    let eyes: Vec<Vec3A> = cameras
        .iter()
        .filter(|(camera, _)| camera.is_active)
        .map(|(_, transform)| transform.translation_vec3a())
        .take(8)
        .collect();
    if eyes.is_empty() {
        return;
    }
    for (entity, transform, aabb, range) in &ranged {
        let position = if range.use_aabb {
            transform.affine().transform_point3a(aabb.center)
        } else {
            transform.translation_vec3a()
        };
        let key = eyes.iter().enumerate().fold(0u32, |key, (i, eye)| {
            key | band(range, eye.distance(position)) << (3 * i)
        });
        if bands.insert(entity, key).is_some_and(|old| old != key) {
            changes.boxes.push(WorldBox::from_aabb(aabb, transform));
        }
    }
    bands.retain(|entity, _| ranged.contains(*entity));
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
    }
}
