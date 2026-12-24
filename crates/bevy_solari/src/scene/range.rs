use bevy_ecs::{
    component::Component,
    prelude::ReflectComponent,
    resource::Resource,
    system::{Query, ResMut},
};
use bevy_math::Vec3;
use bevy_reflect::{prelude::ReflectDefault, Reflect};
use bevy_render::Extract;
use bevy_transform::components::GlobalTransform;

/// How much farther an instance may be than the distance it came in at, and how much smaller it may
/// look, before it leaves the raytracing scene again.
const LEAVE_FACTOR: f32 = 1.1;

/// A camera has to move this share of [`RaytracingRange::max_distance`] before all instances are
/// looked at again, and at most [`MAX_STEP`].
const STEP_SHARE: f32 = 0.02;

/// See [`STEP_SHARE`]. In world units.
const MAX_STEP: f32 = 2.0;

/// Keeps what is far from this camera, or looks small from it, out of the raytracing scene.
///
/// While any camera has this component, an instance is traced only if at least one such camera has it
/// in range. Without one, every instance is traced.
///
/// - An instance leaves 10 % beyond the limit it came in at, so one at the edge does not come and go.
/// - A camera that moves less than 2 % of [`Self::max_distance`] (at most 2 units) changes nothing.
/// - An instance with an emissive material stays in at any distance, as it is sampled as a light.
/// - The direction the camera looks in does not matter: rays also hit what is behind it.
#[derive(Component, Clone, Copy, Debug, Reflect, PartialEq)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct RaytracingRange {
    /// The largest distance from the camera to the instance's bounding sphere, in world units.
    pub max_distance: f32,
    /// The smallest size an instance may have: the radius of its bounding sphere divided by the
    /// distance to its center. `0.0` keeps instances of every size.
    pub min_size: f32,
}

impl Default for RaytracingRange {
    fn default() -> Self {
        Self {
            max_distance: 120.0,
            min_size: 0.004,
        }
    }
}

/// A bounding sphere.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Bounds {
    pub center: Vec3,
    pub radius: f32,
}

/// A camera with a [`RaytracingRange`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Viewer {
    pub position: Vec3,
    pub range: RaytracingRange,
}

impl Viewer {
    fn has_in_range(&self, bounds: &Bounds, was_in_range: bool) -> bool {
        let slack = if was_in_range { LEAVE_FACTOR } else { 1.0 };
        let distance = self.position.distance(bounds.center);
        distance - bounds.radius <= self.range.max_distance * slack
            && bounds.radius * slack >= self.range.min_size * distance
    }

    fn step(&self) -> f32 {
        (self.range.max_distance * STEP_SHARE).min(MAX_STEP)
    }
}

/// This frame's cameras with a [`RaytracingRange`].
#[derive(Resource, Default)]
pub struct ExtractedViewers(pub Vec<Viewer>);

pub fn extract_raytracing_ranges(
    cameras: Extract<Query<(&GlobalTransform, &RaytracingRange)>>,
    mut viewers: ResMut<ExtractedViewers>,
) {
    viewers.0.clear();
    viewers
        .0
        .extend(cameras.iter().map(|(transform, range)| Viewer {
            position: transform.translation(),
            range: *range,
        }));
}

/// Decides which instances are in range, from where the cameras were when it last looked at all.
#[derive(Default)]
pub struct RangeFilter {
    viewers: Vec<Viewer>,
}

impl RangeFilter {
    /// Takes this frame's cameras. Returns whether all instances have to be looked at again, which
    /// is when a camera moved by a step, came, went or changed its limits.
    pub fn update(&mut self, viewers: &[Viewer]) -> bool {
        let settled = self.viewers.len() == viewers.len()
            && self.viewers.iter().zip(viewers).all(|(last, now)| {
                last.range == now.range && last.position.distance(now.position) < now.step()
            });
        if !settled {
            self.viewers.clear();
            self.viewers.extend_from_slice(viewers);
        }
        !settled
    }

    pub fn contains(&self, bounds: &Bounds, was_in_range: bool) -> bool {
        self.viewers.is_empty()
            || self
                .viewers
                .iter()
                .any(|viewer| viewer.has_in_range(bounds, was_in_range))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn viewer(x: f32) -> Viewer {
        Viewer {
            position: Vec3::new(x, 0.0, 0.0),
            range: RaytracingRange {
                max_distance: 100.0,
                min_size: 0.01,
            },
        }
    }

    fn at(x: f32, radius: f32) -> Bounds {
        Bounds {
            center: Vec3::new(x, 0.0, 0.0),
            radius,
        }
    }

    fn filter(x: f32) -> RangeFilter {
        let mut filter = RangeFilter::default();
        assert!(filter.update(&[viewer(x)]));
        filter
    }

    #[test]
    fn everything_is_in_range_without_a_ranged_camera() {
        assert!(RangeFilter::default().contains(&at(1e6, 0.0), false));
    }

    #[test]
    fn the_distance_counts_to_the_surface() {
        let filter = filter(0.0);
        assert!(filter.contains(&at(104.0, 5.0), false));
        assert!(!filter.contains(&at(106.0, 5.0), false));
        assert!(filter.contains(&at(500.0, 450.0), false), "a landscape");
    }

    #[test]
    fn small_instances_are_out_of_range_sooner() {
        let filter = filter(0.0);
        assert!(filter.contains(&at(9.0, 0.1), false));
        assert!(!filter.contains(&at(11.0, 0.1), false));
    }

    #[test]
    fn an_instance_leaves_later_than_it_came() {
        let filter = filter(0.0);
        for (edge, radius) in [(105.0, 5.0), (10.0, 0.1)] {
            let beyond = at(edge * 1.02, radius);
            assert!(!filter.contains(&beyond, false), "{edge}");
            assert!(filter.contains(&beyond, true), "{edge}");
            assert!(!filter.contains(&at(edge * 1.2, radius), true), "{edge}");
        }
    }

    #[test]
    fn a_camera_has_to_move_a_step() {
        let mut filter = filter(0.0);
        for x in [0.01, -0.01, 1.9, -1.9, 0.0] {
            assert!(!filter.update(&[viewer(x)]), "{x}");
        }
        assert!(filter.update(&[viewer(2.1)]));
        assert!(!filter.update(&[viewer(0.2)]), "counted from the last look");
        assert!(filter.update(&[]), "a camera went");
        assert!(!filter.update(&[]));
        let mut wider = viewer(0.0);
        filter.update(&[wider]);
        wider.range.max_distance = 101.0;
        assert!(filter.update(&[wider]), "a limit changed");
    }

    #[test]
    fn one_camera_in_range_is_enough() {
        let mut filter = RangeFilter::default();
        filter.update(&[viewer(0.0), viewer(1000.0)]);
        assert!(filter.contains(&at(1050.0, 5.0), false));
        assert!(!filter.contains(&at(500.0, 5.0), false));
    }
}
