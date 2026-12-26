//! Wind for assemblies: how the parts of a [`MeshletAssembly`] move. The expansion pass runs this on
//! the GPU (`expand_assemblies.wesl`); the functions here are the same rules on the CPU, for tools and
//! for the check that compares the two.
//!
//! A part follows its bone rigidly, no vertex is skinned. From the inside out:
//!
//! 1. the part flutters about its own origin ([`MeshletPartPlacement::flutter`]);
//! 2. each bone from the part's own up to the root turns about its joint, towards where the wind
//!    pushes its tip;
//! 3. the whole assembly leans: a shear that is zero at the assembly's origin and grows with the
//!    height above it.
//!
//! All three read the same waves, whose phase is the place in the world, so neighbours sway together
//! and nothing is stored per assembly.

use super::{MeshletAssembly, MeshletPartPlacement};
use bevy_ecs::{
    reflect::ReflectResource,
    resource::Resource,
    system::{Res, ResMut},
};
use bevy_math::{ops, Affine3A, Mat3A, Vec2, Vec3A};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{render_resource::ShaderType, Extract};

/// The wind all [`MeshletAssembly3d`](super::MeshletAssembly3d)s sway in. The default is no wind: the
/// parts are exactly where their placements put them.
///
/// Write it every frame with the new [`Self::time`]: the renderer keeps the last frame's for the
/// motion vectors. Nothing else is uploaded for a frame with wind.
///
/// An assembly is at rest before it is drawn far, so the switch does not show: its sway fades out
/// while its far error on screen comes near the switch, and towards [`Self::distance`].
#[derive(Resource, Clone, Copy, Debug, PartialEq, Reflect)]
#[reflect(Resource, Default, Clone, Debug, PartialEq)]
pub struct MeshletAssemblyWind {
    /// World x and z, in m/s. Above 2 m/s the assemblies do not sway further.
    pub velocity: Vec2,
    /// How much the gusts add, 0.0 for none.
    pub gust: f32,
    /// In seconds.
    pub time: f32,
    /// Of the sway, in radians per second.
    pub frequency: f32,
    /// How far an assembly leans per metre of height at 1 m/s, in metres.
    pub sway: f32,
    /// How far a bone of stiffness 0 turns at 1 m/s, in radians.
    pub branch: f32,
    /// How far a part with [`MeshletPartPlacement::flutter`] 1 turns to either side at 1 m/s, in
    /// radians.
    pub flutter: f32,
    /// From this distance to every camera on an assembly is at rest, in world units. The sway fades
    /// out over the last quarter.
    pub distance: f32,
    /// As [`Self::distance`], for the sway in a virtual shadow map: farther assemblies are drawn swaying
    /// and cast the shadow of one at rest. Give them an
    /// [`AnimatedShadowCaster`](bevy_light::AnimatedShadowCaster) with this distance, so that they are
    /// dynamic casters up to there and none beyond.
    pub shadow_distance: f32,
}

impl Default for MeshletAssemblyWind {
    fn default() -> Self {
        Self {
            velocity: Vec2::ZERO,
            gust: 0.0,
            time: 0.0,
            frequency: 1.6,
            sway: 0.01,
            branch: 0.05,
            flutter: 0.05,
            distance: f32::INFINITY,
            shadow_distance: f32::INFINITY,
        }
    }
}

/// An assembly rests until its far error is this many times the switch to its far representation, and
/// sways fully from the second number on.
const FADE_ERROR: (f32, f32) = (1.1, 1.6);
/// How much a push lowers what it moves, as a share of the push.
const SAG: f32 = 0.3;

/// `Wind` of the shader.
#[derive(ShaderType, Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct GpuWind {
    direction: Vec2,
    amplitude: f32,
    gust: f32,
    time: f32,
    frequency: f32,
    sway: f32,
    branch: f32,
    flutter: f32,
    distance: f32,
    pub(crate) shadow_distance: f32,
}

impl From<&MeshletAssemblyWind> for GpuWind {
    fn from(wind: &MeshletAssemblyWind) -> Self {
        let speed = wind.velocity.length();
        Self {
            direction: wind.velocity.normalize_or(Vec2::X),
            amplitude: if speed.is_finite() {
                speed.min(2.0)
            } else {
                0.0
            },
            gust: wind.gust,
            time: wind.time,
            frequency: wind.frequency,
            sway: wind.sway,
            branch: wind.branch,
            flutter: wind.flutter,
            // Infinity has no place in the shader's arithmetic.
            distance: wind.distance.clamp(0.0, 1e30),
            shadow_distance: wind.shadow_distance.clamp(0.0, 1e30),
        }
    }
}

impl GpuWind {
    /// The sway and gusts at `at`, and the flutter (-1 to 1): `bluefox-scenery`'s waves.
    fn waves(&self, at: Vec3A) -> (f32, f32) {
        let t = self.time * self.frequency;
        let phase = at.x * 0.37 + at.z * 0.21;
        let sway = ops::sin(t + phase) * 0.6 + ops::sin(t * 2.3 + phase * 1.7) * 0.3;
        let gust = 0.5 + 0.5 * ops::sin(self.time * 0.37 + at.x * 0.05 + at.z * 0.03);
        (
            0.4 + 0.5 * sway + self.gust * gust,
            ops::sin(t * 5.1 + phase * 3.3),
        )
    }

    fn push(&self) -> Vec3A {
        Vec3A::new(self.direction.x, -SAG, self.direction.y)
    }
}

/// Turns by the rotation vector `turn` about `pivot`.
fn turn_about(pivot: Vec3A, turn: Vec3A) -> Affine3A {
    let angle = turn.length();
    if angle < 1e-6 {
        return Affine3A::IDENTITY;
    }
    let rotation = Mat3A::from_axis_angle((turn / angle).into(), angle);
    Affine3A {
        matrix3: rotation,
        translation: pivot - rotation * pivot,
    }
}

impl MeshletAssemblyWind {
    /// How much an assembly sways, 0 to 1. `distance` is from the nearest camera to the middle of its
    /// parts. `error` is its far error on screen over the one at which it is drawn far, `None` if it
    /// has no far representation.
    pub fn strength(&self, distance: f32, error: Option<f32>) -> f32 {
        let near = fade(distance, GpuWind::from(self).distance);
        let (rest, full) = FADE_ERROR;
        near * error.map_or(1.0, |error| ease((error - rest) / (full - rest)))
    }

    /// How much of its sway the shadow of an assembly shows in a virtual shadow map, 0 to 1. `distance` is
    /// from the nearest camera to the middle of its parts or to its origin, whichever is farther.
    pub fn shadow_share(&self, distance: f32) -> f32 {
        fade(distance, GpuWind::from(self).shadow_distance)
    }

    /// Where the wind has moved a part of an assembly that sways with `strength`
    /// ([`Self::strength`]).
    pub fn world_from_part(
        &self,
        assembly: &MeshletAssembly,
        part: &MeshletPartPlacement,
        world_from_assembly: &Affine3A,
        strength: f32,
    ) -> Affine3A {
        let wind = GpuWind::from(self);
        let rest = *world_from_assembly * part.transform;
        let amplitude = wind.amplitude * strength;
        if amplitude == 0.0 {
            return rest;
        }
        let push = wind.push();
        let mut moved = rest;

        if part.flutter != 0.0 {
            let origin = rest.translation;
            let (_, flutter) = wind.waves(origin);
            let angle = wind.flutter * part.flutter * amplitude * flutter;
            moved = turn_about(origin, Vec3A::Y.cross(push) * angle) * moved;
        }

        let mut next = Some(part.bone);
        let mut below = u16::MAX;
        while let Some(index) = next.filter(|index| *index < below) {
            let Some(bone) = assembly.bones.get(usize::from(index)) else {
                break;
            };
            let joint = world_from_assembly.transform_point3a(bone.pivot.into());
            let direction = world_from_assembly
                .transform_vector3a(bone.direction.into())
                .normalize_or_zero();
            let (sway, flutter) = wind.waves(joint);
            let angle = wind.branch * bone.give() * amplitude * (sway + 0.15 * flutter);
            moved = turn_about(joint, direction.cross(push) * angle) * moved;
            below = index;
            next = bone.parent;
        }

        let root = world_from_assembly.translation;
        let lean = push * (wind.sway * amplitude * wind.waves(root).0);
        let shear = Affine3A {
            matrix3: Mat3A::from_cols(Vec3A::X, Vec3A::Y + lean, Vec3A::Z),
            translation: -lean * root.y,
        };
        shear * moved
    }
}

/// 1 near, falling to 0 over the last quarter before `end`.
fn fade(distance: f32, end: f32) -> f32 {
    ease((end - distance) / (end * 0.25).max(1e-6))
}

/// 0 to 1, flat at both ends.
fn ease(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Render world: this frame's wind and the last one's.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub(crate) struct AssemblyWinds {
    pub(crate) now: GpuWind,
    pub(crate) previous: GpuWind,
    started: bool,
}

impl AssemblyWinds {
    fn advance(&mut self, wind: &MeshletAssemblyWind) {
        let now = GpuWind::from(wind);
        self.previous = if self.started { self.now } else { now };
        self.now = now;
        self.started = true;
    }
}

pub(crate) fn extract_meshlet_assembly_wind(
    mut winds: ResMut<AssemblyWinds>,
    wind: Extract<Res<MeshletAssemblyWind>>,
) {
    winds.advance(&wind);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meshlet::MeshletAssemblyBone;
    use alloc::{vec, vec::Vec};
    use bevy_ecs::entity::Entity;
    use bevy_math::{Quat, Vec3};

    fn storm(time: f32) -> MeshletAssemblyWind {
        MeshletAssemblyWind {
            velocity: Vec2::new(1.6, -0.7),
            gust: 0.9,
            time,
            ..Default::default()
        }
    }

    fn part(bone: u16, flutter: f32, at: Vec3) -> MeshletPartPlacement {
        MeshletPartPlacement {
            template: Entity::PLACEHOLDER,
            bone,
            flutter,
            transform: Affine3A::from_rotation_translation(Quat::from_rotation_z(0.4), at),
        }
    }

    /// A trunk that does not turn, a limb to +x and a twig on it that points up.
    fn tree() -> MeshletAssembly {
        let bone = |parent, pivot, direction, stiffness| MeshletAssemblyBone {
            parent,
            pivot,
            direction,
            stiffness,
        };
        MeshletAssembly {
            bones: vec![
                bone(None, Vec3::ZERO, Vec3::Y, 1.0),
                bone(Some(0), Vec3::new(0.0, 2.0, 0.0), Vec3::X, 0.2),
                bone(Some(1), Vec3::new(1.0, 2.0, 0.0), Vec3::Y, 0.0),
            ],
            ..Default::default()
        }
    }

    fn placed() -> Affine3A {
        Affine3A::from_scale_rotation_translation(
            Vec3::splat(1.3),
            Quat::from_rotation_y(0.7),
            Vec3::new(4.0, 1.5, -9.0),
        )
    }

    #[test]
    fn without_wind_or_sway_a_part_is_exactly_where_it_was_placed() {
        let (tree, at) = (tree(), placed());
        let part = part(2, 1.0, Vec3::new(1.0, 3.0, 0.2));
        let rest = at * part.transform;
        let still = MeshletAssemblyWind {
            time: 12.3,
            ..Default::default()
        };
        assert_eq!(still.world_from_part(&tree, &part, &at, 1.0), rest);
        assert_eq!(storm(12.3).world_from_part(&tree, &part, &at, 0.0), rest);
        assert_ne!(storm(12.3).world_from_part(&tree, &part, &at, 1.0), rest);
    }

    #[test]
    fn the_root_stands_still_and_the_lean_grows_with_the_height() {
        let (tree, at) = (tree(), placed());
        let moved = |height: f32| {
            let part = part(0, 0.0, Vec3::Y * height);
            let now = storm(3.0).world_from_part(&tree, &part, &at, 1.0);
            now.translation - (at * part.transform).translation
        };
        assert!(moved(0.0).length() < 1e-6);
        let (low, high) = (moved(1.0), moved(4.0));
        assert!(low.length() > 1e-3, "{low}");
        assert!((high - low * 4.0).length() < 1e-5, "{low} {high}");
        // Downwind and a little down.
        assert!(high.x > 0.0 && high.z < 0.0 && high.y < 0.0, "{high}");
    }

    #[test]
    fn a_bone_turns_what_hangs_on_it_about_its_joint() {
        let (tree, at) = (tree(), placed());
        let wind = MeshletAssemblyWind {
            sway: 0.0,
            ..storm(3.0)
        };
        let moved = |bone, point: Vec3| {
            wind.world_from_part(&tree, &part(bone, 0.0, point), &at, 1.0)
                .translation
        };
        let rest = |point: Vec3| at.transform_point3a(point.into());
        let (limb, twig) = (Vec3::new(0.0, 2.0, 0.0), Vec3::new(1.0, 2.0, 0.0));
        assert_eq!(moved(0, twig), rest(twig), "the trunk does not turn");
        assert!((moved(1, limb) - rest(limb)).length() < 1e-5, "the joint");
        assert!((moved(1, twig) - rest(twig)).length() > 1e-3);
        // The twig's joint goes where the limb takes it, and its tip keeps its distance to it.
        assert!((moved(2, twig) - moved(1, twig)).length() < 1e-5);
        let tip = Vec3::new(1.0, 3.0, 0.0);
        let length = (moved(2, tip) - moved(2, twig)).length();
        assert!((length - 1.3).abs() < 1e-4, "{length}");
        let own = (moved(2, tip) - moved(1, tip)).length();
        assert!(own > 1e-3, "the twig turns on its own too: {own}");
    }

    #[test]
    fn a_fluttering_part_turns_about_its_origin() {
        let (tree, at) = (tree(), placed());
        let wind = MeshletAssemblyWind {
            sway: 0.0,
            branch: 0.0,
            ..storm(3.0)
        };
        let point = Vec3::new(1.0, 3.0, 0.2);
        let rest = at * part(2, 0.0, point).transform;
        let still = wind.world_from_part(&tree, &part(2, 0.0, point), &at, 1.0);
        assert_eq!(still, rest);
        let moved = wind.world_from_part(&tree, &part(2, 1.0, point), &at, 1.0);
        assert!((moved.translation - rest.translation).length() < 1e-5);
        assert!(!moved.matrix3.abs_diff_eq(rest.matrix3, 1e-3));
    }

    #[test]
    fn a_bone_that_names_itself_or_a_later_one_as_its_parent_ends_the_chain() {
        let mut tree = tree();
        tree.bones[2].parent = Some(2);
        tree.bones[1].parent = Some(9);
        let part = part(2, 0.0, Vec3::Y);
        let moved = storm(1.0).world_from_part(&tree, &part, &placed(), 1.0);
        assert!(moved.is_finite());
    }

    #[test]
    fn an_assembly_rests_before_it_is_drawn_far_and_beyond_the_distance() {
        let wind = MeshletAssemblyWind {
            distance: 80.0,
            ..storm(0.0)
        };
        assert_eq!(wind.strength(10.0, None), 1.0);
        assert_eq!(wind.strength(60.0, None), 1.0);
        assert!((wind.strength(70.0, None) - 0.5).abs() < 1e-6);
        assert_eq!(wind.strength(80.0, None), 0.0);
        assert_eq!(wind.strength(10.0, Some(1.0)), 0.0);
        assert_eq!(wind.strength(10.0, Some(1.1)), 0.0);
        assert_eq!(wind.strength(10.0, Some(1.7)), 1.0);
        let steps: Vec<f32> = (0..=10)
            .map(|i| wind.strength(10.0, Some(1.1 + 0.05 * i as f32)))
            .collect();
        assert!(steps.windows(2).all(|pair| pair[0] < pair[1]), "{steps:?}");
        let everywhere = MeshletAssemblyWind::default();
        assert_eq!(everywhere.strength(1e6, None), 1.0);
        let nowhere = MeshletAssemblyWind {
            distance: 0.0,
            ..everywhere
        };
        assert_eq!(nowhere.strength(0.0, None), 0.0);
    }

    #[test]
    fn a_shadow_has_come_to_rest_where_its_caster_becomes_static() {
        use bevy_light::virtual_shadow::animated_caster_is_dynamic;
        let wind = MeshletAssemblyWind {
            shadow_distance: 20.0,
            ..storm(0.0)
        };
        assert_eq!(wind.shadow_share(15.0), 1.0);
        assert!((wind.shadow_share(17.5) - 0.5).abs() < 1e-6);
        let share: Vec<f32> = (0..=100)
            .map(|i| wind.shadow_share(14.0 + 0.1 * i as f32))
            .collect();
        assert!(share
            .windows(2)
            .all(|pair| (0.0..0.04).contains(&(pair[0] - pair[1]))));
        for i in 0..400 {
            let distance = 0.1 * i as f32;
            for was_dynamic in [false, true] {
                if !animated_caster_is_dynamic(was_dynamic, distance, 20.0) {
                    assert_eq!(wind.shadow_share(distance), 0.0, "{distance}");
                }
            }
        }
        assert_eq!(MeshletAssemblyWind::default().shadow_share(1e6), 1.0);
        let expansion = include_str!("expand_assemblies.wesl");
        assert!(expansion.contains("return ease((end - distance) / max(end * 0.25, 1e-6));"));
        assert!(expansion.contains("fade(max(distance, to_origin), params.wind.shadow_distance)"));
    }

    #[test]
    fn the_first_frame_has_no_motion_and_the_next_one_has_the_last_frames_wind() {
        let mut winds = AssemblyWinds::default();
        winds.advance(&storm(5.0));
        assert_eq!(winds.previous, winds.now);
        winds.advance(&storm(5.1));
        assert_eq!(winds.previous, GpuWind::from(&storm(5.0)));
        assert_eq!(winds.now, GpuWind::from(&storm(5.1)));
        winds.advance(&storm(5.1));
        assert_eq!(winds.previous, winds.now, "time stands still");
    }
}
