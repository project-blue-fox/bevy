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
//! and nothing is stored per assembly. The flutter alone starts elsewhere for every part and bone
//! ([`flutter_start`]): the leaves of a crown do not move as one.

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
    /// World x and z, in m/s. The bend grows to 2 m/s and saturates towards 3 m/s.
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
        }
    }
}

/// An assembly rests until its far error is this many times the switch to its far representation, and
/// sways fully from the second number on.
const FADE_ERROR: (f32, f32) = (1.1, 1.6);
/// How much a push lowers what it moves, as a share of the push.
const SAG: f32 = 0.3;
/// Wind speed (m/s) up to which the bend grows linearly, and the extra bend a gale adds: the bend
/// saturates at `WIND_KNEE + WIND_GALE` = 3 m/s.
const WIND_KNEE: f32 = 2.0;
const WIND_GALE: f32 = 1.0;

/// How far the wind pushes at `speed` m/s: the speed itself up to [`WIND_KNEE`], saturating towards
/// `WIND_KNEE + WIND_GALE` above it. Mirrors `wind_bend` in `wind_common.wesl`.
fn wind_bend(speed: f32) -> f32 {
    speed.min(WIND_KNEE) + WIND_GALE * ops::tanh((speed - WIND_KNEE).max(0.0) / WIND_GALE)
}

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
}

impl From<&MeshletAssemblyWind> for GpuWind {
    fn from(wind: &MeshletAssemblyWind) -> Self {
        let speed = wind.velocity.length();
        Self {
            direction: wind.velocity.normalize_or(Vec2::X),
            amplitude: if speed.is_finite() {
                wind_bend(speed)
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
        }
    }
}

impl GpuWind {
    /// The sway and gusts at `at`, and the flutter (-1 to 1) of what starts at `start` radians:
    /// `bluefox-scenery`'s waves.
    fn waves(&self, at: Vec3A, start: f32) -> (f32, f32) {
        let t = self.time * self.frequency;
        let phase = at.x * 0.37 + at.z * 0.21;
        let sway = ops::sin(t + phase) * 0.6 + ops::sin(t * 2.3 + phase * 1.7) * 0.3;
        let gust = 0.5 + 0.5 * ops::sin(self.time * 0.37 + at.x * 0.05 + at.z * 0.03);
        (
            0.4 + 0.5 * sway + self.gust * gust,
            ops::sin(t * 5.1 + phase * 3.3 + start),
        )
    }

    fn push(&self) -> Vec3A {
        Vec3A::new(self.direction.x, -SAG, self.direction.y)
    }
}

/// Where in its wave, in radians, the flutter of a part or bone starts: a hash of the bits of its
/// origin or joint in the assembly's space, which the shader has bit for bit too.
fn flutter_start(at: Vec3A) -> f32 {
    let mut hash = 0u32;
    for word in at.to_array().map(f32::to_bits) {
        hash = (hash ^ word).wrapping_mul(0x9e37_79b1);
        hash ^= hash >> 15;
    }
    hash = hash.wrapping_mul(0x85eb_ca6b);
    // The upper 24 bits: a whole number an `f32` holds exactly.
    (hash >> 8) as f32 * (core::f32::consts::TAU / 16_777_216.0)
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
        let end = GpuWind::from(self).distance;
        let near = ease((end - distance) / (end * 0.25).max(1e-6));
        let (rest, full) = FADE_ERROR;
        near * error.map_or(1.0, |error| ease((error - rest) / (full - rest)))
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
            let (_, flutter) = wind.waves(origin, flutter_start(part.transform.translation));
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
            let (sway, flutter) = wind.waves(joint, flutter_start(bone.pivot.into()));
            let angle = wind.branch * bone.give() * amplitude * (sway + 0.15 * flutter);
            moved = turn_about(joint, direction.cross(push) * angle) * moved;
            below = index;
            next = bone.parent;
        }

        let root = world_from_assembly.translation;
        let lean = push * (wind.sway * amplitude * wind.waves(root, 0.0).0);
        let shear = Affine3A {
            matrix3: Mat3A::from_cols(Vec3A::X, Vec3A::Y + lean, Vec3A::Z),
            translation: -lean * root.y,
        };
        shear * moved
    }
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
    use bevy_math::{Quat, Vec3, Vec3Swizzles};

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
    fn the_parts_of_a_tree_do_not_flutter_in_step() {
        let (tree, at) = (tree(), placed());
        let wind = MeshletAssemblyWind {
            sway: 0.0,
            branch: 0.0,
            ..storm(3.0)
        };
        // Leaves of one crown, some of them right above each other.
        let turns: Vec<f32> = (0..64)
            .map(|i| {
                let point = Vec3::new((i % 4) as f32, 3.0 + (i / 16) as f32, (i / 4 % 4) as f32);
                let rest = at * part(2, 0.0, point).transform;
                let moved = wind.world_from_part(&tree, &part(2, 1.0, point), &at, 1.0);
                // Of all of them about one axis: its sign says to which side.
                let (axis, angle) =
                    Quat::from_mat3a(&(moved.matrix3 * rest.matrix3.inverse())).to_axis_angle();
                angle
                    * axis
                        .dot(Vec3::Y.cross(wind.velocity.extend(0.0).xzy()))
                        .signum()
            })
            .collect();
        let most = turns.iter().fold(0.0f32, |most, turn| most.max(turn.abs()));
        let above = (0..16).filter(|i| (turns[*i] - turns[i + 16]).abs() > 0.2 * most);
        assert!(above.count() > 8, "leaves above each other: {turns:?}");
        let to_one_side = turns.iter().filter(|turn| **turn > 0.0).count();
        assert!((20..=44).contains(&to_one_side), "{turns:?}");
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

    #[test]
    fn a_gale_bends_more_than_a_breeze_and_the_bend_has_a_limit() {
        assert_eq!(wind_bend(0.0), 0.0);
        assert_eq!(wind_bend(1.75), 1.75, "the breeze is unchanged");
        assert_eq!(wind_bend(WIND_KNEE), WIND_KNEE);
        let storm = wind_bend(1.75);
        let gale = wind_bend(7.65);
        assert!(gale > 1.5 * storm, "breeze {storm} m/s, gale {gale} m/s");
        assert!(gale < WIND_KNEE + WIND_GALE, "a limit: {gale}");
        assert_eq!(wind_bend(1000.0), WIND_KNEE + WIND_GALE);
        assert!(
            wind_bend(3.0) > wind_bend(2.5) && wind_bend(2.5) > wind_bend(2.0),
            "still rising"
        );
        let wind = MeshletAssemblyWind {
            velocity: Vec2::new(3.0 * 1.5, -3.0 * 2.0),
            ..Default::default()
        };
        assert_eq!(wind.velocity.length(), 7.5);
        assert!((GpuWind::from(&wind).amplitude - wind_bend(7.5)).abs() < 1e-6);
        let endless = MeshletAssemblyWind {
            velocity: Vec2::splat(f32::INFINITY),
            ..Default::default()
        };
        assert_eq!(GpuWind::from(&endless).amplitude, 0.0);
    }
}
