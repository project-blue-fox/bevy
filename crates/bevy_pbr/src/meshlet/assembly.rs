//! Assemblies: many meshlet instances drawn from one entity (Nanite's assemblies), for foliage made of
//! repeated parts. See [`MeshletAssembly`].

use crate::PreviousGlobalTransform;
use alloc::vec::Vec;
use bevy_camera::visibility::Visibility;
use bevy_ecs::{component::Component, entity::Entity, reflect::ReflectComponent};
use bevy_math::{Affine3A, Vec3};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_transform::components::Transform;

/// Marks an entity with a [`MeshletMesh3d`](super::MeshletMesh3d) and a
/// [`MeshMaterial3d`](crate::MeshMaterial3d) as a template: it is never drawn itself, the parts of a
/// [`MeshletAssembly`] draw its mesh with its material.
///
/// Its transform does not matter. It must stay visible to some camera, though ([`Visibility`], also its
/// parents', and its render layers): Bevy only prepares the materials of visible entities. A template
/// no camera would see counts as not loaded.
///
/// The marker is read when the template's mesh, visibility or transform changes or the marker is
/// added, so spawn it together with the mesh.
#[derive(Component, Clone, Copy, Debug, Default, Reflect)]
#[reflect(Component, Default, Clone, Debug)]
pub struct MeshletInstanceTemplate;

/// The prototype of an assembly (one tree model): which parts it is made of. Sits on an entity of its
/// own, which draws nothing; every [`MeshletAssembly3d`] that names it draws all its parts at its own
/// transform.
///
/// The parts become meshlet instances on the GPU, every frame, in a compute pass: an assembly costs
/// the CPU one instance, however many parts it has. A part is an ordinary meshlet instance from then
/// on (culling, level of detail, shadows, materials, motion vectors).
///
/// An assembly is drawn near ([`Self::placements`]) or far ([`Self::far`]), decided per
/// [`MeshletAssembly3d`] and frame, one decision for all views: far where [`Self::far_error`],
/// projected into the camera, is below [`MeshletLodError::pixels`](super::MeshletLodError). When the
/// parts of all near assemblies do not fit
/// [`MeshletGpuInstanceBudget`](super::MeshletGpuInstanceBudget), those that are smallest on screen
/// are drawn far as well.
///
/// A representation counts as loaded once all its templates' meshes and materials are; until then the
/// other one is drawn, or nothing while neither is.
///
/// Changing this component rebuilds the prototype and invalidates the shadows of all its assemblies.
#[derive(Component, Clone, Debug, Default, Reflect)]
#[reflect(Component, Default, Clone, Debug)]
pub struct MeshletAssembly {
    /// The near representation.
    pub placements: Vec<MeshletPartPlacement>,
    /// The far representation: templates (one per material) drawn at the assembly's own transform.
    /// Empty: always near.
    pub far: Vec<Entity>,
    /// The joints [`MeshletAssemblyWind`](super::MeshletAssemblyWind) turns the parts about. May be
    /// empty: the assembly then only leans as a whole.
    pub bones: Vec<MeshletAssemblyBone>,
    /// How far the far representation's surface is from the parts', in metres at scale 1.
    pub far_error: f32,
}

/// One part of a [`MeshletAssembly`].
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
#[reflect(Clone, Debug, PartialEq)]
pub struct MeshletPartPlacement {
    /// The [`MeshletInstanceTemplate`] entity whose mesh and material the part uses.
    pub template: Entity,
    /// The part's bone, an index into [`MeshletAssembly::bones`]: the part follows it rigidly. An
    /// index past the end is no bone.
    pub bone: u16,
    /// How much the part flutters in the wind about its own origin, on top of what its bone does: 0.0
    /// not at all, 1.0 as leaves.
    pub flutter: f32,
    /// Where the part is in the assembly, at rest.
    pub transform: Affine3A,
}

/// A joint of a [`MeshletAssembly`] that the wind turns (`assembly_wind.rs`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Reflect)]
#[reflect(Default, Clone, Debug, PartialEq)]
pub struct MeshletAssemblyBone {
    /// The bone this one is attached to, an index into [`MeshletAssembly::bones`] below its own.
    /// `None` for a root.
    pub parent: Option<u16>,
    /// The joint, in the assembly's space.
    pub pivot: Vec3,
    /// Where the bone points from its joint, in the assembly's space, of any length: the wind pushes
    /// the tip. A bone without a direction does not turn.
    pub direction: Vec3,
    /// How much the bone resists the wind: 0.0 gives way freely, 1.0 and above does not turn.
    pub stiffness: f32,
}

impl MeshletAssemblyBone {
    /// The share of [`MeshletAssemblyWind::branch`](super::MeshletAssemblyWind::branch) the bone
    /// turns by.
    pub(crate) fn give(&self) -> f32 {
        1.0 - self.stiffness.clamp(0.0, 1.0)
    }
}

/// Draws a [`MeshletAssembly`] at this entity's transform.
///
/// The entity's [`Transform`], [`Visibility`], [`RenderLayers`](bevy_camera::visibility::RenderLayers),
/// [`NotShadowCaster`](bevy_light::NotShadowCaster) and
/// [`NotShadowReceiver`](bevy_light::NotShadowReceiver) apply to all parts, and so does its
/// [`StandInGroup`](crate::StandInGroup) (without one, each part has its template's).
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Reflect)]
#[reflect(Component, Clone, Debug, PartialEq)]
#[require(Transform, PreviousGlobalTransform, Visibility)]
pub struct MeshletAssembly3d(
    /// The entity with the [`MeshletAssembly`].
    #[entities]
    pub Entity,
);
