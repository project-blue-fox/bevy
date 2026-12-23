//! Decal rendering.
//!
//! Decals are a material that render on top of the surface that they're placed above.
//! They can be used to render signs, paint, snow, impact craters, and other effects on top of surfaces.

// TODO: Once other decal types are added, write a paragraph comparing the different types in the module docs.

pub mod clustered;
mod forward;

pub use forward::*;

use bevy_ecs::{component::Component, reflect::ReflectComponent};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};

/// A mesh that [`ForwardDecal`]s leave out, e.g. a character or another body that moves over marks
/// on the ground.
///
/// The mesh writes 0 instead of 1 into the alpha of the normal prepass
/// ([`NormalPrepass`](bevy_core_pipeline::prepass::NormalPrepass)) and a forward decal draws nothing
/// on such a pixel. A camera without the normal prepass draws its decals over these meshes as over
/// any other. Set it on the entity of the mesh itself; children do not inherit it.
///
/// Applies to `Mesh3d` and `MeshletMesh3d` entities, not to meshlet assemblies, and not to
/// [clustered decals](clustered). A material with its own prepass shader has to write
/// `normal_prepass_alpha(mesh_flags)` (`render/mesh_types.wesl`) as that alpha.
#[derive(Component, Reflect, Clone, Copy, Debug, Default, PartialEq)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct NotDecalReceiver;
