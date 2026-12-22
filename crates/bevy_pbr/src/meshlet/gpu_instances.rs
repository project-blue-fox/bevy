//! The GPU range of the meshlet instances, see [`MeshletGpuInstanceBudget`].

use bevy_ecs::{reflect::ReflectResource, resource::Resource};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};

/// How many meshlet instances compute passes may write per frame (the parts of all
/// [`MeshletAssembly3d`](super::MeshletAssembly3d)s). They live behind the entities' instances in the
/// same buffers, at about 230 bytes each; nothing is allocated while the scene has no assembly.
///
/// The parts of near assemblies share what the far representations of all assemblies leave: when they
/// do not fit, the assemblies that are smallest on screen are drawn far. When the far representations
/// alone need more than the budget, the range grows to hold them: geometry is never missing.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Reflect)]
#[reflect(Resource, Default, Clone, Debug, PartialEq)]
pub struct MeshletGpuInstanceBudget(pub u32);

impl Default for MeshletGpuInstanceBudget {
    fn default() -> Self {
        Self(1 << 18)
    }
}
