use bevy_asset::Handle;
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{component::Component, prelude::ReflectComponent, template::FromTemplate};
use bevy_mesh::Mesh;
use bevy_pbr::{MeshMaterial3d, StandInGroup, StandardMaterial};
use bevy_reflect::{prelude::ReflectDefault, Reflect};
use bevy_render::sync_world::SyncToRenderWorld;
use bevy_transform::components::Transform;
use derive_more::derive::From;

/// A mesh component used for raytracing.
///
/// The mesh used in this component must have [`Mesh::enable_raytracing`] set to true,
/// use the following set of vertex attributes: `{POSITION, NORMAL, UV_0, TANGENT}`, use [`bevy_mesh::PrimitiveTopology::TriangleList`],
/// and use [`bevy_mesh::Indices::U32`].
///
/// The material used for this entity must be [`MeshMaterial3d<StandardMaterial>`].
#[derive(
    Component, FromTemplate, Clone, Debug, Default, Deref, DerefMut, Reflect, PartialEq, Eq, From,
)]
#[reflect(Component, Default, Clone, PartialEq)]
#[require(MeshMaterial3d<StandardMaterial>, Transform, SyncToRenderWorld)]
pub struct RaytracingMesh3d(pub Handle<Mesh>);

/// Marks a [`RaytracingMesh3d`] as a coarse stand-in for finer geometry that is drawn in its place,
/// such as a simplified level of a virtual geometry (meshlet) mesh.
///
/// Rays that start on the drawn surface can begin inside the stand-in, where the drawn surface lies
/// below the simplified one, and would then hit the stand-in's back face at once: the drawn surface
/// shadows itself in blotches. With this component, a hit on this instance is skipped when it lies on
/// the back of its triangle and closer to the ray's origin than `max_error`; the ray continues behind
/// it. Front faces and hits farther away still count, so real occluders keep their shadows. Only
/// rays that start on a pixel showing the same [`StandInGroup`] (the drawn object this stands in
/// for) skip anything: other objects' stand-ins, and every ray that starts elsewhere (a later bounce,
/// the world cache, a pixel that is no virtual geometry), always hit it.
///
/// `max_error` is the largest distance between the stand-in and the drawn surface, in the mesh's own
/// units; the instance's largest scale factor is applied on the GPU. `0.0` suits the mesh itself
/// drawn as virtual geometry: passes that trace from the camera's pixels add about two pixels at the
/// ray origin's distance to any stand-in's error (meshlet LOD and depth reconstruction).
#[derive(Component, Clone, Copy, Debug, Default, Reflect, PartialEq)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct RaytracingStandIn {
    /// The largest distance between this mesh and the geometry it stands in for (local units).
    pub max_error: f32,
    /// The drawn object this stands in for; its drawn meshlet meshes carry the same group.
    pub group: StandInGroup,
}
