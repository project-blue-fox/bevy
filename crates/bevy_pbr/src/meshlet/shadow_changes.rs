//! Meshlet shadow casters that changed this frame, for staggered cascades
//! ([`bevy_light::StaggeredCascades`]): `bevy_light` sees standard meshes through their [`Aabb`],
//! but a meshlet mesh's bounds live in its asset, and its mesh can be swapped or finish loading.

use super::{MeshletMesh, MeshletMesh3d};
use bevy_asset::Assets;
use bevy_camera::{primitives::Aabb, visibility::InheritedVisibility};
use bevy_ecs::{
    entity::{EntityHashMap, EntityHashSet},
    prelude::*,
};
use bevy_light::{NotShadowCaster, ShadowCasterChanges, WorldBox};
use bevy_math::Vec3A;
use bevy_transform::components::GlobalTransform;

/// What [`collect_meshlet_shadow_caster_changes`] remembers between frames.
#[derive(Default)]
pub struct MeshletCasterRecord {
    /// The box of each meshlet entity while it casts.
    casting: EntityHashMap<WorldBox>,
    /// Entities whose mesh was not loaded yet; looked at again every frame.
    pending: EntityHashSet,
}

/// Adds the meshlet casters that changed since the last frame to [`ShadowCasterChanges`].
pub fn collect_meshlet_shadow_caster_changes(
    mut changes: ResMut<ShadowCasterChanges>,
    mut record: Local<MeshletCasterRecord>,
    meshes: Res<Assets<MeshletMesh>>,
    changed: Query<
        Entity,
        (
            With<MeshletMesh3d>,
            Or<(
                Changed<MeshletMesh3d>,
                Changed<GlobalTransform>,
                Changed<InheritedVisibility>,
                Added<NotShadowCaster>,
            )>,
        ),
    >,
    entities: Query<(
        &MeshletMesh3d,
        &GlobalTransform,
        Option<&InheritedVisibility>,
        Has<NotShadowCaster>,
    )>,
    mut removed: RemovedComponents<MeshletMesh3d>,
    mut stopped_hiding: RemovedComponents<NotShadowCaster>,
) {
    let MeshletCasterRecord { casting, pending } = &mut *record;
    let mut todo: EntityHashSet = changed.iter().collect();
    todo.extend(removed.read());
    todo.extend(stopped_hiding.read());
    todo.extend(pending.drain());
    for entity in todo {
        let now = match entities.get(entity) {
            Ok((mesh, transform, visibility, not_caster)) => {
                if not_caster || visibility.is_some_and(|v| !v.get()) {
                    None
                } else if let Some(asset) = meshes.get(&mesh.0) {
                    let aabb = Aabb {
                        center: Vec3A::from(asset.aabb.center),
                        half_extents: Vec3A::from(asset.aabb.half_extent),
                    };
                    Some(WorldBox::from_aabb(&aabb, transform))
                } else {
                    pending.insert(entity);
                    None
                }
            }
            Err(_) => None,
        };
        let before = match now {
            Some(b) => casting.insert(entity, b),
            None => casting.remove(&entity),
        };
        if before != now {
            changes.boxes.extend(before);
            changes.boxes.extend(now);
        }
    }
}
