//! Meshlet shadow casters that changed this frame, for staggered cascades
//! ([`bevy_light::StaggeredCascades`]): `bevy_light` sees standard meshes through their [`Aabb`],
//! but a meshlet mesh's bounds live in its asset, and its mesh can be swapped or finish loading.

use alloc::{sync::Arc, vec::Vec};
use core::mem;

use super::{
    assembly_manager::MeshletAssemblyBounds, meshlet_mesh_manager::UploadedMeshletBounds,
    MeshletAssembly3d, MeshletInstanceTemplate, MeshletMesh, MeshletMesh3d,
};
use bevy_asset::Assets;
use bevy_camera::{primitives::Aabb, visibility::InheritedVisibility};
use bevy_ecs::{
    entity::{EntityHashMap, EntityHashSet},
    prelude::*,
};
use bevy_light::{
    DynamicShadowCaster, KeptShadowMap, NotShadowCaster, ShadowCasterChanges, StaggeredCascades,
    WorldBox,
};
use bevy_math::Vec3A;
use bevy_platform::sync::Mutex;
use bevy_transform::components::GlobalTransform;

/// Boxes the render world reports (`MeshletProducerScene::invalidate_shadows`), on their way to the
/// main world. Shared by both worlds.
#[derive(Resource, Clone, Default)]
pub(crate) struct ReportedShadowBoxes(Arc<Mutex<Vec<WorldBox>>>);

impl ReportedShadowBoxes {
    pub(crate) fn push(&self, world_box: WorldBox) {
        self.0.lock().unwrap().push(world_box);
    }
}

/// Adds the boxes reported by the render world since the last frame to [`ShadowCasterChanges`].
/// Without a light that staggers its cascades they are dropped: a virtual shadow map had them
/// already.
pub(crate) fn collect_reported_shadow_boxes(
    reported: Res<ReportedShadowBoxes>,
    keeping: Query<(), Or<(With<StaggeredCascades>, With<KeptShadowMap>)>>,
    mut changes: ResMut<ShadowCasterChanges>,
) {
    let boxes = mem::take(&mut *reported.0.lock().unwrap());
    if !boxes.is_empty() && !keeping.is_empty() {
        changes.boxes.extend(boxes);
    }
}

/// What [`collect_meshlet_shadow_caster_changes`] remembers between frames.
#[derive(Default)]
pub struct MeshletCasterRecord {
    /// The box of each meshlet entity while it casts, and whether it is a dynamic caster.
    casting: EntityHashMap<(WorldBox, bool)>,
    /// Entities whose mesh was not loaded yet; looked at again every frame.
    pending: EntityHashSet,
}

/// Adds the meshlet casters that changed since the last frame to [`ShadowCasterChanges`].
pub fn collect_meshlet_shadow_caster_changes(
    mut changes: ResMut<ShadowCasterChanges>,
    mut record: Local<MeshletCasterRecord>,
    meshes: Res<Assets<MeshletMesh>>,
    uploaded: Res<UploadedMeshletBounds>,
    changed: Query<
        Entity,
        (
            With<MeshletMesh3d>,
            Without<MeshletInstanceTemplate>,
            Or<(
                Changed<MeshletMesh3d>,
                Changed<GlobalTransform>,
                Changed<InheritedVisibility>,
                Added<NotShadowCaster>,
            )>,
        ),
    >,
    entities: Query<
        (
            &MeshletMesh3d,
            &GlobalTransform,
            Option<&InheritedVisibility>,
            Has<NotShadowCaster>,
            Has<DynamicShadowCaster>,
        ),
        Without<MeshletInstanceTemplate>,
    >,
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
            Ok((mesh, transform, visibility, not_caster, dynamic)) => {
                if not_caster || visibility.is_some_and(|v| !v.get()) {
                    None
                } else if let Some(aabb) = uploaded.get(mesh.0.id(), &meshes) {
                    let aabb = Aabb {
                        center: Vec3A::from(aabb.center),
                        half_extents: Vec3A::from(aabb.half_extent),
                    };
                    Some((WorldBox::from_aabb(&aabb, transform), dynamic))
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
        if before.map(|b| b.0) != now.map(|b| b.0) {
            for (world_box, dynamic) in before.into_iter().chain(now) {
                if dynamic {
                    changes.dynamic_boxes.push(world_box);
                } else {
                    changes.boxes.push(world_box);
                }
            }
        }
    }
}

/// Adds the assemblies ([`MeshletAssembly3d`]) that changed since the last frame, or whose prototype
/// did, to [`ShadowCasterChanges`]. Their bounds come from the render world, a frame or more after
/// it first drew them.
pub(crate) fn collect_meshlet_assembly_shadow_changes(
    mut changes: ResMut<ShadowCasterChanges>,
    mut casting: Local<EntityHashMap<(u32, WorldBox)>>,
    mut seen: Local<EntityHashMap<u32>>,
    bounds: Res<MeshletAssemblyBounds>,
    changed: Query<
        Entity,
        (
            With<MeshletAssembly3d>,
            Or<(
                Changed<MeshletAssembly3d>,
                Changed<GlobalTransform>,
                Changed<InheritedVisibility>,
                Added<NotShadowCaster>,
            )>,
        ),
    >,
    assemblies: Query<(
        Entity,
        &MeshletAssembly3d,
        &GlobalTransform,
        &InheritedVisibility,
        Has<NotShadowCaster>,
    )>,
    mut removed: RemovedComponents<MeshletAssembly3d>,
    mut stopped_hiding: RemovedComponents<NotShadowCaster>,
) {
    let bounds = bounds.0.lock().unwrap();
    let mut todo: EntityHashSet = changed.iter().collect();
    todo.extend(removed.read());
    todo.extend(stopped_hiding.read());
    // Prototypes that were built, rebuilt or dropped since the last frame.
    let now: EntityHashMap<u32> = bounds.iter().map(|(e, (built, _))| (*e, *built)).collect();
    if *seen != now {
        todo.extend(
            assemblies
                .iter()
                .filter(|(_, assembly, ..)| seen.get(&assembly.0) != now.get(&assembly.0))
                .map(|(entity, ..)| entity),
        );
        *seen = now;
    }
    for entity in todo {
        let now = match assemblies.get(entity) {
            Ok((_, assembly, transform, visibility, not_caster))
                if visibility.get() && !not_caster =>
            {
                bounds
                    .get(&assembly.0)
                    .map(|(built, aabb)| (*built, WorldBox::from_aabb(aabb, transform)))
            }
            _ => None,
        };
        let before = match now {
            Some(now) => casting.insert(entity, now),
            None => casting.remove(&entity),
        };
        if before != now {
            changes.boxes.extend(before.map(|(_, world_box)| world_box));
            changes.boxes.extend(now.map(|(_, world_box)| world_box));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meshlet::asset::{FlatMeshletMesh, MeshletAabb};
    use bevy_app::{App, Update};
    use bevy_camera::visibility::Visibility;

    #[test]
    fn an_assembly_reports_its_box_when_its_prototype_is_built_or_it_moves() {
        let mut app = App::new();
        let bounds = MeshletAssemblyBounds::default();
        app.init_resource::<ShadowCasterChanges>()
            .insert_resource(bounds.clone())
            .add_systems(Update, collect_meshlet_assembly_shadow_changes);
        let prototype = app.world_mut().spawn_empty().id();
        let assembly = app
            .world_mut()
            .spawn((MeshletAssembly3d(prototype), InheritedVisibility::VISIBLE))
            .id();
        let frame = |app: &mut App| {
            app.update();
            mem::take(&mut app.world_mut().resource_mut::<ShadowCasterChanges>().boxes)
        };
        assert!(frame(&mut app).is_empty(), "not drawn yet");

        let unit = Aabb::from_min_max(bevy_math::Vec3::NEG_ONE, bevy_math::Vec3::ONE);
        bounds.0.lock().unwrap().insert(prototype, (1, unit));
        let boxes = frame(&mut app);
        assert_eq!(boxes.len(), 1);
        assert_eq!(boxes[0].max, Vec3A::ONE);
        assert!(frame(&mut app).is_empty(), "a still frame");

        // The same box, but other parts in it.
        bounds.0.lock().unwrap().insert(prototype, (2, unit));
        assert_eq!(frame(&mut app).len(), 2);

        app.world_mut()
            .entity_mut(assembly)
            .insert(GlobalTransform::from_xyz(5.0, 0.0, 0.0));
        let boxes = frame(&mut app);
        assert_eq!(boxes.len(), 2, "the old and the new box");
        assert_eq!(boxes[1].max.x, 6.0);

        app.world_mut().entity_mut(assembly).insert(NotShadowCaster);
        assert_eq!(frame(&mut app).len(), 1, "it stopped casting");
        app.world_mut()
            .entity_mut(assembly)
            .insert(Visibility::Hidden);
        assert!(frame(&mut app).is_empty());
    }

    /// A mesh of the box from -1 to 1, without triangles.
    fn unit_mesh() -> MeshletMesh {
        MeshletMesh::from_flat(&FlatMeshletMesh {
            vertex_positions: [].into(),
            vertex_normals: [].into(),
            vertex_uvs: [].into(),
            indices: [].into(),
            bvh: [].into(),
            meshlets: [].into(),
            meshlet_cull_data: [].into(),
            aabb: MeshletAabb {
                center: bevy_math::Vec3::ZERO,
                half_extent: bevy_math::Vec3::ONE,
            },
            bvh_depth: 0,
        })
        .unwrap()
    }

    #[test]
    fn a_meshlet_that_moves_after_its_upload_reports_both_boxes() {
        let mut app = App::new();
        app.init_resource::<ShadowCasterChanges>()
            .init_resource::<Assets<MeshletMesh>>()
            .init_resource::<UploadedMeshletBounds>()
            .add_systems(Update, collect_meshlet_shadow_caster_changes);
        let mesh = app
            .world_mut()
            .resource_mut::<Assets<MeshletMesh>>()
            .add(unit_mesh());
        let at = |x| {
            (
                MeshletMesh3d(mesh.clone()),
                InheritedVisibility::VISIBLE,
                GlobalTransform::from_xyz(x, 0.0, 0.0),
            )
        };
        let entity = app.world_mut().spawn(at(0.0)).id();
        let frame = |app: &mut App| {
            app.update();
            mem::take(&mut app.world_mut().resource_mut::<ShadowCasterChanges>().boxes)
        };
        assert_eq!(frame(&mut app).len(), 1, "it appeared");

        // The first frame that draws it uploads the mesh, which leaves the main world.
        let uploaded = app.world().resource::<UploadedMeshletBounds>().clone();
        let mut meshes = app.world_mut().resource_mut::<Assets<MeshletMesh>>();
        uploaded.take_mesh(mesh.id(), &mut meshes).unwrap();
        assert!(frame(&mut app).is_empty(), "a still frame");

        for x in [5.0, 9.0] {
            app.world_mut()
                .entity_mut(entity)
                .insert(GlobalTransform::from_xyz(x, 0.0, 0.0));
            let boxes = frame(&mut app);
            assert_eq!(boxes.len(), 2, "moved to {x}: the old and the new box");
            assert_eq!(boxes[1].max.x, x + 1.0);
        }

        app.world_mut().spawn(at(20.0));
        assert_eq!(frame(&mut app).len(), 1, "another one with the same mesh");
    }

    #[test]
    fn a_box_from_the_render_world_reaches_staggered_cascades_once() {
        let mut app = App::new();
        let reported = ReportedShadowBoxes::default();
        app.init_resource::<ShadowCasterChanges>()
            .insert_resource(reported.clone())
            .add_systems(Update, collect_reported_shadow_boxes);
        let frame = |app: &mut App| {
            app.update();
            mem::take(&mut app.world_mut().resource_mut::<ShadowCasterChanges>().boxes)
        };
        let world_box = WorldBox {
            min: Vec3A::ZERO,
            max: Vec3A::ONE,
        };
        reported.push(world_box);
        assert!(frame(&mut app).is_empty(), "no light keeps cascades");
        app.world_mut().spawn(StaggeredCascades::default());
        assert!(frame(&mut app).is_empty(), "the old report is gone");
        reported.push(world_box);
        assert_eq!(frame(&mut app), [world_box]);
        assert!(frame(&mut app).is_empty(), "a still frame");
    }
}
