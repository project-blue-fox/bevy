//! Shadow casters whose material changed the shape of their shadow.
//!
//! The pages of a virtual shadow map stay cached while no caster under them changes. The main world
//! reports casters whose components change (`ShadowCasterChanges`), but the shadow of an alpha-tested
//! caster also follows its material: another cutoff, alpha texture or alpha mode, in place or by
//! another material on the entity. [`ShadowCutoutChanges`] collects the materials concerned as they
//! are prepared for the GPU, so the pages are drawn again in the frame that has the new state, not
//! when the main world asked for it (a texture can arrive frames later).

use bevy_asset::UntypedAssetId;
use bevy_camera::primitives::Aabb;
use bevy_ecs::prelude::*;
use bevy_light::WorldBox;
use bevy_material::AlphaMode;
use bevy_math::{Affine3A, Vec3A};
use bevy_platform::collections::HashSet;
use bevy_render::{batching::gpu_preprocessing::BatchedInstanceBuffers, sync_world::MainEntity};
use bevy_transform::components::GlobalTransform;

use super::{ViewVirtualShadowMap, VirtualShadowCasterBoxes};
use crate::{
    get_mesh_instance_world_from_local, MeshCullingDataBuffer, MeshInputUniform, MeshUniform,
    RenderMaterialInstances, RenderMeshInstanceFlags, RenderMeshInstances,
};

/// Render world: the materials that cut their casters' shadow by alpha, and which of them changed
/// this frame. Empty of changes in a frame that prepares no such material.
#[derive(Resource, Default)]
pub struct ShadowCutoutChanges {
    /// The prepared materials whose shadow follows their alpha.
    cutouts: HashSet<UntypedAssetId>,
    /// Those prepared this frame, and those that stopped cutting this frame.
    changed: HashSet<UntypedAssetId>,
    /// The entities that got another material this frame, with the new one, and whether the old one
    /// cut the shadow.
    swapped: Vec<(MainEntity, UntypedAssetId, bool)>,
}

impl ShadowCutoutChanges {
    /// Whether the alpha of a material with `alpha_mode` shapes its shadow (the modes that
    /// `specialize_shadows` draws with `MAY_DISCARD`).
    fn cuts(alpha_mode: AlphaMode) -> bool {
        !matches!(alpha_mode, AlphaMode::Opaque | AlphaMode::Multiply)
    }

    /// A material was prepared: new, changed, or its last texture arrived.
    pub(crate) fn prepared(&mut self, material: UntypedAssetId, alpha_mode: AlphaMode) {
        let cut = if Self::cuts(alpha_mode) {
            self.cutouts.insert(material);
            true
        } else {
            self.cutouts.remove(&material)
        };
        if cut {
            self.changed.insert(material);
        }
    }

    pub(crate) fn unloaded(&mut self, material: UntypedAssetId) {
        self.cutouts.remove(&material);
    }

    /// `entity` uses the material `new` instead of `old`.
    pub(crate) fn swapped(&mut self, entity: MainEntity, old: UntypedAssetId, new: UntypedAssetId) {
        if old != new {
            self.swapped
                .push((entity, new, self.cutouts.contains(&old)));
        }
    }

    /// The materials that cut a shadow and changed, or stopped cutting it, this frame.
    pub(crate) fn changed_materials(&self) -> &HashSet<UntypedAssetId> {
        &self.changed
    }

    /// The entities whose shadow changed its shape with their material this frame. Looks through the
    /// scene's instances only in a frame with a changed material.
    fn entities(&self, instances: &RenderMaterialInstances) -> Vec<MainEntity> {
        let mut entities: Vec<_> = self
            .swapped
            .iter()
            .filter(|(_, new, old_cut)| *old_cut || self.cutouts.contains(new))
            .map(|(entity, ..)| *entity)
            .collect();
        if !self.changed.is_empty() {
            entities.extend(
                instances
                    .instances
                    .iter()
                    .filter(|(_, instance)| self.changed.contains(&instance.asset_id))
                    .map(|(entity, _)| *entity),
            );
        }
        entities
    }
}

/// Before the extraction of the materials: forgets the last frame's changes.
pub(crate) fn clear_shadow_cutout_changes(mut changes: ResMut<ShadowCutoutChanges>) {
    if !changes.changed.is_empty() || !changes.swapped.is_empty() {
        changes.changed.clear();
        changes.swapped.clear();
    }
}

/// Marks the virtual shadow map pages stale under the standard meshes whose material changed the
/// shape of their shadow. Meshlet instances: `InstanceManager::refresh_materials`.
pub(crate) fn collect_standard_cutout_changes(
    changes: Res<ShadowCutoutChanges>,
    views: Query<(), With<ViewVirtualShadowMap>>,
    material_instances: Res<RenderMaterialInstances>,
    mesh_instances: Res<RenderMeshInstances>,
    instance_buffers: Option<Res<BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>>,
    culling_data: Option<Res<MeshCullingDataBuffer>>,
    mut boxes: ResMut<VirtualShadowCasterBoxes>,
) {
    if views.is_empty() || changes.changed.is_empty() && changes.swapped.is_empty() {
        return;
    }
    let Some(culling_data) = culling_data else {
        return;
    };
    for entity in changes.entities(&material_instances) {
        // Meshlet instances have no standard mesh instance.
        let Some(instance) = mesh_instances.render_mesh_queue_data(entity) else {
            continue;
        };
        let index = instance.current_uniform_index;
        if !instance
            .flags()
            .contains(RenderMeshInstanceFlags::SHADOW_CASTER)
            || index.0 >= culling_data.len()
        {
            continue;
        }
        let bounds = culling_data.get(index.0);
        let world_from_local = get_mesh_instance_world_from_local(
            entity,
            index,
            &mesh_instances,
            instance_buffers.as_deref(),
        );
        boxes.push(WorldBox::from_aabb(
            &Aabb {
                center: Vec3A::from_vec4(bounds.aabb_center),
                half_extents: Vec3A::from_vec4(bounds.aabb_half_extents),
            },
            &GlobalTransform::from(Affine3A::from(world_from_local)),
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::RenderMaterialInstance;

    fn material(n: u128) -> UntypedAssetId {
        UntypedAssetId::Uuid {
            type_id: core::any::TypeId::of::<u32>(),
            uuid: bevy_asset::uuid::Uuid::from_u128(n),
        }
    }

    fn entity(index: u32) -> MainEntity {
        MainEntity::from(Entity::from_raw_u32(index).unwrap())
    }

    fn instances(materials: &[UntypedAssetId]) -> RenderMaterialInstances {
        let mut instances = RenderMaterialInstances::default();
        for (i, material) in materials.iter().enumerate() {
            instances.instances.insert(
                entity(i as u32),
                RenderMaterialInstance {
                    asset_id: *material,
                    last_change_tick: Default::default(),
                },
            );
        }
        instances
    }

    fn next_frame(changes: &mut ShadowCutoutChanges) {
        changes.changed.clear();
        changes.swapped.clear();
    }

    #[test]
    fn a_masked_material_prepared_again_reports_its_instances_once() {
        let (leaf, bark) = (material(1), material(2));
        let scene = instances(&[leaf, bark]);
        let mut changes = ShadowCutoutChanges::default();
        changes.prepared(leaf, AlphaMode::Mask(0.0));
        changes.prepared(bark, AlphaMode::Opaque);
        assert_eq!(changes.entities(&scene), [entity(0)], "opaque: no change");
        next_frame(&mut changes);
        assert!(changes.entities(&scene).is_empty(), "a still frame");
        changes.prepared(leaf, AlphaMode::Mask(0.5));
        assert_eq!(changes.entities(&scene), [entity(0)], "another cutoff");
    }

    #[test]
    fn a_material_that_starts_or_stops_cutting_its_shadow_reports_its_instances() {
        let leaf = material(1);
        let scene = instances(&[leaf]);
        let mut changes = ShadowCutoutChanges::default();
        changes.prepared(leaf, AlphaMode::Opaque);
        assert!(changes.entities(&scene).is_empty());
        changes.prepared(leaf, AlphaMode::Mask(0.5));
        assert_eq!(changes.entities(&scene), [entity(0)]);
        next_frame(&mut changes);
        changes.prepared(leaf, AlphaMode::Opaque);
        assert_eq!(changes.entities(&scene), [entity(0)]);
        next_frame(&mut changes);
        changes.prepared(leaf, AlphaMode::Opaque);
        assert!(changes.entities(&scene).is_empty(), "opaque before and now");
    }

    #[test]
    fn an_entity_that_swaps_to_or_from_a_masked_material_is_reported() {
        let (leaf, bark, stone) = (material(1), material(2), material(3));
        let scene = instances(&[]);
        let mut changes = ShadowCutoutChanges::default();
        changes.prepared(leaf, AlphaMode::Mask(0.5));
        changes.prepared(bark, AlphaMode::Opaque);
        changes.prepared(stone, AlphaMode::Opaque);
        next_frame(&mut changes);
        changes.swapped(entity(0), bark, leaf);
        changes.swapped(entity(1), leaf, bark);
        changes.swapped(entity(2), bark, stone);
        changes.swapped(entity(3), leaf, leaf);
        // The last user of a material gone: it is unloaded in the same frame.
        changes.unloaded(leaf);
        changes.prepared(leaf, AlphaMode::Mask(0.5));
        assert_eq!(changes.entities(&scene), [entity(0), entity(1)]);
    }
}
