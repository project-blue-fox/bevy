//! Standard casters that are not drawn yet: their mesh or material is not prepared, or their pipeline is
//! still compiling.
//!
//! The pages under such a caster are drawn and cached without it. [`WaitingShadowCasters`] remembers it,
//! and in the frame that draws it for the first time the pages under it are marked stale, as under a new
//! caster. Every other page stays cached, and a caster that never becomes ready (its texture is missing)
//! costs nothing.
//!
//! Meshlet instances follow the same rule in `InstanceManager`: an instance whose raster bin has no
//! compiled pipelines is in no bin, and its box is reported when it gets one.

use bevy_camera::primitives::Aabb;
use bevy_ecs::prelude::*;
use bevy_light::WorldBox;
use bevy_math::{Affine3A, Vec3A};
use bevy_platform::collections::HashMap;
use bevy_render::{
    batching::gpu_preprocessing::BatchedInstanceBuffers,
    render_phase::ViewBinnedRenderPhases,
    render_resource::PipelineCache,
    sync_world::{MainEntity, MainEntityHashSet},
    view::{ExtractedView, RetainedViewEntity},
};
use bevy_transform::components::GlobalTransform;

use super::{VirtualShadowCasterBoxes, VirtualShadowStandardView};
use crate::{
    get_mesh_instance_world_from_local, MeshCullingDataBuffer, MeshInputUniform, MeshUniform,
    PendingShadowQueues, RenderMeshInstances, Shadow,
};

/// Half the size of the box of a caster without bounds, in metres: more than any map covers.
const UNBOUNDED_HALF_EXTENT: f32 = 1.0e6;

/// Render world: per standard shadow view, the casters in its volume that it does not draw yet.
#[derive(Resource, Default)]
pub struct WaitingShadowCasters {
    views: HashMap<RetainedViewEntity, MainEntityHashSet>,
}

impl WaitingShadowCasters {
    /// The casters waiting, over all views.
    pub fn count(&self) -> usize {
        self.views.values().map(|waiting| waiting.len()).sum()
    }

    /// Takes the casters `view` does not draw this frame, and returns those it did not draw before and
    /// draws now (or that are gone).
    fn update(&mut self, view: RetainedViewEntity, missing: MainEntityHashSet) -> Vec<MainEntity> {
        let waiting = self.views.entry(view).or_default();
        let arrived = waiting.difference(&missing).copied().collect();
        *waiting = missing;
        arrived
    }

    /// Keeps `entity` waiting although it is drawn: its pages could not be marked.
    fn keep(&mut self, view: RetainedViewEntity, entity: MainEntity) {
        self.views.entry(view).or_default().insert(entity);
    }
}

/// The world box of a standard mesh instance.
pub(super) enum CasterBox {
    Known(WorldBox),
    /// The instance is there, its bounds are not uploaded yet.
    NotYet,
    /// There is no such standard mesh instance.
    Gone,
}

/// The world box of `entity`'s standard mesh, from the data the GPU culls it with.
pub(super) fn standard_caster_box(
    entity: MainEntity,
    mesh_instances: &RenderMeshInstances,
    instance_buffers: Option<&BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>,
    culling_data: &MeshCullingDataBuffer,
) -> CasterBox {
    let Some(instance) = mesh_instances.render_mesh_queue_data(entity) else {
        return CasterBox::Gone;
    };
    let index = instance.current_uniform_index;
    if index.0 >= culling_data.len() {
        return CasterBox::NotYet;
    }
    let bounds = culling_data.get(index.0);
    let world_from_local =
        get_mesh_instance_world_from_local(entity, index, mesh_instances, instance_buffers);
    CasterBox::Known(WorldBox::from_aabb(
        &Aabb {
            center: Vec3A::from_vec4(bounds.aabb_center),
            half_extents: finite(Vec3A::from_vec4(bounds.aabb_half_extents)),
        },
        &GlobalTransform::from(Affine3A::from(world_from_local)),
    ))
}

/// A mesh without bounds has infinite ones, which a rotation would turn into NaN.
fn finite(half_extents: Vec3A) -> Vec3A {
    half_extents.min(Vec3A::splat(UNBOUNDED_HALF_EXTENT))
}

/// Before the maps are prepared: the casters each view cannot draw this frame, and the pages under those
/// it draws for the first time marked stale.
///
/// A pipeline that is compiled here is compiled when the pages are drawn. One that gets ready in between
/// draws its casters a frame before their pages are marked, which only draws those pages once more.
pub(super) fn collect_waiting_shadow_casters(
    views: Query<&ExtractedView, With<VirtualShadowStandardView>>,
    shadow_phases: Res<ViewBinnedRenderPhases<Shadow>>,
    pending_shadow_queues: Res<PendingShadowQueues>,
    pipeline_cache: Res<PipelineCache>,
    mesh_instances: Res<RenderMeshInstances>,
    instance_buffers: Option<Res<BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>>,
    culling_data: Option<Res<MeshCullingDataBuffer>>,
    mut waiting: ResMut<WaitingShadowCasters>,
    mut boxes: ResMut<VirtualShadowCasterBoxes>,
) {
    waiting
        .views
        .retain(|view, _| views.iter().any(|v| v.retained_view_entity == *view));
    for view in &views {
        let view = view.retained_view_entity;
        let mut missing = MainEntityHashSet::default();
        if let Some(pending) = pending_shadow_queues.get(&view) {
            missing.extend(pending.current_frame.iter().map(|(_, entity)| *entity));
        }
        if let Some(phase) = shadow_phases.get(&view) {
            let ready = |key: &crate::ShadowBatchSetKey| {
                pipeline_cache.get_render_pipeline(key.pipeline).is_some()
            };
            missing.extend(phase.entities_of_batch_sets(|key| !ready(key)));
        }
        for entity in waiting.update(view, missing) {
            let caster_box = match &culling_data {
                Some(culling_data) => standard_caster_box(
                    entity,
                    &mesh_instances,
                    instance_buffers.as_deref(),
                    culling_data,
                ),
                None => CasterBox::NotYet,
            };
            match caster_box {
                CasterBox::Known(world_box) => boxes.push(world_box),
                CasterBox::NotYet => waiting.keep(view, entity),
                // Its pages were drawn without it, as they should be.
                CasterBox::Gone => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entities(ids: &[u32]) -> MainEntityHashSet {
        ids.iter().map(|id| entity(*id)).collect()
    }

    fn entity(id: u32) -> MainEntity {
        Entity::from_raw_u32(id).unwrap().into()
    }

    fn view(id: u32) -> RetainedViewEntity {
        RetainedViewEntity::new(entity(id), None, 0)
    }

    fn sorted(mut entities: Vec<MainEntity>) -> Vec<MainEntity> {
        entities.sort_unstable();
        entities
    }

    #[test]
    fn a_caster_is_reported_once_when_it_is_drawn_for_the_first_time() {
        let mut waiting = WaitingShadowCasters::default();
        assert!(waiting.update(view(1), entities(&[10, 11, 12])).is_empty());
        assert!(waiting.update(view(1), entities(&[10, 11, 12])).is_empty());
        assert_eq!(waiting.count(), 3);
        assert_eq!(
            sorted(waiting.update(view(1), entities(&[11]))),
            sorted(vec![entity(10), entity(12)])
        );
        assert!(waiting.update(view(1), entities(&[11])).is_empty());
        assert_eq!(waiting.update(view(1), entities(&[])), [entity(11)]);
        assert!(waiting.update(view(1), entities(&[])).is_empty());
    }

    /// A caster whose texture does not exist waits for ever: no page is drawn again for it.
    #[test]
    fn a_caster_that_never_gets_ready_marks_nothing() {
        let mut waiting = WaitingShadowCasters::default();
        for _ in 0..1000 {
            assert!(waiting.update(view(1), entities(&[7])).is_empty());
        }
        // Another one arriving next to it marks its own pages only.
        assert!(waiting.update(view(1), entities(&[7, 8])).is_empty());
        assert_eq!(waiting.update(view(1), entities(&[7])), [entity(8)]);
    }

    /// Changed shaders compile again: the caster is missing from the pages drawn meanwhile.
    #[test]
    fn a_caster_that_is_no_longer_ready_waits_again() {
        let mut waiting = WaitingShadowCasters::default();
        waiting.update(view(1), entities(&[5]));
        assert_eq!(waiting.update(view(1), entities(&[])), [entity(5)]);
        assert!(waiting.update(view(1), entities(&[5])).is_empty());
        assert_eq!(waiting.update(view(1), entities(&[])), [entity(5)]);
    }

    #[test]
    fn views_wait_apart_and_an_unmarked_caster_stays() {
        let mut waiting = WaitingShadowCasters::default();
        waiting.update(view(1), entities(&[5]));
        waiting.update(view(2), entities(&[5]));
        assert_eq!(waiting.update(view(1), entities(&[])), [entity(5)]);
        waiting.keep(view(1), entity(5));
        assert_eq!(waiting.count(), 2);
        assert_eq!(waiting.update(view(1), entities(&[])), [entity(5)]);
        assert_eq!(waiting.update(view(2), entities(&[])), [entity(5)]);
    }

    #[test]
    fn a_caster_without_bounds_gets_a_box_over_everything() {
        let turned = GlobalTransform::from(Affine3A::from_rotation_y(0.7));
        let world_box = WorldBox::from_aabb(
            &Aabb {
                center: Vec3A::ZERO,
                half_extents: finite(Vec3A::INFINITY),
            },
            &turned,
        );
        let (min, max) = world_box.light_bounds(&bevy_math::Mat4::from_rotation_x(0.4));
        assert!(min.is_finite() && max.is_finite());
        assert!(min.x < -4000.0 && min.y < -4000.0 && max.x > 4000.0 && max.y > 4000.0);
    }
}
