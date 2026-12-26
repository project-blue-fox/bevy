//! Which materials the meshlet material passes can shade. An unshaded meshlet still has its depth
//! and casts its shadow, so it would show as a flat blank shape: the instances of a material that
//! cannot be shaded yet are in no view instead, and a material that is on screen stays shadable.

use alloc::sync::Arc;
use std::sync::{PoisonError, RwLock};

use bevy_asset::UntypedAssetId;
use bevy_ecs::{
    entity::Entity,
    query::With,
    resource::Resource,
    system::{Query, ResMut},
};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    render_resource::{CachedPipelineState, CachedRenderPipelineId, PipelineCache},
    sync_world::{MainEntity, MainEntityHashSet},
    view::ExtractedView,
};
use bevy_shader::ShaderCacheError;

use crate::MeshPipelineKey;

/// What the main world is told about the meshlet materials, a frame behind the render world.
#[derive(Resource, Clone, Default)]
pub struct MeshletMaterialReadiness(Arc<RwLock<Published>>);

#[derive(Default)]
struct Published {
    judged: bool,
    ready: MainEntityHashSet,
    held: u32,
}

impl MeshletMaterialReadiness {
    /// Whether `entity`, marked [`MeshletMaterialAhead`](super::MeshletMaterialAhead), can become a
    /// meshlet mesh and be shaded at once. Swapping its `Mesh3d` before that leaves it out. `true`
    /// while no camera renders meshlets.
    pub fn is_ready(&self, entity: Entity) -> bool {
        let published = self.0.read().unwrap_or_else(PoisonError::into_inner);
        !published.judged || published.ready.contains(&MainEntity::from(entity))
    }

    /// Meshlet instances that are not drawn because their material is not prepared or its pipelines
    /// are not compiled. A picture is complete only while this is 0.
    pub fn held(&self) -> u32 {
        self.0.read().unwrap_or_else(PoisonError::into_inner).held
    }

    /// What the renderer found this frame; public for the tests of what waits for it.
    pub fn publish(&self, judged: bool, ready: impl Iterator<Item = MainEntity>, held: u32) {
        let mut published = self.0.write().unwrap_or_else(PoisonError::into_inner);
        published.judged = judged;
        published.ready.clear();
        published.ready.extend(ready);
        published.held = held;
    }
}

/// The material passes of a view.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum MaterialPass {
    Main,
    Prepass,
}

/// What this frame's material prepare systems found, and what each pass drew last.
#[derive(Resource, Default)]
pub struct MeshletMaterialVerdicts {
    /// Whether a camera renders meshlets, so that the materials were looked at.
    pub(crate) judged: bool,
    /// Materials that cannot be shaded yet.
    pub(crate) waiting: HashSet<UntypedAssetId>,
    /// Materials with a pipeline that failed for good: not drawn either, but nothing to wait for.
    pub(crate) failed: HashSet<UntypedAssetId>,
    /// The materials with instances that were drawn in the last frame.
    pub(crate) shown: HashSet<UntypedAssetId>,
    /// The pipeline each view's pass drew each material with last, and the view key it was for.
    drawn:
        HashMap<(Entity, MaterialPass, UntypedAssetId), (MeshPipelineKey, CachedRenderPipelineId)>,
}

impl MeshletMaterialVerdicts {
    /// The pipeline a pass draws a material with this frame, `None` if it cannot draw it yet.
    pub(crate) fn pipeline(
        &mut self,
        cache: &mut PipelineCache,
        slot: (Entity, MaterialPass, UntypedAssetId),
        view_key: MeshPipelineKey,
        wanted: CachedRenderPipelineId,
    ) -> Option<CachedRenderPipelineId> {
        let shown = self.shown.contains(&slot.2);
        let chosen = choose(
            cache,
            self.drawn.get(&slot).copied(),
            view_key,
            wanted,
            shown,
        );
        match chosen {
            Some(id) => {
                self.drawn.insert(slot, (view_key, id));
            }
            None => {
                if has_failed(cache.get_render_pipeline_state(wanted)) {
                    self.failed.insert(slot.2);
                } else {
                    self.waiting.insert(slot.2);
                }
            }
        }
        chosen
    }
}

/// Whether a pipeline will not compile as its shaders are, so that there is nothing to wait for.
pub(crate) fn has_failed(state: &CachedPipelineState) -> bool {
    matches!(
        state,
        CachedPipelineState::Err(
            ShaderCacheError::ProcessShaderError(_) | ShaderCacheError::CreateShaderModule(_)
        )
    )
}

/// The compiled pipelines, as far as [`choose`] needs them.
trait Compiled {
    fn is_compiled(&self, id: CachedRenderPipelineId) -> bool;
    fn wait_for(&mut self, id: CachedRenderPipelineId);
}

impl Compiled for PipelineCache {
    fn is_compiled(&self, id: CachedRenderPipelineId) -> bool {
        self.get_render_pipeline(id).is_some()
    }

    fn wait_for(&mut self, id: CachedRenderPipelineId) {
        self.block_on_render_pipeline(id);
    }
}

/// `wanted` once it is compiled. Until then what was drawn last, if it was for the same view key
/// (the same bind group layouts). A material that is shown and has no such pipeline is waited for:
/// the frame is late rather than without it. One that is not shown yet is not waited for.
fn choose(
    pipelines: &mut impl Compiled,
    last: Option<(MeshPipelineKey, CachedRenderPipelineId)>,
    view_key: MeshPipelineKey,
    wanted: CachedRenderPipelineId,
    shown: bool,
) -> Option<CachedRenderPipelineId> {
    if pipelines.is_compiled(wanted) {
        return Some(wanted);
    }
    if let Some((key, old)) = last
        && key == view_key
        && pipelines.is_compiled(old)
    {
        return Some(old);
    }
    if !shown {
        return None;
    }
    pipelines.wait_for(wanted);
    pipelines.is_compiled(wanted).then_some(wanted)
}

/// Starts a frame's verdicts, and forgets what views that are gone drew.
pub(crate) fn begin_meshlet_material_verdicts(
    mut verdicts: ResMut<MeshletMaterialVerdicts>,
    views: Query<(), With<ExtractedView>>,
) {
    verdicts.judged = false;
    verdicts.waiting.clear();
    verdicts.failed.clear();
    verdicts
        .drawn
        .retain(|(view, _, _), _| views.contains(*view));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pipelines by number: which are compiled, and which would be after waiting.
    #[derive(Default)]
    struct Fake {
        compiled: Vec<u32>,
        waited: Vec<u32>,
    }

    fn id(n: u32) -> CachedRenderPipelineId {
        CachedRenderPipelineId::new(n as usize)
    }

    impl Compiled for Fake {
        fn is_compiled(&self, wanted: CachedRenderPipelineId) -> bool {
            self.compiled.iter().any(|&n| id(n) == wanted)
        }

        fn wait_for(&mut self, wanted: CachedRenderPipelineId) {
            let n = wanted.id() as u32;
            self.waited.push(n);
            self.compiled.push(n);
        }
    }

    #[test]
    fn a_shown_material_keeps_a_pipeline_and_a_new_one_is_not_waited_for() {
        let (key, other) = (MeshPipelineKey::empty(), MeshPipelineKey::NORMAL_PREPASS);
        let mut pipelines = Fake {
            compiled: vec![1],
            ..Default::default()
        };
        // Not shown yet: left out until it is compiled, and the frame does not wait.
        assert_eq!(choose(&mut pipelines, None, key, id(2), false), None);
        // Drawn with another material key: the old pipeline, the same bindings.
        let last = Some((key, id(1)));
        assert_eq!(choose(&mut pipelines, last, key, id(2), true), Some(id(1)));
        assert!(pipelines.waited.is_empty());
        // Another view key: the old pipeline does not fit, so the frame waits for the new one.
        assert_eq!(
            choose(&mut pipelines, last, other, id(3), true),
            Some(id(3))
        );
        // The same for a new view of a shown material.
        assert_eq!(
            choose(&mut pipelines, None, other, id(4), true),
            Some(id(4))
        );
        assert_eq!(pipelines.waited, [3, 4]);
    }

    #[test]
    fn without_a_judging_camera_every_mesh_is_ready() {
        let readiness = MeshletMaterialReadiness::default();
        let entity = |n| Entity::from_raw_u32(n).unwrap();
        assert!(readiness.is_ready(entity(1)));
        readiness.publish(true, [MainEntity::from(entity(1))].into_iter(), 3);
        assert!(readiness.is_ready(entity(1)));
        assert!(!readiness.is_ready(entity(2)));
        assert_eq!(readiness.held(), 3);
    }
}
