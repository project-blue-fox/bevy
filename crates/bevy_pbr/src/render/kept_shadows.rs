//! The render world's half of kept point shadow maps ([`bevy_light::KeptShadowMap`]): which
//! layers of the cube array hold a light's faces, and whether a face was drawn with all it needs.
//! The main world decides which faces are drawn ([`bevy_light::update_kept_point_shadows`]).

use bevy_ecs::{
    prelude::*,
    system::{SystemParam, SystemState},
};
use bevy_light::{PointLight, PointShadowFaces, PointShadowRedraws, PointShadowSlots, ALL_FACES};
use bevy_platform::collections::HashSet;
use bevy_render::{
    batching::gpu_preprocessing::{GpuPreprocessingMode, GpuPreprocessingSupport},
    render_phase::ViewBinnedRenderPhases,
    render_resource::{CachedPipelineState, PipelineCache, TextureId},
    sync_world::{MainEntity, MainEntityHashMap, MainEntityHashSet, RenderEntity},
    view::{ExtractedView, RetainedViewEntity},
    Extract,
};
use bevy_shader::ShaderCacheError;

use crate::{
    LightEntity, PendingShadowQueues, PreprocessPipelines, RenderMaterialInstances, Shadow,
    SpecializedShadowMaterialPipelineCache,
};

/// [`PointShadowFaces`] of a light that keeps its map, on its render world entity.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct ExtractedKeptShadow {
    pub slot: u32,
    pub draw: u8,
}

/// A face view of a light that keeps its map: it is shared by all cameras and drawn once.
#[derive(Component)]
pub struct KeptShadowView;

pub fn extract_kept_point_shadows(
    mut commands: Commands,
    slots: Extract<Res<PointShadowSlots>>,
    lights: Extract<Query<(RenderEntity, &PointShadowFaces), With<PointLight>>>,
    extracted: Query<Entity, With<ExtractedKeptShadow>>,
) {
    commands.insert_resource(**slots);
    let mut kept = HashSet::<Entity>::default();
    for (render_entity, faces) in &lights {
        if let Ok(mut entity) = commands.get_entity(render_entity) {
            entity.insert(ExtractedKeptShadow {
                slot: faces.slot,
                draw: faces.draw,
            });
            kept.insert(render_entity);
        }
    }
    for entity in &extracted {
        if !kept.contains(&entity) {
            commands.entity(entity).remove::<ExtractedKeptShadow>();
        }
    }
}

/// What the layers of one kept light hold.
#[derive(Clone, Copy, Default)]
pub struct KeptLayerRecord {
    slot: u32,
    /// The faces drawn into the slot's layers.
    valid: u8,
    /// The faces whose view runs this frame.
    pub(crate) rooted: u8,
    /// The meshlet level of detail error each face was drawn with, in pixels.
    drawn_error: [f32; 6],
}

/// The point light shadow map array as the last frames left it.
#[derive(Resource, Default)]
pub struct KeptShadowLayers {
    texture: Option<TextureId>,
    /// Cubes in front of the lights without kept maps.
    pub(crate) offset: u32,
    /// Cubes held for lights without kept maps: only grows, so that the array keeps its size.
    pub(crate) reserved_unkept: u32,
    pub(crate) lights: MainEntityHashMap<KeptLayerRecord>,
    /// The lights that shone without a shadow in the last frame, and those of this one.
    unshadowed_before: MainEntityHashSet,
    unshadowed: MainEntityHashSet,
}

impl KeptShadowLayers {
    /// Forgets all content if the array is another texture than last frame's.
    pub(crate) fn begin_frame(&mut self, texture: TextureId) {
        self.unshadowed_before = core::mem::take(&mut self.unshadowed);
        if self.texture != Some(texture) {
            self.texture = Some(texture);
            for record in self.lights.values_mut() {
                record.valid = 0;
            }
        }
    }

    /// Whether `light` must give no light this frame: its kept map is `incomplete` and it did not
    /// shine without a shadow before, so it would flash unshadowed until the map is whole.
    pub(crate) fn hold_back(
        &mut self,
        light: MainEntity,
        incomplete: bool,
        shadowed: bool,
    ) -> bool {
        let held = incomplete && !self.unshadowed_before.contains(&light);
        if !held && !shadowed {
            self.unshadowed.insert(light);
        }
        held
    }

    /// Records that `draw` faces of `light` are drawn into `slot` this frame. Returns the faces
    /// that still hold nothing: they were not asked for, but must be drawn too.
    pub(crate) fn draw(&mut self, light: MainEntity, slot: u32, draw: u8) -> u8 {
        let record = self.lights.entry(light).or_default();
        if record.slot != slot {
            record.slot = slot;
            record.valid = 0;
        }
        record.valid |= draw;
        ALL_FACES & !record.valid
    }

    /// Whether every face of `light` holds a map.
    pub(crate) fn complete(&self, light: MainEntity) -> bool {
        self.lights
            .get(&light)
            .is_some_and(|record| record.valid == ALL_FACES)
    }
}

fn is_compiling(state: &CachedPipelineState) -> bool {
    matches!(
        state,
        CachedPipelineState::Queued
            | CachedPipelineState::Creating(_)
            | CachedPipelineState::Err(
                ShaderCacheError::ShaderNotLoaded(_)
                    | ShaderCacheError::ShaderImportNotYetAvailable
            )
    )
}

/// The render world resources [`check_kept_shadow_faces`] writes.
#[derive(SystemParam)]
pub struct KeptShadowCheck<'w, 's> {
    layers: ResMut<'w, KeptShadowLayers>,
    redraws: Res<'w, PointShadowRedraws>,
    views: Query<'w, 's, (&'static LightEntity, &'static ExtractedView), With<KeptShadowView>>,
    pending_queues: ResMut<'w, PendingShadowQueues>,
    pipeline_cache: Res<'w, PipelineCache>,
    support: Res<'w, GpuPreprocessingSupport>,
    materials: Res<'w, RenderMaterialInstances>,
    specialized: Res<'w, SpecializedShadowMaterialPipelineCache>,
    phases: Res<'w, ViewBinnedRenderPhases<Shadow>>,
    preprocess_pipelines: Option<Res<'w, PreprocessPipelines>>,
}

/// After a frame: asks for faces again that were drawn before all their casters could be, and for
/// faces drawn with a much coarser meshlet cut than the frame's.
pub fn check_kept_shadow_faces(world: &mut World, state: &mut SystemState<KeptShadowCheck>) {
    #[cfg(feature = "meshlet")]
    let meshlets_ready = crate::meshlet::shadow_views_ready(world);
    #[cfg(not(feature = "meshlet"))]
    let meshlets_ready = true;
    #[cfg(feature = "meshlet")]
    let error = world
        .get_resource::<crate::meshlet::MeshletLodError>()
        .map_or(0.0, |error| error.pixels);
    #[cfg(not(feature = "meshlet"))]
    let error = 0.0f32;

    let Ok(KeptShadowCheck {
        mut layers,
        redraws,
        views,
        mut pending_queues,
        pipeline_cache,
        support,
        materials,
        specialized,
        phases,
        preprocess_pipelines,
    }) = state.get_mut(world)
    else {
        return;
    };
    let preprocessing_ready = support.max_supported_mode == GpuPreprocessingMode::None
        || preprocess_pipelines.is_some_and(|p| p.pipelines_are_loaded(&pipeline_cache, &support));

    for (light_entity, view) in &views {
        let LightEntity::Point { face_index, .. } = *light_entity else {
            continue;
        };
        let retained: RetainedViewEntity = view.retained_view_entity;
        let light = retained.main_entity;
        let Some(record) = layers.lights.get_mut(&light) else {
            continue;
        };
        let face = 1u8 << face_index;
        if record.rooted & face == 0 {
            // Kept: nothing is queued for it until it is drawn again.
            pending_queues.remove(&retained);
            if record.valid & face != 0 && record.drawn_error[face_index] > 2.0 * error {
                redraws.push(light.id(), face);
            }
            continue;
        }
        record.drawn_error[face_index] = error;

        let waiting_for_materials = pending_queues.get(&retained).is_some_and(|queues| {
            queues
                .current_frame
                .iter()
                .any(|(_, entity)| materials.instances.contains_key(entity))
        });
        let waiting_for_pipelines = specialized.get(&retained).is_some_and(|view| {
            view.values()
                .any(|&(id, ..)| is_compiling(pipeline_cache.get_render_pipeline_state(id)))
        });
        if !preprocessing_ready
            || !meshlets_ready
            || !phases.contains_key(&retained)
            || waiting_for_materials
            || waiting_for_pipelines
        {
            redraws.push(light.id(), face);
        }
    }
}

/// Meshlet instances that appear in the render world only now (their material or mesh was not
/// ready) touch faces that were drawn without them.
#[cfg(feature = "meshlet")]
pub fn redraw_for_late_meshlets(
    instances: Option<Res<crate::meshlet::InstanceManager>>,
    layers: Res<KeptShadowLayers>,
    redraws: Res<PointShadowRedraws>,
    lights: Query<(
        &MainEntity,
        &crate::ExtractedPointLight,
        &bevy_camera::primitives::CubemapFrusta,
    )>,
) {
    let Some(instances) = instances else {
        return;
    };
    let boxes = instances.shadow_box_changes();
    if boxes.is_empty() {
        return;
    }
    for (main_entity, light, frusta) in &lights {
        let Some(record) = layers.lights.get(main_entity) else {
            continue;
        };
        let position = light.transform.translation().into();
        let touched = boxes.iter().fold(0, |faces, world_box| {
            faces | bevy_light::faces_touched(frusta, position, light.range, world_box)
        });
        // The faces that run this frame draw them anyway.
        let faces = touched & record.valid & !record.rooted;
        if faces != 0 {
            redraws.push(main_entity.id(), faces);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn light(index: u32) -> MainEntity {
        MainEntity::from(Entity::from_raw_u32(index).unwrap())
    }

    #[test]
    fn a_light_counts_as_complete_only_with_all_faces_in_its_own_layers() {
        let mut layers = KeptShadowLayers::default();
        let texture = TextureId::new();
        layers.begin_frame(texture);

        assert_eq!(layers.draw(light(1), 0, 0b000111), 0b111000);
        assert!(!layers.complete(light(1)));
        assert_eq!(layers.draw(light(1), 0, 0b111000), 0);
        assert!(layers.complete(light(1)));
        // A frame that draws nothing keeps them.
        layers.begin_frame(texture);
        assert_eq!(layers.draw(light(1), 0, 0), 0);
        assert!(layers.complete(light(1)));
        // Another slot holds nothing of it yet.
        assert_eq!(layers.draw(light(1), 2, 0), ALL_FACES);
        assert!(!layers.complete(light(1)));
        layers.draw(light(1), 2, ALL_FACES);
        // A new texture forgets everything.
        layers.begin_frame(TextureId::new());
        assert!(!layers.complete(light(1)));
        assert!(!layers.complete(light(2)));
    }

    #[test]
    fn a_light_without_all_its_faces_is_held_back_unless_it_already_shone_without_a_shadow() {
        let mut layers = KeptShadowLayers::default();
        let texture = TextureId::new();
        layers.begin_frame(texture);
        // A new light: dark until its map is whole.
        assert!(layers.hold_back(light(1), true, false));
        // A light the budget gives a shadow only now: it shone before, and goes on shining.
        assert!(!layers.hold_back(light(2), false, false));
        layers.begin_frame(texture);
        assert!(layers.hold_back(light(1), true, false));
        assert!(!layers.hold_back(light(2), true, false));
        layers.begin_frame(texture);
        assert!(!layers.hold_back(light(1), false, true));
        assert!(!layers.hold_back(light(2), true, false));
        // A shadowed light that lost its map does not shine through walls meanwhile.
        layers.begin_frame(texture);
        assert!(layers.hold_back(light(1), true, false));
    }
}
