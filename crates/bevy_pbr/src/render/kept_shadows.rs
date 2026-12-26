//! The render world's half of kept shadow maps ([`bevy_light::KeptShadowMap`]): which layers of
//! the cube array hold a point light's faces and which of the directional array a spot light's map,
//! and whether a face was drawn with all it needs.
//! The main world decides which faces are drawn ([`bevy_light::update_kept_point_shadows`]).

#[cfg(feature = "meshlet")]
use bevy_camera::primitives::{CubemapFrusta, Frustum};
use bevy_ecs::{
    prelude::*,
    system::{SystemParam, SystemState},
};
use bevy_light::{
    PointLight, PointShadowFaces, PointShadowRedraws, PointShadowSlots, SpotLight, ALL_FACES,
};
use bevy_platform::collections::HashSet;
use bevy_render::{
    batching::gpu_preprocessing::{GpuPreprocessingMode, GpuPreprocessingSupport},
    render_phase::ViewBinnedRenderPhases,
    render_resource::{CachedPipelineState, PipelineCache, TextureId},
    sync_world::{MainEntity, MainEntityHashMap, RenderEntity},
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
    /// A spot light: its slot is among the spot maps.
    pub spot: bool,
}

/// A face view of a light that keeps its map: it is shared by all cameras and drawn once.
#[derive(Component)]
pub struct KeptShadowView;

pub fn extract_kept_point_shadows(
    mut commands: Commands,
    slots: Extract<Res<PointShadowSlots>>,
    lights: Extract<
        Query<
            (RenderEntity, &PointShadowFaces, Has<SpotLight>),
            Or<(With<PointLight>, With<SpotLight>)>,
        >,
    >,
    extracted: Query<Entity, With<ExtractedKeptShadow>>,
) {
    commands.insert_resource(**slots);
    let mut kept = HashSet::<Entity>::default();
    for (render_entity, faces, spot) in &lights {
        if let Ok(mut entity) = commands.get_entity(render_entity) {
            entity.insert(ExtractedKeptShadow {
                slot: faces.slot,
                draw: faces.draw,
                spot,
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

/// One shadow map array with slots of `FACES` as the last frames left it.
#[derive(Default)]
pub struct KeptArray<const FACES: u8> {
    texture: Option<TextureId>,
    /// The layer of the first slot (spot maps lie behind the cascades).
    base: u32,
    /// Cubes in front of the point lights without kept maps, or the slots of the kept spot lights.
    pub(crate) offset: u32,
    /// Places held for lights without kept maps: only grows, so that the array keeps its size.
    pub(crate) reserved_unkept: u32,
    pub(crate) lights: MainEntityHashMap<KeptLayerRecord>,
}

impl<const FACES: u8> KeptArray<FACES> {
    fn forget(&mut self) {
        for record in self.lights.values_mut() {
            record.valid = 0;
        }
    }

    /// Forgets all content if the array is another texture than last frame's.
    pub(crate) fn begin_frame(&mut self, texture: TextureId) {
        if self.texture != Some(texture) {
            self.texture = Some(texture);
            self.forget();
        }
    }

    /// Forgets all content if the slots start at another layer than last frame.
    pub(crate) fn set_base(&mut self, base: u32) {
        if self.base != base {
            self.base = base;
            self.forget();
        }
    }

    /// Records that `draw` faces of `light` are drawn into `slot` this frame. Returns the faces
    /// that still hold nothing: they were not asked for, but must be drawn too.
    pub(crate) fn draw(&mut self, light: MainEntity, slot: u32, draw: u8) -> u8 {
        // A light that had these layers before lost them: with a budget of faces the new one may
        // take several frames, and the old one must not count its map as whole if it comes back.
        if draw != 0 {
            for (&other, record) in &mut self.lights {
                if other != light && record.slot == slot {
                    record.valid = 0;
                }
            }
        }
        let record = self.lights.entry(light).or_default();
        if record.slot != slot {
            record.slot = slot;
            record.valid = 0;
        }
        record.valid |= draw;
        FACES & !record.valid
    }

    /// The views of `light` are gone: none of its faces runs any more. Their maps stay.
    fn forget_views(&mut self, light: MainEntity) {
        if let Some(record) = self.lights.get_mut(&light) {
            record.rooted = 0;
        }
    }

    /// Whether every face of `light` holds a map.
    pub(crate) fn complete(&self, light: MainEntity) -> bool {
        self.lights
            .get(&light)
            .is_some_and(|record| record.valid == FACES)
    }
}

/// The point light shadow map array and the spot maps of the directional one.
#[derive(Resource, Default)]
pub struct KeptShadowLayers {
    pub(crate) cubes: KeptArray<ALL_FACES>,
    pub(crate) spots: KeptArray<1>,
}

impl KeptShadowLayers {
    /// [`KeptArray::forget_views`], for a light of either kind.
    pub(crate) fn forget_views(&mut self, light: MainEntity) {
        self.cubes.forget_views(light);
        self.spots.forget_views(light);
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
        let retained: RetainedViewEntity = view.retained_view_entity;
        let light = retained.main_entity;
        let (record, face_index) = match *light_entity {
            LightEntity::Point { face_index, .. } => {
                (layers.cubes.lights.get_mut(&light), face_index)
            }
            LightEntity::Spot { .. } => (layers.spots.lights.get_mut(&light), 0),
            LightEntity::Directional { .. } => continue,
        };
        let Some(record) = record else {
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
        Option<&CubemapFrusta>,
        Option<&Frustum>,
    )>,
) {
    let Some(instances) = instances else {
        return;
    };
    let boxes = instances.shadow_box_changes();
    if boxes.clone().next().is_none() {
        return;
    }
    for (main_entity, light, cube, cone) in &lights {
        let position = light.transform.translation().into();
        let spot = light.spot_light_angles.is_some();
        let record = if spot {
            layers.spots.lights.get(main_entity)
        } else {
            layers.cubes.lights.get(main_entity)
        };
        let Some(record) = record else {
            continue;
        };
        let touched = boxes.clone().fold(0, |faces, world_box| {
            faces
                | match (cube, cone) {
                    (Some(frusta), _) if !spot => {
                        bevy_light::faces_touched(frusta, position, light.range, world_box)
                    }
                    (_, Some(frustum)) if spot => u8::from(bevy_light::map_touched(
                        frustum,
                        position,
                        light.range,
                        world_box,
                    )),
                    _ => 0,
                }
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
        let mut layers = KeptArray::<ALL_FACES>::default();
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
    fn a_light_whose_layers_another_drew_into_holds_no_map() {
        let mut layers = KeptArray::<ALL_FACES>::default();
        layers.begin_frame(TextureId::new());
        layers.draw(light(1), 0, ALL_FACES);
        // The other takes the slot and, with a budget, draws one face of it so far.
        layers.draw(light(2), 0, 0b1);
        // The first gets the slot back: the layers are not all its own any more.
        assert_eq!(layers.draw(light(1), 0, 0), ALL_FACES);
        assert!(!layers.complete(light(1)));
    }

    #[test]
    fn a_light_that_takes_a_slot_without_drawing_leaves_its_layers() {
        let mut layers = KeptArray::<ALL_FACES>::default();
        layers.begin_frame(TextureId::new());
        layers.draw(light(1), 0, ALL_FACES);
        layers.draw(light(2), 0, 0);
        layers.draw(light(1), 0, 0);
        assert!(layers.complete(light(1)));
    }

    #[test]
    fn a_light_that_loses_its_views_runs_no_face_and_keeps_its_maps() {
        let mut layers = KeptShadowLayers::default();
        layers.cubes.begin_frame(TextureId::new());
        layers.cubes.draw(light(1), 0, ALL_FACES);
        layers.cubes.lights.get_mut(&light(1)).unwrap().rooted = 0b11;
        layers.forget_views(light(1));
        assert_eq!(layers.cubes.lights[&light(1)].rooted, 0);
        assert!(layers.cubes.complete(light(1)));
    }

    #[test]
    fn spot_maps_are_forgotten_when_the_cascades_move_them() {
        let mut maps = KeptArray::<1>::default();
        maps.begin_frame(TextureId::new());
        maps.set_base(4);
        maps.draw(light(1), 0, 1);
        maps.set_base(4);
        assert!(maps.complete(light(1)));
        maps.set_base(3);
        assert!(!maps.complete(light(1)));
        assert_eq!(maps.draw(light(1), 0, 0), 1);
    }
}
