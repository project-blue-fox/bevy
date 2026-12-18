//! The standard-mesh path of virtual shadow maps: one shadow view per clipmap level, as Bevy has one per
//! cascade, rendered after the page management into the pages to render only (Unreal's non-Nanite
//! virtual shadow map path).
//!
//! - `prepare_lights` spawns the level views (a [`VirtualShadowLevelView`] each): their CPU visibility
//!   comes from the main world's per-level culling volumes (`bevy_light`'s
//!   `level_culling_cascades`), and [`update_virtual_shadow_level_views`] gives them the level's own
//!   matrices.
//! - Bin unpacking and uniform allocation run early with the other views; the mesh preprocessing of
//!   a level view runs here, after the page management, and also culls every instance against the
//!   level's render mask (`mesh_preprocess.wesl`, `VIRTUAL_SHADOW_MAP`): an instance over no page to
//!   render draws nothing, so a still camera draws no instance.
//! - The level's shadow phase draws with prepass pipelines specialized with
//!   [`MeshPipelineKey::VIRTUAL_SHADOW_MAP_PASS`](crate::MeshPipelineKey::VIRTUAL_SHADOW_MAP_PASS):
//!   the material's vertex shader, its alpha discard, then `raster.wesl`'s `write_depth` (page lookup,
//!   `textureAtomicMax` into the pool) in the fragment shader. The render target is a transient depth
//!   attachment of the level's virtual size (memoryless on Apple GPUs); the depth test is off, as the
//!   atomics keep the nearest caster.
//!
//! # Materials with their own prepass fragment shader
//!
//! Opaque materials run no fragment code of their own in shadow passes: the default prepass shader
//! writes their depth. A material that may discard (alpha mask or blend) and has its own
//! `prepass_fragment_shader` must provide, under `VIRTUAL_SHADOW_MAP_PASS`, a fragment entry point
//! that returns nothing, discards as it does in the prepass, then calls
//! `package::virtual_shadows::raster::write_depth(in.position, in.world_position.xyz)`; with that
//! shader def, its usual `fragment` entry point must be left out (see `pbr_prepass.wesl`).

use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_light::virtual_shadow::VirtualShadowClipmap;
use bevy_math::{Mat4, Vec3};
use bevy_render::{
    batching::gpu_preprocessing::{
        BatchedInstanceBuffers, BuildIndirectParametersMetadata, IndirectParametersBuffers,
        PreprocessWorkItemBuffers,
    },
    render_phase::ViewBinnedRenderPhases,
    render_resource::{binding_types::*, *},
    renderer::{RenderContext, RenderDevice, ViewQuery},
    texture::{CachedTexture, TextureCache},
    view::{ExtractedView, NoIndirectDrawing, ViewUniformOffset},
};
use bevy_transform::components::GlobalTransform;

use super::{VirtualShadowMapState, VirtualShadowUniform};
use crate::{
    BuildIndirectParametersBindGroups, MeshInputUniform, MeshUniform, PendingShadowQueues,
    PhasePreprocessBindGroups, PreprocessBindGroups, PreprocessPipelines, Shadow,
    ViewLightEntities,
};

/// Render world: a shadow view that renders one clipmap level of a camera's virtual shadow map, for
/// standard meshes.
#[derive(Component, Clone, Copy, Debug)]
pub struct VirtualShadowLevelView {
    /// The camera's render entity (it holds the [`VirtualShadowMapState`]).
    pub camera: Entity,
    /// The level's index in the clipmap (finest first).
    pub level_index: u32,
}

/// Render world: group 1 of a level view's prepass pipelines (`raster.wesl`).
#[derive(Component)]
pub struct VirtualShadowLevelBindGroup(pub BindGroup);

/// Render world, on a camera: what the standard raster of its levels needs this frame.
#[derive(Component)]
pub struct VirtualShadowStandardResources {
    cull_bind_group: BindGroup,
    depth: CachedTexture,
    /// The level views, by level index.
    levels: Vec<(Entity, u32)>,
}

/// Render world: the clipmaps placed this frame, by camera (`VirtualShadowSystems::Prepare`).
#[derive(Resource, Default)]
pub struct VirtualShadowClipmaps(pub EntityHashMap<VirtualShadowClipmap>);

/// Group 1 of `mesh_preprocess.wesl` with `VIRTUAL_SHADOW_MAP`.
pub fn virtual_shadow_cull_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "virtual_shadow_cull_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<VirtualShadowUniform>(false),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
            ),
        ),
    )
}

/// Group 1 of the prepass pipelines with `VIRTUAL_SHADOW_MAP_PASS` (`raster.wesl`).
pub fn virtual_shadow_level_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "virtual_shadow_level_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                uniform_buffer::<VirtualShadowUniform>(false),
                storage_buffer_read_only_sized(false, None),
                texture_storage_2d(TextureFormat::R32Uint, StorageTextureAccess::Atomic),
                uniform_buffer_sized(false, core::num::NonZero::new(16)),
            ),
        ),
    )
}

/// The clip space of a level view: the level's own with y negated, so that triangles keep the
/// winding they have in Bevy's cascades (the level's clip space has texel row 0 at the top).
pub(crate) fn level_view_clip_from_light(clipmap: &VirtualShadowClipmap, index: usize) -> Mat4 {
    Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0))
        * clipmap.levels[index].clip_from_light(clipmap.virtual_size)
}

/// Gives the level views the matrices of their level (until now the level's culling volume), before
/// the view uniforms are written.
pub fn update_virtual_shadow_level_views(
    clipmaps: Res<VirtualShadowClipmaps>,
    mut levels: Query<(&VirtualShadowLevelView, &mut ExtractedView)>,
) {
    for (level, mut view) in &mut levels {
        let Some(clipmap) = clipmaps.0.get(&level.camera) else {
            continue;
        };
        let index = level.level_index as usize;
        if index >= clipmap.levels.len() {
            continue;
        }
        let clip_from_light = level_view_clip_from_light(clipmap, index);
        view.world_from_view = GlobalTransform::from(clipmap.light_from_world.transpose());
        view.clip_from_view = clip_from_light;
        view.clip_from_world = Some(clip_from_light * clipmap.light_from_world);
    }
}

/// The bind groups of the level views and the camera's culling bind group and depth target.
pub fn prepare_virtual_shadow_standard_resources(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    mut texture_cache: ResMut<TextureCache>,
    cameras: Query<(Entity, &VirtualShadowMapState, Option<&ViewLightEntities>)>,
    level_views: Query<&VirtualShadowLevelView>,
) {
    for (camera, state, lights) in &cameras {
        let mut levels: Vec<(Entity, u32)> = lights
            .into_iter()
            .flat_map(|lights| lights.lights.iter().copied())
            .filter_map(|entity| {
                level_views
                    .get(entity)
                    .ok()
                    .filter(|level| {
                        level.camera == camera && level.level_index < state.settings.level_count
                    })
                    .map(|level| (entity, level.level_index))
            })
            .collect();
        levels.sort_by_key(|(_, index)| *index);
        let Some(uniform) = state.uniform_binding() else {
            continue;
        };
        if levels.is_empty() {
            commands
                .entity(camera)
                .remove::<VirtualShadowStandardResources>();
            continue;
        }
        let gpu = &state.gpu;
        let cull_bind_group = device.create_bind_group(
            "virtual_shadow_cull",
            &pipeline_cache.get_bind_group_layout(&virtual_shadow_cull_layout()),
            &BindGroupEntries::sequential((
                uniform.clone(),
                gpu.render_mask.as_entire_binding(),
                gpu.standard_stats.as_entire_binding(),
            )),
        );
        let level_layout = pipeline_cache.get_bind_group_layout(&virtual_shadow_level_layout());
        for &(entity, index) in &levels {
            let bind_group = device.create_bind_group(
                "virtual_shadow_level",
                &level_layout,
                &BindGroupEntries::sequential((
                    uniform.clone(),
                    gpu.page_table.as_entire_binding(),
                    &gpu.pool_view,
                    BufferBinding {
                        buffer: &gpu.level_indices,
                        offset: u64::from(index) * LEVEL_INDEX_STRIDE,
                        size: core::num::NonZero::new(16),
                    },
                )),
            );
            commands
                .entity(entity)
                .insert(VirtualShadowLevelBindGroup(bind_group));
        }
        let size = state.settings.virtual_size;
        let depth = texture_cache.get(
            &device,
            TextureDescriptor {
                label: Some("virtual_shadow_level_depth"),
                size: Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: bevy_core_pipeline::core_3d::CORE_3D_DEPTH_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TRANSIENT_ATTACHMENT,
                view_formats: &[],
            },
        );
        commands
            .entity(camera)
            .insert(VirtualShadowStandardResources {
                cull_bind_group,
                depth,
                levels,
            });
    }
}

/// Bytes between two levels' indices in `VirtualShadowGpu::level_indices` (the largest uniform offset
/// alignment WebGPU allows).
pub(crate) const LEVEL_INDEX_STRIDE: u64 = 256;

/// Core3d, [`VirtualShadowSystems::Raster`](super::VirtualShadowSystems::Raster): culls and draws the
/// standard meshes of every clipmap level into the camera's pages to render.
///
/// When a level cannot be drawn completely (pipelines still compiling, meshes or materials not ready),
/// the map is marked incomplete: the pages rendered this frame would be cached without those casters,
/// so the next frame renders every page again.
pub fn virtual_shadow_standard_raster(
    world: &World,
    view: ViewQuery<(&VirtualShadowMapState, &VirtualShadowStandardResources)>,
    level_views: Query<(
        &ExtractedView,
        Option<&PreprocessBindGroups>,
        Option<&ViewUniformOffset>,
        Has<NoIndirectDrawing>,
    )>,
    shadow_phases: Res<ViewBinnedRenderPhases<Shadow>>,
    pending_shadow_queues: Res<PendingShadowQueues>,
    preprocess_pipelines: Option<Res<PreprocessPipelines>>,
    batched_instance_buffers: Option<Res<BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>>,
    build_indirect_params_bind_groups: Option<Res<BuildIndirectParametersBindGroups>>,
    indirect_parameters_buffers: Option<Res<IndirectParametersBuffers>>,
    build_indirect_parameters_metadata: Option<Res<BuildIndirectParametersMetadata>>,
    pipeline_cache: Res<PipelineCache>,
    mut ctx: RenderContext,
) {
    let (state, resources) = view.into_inner();
    let (Some(preprocess_pipelines), Some(batched_instance_buffers)) =
        (preprocess_pipelines, batched_instance_buffers)
    else {
        state.mark_incomplete();
        return;
    };
    let preprocess = |id: Option<CachedComputePipelineId>| {
        id.and_then(|id| pipeline_cache.get_compute_pipeline(id))
    };
    let (Some(cull_pipeline), Some(direct_pipeline)) = (
        preprocess(
            preprocess_pipelines
                .gpu_virtual_shadow_culling_preprocess
                .pipeline_id,
        ),
        preprocess(preprocess_pipelines.direct_preprocess.pipeline_id),
    ) else {
        state.mark_incomplete();
        return;
    };

    let mut incomplete: Option<&'static str> = None;
    ctx.command_encoder()
        .push_debug_group("virtual_shadow_standard");
    for &(level_entity, level_index) in &resources.levels {
        let Ok((view, bind_groups, view_uniform_offset, no_indirect_drawing)) =
            level_views.get(level_entity)
        else {
            incomplete = Some("level view missing");
            continue;
        };
        let retained = view.retained_view_entity;
        let Some(phase) = shadow_phases.get(&retained) else {
            continue;
        };
        if pending_shadow_queues
            .get(&retained)
            .is_some_and(|queues| !queues.current_frame.is_empty())
        {
            incomplete = Some("meshes or materials not ready");
        }
        if !phase_pipelines_ready(phase, &pipeline_cache) {
            incomplete = Some("pipelines compiling");
        }
        if phase.is_empty() {
            continue;
        }
        let (Some(bind_groups), Some(view_uniform_offset)) = (bind_groups, view_uniform_offset)
        else {
            incomplete = Some("bind groups not ready");
            continue;
        };

        // Transform and cull the level's instances.
        {
            let mut pass = ctx
                .command_encoder()
                .begin_compute_pass(&ComputePassDescriptor {
                    label: Some("virtual_shadow_standard_preprocess"),
                    timestamp_writes: None,
                });
            pass.set_pipeline(if no_indirect_drawing {
                direct_pipeline
            } else {
                cull_pipeline
            });
            if !no_indirect_drawing {
                pass.set_bind_group(1, &resources.cull_bind_group, &[]);
                pass.set_immediates(0, &level_index.to_le_bytes());
            }
            for (phase_type_id, phase_buffers) in &batched_instance_buffers.phase_instance_buffers {
                let (Some(work_items), Some(phase_bind_groups)) = (
                    phase_buffers.work_item_buffers.get(&retained),
                    bind_groups.get(phase_type_id),
                ) else {
                    continue;
                };
                let offsets = [view_uniform_offset.offset];
                match (phase_bind_groups, work_items) {
                    (
                        PhasePreprocessBindGroups::Direct(bind_group),
                        PreprocessWorkItemBuffers::Direct(buffer),
                    ) => {
                        pass.set_bind_group(0, bind_group, &offsets);
                        let groups = buffer.len().div_ceil(WORKGROUP_SIZE) as u32;
                        if groups > 0 {
                            pass.dispatch_workgroups(groups, 1, 1);
                        }
                    }
                    (
                        PhasePreprocessBindGroups::IndirectFrustumCulling {
                            indexed,
                            non_indexed,
                        },
                        PreprocessWorkItemBuffers::Indirect {
                            indexed: indexed_buffer,
                            non_indexed: non_indexed_buffer,
                            ..
                        },
                    ) => {
                        for (bind_group, len) in [
                            (indexed, indexed_buffer.len()),
                            (non_indexed, non_indexed_buffer.len()),
                        ] {
                            let Some(bind_group) = bind_group else {
                                continue;
                            };
                            pass.set_bind_group(0, bind_group, &offsets);
                            let groups = len.div_ceil(WORKGROUP_SIZE) as u32;
                            if groups > 0 {
                                pass.dispatch_workgroups(groups, 1, 1);
                            }
                        }
                    }
                    _ => incomplete = Some("unexpected preprocessing bind groups"),
                }
            }
        }

        // Indirect draw arguments from the instances kept.
        if !no_indirect_drawing && let Some(metadata) = &build_indirect_parameters_metadata {
            crate::run_build_indirect_parameters(
                &mut ctx,
                retained,
                build_indirect_params_bind_groups.as_deref(),
                &pipeline_cache,
                indirect_parameters_buffers.as_deref(),
                metadata,
                &preprocess_pipelines.early_phase,
                "virtual_shadow_standard_indirect_parameters",
            );
        }

        // Draw: the fragment shaders write the pages to render.
        let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("virtual_shadow_standard_raster"),
            color_attachments: &[],
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &resources.depth.default_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(0.0),
                    store: StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Err(err) = phase.render(&mut pass, world, level_entity) {
            bevy_log::error!("Error rendering a virtual shadow map level: {err:?}");
            incomplete = Some("draw error");
        }
    }
    ctx.command_encoder().pop_debug_group();
    if let Some(reason) = incomplete {
        bevy_log::debug!(
            "virtual shadow map standard raster incomplete ({reason}): every page renders again"
        );
        state.mark_incomplete();
    }
}

const WORKGROUP_SIZE: usize = 64;

/// Whether every pipeline the phase draws with is compiled.
fn phase_pipelines_ready(
    phase: &bevy_render::render_phase::BinnedRenderPhase<Shadow>,
    pipeline_cache: &PipelineCache,
) -> bool {
    let ready =
        |key: &crate::ShadowBatchSetKey| pipeline_cache.get_render_pipeline(key.pipeline).is_some();
    phase.multidrawable_meshes.keys().all(ready)
        && phase.batchable_meshes.keys().all(|(key, _)| ready(key))
        && phase.unbatchable_meshes.keys().all(|(key, _)| ready(key))
        && phase.non_mesh_items.keys().all(|(key, _)| ready(key))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_light::VirtualShadowMap;
    use bevy_math::Vec2;

    #[test]
    fn a_level_view_writes_the_texel_the_level_samples() {
        let settings = VirtualShadowMap::default();
        let camera = Vec3::new(10.3, -4.2, 7.0);
        let map = VirtualShadowClipmap::new(&settings, Mat4::IDENTITY, camera, None);
        let size = map.virtual_size;
        for index in [0, 3, 7] {
            let level = &map.levels[index];
            let view = level_view_clip_from_light(&map, index);
            for texel in [(0, 0), (5, 9000), (size - 1, 17)] {
                // The centre of the texel the samplers read (`ClipmapLevel::virtual_texel`).
                let xy = level.origin()
                    + (Vec2::new(texel.0 as f32, texel.1 as f32) + 0.5) * level.texel_size;
                let clip = view * xy.extend(camera.z).extend(1.0);
                // Framebuffer coordinates (rows from the top), then `raster.wesl`'s texel.
                let frag = Vec2::new(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5) * size as f32;
                let written = (frag.x as u32, size - 1 - (frag.y as u32).min(size - 1));
                assert_eq!(written, texel, "level {index}");
            }
        }
    }

    #[test]
    fn a_level_view_keeps_the_orientation_of_cascades() {
        let map = VirtualShadowClipmap::new(
            &VirtualShadowMap::default(),
            Mat4::IDENTITY,
            Vec3::ZERO,
            None,
        );
        let view = level_view_clip_from_light(&map, 2);
        // Cascades scale light-space x, y and z by positive factors (larger depth nearer the
        // light): triangles keep their winding, so the same faces are culled.
        assert!(view.x_axis.x > 0.0 && view.y_axis.y > 0.0 && view.z_axis.z > 0.0);
    }
}
