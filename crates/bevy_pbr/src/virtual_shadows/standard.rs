//! The standard-mesh path of virtual shadow maps: one shadow view per camera draws every clipmap
//! level, after the page management, into the pages to render only (Unreal's non-Nanite virtual
//! shadow map path).
//!
//! - `prepare_lights` spawns the view (a [`VirtualShadowStandardView`]): its CPU visibility comes
//!   from the main world's culling volume of all levels (`bevy_light`'s
//!   `virtual_shadow_culling_cascade`), so visibility, specialization and batching run once.
//! - Batching reserves an output slot per level for every instance of the view
//!   ([`ViewOutputReplication`](bevy_render::batching::gpu_preprocessing::ViewOutputReplication)).
//!   Bin unpacking and uniform allocation run early with the other views; the mesh preprocessing of
//!   the view runs here, after the page management (`mesh_preprocess.wesl`, `VIRTUAL_SHADOW_MAP`):
//!   it emits an instance once per level with a page to render under it, and writes the level of
//!   each output slot, with the rectangle of rendered pages under the instance, to
//!   [`VirtualShadowInstanceLevels`]. A still camera draws no instance.
//! - The shadow phase draws with prepass pipelines specialized with
//!   [`MeshPipelineKey::VIRTUAL_SHADOW_MAP_PASS`](crate::MeshPipelineKey::VIRTUAL_SHADOW_MAP_PASS):
//!   the material's vertex shader (placed in its instance's level by `position_world_to_clip`, see
//!   `raster.wesl`; Bevy's prepass vertex shader also clips the draw to its page rectangle with clip
//!   distances where the device has them), its alpha discard, then `raster.wesl`'s `write_depth` (page lookup,
//!   `textureAtomicMax` into the pool) in the fragment shader. One render pass covers all levels; its
//!   only attachment is a transient `R8Uint` target of the virtual size that is never written
//!   (memoryless on Apple GPUs); there is no depth test, as the atomics keep the nearest caster.
//!
//! # Static and dynamic casters
//!
//! With static separation, instances with `MESH_FLAGS_VSM_DYNAMIC_BIT` (skinned, morphed, or with
//! [`DynamicShadowCaster`](bevy_light::DynamicShadowCaster)) are dynamic: the preprocessing marks the
//! requested pages under them each frame (`ENTRY_DYNAMIC_NEXT`, so they render again next frame) and
//! draws them into every page rendered. Static instances draw only into pages whose static casters
//! render (`MASK_STATIC_RENDER` of the render mask), and also into the static layer of pages under
//! dynamic casters (`ENTRY_STATIC_VALID`). Each draw's class is in its slot (`raster.wesl`'s
//! `selected_is_dynamic`).
//!
//! # Materials with their own shaders
//!
//! A material vertex shader must place its vertices with `position_world_to_clip` (or
//! `mesh_position_local_to_clip`) after calling `mesh_functions::get_world_from_local` for the
//! instance, as Bevy's own do: under `VIRTUAL_SHADOW_MAP_PASS` the two pick the instance's level. A
//! shader-animated material (wind) leaves the animation out where
//! `package::virtual_shadows::raster::selected_is_dynamic()` is false: such a draw is cached.
//!
//! Opaque materials run no fragment code of their own in shadow passes: the default prepass shader
//! writes their depth. A material that may discard (alpha mask or blend) and has its own
//! `prepass_fragment_shader` must provide, under `VIRTUAL_SHADOW_MAP_PASS`, a fragment entry point
//! that returns nothing, discards as it does in the prepass, then calls
//! `package::virtual_shadows::raster::write_depth(in.position, in.world_position.xyz)`; with that
//! shader def, its usual `fragment` entry point must be left out (see `pbr_prepass.wesl`).

use core::any::TypeId;

use bevy_ecs::prelude::*;
#[cfg(test)]
use bevy_light::virtual_shadow::VirtualShadowClipmap;
#[cfg(test)]
use bevy_math::{Mat4, Vec3};
use bevy_render::{
    batching::gpu_preprocessing::{
        BatchedInstanceBuffers, BuildIndirectParametersMetadata, IndirectParametersBuffers,
        PreprocessWorkItemBuffers, ViewOutputReplication,
    },
    render_phase::ViewBinnedRenderPhases,
    render_resource::{binding_types::*, *},
    renderer::{RenderContext, RenderDevice, ViewQuery},
    texture::{CachedTexture, TextureCache},
    view::{ExtractedView, NoIndirectDrawing, ViewUniformOffset},
};

use super::{timed_compute_pass, timed_render_pass, VirtualShadowMapState, VirtualShadowUniform};
use crate::{
    BuildIndirectParametersBindGroups, MeshInputUniform, MeshUniform, PendingShadowQueues,
    PhasePreprocessBindGroups, PreprocessBindGroups, PreprocessPipelines, Shadow,
    ViewLightEntities,
};

/// Render world: the shadow view that draws the standard meshes into every clipmap level of a
/// camera's virtual shadow map.
#[derive(Component, Clone, Copy, Debug)]
pub struct VirtualShadowStandardView {
    /// The camera's render entity (it holds the [`VirtualShadowMapState`]).
    pub camera: Entity,
}

/// Render world: group 1 of the view's prepass pipelines (`raster.wesl`).
#[derive(Component)]
pub struct VirtualShadowStandardBindGroup(pub BindGroup);

/// Render world, on a camera: what the standard raster of its map needs this frame.
#[derive(Component)]
pub struct VirtualShadowStandardResources {
    cull_bind_group: BindGroup,
    /// The pass's attachment: never stored.
    target: CachedTexture,
    /// The [`VirtualShadowStandardView`].
    view: Entity,
}

/// Render world: the clipmap level and page rectangle of every output `MeshUniform` slot of the
/// shadow phase ([`INSTANCE_LEVEL_SIZE`] bytes each), written by the mesh preprocessing of the virtual
/// shadow maps' views and read by their vertex shaders. Slots of other views are left alone.
#[derive(Resource, Default)]
pub struct VirtualShadowInstanceLevels {
    buffer: Option<Buffer>,
}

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
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
            ),
        ),
    )
}

/// Group 1 of the prepass pipelines with `VIRTUAL_SHADOW_MAP_PASS` (`raster.wesl`).
pub fn virtual_shadow_raster_layout() -> BindGroupLayoutDescriptor {
    BindGroupLayoutDescriptor::new(
        "virtual_shadow_raster_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::FRAGMENT,
            (
                uniform_buffer::<VirtualShadowUniform>(false)
                    .visibility(ShaderStages::VERTEX_FRAGMENT),
                storage_buffer_read_only_sized(false, None),
                texture_storage_2d(TextureFormat::R32Uint, StorageTextureAccess::Atomic),
                storage_buffer_read_only_sized(false, None)
                    .visibility(ShaderStages::VERTEX_FRAGMENT),
                storage_buffer_sized(false, None),
            ),
        ),
    )
}

/// Bytes per slot of [`VirtualShadowInstanceLevels`] (`vec2<u32>`: the level and the pages).
const INSTANCE_LEVEL_SIZE: u64 = 8;

/// The format of the raster pass's attachment (never written: the write mask is empty).
pub(crate) const VIRTUAL_SHADOW_TARGET_FORMAT: TextureFormat = TextureFormat::R8Uint;

/// The clip space a level draws in (`raster.wesl`'s `clip_from_world_position`, before the level goes
/// into z): the level's own with y negated, so that triangles keep the winding they have in Bevy's
/// cascades (the level's clip space has texel row 0 at the top).
#[cfg(test)]
fn level_view_clip_from_light(clipmap: &VirtualShadowClipmap, index: usize) -> Mat4 {
    Mat4::from_scale(Vec3::new(1.0, -1.0, 1.0))
        * clipmap.levels[index].clip_from_light(clipmap.virtual_size)
}

/// The view's bind group, the camera's culling bind group and target, and the level buffer.
pub fn prepare_virtual_shadow_standard_resources(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    mut texture_cache: ResMut<TextureCache>,
    mut instance_levels: ResMut<VirtualShadowInstanceLevels>,
    batched_instance_buffers: Option<Res<BatchedInstanceBuffers<MeshUniform, MeshInputUniform>>>,
    cameras: Query<(Entity, &VirtualShadowMapState, Option<&ViewLightEntities>)>,
    standard_views: Query<&VirtualShadowStandardView>,
) {
    // A level and page rectangle per output slot of the shadow phase.
    let slots = batched_instance_buffers
        .as_ref()
        .and_then(|buffers| buffers.phase_instance_buffers.get(&TypeId::of::<Shadow>()))
        .map_or(0, |buffers| buffers.data_buffer.len());
    let needed = slots.max(1) as u64 * INSTANCE_LEVEL_SIZE;
    if instance_levels
        .buffer
        .as_ref()
        .is_none_or(|buffer| buffer.size() < needed)
        && !cameras.is_empty()
    {
        instance_levels.buffer = Some(device.create_buffer(&BufferDescriptor {
            label: Some("virtual_shadow_instance_levels"),
            size: needed.next_power_of_two().max(4096),
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        }));
    }

    for (camera, state, lights) in &cameras {
        let view = lights
            .into_iter()
            .flat_map(|lights| lights.lights.iter().copied())
            .find(|entity| {
                standard_views
                    .get(*entity)
                    .is_ok_and(|view| view.camera == camera)
            });
        let (Some(view), Some(uniform), Some(levels)) = (
            view,
            state.uniform_binding(),
            instance_levels.buffer.as_ref(),
        ) else {
            commands
                .entity(camera)
                .remove::<VirtualShadowStandardResources>();
            continue;
        };
        let gpu = &state.gpu;
        let cull_bind_group = device.create_bind_group(
            "virtual_shadow_cull",
            &pipeline_cache.get_bind_group_layout(&virtual_shadow_cull_layout()),
            &BindGroupEntries::sequential((
                uniform.clone(),
                gpu.render_mask.as_entire_binding(),
                gpu.standard_stats.as_entire_binding(),
                levels.as_entire_binding(),
                gpu.page_table.as_entire_binding(),
            )),
        );
        let raster_bind_group = device.create_bind_group(
            "virtual_shadow_raster",
            &pipeline_cache.get_bind_group_layout(&virtual_shadow_raster_layout()),
            &BindGroupEntries::sequential((
                uniform,
                gpu.page_table.as_entire_binding(),
                &gpu.pool_view,
                levels.as_entire_binding(),
                gpu.standard_stats.as_entire_binding(),
            )),
        );
        commands
            .entity(view)
            .insert(VirtualShadowStandardBindGroup(raster_bind_group));
        let size = state.settings.virtual_size;
        // The raster needs a target as large as its viewport (the virtual size). It is never
        // stored: memoryless on Apple GPUs.
        let target = texture_cache.get(
            &device,
            TextureDescriptor {
                label: Some("virtual_shadow_standard_target"),
                size: Extent3d {
                    width: size,
                    height: size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: VIRTUAL_SHADOW_TARGET_FORMAT,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TRANSIENT_ATTACHMENT,
                view_formats: &[],
            },
        );
        commands
            .entity(camera)
            .insert(VirtualShadowStandardResources {
                cull_bind_group,
                target,
                view,
            });
    }
}

/// Core3d, [`VirtualShadowSystems::Raster`](super::VirtualShadowSystems::Raster): culls the standard
/// meshes against every clipmap level and draws them into the camera's pages to render, in one pass.
///
/// When the levels cannot be drawn completely (pipelines still compiling, meshes or materials not
/// ready), the map is marked incomplete: the pages rendered this frame would be cached without those
/// casters, so the next frame renders every page again.
pub fn virtual_shadow_standard_raster(
    world: &World,
    view: ViewQuery<(&VirtualShadowMapState, &VirtualShadowStandardResources)>,
    standard_views: Query<(
        &ExtractedView,
        Option<&PreprocessBindGroups>,
        Option<&ViewUniformOffset>,
        Option<&ViewOutputReplication>,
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
    timers: Option<Res<super::VirtualShadowTimerState>>,
    mut ctx: RenderContext,
) {
    let (state, resources) = view.into_inner();
    let timers = timers.as_deref();
    let Ok((view, bind_groups, view_uniform_offset, replication, no_indirect_drawing)) =
        standard_views.get(resources.view)
    else {
        state.mark_incomplete();
        return;
    };
    let retained = view.retained_view_entity;
    let Some(phase) = shadow_phases.get(&retained) else {
        return;
    };
    if no_indirect_drawing {
        // Without GPU culling, the preprocessing cannot emit an instance per level.
        bevy_log::warn_once!(
            "Virtual shadow maps need GPU culling for standard meshes: they cast no shadow"
        );
        return;
    }
    let (Some(preprocess_pipelines), Some(batched_instance_buffers), Some(replication)) =
        (preprocess_pipelines, batched_instance_buffers, replication)
    else {
        state.mark_incomplete();
        return;
    };
    let Some(cull_pipeline) = preprocess_pipelines
        .gpu_virtual_shadow_culling_preprocess
        .pipeline_id
        .and_then(|id| pipeline_cache.get_compute_pipeline(id))
    else {
        state.mark_incomplete();
        return;
    };

    let mut incomplete: Option<&'static str> = None;
    if pending_shadow_queues
        .get(&retained)
        .is_some_and(|queues| !queues.current_frame.is_empty())
    {
        incomplete = Some("meshes or materials not ready");
    }
    if !phase_pipelines_ready(phase, &pipeline_cache)
        || !all_ready(batching_pipelines(&preprocess_pipelines), |id| {
            pipeline_cache.get_compute_pipeline(id).is_some()
        })
    {
        incomplete = Some("pipelines compiling");
    }
    let (Some(bind_groups), Some(view_uniform_offset)) = (bind_groups, view_uniform_offset) else {
        if !phase.is_empty() {
            state.mark_incomplete();
        }
        return;
    };
    ctx.command_encoder()
        .push_debug_group("virtual_shadow_standard");

    // Cull every instance against every level, emit one draw per level with a page to render.
    if !phase.is_empty() {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("virtual_shadow_standard_preprocess"),
                timestamp_writes: timed_compute_pass(timers, "virtual_shadow_standard_preprocess"),
            });
        pass.set_pipeline(cull_pipeline);
        pass.set_bind_group(1, &resources.cull_bind_group, &[]);
        pass.set_immediates(0, &replication.0.get().to_le_bytes());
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

    if !phase.is_empty() {
        // Indirect draw arguments from the draws emitted.
        if let Some(metadata) = &build_indirect_parameters_metadata {
            crate::run_build_indirect_parameters(
                &mut ctx,
                retained,
                build_indirect_params_bind_groups.as_deref(),
                &pipeline_cache,
                indirect_parameters_buffers.as_deref(),
                metadata,
                &preprocess_pipelines.early_phase,
                "virtual_shadow_standard_indirect_parameters",
                timed_compute_pass(timers, "virtual_shadow_standard_indirect_parameters"),
            );
        }

        // Draw: the vertex shaders place each draw in its level, the fragment shaders write the
        // pages to render.
        let mut pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("virtual_shadow_standard_raster"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &resources.target.default_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(bevy_color::LinearRgba::BLACK.into()),
                    store: StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timed_render_pass(timers, "virtual_shadow_standard_raster"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Err(err) = phase.render(&mut pass, world, resources.view) {
            bevy_log::error!("Error rendering a virtual shadow map: {err:?}");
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

/// The compute pipelines whose results the phase's draws are built from. Each of these passes is
/// skipped while its pipeline compiles, and the draws then run with what is in the buffers: without the
/// uniform allocation, for example, every batch reads its instances from the same slots, and meshes
/// cast their shadow from another instance's place.
fn batching_pipelines(pipelines: &PreprocessPipelines) -> [Option<CachedComputePipelineId>; 7] {
    let allocation = &pipelines.uniform_allocation;
    let indirect = &pipelines.early_phase;
    [
        pipelines.bin_unpacking.pipeline_id,
        allocation.local_scan.pipeline_id_local_scan,
        allocation.global_scan.pipeline_id_global_scan,
        allocation.fan.pipeline_id_fan,
        indirect.reset_indirect_batch_sets.pipeline_id,
        indirect
            .gpu_occlusion_culling_build_indexed_indirect_params
            .pipeline_id,
        indirect
            .gpu_occlusion_culling_build_non_indexed_indirect_params
            .pipeline_id,
    ]
}

/// Whether every pipeline is queued (`Some`) and `ready`.
fn all_ready<const N: usize>(
    pipelines: [Option<CachedComputePipelineId>; N],
    ready: impl Fn(CachedComputePipelineId) -> bool,
) -> bool {
    pipelines.into_iter().all(|id| id.is_some_and(&ready))
}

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
    use bevy_light::{
        virtual_shadow::{VSM_MAX_LEVELS, VSM_PAGE_SIZE},
        VirtualShadowMap,
    };
    use bevy_math::Vec2;

    /// Pages drawn while one of the batching passes is skipped would be cached with wrong instances.
    #[test]
    fn the_pages_wait_until_every_batching_pipeline_is_compiled() {
        let id = CachedComputePipelineId::new;
        let all = [Some(id(3)), Some(id(4)), Some(id(5))];
        assert!(all_ready(all, |_| true));
        assert!(!all_ready(all, |pipeline| pipeline != id(4)), "compiling");
        assert!(
            !all_ready([Some(id(3)), None], |_| true),
            "not even queued yet"
        );
    }

    /// `raster.wesl`'s `draw_depth`.
    fn draw_depth(level: u32, dynamic: bool) -> f32 {
        ((level * 2 + u32::from(dynamic)) as f32 + 0.5) / (VSM_MAX_LEVELS * 2) as f32
    }

    /// `raster.wesl`'s `draw_from_depth`.
    fn draw_from_depth(depth: f32) -> (u32, bool) {
        let code = ((depth * (VSM_MAX_LEVELS * 2) as f32) as u32).min(VSM_MAX_LEVELS * 2 - 1);
        (code >> 1, code & 1 != 0)
    }

    #[test]
    fn the_level_and_class_ride_in_the_depth_inside_the_clip_volume() {
        for level in 0..VSM_MAX_LEVELS {
            for dynamic in [false, true] {
                let depth = draw_depth(level, dynamic);
                assert!(depth > 0.0 && depth < 1.0);
                // Interpolation may move a constant depth by a few ulps.
                for nudge in [-1e-5, 0.0, 1e-5] {
                    assert_eq!(draw_from_depth(depth + nudge), (level, dynamic));
                }
            }
        }
    }

    /// `mesh_preprocess.wesl`'s `vsm_pack_slot`.
    fn pack_slot(level: u32, rect: [u32; 4], dynamic: bool) -> [u32; 2] {
        [
            level | (rect[0] << 4) | (rect[2] << 18),
            rect[1] | (rect[3] << 14) | if dynamic { 0x8000_0000 } else { 0 },
        ]
    }

    /// `raster.wesl`'s `select_instance`.
    fn unpack_slot(slot: [u32; 2], level_count: u32) -> (u32, [u32; 4], bool) {
        (
            (slot[0] & 15).min(level_count - 1),
            [
                (slot[0] >> 4) & 0x3fff,
                slot[1] & 0x3fff,
                slot[0] >> 18,
                (slot[1] >> 14) & 0x3fff,
            ],
            slot[1] & 0x8000_0000 != 0,
        )
    }

    #[test]
    fn a_slot_keeps_its_level_pages_and_class() {
        let pages = VirtualShadowMap::default().pages_per_side();
        for (level, rect, dynamic) in [
            (0, [0, 0, 0, 0], false),
            (15, [0, 0, pages - 1, pages - 1], true),
            (7, [3, pages - 2, 9, pages - 1], false),
            (12, [16383, 16383, 16383, 16383], true),
        ] {
            assert_eq!(
                unpack_slot(pack_slot(level, rect, dynamic), 16),
                (level, rect, dynamic)
            );
        }
    }

    /// `raster.wesl`'s `clip_distances`, from a level's clip position.
    fn clip_distances(clip: Vec2, size: u32, pages: [u32; 4]) -> [f32; 4] {
        let texel = Vec2::new(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5) * size as f32;
        let page = VSM_PAGE_SIZE as f32;
        let lo = Vec2::new(pages[0] as f32, pages[1] as f32) * page;
        let hi = Vec2::new(pages[2] as f32 + 1.0, pages[3] as f32 + 1.0) * page;
        [
            texel.x - lo.x,
            hi.x - texel.x,
            texel.y - lo.y,
            hi.y - texel.y,
        ]
    }

    #[test]
    fn a_draw_is_clipped_to_the_texels_of_its_pages() {
        let settings = VirtualShadowMap::default();
        let camera = Vec3::new(-3.0, 1.0, 2.0);
        let map = VirtualShadowClipmap::new(&settings, Mat4::IDENTITY, camera, None);
        let size = map.virtual_size;
        let page = VSM_PAGE_SIZE;
        let pages = [3, 10, 4, 12];
        let level = &map.levels[5];
        let clip_from_light = level.clip_from_light(size);
        // The clip position of the centre of a virtual texel.
        let clip_at = |texel: (u32, u32)| {
            let xy = level.origin()
                + (Vec2::new(texel.0 as f32, texel.1 as f32) + 0.5) * level.texel_size;
            (clip_from_light * xy.extend(camera.z).extend(1.0))
                .truncate()
                .truncate()
        };
        let inside = |texel| {
            clip_distances(clip_at(texel), size, pages)
                .iter()
                .all(|d| *d > 0.0)
        };
        // The first and last texels of the rectangle are drawn, their neighbours outside are not.
        assert!(inside((3 * page, 10 * page)));
        assert!(inside((5 * page - 1, 13 * page - 1)));
        assert!(!inside((3 * page - 1, 10 * page)));
        assert!(!inside((3 * page, 10 * page - 1)));
        assert!(!inside((5 * page, 11 * page)));
        assert!(!inside((4 * page, 13 * page)));
    }

    #[test]
    fn a_level_writes_the_texel_the_level_samples() {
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
    fn a_level_keeps_the_orientation_of_cascades() {
        let map = VirtualShadowClipmap::new(
            &VirtualShadowMap::default(),
            Mat4::IDENTITY,
            Vec3::ZERO,
            None,
        );
        let view = level_view_clip_from_light(&map, 2);
        // Cascades scale light-space x and y by positive factors: triangles keep their winding, so
        // the same faces are culled.
        assert!(view.x_axis.x > 0.0 && view.y_axis.y > 0.0);
    }

    /// `mesh_preprocess.wesl`'s `vsm_rows_box`: the box (`x0, y0, x1, y1`) of the set cells of rows
    /// `r0..=r1`, `None` without any.
    fn rows_box(rows: &[u32], r0: usize, r1: usize) -> Option<[u32; 4]> {
        let mut mask = 0;
        let (mut y0, mut y1) = (u32::MAX, 0);
        for (y, &row) in rows.iter().enumerate().take(r1 + 1).skip(r0) {
            if row != 0 {
                mask |= row;
                y0 = y0.min(y as u32);
                y1 = y1.max(y as u32);
            }
        }
        (mask != 0).then(|| [mask.trailing_zeros(), y0, 31 - mask.leading_zeros(), y1])
    }

    fn area(b: [u32; 4]) -> u32 {
        (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    }

    /// `vsm_best_split`: the split along a row with the least total area.
    fn best_split(rows: &[u32]) -> Option<(u32, [u32; 4], [u32; 4])> {
        (1..rows.len())
            .filter_map(|k| {
                let top = rows_box(rows, 0, k - 1)?;
                let bottom = rows_box(rows, k, rows.len() - 1)?;
                Some((area(top) + area(bottom), top, bottom))
            })
            .min_by_key(|(a, _, _)| *a)
    }

    #[test]
    fn an_l_of_edge_strips_splits_into_two_thin_boxes() {
        // 16 x 16 cells: the top row and the left column set (a camera moving diagonally).
        let mut rows = vec![0b1u32; 16];
        rows[0] = 0xffff;
        let bounds = rows_box(&rows, 0, 15).unwrap();
        assert_eq!(area(bounds), 256);
        let (split, top, rest) = best_split(&rows).unwrap();
        assert_eq!((top, rest), ([0, 0, 15, 0], [0, 1, 0, 15]));
        assert_eq!(split, 16 + 15);
        // Worth a second draw: at most half the bounding box.
        assert!(split * 2 <= area(bounds));
    }

    #[test]
    fn a_compact_block_keeps_one_box() {
        let rows = [0, 0b0110, 0b0110, 0];
        let bounds = rows_box(&rows, 0, 3).unwrap();
        assert_eq!(bounds, [1, 1, 2, 2]);
        let (split, _, _) = best_split(&rows).unwrap();
        assert!(split * 2 > area(bounds));
    }
}
