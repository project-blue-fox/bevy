use super::{
    instance_manager::InstanceManager,
    pipelines::MeshletPipelines,
    raster_bins::MeshletRasterBins,
    requests::RequestClass,
    resource_manager::{MeshletViewBindGroups, MeshletViewResources, ResourceManager},
    MeshletLodError,
};
use crate::{
    CachedShadowView, ExtractedPointLight, KeptShadowView, LightEntity, ShadowView,
    ViewLightEntities,
};
use bevy_camera::{MainPassResolutionOverride, Viewport};
use bevy_color::LinearRgba;
use bevy_core_pipeline::prepass::PreviousViewUniformOffset;
use bevy_diagnostic::FrameCount;
use bevy_ecs::{entity::EntityHashSet, prelude::*};
use bevy_math::UVec2;
use bevy_render::{
    camera::ExtractedCamera,
    diagnostic::RecordDiagnostics,
    render_resource::*,
    renderer::{RenderContext, ViewQuery},
    view::{ViewDepthStencilTexture, ViewUniformOffset},
};

///
/// Rasterize meshlets into a depth buffer, and optional visibility buffer + material depth buffer for shading passes.
///
/// Each view takes five passes before its resolves, a view without occlusion culling three (see
/// [`cull_and_raster_view`]).
pub fn meshlet_visibility_buffer_raster(
    world: &World,
    view: ViewQuery<(
        &ExtractedCamera,
        &ViewDepthStencilTexture,
        &ViewUniformOffset,
        &PreviousViewUniformOffset,
        &MeshletViewBindGroups,
        &MeshletViewResources,
        Option<&ViewLightEntities>,
        Option<&MainPassResolutionOverride>,
    )>,
    view_light_query: Query<
        (
            Entity,
            &ShadowView,
            &LightEntity,
            &ViewUniformOffset,
            &PreviousViewUniformOffset,
            &MeshletViewBindGroups,
            &MeshletViewResources,
            Has<KeptShadowView>,
        ),
        Without<CachedShadowView>,
    >,
    // The point and spot lights of the views above, for their range.
    lights: Query<&ExtractedPointLight>,
    frame: Res<FrameCount>,
    // The kept point shadow faces rasterized this frame: they are shared by all cameras, and one
    // draw is enough.
    mut drawn_kept_views: Local<(u32, EntityHashSet)>,
    resource_manager: Res<ResourceManager>,
    lod_error: Res<MeshletLodError>,
    timers: Option<Res<crate::virtual_shadows::VirtualShadowTimerState>>,
    mut ctx: RenderContext,
) {
    let (
        camera,
        view_depth,
        view_offset,
        previous_view_offset,
        meshlet_view_bind_groups,
        meshlet_view_resources,
        view_light_entities,
        resolution_override,
    ) = view.into_inner();
    // The visibility buffer (and the raster's dummy target) is sized to the main pass, so it takes the
    // camera's viewport only without an override; the view's depth and the material depth are full
    // size and take the main pass's part of them.
    let sized_viewport = if resolution_override.is_some() {
        None
    } else {
        camera.viewport.clone()
    };
    let depth_viewport =
        Viewport::from_viewport_and_override(camera.viewport.as_ref(), resolution_override);

    let Some((
        clear_visibility_buffer_pipeline,
        clear_visibility_buffer_shadow_view_pipeline,
        first_instance_cull_pipeline,
        second_instance_cull_pipeline,
        first_bvh_cull_pipeline,
        second_bvh_cull_pipeline,
        first_meshlet_cull_pipeline,
        second_meshlet_cull_pipeline,
        downsample_depth_first_pipeline,
        downsample_depth_second_pipeline,
        downsample_depth_first_shadow_view_pipeline,
        downsample_depth_second_shadow_view_pipeline,
        visibility_buffer_software_raster_pipeline,
        visibility_buffer_software_raster_shadow_view_pipeline,
        visibility_buffer_hardware_raster_pipeline,
        visibility_buffer_hardware_raster_shadow_view_pipeline,
        visibility_buffer_hardware_raster_shadow_view_unclipped_pipeline,
        resolve_depth_pipeline,
        resolve_depth_shadow_view_pipeline,
        resolve_material_depth_pipeline,
        remap_1d_to_2d_dispatch_pipeline,
        fill_counts_pipeline,
    )) = MeshletPipelines::get(world)
    else {
        return;
    };
    let Some((
        no_occlusion_instance_cull_pipeline,
        no_occlusion_bvh_cull_pipeline,
        no_occlusion_meshlet_cull_pipeline,
    )) = MeshletPipelines::no_occlusion_cull(world)
    else {
        return;
    };

    let max_compute_workgroups_per_dimension = ctx
        .render_device()
        .limits()
        .max_compute_workgroups_per_dimension;
    // One threshold for every cull pass of the frame (`MeshletLodError`), as the immediates' bits.
    let lod_error = lod_error.pixels.to_bits();

    // The masked raster bins. A bin whose pipeline is missing draws nothing this frame.
    let camera_masked_bins = masked_bins(
        world,
        meshlet_view_resources,
        meshlet_view_bind_groups,
        MaskedBinView::Camera,
    );

    let diagnostics = ctx.diagnostic_recorder();
    let diagnostics = diagnostics.as_deref();

    ctx.command_encoder()
        .push_debug_group("meshlet_visibility_buffer_raster");
    let time_span =
        diagnostics.time_span(ctx.command_encoder(), "meshlet_visibility_buffer_raster");

    ctx.command_encoder().clear_buffer(
        &resource_manager.visibility_buffer_raster_cluster_prev_counts,
        0,
        None,
    );

    cull_and_raster_view(
        &mut ctx,
        &ViewChainPipelines {
            clear_visibility_buffer: clear_visibility_buffer_pipeline,
            first_instance_cull: first_instance_cull_pipeline,
            second_instance_cull: second_instance_cull_pipeline,
            first_bvh_cull: first_bvh_cull_pipeline,
            second_bvh_cull: second_bvh_cull_pipeline,
            first_meshlet_cull: first_meshlet_cull_pipeline,
            second_meshlet_cull: second_meshlet_cull_pipeline,
            remap_1d_to_2d: remap_1d_to_2d_dispatch_pipeline,
            software_raster: visibility_buffer_software_raster_pipeline,
            hardware_raster: visibility_buffer_hardware_raster_pipeline,
            fill_counts: fill_counts_pipeline,
            downsample_depth_first: downsample_depth_first_pipeline,
            downsample_depth_second: downsample_depth_second_pipeline,
            masked_bins: camera_masked_bins.as_ref(),
        },
        meshlet_view_bind_groups,
        meshlet_view_resources,
        view_offset,
        previous_view_offset,
        sized_viewport.as_ref(),
        max_compute_workgroups_per_dimension,
        lod_error,
        resource_manager
            .capacity
            .request_immediates(RequestClass::Camera),
        NO_RANGE,
        None,
    );

    resolve_depth(
        &mut ctx,
        view_depth.get_attachment(StoreOp::Store),
        meshlet_view_bind_groups,
        resolve_depth_pipeline,
        depth_viewport.as_ref(),
        None,
    );
    resolve_material_depth(
        &mut ctx,
        meshlet_view_resources,
        meshlet_view_bind_groups,
        resolve_material_depth_pipeline,
        MeshletPipelines::resolve_material_depth_stand_in_groups(world),
        depth_viewport.as_ref(),
    );
    classify_material_tiles(
        &mut ctx,
        meshlet_view_resources,
        meshlet_view_bind_groups,
        MeshletPipelines::material_tiles(world),
        view_offset,
    );
    ctx.command_encoder().pop_debug_group();
    time_span.end(ctx.command_encoder());

    for (
        shadow_view_entity,
        shadow_view,
        light_type,
        view_offset,
        previous_view_offset,
        meshlet_view_bind_groups,
        meshlet_view_resources,
        kept,
    ) in view_light_query.iter()
    {
        if kept {
            if drawn_kept_views.0 != frame.0 {
                drawn_kept_views.0 = frame.0;
                drawn_kept_views.1.clear();
            }
            if !drawn_kept_views.1.insert(shadow_view_entity) {
                continue;
            }
        }
        // Directional light cascades belong to one camera: rasterize only this camera's own.
        // TODO: Point and spot light shadow views are shared, and still rasterized once per camera.
        if let LightEntity::Directional { .. } = light_type
            && !view_light_entities
                .is_some_and(|lights| lights.lights.contains(&shadow_view_entity))
        {
            continue;
        }

        let (shadow_visibility_buffer_hardware_raster_pipeline, masked_bin_view) =
            if let LightEntity::Directional { .. } = light_type {
                (
                    visibility_buffer_hardware_raster_shadow_view_unclipped_pipeline,
                    MaskedBinView::ShadowUnclipped,
                )
            } else {
                (
                    visibility_buffer_hardware_raster_shadow_view_pipeline,
                    MaskedBinView::Shadow,
                )
            };
        // Masked casters draw through their bins' depth-only pipelines (P5a.3).
        let shadow_masked_bins = masked_bins(
            world,
            meshlet_view_resources,
            meshlet_view_bind_groups,
            masked_bin_view,
        );

        ctx.command_encoder().push_debug_group(&format!(
            "meshlet_visibility_buffer_raster: {}",
            shadow_view.pass_name
        ));
        let time_span_shadow =
            diagnostics.time_span(ctx.command_encoder(), shadow_view.pass_name.clone());
        // GPU timers (benchmarks): a directional light's cascade from its first cull pass to its
        // depth resolve.
        let timers = timers.as_deref();
        let cascade_span = match light_type {
            LightEntity::Directional { .. } => timers.and_then(|t| t.span("cascade_meshlet")),
            _ => None,
        };

        // Views without occlusion culling run only the first pass, with these pipelines.
        let (first_instance_cull, first_bvh_cull, first_meshlet_cull) =
            if meshlet_view_resources.occlusion_culling() {
                (
                    first_instance_cull_pipeline,
                    first_bvh_cull_pipeline,
                    first_meshlet_cull_pipeline,
                )
            } else {
                (
                    no_occlusion_instance_cull_pipeline,
                    no_occlusion_bvh_cull_pipeline,
                    no_occlusion_meshlet_cull_pipeline,
                )
            };

        cull_and_raster_view(
            &mut ctx,
            &ViewChainPipelines {
                clear_visibility_buffer: clear_visibility_buffer_shadow_view_pipeline,
                first_instance_cull,
                second_instance_cull: second_instance_cull_pipeline,
                first_bvh_cull,
                second_bvh_cull: second_bvh_cull_pipeline,
                first_meshlet_cull,
                second_meshlet_cull: second_meshlet_cull_pipeline,
                remap_1d_to_2d: remap_1d_to_2d_dispatch_pipeline,
                software_raster: visibility_buffer_software_raster_shadow_view_pipeline,
                hardware_raster: shadow_visibility_buffer_hardware_raster_pipeline,
                fill_counts: fill_counts_pipeline,
                downsample_depth_first: downsample_depth_first_shadow_view_pipeline,
                downsample_depth_second: downsample_depth_second_shadow_view_pipeline,
                masked_bins: shadow_masked_bins.as_ref(),
            },
            meshlet_view_bind_groups,
            meshlet_view_resources,
            view_offset,
            previous_view_offset,
            None,
            max_compute_workgroups_per_dimension,
            lod_error,
            resource_manager.capacity.request_immediates(
                if let LightEntity::Directional { .. } = light_type {
                    RequestClass::Sun
                } else {
                    RequestClass::OtherShadows
                },
            ),
            shadow_range(light_type, &lights),
            timers.and_then(|t| t.span_begin_compute(cascade_span)),
        );

        resolve_depth(
            &mut ctx,
            shadow_view.depth_attachment.get_attachment(StoreOp::Store),
            meshlet_view_bind_groups,
            resolve_depth_shadow_view_pipeline,
            camera.viewport.as_ref(),
            timers.and_then(|t| t.span_end_render(cascade_span)),
        );
        ctx.command_encoder().pop_debug_group();
        time_span_shadow.end(ctx.command_encoder());
    }
}

/// Whether the meshlets of this frame can draw into point and spot light shadow views.
pub(crate) fn shadow_views_ready(world: &World) -> bool {
    if world
        .get_resource::<InstanceManager>()
        .is_none_or(|instances| instances.scene_instance_count == 0)
    {
        return true;
    }
    MeshletPipelines::get(world).is_some()
        && MeshletPipelines::no_occlusion_cull(world).is_some()
        && world
            .get_resource::<MeshletRasterBins>()
            .zip(world.get_resource::<PipelineCache>())
            .is_some_and(|(bins, cache)| bins.shadow_pipelines_ready(cache))
}

/// The pipelines of one view's cull and raster chain (camera or shadow view).
struct ViewChainPipelines<'a> {
    clear_visibility_buffer: &'a ComputePipeline,
    first_instance_cull: &'a ComputePipeline,
    second_instance_cull: &'a ComputePipeline,
    first_bvh_cull: &'a ComputePipeline,
    second_bvh_cull: &'a ComputePipeline,
    first_meshlet_cull: &'a ComputePipeline,
    second_meshlet_cull: &'a ComputePipeline,
    remap_1d_to_2d: Option<&'a ComputePipeline>,
    software_raster: &'a ComputePipeline,
    hardware_raster: &'a RenderPipeline,
    fill_counts: &'a ComputePipeline,
    downsample_depth_first: &'a ComputePipeline,
    downsample_depth_second: &'a ComputePipeline,
    /// The masked raster bins, for views that draw them.
    masked_bins: Option<&'a MaskedBins<'a>>,
}

/// What a view needs to draw its masked raster bins (`raster_bins.rs`).
struct MaskedBins<'a> {
    reserve: &'a ComputePipeline,
    scatter: &'a ComputePipeline,
    /// Group 0 of the bins' raster pipelines.
    raster_bind_group: &'a BindGroup,
    /// Bin 1 and up.
    bins: Vec<MaskedBin<'a>>,
}

/// Which of a masked bin's rasters a view draws with.
#[derive(Clone, Copy)]
enum MaskedBinView {
    Camera,
    /// Point and spot light shadow views: depth only.
    Shadow,
    /// Directional cascades: depth only, `unclipped_depth`.
    ShadowUnclipped,
}

/// What `view` needs to draw the masked raster bins, `None` if it draws none.
fn masked_bins<'a>(
    world: &'a World,
    view_resources: &MeshletViewResources,
    view_bind_groups: &'a MeshletViewBindGroups,
    kind: MaskedBinView,
) -> Option<MaskedBins<'a>> {
    if !view_resources.draws_masked_bins() {
        return None;
    }
    let (reserve, scatter) = MeshletPipelines::raster_bins(world)?;
    let raster_bind_group = view_bind_groups.visibility_buffer_masked_raster.as_ref()?;
    let bins = world.get_resource::<MeshletRasterBins>()?;
    let cache = world.get_resource::<PipelineCache>()?;
    Some(MaskedBins {
        reserve,
        scatter,
        raster_bind_group,
        bins: bins
            .bins
            .iter()
            .map(|bin| {
                let pipelines = &bin.pipelines;
                let (hardware, software) = match kind {
                    MaskedBinView::Camera => (pipelines.hardware, pipelines.software),
                    MaskedBinView::Shadow => (pipelines.shadow_hardware, pipelines.shadow_software),
                    MaskedBinView::ShadowUnclipped => (
                        pipelines.shadow_hardware_unclipped,
                        pipelines.shadow_software,
                    ),
                };
                MaskedBin {
                    hardware: cache.get_render_pipeline(hardware),
                    software: cache.get_compute_pipeline(software),
                    material_bind_group: &bin.bind_group,
                }
            })
            .collect(),
    })
}

/// One masked raster bin's pipelines (if compiled) and material bind group.
struct MaskedBin<'a> {
    hardware: Option<&'a RenderPipeline>,
    software: Option<&'a ComputePipeline>,
    material_bind_group: &'a BindGroup,
}

/// Records one view's chain up to (not including) the resolve passes in five passes:
///
/// 1. compute `meshlet_first_cull_and_sw_raster`: clear visibility buffer, first instance cull,
///    every BVH level, first cluster cull (+ remap), first software raster;
/// 2. render `raster_hardware_first`;
/// 3. compute `meshlet_second_cull_and_sw_raster`: fill counts, depth pyramid, second instance
///    cull, every BVH level, second cluster cull (+ remap), second software raster;
/// 4. render `raster_hardware_second`;
/// 5. compute `meshlet_fill_counts_and_depth_pyramid`: fill counts, depth pyramid for the next
///    frame.
///
/// The dispatches and their order are the same as with one pass per step. WebGPU gives every
/// dispatch of a compute pass its own usage scope, so wgpu inserts the barriers between dependent
/// dispatches inside a pass (on Metal: one serial compute encoder, ordered by hazard tracking).
/// What goes away are the encoder boundaries, which cost an idle gap each on Metal. The end
/// pyramid now runs before the resolve passes instead of after them: both only read the
/// visibility buffer, and the resolves do not bind the pyramid.
///
/// A view without occlusion culling (see [`MeshletViewResources::occlusion_culling`]) defers
/// nothing to a second pass, so it takes only passes 1 and 2 and then a compute
/// `meshlet_fill_counts` pass: the next view's clusters must land after this view's in the shared
/// raster cluster buffer.
/// The range of a view that culls no instance by distance: a camera, or a directional light.
const NO_RANGE: f32 = 0.0;

/// How far the light of a shadow view reaches, in metres. Nothing farther from it can cast a shadow
/// on what it lights: its projection has no far plane, so the instance cull needs the distance.
fn shadow_range(light: &LightEntity, lights: &Query<&ExtractedPointLight>) -> f32 {
    match light {
        LightEntity::Point { light_entity, .. } | LightEntity::Spot { light_entity } => lights
            .get(*light_entity)
            .map_or(NO_RANGE, |light| light.range),
        LightEntity::Directional { .. } => NO_RANGE,
    }
}

fn cull_and_raster_view(
    ctx: &mut RenderContext,
    pipelines: &ViewChainPipelines,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    meshlet_view_resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
    previous_view_offset: &PreviousViewUniformOffset,
    viewport: Option<&Viewport>,
    max_compute_workgroups_per_dimension: u32,
    lod_error: u32,
    requests: [u32; 2],
    range: f32,
    first_pass_timestamp_writes: Option<ComputePassTimestampWrites>,
) {
    ctx.command_encoder().push_debug_group("meshlet_first_pass");
    {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("meshlet_first_cull_and_sw_raster"),
                timestamp_writes: first_pass_timestamp_writes,
            });
        clear_visibility_buffer(
            &mut pass,
            &meshlet_view_bind_groups.clear_visibility_buffer,
            pipelines.clear_visibility_buffer,
            meshlet_view_resources.view_size,
        );
        first_cull(
            &mut pass,
            pipelines,
            meshlet_view_bind_groups,
            meshlet_view_resources,
            view_offset,
            previous_view_offset,
            max_compute_workgroups_per_dimension,
            lod_error,
            requests,
            range,
        );
        reserve_and_scatter_raster_bins(
            &mut pass,
            pipelines.masked_bins,
            meshlet_view_bind_groups,
            meshlet_view_resources,
            max_compute_workgroups_per_dimension,
        );
        software_raster(
            &mut pass,
            "raster_software_first",
            pipelines.software_raster,
            meshlet_view_bind_groups,
            meshlet_view_resources,
            view_offset,
        );
        masked_software_raster(
            &mut pass,
            pipelines.masked_bins,
            meshlet_view_resources,
            view_offset,
        );
    }
    hardware_raster(
        ctx,
        "raster_hardware_first",
        pipelines.hardware_raster,
        pipelines.masked_bins,
        meshlet_view_bind_groups,
        meshlet_view_resources,
        view_offset,
        viewport,
    );
    ctx.command_encoder().pop_debug_group();

    if !meshlet_view_resources.occlusion_culling() {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("meshlet_fill_counts"),
                timestamp_writes: None,
            });
        fill_counts(&mut pass, pipelines.fill_counts, meshlet_view_bind_groups);
        return;
    }

    ctx.command_encoder()
        .push_debug_group("meshlet_second_pass");
    {
        let mut pass = ctx
            .command_encoder()
            .begin_compute_pass(&ComputePassDescriptor {
                label: Some("meshlet_second_cull_and_sw_raster"),
                timestamp_writes: None,
            });
        fill_counts(&mut pass, pipelines.fill_counts, meshlet_view_bind_groups);
        downsample_depth(
            &mut pass,
            pipelines,
            meshlet_view_bind_groups,
            meshlet_view_resources,
        );
        second_cull(
            &mut pass,
            pipelines,
            meshlet_view_bind_groups,
            meshlet_view_resources,
            view_offset,
            previous_view_offset,
            max_compute_workgroups_per_dimension,
            lod_error,
            requests,
        );
        reserve_and_scatter_raster_bins(
            &mut pass,
            pipelines.masked_bins,
            meshlet_view_bind_groups,
            meshlet_view_resources,
            max_compute_workgroups_per_dimension,
        );
        software_raster(
            &mut pass,
            "raster_software_second",
            pipelines.software_raster,
            meshlet_view_bind_groups,
            meshlet_view_resources,
            view_offset,
        );
        masked_software_raster(
            &mut pass,
            pipelines.masked_bins,
            meshlet_view_resources,
            view_offset,
        );
    }
    hardware_raster(
        ctx,
        "raster_hardware_second",
        pipelines.hardware_raster,
        pipelines.masked_bins,
        meshlet_view_bind_groups,
        meshlet_view_resources,
        view_offset,
        viewport,
    );
    ctx.command_encoder().pop_debug_group();

    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("meshlet_fill_counts_and_depth_pyramid"),
            timestamp_writes: None,
        });
    fill_counts(&mut pass, pipelines.fill_counts, meshlet_view_bind_groups);
    downsample_depth(
        &mut pass,
        pipelines,
        meshlet_view_bind_groups,
        meshlet_view_resources,
    );
}

// TODO: Replace this with vkCmdClearColorImage once wgpu supports it
fn clear_visibility_buffer(
    pass: &mut ComputePass,
    clear_visibility_buffer_bind_group: &BindGroup,
    clear_visibility_buffer_pipeline: &ComputePipeline,
    view_size: UVec2,
) {
    pass.push_debug_group("clear_visibility_buffer");
    pass.set_pipeline(clear_visibility_buffer_pipeline);
    pass.set_immediates(0, bytemuck::bytes_of(&view_size));
    pass.set_bind_group(0, clear_visibility_buffer_bind_group, &[]);
    pass.dispatch_workgroups(view_size.x.div_ceil(16), view_size.y.div_ceil(16), 1);
    pass.pop_debug_group();
}

fn first_cull(
    pass: &mut ComputePass,
    pipelines: &ViewChainPipelines,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    meshlet_view_resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
    previous_view_offset: &PreviousViewUniformOffset,
    max_compute_workgroups_per_dimension: u32,
    lod_error: u32,
    requests: [u32; 2],
    range: f32,
) {
    pass.push_debug_group("meshlet_first_instance_cull");
    set_cull_state(
        pass,
        &meshlet_view_bind_groups.first_instance_cull,
        view_offset,
        previous_view_offset,
        pipelines.first_instance_cull,
        &[
            meshlet_view_resources.scene_instance_count,
            max_compute_workgroups_per_dimension,
            0,
            range.to_bits(),
        ],
    );
    let (x, y) = cull_dispatch_2d(
        meshlet_view_resources.scene_instance_count.div_ceil(128),
        max_compute_workgroups_per_dimension,
    );
    pass.dispatch_workgroups(x, y, 1);
    // The instances compute passes wrote (`instance_producers.rs`).
    for gpu in &meshlet_view_resources.gpu_instances {
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[
                gpu.slots,
                max_compute_workgroups_per_dimension,
                gpu.first_instance,
                range.to_bits(),
            ]),
        );
        pass.dispatch_workgroups_indirect(&gpu.dispatch_args, 0);
    }
    pass.pop_debug_group();

    pass.push_debug_group("meshlet_first_bvh_cull");
    // Level L dispatches from slot L of its dispatch buffer and appends to slot L + 1 of the other,
    // so nothing has to be cleared between levels. Each level reads as indirect arguments what
    // the previous dispatch of this pass wrote as storage; the dispatch's own usage scope orders it.
    let mut ping = true;
    for level in 0..meshlet_view_resources.max_bvh_depth {
        set_cull_state(
            pass,
            if ping {
                &meshlet_view_bind_groups.first_bvh_cull_ping
            } else {
                &meshlet_view_bind_groups.first_bvh_cull_pong
            },
            view_offset,
            previous_view_offset,
            pipelines.first_bvh_cull,
            &[
                ping as u32,
                meshlet_view_resources.rightmost_slot,
                level,
                max_compute_workgroups_per_dimension,
                lod_error,
                requests[0],
                requests[1],
            ],
        );
        pass.dispatch_workgroups_indirect(
            if ping {
                &meshlet_view_resources.first_bvh_cull_dispatch_front
            } else {
                &meshlet_view_resources.first_bvh_cull_dispatch_back
            },
            level as u64 * size_of::<DispatchIndirectArgs>() as u64,
        );
        ping = !ping;
    }
    pass.pop_debug_group();

    pass.push_debug_group("meshlet_first_meshlet_cull");
    set_cull_state(
        pass,
        &meshlet_view_bind_groups.first_meshlet_cull,
        view_offset,
        previous_view_offset,
        pipelines.first_meshlet_cull,
        &[
            meshlet_view_resources.rightmost_slot,
            meshlet_view_resources.masked_staging_slots,
            max_compute_workgroups_per_dimension,
            lod_error,
        ],
    );
    pass.dispatch_workgroups_indirect(&meshlet_view_resources.front_meshlet_cull_dispatch, 0);
    remap_1d_to_2d(
        pass,
        pipelines.remap_1d_to_2d,
        meshlet_view_bind_groups.remap_1d_to_2d_dispatch.as_ref(),
        max_compute_workgroups_per_dimension,
    );
    pass.pop_debug_group();
}

fn second_cull(
    pass: &mut ComputePass,
    pipelines: &ViewChainPipelines,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    meshlet_view_resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
    previous_view_offset: &PreviousViewUniformOffset,
    max_compute_workgroups_per_dimension: u32,
    lod_error: u32,
    requests: [u32; 2],
) {
    pass.push_debug_group("meshlet_second_instance_cull");
    set_cull_state(
        pass,
        &meshlet_view_bind_groups.second_instance_cull,
        view_offset,
        previous_view_offset,
        pipelines.second_instance_cull,
        &[
            meshlet_view_resources.scene_instance_count,
            max_compute_workgroups_per_dimension,
            0,
            NO_RANGE.to_bits(),
        ],
    );
    pass.dispatch_workgroups_indirect(&meshlet_view_resources.second_pass_dispatch, 0);
    pass.pop_debug_group();

    pass.push_debug_group("meshlet_second_bvh_cull");
    // Level L dispatches from slot L of its dispatch buffer and appends to slot L + 1 of the other,
    // so nothing has to be cleared between levels.
    let mut ping = true;
    for level in 0..meshlet_view_resources.max_bvh_depth {
        set_cull_state(
            pass,
            if ping {
                &meshlet_view_bind_groups.second_bvh_cull_ping
            } else {
                &meshlet_view_bind_groups.second_bvh_cull_pong
            },
            view_offset,
            previous_view_offset,
            pipelines.second_bvh_cull,
            &[
                ping as u32,
                meshlet_view_resources.rightmost_slot,
                level,
                max_compute_workgroups_per_dimension,
                lod_error,
                requests[0],
                requests[1],
            ],
        );
        pass.dispatch_workgroups_indirect(
            if ping {
                &meshlet_view_resources.second_bvh_cull_dispatch_front
            } else {
                &meshlet_view_resources.second_bvh_cull_dispatch_back
            },
            level as u64 * size_of::<DispatchIndirectArgs>() as u64,
        );
        ping = !ping;
    }
    pass.pop_debug_group();

    pass.push_debug_group("meshlet_second_meshlet_cull");
    set_cull_state(
        pass,
        &meshlet_view_bind_groups.second_meshlet_cull,
        view_offset,
        previous_view_offset,
        pipelines.second_meshlet_cull,
        &[
            meshlet_view_resources.rightmost_slot,
            meshlet_view_resources.masked_staging_slots,
            max_compute_workgroups_per_dimension,
            lod_error,
        ],
    );
    pass.dispatch_workgroups_indirect(&meshlet_view_resources.back_meshlet_cull_dispatch, 0);
    remap_1d_to_2d(
        pass,
        pipelines.remap_1d_to_2d,
        meshlet_view_bind_groups.remap_1d_to_2d_dispatch.as_ref(),
        max_compute_workgroups_per_dimension,
    );
    pass.pop_debug_group();
}

/// The workgroups of a cull dispatch of `workgroups` workgroups: rows of `width` (the device's
/// `max_compute_workgroups_per_dimension`) past the limit, as the cull shaders write their indirect
/// arguments (`cull_shared.wesl`).
fn cull_dispatch_2d(workgroups: u32, width: u32) -> (u32, u32) {
    (workgroups.min(width), workgroups.div_ceil(width))
}

/// Sets a cull pipeline, its bind group and its immediates. Every step of a merged pass sets its
/// own immediates after its pipeline: wgpu's check for set immediates covers the whole pass, so a
/// step that relied on them would silently read the previous step's values.
fn set_cull_state(
    pass: &mut ComputePass,
    bind_group: &BindGroup,
    view_offset: &ViewUniformOffset,
    previous_view_offset: &PreviousViewUniformOffset,
    pipeline: &ComputePipeline,
    immediates: &[u32],
) {
    pass.set_pipeline(pipeline);
    pass.set_bind_group(
        0,
        bind_group,
        &[view_offset.offset, previous_view_offset.offset],
    );
    pass.set_immediates(0, bytemuck::cast_slice(immediates));
}

fn remap_1d_to_2d(
    pass: &mut ComputePass,
    pipeline: Option<&ComputePipeline>,
    bind_group: Option<&BindGroup>,
    max_compute_workgroups_per_dimension: u32,
) {
    if let (Some(pipeline), Some(bind_group)) = (pipeline, bind_group) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        // The shader's only immediate. Not set, it read what the cluster cull pass had set (the
        // rightmost slot, so no dispatch was ever remapped) or zero (always remapped), depending
        // on the backend.
        pass.set_immediates(0, &max_compute_workgroups_per_dimension.to_le_bytes());
        pass.dispatch_workgroups(1, 1, 1);
    }
}

fn software_raster(
    pass: &mut ComputePass,
    label: &str,
    pipeline: &ComputePipeline,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    meshlet_view_resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
) {
    pass.push_debug_group(label);
    pass.set_pipeline(pipeline);
    pass.set_bind_group(
        0,
        &meshlet_view_bind_groups.visibility_buffer_raster,
        &[view_offset.offset],
    );
    pass.dispatch_workgroups_indirect(
        &meshlet_view_resources.visibility_buffer_software_raster_indirect_args,
        0,
    );
    pass.pop_debug_group();
}

/// The masked bins' software rasters (each its mask shader's compute entry point and material bind
/// group), after the opaque software raster: the same `textureAtomicMax`, so the order does not
/// change the result.
fn masked_software_raster(
    pass: &mut ComputePass,
    masked_bins: Option<&MaskedBins>,
    meshlet_view_resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
) {
    let Some(masked_bins) = masked_bins else {
        return;
    };
    pass.push_debug_group("raster_software_masked");
    for (bin, masked_bin) in (1u32..).zip(&masked_bins.bins) {
        let Some(bin_pipeline) = masked_bin.software else {
            continue;
        };
        pass.set_pipeline(bin_pipeline);
        pass.set_immediates(
            0,
            bytemuck::cast_slice(&[meshlet_view_resources.rightmost_slot, bin]),
        );
        pass.set_bind_group(0, masked_bins.raster_bind_group, &[view_offset.offset]);
        pass.set_bind_group(1, masked_bin.material_bind_group, &[]);
        pass.dispatch_workgroups_indirect(
            &meshlet_view_resources.masked_software_raster_indirect_args,
            bin as u64 * size_of::<DispatchIndirectArgs>() as u64,
        );
    }
    pass.pop_debug_group();
}

fn hardware_raster(
    ctx: &mut RenderContext,
    label: &'static str,
    pipeline: &RenderPipeline,
    masked_bins: Option<&MaskedBins>,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    meshlet_view_resources: &MeshletViewResources,
    view_offset: &ViewUniformOffset,
    viewport: Option<&Viewport>,
) {
    let mut hardware_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(RenderPassColorAttachment {
            view: &meshlet_view_resources.dummy_render_target.default_view,
            depth_slice: None,
            resolve_target: None,
            ops: Operations {
                load: LoadOp::Clear(LinearRgba::BLACK.into()),
                store: StoreOp::Discard,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let Some(viewport) = viewport {
        hardware_pass.set_camera_viewport(viewport);
    }
    hardware_pass.set_render_pipeline(pipeline);
    hardware_pass.set_immediates(0, &meshlet_view_resources.rightmost_slot.to_le_bytes());
    hardware_pass.set_bind_group(
        0,
        &meshlet_view_bind_groups.visibility_buffer_raster,
        &[view_offset.offset],
    );
    hardware_pass.draw_indirect(
        &meshlet_view_resources.visibility_buffer_hardware_raster_indirect_args,
        0,
    );

    // The masked bins after the opaque clusters, each with its pipeline (the material's mask shader)
    // and material bind group; the same `textureAtomicMax`, so the order does not change the result.
    let Some(masked_bins) = masked_bins else {
        return;
    };
    for (bin, masked_bin) in (1u32..).zip(&masked_bins.bins) {
        let Some(bin_pipeline) = masked_bin.hardware else {
            continue;
        };
        hardware_pass.set_render_pipeline(bin_pipeline);
        hardware_pass.set_immediates(
            0,
            bytemuck::cast_slice(&[meshlet_view_resources.rightmost_slot, bin]),
        );
        hardware_pass.set_bind_group(0, masked_bins.raster_bind_group, &[view_offset.offset]);
        hardware_pass.set_bind_group(1, masked_bin.material_bind_group, &[]);
        hardware_pass.draw_indirect(
            &meshlet_view_resources.masked_raster_indirect_args,
            bin as u64 * size_of::<DrawIndirectArgs>() as u64,
        );
    }
}

/// Gives the masked bins their ranges of the raster cluster list and moves the pass's masked clusters
/// there (`raster_bins.wesl`), after the cluster cull of a pass and before its rasters.
fn reserve_and_scatter_raster_bins(
    pass: &mut ComputePass,
    masked_bins: Option<&MaskedBins>,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    meshlet_view_resources: &MeshletViewResources,
    max_compute_workgroups_per_dimension: u32,
) {
    let Some(masked_bins) = masked_bins else {
        return;
    };
    pass.push_debug_group("raster_bins");
    pass.set_pipeline(masked_bins.reserve);
    pass.set_bind_group(0, &meshlet_view_bind_groups.reserve_raster_bins, &[]);
    pass.set_immediates(
        0,
        bytemuck::cast_slice(&[
            meshlet_view_resources.raster_bin_count,
            max_compute_workgroups_per_dimension,
        ]),
    );
    pass.dispatch_workgroups(1, 1, 1);
    pass.set_pipeline(masked_bins.scatter);
    pass.set_bind_group(0, &meshlet_view_bind_groups.scatter_raster_bins, &[]);
    pass.set_immediates(0, &meshlet_view_resources.rightmost_slot.to_le_bytes());
    pass.dispatch_workgroups_indirect(&meshlet_view_resources.scatter_raster_bins_dispatch, 0);
    pass.pop_debug_group();
}

/// Adds this view's raster cluster counts to the running totals and resets the raster arguments.
fn fill_counts(
    pass: &mut ComputePass,
    pipeline: &ComputePipeline,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
) {
    pass.push_debug_group("fill_counts");
    pass.set_pipeline(pipeline);
    pass.set_bind_group(0, &meshlet_view_bind_groups.fill_counts, &[]);
    pass.dispatch_workgroups(1, 1, 1);
    pass.pop_debug_group();
}

fn downsample_depth(
    pass: &mut ComputePass,
    pipelines: &ViewChainPipelines,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    meshlet_view_resources: &MeshletViewResources,
) {
    // Only views with occlusion culling get here, and they all have a pyramid.
    let (Some(depth_pyramid), Some(downsample_depth)) = (
        meshlet_view_resources.depth_pyramid.as_ref(),
        meshlet_view_bind_groups.downsample_depth.as_ref(),
    ) else {
        return;
    };
    pass.push_debug_group("downsample_depth");
    depth_pyramid.downsample_depth_in_pass(
        pass,
        meshlet_view_resources.view_size,
        downsample_depth,
        pipelines.downsample_depth_first,
        pipelines.downsample_depth_second,
    );
    pass.pop_debug_group();
}

fn resolve_depth(
    ctx: &mut RenderContext,
    depth_stencil_attachment: RenderPassDepthStencilAttachment,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    resolve_depth_pipeline: &RenderPipeline,
    viewport: Option<&Viewport>,
    timestamp_writes: Option<RenderPassTimestampWrites>,
) {
    let mut resolve_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
        label: Some("resolve_depth"),
        color_attachments: &[],
        depth_stencil_attachment: Some(depth_stencil_attachment),
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    if let Some(viewport) = viewport {
        resolve_pass.set_camera_viewport(viewport);
    }
    resolve_pass.set_render_pipeline(resolve_depth_pipeline);
    resolve_pass.set_bind_group(0, &meshlet_view_bind_groups.resolve_depth, &[]);
    resolve_pass.draw(0..3, 0..1);
}

fn resolve_material_depth(
    ctx: &mut RenderContext,
    meshlet_view_resources: &MeshletViewResources,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    resolve_material_depth_pipeline: &RenderPipeline,
    stand_in_groups_pipeline: Option<&RenderPipeline>,
    viewport: Option<&Viewport>,
) {
    if let (Some(material_depth), Some(resolve_material_depth_bind_group)) = (
        meshlet_view_resources.material_depth.as_ref(),
        meshlet_view_bind_groups.resolve_material_depth.as_ref(),
    ) {
        // The stand-in groups go out with the material depth; cleared to 0 (no group) where no
        // meshlet was drawn, and everywhere while their pipeline is still compiling.
        let stand_in_groups = meshlet_view_resources
            .stand_in_groups
            .as_ref()
            .map(|texture| RenderPassColorAttachment {
                view: &texture.default_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(LinearRgba::BLACK.into()),
                    store: StoreOp::Store,
                },
            });
        let (pipeline, color_attachments) = match (stand_in_groups, stand_in_groups_pipeline) {
            (Some(attachment), Some(pipeline)) => (pipeline, vec![Some(attachment)]),
            (Some(attachment), None) => {
                ctx.begin_tracked_render_pass(RenderPassDescriptor {
                    label: Some("clear_stand_in_groups"),
                    color_attachments: &[Some(attachment)],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                (resolve_material_depth_pipeline, vec![])
            }
            (None, _) => (resolve_material_depth_pipeline, vec![]),
        };
        let mut resolve_pass = ctx.begin_tracked_render_pass(RenderPassDescriptor {
            label: Some("resolve_material_depth"),
            color_attachments: &color_attachments,
            depth_stencil_attachment: Some(RenderPassDepthStencilAttachment {
                view: &material_depth.default_view,
                depth_ops: Some(Operations {
                    load: LoadOp::Clear(0.0),
                    store: StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        if let Some(viewport) = viewport {
            resolve_pass.set_camera_viewport(viewport);
        }
        resolve_pass.set_render_pipeline(pipeline);
        resolve_pass.set_bind_group(0, resolve_material_depth_bind_group, &[]);
        resolve_pass.draw(0..3, 0..1);
    }
}

/// Builds the list of screen tiles each material covers from the material depth, and each
/// material's indirect draw over them, for the material passes (see `material_tiles.wesl`).
fn classify_material_tiles(
    ctx: &mut RenderContext,
    meshlet_view_resources: &MeshletViewResources,
    meshlet_view_bind_groups: &MeshletViewBindGroups,
    pipelines: Option<(&ComputePipeline, &ComputePipeline, &ComputePipeline)>,
    view_offset: &ViewUniformOffset,
) {
    // Without the pipelines, the zeroed draws draw nothing until they have compiled.
    let (Some(material_tiles), Some(bind_group), Some((count, allocate, write))) = (
        meshlet_view_resources.material_tiles.as_ref(),
        meshlet_view_bind_groups.material_tiles.as_ref(),
        pipelines,
    ) else {
        return;
    };
    let grid = material_tiles.grid;

    let mut pass = ctx
        .command_encoder()
        .begin_compute_pass(&ComputePassDescriptor {
            label: Some("meshlet_material_tiles"),
            timestamp_writes: None,
        });
    pass.set_bind_group(0, bind_group, &[view_offset.offset]);
    pass.set_pipeline(count);
    pass.dispatch_workgroups(grid.x, grid.y, 1);
    pass.set_pipeline(allocate);
    pass.dispatch_workgroups(material_tiles.material_count.div_ceil(64), 1, 1);
    pass.set_pipeline(write);
    pass.dispatch_workgroups(grid.x, grid.y, 1);
}
