//! The meshlet path of virtual shadow maps: one batched cull-and-raster chain over every clipmap level
//! (`virtual_shadow_cull.wesl`, `virtual_shadow_raster.wesl`), instead of a chain per shadow view.

use super::{
    assembly_manager::{rest_transforms_size, AssemblyManager},
    instance_manager::{InstanceManager, InstanceVisibilityBits},
    instance_producers::{MeshletInstanceProducers, MeshletProducerRange},
    meshlet_mesh_manager::MeshletMeshManager,
    page_state::MeshletPages,
    random_pages::MeshletPageDebugState,
    raster_bins::MeshletRasterBins,
    requests::RequestClass,
    resource_manager::{InstanceView, ResourceManager},
    virtual_shadow_bins::{
        VirtualShadowBinInputs, VirtualShadowBinPipelines, VirtualShadowBinResources,
    },
    MeshletLodError,
};
use crate::virtual_shadows::{ViewVirtualShadowMap, VirtualShadowMapState};
use bevy_asset::{load_embedded_asset, AssetServer};
use bevy_camera::visibility::RenderLayers;
use bevy_color::LinearRgba;
use bevy_ecs::prelude::*;
use bevy_render::{
    render_resource::{binding_types::*, *},
    renderer::{RenderContext, RenderDevice, RenderQueue, ViewQuery},
    texture::{CachedTexture, TextureCache},
    view::{ViewUniformOffset, ViewUniforms},
};
use bevy_utils::default;
use tracing::error;

/// The most frames a landed page waits for the redraw of the coarse shadow pages while others keep
/// landing: a batch for all of them.
const COARSE_REDRAW_FRAMES: u32 = 30;
/// Frames without a landed page after which the loader is taken to be done.
const COARSE_QUIET_FRAMES: u32 = 4;

/// Byte offsets into `CullState` (`virtual_shadow_cull.wesl`).
const STATE_SIZE: u64 = 108;
/// The storage buffers of `cull_clusters` in `virtual_shadow_cull.wesl`: 17 of the chain and 3 of the
/// raster bins.
const CULL_STORAGE_BUFFERS: u32 = 20;
/// `window_dropped` and `window_needed` of the state: the numbers since the last readback.
const STATS_WINDOW: u64 = 96;
const BVH_COUNT: [u64; 2] = [0, 4];
const BVH_DISPATCH: [u64; 2] = [16, 28];
const CLUSTER_DISPATCH: u64 = 40;
const SW_DISPATCH: u64 = 52;
const HW_DRAW: u64 = 64;

#[derive(Resource)]
pub(crate) struct MeshletVirtualShadowPipelines {
    cull_layout: BindGroupLayoutDescriptor,
    /// The map's bindings of the rasters: group 1 of the opaque ones, group 2 of the masked bins'.
    pub(crate) raster_vsm_layout: BindGroupLayoutDescriptor,
    raster_layout: BindGroupLayoutDescriptor,
    /// Bound while there are no assemblies' parts (`RestTransforms` of `virtual_shadow_pages.wesl`).
    no_rest_transforms: Buffer,
    cull_begin: CachedComputePipelineId,
    cull_instances: CachedComputePipelineId,
    cull_bvh: CachedComputePipelineId,
    cull_clusters: CachedComputePipelineId,
    prepare_raster: CachedComputePipelineId,
    software_raster: CachedComputePipelineId,
    hardware_raster: CachedRenderPipelineId,
    masked_bins: VirtualShadowBinPipelines,
    /// Whether hardware-rasterized clusters are clipped to their pages (`VSM_CLIP_DISTANCES`).
    pub(crate) clip_distances: bool,
}

pub(crate) fn init_meshlet_virtual_shadow_pipelines(
    mut commands: Commands,
    resource_manager: Res<ResourceManager>,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
) {
    // `cull_clusters` of the shadow map binds the most storage buffers of the meshlet passes.
    let storage_buffers = render_device.limits().max_storage_buffers_per_shader_stage;
    if storage_buffers < CULL_STORAGE_BUFFERS {
        error!(
            "The meshlet virtual shadow map needs {CULL_STORAGE_BUFFERS} storage buffers per shader stage, the device has {storage_buffers}: meshlets cast no shadow."
        );
    }
    let cull = load_embedded_asset!(asset_server.as_ref(), "virtual_shadow_cull.wesl");
    let raster = load_embedded_asset!(asset_server.as_ref(), "virtual_shadow_raster.wesl");
    let read = || storage_buffer_read_only_sized(false, None);
    let write = || storage_buffer_sized(false, None);
    let cull_layout = BindGroupLayoutDescriptor::new(
        "meshlet_virtual_shadow_cull_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<crate::virtual_shadows::VirtualShadowUniform>(false),
                write(),
                read(),
                read(),
                read(),
                read(),
                read(),
                read(),
                read(),
                write(),
                write(),
                write(),
                write(),
                write(),
                write(),
                write(),
                read(),
                // The capacity statistics and page requests (`requests.rs`).
                write(),
            ),
        ),
    );
    let raster_vsm_layout = BindGroupLayoutDescriptor::new(
        "meshlet_virtual_shadow_raster_vsm_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE | ShaderStages::VERTEX | ShaderStages::FRAGMENT,
            (
                uniform_buffer::<crate::virtual_shadows::VirtualShadowUniform>(false),
                read(),
                read(),
                storage_buffer_sized(false, None)
                    .visibility(ShaderStages::COMPUTE | ShaderStages::FRAGMENT),
                read(),
            ),
        ),
    );
    let raster_layout = resource_manager
        .visibility_buffer_raster_shadow_view_bind_group_layout
        .clone();
    let masked_bins = VirtualShadowBinPipelines::new(&asset_server, &pipeline_cache);
    let compute = |entry: &'static str| {
        let mut layout = vec![cull_layout.clone()];
        if entry == "cull_clusters" {
            layout.push(masked_bins.cull_layout.clone());
        }
        pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some(format!("meshlet_virtual_shadow_{entry}").into()),
            layout,
            // [instance_count, rightmost_slot, read_from_a, lod_threshold_texels, dispatch_width,
            // first_instance, requests_first, priority_one]
            immediate_size: 32,
            shader: cull.clone(),
            entry_point: Some(entry.into()),
            ..default()
        })
    };
    let raster_defs = || vec!["MESHLET_VISIBILITY_BUFFER_RASTER_PASS".into()];
    // The hardware raster clips each cluster to the pages it covers (vertex stage only).
    let mut vertex_defs = raster_defs();
    let clip_distances = render_device
        .features()
        .contains(WgpuFeatures::CLIP_DISTANCES);
    if clip_distances {
        vertex_defs.push("VSM_CLIP_DISTANCES".into());
    }
    commands.insert_resource(MeshletVirtualShadowPipelines {
        cull_begin: compute("cull_begin"),
        cull_instances: compute("cull_instances"),
        cull_bvh: compute("cull_bvh"),
        cull_clusters: compute("cull_clusters"),
        prepare_raster: compute("prepare_raster"),
        software_raster: pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
            label: Some("meshlet_virtual_shadow_software_raster".into()),
            layout: vec![raster_layout.clone(), raster_vsm_layout.clone()],
            immediate_size: 4,
            shader: raster.clone(),
            shader_defs: raster_defs(),
            entry_point: Some("rasterize_cluster".into()),
            ..default()
        }),
        hardware_raster: pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("meshlet_virtual_shadow_hardware_raster".into()),
            layout: vec![raster_layout.clone(), raster_vsm_layout.clone()],
            immediate_size: 4,
            vertex: VertexState {
                shader: raster.clone(),
                shader_defs: vertex_defs,
                entry_point: Some("vertex".into()),
                ..default()
            },
            fragment: Some(FragmentState {
                shader: raster,
                shader_defs: raster_defs(),
                entry_point: Some("fragment".into()),
                targets: vec![Some(ColorTargetState {
                    format: TextureFormat::R8Uint,
                    blend: None,
                    write_mask: ColorWrites::empty(),
                })],
                ..default()
            }),
            ..default()
        }),
        cull_layout,
        raster_vsm_layout,
        raster_layout,
        no_rest_transforms: render_device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_no_rest_transforms"),
            size: rest_transforms_size(1),
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        }),
        masked_bins,
        clip_distances,
    });
}

/// Render world: invalidates virtual shadow map pages under meshlet instances that entered or left the
/// GPU scene, or changed their box, since the last frame. The main world reports a meshlet caster when
/// its asset is loaded, but the instance reaches the GPU scene frames later; pages rendered in between
/// would stay cached without it. And has the pages drawn from too coarse geometry drawn again once
/// finer pages have landed ([`CoarseRedrawClock`]).
pub(crate) fn collect_meshlet_virtual_shadow_changes(
    instance_manager: Res<InstanceManager>,
    mut boxes: ResMut<crate::virtual_shadows::VirtualShadowCasterBoxes>,
    mut had_views: Local<bool>,
    mut last_texels: Local<Option<f32>>,
    mut clock: Local<CoarseRedrawClock>,
    pages: Option<Res<MeshletPages>>,
    lod_error: Res<MeshletLodError>,
    mut page_debug: ResMut<MeshletPageDebugState>,
    views: Query<(), With<ViewVirtualShadowMap>>,
) {
    // A measurement of the pages the shadows ask for starts with every page rendered.
    if page_debug.redraw_shadows()
        | shadow_threshold_changed(&mut last_texels, lod_error.shadow_texels)
    {
        boxes.invalidate_all();
    }
    // After the frame's pages have landed and been patched in: the culls of this frame see them.
    if pages.is_some_and(|pages| clock.tick(pages.landed())) {
        boxes.redraw_coarse();
    }
    if views.is_empty() {
        *had_views = false;
        return;
    }
    // The extraction records the boxes of casters that came, went or moved; a map that starts sees
    // all of them.
    if *had_views {
        for world_box in &instance_manager.shadow_box_changes {
            boxes.push(*world_box);
        }
        for world_box in &instance_manager.dynamic_shadow_box_changes {
            boxes.push_dynamic(*world_box);
        }
    } else {
        for world_box in instance_manager.caster_boxes() {
            boxes.push(world_box);
        }
    }
    *had_views = true;
}

/// When the cached shadow pages drawn from too coarse meshlet geometry (`ENTRY_COARSE`) are drawn
/// again: after pages have landed, in batches while they keep landing and once after the last. Without
/// a landed page there is no redraw, so a page whose geometry never comes (a full pool, a damaged
/// file) costs nothing.
#[derive(Default)]
pub(crate) struct CoarseRedrawClock {
    /// `MeshletPages::landed` of the last frame.
    landed: u64,
    /// While landed pages wait for their redraw: the frames since the first of them, and since the
    /// last one.
    waiting: Option<(u32, u32)>,
}

impl CoarseRedrawClock {
    /// Called once a frame with the pages that have landed so far: whether to redraw in this frame.
    fn tick(&mut self, landed: u64) -> bool {
        let new = core::mem::replace(&mut self.landed, landed) != landed;
        if new && self.waiting.is_none() {
            self.waiting = Some((0, 0));
        }
        let Some((since_first, quiet)) = &mut self.waiting else {
            return false;
        };
        *since_first += 1;
        *quiet = if new { 0 } else { *quiet + 1 };
        let due = *quiet >= COARSE_QUIET_FRAMES || *since_first >= COARSE_REDRAW_FRAMES;
        if due {
            self.waiting = None;
        }
        due
    }
}

/// Whether the shadow map's LOD threshold differs from the last frame's: the pages cached so far hold
/// the old threshold's cut and must not mix with freshly rendered ones. The first frame does not count
/// (a new map renders every page anyway).
fn shadow_threshold_changed(last: &mut Option<f32>, now: f32) -> bool {
    last.replace(now).is_some_and(|before| before != now)
}

/// Render world: the per-camera resources of the meshlet virtual shadow chain.
#[derive(Component)]
pub(crate) struct MeshletVirtualShadowResources {
    state: Buffer,
    /// A copy of `state` for its indirect arguments: a buffer bound for writing cannot be read as
    /// indirect arguments in the same dispatch.
    indirect: Buffer,
    cull_bind_group: BindGroup,
    raster_bind_group: BindGroup,
    raster_vsm_bind_group: BindGroup,
    masked_bins: VirtualShadowBinResources,
    dummy_target: CachedTexture,
    virtual_size: u32,
    /// The instances compute passes wrote, culled after the entities'.
    gpu_instances: Vec<MeshletProducerRange>,
}

/// Per camera: the chain's counters and its own list of clusters to rasterize. The main view's list
/// (`visibility_buffer_raster_clusters`) is still read by its material passes after this chain runs.
pub(crate) struct MeshletVirtualShadowBuffers {
    state: Buffer,
    raster_clusters: Buffer,
    /// The pages each hardware-rasterized cluster covers (`virtual_shadow_cull.wesl`'s
    /// `raster_rects`), for [`RASTER_RECT_SHARE`] of the slots.
    raster_rects: Buffer,
    /// The same for the masked clusters in the staging queue, which are as many at most; one slot while the
    /// scene has no masked bins.
    masked_rects: Buffer,
    slots: u32,
}

/// Hardware-rasterized clusters (large ones) with a page rectangle to clip to, as a share of the
/// cluster slots: 1 in 8 (32 MB at the default 2^25 slots). Clusters beyond it are drawn unclipped,
/// correct but over their whole footprint.
const RASTER_RECT_SHARE: u32 = 8;

fn raster_rects_size(slots: u32) -> u64 {
    u64::from((slots / RASTER_RECT_SHARE).max(1)) * 8
}

fn raster_rects_buffer(device: &RenderDevice, slots: u32) -> Buffer {
    device.create_buffer(&BufferDescriptor {
        label: Some("meshlet_virtual_shadow_raster_rects"),
        size: raster_rects_size(slots),
        usage: BufferUsages::STORAGE,
        mapped_at_creation: false,
    })
}

pub(crate) fn prepare_meshlet_virtual_shadow_resources(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    pipelines: Option<Res<MeshletVirtualShadowPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    resource_manager: Res<ResourceManager>,
    instance_manager: Res<InstanceManager>,
    (producers, assembly_manager): (Res<MeshletInstanceProducers>, Res<AssemblyManager>),
    (mesh_manager, mesh_pages): (Res<MeshletMeshManager>, Res<MeshletPages>),
    raster_bins: Res<MeshletRasterBins>,
    view_uniforms: Res<ViewUniforms>,
    mut texture_cache: ResMut<TextureCache>,
    mut visibility: Local<bevy_platform::collections::HashMap<Entity, InstanceVisibilityBits>>,
    mut buffers: Local<bevy_platform::collections::HashMap<Entity, MeshletVirtualShadowBuffers>>,
    views: Query<(Entity, &ViewVirtualShadowMap, &VirtualShadowMapState)>,
    lights: Query<Option<&RenderLayers>>,
) {
    let (Some(pipelines), Some(view_binding), Some(instance_uniforms)) = (
        pipelines,
        view_uniforms.uniforms.binding(),
        instance_manager.instance_uniforms.binding(),
    ) else {
        return;
    };
    if instance_manager.scene_instance_count == 0 {
        return;
    }
    for (entity, view, state) in &views {
        let Some(uniform) = state.uniform_binding() else {
            continue;
        };
        let layers = lights
            .get(view.light)
            .ok()
            .flatten()
            .cloned()
            .unwrap_or_default();
        let instance_visibility = visibility.entry(entity).or_default().update(
            &instance_manager,
            &layers,
            InstanceView::Shadow,
            &device,
            &queue,
        );
        let slots = resource_manager.cull_queue_rightmost_slot() + 1;
        let own = buffers
            .entry(entity)
            .and_modify(|b| {
                if b.slots != slots {
                    b.slots = 0;
                }
            })
            .or_insert_with(|| MeshletVirtualShadowBuffers {
                state: device.create_buffer(&BufferDescriptor {
                    label: Some("meshlet_virtual_shadow_cull_state"),
                    size: STATE_SIZE,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                }),
                raster_clusters: device.create_buffer(&BufferDescriptor {
                    label: Some("meshlet_virtual_shadow_raster_clusters"),
                    size: u64::from(slots) * 8,
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                raster_rects: raster_rects_buffer(&device, slots),
                masked_rects: raster_rects_buffer(&device, 1),
                slots,
            });
        if own.slots != slots {
            own.raster_clusters = device.create_buffer(&BufferDescriptor {
                label: Some("meshlet_virtual_shadow_raster_clusters"),
                size: u64::from(slots) * 8,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            own.raster_rects = raster_rects_buffer(&device, slots);
            own.slots = slots;
        }
        let rest_transforms = assembly_manager
            .rest_transforms()
            .unwrap_or(&pipelines.no_rest_transforms);
        let state_buffer = own.state.clone();
        let raster_clusters = own.raster_clusters.clone();
        let raster_rects = own.raster_rects.clone();
        let masked_slots = resource_manager.masked_staging_slots();
        if own.masked_rects.size() != raster_rects_size(masked_slots) {
            own.masked_rects = raster_rects_buffer(&device, masked_slots);
        }
        let masked_rects = own.masked_rects.clone();
        let indirect_buffer = device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_virtual_shadow_indirect"),
            size: STATE_SIZE,
            usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sw_count = device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_virtual_shadow_software_raster_count"),
            size: 4,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let prev_counts = &resource_manager.visibility_buffer_raster_cluster_prev_counts;
        let cull_bind_group = device.create_bind_group(
            "meshlet_virtual_shadow_cull",
            &pipeline_cache.get_bind_group_layout(&pipelines.cull_layout),
            &BindGroupEntries::sequential((
                uniform.clone(),
                state.page_table().as_entire_binding(),
                state.render_mask().as_entire_binding(),
                instance_uniforms.clone(),
                instance_visibility.as_entire_binding(),
                instance_manager.instance_aabbs.binding().unwrap(),
                instance_manager.instance_bvh_root_nodes.binding().unwrap(),
                mesh_manager.bvh_nodes.binding(),
                mesh_manager.meshlet_cull_data.binding(),
                resource_manager.bvh_traversal_queues[0].as_entire_binding(),
                resource_manager.bvh_traversal_queues[1].as_entire_binding(),
                resource_manager
                    .cluster_cull_candidate_queue
                    .as_entire_binding(),
                raster_clusters.as_entire_binding(),
                state_buffer.as_entire_binding(),
                sw_count.as_entire_binding(),
                raster_rects.as_entire_binding(),
                rest_transforms.as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
            )),
        );
        let raster_bind_group = device.create_bind_group(
            "meshlet_virtual_shadow_raster",
            &pipeline_cache.get_bind_group_layout(&pipelines.raster_layout),
            &BindGroupEntries::sequential((
                raster_clusters.as_entire_binding(),
                mesh_manager.meshlets.binding(),
                mesh_pages.buffer().as_entire_binding(),
                instance_uniforms.clone(),
                prev_counts.as_entire_binding(),
                sw_count.as_entire_binding(),
                state.pool_view(),
                view_binding.clone(),
            )),
        );
        let raster_vsm_bind_group = device.create_bind_group(
            "meshlet_virtual_shadow_raster_vsm",
            &pipeline_cache.get_bind_group_layout(&pipelines.raster_vsm_layout),
            &BindGroupEntries::sequential((
                uniform,
                state.page_table().as_entire_binding(),
                raster_rects.as_entire_binding(),
                state.standard_stats().as_entire_binding(),
                rest_transforms.as_entire_binding(),
            )),
        );
        let masked_bins = VirtualShadowBinResources::new(
            &device,
            &pipeline_cache,
            &pipelines.masked_bins,
            &raster_bins,
            &resource_manager,
            &instance_manager,
            &mesh_manager,
            &mesh_pages,
            VirtualShadowBinInputs {
                state: &state_buffer,
                software_count: &sw_count,
                raster_clusters: &raster_clusters,
                raster_rects: &raster_rects,
                masked_rects: &masked_rects,
                pool_view: state.pool_view(),
                view: view_binding.clone(),
            },
        );
        let virtual_size = state.settings().virtual_size;
        // The hardware raster needs a target as large as its viewport (a level's virtual size). It is
        // never stored: memoryless on Apple GPUs.
        let dummy_target = texture_cache.get(
            &device,
            TextureDescriptor {
                label: Some("meshlet_virtual_shadow_dummy_target"),
                size: Extent3d {
                    width: virtual_size,
                    height: virtual_size,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::R8Uint,
                usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TRANSIENT_ATTACHMENT,
                view_formats: &[],
            },
        );
        commands
            .entity(entity)
            .insert(MeshletVirtualShadowResources {
                state: state_buffer,
                indirect: indirect_buffer,
                cull_bind_group,
                raster_bind_group,
                raster_vsm_bind_group,
                masked_bins,
                dummy_target,
                virtual_size,
                gpu_instances: producers.ranges().cloned().collect(),
            });
    }
}

/// Core3d: culls and rasterizes the meshlet instances into the pages the camera's virtual shadow map
/// renders this frame.
pub fn meshlet_virtual_shadow_raster(
    view: ViewQuery<(
        &MeshletVirtualShadowResources,
        &VirtualShadowMapState,
        &ViewUniformOffset,
    )>,
    pipelines: Option<Res<MeshletVirtualShadowPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    resource_manager: Res<ResourceManager>,
    instance_manager: Res<InstanceManager>,
    lod_error: Res<MeshletLodError>,
    raster_bins: Res<MeshletRasterBins>,
    timers: Option<Res<crate::virtual_shadows::VirtualShadowTimerState>>,
    mut ctx: RenderContext,
) {
    let (resources, vsm_state, view_offset) = view.into_inner();
    let timers = timers.as_deref();
    use crate::virtual_shadows::{timed_compute_pass, timed_render_pass, VirtualShadowRedrawCause};
    let Some(pipelines) = pipelines else {
        vsm_state.mark_incomplete(VirtualShadowRedrawCause::PipelinesCompiling);
        return;
    };
    let get = |id| pipeline_cache.get_compute_pipeline(id);
    let (
        Some(cull_begin),
        Some(cull_instances),
        Some(cull_bvh),
        Some(cull_clusters),
        Some(prepare_raster),
        Some(software_raster),
        Some(hardware_raster),
    ) = (
        get(pipelines.cull_begin),
        get(pipelines.cull_instances),
        get(pipelines.cull_bvh),
        get(pipelines.cull_clusters),
        get(pipelines.prepare_raster),
        get(pipelines.software_raster),
        pipeline_cache.get_render_pipeline(pipelines.hardware_raster),
    )
    else {
        vsm_state.mark_incomplete(VirtualShadowRedrawCause::PipelinesCompiling);
        return;
    };
    let rightmost_slot = resource_manager.cull_queue_rightmost_slot();
    // The row width of the chain's 2D dispatches (irtual_shadow_cull.wesl, #643).
    let dispatch_width = ctx
        .render_device()
        .limits()
        .max_compute_workgroups_per_dimension;
    let Ok(masked_bins) = resources.masked_bins.passes(
        &pipelines.masked_bins,
        &raster_bins,
        &pipeline_cache,
        rightmost_slot,
        dispatch_width,
    ) else {
        vsm_state.mark_incomplete(VirtualShadowRedrawCause::PipelinesCompiling);
        return;
    };
    let [requests_first, priority_one] = resource_manager
        .capacity
        .request_immediates(RequestClass::Sun);
    let constants = |read_from_a: bool| {
        let mut bytes = [0u8; 32];
        bytes[0..4].copy_from_slice(&instance_manager.scene_instance_count.to_le_bytes());
        bytes[4..8].copy_from_slice(&rightmost_slot.to_le_bytes());
        bytes[8..12].copy_from_slice(&u32::from(read_from_a).to_le_bytes());
        bytes[12..16].copy_from_slice(&lod_error.shadow_texels.to_le_bytes());
        bytes[16..20].copy_from_slice(&dispatch_width.to_le_bytes());
        bytes[24..28].copy_from_slice(&requests_first.to_le_bytes());
        bytes[28..32].copy_from_slice(&priority_one.to_le_bytes());
        bytes
    };

    let encoder = ctx.command_encoder();
    encoder.push_debug_group("meshlet_virtual_shadow");
    if vsm_state.take_stats_window() {
        encoder.clear_buffer(&resources.state, STATS_WINDOW, Some(8));
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("meshlet_virtual_shadow_cull_instances"),
            timestamp_writes: timed_compute_pass(timers, "meshlet_virtual_shadow_cull_instances"),
        });
        pass.set_pipeline(cull_begin);
        pass.set_bind_group(0, &resources.cull_bind_group, &[]);
        pass.set_immediates(0, &constants(true));
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(cull_instances);
        let workgroups = instance_manager.scene_instance_count.div_ceil(128);
        pass.dispatch_workgroups(
            workgroups.min(dispatch_width),
            workgroups.div_ceil(dispatch_width),
            1,
        );
        // The instances compute passes wrote (`instance_producers.rs`).
        for range in &resources.gpu_instances {
            let mut bytes = constants(true);
            bytes[0..4].copy_from_slice(&range.slots.to_le_bytes());
            bytes[20..24].copy_from_slice(&range.first_instance.to_le_bytes());
            pass.set_immediates(0, &bytes);
            pass.dispatch_workgroups_indirect(&range.dispatch_args, 0);
        }
    }
    for depth in 0..instance_manager.max_bvh_depth {
        let read = (depth % 2) as usize;
        let write = 1 - read;
        if depth > 0 {
            // The queue this pass writes was read by the pass before.
            encoder.clear_buffer(&resources.state, BVH_COUNT[write], Some(4));
            // x and y: the 2D dispatch's writers set both (push_bvh_node).
            encoder.clear_buffer(&resources.state, BVH_DISPATCH[write], Some(8));
        }
        encoder.copy_buffer_to_buffer(&resources.state, 0, &resources.indirect, 0, STATE_SIZE);
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("meshlet_virtual_shadow_cull_bvh"),
            timestamp_writes: timed_compute_pass(timers, "meshlet_virtual_shadow_cull_bvh"),
        });
        pass.set_pipeline(cull_bvh);
        pass.set_bind_group(0, &resources.cull_bind_group, &[]);
        pass.set_immediates(0, &constants(read == 0));
        pass.dispatch_workgroups_indirect(&resources.indirect, BVH_DISPATCH[read]);
    }
    {
        encoder.copy_buffer_to_buffer(&resources.state, 0, &resources.indirect, 0, STATE_SIZE);
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("meshlet_virtual_shadow_cull_clusters"),
            timestamp_writes: timed_compute_pass(timers, "meshlet_virtual_shadow_cull_clusters"),
        });
        pass.set_pipeline(cull_clusters);
        pass.set_bind_group(0, &resources.cull_bind_group, &[]);
        pass.set_bind_group(1, &resources.masked_bins.cull_bind_group, &[]);
        pass.set_immediates(0, &constants(true));
        pass.dispatch_workgroups_indirect(&resources.indirect, CLUSTER_DISPATCH);
        pass.set_pipeline(prepare_raster);
        // Again: wgpu zeroes them for a pipeline with another layout (`cull_clusters` has one more group).
        pass.set_immediates(0, &constants(true));
        pass.dispatch_workgroups(1, 1, 1);
        if let Some(masked_bins) = &masked_bins {
            masked_bins.reserve_and_scatter(&mut pass);
        }
    }
    {
        encoder.copy_buffer_to_buffer(&resources.state, 0, &resources.indirect, 0, STATE_SIZE);
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("meshlet_virtual_shadow_software_raster"),
            timestamp_writes: timed_compute_pass(timers, "meshlet_virtual_shadow_software_raster"),
        });
        pass.set_pipeline(software_raster);
        pass.set_bind_group(0, &resources.raster_bind_group, &[view_offset.offset]);
        pass.set_bind_group(1, &resources.raster_vsm_bind_group, &[]);
        pass.set_immediates(0, &rightmost_slot.to_le_bytes());
        pass.dispatch_workgroups_indirect(&resources.indirect, SW_DISPATCH);
        if let Some(masked_bins) = &masked_bins {
            masked_bins.software_raster(
                &mut pass,
                &resources.raster_vsm_bind_group,
                view_offset.offset,
            );
        }
    }
    {
        encoder.copy_buffer_to_buffer(&resources.state, 0, &resources.indirect, 0, STATE_SIZE);
        let mut pass = encoder.begin_render_pass(&RenderPassDescriptor {
            label: Some("meshlet_virtual_shadow_hardware_raster"),
            color_attachments: &[Some(RenderPassColorAttachment {
                view: &resources.dummy_target.default_view,
                depth_slice: None,
                resolve_target: None,
                ops: Operations {
                    load: LoadOp::Clear(LinearRgba::BLACK.into()),
                    store: StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: timed_render_pass(timers, "meshlet_virtual_shadow_hardware_raster"),
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_pipeline(hardware_raster);
        let size = resources.virtual_size as f32;
        pass.set_viewport(0.0, 0.0, size, size, 0.0, 1.0);
        pass.set_bind_group(0, &resources.raster_bind_group, &[view_offset.offset]);
        pass.set_bind_group(1, &resources.raster_vsm_bind_group, &[]);
        pass.set_immediates(0, &rightmost_slot.to_le_bytes());
        pass.draw_indirect(&resources.indirect, HW_DRAW);
        if let Some(masked_bins) = &masked_bins {
            for draw in masked_bins.hardware_draws() {
                pass.set_pipeline(draw.pipeline);
                pass.set_bind_group(0, draw.raster_bind_group, &[view_offset.offset]);
                pass.set_bind_group(1, draw.material_bind_group, &[]);
                pass.set_bind_group(2, &resources.raster_vsm_bind_group, &[]);
                pass.set_immediates(0, bytemuck::cast_slice(&draw.immediates));
                pass.draw_indirect(draw.args, draw.args_offset);
            }
        }
    }
    encoder.copy_buffer_to_buffer(&resources.state, 0, vsm_state.raster_stats(), 0, STATE_SIZE);
    encoder.pop_debug_group();
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frames of `landed` (the pages landed so far, per frame) in which the clock redraws.
    fn redraws(landed: impl IntoIterator<Item = u64>) -> Vec<usize> {
        let mut clock = CoarseRedrawClock::default();
        landed
            .into_iter()
            .enumerate()
            .filter_map(|(frame, landed)| clock.tick(landed).then_some(frame))
            .collect()
    }

    #[test]
    fn nothing_is_redrawn_while_no_page_lands() {
        assert!(redraws(core::iter::repeat_n(0, 100)).is_empty());
    }

    #[test]
    fn a_page_that_lands_redraws_once_after_the_quiet_frames() {
        let landed = (0..100).map(|frame| u64::from(frame >= 10));
        assert_eq!(redraws(landed), [10 + COARSE_QUIET_FRAMES as usize]);
    }

    #[test]
    fn pages_that_keep_landing_redraw_in_batches_and_once_at_the_end() {
        // A page every second frame, up to frame 70.
        let landed = (0..200u64).map(|frame| frame.min(70) / 2);
        let frames = redraws(landed);
        let first = 2 + COARSE_REDRAW_FRAMES as usize - 1;
        assert_eq!(
            frames,
            [
                first,
                first + COARSE_REDRAW_FRAMES as usize,
                70 + COARSE_QUIET_FRAMES as usize
            ]
        );
    }

    #[test]
    fn cached_pages_are_rendered_again_only_when_the_threshold_changes() {
        let mut last = None;
        assert!(
            !shadow_threshold_changed(&mut last, 1.0),
            "a new map renders all"
        );
        assert!(!shadow_threshold_changed(&mut last, 1.0));
        assert!(shadow_threshold_changed(&mut last, 2.0), "coarser");
        assert!(!shadow_threshold_changed(&mut last, 2.0));
        assert!(shadow_threshold_changed(&mut last, 1.0), "finer again");
    }
}
