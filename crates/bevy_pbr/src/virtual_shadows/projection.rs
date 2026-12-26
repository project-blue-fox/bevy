//! The screen-space projection of a virtual shadow map (Unreal's `VirtualShadowMapProjection`).
//!
//! With the ray-traced filter (SMRT), a compute pass after the map's raster traces the sun's visibility
//! once for every pixel of the depth prepass, from its depth and normal, into a mask
//! ([`ViewVirtualShadowMaskTexture`], 1 lit, 0 shadowed). The lighting of opaque surfaces (forward,
//! deferred, meshlet materials) then reads the mask with one load (`VIRTUAL_SHADOW_MASK`) instead of
//! tracing in its own shader, whose registers and occupancy the trace would weigh down for every
//! material. What is not in the depth prepass keeps sampling the map itself: blended and transmissive
//! surfaces, the back side of diffuse transmission and fog read it with the hard filter.
//!
//! A second pass (`mask_filter.wesl`) smooths the grain of the few rays per pixel over neighbours on the same
//! surface.
//!
//! The camera needs the normal prepass (added with the map when it traces) and no multisampling; a
//! view without either traces in its lighting shader as before.

use bevy_asset::{load_embedded_asset, AssetServer};
use bevy_camera::MainPassResolutionOverride;
use bevy_core_pipeline::prepass::ViewPrepassTextures;
use bevy_ecs::prelude::*;
use bevy_render::{
    render_resource::{binding_types::*, *},
    renderer::{RenderAdapter, RenderContext, RenderDevice, ViewQuery},
    texture::{CachedTexture, TextureCache},
    view::{ExtractedView, ViewUniform, ViewUniformOffset, ViewUniforms},
};
use bevy_utils::default;

use super::{VirtualShadowMapState, VirtualShadowUniform};

/// Render world, on a camera: its virtual shadow map is projected into a screen-space mask that its
/// lighting reads (inserted at extraction, so that the view's pipeline keys know it).
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct ViewVirtualShadowMask;

/// Render world, on a camera with [`ViewVirtualShadowMask`]: the mask, the size of the prepass
/// textures.
#[derive(Component)]
pub struct ViewVirtualShadowMaskTexture(pub CachedTexture);

/// Render world, on a camera with [`ViewVirtualShadowMask`]: the mask as it was traced, before its filter.
#[derive(Component)]
pub struct ViewVirtualShadowTracedTexture(CachedTexture);

/// Render world: the bind groups of a view's projection and of its mask filter.
#[derive(Component)]
pub struct VirtualShadowProjectionBindGroup {
    projection: BindGroup,
    filter: BindGroup,
}

/// The compute pipelines of the projection and of its mask filter.
#[derive(Resource)]
pub struct VirtualShadowProjectionPipeline {
    layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
    filter_layout: BindGroupLayoutDescriptor,
    filter_pipeline: CachedComputePipelineId,
    /// Without filtering: the mask filter gathers texels, it does not blend them.
    sampler: Sampler,
    /// `R8Unorm` where the device writes it from compute shaders, else `Rgba8Unorm`.
    format: TextureFormat,
}

pub(super) fn init_virtual_shadow_projection_pipeline(
    mut commands: Commands,
    adapter: Res<RenderAdapter>,
    device: Res<RenderDevice>,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    let r8_storage = adapter
        .get_texture_format_features(TextureFormat::R8Unorm)
        .allowed_usages
        .contains(TextureUsages::STORAGE_BINDING);
    let format = if r8_storage {
        TextureFormat::R8Unorm
    } else {
        TextureFormat::Rgba8Unorm
    };
    let layout = BindGroupLayoutDescriptor::new(
        "virtual_shadow_projection_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<VirtualShadowUniform>(false),
                storage_buffer_read_only::<u32>(false),
                texture_2d(TextureSampleType::Uint),
                uniform_buffer::<ViewUniform>(true),
                texture_depth_2d(),
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_storage_2d(format, StorageTextureAccess::WriteOnly),
            ),
        ),
    );
    let mut shader_defs = vec!["VIRTUAL_SHADOW_PROJECTION".into()];
    if r8_storage {
        shader_defs.push("MASK_R8".into());
    }
    let pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("virtual_shadow_projection".into()),
        layout: vec![layout.clone()],
        shader: load_embedded_asset!(asset_server.as_ref(), "projection.wesl"),
        shader_defs: shader_defs.clone(),
        entry_point: Some("project".into()),
        ..default()
    });
    let filter_layout = BindGroupLayoutDescriptor::new(
        "virtual_shadow_mask_filter_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<VirtualShadowUniform>(false),
                uniform_buffer::<ViewUniform>(true),
                texture_depth_2d(),
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_2d(TextureSampleType::Float { filterable: false }),
                texture_storage_2d(format, StorageTextureAccess::WriteOnly),
                sampler(SamplerBindingType::NonFiltering),
            ),
        ),
    );
    let filter_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("virtual_shadow_mask_filter".into()),
        layout: vec![filter_layout.clone()],
        shader: load_embedded_asset!(asset_server.as_ref(), "mask_filter.wesl"),
        shader_defs,
        entry_point: Some("filter_mask".into()),
        ..default()
    });
    commands.insert_resource(VirtualShadowProjectionPipeline {
        layout,
        pipeline,
        filter_layout,
        filter_pipeline,
        sampler: device.create_sampler(&SamplerDescriptor {
            label: Some("virtual_shadow_mask_filter"),
            ..default()
        }),
        format,
    });
}

/// Render world: the mask of each view with [`ViewVirtualShadowMask`].
pub(super) fn prepare_virtual_shadow_masks(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipeline: Option<Res<VirtualShadowProjectionPipeline>>,
    mut texture_cache: ResMut<TextureCache>,
    views: Query<(Entity, &ViewPrepassTextures), With<ViewVirtualShadowMask>>,
) {
    let Some(pipeline) = pipeline else {
        return;
    };
    for (entity, prepass) in &views {
        let mut texture = |label| {
            texture_cache.get(
                &device,
                TextureDescriptor {
                    label: Some(label),
                    size: Extent3d {
                        depth_or_array_layers: 1,
                        ..prepass.size
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: pipeline.format,
                    usage: TextureUsages::STORAGE_BINDING | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        };
        commands.entity(entity).insert((
            ViewVirtualShadowTracedTexture(texture("virtual_shadow_traced_mask")),
            ViewVirtualShadowMaskTexture(texture("virtual_shadow_mask")),
        ));
    }
}

pub(super) fn prepare_virtual_shadow_projection_bind_groups(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipeline: Option<Res<VirtualShadowProjectionPipeline>>,
    pipeline_cache: Res<PipelineCache>,
    view_uniforms: Res<ViewUniforms>,
    views: Query<(
        Entity,
        &VirtualShadowMapState,
        &ViewPrepassTextures,
        &ViewVirtualShadowTracedTexture,
        &ViewVirtualShadowMaskTexture,
    )>,
) {
    let (Some(pipeline), Some(view_binding)) = (pipeline, view_uniforms.uniforms.binding()) else {
        return;
    };
    for (entity, state, prepass, traced, mask) in &views {
        let (Some(depth), Some(normals), Some(uniform)) = (
            prepass.depth_only_view(),
            prepass.normal_view(),
            state.gpu.uniform.binding(),
        ) else {
            continue;
        };
        let projection = device.create_bind_group(
            "virtual_shadow_projection",
            &pipeline_cache.get_bind_group_layout(&pipeline.layout),
            &BindGroupEntries::sequential((
                uniform.clone(),
                state.gpu.page_table.as_entire_binding(),
                &state.gpu.pool_view,
                view_binding.clone(),
                depth,
                normals,
                &traced.0.default_view,
            )),
        );
        let filter = device.create_bind_group(
            "virtual_shadow_mask_filter",
            &pipeline_cache.get_bind_group_layout(&pipeline.filter_layout),
            &BindGroupEntries::sequential((
                uniform,
                view_binding.clone(),
                depth,
                normals,
                &traced.0.default_view,
                &mask.0.default_view,
                &pipeline.sampler,
            )),
        );
        commands
            .entity(entity)
            .insert(VirtualShadowProjectionBindGroup { projection, filter });
    }
}

/// Core3d: projects the camera's virtual shadow map into its mask and filters it, after the map's raster and
/// before the lighting. Without its pipelines or bind groups the mask keeps its last contents.
pub fn virtual_shadow_projection(
    view: ViewQuery<(
        &VirtualShadowProjectionBindGroup,
        &ViewUniformOffset,
        &ExtractedView,
        Option<&MainPassResolutionOverride>,
    )>,
    pipeline: Option<Res<VirtualShadowProjectionPipeline>>,
    pipeline_cache: Res<PipelineCache>,
    timers: Option<Res<super::VirtualShadowTimerState>>,
    mut ctx: RenderContext,
) {
    let Some(pipeline) = pipeline else {
        return;
    };
    let (Some(project), Some(filter)) = (
        pipeline_cache.get_compute_pipeline(pipeline.pipeline),
        pipeline_cache.get_compute_pipeline(pipeline.filter_pipeline),
    ) else {
        return;
    };
    let (bind_groups, view_offset, extracted_view, resolution_override) = view.into_inner();
    let groups =
        super::main_pass_size(extracted_view, resolution_override).map(|side| side.div_ceil(8));
    let encoder = ctx.command_encoder();
    for (label, compute, bind_group) in [
        (
            "virtual_shadow_projection",
            project,
            &bind_groups.projection,
        ),
        ("virtual_shadow_mask_filter", filter, &bind_groups.filter),
    ] {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: super::timed_compute_pass(timers.as_deref(), label),
        });
        pass.set_pipeline(compute);
        pass.set_bind_group(0, bind_group, &[view_offset.offset]);
        pass.dispatch_workgroups(groups.x, groups.y, 1);
    }
}
