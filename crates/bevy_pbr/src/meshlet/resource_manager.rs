use super::{
    instance_manager::InstanceManager,
    instance_producers::{MeshletInstanceProducers, MeshletProducerRange},
    instance_slots::SlotBuffer,
    meshlet_mesh_manager::MeshletMeshManager,
    raster_bins::MeshletRasterBins,
    NoMeshletRendering,
};
use crate::{
    CachedShadowView, LightEntity, RequestStandInGroups, ShadowView, ViewLightEntities,
    ViewStandInGroups,
};
use bevy_camera::{visibility::RenderLayers, Camera3d, MainPassResolutionOverride};
use bevy_core_pipeline::{
    mip_generation::experimental::depth::{self, ViewDepthPyramid},
    prepass::{PreviousViewData, PreviousViewUniforms},
};
use bevy_ecs::{
    component::Component,
    entity::{Entity, EntityHashMap, EntityHashSet},
    query::{AnyOf, Has, With, Without},
    resource::Resource,
    system::{Commands, Query, Res, ResMut},
};
use bevy_image::ToExtents;
use bevy_math::{UVec2, Vec4Swizzles};
use bevy_render::{
    render_resource::*,
    renderer::{RenderDevice, RenderQueue},
    sync_world::MainEntity,
    texture::{CachedTexture, TextureCache},
    view::{ExtractedView, ViewUniform, ViewUniforms},
};
use binding_types::*;

/// Manages per-view and per-cluster GPU resources for [`MeshletPlugin`](`super::MeshletPlugin`).
#[derive(Resource)]
pub struct ResourceManager {
    /// Intermediate buffer of cluster IDs for use with rasterizing the visibility buffer
    pub(super) visibility_buffer_raster_clusters: Buffer,
    /// Intermediate buffer of previous counts of clusters in rasterizer buckets
    pub visibility_buffer_raster_cluster_prev_counts: Buffer,
    /// Intermediate buffer of count of clusters to software rasterize
    software_raster_cluster_count: Buffer,
    /// BVH traversal queues
    pub(super) bvh_traversal_queues: [Buffer; 2],
    /// Cluster cull candidate queue
    pub(super) cluster_cull_candidate_queue: Buffer,
    /// Rightmost slot index of [`Self::visibility_buffer_raster_clusters`], [`Self::bvh_traversal_queues`], and [`Self::cluster_cull_candidate_queue`]
    cull_queue_rightmost_slot: u32,

    /// Second pass instance candidates
    second_pass_candidates: Option<Buffer>,
    /// The masked clusters of a culling pass waiting for their raster bin (`raster_bins.wesl`),
    /// [`Self::cull_queue_rightmost_slot`] + 1 slots; made when the scene first has masked bins.
    masked_staging: Option<Buffer>,
    /// Bound in place of [`Self::masked_staging`] while there is none.
    masked_staging_dummy: Buffer,
    /// How much of each culling queue was needed, written by the culling shaders
    pub(crate) capacity: super::capacity::CapacityStats,
    /// Sampler for a depth pyramid
    depth_pyramid_sampler: Sampler,
    /// Dummy texture view for binding depth pyramids with less than the maximum amount of mips
    depth_pyramid_dummy_texture: TextureView,
    /// Bound in place of the previous depth pyramid by views that cull without occlusion: the cull
    /// bind group layouts need a texture there, but these views' shaders never read it.
    no_occlusion_depth_pyramid: TextureView,

    // TODO
    previous_depth_pyramids: EntityHashMap<(UVec2, TextureView)>,

    // Bind group layouts
    pub clear_visibility_buffer_bind_group_layout: BindGroupLayoutDescriptor,
    pub clear_visibility_buffer_shadow_view_bind_group_layout: BindGroupLayoutDescriptor,
    pub first_instance_cull_bind_group_layout: BindGroupLayoutDescriptor,
    pub second_instance_cull_bind_group_layout: BindGroupLayoutDescriptor,
    pub first_bvh_cull_bind_group_layout: BindGroupLayoutDescriptor,
    pub second_bvh_cull_bind_group_layout: BindGroupLayoutDescriptor,
    pub first_meshlet_cull_bind_group_layout: BindGroupLayoutDescriptor,
    pub second_meshlet_cull_bind_group_layout: BindGroupLayoutDescriptor,
    pub visibility_buffer_raster_bind_group_layout: BindGroupLayoutDescriptor,
    pub visibility_buffer_raster_shadow_view_bind_group_layout: BindGroupLayoutDescriptor,
    pub downsample_depth_bind_group_layout: BindGroupLayoutDescriptor,
    pub downsample_depth_shadow_view_bind_group_layout: BindGroupLayoutDescriptor,
    pub resolve_depth_bind_group_layout: BindGroupLayoutDescriptor,
    pub resolve_depth_shadow_view_bind_group_layout: BindGroupLayoutDescriptor,
    pub resolve_material_depth_bind_group_layout: BindGroupLayoutDescriptor,
    pub material_shade_bind_group_layout: BindGroupLayoutDescriptor,
    pub material_tiles_bind_group_layout: BindGroupLayoutDescriptor,
    pub fill_counts_bind_group_layout: BindGroupLayoutDescriptor,
    pub remap_1d_to_2d_dispatch_bind_group_layout: Option<BindGroupLayoutDescriptor>,
    /// Group 0 of the masked raster bins' raster pipelines (camera views).
    pub visibility_buffer_masked_raster_bind_group_layout: BindGroupLayoutDescriptor,
    /// Group 0 of the masked raster bins' depth-only raster pipelines (shadow views).
    pub visibility_buffer_masked_raster_shadow_view_bind_group_layout: BindGroupLayoutDescriptor,
    pub reserve_raster_bins_bind_group_layout: BindGroupLayoutDescriptor,
    pub scatter_raster_bins_bind_group_layout: BindGroupLayoutDescriptor,
}

impl ResourceManager {
    /// Rightmost slot index of the cluster queues (their capacity minus one).
    pub(crate) fn cull_queue_rightmost_slot(&self) -> u32 {
        self.cull_queue_rightmost_slot
    }

    /// Slots of the masked cluster staging queue, 0 while there is none.
    pub(crate) fn masked_staging_slots(&self) -> u32 {
        self.masked_staging
            .as_ref()
            .map_or(0, |b| (b.size() / (2 * size_of::<u32>()) as u64) as u32)
    }

    /// The masked cluster staging queue, or its one-slot stand-in while there is none.
    pub(crate) fn masked_staging(&self) -> &Buffer {
        self.masked_staging
            .as_ref()
            .unwrap_or(&self.masked_staging_dummy)
    }

    /// Slots of the second-pass instance candidate queue.
    pub(crate) fn second_pass_candidate_slots(&self) -> u32 {
        self.second_pass_candidates
            .as_ref()
            .map_or(0, |b| (b.size() / size_of::<u32>() as u64) as u32)
    }

    pub fn new(cluster_buffer_slots: u32, render_device: &RenderDevice) -> Self {
        let needs_dispatch_remap =
            cluster_buffer_slots > render_device.limits().max_compute_workgroups_per_dimension;
        // The IDs are a (u32, u32) of instance and index.
        let cull_queue_size = 2 * cluster_buffer_slots as u64 * size_of::<u32>() as u64;

        Self {
            visibility_buffer_raster_clusters: render_device.create_buffer(&BufferDescriptor {
                label: Some("meshlet_visibility_buffer_raster_clusters"),
                size: cull_queue_size,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            visibility_buffer_raster_cluster_prev_counts: render_device.create_buffer(
                &BufferDescriptor {
                    label: Some("meshlet_visibility_buffer_raster_cluster_prev_counts"),
                    // Software and hardware clusters, and the slots asked for (`fill_counts.wesl`).
                    size: size_of::<u32>() as u64 * 3,
                    usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                },
            ),
            software_raster_cluster_count: render_device.create_buffer(&BufferDescriptor {
                label: Some("meshlet_software_raster_cluster_count"),
                size: size_of::<u32>() as u64,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            bvh_traversal_queues: [
                render_device.create_buffer(&BufferDescriptor {
                    label: Some("meshlet_bvh_traversal_queue_0"),
                    size: cull_queue_size,
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                render_device.create_buffer(&BufferDescriptor {
                    label: Some("meshlet_bvh_traversal_queue_1"),
                    size: cull_queue_size,
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
            ],
            cluster_cull_candidate_queue: render_device.create_buffer(&BufferDescriptor {
                label: Some("meshlet_cluster_cull_candidate_queue"),
                size: cull_queue_size,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            cull_queue_rightmost_slot: cluster_buffer_slots - 1,

            second_pass_candidates: None,
            masked_staging: None,
            masked_staging_dummy: render_device.create_buffer(&BufferDescriptor {
                label: Some("meshlet_masked_staging_dummy"),
                size: 2 * size_of::<u32>() as u64,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            }),
            capacity: super::capacity::CapacityStats::new(render_device),
            depth_pyramid_sampler: render_device.create_sampler(&SamplerDescriptor {
                label: Some("meshlet_depth_pyramid_sampler"),
                ..SamplerDescriptor::default()
            }),
            depth_pyramid_dummy_texture: depth::create_depth_pyramid_dummy_texture(
                render_device,
                "meshlet_depth_pyramid_dummy_texture",
                "meshlet_depth_pyramid_dummy_texture_view",
            ),
            no_occlusion_depth_pyramid: render_device
                .create_texture(&TextureDescriptor {
                    label: Some("meshlet_no_occlusion_depth_pyramid"),
                    size: Extent3d::default(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::R32Float,
                    usage: TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&TextureViewDescriptor::default()),

            previous_depth_pyramids: EntityHashMap::default(),

            // TODO: Buffer min sizes
            clear_visibility_buffer_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_clear_visibility_buffer_bind_group_layout",
                &BindGroupLayoutEntries::single(
                    ShaderStages::COMPUTE,
                    texture_storage_2d(TextureFormat::R64Uint, StorageTextureAccess::WriteOnly),
                ),
            ),
            clear_visibility_buffer_shadow_view_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_clear_visibility_buffer_shadow_view_bind_group_layout",
                &BindGroupLayoutEntries::single(
                    ShaderStages::COMPUTE,
                    texture_storage_2d(TextureFormat::R32Uint, StorageTextureAccess::WriteOnly),
                ),
            ),
            first_instance_cull_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_first_instance_culling_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        texture_2d(TextureSampleType::Float { filterable: false }),
                        uniform_buffer::<ViewUniform>(true),
                        uniform_buffer::<PreviousViewData>(true),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        // Capacity statistics (`capacity.rs`)
                        storage_buffer_sized(false, None),
                    ),
                ),
            ),
            second_instance_cull_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_second_instance_culling_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        texture_2d(TextureSampleType::Float { filterable: false }),
                        uniform_buffer::<ViewUniform>(true),
                        uniform_buffer::<PreviousViewData>(true),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        // Capacity statistics (`capacity.rs`)
                        storage_buffer_sized(false, None),
                    ),
                ),
            ),
            first_bvh_cull_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_first_bvh_culling_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        texture_2d(TextureSampleType::Float { filterable: false }),
                        uniform_buffer::<ViewUniform>(true),
                        uniform_buffer::<PreviousViewData>(true),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        // Capacity statistics (`capacity.rs`)
                        storage_buffer_sized(false, None),
                    ),
                ),
            ),
            second_bvh_cull_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_second_bvh_culling_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        texture_2d(TextureSampleType::Float { filterable: false }),
                        uniform_buffer::<ViewUniform>(true),
                        uniform_buffer::<PreviousViewData>(true),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        // Capacity statistics (`capacity.rs`)
                        storage_buffer_sized(false, None),
                    ),
                ),
            ),
            first_meshlet_cull_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_first_meshlet_culling_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        texture_2d(TextureSampleType::Float { filterable: false }),
                        uniform_buffer::<ViewUniform>(true),
                        uniform_buffer::<PreviousViewData>(true),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        // Capacity statistics (`capacity.rs`)
                        storage_buffer_sized(false, None),
                        // Raster bins: per-instance bin, the view's bins, masked staging
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                    ),
                ),
            ),
            second_meshlet_cull_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_second_meshlet_culling_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        texture_2d(TextureSampleType::Float { filterable: false }),
                        uniform_buffer::<ViewUniform>(true),
                        uniform_buffer::<PreviousViewData>(true),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        // Capacity statistics (`capacity.rs`)
                        storage_buffer_sized(false, None),
                        // Raster bins: per-instance bin, the view's bins, masked staging
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                    ),
                ),
            ),
            downsample_depth_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_downsample_depth_bind_group_layout",
                &BindGroupLayoutEntries::sequential(ShaderStages::COMPUTE, {
                    let write_only_r32float = || {
                        texture_storage_2d(TextureFormat::R32Float, StorageTextureAccess::WriteOnly)
                    };
                    (
                        texture_storage_2d(TextureFormat::R64Uint, StorageTextureAccess::ReadOnly),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        texture_storage_2d(
                            TextureFormat::R32Float,
                            StorageTextureAccess::ReadWrite,
                        ),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        sampler(SamplerBindingType::NonFiltering),
                    )
                }),
            ),
            downsample_depth_shadow_view_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_downsample_depth_shadow_view_bind_group_layout",
                &BindGroupLayoutEntries::sequential(ShaderStages::COMPUTE, {
                    let write_only_r32float = || {
                        texture_storage_2d(TextureFormat::R32Float, StorageTextureAccess::WriteOnly)
                    };
                    (
                        texture_storage_2d(TextureFormat::R32Uint, StorageTextureAccess::ReadOnly),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        texture_storage_2d(
                            TextureFormat::R32Float,
                            StorageTextureAccess::ReadWrite,
                        ),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        write_only_r32float(),
                        sampler(SamplerBindingType::NonFiltering),
                    )
                }),
            ),
            visibility_buffer_raster_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_visibility_buffer_raster_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::FRAGMENT | ShaderStages::VERTEX | ShaderStages::COMPUTE,
                    (
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        texture_storage_2d(TextureFormat::R64Uint, StorageTextureAccess::Atomic),
                        uniform_buffer::<ViewUniform>(true),
                    ),
                ),
            ),
            visibility_buffer_raster_shadow_view_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_visibility_buffer_raster_shadow_view_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::FRAGMENT | ShaderStages::VERTEX | ShaderStages::COMPUTE,
                    (
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        texture_storage_2d(TextureFormat::R32Uint, StorageTextureAccess::Atomic),
                        uniform_buffer::<ViewUniform>(true),
                    ),
                ),
            ),
            resolve_depth_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_resolve_depth_bind_group_layout",
                &BindGroupLayoutEntries::single(
                    ShaderStages::FRAGMENT,
                    texture_storage_2d(TextureFormat::R64Uint, StorageTextureAccess::ReadOnly),
                ),
            ),
            resolve_depth_shadow_view_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_resolve_depth_shadow_view_bind_group_layout",
                &BindGroupLayoutEntries::single(
                    ShaderStages::FRAGMENT,
                    texture_storage_2d(TextureFormat::R32Uint, StorageTextureAccess::ReadOnly),
                ),
            ),
            resolve_material_depth_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_resolve_material_depth_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::FRAGMENT,
                    (
                        texture_storage_2d(TextureFormat::R64Uint, StorageTextureAccess::ReadOnly),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                    ),
                ),
            ),
            material_shade_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_mesh_material_shade_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::FRAGMENT,
                    (
                        texture_storage_2d(TextureFormat::R64Uint, StorageTextureAccess::ReadOnly),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        // The material tiles, read by the vertex shader that places them.
                        storage_buffer_read_only_sized(false, None)
                            .visibility(ShaderStages::VERTEX),
                        storage_buffer_read_only_sized(false, None)
                            .visibility(ShaderStages::VERTEX),
                    ),
                ),
            ),
            material_tiles_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_material_tiles_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        texture_depth_2d(),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        uniform_buffer::<ViewUniform>(true),
                    ),
                ),
            ),
            fill_counts_bind_group_layout: if needs_dispatch_remap {
                BindGroupLayoutDescriptor::new(
                    "meshlet_fill_counts_bind_group_layout",
                    &BindGroupLayoutEntries::sequential(
                        ShaderStages::COMPUTE,
                        (
                            storage_buffer_sized(false, None),
                            storage_buffer_sized(false, None),
                            storage_buffer_sized(false, None),
                            // The raster bins (masked clusters of the pass)
                            storage_buffer_sized(false, None),
                            storage_buffer_sized(false, None),
                        ),
                    ),
                )
            } else {
                BindGroupLayoutDescriptor::new(
                    "meshlet_fill_counts_bind_group_layout",
                    &BindGroupLayoutEntries::sequential(
                        ShaderStages::COMPUTE,
                        (
                            storage_buffer_sized(false, None),
                            storage_buffer_sized(false, None),
                            storage_buffer_sized(false, None),
                            // The raster bins (masked clusters of the pass)
                            storage_buffer_sized(false, None),
                        ),
                    ),
                )
            },
            visibility_buffer_masked_raster_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_visibility_buffer_masked_raster_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::FRAGMENT | ShaderStages::VERTEX | ShaderStages::COMPUTE,
                    (
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        texture_storage_2d(TextureFormat::R64Uint, StorageTextureAccess::Atomic),
                        uniform_buffer::<ViewUniform>(true),
                        // UV0 and the raster bins
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                    ),
                ),
            ),
            visibility_buffer_masked_raster_shadow_view_bind_group_layout:
                BindGroupLayoutDescriptor::new(
                    "meshlet_visibility_buffer_masked_raster_shadow_view_bind_group_layout",
                    &BindGroupLayoutEntries::sequential(
                        ShaderStages::FRAGMENT | ShaderStages::VERTEX | ShaderStages::COMPUTE,
                        (
                            storage_buffer_read_only_sized(false, None),
                            storage_buffer_read_only_sized(false, None),
                            storage_buffer_read_only_sized(false, None),
                            storage_buffer_read_only_sized(false, None),
                            storage_buffer_read_only_sized(false, None),
                            storage_buffer_read_only_sized(false, None),
                            storage_buffer_read_only_sized(false, None),
                            texture_storage_2d(
                                TextureFormat::R32Uint,
                                StorageTextureAccess::Atomic,
                            ),
                            uniform_buffer::<ViewUniform>(true),
                            // UV0 and the raster bins
                            storage_buffer_read_only_sized(false, None),
                            storage_buffer_read_only_sized(false, None),
                        ),
                    ),
                ),
            reserve_raster_bins_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_reserve_raster_bins_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        // The bins' software raster dispatches, the opaque software raster's
                        // dispatch and cluster count (`remap_1d_to_2d`)
                        storage_buffer_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                    ),
                ),
            ),
            scatter_raster_bins_bind_group_layout: BindGroupLayoutDescriptor::new(
                "meshlet_scatter_raster_bins_bind_group_layout",
                &BindGroupLayoutEntries::sequential(
                    ShaderStages::COMPUTE,
                    (
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_read_only_sized(false, None),
                        storage_buffer_sized(false, None),
                        storage_buffer_sized(false, None),
                        // Capacity statistics (`capacity.rs`)
                        storage_buffer_sized(false, None),
                    ),
                ),
            ),
            remap_1d_to_2d_dispatch_bind_group_layout: needs_dispatch_remap.then(|| {
                BindGroupLayoutDescriptor::new(
                    "meshlet_remap_1d_to_2d_dispatch_bind_group_layout",
                    &BindGroupLayoutEntries::sequential(
                        ShaderStages::COMPUTE,
                        (
                            storage_buffer_sized(false, None),
                            storage_buffer_sized(false, None),
                        ),
                    ),
                )
            }),
        }
    }
}

// ------------ TODO: Everything under here needs to be rewritten and cached ------------

#[derive(Component)]
pub struct MeshletViewResources {
    pub scene_instance_count: u32,
    /// The instances compute passes wrote, culled after the entities'.
    pub(crate) gpu_instances: Vec<MeshletProducerRange>,
    pub rightmost_slot: u32,
    pub max_bvh_depth: u32,
    instance_visibility: Buffer,
    pub dummy_render_target: CachedTexture,
    pub visibility_buffer: CachedTexture,
    pub second_pass_count: Buffer,
    pub second_pass_dispatch: Buffer,
    pub second_pass_candidates: Buffer,
    pub first_bvh_cull_count_front: Buffer,
    pub first_bvh_cull_dispatch_front: Buffer,
    pub first_bvh_cull_count_back: Buffer,
    pub first_bvh_cull_dispatch_back: Buffer,
    pub first_bvh_cull_queue: Buffer,
    pub second_bvh_cull_count_front: Buffer,
    pub second_bvh_cull_dispatch_front: Buffer,
    pub second_bvh_cull_count_back: Buffer,
    pub second_bvh_cull_dispatch_back: Buffer,
    pub second_bvh_cull_queue: Buffer,
    pub front_meshlet_cull_count: Buffer,
    pub front_meshlet_cull_dispatch: Buffer,
    pub back_meshlet_cull_count: Buffer,
    pub back_meshlet_cull_dispatch: Buffer,
    pub meshlet_cull_queue: Buffer,
    pub visibility_buffer_software_raster_indirect_args: Buffer,
    pub visibility_buffer_hardware_raster_indirect_args: Buffer,
    /// The view's raster bins (`MeshletRasterBins` in `bindings.wesl`), zeroed.
    pub raster_bins: Buffer,
    /// Bins including the opaque bin 0; camera and shadow views draw the masked ones.
    pub raster_bin_count: u32,
    /// One [`DrawIndirectArgs`] per bin (bin 0's unused), written by `reserve_raster_bins`.
    pub masked_raster_indirect_args: Buffer,
    /// One [`DispatchIndirectArgs`] per bin (bin 0's unused) for the bin's software raster, written
    /// by `reserve_raster_bins`.
    pub masked_software_raster_indirect_args: Buffer,
    /// The dispatch of `scatter_raster_bins`, written by `reserve_raster_bins`.
    pub scatter_raster_bins_dispatch: Buffer,
    /// Slots of the masked staging queue bound to this view's cluster culls.
    pub masked_staging_slots: u32,
    /// `None` for views that cull without occlusion, see [`Self::occlusion_culling`].
    pub depth_pyramid: Option<ViewDepthPyramid>,
    previous_depth_pyramid: TextureView,
    pub material_depth: Option<CachedTexture>,
    /// Per-pixel [`StandInGroup`](crate::StandInGroup), see [`ViewStandInGroups`].
    pub stand_in_groups: Option<CachedTexture>,
    /// With [`Self::material_depth`].
    pub material_tiles: Option<MeshletMaterialTiles>,
    pub view_size: UVec2,
    not_shadow_view: bool,
}

/// The screen tiles each material covers, built from the material depth by `material_tiles.wesl`,
/// so that a material pass draws a quad per covered tile instead of a fullscreen triangle per
/// material in the scene: the cost follows the covered pixels, not the scene's material count.
pub struct MeshletMaterialTiles {
    /// Per material: its tile count, then its cursor into its range of [`Self::tiles`]. Slot 0
    /// (no material) is the allocator of the ranges.
    counts: Buffer,
    /// Per material: the start of its range of [`Self::tiles`].
    offsets: Buffer,
    /// The tile IDs of every material, in one range per material.
    tiles: Buffer,
    /// Per material: [`DrawIndirectArgs`] drawing its tiles.
    pub draws: Buffer,
    /// Tiles in x and y, one workgroup each.
    pub grid: UVec2,
    /// Material IDs, the allocate dispatch's thread count.
    pub material_count: u32,
}

/// Edge length in pixels of a material tile (`MESHLET_MATERIAL_TILE_SIZE` in `bindings.wesl`).
///
/// 64 as in Nanite: a tile costs a 6-vertex instance per material in it and a workgroup to
/// classify, and its pixels without the material are rejected by the depth test. 32 pixel tiles
/// fit material edges tighter but quadruple the tile entries and vertices; at 64, a 2560x1440 view
/// has 920 tiles.
const MATERIAL_TILE_SIZE: u32 = 64;

/// The tile list holds this many materials per tile on average. A material that does not fit
/// falls back to drawing every tile.
const MATERIAL_TILE_LIST_MATERIALS_PER_TILE: u32 = 64;

impl MeshletViewResources {
    /// Whether the view draws masked raster bins: the scene has masked bins. Camera and shadow views
    /// draw them alike (shadow views with their depth-only pipelines, P5a.3).
    pub fn draws_masked_bins(&self) -> bool {
        self.raster_bin_count > 1
    }

    /// Whether this view culls in two passes against depth pyramids (the camera, point and spot
    /// light shadow views), or in a single pass with frustum and LOD culling only (directional
    /// light cascades).
    pub fn occlusion_culling(&self) -> bool {
        self.depth_pyramid.is_some()
    }
}

#[derive(Component)]
pub struct MeshletViewBindGroups {
    pub clear_visibility_buffer: BindGroup,
    pub first_instance_cull: BindGroup,
    pub second_instance_cull: BindGroup,
    pub first_bvh_cull_ping: BindGroup,
    pub first_bvh_cull_pong: BindGroup,
    pub second_bvh_cull_ping: BindGroup,
    pub second_bvh_cull_pong: BindGroup,
    pub first_meshlet_cull: BindGroup,
    pub second_meshlet_cull: BindGroup,
    /// `None` for views without a depth pyramid.
    pub downsample_depth: Option<BindGroup>,
    pub visibility_buffer_raster: BindGroup,
    pub resolve_depth: BindGroup,
    pub resolve_material_depth: Option<BindGroup>,
    pub material_shade: Option<BindGroup>,
    pub material_tiles: Option<BindGroup>,
    pub remap_1d_to_2d_dispatch: Option<BindGroup>,
    pub fill_counts: BindGroup,
    /// Group 0 of the masked raster bins, for views that draw them.
    pub visibility_buffer_masked_raster: Option<BindGroup>,
    pub reserve_raster_bins: BindGroup,
    pub scatter_raster_bins: BindGroup,
}

/// In which shadow views an instance casts (`InstanceManager::instances`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowCasting {
    /// Every shadow view: the per-view chain's (directional cascades, point and spot lights) and the
    /// virtual shadow map's batched chain. Masked instances draw through their raster bins in both.
    All,
    /// No shadow view (`NotShadowCaster`, free slots, hidden instances).
    None,
}

/// The kind of view instance visibility bits are built for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstanceView {
    Camera,
    /// A shadow view of the per-view chain (cascade, point or spot light), or a virtual shadow map's
    /// batched chain (`virtual_shadow.rs`).
    Shadow,
}

impl InstanceView {
    /// Whether an instance that casts as `casting` is drawn in this kind of view.
    pub fn draws(self, casting: ShadowCasting) -> bool {
        match self {
            InstanceView::Camera => true,
            InstanceView::Shadow => casting != ShadowCasting::None,
        }
    }
}

/// One bit per instance, set when the instance is hidden in a view: its render layers do not
/// intersect the view's, or the view is a shadow view the instance does not cast in.
///
/// Every instance gets a bit, hidden or not, so the buffer always covers all instance IDs. The
/// meshlet shaders run without bounds checks: when the words stopped at the last hidden instance
/// (an empty vector for a camera that hides nothing), instance culling read past the end of the
/// buffer, and the bits it found there hid random instances, the same ones frame after frame.
pub(super) fn instance_visibility_words(
    instances: &[(MainEntity, RenderLayers, ShadowCasting)],
    view_layers: &RenderLayers,
    view: InstanceView,
) -> Vec<u32> {
    let mut words = vec![0u32; instances.len().div_ceil(32).max(1)];
    for (index, instance) in instances.iter().enumerate() {
        if hidden_in(instance, view_layers, view) {
            words[index / 32] |= 1 << (index % 32);
        }
    }
    words
}

/// Whether an instance's bit is set in the view (see [`instance_visibility_words`]).
fn hidden_in(
    (_, layers, casting): &(MainEntity, RenderLayers, ShadowCasting),
    view_layers: &RenderLayers,
    view: InstanceView,
) -> bool {
    !view_layers.intersects(layers) || !view.draws(*casting)
}

/// Brings [`instance_visibility_words`] up to date after the `changed` slots (new and freed ones
/// included), reading no other instance. Only words that differ are marked for upload.
pub(super) fn follow_instance_visibility_words(
    words: &mut SlotBuffer<u32>,
    instances: &[(MainEntity, RenderLayers, ShadowCasting)],
    changed: &[u32],
    view_layers: &RenderLayers,
    view: InstanceView,
) {
    let len = instances.len().div_ceil(32).max(1) as u32;
    words.truncate(len);
    while words.len() < len {
        words.set(words.len(), 0);
    }
    // The bits past the last instance are clear.
    let used = instances.len() - (len as usize - 1) * 32;
    let mask = u32::MAX.checked_shr(32 - used as u32).unwrap_or(0);
    if *words.get(len - 1) & !mask != 0 {
        *words.get_mut(len - 1) &= mask;
    }
    for &slot in changed {
        let Some(instance) = instances.get(slot as usize) else {
            continue;
        };
        let (word, bit) = (slot / 32, 1 << (slot % 32));
        let old = *words.get(word);
        let new = if hidden_in(instance, view_layers, view) {
            old | bit
        } else {
            old & !bit
        };
        if new != old {
            words.set(word, new);
        }
    }
}

/// Drops what two per-view maps hold for views that are not `live` any more.
fn forget_despawned_views<P, V>(
    pyramids: &mut EntityHashMap<P>,
    visibility: &mut EntityHashMap<V>,
    live: impl Fn(Entity) -> bool,
) {
    pyramids.retain(|&view, _| live(view));
    visibility.retain(|&view, _| live(view));
}

// TODO: Cache things per-view and skip running this system / optimize this system
pub fn prepare_meshlet_per_frame_resources(
    mut resource_manager: ResMut<ResourceManager>,
    mut instance_manager: ResMut<InstanceManager>,
    mut producers: ResMut<MeshletInstanceProducers>,
    pipeline_cache: Res<PipelineCache>,
    views: Query<
        (
            Entity,
            &ExtractedView,
            Option<&RenderLayers>,
            AnyOf<(&Camera3d, &ShadowView)>,
            Option<&LightEntity>,
            Has<CachedShadowView>,
            Has<RequestStandInGroups>,
            Option<&MainPassResolutionOverride>,
        ),
        Without<NoMeshletRendering>,
    >,
    meshlet_camera_lights: Query<&ViewLightEntities, (With<Camera3d>, Without<NoMeshletRendering>)>,
    raster_bins: Res<MeshletRasterBins>,
    mut texture_cache: ResMut<TextureCache>,
    render_queue: Res<RenderQueue>,
    render_device: Res<RenderDevice>,
    mut commands: Commands,
) {
    producers.clear_ranges();
    if instance_manager.scene_instance_count == 0 {
        return;
    }

    let instance_manager = instance_manager.as_mut();

    // Only the slots written since the last frame (`instance_slots.rs`).
    instance_manager.reserve_gpu_slots(producers.reserved());
    instance_manager.write_buffers(&render_device, &render_queue);
    producers.prepare_ranges(
        instance_manager,
        &pipeline_cache,
        &render_device,
        &render_queue,
    );

    // The masked staging queue, once the scene has masked bins: as many slots as the raster
    // cluster queue, so it holds every masked cluster that queue could take.
    if raster_bins.has_masked_bins() && resource_manager.masked_staging.is_none() {
        resource_manager.masked_staging = Some(render_device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_masked_staging"),
            size: 2
                * size_of::<u32>() as u64
                * (resource_manager.cull_queue_rightmost_slot as u64 + 1),
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        }));
    }
    let raster_bin_count = raster_bins.bin_count();
    let masked_staging_slots = resource_manager.masked_staging_slots();

    // Every instance could be a candidate: the entities', and those compute passes write.
    let gpu_instances: Vec<MeshletProducerRange> = producers.ranges().cloned().collect();
    let instance_ids = instance_manager.scene_instance_count + producers.reserved();
    let needed_buffer_size = 4 * instance_ids as u64;
    let second_pass_candidates = match &mut resource_manager.second_pass_candidates {
        Some(buffer) if buffer.size() >= needed_buffer_size => buffer.clone(),
        slot => {
            let buffer = render_device.create_buffer(&BufferDescriptor {
                label: Some("meshlet_second_pass_candidates"),
                size: needed_buffer_size,
                usage: BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            *slot = Some(buffer.clone());
            buffer
        }
    };

    // Directional light cascades belong to one camera. Only those of cameras with meshlet rendering
    // need meshlet resources; point and spot light shadow views are shared by all cameras.
    let meshlet_cascades: EntityHashSet = meshlet_camera_lights
        .iter()
        .flat_map(|lights| lights.lights.iter().copied())
        .collect();

    // A despawned view's pyramid and visibility bits would stay for good.
    forget_despawned_views(
        &mut resource_manager.previous_depth_pyramids,
        &mut instance_manager.view_instance_visibility,
        |view| views.contains(view),
    );

    for (
        view_entity,
        view,
        render_layers,
        (_, shadow_view),
        light_entity,
        cached,
        wants_stand_in_groups,
        resolution_override,
    ) in &views
    {
        if matches!(light_entity, Some(LightEntity::Directional { .. }))
            && !meshlet_cascades.contains(&view_entity)
        {
            continue;
        }
        // A cascade whose map is kept from an earlier frame is not rasterized: drop last frame's
        // per-frame resources, and keep its previous depth pyramid for when it is drawn again.
        if cached {
            // The face of a kept point light map holds nothing until it is drawn again: its pyramid
            // would cost more than the face itself.
            if !matches!(light_entity, Some(LightEntity::Directional { .. })) {
                resource_manager
                    .previous_depth_pyramids
                    .remove(&view_entity);
            }
            commands
                .entity(view_entity)
                .remove::<(MeshletViewResources, MeshletViewBindGroups)>();
            continue;
        }
        let not_shadow_view = shadow_view.is_none();
        // The main passes render into the top-left `resolution_override` part of the view (dynamic
        // resolution, DLSS): the visibility buffer and everything sized after it follow.
        let view_size = resolution_override.map_or(view.viewport.zw(), |o| o.0);

        // Follows the instances whose visibility changed since this view's last frame.
        let mut bits = instance_manager
            .view_instance_visibility
            .remove(&view_entity)
            .unwrap_or_default();
        let instance_visibility = bits.update(
            instance_manager,
            render_layers.unwrap_or(&RenderLayers::default()),
            if shadow_view.is_some() {
                InstanceView::Shadow
            } else {
                InstanceView::Camera
            },
            &render_device,
            &render_queue,
        );
        instance_manager
            .view_instance_visibility
            .insert(view_entity, bits);

        // TODO: Remove this once wgpu allows render passes with no attachments
        let dummy_render_target = texture_cache.get(
            &render_device,
            TextureDescriptor {
                label: Some("meshlet_dummy_render_target"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::R8Uint,
                usage: TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            },
        );

        let visibility_buffer = texture_cache.get(
            &render_device,
            TextureDescriptor {
                label: Some("meshlet_visibility_buffer"),
                size: view_size.to_extents(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: if not_shadow_view {
                    TextureFormat::R64Uint
                } else {
                    TextureFormat::R32Uint
                },
                usage: TextureUsages::STORAGE_ATOMIC | TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            },
        );

        let second_pass_count = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("meshlet_second_pass_count"),
            contents: bytemuck::bytes_of(&0u32),
            usage: BufferUsages::STORAGE,
        });
        let second_pass_dispatch = render_device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("meshlet_second_pass_dispatch"),
            contents: DispatchIndirectArgs { x: 0, y: 1, z: 1 }.as_bytes(),
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
        });

        // One count and one dispatch slot per BVH level (`max_bvh_depth` levels, plus the slot the
        // last level appends to), zeroed here, so no level needs a clear. Level L reads slot L of one
        // side and appends to slot L + 1 of the other: an indirect buffer cannot also be bound for
        // writing in the same dispatch. The front holds the even levels, the back the odd ones.
        let bvh_levels = instance_manager.max_bvh_depth as usize + 1;
        let bvh_cull_counts = vec![0u32; bvh_levels];
        let bvh_cull_counts = bytemuck::cast_slice(&bvh_cull_counts);
        let bvh_cull_dispatches = DispatchIndirectArgs { x: 0, y: 1, z: 1 }
            .as_bytes()
            .repeat(bvh_levels);

        let first_bvh_cull_count_front =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_first_bvh_cull_count_front"),
                contents: bvh_cull_counts,
                usage: BufferUsages::STORAGE,
            });
        let first_bvh_cull_dispatch_front =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_first_bvh_cull_dispatch_front"),
                contents: &bvh_cull_dispatches,
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            });
        let first_bvh_cull_count_back =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_first_bvh_cull_count_back"),
                contents: bvh_cull_counts,
                usage: BufferUsages::STORAGE,
            });
        let first_bvh_cull_dispatch_back =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_first_bvh_cull_dispatch_back"),
                contents: &bvh_cull_dispatches,
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            });

        let second_bvh_cull_count_front =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_second_bvh_cull_count_front"),
                contents: bvh_cull_counts,
                usage: BufferUsages::STORAGE,
            });
        let second_bvh_cull_dispatch_front =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_second_bvh_cull_dispatch_front"),
                contents: &bvh_cull_dispatches,
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            });
        let second_bvh_cull_count_back =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_second_bvh_cull_count_back"),
                contents: bvh_cull_counts,
                usage: BufferUsages::STORAGE,
            });
        let second_bvh_cull_dispatch_back =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_second_bvh_cull_dispatch_back"),
                contents: &bvh_cull_dispatches,
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            });

        let front_meshlet_cull_count =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_front_meshlet_cull_count"),
                contents: bytemuck::bytes_of(&0u32),
                usage: BufferUsages::STORAGE,
            });
        let front_meshlet_cull_dispatch =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_front_meshlet_cull_dispatch"),
                contents: DispatchIndirectArgs { x: 0, y: 1, z: 1 }.as_bytes(),
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            });
        let back_meshlet_cull_count =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_back_meshlet_cull_count"),
                contents: bytemuck::bytes_of(&0u32),
                usage: BufferUsages::STORAGE,
            });
        let back_meshlet_cull_dispatch =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_back_meshlet_cull_dispatch"),
                contents: DispatchIndirectArgs { x: 0, y: 1, z: 1 }.as_bytes(),
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            });

        let visibility_buffer_software_raster_indirect_args = render_device
            .create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_visibility_buffer_software_raster_indirect_args"),
                contents: DispatchIndirectArgs { x: 0, y: 1, z: 1 }.as_bytes(),
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            });

        let visibility_buffer_hardware_raster_indirect_args = render_device
            .create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_visibility_buffer_hardware_raster_indirect_args"),
                contents: DrawIndirectArgs {
                    vertex_count: 128 * 3,
                    instance_count: 0,
                    first_vertex: 0,
                    first_instance: 0,
                }
                .as_bytes(),
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            });

        // A 16-byte head (staging count, masked totals) and 32 bytes per bin, zeroed.
        let raster_bins = render_device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_raster_bins"),
            size: 16 + 32 * raster_bin_count as u64,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let masked_raster_indirect_args = render_device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_masked_raster_indirect_args"),
            size: size_of::<DrawIndirectArgs>() as u64 * raster_bin_count as u64,
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let masked_software_raster_indirect_args = render_device.create_buffer(&BufferDescriptor {
            label: Some("meshlet_masked_software_raster_indirect_args"),
            size: size_of::<DispatchIndirectArgs>() as u64 * raster_bin_count as u64,
            usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            mapped_at_creation: false,
        });
        let scatter_raster_bins_dispatch =
            render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_scatter_raster_bins_dispatch"),
                contents: DispatchIndirectArgs { x: 0, y: 1, z: 1 }.as_bytes(),
                usage: BufferUsages::STORAGE | BufferUsages::INDIRECT,
            });

        // Directional light cascades cull in a single pass with frustum and LOD culling only: few
        // models cast meshlet shadows, so occlusion culls little there, while the two-pass chain's
        // pyramids, second cull and second raster cost the same for every cascade. Such a view gets
        // no pyramid, and drops the one it kept from an earlier frame, so a view that switches back
        // starts from its own fresh pyramid like a new view.
        let depth_pyramid =
            (!matches!(light_entity, Some(LightEntity::Directional { .. }))).then(|| {
                ViewDepthPyramid::new(
                    &render_device,
                    &mut texture_cache,
                    &resource_manager.depth_pyramid_dummy_texture,
                    view_size,
                    "meshlet_depth_pyramid",
                    "meshlet_depth_pyramid_texture_view",
                )
            });

        let previous_depth_pyramid = match &depth_pyramid {
            Some(depth_pyramid) => {
                // A pyramid of another size (the resolution changed) does not match this frame's
                // pixels.
                let previous_depth_pyramid =
                    match resource_manager.previous_depth_pyramids.get(&view_entity) {
                        Some((size, texture_view)) if *size == view_size => texture_view.clone(),
                        _ => depth_pyramid.all_mips.clone(),
                    };
                resource_manager
                    .previous_depth_pyramids
                    .insert(view_entity, (view_size, depth_pyramid.all_mips.clone()));
                previous_depth_pyramid
            }
            None => {
                resource_manager
                    .previous_depth_pyramids
                    .remove(&view_entity);
                resource_manager.no_occlusion_depth_pyramid.clone()
            }
        };

        // Full size: the material shading passes draw into the view's full-size targets with the main
        // pass's viewport, and this is their depth attachment.
        let material_depth = TextureDescriptor {
            label: Some("meshlet_material_depth"),
            size: view.viewport.zw().to_extents(),
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Depth16Unorm,
            // Read by the material tile classification.
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        };

        // Resolved next to the material depth, only for views that ask (ray-traced lighting).
        let stand_in_groups = (not_shadow_view && wants_stand_in_groups).then(|| {
            texture_cache.get(
                &render_device,
                TextureDescriptor {
                    label: Some("meshlet_stand_in_groups"),
                    size: view.viewport.zw().to_extents(),
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: TextureFormat::R32Uint,
                    usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                },
            )
        });
        if let Some(texture) = &stand_in_groups {
            commands
                .entity(view_entity)
                .insert(ViewStandInGroups(texture.default_view.clone()));
        }

        let material_tiles = not_shadow_view.then(|| {
            let grid = UVec2::new(
                view_size.x.div_ceil(MATERIAL_TILE_SIZE),
                view_size.y.div_ceil(MATERIAL_TILE_SIZE),
            );
            let material_count = instance_manager.material_id_count();
            let tile_list_size =
                grid.x * grid.y * material_count.min(MATERIAL_TILE_LIST_MATERIALS_PER_TILE);
            // Created zeroed every frame: the counts need no clear, and a material whose tiles
            // were not classified (pipelines still compiling) draws nothing.
            let per_material_buffer = |label, size: usize, usage| {
                render_device.create_buffer(&BufferDescriptor {
                    label: Some(label),
                    size: (material_count as usize * size) as u64,
                    usage,
                    mapped_at_creation: false,
                })
            };
            MeshletMaterialTiles {
                counts: per_material_buffer(
                    "meshlet_material_tile_counts",
                    size_of::<u32>(),
                    BufferUsages::STORAGE,
                ),
                offsets: per_material_buffer(
                    "meshlet_material_tile_offsets",
                    size_of::<u32>(),
                    BufferUsages::STORAGE,
                ),
                tiles: render_device.create_buffer(&BufferDescriptor {
                    label: Some("meshlet_material_tiles"),
                    size: tile_list_size as u64 * size_of::<u32>() as u64,
                    usage: BufferUsages::STORAGE,
                    mapped_at_creation: false,
                }),
                draws: per_material_buffer(
                    "meshlet_material_tile_draws",
                    size_of::<DrawIndirectArgs>(),
                    BufferUsages::STORAGE | BufferUsages::INDIRECT,
                ),
                grid,
                material_count,
            }
        });

        commands.entity(view_entity).insert(MeshletViewResources {
            scene_instance_count: instance_manager.scene_instance_count,
            gpu_instances: gpu_instances.clone(),
            rightmost_slot: resource_manager.cull_queue_rightmost_slot,
            max_bvh_depth: instance_manager.max_bvh_depth,
            instance_visibility,
            dummy_render_target,
            visibility_buffer,
            second_pass_count,
            second_pass_dispatch,
            second_pass_candidates: second_pass_candidates.clone(),
            first_bvh_cull_count_front,
            first_bvh_cull_dispatch_front,
            first_bvh_cull_count_back,
            first_bvh_cull_dispatch_back,
            first_bvh_cull_queue: resource_manager.bvh_traversal_queues[0].clone(),
            second_bvh_cull_count_front,
            second_bvh_cull_dispatch_front,
            second_bvh_cull_count_back,
            second_bvh_cull_dispatch_back,
            second_bvh_cull_queue: resource_manager.bvh_traversal_queues[1].clone(),
            front_meshlet_cull_count,
            front_meshlet_cull_dispatch,
            back_meshlet_cull_count,
            back_meshlet_cull_dispatch,
            meshlet_cull_queue: resource_manager.cluster_cull_candidate_queue.clone(),
            visibility_buffer_software_raster_indirect_args,
            visibility_buffer_hardware_raster_indirect_args,
            raster_bins,
            raster_bin_count,
            masked_raster_indirect_args,
            masked_software_raster_indirect_args,
            scatter_raster_bins_dispatch,
            masked_staging_slots,
            depth_pyramid,
            previous_depth_pyramid,
            material_depth: not_shadow_view
                .then(|| texture_cache.get(&render_device, material_depth)),
            stand_in_groups,
            material_tiles,
            view_size,
            not_shadow_view,
        });
    }
}

pub fn prepare_meshlet_view_bind_groups(
    meshlet_mesh_manager: Res<MeshletMeshManager>,
    resource_manager: Res<ResourceManager>,
    instance_manager: Res<InstanceManager>,
    views: Query<(Entity, &MeshletViewResources)>,
    view_uniforms: Res<ViewUniforms>,
    previous_view_uniforms: Res<PreviousViewUniforms>,
    render_device: Res<RenderDevice>,
    pipeline_cache: Res<PipelineCache>,
    mut commands: Commands,
) {
    let (Some(view_uniforms), Some(previous_view_uniforms)) = (
        view_uniforms.uniforms.binding(),
        previous_view_uniforms.uniforms.binding(),
    ) else {
        return;
    };

    // Bound to the cluster culls; views without masked bins never write it.
    let masked_staging = resource_manager.masked_staging();

    // TODO: Some of these bind groups can be reused across multiple views
    for (view_entity, view_resources) in &views {
        let clear_visibility_buffer = render_device.create_bind_group(
            "meshlet_clear_visibility_buffer_bind_group",
            &pipeline_cache.get_bind_group_layout(if view_resources.not_shadow_view {
                &resource_manager.clear_visibility_buffer_bind_group_layout
            } else {
                &resource_manager.clear_visibility_buffer_shadow_view_bind_group_layout
            }),
            &BindGroupEntries::single(&view_resources.visibility_buffer.default_view),
        );

        let first_instance_cull = render_device.create_bind_group(
            "meshlet_first_instance_cull_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.first_instance_cull_bind_group_layout),
            &BindGroupEntries::sequential((
                &view_resources.previous_depth_pyramid,
                view_uniforms.clone(),
                previous_view_uniforms.clone(),
                instance_manager.instance_uniforms.binding().unwrap(),
                view_resources.instance_visibility.as_entire_binding(),
                instance_manager.instance_aabbs.binding().unwrap(),
                instance_manager.instance_bvh_root_nodes.binding().unwrap(),
                view_resources
                    .first_bvh_cull_count_front
                    .as_entire_binding(),
                view_resources
                    .first_bvh_cull_dispatch_front
                    .as_entire_binding(),
                view_resources.first_bvh_cull_queue.as_entire_binding(),
                view_resources.second_pass_count.as_entire_binding(),
                view_resources.second_pass_dispatch.as_entire_binding(),
                view_resources.second_pass_candidates.as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
            )),
        );

        let second_instance_cull = render_device.create_bind_group(
            "meshlet_second_instance_cull_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.second_instance_cull_bind_group_layout),
            &BindGroupEntries::sequential((
                &view_resources.previous_depth_pyramid,
                view_uniforms.clone(),
                previous_view_uniforms.clone(),
                instance_manager.instance_uniforms.binding().unwrap(),
                view_resources.instance_visibility.as_entire_binding(),
                instance_manager.instance_aabbs.binding().unwrap(),
                instance_manager.instance_bvh_root_nodes.binding().unwrap(),
                view_resources
                    .second_bvh_cull_count_front
                    .as_entire_binding(),
                view_resources
                    .second_bvh_cull_dispatch_front
                    .as_entire_binding(),
                view_resources.second_bvh_cull_queue.as_entire_binding(),
                view_resources.second_pass_count.as_entire_binding(),
                view_resources.second_pass_candidates.as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
            )),
        );

        let first_bvh_cull_ping = render_device.create_bind_group(
            "meshlet_first_bvh_cull_ping_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.first_bvh_cull_bind_group_layout),
            &BindGroupEntries::sequential((
                &view_resources.previous_depth_pyramid,
                view_uniforms.clone(),
                previous_view_uniforms.clone(),
                meshlet_mesh_manager.bvh_nodes.binding(),
                instance_manager.instance_uniforms.binding().unwrap(),
                view_resources
                    .first_bvh_cull_count_front
                    .as_entire_binding(),
                view_resources.first_bvh_cull_count_back.as_entire_binding(),
                view_resources
                    .first_bvh_cull_dispatch_back
                    .as_entire_binding(),
                view_resources.first_bvh_cull_queue.as_entire_binding(),
                view_resources.front_meshlet_cull_count.as_entire_binding(),
                view_resources.back_meshlet_cull_count.as_entire_binding(),
                view_resources
                    .front_meshlet_cull_dispatch
                    .as_entire_binding(),
                view_resources
                    .back_meshlet_cull_dispatch
                    .as_entire_binding(),
                view_resources.meshlet_cull_queue.as_entire_binding(),
                view_resources
                    .second_bvh_cull_count_front
                    .as_entire_binding(),
                view_resources
                    .second_bvh_cull_dispatch_front
                    .as_entire_binding(),
                view_resources.second_bvh_cull_queue.as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
            )),
        );

        let first_bvh_cull_pong = render_device.create_bind_group(
            "meshlet_first_bvh_cull_pong_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.first_bvh_cull_bind_group_layout),
            &BindGroupEntries::sequential((
                &view_resources.previous_depth_pyramid,
                view_uniforms.clone(),
                previous_view_uniforms.clone(),
                meshlet_mesh_manager.bvh_nodes.binding(),
                instance_manager.instance_uniforms.binding().unwrap(),
                view_resources.first_bvh_cull_count_back.as_entire_binding(),
                view_resources
                    .first_bvh_cull_count_front
                    .as_entire_binding(),
                view_resources
                    .first_bvh_cull_dispatch_front
                    .as_entire_binding(),
                view_resources.first_bvh_cull_queue.as_entire_binding(),
                view_resources.front_meshlet_cull_count.as_entire_binding(),
                view_resources.back_meshlet_cull_count.as_entire_binding(),
                view_resources
                    .front_meshlet_cull_dispatch
                    .as_entire_binding(),
                view_resources
                    .back_meshlet_cull_dispatch
                    .as_entire_binding(),
                view_resources.meshlet_cull_queue.as_entire_binding(),
                view_resources
                    .second_bvh_cull_count_front
                    .as_entire_binding(),
                view_resources
                    .second_bvh_cull_dispatch_front
                    .as_entire_binding(),
                view_resources.second_bvh_cull_queue.as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
            )),
        );

        let second_bvh_cull_ping = render_device.create_bind_group(
            "meshlet_second_bvh_cull_ping_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.second_bvh_cull_bind_group_layout),
            &BindGroupEntries::sequential((
                &view_resources.previous_depth_pyramid,
                view_uniforms.clone(),
                previous_view_uniforms.clone(),
                meshlet_mesh_manager.bvh_nodes.binding(),
                instance_manager.instance_uniforms.binding().unwrap(),
                view_resources
                    .second_bvh_cull_count_front
                    .as_entire_binding(),
                view_resources
                    .second_bvh_cull_count_back
                    .as_entire_binding(),
                view_resources
                    .second_bvh_cull_dispatch_back
                    .as_entire_binding(),
                view_resources.second_bvh_cull_queue.as_entire_binding(),
                view_resources.front_meshlet_cull_count.as_entire_binding(),
                view_resources.back_meshlet_cull_count.as_entire_binding(),
                view_resources
                    .front_meshlet_cull_dispatch
                    .as_entire_binding(),
                view_resources
                    .back_meshlet_cull_dispatch
                    .as_entire_binding(),
                view_resources.meshlet_cull_queue.as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
            )),
        );

        let second_bvh_cull_pong = render_device.create_bind_group(
            "meshlet_second_bvh_cull_pong_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.second_bvh_cull_bind_group_layout),
            &BindGroupEntries::sequential((
                &view_resources.previous_depth_pyramid,
                view_uniforms.clone(),
                previous_view_uniforms.clone(),
                meshlet_mesh_manager.bvh_nodes.binding(),
                instance_manager.instance_uniforms.binding().unwrap(),
                view_resources
                    .second_bvh_cull_count_back
                    .as_entire_binding(),
                view_resources
                    .second_bvh_cull_count_front
                    .as_entire_binding(),
                view_resources
                    .second_bvh_cull_dispatch_front
                    .as_entire_binding(),
                view_resources.second_bvh_cull_queue.as_entire_binding(),
                view_resources.front_meshlet_cull_count.as_entire_binding(),
                view_resources.back_meshlet_cull_count.as_entire_binding(),
                view_resources
                    .front_meshlet_cull_dispatch
                    .as_entire_binding(),
                view_resources
                    .back_meshlet_cull_dispatch
                    .as_entire_binding(),
                view_resources.meshlet_cull_queue.as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
            )),
        );

        let first_meshlet_cull = render_device.create_bind_group(
            "meshlet_first_meshlet_cull_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.first_meshlet_cull_bind_group_layout),
            &BindGroupEntries::sequential((
                &view_resources.previous_depth_pyramid,
                view_uniforms.clone(),
                previous_view_uniforms.clone(),
                meshlet_mesh_manager.meshlet_cull_data.binding(),
                instance_manager.instance_uniforms.binding().unwrap(),
                view_resources
                    .visibility_buffer_software_raster_indirect_args
                    .as_entire_binding(),
                view_resources
                    .visibility_buffer_hardware_raster_indirect_args
                    .as_entire_binding(),
                resource_manager
                    .visibility_buffer_raster_cluster_prev_counts
                    .as_entire_binding(),
                resource_manager
                    .visibility_buffer_raster_clusters
                    .as_entire_binding(),
                view_resources.front_meshlet_cull_count.as_entire_binding(),
                view_resources.back_meshlet_cull_count.as_entire_binding(),
                view_resources
                    .back_meshlet_cull_dispatch
                    .as_entire_binding(),
                view_resources.meshlet_cull_queue.as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
                instance_manager.instance_raster_bins.binding().unwrap(),
                view_resources.raster_bins.as_entire_binding(),
                masked_staging.as_entire_binding(),
            )),
        );

        let second_meshlet_cull = render_device.create_bind_group(
            "meshlet_second_meshlet_cull_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.second_meshlet_cull_bind_group_layout),
            &BindGroupEntries::sequential((
                &view_resources.previous_depth_pyramid,
                view_uniforms.clone(),
                previous_view_uniforms.clone(),
                meshlet_mesh_manager.meshlet_cull_data.binding(),
                instance_manager.instance_uniforms.binding().unwrap(),
                view_resources
                    .visibility_buffer_software_raster_indirect_args
                    .as_entire_binding(),
                view_resources
                    .visibility_buffer_hardware_raster_indirect_args
                    .as_entire_binding(),
                resource_manager
                    .visibility_buffer_raster_cluster_prev_counts
                    .as_entire_binding(),
                resource_manager
                    .visibility_buffer_raster_clusters
                    .as_entire_binding(),
                view_resources.back_meshlet_cull_count.as_entire_binding(),
                view_resources.meshlet_cull_queue.as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
                instance_manager.instance_raster_bins.binding().unwrap(),
                view_resources.raster_bins.as_entire_binding(),
                masked_staging.as_entire_binding(),
            )),
        );

        let downsample_depth = view_resources.depth_pyramid.as_ref().map(|depth_pyramid| {
            depth_pyramid.create_bind_group(
                &render_device,
                "meshlet_downsample_depth_bind_group",
                &pipeline_cache.get_bind_group_layout(if view_resources.not_shadow_view {
                    &resource_manager.downsample_depth_bind_group_layout
                } else {
                    &resource_manager.downsample_depth_shadow_view_bind_group_layout
                }),
                &view_resources.visibility_buffer.default_view,
                &resource_manager.depth_pyramid_sampler,
            )
        });

        let visibility_buffer_raster = render_device.create_bind_group(
            "meshlet_visibility_raster_buffer_bind_group",
            &pipeline_cache.get_bind_group_layout(if view_resources.not_shadow_view {
                &resource_manager.visibility_buffer_raster_bind_group_layout
            } else {
                &resource_manager.visibility_buffer_raster_shadow_view_bind_group_layout
            }),
            &BindGroupEntries::sequential((
                resource_manager
                    .visibility_buffer_raster_clusters
                    .as_entire_binding(),
                meshlet_mesh_manager.meshlets.binding(),
                meshlet_mesh_manager.indices.binding(),
                meshlet_mesh_manager.vertex_positions.binding(),
                instance_manager.instance_uniforms.binding().unwrap(),
                resource_manager
                    .visibility_buffer_raster_cluster_prev_counts
                    .as_entire_binding(),
                resource_manager
                    .software_raster_cluster_count
                    .as_entire_binding(),
                &view_resources.visibility_buffer.default_view,
                view_uniforms.clone(),
            )),
        );

        let resolve_depth = render_device.create_bind_group(
            "meshlet_resolve_depth_bind_group",
            &pipeline_cache.get_bind_group_layout(if view_resources.not_shadow_view {
                &resource_manager.resolve_depth_bind_group_layout
            } else {
                &resource_manager.resolve_depth_shadow_view_bind_group_layout
            }),
            &BindGroupEntries::single(&view_resources.visibility_buffer.default_view),
        );

        let resolve_material_depth = view_resources.material_depth.as_ref().map(|_| {
            render_device.create_bind_group(
                "meshlet_resolve_material_depth_bind_group",
                &pipeline_cache.get_bind_group_layout(
                    &resource_manager.resolve_material_depth_bind_group_layout,
                ),
                &BindGroupEntries::sequential((
                    &view_resources.visibility_buffer.default_view,
                    resource_manager
                        .visibility_buffer_raster_clusters
                        .as_entire_binding(),
                    instance_manager.instance_material_ids.binding().unwrap(),
                    instance_manager.instance_stand_in_groups.binding().unwrap(),
                )),
            )
        });

        let material_shade = view_resources
            .material_tiles
            .as_ref()
            .map(|material_tiles| {
                render_device.create_bind_group(
                    "meshlet_mesh_material_shade_bind_group",
                    &pipeline_cache
                        .get_bind_group_layout(&resource_manager.material_shade_bind_group_layout),
                    &BindGroupEntries::sequential((
                        &view_resources.visibility_buffer.default_view,
                        resource_manager
                            .visibility_buffer_raster_clusters
                            .as_entire_binding(),
                        meshlet_mesh_manager.meshlets.binding(),
                        meshlet_mesh_manager.indices.binding(),
                        meshlet_mesh_manager.vertex_positions.binding(),
                        meshlet_mesh_manager.vertex_normals.binding(),
                        meshlet_mesh_manager.vertex_uvs.binding(),
                        instance_manager.instance_uniforms.binding().unwrap(),
                        material_tiles.offsets.as_entire_binding(),
                        material_tiles.tiles.as_entire_binding(),
                    )),
                )
            });

        let material_tiles = view_resources
            .material_depth
            .as_ref()
            .zip(view_resources.material_tiles.as_ref())
            .map(|(material_depth, material_tiles)| {
                render_device.create_bind_group(
                    "meshlet_material_tiles_bind_group",
                    &pipeline_cache
                        .get_bind_group_layout(&resource_manager.material_tiles_bind_group_layout),
                    &BindGroupEntries::sequential((
                        &material_depth.default_view,
                        material_tiles.counts.as_entire_binding(),
                        material_tiles.offsets.as_entire_binding(),
                        material_tiles.tiles.as_entire_binding(),
                        material_tiles.draws.as_entire_binding(),
                        view_uniforms.clone(),
                    )),
                )
            });

        let remap_1d_to_2d_dispatch = resource_manager
            .remap_1d_to_2d_dispatch_bind_group_layout
            .as_ref()
            .map(|layout| {
                render_device.create_bind_group(
                    "meshlet_remap_1d_to_2d_dispatch_bind_group",
                    &pipeline_cache.get_bind_group_layout(layout),
                    &BindGroupEntries::sequential((
                        view_resources
                            .visibility_buffer_software_raster_indirect_args
                            .as_entire_binding(),
                        resource_manager
                            .software_raster_cluster_count
                            .as_entire_binding(),
                    )),
                )
            });

        let fill_counts = if resource_manager
            .remap_1d_to_2d_dispatch_bind_group_layout
            .is_some()
        {
            render_device.create_bind_group(
                "meshlet_fill_counts_bind_group",
                &pipeline_cache
                    .get_bind_group_layout(&resource_manager.fill_counts_bind_group_layout),
                &BindGroupEntries::sequential((
                    view_resources
                        .visibility_buffer_software_raster_indirect_args
                        .as_entire_binding(),
                    view_resources
                        .visibility_buffer_hardware_raster_indirect_args
                        .as_entire_binding(),
                    resource_manager
                        .visibility_buffer_raster_cluster_prev_counts
                        .as_entire_binding(),
                    view_resources.raster_bins.as_entire_binding(),
                    resource_manager
                        .software_raster_cluster_count
                        .as_entire_binding(),
                )),
            )
        } else {
            render_device.create_bind_group(
                "meshlet_fill_counts_bind_group",
                &pipeline_cache
                    .get_bind_group_layout(&resource_manager.fill_counts_bind_group_layout),
                &BindGroupEntries::sequential((
                    view_resources
                        .visibility_buffer_software_raster_indirect_args
                        .as_entire_binding(),
                    view_resources
                        .visibility_buffer_hardware_raster_indirect_args
                        .as_entire_binding(),
                    resource_manager
                        .visibility_buffer_raster_cluster_prev_counts
                        .as_entire_binding(),
                    view_resources.raster_bins.as_entire_binding(),
                )),
            )
        };

        let visibility_buffer_masked_raster = view_resources.draws_masked_bins().then(|| {
            render_device.create_bind_group(
                "meshlet_visibility_buffer_masked_raster_bind_group",
                &pipeline_cache.get_bind_group_layout(if view_resources.not_shadow_view {
                    &resource_manager.visibility_buffer_masked_raster_bind_group_layout
                } else {
                    &resource_manager.visibility_buffer_masked_raster_shadow_view_bind_group_layout
                }),
                &BindGroupEntries::sequential((
                    resource_manager
                        .visibility_buffer_raster_clusters
                        .as_entire_binding(),
                    meshlet_mesh_manager.meshlets.binding(),
                    meshlet_mesh_manager.indices.binding(),
                    meshlet_mesh_manager.vertex_positions.binding(),
                    instance_manager.instance_uniforms.binding().unwrap(),
                    resource_manager
                        .visibility_buffer_raster_cluster_prev_counts
                        .as_entire_binding(),
                    resource_manager
                        .software_raster_cluster_count
                        .as_entire_binding(),
                    &view_resources.visibility_buffer.default_view,
                    view_uniforms.clone(),
                    meshlet_mesh_manager.vertex_uvs.binding(),
                    view_resources.raster_bins.as_entire_binding(),
                )),
            )
        });

        let reserve_raster_bins = render_device.create_bind_group(
            "meshlet_reserve_raster_bins_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.reserve_raster_bins_bind_group_layout),
            &BindGroupEntries::sequential((
                view_resources
                    .visibility_buffer_hardware_raster_indirect_args
                    .as_entire_binding(),
                resource_manager
                    .visibility_buffer_raster_cluster_prev_counts
                    .as_entire_binding(),
                view_resources.raster_bins.as_entire_binding(),
                view_resources
                    .masked_raster_indirect_args
                    .as_entire_binding(),
                view_resources
                    .scatter_raster_bins_dispatch
                    .as_entire_binding(),
                view_resources
                    .masked_software_raster_indirect_args
                    .as_entire_binding(),
                view_resources
                    .visibility_buffer_software_raster_indirect_args
                    .as_entire_binding(),
                resource_manager
                    .software_raster_cluster_count
                    .as_entire_binding(),
            )),
        );

        let scatter_raster_bins = render_device.create_bind_group(
            "meshlet_scatter_raster_bins_bind_group",
            &pipeline_cache
                .get_bind_group_layout(&resource_manager.scatter_raster_bins_bind_group_layout),
            &BindGroupEntries::sequential((
                masked_staging.as_entire_binding(),
                instance_manager.instance_raster_bins.binding().unwrap(),
                view_resources.raster_bins.as_entire_binding(),
                resource_manager
                    .visibility_buffer_raster_clusters
                    .as_entire_binding(),
                resource_manager.capacity.stats.as_entire_binding(),
            )),
        );

        commands.entity(view_entity).insert(MeshletViewBindGroups {
            clear_visibility_buffer,
            first_instance_cull,
            second_instance_cull,
            first_bvh_cull_ping,
            first_bvh_cull_pong,
            second_bvh_cull_ping,
            second_bvh_cull_pong,
            first_meshlet_cull,
            second_meshlet_cull,
            downsample_depth,
            visibility_buffer_raster,
            resolve_depth,
            resolve_material_depth,
            material_shade,
            material_tiles,
            remap_1d_to_2d_dispatch,
            fill_counts,
            visibility_buffer_masked_raster,
            reserve_raster_bins,
            scatter_raster_bins,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::entity::Entity;

    fn instances(
        layers: &[RenderLayers],
        not_shadow_caster: &[bool],
    ) -> Vec<(MainEntity, RenderLayers, ShadowCasting)> {
        layers
            .iter()
            .zip(not_shadow_caster)
            .map(|(l, n)| {
                let casting = if *n {
                    ShadowCasting::None
                } else {
                    ShadowCasting::All
                };
                (MainEntity::from(Entity::PLACEHOLDER), l.clone(), casting)
            })
            .collect()
    }

    #[test]
    fn every_instance_has_a_visibility_bit_even_when_none_is_hidden() {
        // 70 instances on the default layer: a camera hides none, but the shader reads the word of
        // every instance ID, so the buffer must hold ceil(70 / 32) = 3 words, all zero.
        let all = instances(&vec![RenderLayers::default(); 70], &[false; 70]);
        assert_eq!(
            instance_visibility_words(&all, &RenderLayers::default(), InstanceView::Camera),
            vec![0, 0, 0]
        );
        assert_eq!(
            instance_visibility_words(&[], &RenderLayers::default(), InstanceView::Camera),
            vec![0]
        );
    }

    #[test]
    fn hidden_instances_set_their_bit() {
        let mut layers = vec![RenderLayers::default(); 40];
        layers[33] = RenderLayers::layer(5);
        let mut not_caster = vec![false; 40];
        not_caster[2] = true;
        let all = instances(&layers, &not_caster);
        // The camera hides the instance on another layer, a shadow view also the non-caster.
        assert_eq!(
            instance_visibility_words(&all, &RenderLayers::default(), InstanceView::Camera),
            vec![0, 1 << 1]
        );
        assert_eq!(
            instance_visibility_words(&all, &RenderLayers::default(), InstanceView::Shadow),
            vec![1 << 2, 1 << 1]
        );
    }

    #[test]
    fn despawned_shadow_views_leave_nothing_behind() {
        let mut world = bevy_ecs::world::World::new();
        let views: Vec<Entity> = (0..6).map(|_| world.spawn_empty().id()).collect();
        let mut pyramids: EntityHashMap<()> = views.iter().map(|&v| (v, ())).collect();
        let mut visibility = pyramids.clone();
        for &view in &views {
            world.despawn(view);
        }
        // A view spawned afterwards may take a despawned one's index; it is another entity.
        let new = world.spawn_empty().id();
        pyramids.insert(new, ());
        visibility.insert(new, ());
        forget_despawned_views(&mut pyramids, &mut visibility, |view| {
            world.get_entity(view).is_ok()
        });
        assert_eq!(pyramids.keys().collect::<Vec<_>>(), [&new]);
        assert_eq!(visibility.keys().collect::<Vec<_>>(), [&new]);
    }
}
