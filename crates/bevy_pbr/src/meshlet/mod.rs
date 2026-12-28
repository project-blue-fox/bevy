//! Render high-poly 3d meshes using an efficient GPU-driven method. See [`MeshletPlugin`] and [`MeshletMesh`] for details.

mod assembly;
mod assembly_manager;
mod assembly_wind;
#[cfg(feature = "meshlet_processor")]
mod aggregate;
mod asset;
mod capacity;
#[cfg(feature = "meshlet_processor")]
mod from_mesh;
mod gpu_instances;
mod instance_manager;
mod instance_producers;
mod instance_slots;
mod lod_error;
mod material_pipeline_prepare;
mod material_readiness;
mod material_shade_nodes;
mod meshlet_mesh_manager;
mod page_flush;
mod page_pool;
mod page_state;
mod pages;
mod persistent_buffer;
mod persistent_buffer_impls;
mod pipelines;
mod random_pages;
mod raster_bins;
mod requests;
mod resource_manager;
#[cfg(test)]
mod shader_tests;
mod shadow_changes;
#[cfg(test)]
mod test_device;
mod virtual_shadow;
mod virtual_shadow_bins;
mod visibility_buffer_raster_node;

pub(crate) use self::{
    instance_manager::{
        queue_material_meshlet_meshes, track_meshlet_instance_materials, InstanceManager,
    },
    material_pipeline_prepare::{
        extract_meshlet_material_entities, prepare_material_meshlet_meshes_main_opaque_pass,
        prepare_material_meshlet_meshes_prepass, MeshletMaterialEntities,
    },
    visibility_buffer_raster_node::shadow_views_ready,
};

pub use self::assembly::{
    MeshletAssembly, MeshletAssembly3d, MeshletAssemblyBone, MeshletInstanceTemplate,
    MeshletPartPlacement,
};
pub use self::assembly_wind::MeshletAssemblyWind;
pub use self::asset::{
    meshlet_mesh_file_version, meshlet_mesh_pages_offset, MeshletMesh, MeshletMeshLoader,
    MeshletMeshSaveOrLoadError, MeshletMeshSaver, MESHLET_MESH_ASSET_VERSION,
};
pub use self::capacity::{
    MeshletBufferStats, MeshletBufferUse, MeshletCapacity, MeshletCapacityReport,
    MeshletInstanceStats,
};
#[cfg(feature = "meshlet_processor")]
pub use self::from_mesh::{
    MeshToMeshletMeshConversionError, MeshletBuildOptions,
    MESHLET_DEFAULT_VERTEX_POSITION_QUANTIZATION_FACTOR,
};
pub use self::gpu_instances::MeshletGpuInstanceBudget;
pub use self::instance_producers::{
    MeshletInstanceProducers, MeshletProducerId, MeshletProducerRange, MeshletProducerScene,
    MeshletProducerSystems, MeshletProducerTemplate,
};
pub use self::lod_error::MeshletLodError;
pub use self::material_pipeline_prepare::MeshletMaterialAhead;
pub use self::material_readiness::{MeshletMaterialReadiness, MeshletMaterialVerdicts};
pub use self::page_state::{
    MeshletPageBudget, MeshletPageError, MeshletPageId, MeshletPagePolicy, MeshletPageRequests,
    MeshletPageSystems, MeshletPagedMesh, MeshletPages, MeshletPoolUse, MESHLET_PAGE_PRIORITY_ONE,
};
pub use self::pages::meshlet_page_checksum;
pub use self::random_pages::{MeshletPageDebug, MeshletRandomPages};
pub use self::raster_bins::MeshletRasterBins;
use self::{
    assembly_manager::{
        expand_meshlet_assemblies, extract_meshlet_assemblies,
        prepare_meshlet_assembly_bind_groups, update_meshlet_assemblies, AssemblyManager,
        MeshletAssemblyBounds,
    },
    assembly_wind::{extract_meshlet_assembly_wind, AssemblyWinds},
    gpu_instances::extract_meshlet_gpu_instance_budget,
    instance_manager::extract_meshlet_mesh_entities,
    lod_error::extract_meshlet_lod_error,
    material_readiness::begin_meshlet_material_verdicts,
    material_pipeline_prepare::{
        MeshletViewMaterialsDeferredGBufferPrepass, MeshletViewMaterialsMainOpaquePass,
        MeshletViewMaterialsPrepass,
    },
    material_shade_nodes::{
        meshlet_deferred_gbuffer_prepass, meshlet_main_opaque_pass, meshlet_prepass,
    },
    meshlet_mesh_manager::perform_pending_meshlet_mesh_writes,
    page_flush::{check_meshlet_patch_pipeline, flush_meshlet_pages, init_meshlet_patch_pipeline},
    pipelines::*,
    resource_manager::{
        prepare_meshlet_per_frame_resources, prepare_meshlet_view_bind_groups,
        MeshletViewBindGroups, MeshletViewResources, ResourceManager,
    },
    visibility_buffer_raster_node::meshlet_visibility_buffer_raster,
};
use crate::render::{per_view_shadow_pass, EARLY_SHADOW_PASS};
use crate::{
    meshlet::meshlet_mesh_manager::{init_meshlet_mesh_manager, UploadedMeshletBounds},
    PreviousGlobalTransform,
};
use bevy_app::{App, Plugin};
use bevy_asset::{embedded_asset, AssetApp, AssetId, Handle};
use bevy_camera::{
    visibility::{self, Visibility, VisibilityClass},
    Camera,
};
use bevy_core_pipeline::{
    core_3d::main_opaque_pass_3d,
    prepass::{node::early_prepass, DeferredPrepass, MotionVectorPrepass, NormalPrepass},
    schedule::{Core3d, Core3dSystems},
};
use bevy_derive::{Deref, DerefMut};
use bevy_ecs::{
    component::Component,
    entity::Entity,
    query::{Has, With, Without},
    reflect::ReflectComponent,
    schedule::{common_conditions::resource_exists, IntoScheduleConfigs, SystemCondition as _},
    system::{Commands, Query, Res},
    template::FromTemplate,
};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::{
    extract_component::{ExtractComponent, ExtractComponentPlugin},
    renderer::{RenderDevice, RenderGraph, RenderGraphSystems},
    settings::WgpuFeatures,
    view::{prepare_view_targets, Msaa},
    ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::load_shader_library;
use bevy_transform::components::Transform;
use derive_more::From;
use tracing::error;

/// Provides a plugin for rendering large amounts of high-poly 3d meshes using an efficient GPU-driven method. See also [`MeshletMesh`].
///
/// Rendering dense scenes made of high-poly meshes with thousands or millions of triangles is extremely expensive in Bevy's standard renderer.
/// Once meshes are pre-processed into a [`MeshletMesh`], this plugin can render these kinds of scenes very efficiently.
///
/// In comparison to Bevy's standard renderer:
/// * Much more efficient culling. Meshlets can be culled individually, instead of all or nothing culling for entire meshes at a time.
///   Additionally, occlusion culling can eliminate meshlets that would cause overdraw.
/// * Much more efficient batching. All geometry can be rasterized in a single draw.
/// * Scales better with large amounts of dense geometry and overdraw. Bevy's standard renderer will bottleneck sooner.
/// * Near-seamless level of detail (LOD).
/// * Much greater base overhead. Rendering will be slower and use more memory than Bevy's standard renderer
///   with small amounts of geometry and overdraw.
/// * Requires preprocessing meshes. See [`MeshletMesh`] for details.
/// * Limitations on the kinds of materials you can use. See [`MeshletMesh`] for details.
///
/// This plugin requires a fairly recent GPU that supports [`WgpuFeatures::TEXTURE_INT64_ATOMIC`].
///
/// This plugin currently works only on the Vulkan and Metal backends.
///
/// This plugin is not compatible with [`Msaa`]. Any camera rendering a [`MeshletMesh`] must have
/// [`Msaa`] set to [`Msaa::Off`]. This applies to every 3D camera without [`NoMeshletRendering`].
///
/// Every 3D camera runs the meshlet passes (culling, rasterization of the camera view and of all
/// shadow views, and material shading), whether or not it sees a [`MeshletMesh3d`]. Add
/// [`NoMeshletRendering`] to cameras that do not need meshlets, such as render-to-texture helper cameras.
///
/// Mixing forward+prepass and deferred rendering for opaque materials is not currently supported when using this plugin.
/// You must use one or the other by setting [`crate::DefaultOpaqueRendererMethod`].
/// Do not override [`crate::Material::opaque_render_method`] for any material when using this plugin.
///
/// ![A render of the Stanford dragon as a `MeshletMesh`](https://raw.githubusercontent.com/bevyengine/bevy/main/crates/bevy_pbr/src/meshlet/meshlet_preview.png)
pub struct MeshletPlugin {
    /// The maximum amount of clusters that can be processed at once,
    /// used to control the size of a pre-allocated GPU buffer.
    ///
    /// If this number is too low, you'll see rendering artifacts like missing or blinking meshes.
    ///
    /// Each cluster slot costs 4 bytes of VRAM.
    ///
    /// Must not be greater than 2^25.
    pub cluster_buffer_slots: u32,
}

impl MeshletPlugin {
    /// [`WgpuFeatures`] required for this plugin to function.
    pub fn required_wgpu_features() -> WgpuFeatures {
        WgpuFeatures::TEXTURE_INT64_ATOMIC
            | WgpuFeatures::TEXTURE_ATOMIC
            | WgpuFeatures::SHADER_INT64
            | WgpuFeatures::SUBGROUP
            | WgpuFeatures::DEPTH_CLIP_CONTROL
            | WgpuFeatures::IMMEDIATES
    }
}

impl Plugin for MeshletPlugin {
    fn build(&self, app: &mut App) {
        #[cfg(target_endian = "big")]
        compile_error!("MeshletPlugin is only supported on little-endian processors.");

        if self.cluster_buffer_slots > 2_u32.pow(25) {
            error!("MeshletPlugin::cluster_buffer_slots must not be greater than 2^25.");
            std::process::exit(1);
        }

        load_shader_library!(app, "bindings.wesl");
        load_shader_library!(app, "visibility_buffer_resolve.wesl");
        load_shader_library!(app, "cull_shared.wesl");
        load_shader_library!(app, "instance_producers.wesl");
        load_shader_library!(app, "hardware_raster_io.wesl");
        load_shader_library!(app, "masked_software_raster.wesl");
        load_shader_library!(app, "virtual_shadow_pages.wesl");
        embedded_asset!(app, "clear_visibility_buffer.wesl");
        embedded_asset!(app, "virtual_shadow_cull.wesl");
        embedded_asset!(app, "virtual_shadow_bins.wesl");
        embedded_asset!(app, "virtual_shadow_raster.wesl");
        embedded_asset!(app, "cull_instances.wesl");
        embedded_asset!(app, "expand_assemblies.wesl");
        embedded_asset!(app, "cull_bvh.wesl");
        embedded_asset!(app, "cull_clusters.wesl");
        embedded_asset!(app, "visibility_buffer_software_raster.wesl");
        embedded_asset!(app, "visibility_buffer_hardware_raster.wesl");
        embedded_asset!(app, "meshlet_mesh_material.wesl");
        embedded_asset!(app, "resolve_render_targets.wesl");
        embedded_asset!(app, "remap_1d_to_2d_dispatch.wesl");
        embedded_asset!(app, "fill_counts.wesl");
        embedded_asset!(app, "raster_bins.wesl");
        embedded_asset!(app, "material_tiles.wesl");
        embedded_asset!(app, "patch_tables.wesl");

        let capacity_report = MeshletCapacityReport::default();
        let assembly_bounds = MeshletAssemblyBounds::default();
        let uploaded_bounds = UploadedMeshletBounds::default();
        let reported_boxes = shadow_changes::ReportedShadowBoxes::default();
        let material_readiness = MeshletMaterialReadiness::default();
        app.init_asset::<MeshletMesh>()
            .insert_resource(material_readiness.clone())
            .register_asset_loader(MeshletMeshLoader)
            .insert_resource(capacity_report.clone())
            .insert_resource(assembly_bounds.clone())
            .insert_resource(uploaded_bounds.clone())
            .insert_resource(reported_boxes.clone())
            .init_resource::<MeshletLodError>()
            .init_resource::<MeshletGpuInstanceBudget>()
            .init_resource::<MeshletAssemblyWind>()
            .add_plugins(ExtractComponentPlugin::<NoMeshletRendering>::default())
            .add_systems(
                bevy_app::PostUpdate,
                (
                    shadow_changes::collect_meshlet_shadow_caster_changes,
                    shadow_changes::collect_meshlet_assembly_shadow_changes,
                )
                    .run_if(
                        bevy_ecs::schedule::common_conditions::any_with_component::<
                            bevy_light::StaggeredCascades,
                        >
                            .or_else(
                                bevy_ecs::schedule::common_conditions::any_with_component::<
                                    bevy_light::KeptShadowMap,
                                >,
                            ),
                    )
                    .after(bevy_light::SimulationLightSystems::CollectShadowCasterChanges)
                    .before(bevy_light::SimulationLightSystems::UpdateDirectionalLightCascades)
                    .after(bevy_transform::TransformSystems::Propagate)
                    .after(visibility::VisibilitySystems::VisibilityPropagate),
            )
            .add_systems(
                bevy_app::PostUpdate,
                shadow_changes::collect_reported_shadow_boxes
                    .after(bevy_light::SimulationLightSystems::CollectShadowCasterChanges)
                    .before(bevy_light::SimulationLightSystems::UpdateDirectionalLightCascades),
            );

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        // Create a variable here so we can move-capture it.
        let cluster_buffer_slots = self.cluster_buffer_slots;
        let init_resource_manager_system =
            move |mut commands: Commands, render_device: Res<RenderDevice>| {
                commands
                    .insert_resource(ResourceManager::new(cluster_buffer_slots, &render_device));
            };

        let mut producers = MeshletInstanceProducers::default();
        let assembly_producer = producers.register("meshlet_assembly_parts_range");
        render_app
            .insert_resource(InstanceManager::new())
            .insert_resource(AssemblyManager::new(assembly_producer))
            .insert_resource(producers)
            .insert_resource(assembly_bounds)
            .insert_resource(uploaded_bounds)
            .insert_resource(reported_boxes)
            .insert_resource(material_readiness)
            .init_resource::<MeshletMaterialVerdicts>()
            .init_resource::<MeshletGpuInstanceBudget>()
            .init_resource::<AssemblyWinds>()
            .init_resource::<MeshletRasterBins>()
            .init_resource::<MeshletMaterialEntities>()
            .init_resource::<MeshletLodError>()
            .init_resource::<MeshletPageRequests>()
            .init_resource::<random_pages::MeshletPageDebugState>()
            .init_resource::<requests::MeshletRequestReadback>()
            .insert_resource(capacity_report)
            .configure_sets(
                Render,
                (
                    MeshletPageSystems::Requests,
                    MeshletPageSystems::Plan,
                    MeshletPageSystems::Flush,
                )
                    .chain()
                    .in_set(RenderSystems::PrepareResources),
            )
            .configure_sets(
                Render,
                MeshletProducerSystems::Reserve
                    .in_set(RenderSystems::QueueMeshes)
                    .after(queue_material_meshlet_meshes),
            )
            .configure_sets(
                RenderGraph,
                MeshletProducerSystems::Write
                    .after(RenderGraphSystems::Begin)
                    .before(RenderGraphSystems::Render),
            )
            .add_systems(
                RenderGraph,
                (
                    instance_producers::clear_meshlet_producer_dispatches
                        .after(RenderGraphSystems::Begin)
                        .before(MeshletProducerSystems::Write),
                    expand_meshlet_assemblies.in_set(MeshletProducerSystems::Write),
                    capacity::copy_meshlet_capacity_stats
                        .after(RenderGraphSystems::Render)
                        .before(RenderGraphSystems::Submit),
                    capacity::map_meshlet_capacity_stats.in_set(RenderGraphSystems::Finish),
                    requests::copy_meshlet_page_requests
                        .after(RenderGraphSystems::Render)
                        .before(RenderGraphSystems::Submit),
                    requests::map_meshlet_page_requests.in_set(RenderGraphSystems::Finish),
                ),
            )
            .add_systems(
                RenderStartup,
                (
                    check_meshlet_features,
                    (
                        (
                            init_resource_manager_system,
                            init_meshlet_pipelines,
                            virtual_shadow::init_meshlet_virtual_shadow_pipelines,
                        )
                            .chain(),
                        init_meshlet_mesh_manager,
                        init_meshlet_patch_pipeline,
                    ),
                )
                    .chain(),
            )
            .add_systems(
                ExtractSchedule,
                (
                    (extract_meshlet_mesh_entities, extract_meshlet_assemblies).chain(),
                    extract_meshlet_material_entities,
                    extract_meshlet_lod_error,
                    extract_meshlet_gpu_instance_budget,
                    extract_meshlet_assembly_wind,
                    random_pages::extract_meshlet_page_debug,
                ),
            )
            .add_systems(
                Render,
                (
                    perform_pending_meshlet_mesh_writes.in_set(RenderSystems::PrepareAssets),
                    begin_meshlet_material_verdicts.in_set(RenderSystems::PrepareAssets),
                    requests::prepare_meshlet_page_requests
                        .in_set(MeshletPageSystems::Requests)
                        .run_if(resource_exists::<ResourceManager>)
                        .run_if(resource_exists::<MeshletPages>),
                    check_meshlet_patch_pipeline
                        .in_set(MeshletPageSystems::Requests)
                        .run_if(resource_exists::<MeshletPages>),
                    random_pages::hold_random_meshlet_pages
                        .in_set(MeshletPageSystems::Plan)
                        .run_if(resource_exists::<MeshletPages>),
                    flush_meshlet_pages
                        .in_set(MeshletPageSystems::Flush)
                        .run_if(resource_exists::<MeshletPages>),
                    configure_meshlet_views
                        .after(prepare_view_targets)
                        .in_set(RenderSystems::PrepareViews),
                    prepare_meshlet_per_frame_resources.in_set(RenderSystems::PrepareResources),
                    capacity::prepare_meshlet_capacity_stats
                        .in_set(RenderSystems::PrepareResources)
                        // Which may replace the buffer (`requests.rs`).
                        .after(MeshletPageSystems::Requests)
                        .run_if(resource_exists::<ResourceManager>),
                    prepare_meshlet_view_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                    prepare_meshlet_assembly_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                    update_meshlet_assemblies.in_set(MeshletProducerSystems::Reserve),
                    virtual_shadow::prepare_meshlet_virtual_shadow_resources
                        .in_set(RenderSystems::PrepareBindGroups)
                        .after(prepare_meshlet_assembly_bind_groups),
                    virtual_shadow::collect_meshlet_virtual_shadow_changes
                        .in_set(RenderSystems::PrepareResources)
                        .after(MeshletPageSystems::Flush)
                        .before(crate::virtual_shadows::VirtualShadowSystems::Prepare),
                    queue_material_meshlet_meshes.in_set(RenderSystems::QueueMeshes),
                    crate::redraw_for_late_meshlets
                        .in_set(RenderSystems::QueueMeshes)
                        .after(queue_material_meshlet_meshes),
                    track_meshlet_instance_materials
                        .in_set(RenderSystems::QueueMeshes)
                        .before(raster_bins::prepare_meshlet_raster_bins),
                    raster_bins::prepare_meshlet_raster_bins
                        .in_set(RenderSystems::QueueMeshes)
                        .before(queue_material_meshlet_meshes),
                    prepare_material_meshlet_meshes_main_opaque_pass
                        .in_set(RenderSystems::QueueMeshes)
                        .after(track_meshlet_instance_materials)
                        .before(queue_material_meshlet_meshes),
                ),
            )
            .add_systems(
                Core3d,
                (
                    // Before the depth prepass too, so the prepass depth texture (forward
                    // decals, soft particles) holds the meshlets and standard meshes are depth
                    // tested against them.
                    meshlet_visibility_buffer_raster
                        .before(per_view_shadow_pass::<EARLY_SHADOW_PASS>)
                        .before(early_prepass),
                    // Before the standard prepasses, as the meshlet raster pass: the first pass
                    // that uses a prepass texture in a frame clears it, so the meshlet passes
                    // clear and the standard prepasses load. Standard meshes are then depth
                    // tested against the meshlet depth and overwrite the meshlet normals, motion
                    // vectors and G-buffer where they are nearer. Run after the standard
                    // prepasses instead, the meshlet material passes (only tested against the
                    // material depth) overwrote nearer standard meshes: a scan buried under
                    // standard ground gave the ground its normals, and SSAO drew it through.
                    meshlet_prepass
                        .after(meshlet_visibility_buffer_raster)
                        .before(early_prepass)
                        .in_set(Core3dSystems::Prepass),
                    // `early_prepass` is chained before the early deferred prepass. Without an
                    // order to it, the deferred prepass could take the G-buffer first, clear it
                    // after the meshlets had written it and drop their lighting pass ID: the
                    // deferred lighting pass then skipped every meshlet pixel.
                    meshlet_deferred_gbuffer_prepass
                        .after(meshlet_prepass)
                        .before(early_prepass)
                        .in_set(Core3dSystems::Prepass),
                    // After the screen space reflections, as the standard opaque pass: they write the
                    // whole view from the G-buffer, which holds no forward meshlets.
                    meshlet_main_opaque_pass
                        .after(crate::ssr::screen_space_reflections)
                        .before(main_opaque_pass_3d)
                        .in_set(Core3dSystems::MainPass),
                    virtual_shadow::meshlet_virtual_shadow_raster
                        .in_set(crate::virtual_shadows::VirtualShadowSystems::Raster),
                ),
            );
    }
}

fn check_meshlet_features(render_device: Res<RenderDevice>) {
    let features = render_device.features();
    if !features.contains(MeshletPlugin::required_wgpu_features()) {
        error!(
            "MeshletPlugin can't be used. GPU lacks support for required features: {:?}.",
            MeshletPlugin::required_wgpu_features().difference(features)
        );
        std::process::exit(1);
    }
}

/// Excludes a camera from meshlet rendering.
///
/// By default, [`MeshletPlugin`] runs its passes on every 3D camera: instance and cluster culling,
/// visibility buffer rasterization for the camera view and for every shadow view, and the material
/// shading passes. Cameras with this component skip all of that, which saves the cost for cameras that
/// do not need meshlets, such as render-to-texture helper cameras.
///
/// [`MeshletMesh3d`] entities are not drawn by a camera with this component, not even when they
/// are in its view. The camera also does not render meshlet shadows; shadow maps are still rasterized
/// by the cameras without this component. A camera with this component may use [`Msaa`].
#[derive(Component, ExtractComponent, Clone, Copy, Debug, Default, Reflect)]
#[extract_component_filter(With<Camera>)]
#[extract_app(RenderApp)]
#[reflect(Component, Default, Clone, Debug)]
pub struct NoMeshletRendering;

/// The meshlet mesh equivalent of [`bevy_mesh::Mesh3d`].
#[derive(
    Component, FromTemplate, Clone, Debug, Default, Deref, DerefMut, Reflect, PartialEq, Eq, From,
)]
#[reflect(Component, Default, Clone, PartialEq)]
#[require(Transform, PreviousGlobalTransform, Visibility, VisibilityClass)]
#[component(on_add = visibility::add_visibility_class::<MeshletMesh3d>)]
pub struct MeshletMesh3d(pub Handle<MeshletMesh>);

impl From<MeshletMesh3d> for AssetId<MeshletMesh> {
    fn from(mesh: MeshletMesh3d) -> Self {
        mesh.id()
    }
}

impl From<&MeshletMesh3d> for AssetId<MeshletMesh> {
    fn from(mesh: &MeshletMesh3d) -> Self {
        mesh.id()
    }
}

fn configure_meshlet_views(
    mut views_3d: Query<
        (
            Entity,
            &Msaa,
            Has<NormalPrepass>,
            Has<MotionVectorPrepass>,
            Has<DeferredPrepass>,
        ),
        Without<NoMeshletRendering>,
    >,
    excluded_views: Query<Entity, (With<NoMeshletRendering>, With<MeshletViewResources>)>,
    mut commands: Commands,
) {
    // A view that got `NoMeshletRendering` after it was rendered with meshlets.
    for entity in &excluded_views {
        commands.entity(entity).remove::<(
            MeshletViewResources,
            MeshletViewBindGroups,
            MeshletViewMaterialsMainOpaquePass,
            MeshletViewMaterialsPrepass,
            MeshletViewMaterialsDeferredGBufferPrepass,
        )>();
    }

    for (entity, msaa, normal_prepass, motion_vector_prepass, deferred_prepass) in &mut views_3d {
        if *msaa != Msaa::Off {
            error!("MeshletPlugin can't be used with MSAA. Add Msaa::Off to your camera to use this plugin.");
            std::process::exit(1);
        }

        if !(normal_prepass || motion_vector_prepass || deferred_prepass) {
            commands
                .entity(entity)
                .insert(MeshletViewMaterialsMainOpaquePass::default());
        } else {
            // TODO: Should we add both Prepass and DeferredGBufferPrepass materials here, and in other systems/nodes?
            commands.entity(entity).insert((
                MeshletViewMaterialsMainOpaquePass::default(),
                MeshletViewMaterialsPrepass::default(),
                MeshletViewMaterialsDeferredGBufferPrepass::default(),
            ));
        }
    }
}
