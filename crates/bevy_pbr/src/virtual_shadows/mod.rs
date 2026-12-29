//! Virtual shadow maps for directional lights, the Unreal Engine 5 way.
//!
//! A [`DirectionalLight`] with [`VirtualShadowMap`] casts its shadows in a camera's view from one paged
//! clipmap instead of cascades (see [`bevy_light::virtual_shadow`] for the layout). Per camera and
//! frame, after the depth prepass and before the main pass:
//!
//! 1. page management on the GPU (`management.wesl`): release pages that scrolled out, mark pages
//!    under changed casters dirty, request the pages the depth buffer needs, allocate physical pages
//!    for new requests (free first, then least recently requested), clear the pages to render;
//! 2. the pages to render are rasterized (meshlets and standard meshes);
//! 3. the lighting passes sample the map (`sample.wesl`) through the mesh view bind group.
//!
//! # Static separation
//!
//! With [`VirtualShadowMap::static_separation`] (Unreal's), the pool holds a static layer below the
//! combined one that samplers read. A page renders its static casters (meshlets, standard meshes
//! without `MESH_FLAGS_VSM_DYNAMIC_BIT`) only when it is new or a static caster changed
//! (`ENTRY_STATIC_RENDER`); pages under dynamic casters also keep them in their static layer
//! (`ENTRY_STATIC_VALID`; other pages skip those writes, and render their static casters again when
//! a dynamic caster first comes over them). Dynamic casters (skinned,
//! morphed, or with [`DynamicShadowCaster`](bevy_light::DynamicShadowCaster)) mark the requested pages
//! under them each frame from the standard-mesh preprocessing; next frame such a page, when requested,
//! copies its static layer into the combined one and only the dynamic casters draw over it. So wind
//! near the camera costs its own pages every frame, and a still camera renders nothing else.
//! Animated casters beyond [`VirtualShadowMap::animated_caster_distance`] are static and frozen
//! (`raster.wesl`'s `selected_is_dynamic`). Without static separation there is one layer and every
//! caster draws into every page rendered.
//!
//! # Coarse pages
//!
//! With meshlet geometry streaming a page can be drawn while a wanted geometry page is not resident
//! yet. The meshlet cull marks such a page (`ENTRY_COARSE`, only pages that draw their static
//! casters that frame: a dynamic caster is drawn every frame anyway). Once geometry pages have
//! landed, the marked pages become `ENTRY_STALE` in batches and are drawn again when requested, at
//! most `COARSE_REDRAWS_PER_FRAME` a frame; what is still missing marks them again. Without a
//! landed page nothing is redrawn.
//!
//! The camera needs a [`DepthPrepass`]; [`VirtualShadowMapPlugin`] adds one to 3D cameras while a light
//! has a virtual shadow map, and a [`NormalPrepass`] while it traces (the ray-traced filter): the
//! screen-space projection (`projection`) then traces once per pixel into a mask that the lighting
//! reads. Devices without 32-bit texture atomics keep cascades.

use alloc::sync::Arc;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU8, Ordering};
use std::sync::Mutex;

use bevy_app::{App, Plugin, PostUpdate};
use bevy_asset::{embedded_asset, load_embedded_asset, AssetServer};
use bevy_camera::{visibility::RenderLayers, Camera, Camera3d, MainPassResolutionOverride};
use bevy_core_pipeline::{
    core_3d::{main_opaque_pass_3d, prepare_prepass_textures},
    prepass::{DepthPrepass, NormalPrepass, ViewPrepassTextures},
    schedule::{Core3d, Core3dSystems},
};
use bevy_ecs::prelude::*;
use bevy_light::{
    virtual_shadow::{VirtualShadowClipmap, VSM_MAX_LEVELS, VSM_PAGE_SIZE},
    Cascades, DirectionalLight, ShadowCasterChanges, VirtualShadowFilter, VirtualShadowMap,
    VirtualShadowRotation,
};
use bevy_log::{info_once, warn_once};
use bevy_math::{ops, IVec2, Mat4, Quat, UVec2, Vec2, Vec3, Vec4Swizzles};
use bevy_render::{
    render_resource::{binding_types::*, *},
    renderer::{
        PendingCommandBuffers, RenderAdapter, RenderContext, RenderDevice, RenderGraph,
        RenderGraphSystems, RenderQueue, ViewQuery,
    },
    settings::WgpuFeatures,
    sync_world::RenderEntity,
    texture::{CachedTexture, TextureCache},
    view::{ExtractedView, Msaa, ViewUniformOffset, ViewUniforms},
    Extract, ExtractSchedule, Render, RenderApp, RenderStartup, RenderSystems,
};
use bevy_shader::{load_shader_library, ShaderDefVal};
use bevy_transform::components::GlobalTransform;
use bevy_utils::default;

#[cfg(test)]
mod filter_model;
pub(crate) mod material_changes;
#[cfg(test)]
mod model;
mod projection;
#[cfg(test)]
mod shader_tests;
mod standard;
mod timers;
pub(crate) mod waiting_casters;

pub use projection::{
    virtual_shadow_projection, ViewVirtualShadowMask, ViewVirtualShadowMaskTexture,
    ViewVirtualShadowTracedTexture, VirtualShadowProjectionBindGroup,
    VirtualShadowProjectionPipeline,
};

pub(crate) use standard::VIRTUAL_SHADOW_TARGET_FORMAT;
pub use standard::{
    prepare_virtual_shadow_standard_resources, virtual_shadow_cull_layout,
    virtual_shadow_raster_layout, virtual_shadow_standard_raster, VirtualShadowInstanceLevels,
    VirtualShadowStandardBindGroup, VirtualShadowStandardResources, VirtualShadowStandardView,
};
pub use timers::{
    timed_compute_pass, timed_render_pass, VirtualShadowGpuTimerSamples, VirtualShadowGpuTimers,
    VirtualShadowTimerState, CASCADE_PREFIX as GPU_TIMER_CASCADE_PREFIX,
    CASCADE_TOTAL_LABEL as GPU_TIMER_CASCADE_TOTAL, FRAME_SLOTS as GPU_TIMER_FRAME_SLOTS,
    FULL_REDRAW_LABEL as GPU_TIMER_FULL_REDRAW, TOTAL_LABEL as GPU_TIMER_TOTAL,
};
pub use waiting_casters::WaitingShadowCasters;

/// Adds virtual shadow maps for directional lights with [`VirtualShadowMap`].
pub struct VirtualShadowMapPlugin;

impl Plugin for VirtualShadowMapPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "types.wesl");
        load_shader_library!(app, "sample.wesl");
        load_shader_library!(app, "raster.wesl");
        load_shader_library!(app, "projection_bindings.wesl");
        embedded_asset!(app, "management.wesl");
        embedded_asset!(app, "projection.wesl");
        embedded_asset!(app, "mask_filter.wesl");

        let stats = VirtualShadowMapStats::default();
        app.insert_resource(stats.clone())
            .add_systems(PostUpdate, add_depth_prepass_for_virtual_shadows);

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .insert_resource(stats)
            .init_resource::<VirtualShadowCasterBoxes>()
            .init_resource::<VirtualShadowInstanceLevels>()
            .init_resource::<WaitingShadowCasters>()
            .add_systems(
                RenderStartup,
                (
                    init_virtual_shadow_pipelines,
                    projection::init_virtual_shadow_projection_pipeline,
                ),
            )
            .add_systems(
                ExtractSchedule,
                (
                    extract_virtual_shadow_views,
                    timers::extract_virtual_shadow_gpu_timers,
                ),
            )
            .add_systems(
                Render,
                (
                    prepare_virtual_shadow_maps
                        .in_set(RenderSystems::PrepareResources)
                        .in_set(VirtualShadowSystems::Prepare),
                    (
                        material_changes::collect_standard_cutout_changes,
                        waiting_casters::collect_waiting_shadow_casters,
                    )
                        .in_set(RenderSystems::PrepareResources)
                        .before(VirtualShadowSystems::Prepare),
                    timers::prepare_virtual_shadow_gpu_timers
                        .in_set(RenderSystems::PrepareResources),
                    prepare_virtual_shadow_bind_groups.in_set(RenderSystems::PrepareBindGroups),
                    // The mask takes its size from the prepass textures: a view that gets them
                    // this frame (a new camera, or one that had no prepass) needs them first, or
                    // its mesh view bind group lacks the mask its pipelines expect.
                    projection::prepare_virtual_shadow_masks
                        .in_set(RenderSystems::PrepareResources)
                        .after(prepare_prepass_textures),
                    projection::prepare_virtual_shadow_projection_bind_groups
                        .in_set(RenderSystems::PrepareBindGroups),
                    prepare_virtual_shadow_standard_resources
                        .in_set(RenderSystems::PrepareBindGroups),
                ),
            )
            .add_systems(
                Core3d,
                (
                    virtual_shadow_page_management
                        .after(Core3dSystems::Prepass)
                        .before(main_opaque_pass_3d)
                        .in_set(VirtualShadowSystems::PageManagement),
                    virtual_shadow_standard_raster
                        .before(main_opaque_pass_3d)
                        .in_set(VirtualShadowSystems::Raster),
                    virtual_shadow_projection
                        .before(main_opaque_pass_3d)
                        .in_set(VirtualShadowSystems::Projection),
                ),
            )
            .configure_sets(
                Core3d,
                (
                    VirtualShadowSystems::PageManagement,
                    VirtualShadowSystems::Raster.after(VirtualShadowSystems::PageManagement),
                    VirtualShadowSystems::Projection.after(VirtualShadowSystems::Raster),
                )
                    .after(Core3dSystems::Prepass)
                    .before(Core3dSystems::MainPass),
            )
            .add_systems(
                RenderGraph,
                (
                    copy_virtual_shadow_stats
                        .after(RenderGraphSystems::Render)
                        .before(RenderGraphSystems::Submit),
                    timers::resolve_virtual_shadow_gpu_timers
                        .after(RenderGraphSystems::Render)
                        .before(RenderGraphSystems::Submit),
                    map_virtual_shadow_stats.in_set(RenderGraphSystems::Finish),
                    timers::map_virtual_shadow_gpu_timers.in_set(RenderGraphSystems::Finish),
                ),
            );
    }
}

/// Pixels per side of the tile of a `mark_depth` workgroup (`management.wesl`).
const MARK_TILE: u32 = 16;
/// Pages per side of the block of a `build_mask_blocks` workgroup (`management.wesl`).
const MASK_BLOCK: u32 = 16;

/// The timer label of the page management's depth marking (with the entry update before it).
const MARK_DEPTH_LABEL: &str = "virtual_shadow_mark_depth";

/// The render systems of virtual shadow maps in [`Core3d`], in order.
#[derive(SystemSet, Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VirtualShadowSystems {
    /// [`Render`], `PrepareResources`: places the clipmaps and uploads the frame's invalidations.
    Prepare,
    /// Marks, allocates and clears the pages of the frame.
    PageManagement,
    /// Rasterizes shadow casters into the pages to render.
    Raster,
    /// Projects the map into the screen-space mask the lighting reads (ray-traced filter).
    Projection,
}

/// Why a virtual shadow map draws every page again in a frame.
///
/// Each of these concerns the whole map. A caster that changes, arrives or becomes ready to draw is no
/// such cause: it marks the pages under its box.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum VirtualShadowRedrawCause {
    /// The map was just made, or its settings changed.
    NewMap,
    /// The light turned.
    LightTurned,
    /// The LOD threshold of the meshlets changed ([`VirtualShadowCasterBoxes::invalidate_all`]).
    LodThreshold,
    /// A raster chain could not run last frame, as a rule because one of the pipelines that all casters
    /// share is compiling.
    PipelinesCompiling,
    /// Draws were dropped for lack of output slots, and nobody knows which.
    DrawsDropped,
}

impl VirtualShadowRedrawCause {
    /// How many causes there are.
    pub const COUNT: usize = Self::ALL.len();

    /// Every cause, in the order of [`VirtualShadowMapFrameStats::full_redraws`].
    pub const ALL: [Self; 5] = [
        Self::NewMap,
        Self::LightTurned,
        Self::LodThreshold,
        Self::PipelinesCompiling,
        Self::DrawsDropped,
    ];

    /// The bit of [`VirtualShadowMapFrameStats::full_redraw_causes`].
    pub const fn bit(self) -> u32 {
        1 << self as u32
    }
}

/// What the CPU decided for a frame of a map; published with the GPU's statistics of that frame.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct FrameDecisions {
    /// [`VirtualShadowRedrawCause::bit`]s; 0: only pages that changed are drawn.
    causes: u32,
    /// Frames per cause since the map was made.
    full_redraws: [u32; VirtualShadowRedrawCause::COUNT],
    /// Rectangles of changed casters uploaded.
    changed_boxes: u32,
    /// Casters in the map's volume that are not drawn yet.
    waiting_casters: u32,
}

impl FrameDecisions {
    /// The next frame's decisions.
    fn next(&self, causes: u32, changed_boxes: usize, waiting_casters: usize) -> Self {
        let mut full_redraws = self.full_redraws;
        for cause in VirtualShadowRedrawCause::ALL {
            full_redraws[cause as usize] += u32::from(causes & cause.bit() != 0);
        }
        Self {
            causes,
            full_redraws,
            changed_boxes: changed_boxes as u32,
            waiting_casters: waiting_casters as u32,
        }
    }
}

/// What the last frame's page management did, read back from the GPU (a few frames late).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VirtualShadowMapFrameStats {
    /// Pages a pixel (or the coarse levels) asked for.
    pub requested: u32,
    /// Requested pages that were mapped and valid: nothing to render.
    pub cached: u32,
    /// Pages rendered: new allocations plus invalidated pages.
    pub rendered: u32,
    /// Requested pages that got no physical page (the pool was full).
    pub overflow: u32,
    /// Requested pages that were not mapped before.
    pub allocated: u32,
    /// Physical pages in the pool.
    pub pool_pages: u32,
    /// Standard-mesh instances tested against the levels' pages to render (those visible to the
    /// map's view on the CPU and in its culling volume).
    pub standard_instances_tested: u32,
    /// Standard-mesh draws: an instance counts once per level it is drawn into (over a page to
    /// render).
    pub standard_instances_drawn: u32,
    /// Standard-mesh draws dropped for lack of output slots (the map is then rendered again).
    pub standard_draws_dropped: u32,
    /// Rendered pages whose static casters rendered (new or dirty pages).
    pub static_rendered: u32,
    /// Rendered pages that rendered only their dynamic casters (static separation).
    pub dynamic_rendered: u32,
    /// Requested pages drawn from coarser meshlet geometry than asked for, whose geometry pages had
    /// not landed or whose redraw is still waiting.
    pub coarse: u32,
    /// Coarse pages drawn again because meshlet pages had landed, since the map was made (wraps).
    pub coarse_redrawn: u32,
    /// Dynamic standard-mesh casters seen by the preprocessing (static separation).
    pub standard_dynamic_instances: u32,
    /// Standard-mesh draws of static casters.
    pub standard_static_draws: u32,
    /// Standard-mesh draws of dynamic casters.
    pub standard_dynamic_draws: u32,
    /// Debug (counted only while this module's debug log is on): fragments of the standard-mesh
    /// raster that wrote a page, and those whose page was not to be rendered (clipped too loosely).
    pub standard_fragments_written: u32,
    pub standard_fragments_discarded: u32,
    /// The same for the meshlet hardware raster.
    pub meshlet_fragments_written: u32,
    pub meshlet_fragments_discarded: u32,
    /// Most cluster queue slots the meshlet chain needed in one frame since the previous readback (of
    /// `MeshletPlugin::cluster_buffer_slots`; the chain's queues are its own, separate from the
    /// views'). A frame that renders no page needs none.
    pub meshlet_cluster_slots_needed: u32,
    /// Meshlet queue writes the chain skipped since the previous readback because a queue was full:
    /// those casters are missing from the pages until they render again.
    pub meshlet_clusters_dropped: u32,
    /// The LOD threshold in texels these numbers were made with (`MeshletLodError::shadow_texels`;
    /// 0 without meshlets).
    pub meshlet_lod_texels: f32,
    /// Why this frame drew every page again: [`VirtualShadowRedrawCause::bit`]s, 0 if it did not.
    pub full_redraw_causes: u32,
    /// Frames that drew every page again since the map was made, per [`VirtualShadowRedrawCause`]
    /// (every frame counts, also those between two readbacks).
    pub full_redraws: [u32; VirtualShadowRedrawCause::COUNT],
    /// Boxes of changed casters whose pages this frame marked.
    pub changed_boxes: u32,
    /// Standard-mesh casters in the map's volume that were not drawn: mesh or material not prepared,
    /// or pipeline compiling.
    pub waiting_casters: u32,
    /// Counts up with every frame read back, so a reader can tell new numbers from old ones.
    pub readback: u64,
}

/// Page statistics of the camera's virtual shadow map, shared between the main and the render world.
#[derive(Resource, Clone, Default)]
pub struct VirtualShadowMapStats(Arc<Mutex<Option<VirtualShadowMapFrameStats>>>);

impl VirtualShadowMapStats {
    /// The latest statistics read back, if any.
    pub fn get(&self) -> Option<VirtualShadowMapFrameStats> {
        *self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    fn set(&self, mut stats: VirtualShadowMapFrameStats) {
        let mut published = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        stats.readback = published.map_or(0, |p| p.readback) + 1;
        *published = Some(stats);
    }
}

/// Render world: the camera view samples the virtual shadow map of `light`.
#[derive(Component, Clone, Debug)]
pub struct ViewVirtualShadowMap {
    /// The render entity of the directional light.
    pub light: Entity,
    /// The light's settings, sanitized.
    pub settings: VirtualShadowMap,
    /// World to the map's light space (rotation only): the light's rotation, or its
    /// [`VirtualShadowRotation`] while it has one.
    pub light_from_world: Mat4,
    /// The camera's world position.
    pub camera_position: Vec3,
    /// The direction towards the light as the map has it (the +z of its light space; the light's
    /// shading has its own), and the light's normal bias as its cascades get it
    /// (`DirectionalLight::shadow_normal_bias` scaled by √2). There is no depth bias: the cascades'
    /// world-space offset would be several texels of a clipmap level, whose texel is about a pixel.
    pub direction_to_light: Vec3,
    pub shadow_normal_bias: f32,
}

/// Render world: the buffers the mesh view bind group needs to sample a view's virtual shadow map.
#[derive(Component)]
pub struct ViewVirtualShadowMapBindings {
    pub uniform: Buffer,
    pub page_table: Buffer,
    pub pool_view: TextureView,
}

/// The shader-side description of a clipmap level (`types.wesl`).
#[derive(Clone, Copy, Default, ShaderType)]
pub struct GpuVirtualShadowLevel {
    clip_from_world: Mat4,
    origin: Vec2,
    origin_page: IVec2,
    texel_size: f32,
    depth_anchor: f32,
    depth_half_range: f32,
    flags: u32,
}

/// The per-frame uniform of a view's virtual shadow map (`types.wesl`).
#[derive(Clone, Copy, Default, ShaderType)]
pub struct VirtualShadowUniform {
    light_from_world: Mat4,
    camera_light: Vec3,
    level_count: u32,
    first_level: i32,
    pages_per_side: u32,
    virtual_size: u32,
    pool_pages: u32,
    pool_columns: u32,
    frame: u32,
    flags: u32,
    invalidation_count: u32,
    stale_count: u32,
    lod_bias: f32,
    coarse_levels: u32,
    debug_view: u32,
    filter_rays: u32,
    filter_samples: u32,
    mark_margin_texels: f32,
    pixel_footprint: f32,
    tan_source_radius: f32,
    ray_length: f32,
    static_row_offset: u32,
    direction_to_light: Vec3,
    shadow_normal_bias: f32,
    levels: [GpuVirtualShadowLevel; VSM_MAX_LEVELS as usize],
}

/// Words of one level's render mask (`types.wesl`): all mips of a `pages_per_side`² grid.
pub(crate) fn mask_level_size(pages_per_side: u32) -> u32 {
    (0..=pages_per_side.trailing_zeros())
        .map(|mip| (pages_per_side >> mip) * (pages_per_side >> mip))
        .sum()
}

const FLAG_INVALIDATE_ALL: u32 = 1;
const FLAG_STATIC_SEPARATION: u32 = 2;
const FLAG_COUNT_FRAGMENTS: u32 = 4;
const FLAG_REDRAW_COARSE: u32 = 8;
const LEVEL_FLAG_RESET: u32 = 1;
/// Physical pages per row of the pool texture (8192 texels).
const POOL_COLUMNS: u32 = 64;
/// Changed-caster rectangles per row of the invalidation's dispatch: a device takes at least 65535
/// workgroups per dimension (`INVALIDATIONS_PER_ROW` in `management.wesl`).
const INVALIDATIONS_PER_ROW: u32 = 32768;

/// The workgroups that mark the pages under `count` rectangles in `levels` clipmap levels.
fn invalidation_groups(count: u32, levels: u32) -> [u32; 3] {
    [
        count.min(INVALIDATIONS_PER_ROW),
        levels,
        count.div_ceil(INVALIDATIONS_PER_ROW),
    ]
}

/// Size of `AllocState` in `management.wesl`, and the offsets of its fields read here.
const ALLOC_STATE_SIZE: u64 = 128;
/// The bytes of `AllocState` cleared every frame: all but its last word, `coarse_redrawn`.
const ALLOC_CLEARED_SIZE: u64 = ALLOC_STATE_SIZE - 4;
const ALLOC_DISPATCH_OFFSET: u64 = 76;
const CLEAR_DISPATCH_OFFSET: u64 = 88;
/// Bytes of raster counters read back after the page statistics.
const RASTER_STATS_SIZE: u64 = 108;
/// Bytes of the standard-mesh counters (`vsm_stats` in `mesh_preprocess.wesl`), read back last.
const STANDARD_STATS_SIZE: u64 = 48;
/// The meshlet chain's (most cluster slots one frame needed, clusters dropped, LOD threshold in
/// texels) from the words of its `CullState` (`virtual_shadow_cull.wesl`): the first two since the
/// last readback, since a frame between two readbacks can be the only one that overflows.
fn meshlet_numbers(state: &[u32]) -> (u32, u32, f32) {
    (state[25], state[24], f32::from_bits(state[23]))
}

/// The readback: page statistics, meshlet counters, standard-mesh counters.
const READBACK_SIZE: u64 = ALLOC_STATE_SIZE + RASTER_STATS_SIZE + STANDARD_STATS_SIZE;

/// Render world: this frame's changed casters as light-independent world boxes: those of
/// [`ShadowCasterChanges`], plus what render-world code adds before [`VirtualShadowSystems::Prepare`]
/// (meshlet instances that appear in or leave the GPU scene, which can lag the main world's change).
#[derive(Resource, Default)]
pub struct VirtualShadowCasterBoxes {
    /// Of static casters: what the pages under them have cached is stale.
    stale: Vec<bevy_light::WorldBox>,
    /// Of dynamic casters: the pages under them draw their dynamic casters again.
    dynamic: Vec<bevy_light::WorldBox>,
    invalidate_all: bool,
    /// Meshlet pages have landed: cached pages drawn without them are drawn again.
    redraw_coarse: bool,
}

impl VirtualShadowCasterBoxes {
    /// Marks the pages under `world_box` stale in every virtual shadow map this frame.
    pub fn push(&mut self, world_box: bevy_light::WorldBox) {
        self.stale.push(world_box);
    }

    /// Marks the pages under `world_box` as under a changed dynamic caster this frame. With static
    /// separation they keep their static casters.
    pub fn push_dynamic(&mut self, world_box: bevy_light::WorldBox) {
        self.dynamic.push(world_box);
    }

    /// Renders every page of every virtual shadow map again this frame: for a change that alters how
    /// all casters rasterize (their LOD threshold), so that cached and fresh pages do not mix.
    pub fn invalidate_all(&mut self) {
        self.invalidate_all = true;
    }

    /// Renders the pages marked coarse (`ENTRY_COARSE`) again, a few a frame: geometry that was
    /// missing when they were drawn may be there now.
    pub(crate) fn redraw_coarse(&mut self) {
        self.redraw_coarse = true;
    }
}

/// Main world: virtual shadow maps mark their pages from the depth prepass.
fn add_depth_prepass_for_virtual_shadows(
    mut commands: Commands,
    lights: Query<&VirtualShadowMap, With<DirectionalLight>>,
    cameras: Query<(Entity, Has<DepthPrepass>, Has<NormalPrepass>), With<Camera3d>>,
) {
    if lights.is_empty() {
        return;
    }
    // A tracing map is projected into a screen-space mask from the prepass depth and normals.
    let traces = lights
        .iter()
        .any(|map| !matches!(map.filter, VirtualShadowFilter::Hard));
    for (camera, depth, normal) in &cameras {
        if !depth {
            info_once!(
                "A directional light has a VirtualShadowMap: adding DepthPrepass to 3D cameras"
            );
            commands.entity(camera).insert(DepthPrepass);
        }
        if traces && !normal {
            info_once!(
                "A directional light's VirtualShadowMap traces: adding NormalPrepass to 3D cameras"
            );
            commands.entity(camera).insert(NormalPrepass);
        }
    }
}

/// Whether `camera` reads a virtual shadow map from this light in this frame. The light needs the
/// cascades `PostUpdate` builds: without them (shadows switched on or a camera activated later in the
/// frame) the map's pages would be drawn without the standard meshes, and kept.
fn shadows_camera(
    light: &DirectionalLight,
    cascades: &Cascades,
    light_layers: Option<&RenderLayers>,
    camera: Entity,
    camera_layers: &RenderLayers,
) -> bool {
    light.shadow_maps_enabled
        && cascades.cascades.contains_key(&camera)
        && light_layers
            .cloned()
            .unwrap_or_default()
            .intersects(camera_layers)
}

fn extract_virtual_shadow_views(
    mut commands: Commands,
    pipelines: Option<Res<VirtualShadowPipelines>>,
    cameras: Extract<
        Query<
            (
                Entity,
                RenderEntity,
                &Camera,
                &GlobalTransform,
                Option<&RenderLayers>,
                Has<DepthPrepass>,
                Has<NormalPrepass>,
                Option<&Msaa>,
            ),
            With<Camera3d>,
        >,
    >,
    lights: Extract<
        Query<(
            RenderEntity,
            &DirectionalLight,
            &VirtualShadowMap,
            &Cascades,
            &GlobalTransform,
            Option<&RenderLayers>,
            Option<&VirtualShadowRotation>,
        )>,
    >,
    changes: Extract<Res<ShadowCasterChanges>>,
    mut boxes: ResMut<VirtualShadowCasterBoxes>,
) {
    boxes.stale.clear();
    boxes.dynamic.clear();
    boxes.invalidate_all = false;
    boxes.redraw_coarse = false;
    boxes.stale.extend(&changes.boxes);
    boxes.dynamic.extend(&changes.dynamic_boxes);
    let supported = pipelines.is_some();
    for (
        camera_main_entity,
        camera_entity,
        camera,
        camera_transform,
        camera_layers,
        depth_prepass,
        normal_prepass,
        msaa,
    ) in &cameras
    {
        let camera_layers = camera_layers.cloned().unwrap_or_default();
        let light = (supported && camera.is_active && depth_prepass)
            .then(|| {
                lights.iter().find(|(_, light, _, cascades, _, layers, _)| {
                    shadows_camera(light, cascades, *layers, camera_main_entity, &camera_layers)
                })
            })
            .flatten();
        let mut entity = commands.entity(camera_entity);
        match light {
            Some((light_entity, light, settings, _, light_transform, _, held_rotation)) => {
                let settings = settings.sanitized();
                // The lighting reads a projected mask when the map traces and the camera has the
                // prepass normals, without multisampling.
                let traces = !matches!(settings.filter, VirtualShadowFilter::Hard);
                let single_sample = msaa.is_none_or(|msaa| msaa.samples() == 1);
                let projected = traces && normal_prepass && single_sample;
                let (light_from_world, direction_to_light) =
                    map_light_space(VirtualShadowRotation::of(held_rotation, light_transform));
                entity.insert(ViewVirtualShadowMap {
                    light: light_entity,
                    settings,
                    light_from_world,
                    camera_position: camera_transform.translation(),
                    direction_to_light,
                    shadow_normal_bias: light.shadow_normal_bias * core::f32::consts::SQRT_2,
                });
                if projected {
                    entity.insert(ViewVirtualShadowMask);
                } else {
                    entity.remove::<(
                        ViewVirtualShadowMask,
                        ViewVirtualShadowMaskTexture,
                        ViewVirtualShadowTracedTexture,
                        VirtualShadowProjectionBindGroup,
                    )>();
                }
            }
            None => {
                entity.remove::<(
                    ViewVirtualShadowMap,
                    ViewVirtualShadowMapBindings,
                    VirtualShadowMapState,
                    VirtualShadowBindGroups,
                    ViewVirtualShadowMask,
                    ViewVirtualShadowMaskTexture,
                    ViewVirtualShadowTracedTexture,
                    VirtualShadowProjectionBindGroup,
                )>();
            }
        }
    }
}

/// A map's world-to-light matrix and the direction towards its light, of the rotation it is drawn
/// with.
fn map_light_space(rotation: Quat) -> (Mat4, Vec3) {
    (Mat4::from_quat(rotation).transpose(), rotation * Vec3::Z)
}

/// Compute pipelines of the page management.
#[derive(Resource)]
pub struct VirtualShadowPipelines {
    management_layout: BindGroupLayoutDescriptor,
    mark_layout: BindGroupLayoutDescriptor,
    mark_layout_multisampled: BindGroupLayoutDescriptor,
    clear_layout: BindGroupLayoutDescriptor,
    update_entries: CachedComputePipelineId,
    invalidate: CachedComputePipelineId,
    mark_depth: CachedComputePipelineId,
    mark_depth_multisampled: CachedComputePipelineId,
    collect_requests: CachedComputePipelineId,
    classify_pool: CachedComputePipelineId,
    prefix: CachedComputePipelineId,
    scatter_pool: CachedComputePipelineId,
    allocate: CachedComputePipelineId,
    prepare_clear: CachedComputePipelineId,
    clear_pages: CachedComputePipelineId,
    build_mask_blocks: CachedComputePipelineId,
    build_mask_mip: CachedComputePipelineId,
}

fn init_virtual_shadow_pipelines(
    mut commands: Commands,
    render_device: Res<RenderDevice>,
    render_adapter: Res<RenderAdapter>,
    asset_server: Res<AssetServer>,
    pipeline_cache: Res<PipelineCache>,
) {
    // The pages are cleared through a read-write `R32Uint` texture, which some devices with texture
    // atomics lack (the iOS simulator).
    let clears_pages = render_adapter
        .get_texture_format_features(TextureFormat::R32Uint)
        .flags
        .contains(TextureFormatFeatureFlags::STORAGE_READ_WRITE);
    if !clears_pages
        || !render_device
            .features()
            .contains(WgpuFeatures::TEXTURE_ATOMIC)
    {
        warn_once!(
            "Virtual shadow maps need 32-bit texture atomics and read-write storage textures, which this device lacks: \
             directional lights keep their shadow cascades"
        );
        return;
    }
    let shader = load_embedded_asset!(asset_server.as_ref(), "management.wesl");
    let management_layout = BindGroupLayoutDescriptor::new(
        "virtual_shadow_management_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                uniform_buffer::<VirtualShadowUniform>(false),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_sized(false, None),
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
            ),
        ),
    );
    let mark_layout = |multisampled: bool| {
        BindGroupLayoutDescriptor::new(
            if multisampled {
                "virtual_shadow_mark_layout_multisampled"
            } else {
                "virtual_shadow_mark_layout"
            },
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (
                    uniform_buffer::<bevy_render::view::ViewUniform>(true),
                    if multisampled {
                        texture_depth_2d_multisampled()
                    } else {
                        texture_depth_2d()
                    },
                ),
            ),
        )
    };
    let mark_layout_single = mark_layout(false);
    let mark_layout_multisampled = mark_layout(true);
    let clear_layout = BindGroupLayoutDescriptor::new(
        "virtual_shadow_clear_layout",
        &BindGroupLayoutEntries::single(
            ShaderStages::COMPUTE,
            texture_storage_2d(TextureFormat::R32Uint, StorageTextureAccess::ReadWrite),
        ),
    );
    let pipeline =
        |entry: &'static str, layout: Vec<BindGroupLayoutDescriptor>, defs: Vec<ShaderDefVal>| {
            pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(format!("virtual_shadow_{entry}").into()),
                layout,
                immediate_size: if entry == "build_mask_mip" { 4 } else { 0 },
                shader: shader.clone(),
                shader_defs: defs,
                entry_point: Some(entry.into()),
                ..default()
            })
        };
    let m = || vec![management_layout.clone()];
    commands.insert_resource(VirtualShadowPipelines {
        update_entries: pipeline("update_entries", m(), vec![]),
        invalidate: pipeline("invalidate", m(), vec![]),
        mark_depth: pipeline(
            "mark_depth",
            vec![management_layout.clone(), mark_layout_single.clone()],
            vec!["MARK_DEPTH".into()],
        ),
        mark_depth_multisampled: pipeline(
            "mark_depth",
            vec![management_layout.clone(), mark_layout_multisampled.clone()],
            vec!["MARK_DEPTH".into(), "MULTISAMPLED".into()],
        ),
        collect_requests: pipeline("collect_requests", m(), vec![]),
        classify_pool: pipeline("classify_pool", m(), vec![]),
        prefix: pipeline("prefix", m(), vec![]),
        scatter_pool: pipeline("scatter_pool", m(), vec![]),
        allocate: pipeline("allocate", m(), vec![]),
        prepare_clear: pipeline("prepare_clear", m(), vec![]),
        clear_pages: pipeline(
            "clear_pages",
            vec![management_layout.clone(), clear_layout.clone()],
            vec!["CLEAR_PAGES".into()],
        ),
        build_mask_blocks: pipeline("build_mask_blocks", m(), vec![]),
        build_mask_mip: pipeline("build_mask_mip", m(), vec!["BUILD_MASK_MIP".into()]),
        management_layout,
        mark_layout: mark_layout_single,
        mark_layout_multisampled,
        clear_layout,
    });
}

/// Rows of pages of one layer of the pool.
fn pool_rows(pool_pages: u32) -> u32 {
    pool_pages.min(65535).div_ceil(POOL_COLUMNS)
}

/// Texel rows from a page of the combined layer to the same page of the static layer, 0 without
/// static separation.
fn static_row_offset(settings: &VirtualShadowMap) -> u32 {
    if settings.static_separation {
        pool_rows(settings.pool_pages) * VSM_PAGE_SIZE
    } else {
        0
    }
}

/// GPU resources of one view's virtual shadow map.
struct VirtualShadowGpu {
    uniform: UniformBuffer<VirtualShadowUniform>,
    page_table: Buffer,
    page_owner: Buffer,
    physical_pages: Buffer,
    alloc: Buffer,
    new_requests: Buffer,
    available: Buffer,
    render_list: Buffer,
    render_mask: Buffer,
    invalidations: Buffer,
    invalidation_capacity: usize,
    /// Kept alive with its view.
    _pool: Texture,
    pool_view: TextureView,
    stats_readback: Buffer,
    /// Counters of the raster passes (the meshlet chain's `CullState`), read back with the page
    /// statistics.
    raster_stats: Buffer,
    /// Indirect arguments copied out of `alloc`: a buffer bound for writing cannot be read as
    /// indirect arguments in the same dispatch.
    indirect: Buffer,
    /// Counters of the standard-mesh preprocessing, cleared every frame.
    standard_stats: Buffer,
    stats_state: Arc<AtomicU8>,
    /// Set when the statistics were copied: the meshlet chain then starts a new window.
    stats_taken: AtomicBool,
}

const STATS_IDLE: u8 = 0;
const STATS_COPIED: u8 = 1;
const STATS_MAPPING: u8 = 2;
const STATS_MAPPED: u8 = 3;

impl VirtualShadowGpu {
    fn new(device: &RenderDevice, settings: &VirtualShadowMap) -> Self {
        let n = settings.pages_per_side();
        let entries = (n * n * settings.level_count) as u64;
        let pool_pages = settings.pool_pages.min(65535);
        let storage = |label: &'static str, size: u64, extra: BufferUsages| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size: size.max(16),
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST | extra,
                mapped_at_creation: false,
            })
        };
        let physical_pages = device.create_buffer_with_data(&BufferInitDescriptor {
            label: Some("virtual_shadow_physical_pages"),
            // Every page free: owner `NO_ENTRY`, never requested.
            contents: &[0xFF, 0xFF, 0xFF, 0xFF, 0, 0, 0, 0].repeat(pool_pages as usize),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
        });
        // With static separation, the static layer follows the combined one.
        let rows = pool_rows(pool_pages);
        let layers = if settings.static_separation { 2 } else { 1 };
        let pool = device.create_texture(&TextureDescriptor {
            label: Some("virtual_shadow_pool"),
            size: Extent3d {
                width: POOL_COLUMNS * VSM_PAGE_SIZE,
                height: layers * rows * VSM_PAGE_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R32Uint,
            usage: TextureUsages::STORAGE_BINDING
                | TextureUsages::STORAGE_ATOMIC
                | TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let pool_view = pool.create_view(&TextureViewDescriptor::default());
        Self {
            uniform: UniformBuffer::default(),
            page_table: storage(
                "virtual_shadow_page_table",
                entries * 4,
                BufferUsages::empty(),
            ),
            page_owner: storage(
                "virtual_shadow_page_owner",
                entries * 8,
                BufferUsages::empty(),
            ),
            physical_pages,
            alloc: storage(
                "virtual_shadow_alloc_state",
                ALLOC_STATE_SIZE,
                BufferUsages::INDIRECT | BufferUsages::COPY_SRC,
            ),
            new_requests: storage(
                "virtual_shadow_new_requests",
                entries * 4,
                BufferUsages::empty(),
            ),
            available: storage(
                "virtual_shadow_available",
                u64::from(pool_pages) * 4,
                BufferUsages::empty(),
            ),
            render_list: storage(
                "virtual_shadow_render_list",
                entries * 4,
                BufferUsages::empty(),
            ),
            render_mask: storage(
                "virtual_shadow_render_mask",
                u64::from(mask_level_size(n) * settings.level_count) * 4,
                BufferUsages::empty(),
            ),
            invalidations: storage("virtual_shadow_invalidations", 16, BufferUsages::empty()),
            invalidation_capacity: 1,
            _pool: pool,
            pool_view,
            indirect: device.create_buffer(&BufferDescriptor {
                label: Some("virtual_shadow_indirect"),
                size: 32,
                usage: BufferUsages::INDIRECT | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            raster_stats: storage(
                "virtual_shadow_raster_stats",
                RASTER_STATS_SIZE,
                BufferUsages::COPY_SRC,
            ),
            stats_readback: device.create_buffer(&BufferDescriptor {
                label: Some("virtual_shadow_stats_readback"),
                size: READBACK_SIZE,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            standard_stats: storage(
                "virtual_shadow_standard_stats",
                STANDARD_STATS_SIZE,
                BufferUsages::COPY_SRC,
            ),
            stats_state: Arc::new(AtomicU8::new(STATS_IDLE)),
            stats_taken: AtomicBool::new(false),
        }
    }
}

/// Render world: a view's virtual shadow map across frames.
#[derive(Component)]
pub struct VirtualShadowMapState {
    settings: VirtualShadowMap,
    light_from_world: Mat4,
    clipmap: Option<VirtualShadowClipmap>,
    frame: u32,
    gpu: VirtualShadowGpu,
    /// The raster passes' only attachment, shared by the standard and the meshlet raster.
    raster_target: CachedTexture,
    /// Workgroups of the entry passes and the pool passes.
    entry_count: u32,
    /// The causes ([`VirtualShadowRedrawCause::bit`]) for which the pages rendered this frame lack any
    /// number of casters: the next frame renders every page again.
    incomplete: AtomicU32,
    decisions: FrameDecisions,
    /// The decisions of the frame whose statistics are on their way back.
    copied_decisions: FrameDecisions,
    /// Changed-caster rectangles uploaded this frame.
    invalidation_count: u32,
}

impl VirtualShadowMapState {
    /// The sanitized settings.
    pub fn settings(&self) -> &VirtualShadowMap {
        &self.settings
    }

    /// The per-frame uniform (`VirtualShadowUniform`).
    pub fn uniform_binding(&self) -> Option<BindingResource<'_>> {
        self.gpu.uniform.binding()
    }

    /// The page table: one `u32` entry per page of every level.
    pub fn page_table(&self) -> &Buffer {
        &self.gpu.page_table
    }

    /// The render mask: per level, every mip of the pages rendered this frame.
    pub fn render_mask(&self) -> &Buffer {
        &self.gpu.render_mask
    }

    /// The physical page pool (`R32Uint`, storage and atomics).
    pub fn pool_view(&self) -> &TextureView {
        &self.gpu.pool_view
    }

    /// The raster counters cleared every frame (`vsm_stats` of `mesh_preprocess.wesl`, 12 words);
    /// words 10 and 11 count the meshlet hardware raster's fragments that wrote a page and that did
    /// not (with `FLAG_COUNT_FRAGMENTS`).
    pub fn standard_stats(&self) -> &Buffer {
        &self.gpu.standard_stats
    }

    /// The raster passes' attachment: one target for the standard and the meshlet raster, which
    /// both write nothing to it.
    pub fn raster_target(&self) -> &TextureView {
        &self.raster_target.default_view
    }

    /// Where the meshlet chain copies its counters (`CullState`, 108 bytes) at the end of its passes.
    pub fn raster_stats(&self) -> &Buffer {
        &self.gpu.raster_stats
    }

    /// Whether the statistics since the last call were copied for readback.
    pub(crate) fn take_stats_window(&self) -> bool {
        self.gpu.stats_taken.swap(false, Ordering::Relaxed)
    }

    /// Called by a raster pass that skipped this frame's pages: the next frame renders every page.
    /// For single casters that are not ready there is [`WaitingShadowCasters`].
    pub fn mark_incomplete(&self, cause: VirtualShadowRedrawCause) {
        self.incomplete.fetch_or(cause.bit(), Ordering::Relaxed);
    }
}

/// The raster passes' only attachment: one `virtual_size`² `R8Uint` target, never written (the color
/// write mask is empty). The standard and the meshlet raster share it, so one target serves both; at
/// the default 16384 texels it is 256 MiB where the device does not keep transient attachments in
/// lazily allocated memory.
fn virtual_shadow_raster_target(
    device: &RenderDevice,
    texture_cache: &mut TextureCache,
    virtual_size: u32,
) -> CachedTexture {
    texture_cache.get(
        device,
        TextureDescriptor {
            label: Some("virtual_shadow_raster_target"),
            size: Extent3d {
                width: virtual_size,
                height: virtual_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: VIRTUAL_SHADOW_TARGET_FORMAT,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::TRANSIENT_ATTACHMENT,
            view_formats: &[],
        },
    )
}

fn prepare_virtual_shadow_maps(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut texture_cache: ResMut<TextureCache>,
    boxes: Res<VirtualShadowCasterBoxes>,
    waiting: Res<WaitingShadowCasters>,
    stats: Res<VirtualShadowMapStats>,
    mut views: Query<(
        Entity,
        &ViewVirtualShadowMap,
        &ExtractedView,
        Option<&MainPassResolutionOverride>,
        Option<&mut VirtualShadowMapState>,
    )>,
) {
    for (entity, view, extracted_view, resolution_override, state) in &mut views {
        let settings = &view.settings;
        let is_fresh = !matches!(&state, Some(state) if state.settings == *settings);
        let mut fresh = None;
        let state = match state {
            Some(state) if state.settings == *settings => state.into_inner(),
            _ => {
                let n = settings.pages_per_side();
                fresh = Some(VirtualShadowMapState {
                    settings: settings.clone(),
                    light_from_world: view.light_from_world,
                    clipmap: None,
                    frame: 1,
                    gpu: VirtualShadowGpu::new(&device, settings),
                    raster_target: virtual_shadow_raster_target(
                        &device,
                        &mut texture_cache,
                        settings.virtual_size,
                    ),
                    entry_count: n * n * settings.level_count,
                    incomplete: AtomicU32::new(0),
                    decisions: FrameDecisions::default(),
                    copied_decisions: FrameDecisions::default(),
                    invalidation_count: 0,
                });
                fresh.as_mut().unwrap()
            }
        };

        // Statistics of an earlier frame, once read back.
        if state.gpu.stats_state.load(Ordering::Acquire) == STATS_MAPPED {
            let words: Option<[u32; READBACK_SIZE as usize / 4]> = state
                .gpu
                .stats_readback
                .slice(..)
                .get_mapped_range()
                .ok()
                .map(|view| bytemuck::pod_read_unaligned(&view[..READBACK_SIZE as usize]));
            state.gpu.stats_readback.unmap();
            state.gpu.stats_state.store(STATS_IDLE, Ordering::Release);
            if let Some(w) = words {
                // The meshlet chain's `CullState` follows the 29 words of `AllocState`, then the
                // standard-mesh counters.
                let r = &w[ALLOC_STATE_SIZE as usize / 4..];
                let standard = &r[RASTER_STATS_SIZE as usize / 4..];
                bevy_log::debug!(
                    "virtual shadow pages: requested {} cached {} rendered {} (static {} dynamic-only {}) \
                     allocated {} overflow {} coarse {} (redrawn so far {}); \
                     meshlets: instance entries {} bvh nodes {} clusters {} (sw {} hw {} masked sw {}) \
                     dropped {}; \
                     standard: instances tested {} drawn {} dropped {} dynamic instances {} \
                     static draws {} dynamic draws {} split draws {}; \
                     fragments written/discarded: standard {}/{} meshlet hw {}/{}",
                    w[25], w[26], w[1], w[27], w[28], w[0], w[2], w[29], w[31], r[20], r[21], r[22], r[13], r[17],
                    r[26], r[3], standard[0], standard[1], standard[2], standard[3], standard[4], standard[5],
                    standard[6], standard[8], standard[9], standard[10], standard[11]
                );
                // Draws without an output slot left their pages without those casters.
                if standard[2] > 0 {
                    state.mark_incomplete(VirtualShadowRedrawCause::DrawsDropped);
                }
                let (needed, dropped, texels) = meshlet_numbers(r);
                stats.set(VirtualShadowMapFrameStats {
                    allocated: w[0],
                    rendered: w[1],
                    overflow: w[2],
                    requested: w[25],
                    cached: w[26],
                    pool_pages: settings.pool_pages,
                    standard_instances_tested: standard[0],
                    standard_instances_drawn: standard[1],
                    standard_draws_dropped: standard[2],
                    static_rendered: w[27],
                    dynamic_rendered: w[28],
                    coarse: w[29],
                    coarse_redrawn: w[31],
                    standard_dynamic_instances: standard[3],
                    standard_static_draws: standard[4],
                    standard_dynamic_draws: standard[5],
                    standard_fragments_written: standard[8],
                    standard_fragments_discarded: standard[9],
                    meshlet_fragments_written: standard[10],
                    meshlet_fragments_discarded: standard[11],
                    // `CullState` of `virtual_shadow_cull.wesl`, in words.
                    meshlet_cluster_slots_needed: needed,
                    meshlet_clusters_dropped: dropped,
                    meshlet_lod_texels: texels,
                    full_redraw_causes: state.copied_decisions.causes,
                    full_redraws: state.copied_decisions.full_redraws,
                    changed_boxes: state.copied_decisions.changed_boxes,
                    waiting_casters: state.copied_decisions.waiting_casters,
                    readback: 0,
                });
            }
        }

        let previous = state.clipmap.as_ref();
        // A pixel's world size at unit distance (perspective; 0 otherwise: levels follow coverage).
        let projection = extracted_view.clip_from_view;
        let rows = resolution_override.map_or(extracted_view.viewport.w, |o| o.0.y) as f32;
        let pixel_footprint = if projection.w_axis.w == 0.0 && rows > 0.0 {
            2.0 / (projection.y_axis.y * rows)
        } else {
            0.0
        };
        let clipmap = VirtualShadowClipmap::new(
            settings,
            view.light_from_world,
            view.camera_position,
            previous.filter(|_| state.light_from_world == view.light_from_world),
        )
        .with_pixel_footprint(pixel_footprint);
        let mut flags = if settings.static_separation {
            FLAG_STATIC_SEPARATION
        } else {
            0
        };
        // The raster passes count their fragments only for the debug log (an atomic each).
        if bevy_log::tracing::enabled!(bevy_log::Level::DEBUG) {
            flags |= FLAG_COUNT_FRAGMENTS;
        }
        // Any number of changed casters marks its own pages only.
        let mut causes = state.incomplete.swap(0, Ordering::Relaxed);
        for (cause, is_so) in [
            (VirtualShadowRedrawCause::NewMap, is_fresh),
            (
                VirtualShadowRedrawCause::LightTurned,
                state.light_from_world != view.light_from_world,
            ),
            (VirtualShadowRedrawCause::LodThreshold, boxes.invalidate_all),
        ] {
            if is_so {
                causes |= cause.bit();
            }
        }
        if causes != 0 {
            flags |= FLAG_INVALIDATE_ALL;
        }
        if boxes.redraw_coarse {
            flags |= FLAG_REDRAW_COARSE;
        }
        let mut levels = [GpuVirtualShadowLevel::default(); VSM_MAX_LEVELS as usize];
        for (index, level) in clipmap.levels.iter().enumerate() {
            let reset = previous.and_then(|p| p.levels.get(index)).is_none_or(|p| {
                p.level != level.level
                    || p.depth_anchor != level.depth_anchor
                    || p.depth_half_range != level.depth_half_range
            });
            levels[index] = GpuVirtualShadowLevel {
                clip_from_world: clipmap.clip_from_world(index),
                origin: level.origin(),
                origin_page: level.origin_page,
                texel_size: level.texel_size,
                depth_anchor: level.depth_anchor,
                depth_half_range: level.depth_half_range,
                flags: if reset { LEVEL_FLAG_RESET } else { 0 },
            };
        }

        // Changed casters as light-space rectangles, those that make pages stale first. Without a static
        // layer every change does.
        let stale_count = if settings.static_separation {
            boxes.stale.len()
        } else {
            boxes.stale.len() + boxes.dynamic.len()
        };
        let rects: Vec<[f32; 4]> = boxes
            .stale
            .iter()
            .chain(&boxes.dynamic)
            .map(|b| {
                let (min, max) = b.light_bounds(&view.light_from_world);
                [min.x, min.y, max.x, max.y]
            })
            .collect();
        state.decisions = state.decisions.next(causes, rects.len(), waiting.count());
        if rects.len() > state.gpu.invalidation_capacity {
            let capacity = rects.len().next_power_of_two();
            state.gpu.invalidations = device.create_buffer(&BufferDescriptor {
                label: Some("virtual_shadow_invalidations"),
                size: (capacity * 16) as u64,
                usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            state.gpu.invalidation_capacity = capacity;
        }
        if !rects.is_empty() {
            queue.write_buffer(&state.gpu.invalidations, 0, bytemuck::cast_slice(&rects));
        }

        let (rays, samples) = match settings.filter {
            VirtualShadowFilter::Hard => (0, 0),
            VirtualShadowFilter::RayTraced { rays, samples } => (rays, samples),
            // No rays and some samples: percentage-closer soft shadows (`sample.wesl`).
            VirtualShadowFilter::Soft { samples } => (0, samples.max(1)),
        };
        state.gpu.uniform.set(VirtualShadowUniform {
            light_from_world: view.light_from_world,
            camera_light: clipmap.camera_light,
            level_count: settings.level_count,
            first_level: settings.first_level,
            pages_per_side: clipmap.pages_per_side,
            virtual_size: clipmap.virtual_size,
            pool_pages: settings.pool_pages.min(65535),
            pool_columns: POOL_COLUMNS,
            frame: state.frame,
            flags,
            invalidation_count: rects.len() as u32,
            stale_count: stale_count as u32,
            lod_bias: settings.resolution_lod_bias,
            coarse_levels: settings.coarse_levels,
            debug_view: settings.debug_view as u32,
            filter_rays: rays,
            filter_samples: samples,
            mark_margin_texels: 2.0,
            pixel_footprint: clipmap.pixel_footprint,
            tan_source_radius: ops::tan(settings.source_angle * 0.5),
            ray_length: settings.ray_length,
            static_row_offset: static_row_offset(settings),
            direction_to_light: view.direction_to_light,
            shadow_normal_bias: view.shadow_normal_bias,
            levels,
        });
        state.gpu.uniform.write_buffer(&device, &queue);
        // Every page is dirty anyway when everything is invalidated.
        state.invalidation_count = if flags & FLAG_INVALIDATE_ALL != 0 {
            0
        } else {
            rects.len() as u32
        };
        state.clipmap = Some(clipmap);
        state.light_from_world = view.light_from_world;
        state.frame = state.frame.wrapping_add(1).max(1);

        let bindings = ViewVirtualShadowMapBindings {
            uniform: state.gpu.uniform.buffer().unwrap().clone(),
            page_table: state.gpu.page_table.clone(),
            pool_view: state.gpu.pool_view.clone(),
        };
        let mut entity = commands.entity(entity);
        entity.insert(bindings);
        if let Some(fresh) = fresh {
            entity.insert(fresh);
        }
    }
}

/// Render world: bind groups of a view's page management.
#[derive(Component)]
pub struct VirtualShadowBindGroups {
    management: BindGroup,
    mark: BindGroup,
    clear: BindGroup,
}

fn prepare_virtual_shadow_bind_groups(
    mut commands: Commands,
    device: Res<RenderDevice>,
    pipelines: Option<Res<VirtualShadowPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    view_uniforms: Res<ViewUniforms>,
    views: Query<(Entity, &VirtualShadowMapState, &ViewPrepassTextures, &Msaa)>,
) {
    let (Some(pipelines), Some(view_binding)) = (pipelines, view_uniforms.uniforms.binding())
    else {
        return;
    };
    for (entity, state, prepass, msaa) in &views {
        let Some(depth) = prepass.depth_only_view() else {
            continue;
        };
        let gpu = &state.gpu;
        let Some(uniform) = gpu.uniform.binding() else {
            continue;
        };
        let management = device.create_bind_group(
            "virtual_shadow_management",
            &pipeline_cache.get_bind_group_layout(&pipelines.management_layout),
            &BindGroupEntries::sequential((
                uniform,
                gpu.page_table.as_entire_binding(),
                gpu.page_owner.as_entire_binding(),
                gpu.physical_pages.as_entire_binding(),
                gpu.alloc.as_entire_binding(),
                gpu.new_requests.as_entire_binding(),
                gpu.available.as_entire_binding(),
                gpu.render_list.as_entire_binding(),
                gpu.invalidations.as_entire_binding(),
                gpu.render_mask.as_entire_binding(),
            )),
        );
        let mark = device.create_bind_group(
            "virtual_shadow_mark",
            &pipeline_cache.get_bind_group_layout(if msaa.samples() > 1 {
                &pipelines.mark_layout_multisampled
            } else {
                &pipelines.mark_layout
            }),
            &BindGroupEntries::sequential((view_binding.clone(), depth)),
        );
        let clear = device.create_bind_group(
            "virtual_shadow_clear",
            &pipeline_cache.get_bind_group_layout(&pipelines.clear_layout),
            &BindGroupEntries::single(&gpu.pool_view),
        );
        commands.entity(entity).insert(VirtualShadowBindGroups {
            management,
            mark,
            clear,
        });
    }
}

/// The pixels the main pass renders of a view: with a resolution override the prepass textures are larger, and
/// a dispatch over them would start threads for pixels nobody drew.
fn main_pass_size(view: &ExtractedView, resolution: Option<&MainPassResolutionOverride>) -> UVec2 {
    resolution.map_or(view.viewport.zw(), |resolution| resolution.0)
}

/// Core3d: the page management passes of the camera's virtual shadow map.
pub fn virtual_shadow_page_management(
    view: ViewQuery<(
        &VirtualShadowMapState,
        &VirtualShadowBindGroups,
        &ViewUniformOffset,
        &ExtractedView,
        Option<&MainPassResolutionOverride>,
        &Msaa,
    )>,
    pipelines: Option<Res<VirtualShadowPipelines>>,
    pipeline_cache: Res<PipelineCache>,
    timers: Option<Res<VirtualShadowTimerState>>,
    mut ctx: RenderContext,
) {
    let Some(pipelines) = pipelines else {
        return;
    };
    let timers = timers.as_deref();
    let (state, bind_groups, view_offset, extracted_view, resolution_override, msaa) =
        view.into_inner();
    if let Some(timers) = timers
        && state.decisions.causes != 0
    {
        timers.mark_full_redraw();
    }
    let get = |id| pipeline_cache.get_compute_pipeline(id);
    let (
        Some(update_entries),
        Some(invalidate),
        Some(mark_depth),
        Some(collect_requests),
        Some(classify_pool),
        Some(prefix),
        Some(scatter_pool),
        Some(allocate),
        Some(prepare_clear),
        Some(clear_pages),
        Some(build_mask_blocks),
        Some(build_mask_mip),
    ) = (
        get(pipelines.update_entries),
        get(pipelines.invalidate),
        get(if msaa.samples() > 1 {
            pipelines.mark_depth_multisampled
        } else {
            pipelines.mark_depth
        }),
        get(pipelines.collect_requests),
        get(pipelines.classify_pool),
        get(pipelines.prefix),
        get(pipelines.scatter_pool),
        get(pipelines.allocate),
        get(pipelines.prepare_clear),
        get(pipelines.clear_pages),
        get(pipelines.build_mask_blocks),
        get(pipelines.build_mask_mip),
    )
    else {
        return;
    };
    let gpu = &state.gpu;
    let entry_groups = state.entry_count.div_ceil(64);
    let pool_groups = state.settings.pool_pages.min(65535).div_ceil(64);
    let mark_groups =
        main_pass_size(extracted_view, resolution_override).map(|side| side.div_ceil(MARK_TILE));

    let encoder = ctx.command_encoder();
    encoder.push_debug_group("virtual_shadow_page_management");
    encoder.clear_buffer(&gpu.alloc, 0, Some(ALLOC_CLEARED_SIZE));
    encoder.clear_buffer(&gpu.standard_stats, 0, None);
    // The page management's dispatches, in order: one compute pass; with GPU timers one pass per
    // label, so that their times show apart. The entry update (and invalidation, both a few
    // microseconds) share the depth marking's pass: a pass of their own would not wait for the
    // prepass's depth on Metal and would start the frame's total early.
    let mut steps: Vec<(&'static str, &ComputePipeline, [u32; 3])> = Vec::with_capacity(7);
    steps.push((MARK_DEPTH_LABEL, update_entries, [entry_groups, 1, 1]));
    if state.invalidation_count > 0 {
        steps.push((
            MARK_DEPTH_LABEL,
            invalidate,
            invalidation_groups(state.invalidation_count, state.settings.level_count),
        ));
    }
    steps.push((
        MARK_DEPTH_LABEL,
        mark_depth,
        [mark_groups.x, mark_groups.y, 1],
    ));
    steps.push((
        "virtual_shadow_collect_requests",
        collect_requests,
        [entry_groups, 1, 1],
    ));
    steps.push((
        "virtual_shadow_classify_pool",
        classify_pool,
        [pool_groups, 1, 1],
    ));
    steps.push(("virtual_shadow_prefix", prefix, [1, 1, 1]));
    steps.push((
        "virtual_shadow_scatter_pool",
        scatter_pool,
        [pool_groups, 1, 1],
    ));
    // Runs of steps with one label share a pass; without timers, all of them do.
    let runs: Vec<&[(&'static str, &ComputePipeline, [u32; 3])]> = if timers.is_some() {
        steps.chunk_by(|a, b| a.0 == b.0).collect()
    } else {
        vec![&steps[..]]
    };
    for run in runs {
        let label = if timers.is_some() {
            run[0].0
        } else {
            "virtual_shadow_page_management"
        };
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: timed_compute_pass(timers, label),
        });
        pass.set_bind_group(0, &bind_groups.management, &[]);
        pass.set_bind_group(1, &bind_groups.mark, &[view_offset.offset]);
        for (_, pipeline, groups) in run {
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(groups[0], groups[1], groups[2]);
        }
    }
    // The indirect arguments `prefix` wrote, into a buffer that no bind group writes.
    encoder.copy_buffer_to_buffer(&gpu.alloc, ALLOC_DISPATCH_OFFSET, &gpu.indirect, 0, 12);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("virtual_shadow_allocate"),
            timestamp_writes: timed_compute_pass(timers, "virtual_shadow_allocate"),
        });
        pass.set_bind_group(0, &bind_groups.management, &[]);
        pass.set_pipeline(allocate);
        pass.dispatch_workgroups_indirect(&gpu.indirect, 0);
        pass.set_pipeline(prepare_clear);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&gpu.alloc, CLEAR_DISPATCH_OFFSET, &gpu.indirect, 16, 12);
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("virtual_shadow_clear_pages"),
            timestamp_writes: timed_compute_pass(timers, "virtual_shadow_clear_pages"),
        });
        pass.set_bind_group(0, &bind_groups.management, &[]);
        pass.set_bind_group(1, &bind_groups.clear, &[]);
        pass.set_pipeline(clear_pages);
        pass.dispatch_workgroups_indirect(&gpu.indirect, 16);
    }
    {
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("virtual_shadow_render_mask"),
            timestamp_writes: timed_compute_pass(timers, "virtual_shadow_render_mask"),
        });
        pass.set_bind_group(0, &bind_groups.management, &[]);
        let n = state.settings.pages_per_side();
        let blocks = n.div_ceil(MASK_BLOCK);
        pass.set_pipeline(build_mask_blocks);
        pass.dispatch_workgroups(blocks, blocks, state.settings.level_count);
        pass.set_pipeline(build_mask_mip);
        for mip in MASK_BLOCK.trailing_zeros() + 1..=n.trailing_zeros() {
            let cells = (n >> mip) * (n >> mip) * state.settings.level_count;
            pass.set_immediates(0, &mip.to_le_bytes());
            pass.dispatch_workgroups(cells.div_ceil(64), 1, 1);
        }
    }
    encoder.pop_debug_group();
}

/// After the frame's passes: copies the allocation state to the readback buffer, unless it is busy.
fn copy_virtual_shadow_stats(
    mut views: Query<&mut VirtualShadowMapState>,
    render_device: Res<RenderDevice>,
    mut pending: ResMut<PendingCommandBuffers>,
) {
    for mut state in &mut views {
        let state = &mut *state;
        let gpu = &state.gpu;
        if gpu
            .stats_state
            .compare_exchange(
                STATS_IDLE,
                STATS_COPIED,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            continue;
        }
        let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("virtual_shadow_stats_copy"),
        });
        encoder.copy_buffer_to_buffer(&gpu.alloc, 0, &gpu.stats_readback, 0, ALLOC_STATE_SIZE);
        encoder.copy_buffer_to_buffer(
            &gpu.raster_stats,
            0,
            &gpu.stats_readback,
            ALLOC_STATE_SIZE,
            RASTER_STATS_SIZE,
        );
        encoder.copy_buffer_to_buffer(
            &gpu.standard_stats,
            0,
            &gpu.stats_readback,
            ALLOC_STATE_SIZE + RASTER_STATS_SIZE,
            STANDARD_STATS_SIZE,
        );
        pending.push_encoder(encoder, "virtual_shadow_stats_copy");
        gpu.stats_taken.store(true, Ordering::Relaxed);
        state.copied_decisions = state.decisions;
    }
}

/// After submission: maps the copied statistics.
fn map_virtual_shadow_stats(views: Query<&VirtualShadowMapState>) {
    for state in &views {
        let gpu = &state.gpu;
        if gpu
            .stats_state
            .compare_exchange(
                STATS_COPIED,
                STATS_MAPPING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            continue;
        }
        let flag = gpu.stats_state.clone();
        gpu.stats_readback
            .slice(..)
            .map_async(MapMode::Read, move |result| {
                flag.store(
                    if result.is_ok() {
                        STATS_MAPPED
                    } else {
                        STATS_IDLE
                    },
                    Ordering::Release,
                );
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_light::cascade::Cascade;
    use bevy_math::UVec4;
    use bevy_render::view::RetainedViewEntity;
    use encase::ShaderType as _;

    /// A frame between two readbacks must not get lost: the numbers are those of the window since the
    /// last one, not of the latest frame.
    #[test]
    fn meshlet_numbers_cover_every_frame_since_the_last_readback() {
        let mut state = [0_u32; 26];
        state[2] = 10; // the latest frame: little to do, nothing dropped
        state[22] = 7;
        state[23] = 2.0_f32.to_bits();
        state[24] = 5; // dropped since the last readback
        state[25] = 900; // most slots needed by one frame since the last readback
        assert_eq!(meshlet_numbers(&state), (900, 5, 2.0));
    }

    #[test]
    fn the_screen_passes_cover_the_pixels_the_main_pass_renders() {
        let view = ExtractedView {
            retained_view_entity: RetainedViewEntity::new(Entity::PLACEHOLDER.into(), None, 0),
            viewport: UVec4::new(8, 16, 3024, 1800),
            world_from_view: Default::default(),
            clip_from_view: Mat4::IDENTITY,
            clip_from_world: None,
            target_format: TextureFormat::Rgba16Float,
            color_grading: Default::default(),
            invert_culling: false,
        };
        assert_eq!(main_pass_size(&view, None), UVec2::new(3024, 1800));
        let resolution = MainPassResolutionOverride(UVec2::new(2016, 1200));
        assert_eq!(
            main_pass_size(&view, Some(&resolution)),
            UVec2::new(2016, 1200)
        );
    }

    #[test]
    fn the_invalidation_covers_any_number_of_rectangles_within_the_workgroup_limit() {
        for count in [1, 4096, 4097, 32768, 32769, 65535, 65536, 1_000_000] {
            let [x, y, z] = invalidation_groups(count, 13);
            assert!(x <= 65535 && z <= 65535);
            assert_eq!(y, 13);
            // `management.wesl`: the rectangle of a workgroup.
            let last = (z - 1) * INVALIDATIONS_PER_ROW + x - 1;
            assert!(last + 1 >= count);
            assert!((z - 1) * INVALIDATIONS_PER_ROW < count, "no empty row");
        }
        let shader = include_str!("management.wesl");
        assert!(shader.contains(&format!(
            "const INVALIDATIONS_PER_ROW = {INVALIDATIONS_PER_ROW}u;"
        )));
    }

    #[test]
    fn the_light_space_of_a_map_looks_along_its_rotation() {
        let rotation = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.8, -0.7, 0.0);
        let (light_from_world, direction_to_light) = map_light_space(rotation);
        // Towards the light is +z of light space, and world to light undoes the rotation.
        let up = light_from_world.transform_vector3(direction_to_light);
        assert!(up.abs_diff_eq(Vec3::Z, 1e-6), "{up}");
        let back = light_from_world.transform_vector3(rotation * Vec3::new(1.0, 2.0, 3.0));
        assert!(back.abs_diff_eq(Vec3::new(1.0, 2.0, 3.0), 1e-5), "{back}");
        // The sun of this rotation stands 0.7 rad above the horizon.
        assert!((direction_to_light.y - ops::sin(0.7)).abs() < 1e-6);
    }

    #[test]
    fn a_frame_counts_once_for_each_of_its_causes() {
        use VirtualShadowRedrawCause::{LightTurned, NewMap};
        let quiet = FrameDecisions::default().next(0, 5, 2);
        assert_eq!(quiet.full_redraws, [0; VirtualShadowRedrawCause::COUNT]);
        assert_eq!((quiet.changed_boxes, quiet.waiting_casters), (5, 2));
        let both = quiet.next(LightTurned.bit() | NewMap.bit(), 0, 0);
        let after = both.next(LightTurned.bit(), 0, 0).next(0, 0, 0);
        assert_eq!(after.causes, 0);
        assert_eq!(after.full_redraws[LightTurned as usize], 2);
        assert_eq!(after.full_redraws[NewMap as usize], 1);
        assert_eq!(after.full_redraws.iter().sum::<u32>(), 3);
        for (index, cause) in VirtualShadowRedrawCause::ALL.into_iter().enumerate() {
            assert_eq!(cause as usize, index);
        }
    }

    #[test]
    fn alloc_state_offsets_match_the_shader() {
        // u32 fields: new_request_count .. coarse_redrawn (32 words).
        assert_eq!(ALLOC_STATE_SIZE, 32 * 4);
        assert_eq!(ALLOC_DISPATCH_OFFSET, 19 * 4);
        assert_eq!(CLEAR_DISPATCH_OFFSET, 22 * 4);
    }

    // `types.wesl`'s page-table flags.
    const MAPPED: u32 = 0x8000_0000;
    const DIRTY: u32 = 0x4000_0000;
    const RENDER: u32 = 0x2000_0000;
    const REQUESTED: u32 = 0x1000_0000;
    const STATIC_RENDER: u32 = 0x0800_0000;
    const DYNAMIC: u32 = 0x0400_0000;
    const DYNAMIC_NEXT: u32 = 0x0200_0000;
    const STATIC_VALID: u32 = 0x0100_0000;
    const COARSE: u32 = 0x0001_0000;
    const STALE: u32 = 0x0002_0000;

    /// `types.wesl`'s `roll_entry_flags`.
    fn roll(entry: u32) -> u32 {
        let cleared = entry & !(RENDER | REQUESTED | STATIC_RENDER | DYNAMIC | DYNAMIC_NEXT);
        cleared
            | if entry & DYNAMIC_NEXT != 0 {
                DYNAMIC
            } else {
                0
            }
    }

    /// `management.wesl`'s `update_entries` in a frame that redraws the coarse pages.
    fn queue_redraw(entry: u32) -> u32 {
        if entry & COARSE == 0 {
            return entry;
        }
        (entry & !COARSE) | STALE
    }

    /// `management.wesl`'s `collect_requests` for a mapped page, with the frame's budget of stale
    /// pages.
    fn collect(entry: u32, separation: bool) -> u32 {
        collect_stale(entry, separation, &mut 1)
    }

    fn collect_stale(mut entry: u32, separation: bool, budget: &mut u32) -> u32 {
        if entry & REQUESTED == 0 {
            if entry & DYNAMIC != 0 {
                entry |= DIRTY;
            }
            return entry;
        }
        let dynamic = entry & DYNAMIC != 0 && separation;
        let mut full = entry & DIRTY != 0 || (dynamic && entry & STATIC_VALID == 0);
        if !full && entry & STALE != 0 && *budget > 0 {
            *budget -= 1;
            full = true;
        }
        if full {
            (entry & !(DIRTY | STATIC_VALID | COARSE | STALE))
                | RENDER
                | STATIC_RENDER
                | if dynamic { STATIC_VALID } else { 0 }
        } else if dynamic {
            entry | RENDER
        } else {
            entry
        }
    }

    #[test]
    fn dynamic_marks_take_effect_the_next_frame_and_then_fade() {
        // Marked this frame (after the page management), dynamic next frame.
        let entry = roll(MAPPED | RENDER | REQUESTED | DYNAMIC_NEXT | 7);
        assert_eq!(entry, MAPPED | DYNAMIC | 7);
        // Not marked again: static the frame after.
        assert_eq!(roll(entry), MAPPED | 7);
        // The static layer and dirtiness outlive the frame.
        assert_eq!(
            roll(MAPPED | DIRTY | STATIC_VALID),
            MAPPED | DIRTY | STATIC_VALID
        );
    }

    #[test]
    fn a_dynamic_page_renders_its_dynamic_casters_over_its_static_layer() {
        let requested = MAPPED | REQUESTED;
        // First time under a dynamic caster: the static casters render too, into the static layer.
        let first = collect(requested | DYNAMIC, true);
        assert_eq!(
            first & (RENDER | STATIC_RENDER | STATIC_VALID),
            RENDER | STATIC_RENDER | STATIC_VALID
        );
        // Then only the dynamic casters, every frame.
        let next = collect(roll(first | DYNAMIC_NEXT) | REQUESTED, true);
        assert_eq!(
            next & (RENDER | STATIC_RENDER | STATIC_VALID),
            RENDER | STATIC_VALID
        );
        // A static caster changed: everything renders, the static layer stays.
        let dirty = collect(next | DIRTY, true);
        assert_eq!(
            dirty & (RENDER | STATIC_RENDER | STATIC_VALID | DIRTY),
            RENDER | STATIC_RENDER | STATIC_VALID
        );
        // A page without dynamic casters keeps no static layer, and is cached.
        assert_eq!(
            collect(requested | STATIC_VALID | DIRTY, true) & STATIC_VALID,
            0
        );
        assert_eq!(collect(requested, true) & RENDER, 0);
        // Without static separation, dynamic marks change nothing.
        assert_eq!(collect(requested | DYNAMIC, false) & RENDER, 0);
    }

    #[test]
    fn a_dynamic_caster_that_moves_onto_a_cached_page_shows_in_the_same_frame() {
        // `invalidate` marks the page after `update_entries`. Nothing dynamic was over it: it renders its
        // static casters once more, into the static layer.
        let entered = collect(roll(MAPPED) | DYNAMIC | REQUESTED, true);
        assert_ne!(entered & STATIC_RENDER, 0);
        // From then on, and on a page that has its static layer, only the dynamic casters.
        for page in [roll(entered | DYNAMIC_NEXT), roll(MAPPED | STATIC_VALID)] {
            let next = collect(page | DYNAMIC | REQUESTED, true);
            assert_eq!(next & (RENDER | STATIC_RENDER), RENDER);
        }
    }

    #[test]
    fn a_dynamic_page_left_alone_renders_in_full_when_needed_again() {
        // Not requested while a dynamic caster may move on.
        let entry = collect(MAPPED | DYNAMIC | STATIC_VALID, true);
        assert_ne!(entry & DIRTY, 0);
        let later = collect(roll(entry) | REQUESTED, true);
        assert_ne!(later & STATIC_RENDER, 0);
    }

    #[test]
    fn a_coarse_page_is_drawn_again_when_its_batch_comes() {
        let coarse = MAPPED | COARSE | 7;
        // Cached until the batch, over frames without and with a request.
        let cached = collect(roll(coarse) | REQUESTED, true);
        assert_eq!(cached & (RENDER | COARSE), COARSE);
        assert_eq!(roll(collect(roll(cached), true)), coarse);
        // The batch: stale until it is requested, then drawn in full, without the marks.
        let stale = queue_redraw(roll(cached));
        assert_eq!(stale & (COARSE | STALE), STALE);
        assert_eq!(roll(collect(stale, true)), stale);
        let drawn = collect(stale | REQUESTED, true);
        assert_eq!(
            drawn & (RENDER | STATIC_RENDER | COARSE | STALE),
            RENDER | STATIC_RENDER
        );
        assert_eq!(drawn & 0xFFFF, 7, "the physical page is kept");
        // A page that never was coarse is left alone by a batch.
        assert_eq!(queue_redraw(MAPPED | 7), MAPPED | 7);
    }

    #[test]
    fn stale_pages_beyond_the_budget_wait_for_later_frames() {
        let stale = MAPPED | REQUESTED | STALE;
        let mut budget = 2;
        let frame = [(); 3].map(|()| collect_stale(stale, true, &mut budget) & RENDER != 0);
        assert_eq!(frame, [true, true, false]);
        assert_eq!(collect_stale(stale, true, &mut budget), stale);
        // A page that renders anyway takes nothing from the budget.
        let mut budget = 1;
        let dirty = collect_stale(stale | DIRTY, true, &mut budget);
        assert_eq!((dirty & (STALE | DIRTY), budget), (0, 1));
        // Its dynamic casters alone keep the coarse static layer, and the mark with it.
        let mut budget = 0;
        let moving = collect_stale(stale | DYNAMIC | STATIC_VALID, true, &mut budget);
        assert_eq!(moving & (RENDER | STATIC_RENDER | STALE), RENDER | STALE);
        // Without a static layer to draw them over it renders in full at once: a mark holds no
        // moving caster's shadow back.
        let entering = collect_stale(stale | DYNAMIC, true, &mut budget);
        assert_eq!(
            entering & (RENDER | STATIC_RENDER | STALE),
            RENDER | STATIC_RENDER
        );
    }

    #[test]
    fn a_stale_page_nobody_requests_is_drawn_when_it_is_requested_again() {
        let stale = queue_redraw(MAPPED | COARSE | 7);
        let mut budget = 1;
        let mut entry = stale;
        for _ in 0..100 {
            entry = roll(collect_stale(entry, true, &mut budget));
        }
        assert_eq!((entry, budget), (stale, 1), "kept, and nothing taken");
        let drawn = collect_stale(entry | REQUESTED, true, &mut budget);
        assert_eq!(
            drawn & (RENDER | STATIC_RENDER | COARSE | STALE),
            RENDER | STATIC_RENDER
        );
        assert_eq!(budget, 0);
    }

    #[test]
    fn a_page_that_turns_stale_while_everything_renders_again_is_drawn_once() {
        // `update_entries` sets both in one frame: a batch of landed pages while the sun has turned.
        let entry = queue_redraw(MAPPED | COARSE | 7) | DIRTY;
        let mut budget = 1;
        let drawn = collect_stale(entry | REQUESTED, true, &mut budget);
        assert_eq!(
            drawn & (RENDER | STATIC_RENDER | DIRTY | COARSE | STALE),
            RENDER | STATIC_RENDER
        );
        assert_eq!(budget, 1, "the full redraw takes nothing from the budget");
        // Cached from the next frame on.
        let next = collect_stale(roll(drawn) | REQUESTED, true, &mut budget);
        assert_eq!(next & RENDER, 0);
    }

    /// The page-table bits of `types.wesl`: the ones mirrored here, and none over another or over the
    /// physical page.
    #[test]
    fn the_page_table_flags_do_not_overlap() {
        let types = include_str!("types.wesl");
        let value = |name: &str| {
            let line = types
                .lines()
                .find(|line| line.starts_with(&alloc::format!("const {name}: u32 = 0x")))
                .unwrap_or_else(|| panic!("no {name} in types.wesl"));
            let hex = line.split("0x").nth(1).unwrap().trim_end_matches("u;");
            u32::from_str_radix(hex, 16).unwrap()
        };
        let flags = [
            ("ENTRY_MAPPED", MAPPED),
            ("ENTRY_DIRTY", DIRTY),
            ("ENTRY_RENDER", RENDER),
            ("ENTRY_REQUESTED", REQUESTED),
            ("ENTRY_STATIC_RENDER", STATIC_RENDER),
            ("ENTRY_DYNAMIC", DYNAMIC),
            ("ENTRY_DYNAMIC_NEXT", DYNAMIC_NEXT),
            ("ENTRY_STATIC_VALID", STATIC_VALID),
            ("ENTRY_COARSE", COARSE),
            ("ENTRY_STALE", STALE),
        ];
        let mut taken = value("ENTRY_PHYS_MASK");
        for (name, mirrored) in flags {
            assert_eq!(value(name), mirrored, "{name}");
            assert_eq!(mirrored.count_ones(), 1, "{name}");
            assert_eq!(taken & mirrored, 0, "{name}");
            taken |= mirrored;
        }
    }

    #[test]
    fn the_uniform_has_a_fixed_size() {
        // 16 levels of 96 bytes after a 160-byte header.
        assert_eq!(GpuVirtualShadowLevel::min_size().get(), 96);
        assert_eq!(VirtualShadowUniform::min_size().get() % 16, 0);
    }

    #[test]
    fn a_camera_reads_no_map_before_the_light_has_cascades_for_it() {
        let camera = Entity::from_raw_u32(1).unwrap();
        let light = DirectionalLight {
            shadow_maps_enabled: true,
            ..Default::default()
        };
        let layers = RenderLayers::default();
        let mut cascades = Cascades::default();
        assert!(!shadows_camera(&light, &cascades, None, camera, &layers));

        cascades.cascades.insert(camera, vec![Cascade::default()]);
        assert!(shadows_camera(&light, &cascades, None, camera, &layers));
    }
}
