//! Virtual shadow maps for directional lights, the Unreal Engine 5 way.
//!
//! A [`DirectionalLight`](crate::DirectionalLight) with [`VirtualShadowMap`] casts its shadows from one
//! huge, sparsely allocated shadow map instead of [`Cascades`](crate::Cascades). The map is a *clipmap*:
//! levels of [`VirtualShadowMap::virtual_size`] texels per side, each twice the extent of the one
//! before, all centred on the camera. Each level is cut into pages of [`VSM_PAGE_SIZE`] texels. Only the
//! pages that visible pixels need get physical memory, and a page keeps its depth from frame to frame
//! until something in it changes.
//!
//! This module holds the CPU side that does not need a GPU: where each level lies around the camera,
//! how world positions map to pages and texels, and which pages a changed shadow caster touches. The
//! renderer (`bevy_pbr::virtual_shadows`) marks, allocates, renders and samples the pages.
//!
//! # Layout
//!
//! - Light space is the light's rotation only (as for cascades): the light looks along its local -z.
//! - Level `l` (an absolute level, `first_level + index`) covers a square of half-size `2^l` world units
//!   around the camera, so a texel is `2^(l+1) / virtual_size` wide.
//! - Pages form a grid fixed in light space per level ("world pages", integer coordinates). A level's
//!   region is the `pages_per_side`² world pages around the page holding the camera, so a camera that
//!   moves less than a page keeps every page, and the texels never move relative to the world (no
//!   swimming).
//! - The page table of a level is *toroidal*: world page `(x, y)` lives in slot
//!   `(x mod pages_per_side, y mod pages_per_side)`, and the slot remembers which world page owns it. A
//!   level that scrolls by one page reuses every slot except one row, with no remapping.
//! - Depth is linear along the light, per level: `0.5` at the level's depth anchor, larger nearer the
//!   light (as Bevy's reverse-z), over `±depth_half_range`. The anchor snaps to a coarse grid along the
//!   light and stays while the camera is near it, so cached depth stays valid.
//!
//! # Static and dynamic casters
//!
//! With [`VirtualShadowMap::static_separation`], a page caches its static casters and re-renders only
//! its dynamic ones each frame. Skinned and morphed meshes are dynamic, as are entities with
//! [`DynamicShadowCaster`]. Shader-animated casters (wind) carry an [`AnimatedShadowCaster`]:
//! [`classify_animated_shadow_casters`] gives them [`DynamicShadowCaster`] near a camera and takes it
//! away beyond [`VirtualShadowMap::animated_caster_distance`], where they cast their rest pose from
//! the static layer. A rigid caster that moves on and on (a tool in a hand, a swinging sign) becomes dynamic
//! too, until it rests ([`classify_moving_shadow_casters`]). A static caster that changes invalidates its
//! pages through [`ShadowCasterChanges`](crate::ShadowCasterChanges), on every level: the pages of the
//! coarse ones hold the whole scene.

use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_math::{ops, IVec2, Mat4, Quat, UVec2, Vec2, Vec3, Vec3A, Vec4};
use bevy_reflect::prelude::*;

use bevy_camera::{primitives::Aabb, Camera};
use bevy_mesh::{morph::MeshMorphWeights, skinning::SkinnedMesh};
use bevy_time::Time;
use bevy_transform::components::GlobalTransform;

use crate::{cascade::Cascade, DirectionalLight, NotShadowCaster, ShadowCasterChanges, WorldBox};

/// Texels per side of a virtual shadow map page (Unreal's page size).
pub const VSM_PAGE_SIZE: u32 = 128;

/// Most clipmap levels a [`VirtualShadowMap`] may have.
pub const VSM_MAX_LEVELS: u32 = 16;

/// Casts a [`DirectionalLight`](crate::DirectionalLight)'s shadows from a virtual shadow map instead of
/// cascades. See the [module docs](self).
///
/// The light still needs `shadow_maps_enabled`. Its [`CascadeShadowConfig`](crate::CascadeShadowConfig)
/// is ignored while this component is present, and the renderer falls back to cascades on devices
/// without 32-bit texture atomics.
#[derive(Component, Clone, Debug, PartialEq, Reflect)]
#[reflect(Component, Default, Debug, Clone, PartialEq)]
pub struct VirtualShadowMap {
    /// The finest clipmap level: its half-size is `2^first_level` world units.
    pub first_level: i32,
    /// Number of clipmap levels (at most [`VSM_MAX_LEVELS`]). Receivers farther than
    /// `2^(first_level + level_count - 1)` from the camera get no shadow.
    pub level_count: u32,
    /// Texels per side of each level, a power of two and a multiple of [`VSM_PAGE_SIZE`]. Unreal uses
    /// 16384.
    pub virtual_size: u32,
    /// Physical pages in the pool shared by all levels. Each takes `VSM_PAGE_SIZE`² × 4 bytes (64 KiB),
    /// twice that with [`Self::static_separation`].
    pub pool_pages: u32,
    /// Added to the level a pixel picks. At `0.0` a shadow texel is about as wide as the pixel that
    /// reads it (Unreal's aim); `1.0` halves the resolution everywhere (and quarters the pages),
    /// `-1.0` doubles it.
    pub resolution_lod_bias: f32,
    /// Keep static casters' depth in its own layer, so that pages under dynamic casters (skinned,
    /// morphed, or with [`DynamicShadowCaster`]) re-render only those casters each frame (Unreal's
    /// static separation). Off: one layer, and shader-animated casters are not treated apart.
    pub static_separation: bool,
    /// With [`Self::static_separation`]: how far from the camera an [`AnimatedShadowCaster`] (wind,
    /// vertex animation) stays dynamic, in world units; farther ones cast their rest pose from the
    /// static layer. An [`AnimatedShadowCaster::distance`] overrides it per caster.
    ///
    /// The default, 40 m, is where a few centimetres of sway become sub-pixel (a pixel of a 1440p
    /// view with a 60 degree field of view is about 3 cm wide at 40 m), and it keeps the pages
    /// re-rendered every frame to the finer clipmap levels.
    pub animated_caster_distance: f32,
    /// The coarsest levels whose pages near the camera are always allocated, for receivers that write
    /// no depth (transparent surfaces, volumetric fog). `0` allocates only what the depth buffer asks
    /// for; such receivers then read the nearest coarser mapped page, or no shadow.
    pub coarse_levels: u32,
    /// How far towards the light, beyond the receivers, shadow casters are kept in depth, in world
    /// units. Casters farther still clamp to the nearest depth and keep casting.
    pub caster_depth_margin: f32,
    /// How the shadow is filtered.
    pub filter: VirtualShadowFilter,
    /// The light source's angular diameter in radians, for [`VirtualShadowFilter::RayTraced`]
    /// penumbras (Unreal's "Source Angle"; the sun is about `0.0093`).
    pub source_angle: f32,
    /// How far towards the light [`VirtualShadowFilter::RayTraced`] rays look for occluders, in world
    /// units. A penumbra grows to at most `ray_length × source_angle` wide.
    pub ray_length: f32,
    /// Colours receivers by what the map holds, for debugging.
    pub debug_view: VirtualShadowDebugView,
}

/// What [`VirtualShadowMap::debug_view`] shows over the lit colour.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
#[reflect(Default, Debug, Clone, PartialEq)]
#[repr(u32)]
pub enum VirtualShadowDebugView {
    /// Nothing: the normal picture.
    #[default]
    Off = 0,
    /// One colour per clipmap level.
    Levels = 1,
    /// One colour per physical page.
    Pages = 2,
    /// Green where the page was cached, red where it was rendered this frame.
    Cached = 3,
    /// The depth test at the receiver's own texel: green lit, red shadowed, blue a texel no caster
    /// wrote.
    Depth = 4,
    /// Red where a dynamic caster overlapped the page last frame (rendered every frame while it is
    /// needed, see [`VirtualShadowMap::static_separation`]), green elsewhere.
    Dynamic = 5,
}

impl Default for VirtualShadowMap {
    /// Unreal's directional light defaults where they apply: 16k virtual texels, 128² pages, 2048
    /// physical pages, static separation, ray traced soft shadows.
    fn default() -> Self {
        Self {
            first_level: 0,
            level_count: 13,
            virtual_size: 16384,
            pool_pages: 2048,
            resolution_lod_bias: 0.0,
            static_separation: true,
            animated_caster_distance: 40.0,
            coarse_levels: 1,
            caster_depth_margin: 1000.0,
            filter: VirtualShadowFilter::default(),
            // Unreal's default source angle, 0.5357 degrees.
            source_angle: 0.00935,
            ray_length: 64.0,
            debug_view: VirtualShadowDebugView::Off,
        }
    }
}

/// How a [`VirtualShadowMap`] is filtered when sampled.
#[derive(Clone, Copy, Debug, PartialEq, Reflect)]
#[reflect(Default, Debug, Clone, PartialEq)]
pub enum VirtualShadowFilter {
    /// One bilinear 2×2 depth comparison: hard shadows.
    Hard,
    /// Stochastic percentage-closer soft shadows (Unreal's SPCSS, its directional method below
    /// High): a blocker search around the receiver, then `samples` depth comparisons over a
    /// penumbra as wide as the light's disk seen from the receiver over the blockers' distance.
    /// Softer the farther the occluder, much cheaper than [`Self::RayTraced`]; noisy per frame, a
    /// temporal anti-aliasing pass resolves it.
    Soft {
        /// Depth comparisons per pixel (the blocker search takes half as many).
        samples: u32,
    },
    /// Shadow map ray tracing (Unreal's SMRT): `rays` short rays from the receiver towards random
    /// points on the light's disk, `samples` steps each. Penumbras widen with the distance to the
    /// occluder. Noisy per frame; a temporal anti-aliasing pass resolves it.
    RayTraced {
        /// Rays per pixel.
        rays: u32,
        /// Steps per ray.
        samples: u32,
    },
}

impl Default for VirtualShadowFilter {
    fn default() -> Self {
        Self::RayTraced {
            rays: 8,
            samples: 8,
        }
    }
}

impl VirtualShadowMap {
    /// Pages per side of a level.
    pub fn pages_per_side(&self) -> u32 {
        (self.virtual_size / VSM_PAGE_SIZE).max(1)
    }

    /// The settings with every field brought into its valid range.
    pub fn sanitized(&self) -> Self {
        let virtual_size = self
            .virtual_size
            .clamp(VSM_PAGE_SIZE, 16384)
            .next_power_of_two()
            .min(16384);
        let level_count = self.level_count.clamp(1, VSM_MAX_LEVELS);
        Self {
            level_count,
            virtual_size,
            pool_pages: self.pool_pages.max(1),
            resolution_lod_bias: if self.resolution_lod_bias.is_finite() {
                self.resolution_lod_bias
            } else {
                0.0
            },
            coarse_levels: self.coarse_levels.min(level_count),
            animated_caster_distance: if self.animated_caster_distance.is_nan() {
                0.0
            } else {
                self.animated_caster_distance.max(0.0)
            },
            caster_depth_margin: self.caster_depth_margin.max(0.0),
            source_angle: if self.source_angle.is_finite() {
                self.source_angle.clamp(0.0, 0.2)
            } else {
                0.0
            },
            ray_length: if self.ray_length.is_finite() {
                self.ray_length.max(0.0)
            } else {
                0.0
            },
            ..self.clone()
        }
    }
}

/// The rotation a light's [`VirtualShadowMap`] is drawn and sampled with, in place of the light's own.
///
/// Every page of the map is cached for one rotation of the light, so a light that turns draws all of
/// them again. A host that turns its light smoothly holds this rotation still and moves it in steps:
/// the pages stay cached between two steps, while the light's shading follows its transform. Without
/// the component the map follows the light.
#[derive(Component, Clone, Copy, Debug, PartialEq, Reflect)]
#[reflect(Component, Debug, Clone, PartialEq)]
pub struct VirtualShadowRotation(pub Quat);

impl VirtualShadowRotation {
    /// The rotation the map of the light at `light` uses: the held one, else the light's own. A held
    /// rotation that is not of unit length is ignored.
    pub fn of(held: Option<&Self>, light: &GlobalTransform) -> Quat {
        held.map(|held| held.0)
            .filter(|rotation| rotation.is_normalized())
            .unwrap_or_else(|| light.rotation())
    }
}

/// One clipmap level placed around the camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClipmapLevel {
    /// The absolute level: the level's half-size is `2^level` world units.
    pub level: i32,
    /// Size of a texel in world units.
    pub texel_size: f32,
    /// Size of a page in world units.
    pub page_size: f32,
    /// The world page at the region's smallest corner (light-space x and y).
    pub origin_page: IVec2,
    /// Light-space z where depth is `0.5`.
    pub depth_anchor: f32,
    /// Light-space z distance from the anchor to depth `0` and `1`.
    pub depth_half_range: f32,
}

impl ClipmapLevel {
    /// The light-space x and y of the region's smallest corner.
    pub fn origin(&self) -> Vec2 {
        self.origin_page.as_vec2() * self.page_size
    }

    /// The world page holding light-space position `xy` (not limited to the region).
    pub fn world_page(&self, xy: Vec2) -> IVec2 {
        (xy / self.page_size).floor().as_ivec2()
    }

    /// Whether `page` lies in the level's region.
    pub fn contains_page(&self, page: IVec2, pages_per_side: u32) -> bool {
        let d = page - self.origin_page;
        d.x >= 0 && d.y >= 0 && (d.x as u32) < pages_per_side && (d.y as u32) < pages_per_side
    }

    /// The virtual texel coordinates (`0..virtual_size`, fractional) of light-space position `xy`.
    pub fn virtual_texel(&self, xy: Vec2) -> Vec2 {
        (xy - self.origin()) / self.texel_size
    }

    /// The stored depth of light-space z: `0.5` at the anchor, larger nearer the light, clamped to
    /// `0..=1`.
    pub fn depth(&self, light_z: f32) -> f32 {
        (0.5 + 0.5 * (light_z - self.depth_anchor) / self.depth_half_range).clamp(0.0, 1.0)
    }

    /// Maps light space to the level's clip space: x and y to `-1..1` over the region (texel row 0 at
    /// the top, as a render target's viewport), z to the stored depth (unclamped).
    pub fn clip_from_light(&self, virtual_size: u32) -> Mat4 {
        let extent = virtual_size as f32 * self.texel_size;
        let origin = self.origin();
        // ndc.x = 2 (x - origin.x) / extent - 1, ndc.y = 1 - 2 (y - origin.y) / extent,
        // depth = 0.5 + 0.5 (z - anchor) / half_range.
        let sx = 2.0 / extent;
        let sz = 0.5 / self.depth_half_range;
        Mat4::from_cols(
            Vec4::new(sx, 0.0, 0.0, 0.0),
            Vec4::new(0.0, -sx, 0.0, 0.0),
            Vec4::new(0.0, 0.0, sz, 0.0),
            Vec4::new(
                -sx * origin.x - 1.0,
                sx * origin.y + 1.0,
                0.5 - sz * self.depth_anchor,
                1.0,
            ),
        )
    }
}

/// The toroidal slot of world page `page` in a level's page table.
pub fn page_slot(page: IVec2, pages_per_side: u32) -> UVec2 {
    let n = pages_per_side as i32;
    UVec2::new(page.x.rem_euclid(n) as u32, page.y.rem_euclid(n) as u32)
}

/// The world page that a level region starting at `origin_page` keeps in toroidal slot `slot`.
///
/// A slot whose stored owner differs from this holds a page that scrolled out of the region.
pub fn region_page_in_slot(origin_page: IVec2, slot: UVec2, pages_per_side: u32) -> IVec2 {
    let n = pages_per_side as i32;
    let offset = (slot.as_ivec2() - origin_page).rem_euclid(IVec2::splat(n));
    origin_page + offset
}

/// A light's clipmap around one camera.
#[derive(Clone, Debug, PartialEq)]
pub struct VirtualShadowClipmap {
    /// World to light space (rotation only).
    pub light_from_world: Mat4,
    /// The camera position in light space.
    pub camera_light: Vec3,
    /// The levels, finest first.
    pub levels: Vec<ClipmapLevel>,
    /// Texels per side of a level.
    pub virtual_size: u32,
    /// Pages per side of a level.
    pub pages_per_side: u32,
    /// The settings' `first_level`.
    pub first_level: i32,
    /// The settings' `resolution_lod_bias`.
    pub resolution_lod_bias: f32,
    /// The world size of a screen pixel at unit distance from the camera (perspective cameras:
    /// `2 tan(fov_y / 2) / viewport_height`). `0.0` when unknown: levels then follow coverage only.
    pub pixel_footprint: f32,
}

impl VirtualShadowClipmap {
    /// Places the clipmap of a light with rotation-only `light_from_world` around a camera at world
    /// position `camera`. `previous` is last frame's clipmap of the same light and camera: its depth
    /// anchors are kept while the camera stays near them, so cached depth stays valid.
    pub fn new(
        settings: &VirtualShadowMap,
        light_from_world: Mat4,
        camera: Vec3,
        previous: Option<&VirtualShadowClipmap>,
    ) -> Self {
        let settings = settings.sanitized();
        let camera_light = light_from_world.transform_point3(camera);
        let pages_per_side = settings.pages_per_side();
        let half_pages = (pages_per_side / 2) as i32;
        let levels = (0..settings.level_count)
            .map(|index| {
                let level = settings.first_level + index as i32;
                let half_size = exp2i(level);
                let texel_size = 2.0 * half_size / settings.virtual_size as f32;
                let page_size = texel_size * VSM_PAGE_SIZE as f32;
                let camera_page = (camera_light.truncate() / page_size).floor().as_ivec2();
                let origin_page = camera_page - IVec2::splat(half_pages);
                // Receivers of this level lie within `half_size` of the camera; casters up to the
                // margin beyond them towards the light. The anchor moves in steps of `step`, only
                // when the camera is more than a step away from it.
                let step = depth_anchor_step(level, &settings);
                let depth_half_range = half_size + step + settings.caster_depth_margin;
                let kept = previous
                    .and_then(|p| p.levels.get(index as usize))
                    .filter(|p| {
                        p.level == level
                            && p.depth_half_range == depth_half_range
                            && (camera_light.z - p.depth_anchor).abs() <= step
                    })
                    .map(|p| p.depth_anchor);
                let depth_anchor = kept.unwrap_or_else(|| (camera_light.z / step).round() * step);
                ClipmapLevel {
                    level,
                    texel_size,
                    page_size,
                    origin_page,
                    depth_anchor,
                    depth_half_range,
                }
            })
            .collect();
        Self {
            light_from_world,
            camera_light,
            levels,
            virtual_size: settings.virtual_size,
            pages_per_side,
            first_level: settings.first_level,
            resolution_lod_bias: settings.resolution_lod_bias,
            pixel_footprint: 0.0,
        }
    }

    /// Sets [`Self::pixel_footprint`], so that levels follow the screen resolution.
    pub fn with_pixel_footprint(mut self, pixel_footprint: f32) -> Self {
        self.pixel_footprint = if pixel_footprint.is_finite() {
            pixel_footprint.max(0.0)
        } else {
            0.0
        };
        self
    }

    /// The level index (into [`Self::levels`]) a receiver at `distance` from the camera reads, before
    /// checking that it lies in the region. Two rules, the coarser wins:
    ///
    /// - resolution: the level whose texel is closest to the pixel's footprint at that distance, moved
    ///   by the resolution bias (with a known [`Self::pixel_footprint`]);
    /// - coverage: the finest level whose half-size, less the page the camera may be off-centre by,
    ///   reaches `distance`.
    ///
    /// `None` beyond the last level.
    pub fn level_for_distance(&self, distance: f32) -> Option<usize> {
        level_index(
            distance,
            self.first_level,
            self.resolution_lod_bias,
            self.pages_per_side,
            self.levels.len() as u32,
            self.pixel_footprint,
            self.virtual_size,
        )
    }

    /// The level index a receiver at world position `world` reads: [`Self::level_for_distance`], then
    /// coarser levels until one's region holds it.
    pub fn level_for_position(&self, world: Vec3) -> Option<usize> {
        let light = self.light_from_world.transform_point3(world);
        let distance = (light - self.camera_light).length();
        let first = self.level_for_distance(distance)?;
        (first..self.levels.len()).find(|&i| {
            let level = &self.levels[i];
            level.contains_page(level.world_page(light.truncate()), self.pages_per_side)
        })
    }

    /// The world pages of level `index` that a changed caster with world box `caster` touches,
    /// clamped to the region: `(min, max)` inclusive, or `None` when it misses the region.
    ///
    /// A caster shades the receivers below it along the light, so its pages are its light-space x and
    /// y extent, whatever its depth.
    pub fn caster_pages(&self, index: usize, caster: &WorldBox) -> Option<(IVec2, IVec2)> {
        let (min, max) = caster.light_bounds(&self.light_from_world);
        self.light_rect_pages(index, min.truncate(), max.truncate())
    }

    /// The world pages of level `index` under the light-space rectangle `min..=max`, clamped to the
    /// region; `None` when it misses the region.
    pub fn light_rect_pages(&self, index: usize, min: Vec2, max: Vec2) -> Option<(IVec2, IVec2)> {
        let level = self.levels.get(index)?;
        let region_min = level.origin_page;
        let region_max = region_min + IVec2::splat(self.pages_per_side as i32 - 1);
        let lo = level.world_page(min).max(region_min);
        let hi = level.world_page(max).min(region_max);
        (lo.x <= hi.x && lo.y <= hi.y).then_some((lo, hi))
    }

    /// The light-space x and y bounds of the camera frustum's part that can read level `index`: the
    /// frustum (given by its 8 world-space corners, near plane first, in matching order) cut at the
    /// level's reach from the camera, clamped to the region. Shadow casters for the level lie over
    /// this rectangle, towards the light.
    ///
    /// The cut is conservative: the frustum is cut by the plane at the reach's view depth (every point
    /// within reach has a smaller depth) and by the box around the sphere of that radius.
    pub fn receiver_rect(
        &self,
        index: usize,
        frustum_corners: &[Vec3A; 8],
    ) -> Option<(Vec2, Vec2)> {
        let level = self.levels.get(index)?;
        let reach = exp2i(level.level);
        let corners =
            frustum_corners.map(|c| self.light_from_world.transform_point3(Vec3::from(c)));
        let eye = self.camera_light;
        let near_center = (corners[0] + corners[1] + corners[2] + corners[3]) * 0.25;
        let far_center = (corners[4] + corners[5] + corners[6] + corners[7]) * 0.25;
        let forward = (far_center - near_center).normalize_or_zero();
        let depth = |p: Vec3| (p - eye).dot(forward);
        let mut min = Vec2::splat(f32::MAX);
        let mut max = Vec2::splat(f32::MIN);
        for i in 0..4 {
            let (near, far) = (corners[i], corners[i + 4]);
            let (dn, df) = (depth(near), depth(far));
            let t = if df > dn {
                ((reach - dn) / (df - dn)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            for p in [near, near.lerp(far, t)] {
                min = min.min(p.truncate());
                max = max.max(p.truncate());
            }
        }
        let sphere_min = eye.truncate() - Vec2::splat(reach);
        let sphere_max = eye.truncate() + Vec2::splat(reach);
        let region_min = level.origin();
        let region_max = region_min + Vec2::splat(self.virtual_size as f32 * level.texel_size);
        let min = min.max(sphere_min).max(region_min);
        let max = max.min(sphere_max).min(region_max);
        (min.x < max.x && min.y < max.y).then_some((min, max))
    }

    /// The world to clip matrix of level `index` (see [`ClipmapLevel::clip_from_light`]).
    pub fn clip_from_world(&self, index: usize) -> Mat4 {
        self.levels[index].clip_from_light(self.virtual_size) * self.light_from_world
    }

    /// The light-space x and y bounds of every page level `index` may render this frame, for the
    /// camera frustum `frustum_corners` (8 world-space corners, near plane first): the frustum's
    /// [receiver rectangle](Self::receiver_rect) widened by a page (pages requested over a page edge),
    /// and, for the `coarse_levels` coarsest levels, the square of pages kept around the camera
    /// ([`VSM_COARSE_RADIUS_PAGES`]). Clamped to the region; `None` when the level renders nothing.
    ///
    /// Shadow casters of the level lie over this rectangle: culling them to it is exact for every page
    /// that can be rendered, so the pages stay valid when they are cached.
    pub fn culling_rect(
        &self,
        index: usize,
        coarse_levels: u32,
        frustum_corners: &[Vec3A; 8],
    ) -> Option<(Vec2, Vec2)> {
        let level = self.levels.get(index)?;
        let page = Vec2::splat(level.page_size);
        let mut rect = self
            .receiver_rect(index, frustum_corners)
            .map(|(min, max)| (min - page, max + page));
        if index as u32 + coarse_levels >= self.levels.len() as u32 {
            let center = level.origin_page + IVec2::splat(self.pages_per_side as i32 / 2);
            let radius = VSM_COARSE_RADIUS_PAGES as i32;
            let min = (center - IVec2::splat(radius - 1)).as_vec2() * page;
            let max = (center + IVec2::splat(radius)).as_vec2() * page;
            rect = Some(match rect {
                Some((a, b)) => (a.min(min), b.max(max)),
                None => (min, max),
            });
        }
        let region_min = level.origin();
        let region_max = region_min + Vec2::splat(self.virtual_size as f32 * level.texel_size);
        let (min, max) = rect?;
        let (min, max) = (min.max(region_min), max.min(region_max));
        (min.x < max.x && min.y < max.y).then_some((min, max))
    }
}

/// Half-size, in pages, of the square around the camera whose pages the coarse levels keep (see
/// [`VirtualShadowMap::coarse_levels`]); the same as `COARSE_RADIUS_PAGES` in `bevy_pbr`'s page
/// management.
pub const VSM_COARSE_RADIUS_PAGES: u32 = 8;

/// The light-space box of the shadow casters one clipmap level can need around a camera: its
/// [culling rectangle](VirtualShadowClipmap::culling_rect) across (`min..max`), and along the light
/// everything from `bottom` (the bottom of the level's depth range) up.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LevelCullingBox {
    /// The rectangle's light-space x and y minimum.
    pub min: Vec2,
    /// The rectangle's light-space x and y maximum.
    pub max: Vec2,
    /// The light-space z below which no caster of the level lies.
    pub bottom: f32,
}

/// The [`LevelCullingBox`] of every clipmap level around one camera (finest first; `None` for a
/// level that renders nothing). `world_from_view` and `projection` describe the camera.
pub fn level_culling_boxes(
    settings: &VirtualShadowMap,
    light_from_world: Mat4,
    world_from_view: Mat4,
    projection: &dyn bevy_camera::CameraProjection,
) -> Vec<Option<LevelCullingBox>> {
    let settings = settings.sanitized();
    let camera = world_from_view.w_axis.truncate();
    let clipmap = VirtualShadowClipmap::new(&settings, light_from_world, camera, None);
    let reach = clipmap
        .levels
        .last()
        .map_or(1.0, |level| exp2i(level.level));
    // From the eye (a conservative near plane) to the camera's far plane, within the last level's
    // reach.
    let far = projection.far().min(reach).max(1e-3);
    let corners = projection
        .get_frustum_corners(0.0, -far)
        .map(|corner| world_from_view.transform_point3a(corner));
    clipmap
        .levels
        .iter()
        .enumerate()
        .map(|(index, level)| {
            let (min, max) = clipmap.culling_rect(index, settings.coarse_levels, &corners)?;
            // The level's depth anchor stays within `step` of the camera; its range reaches
            // `depth_half_range` below the anchor.
            let step = depth_anchor_step(level.level, &settings);
            let bottom = clipmap.camera_light.z - step - level.depth_half_range;
            Some(LevelCullingBox { min, max, bottom })
        })
        .collect()
}

/// The CPU culling volume of a virtual shadow map around one camera, as a [`Cascade`]: the light-space
/// box that holds the [`LevelCullingBox`] of every level (in practice the coarsest level's, which
/// contains the finer ones), open towards the light. All levels draw from this one view; the GPU culls
/// each instance against each level's pages to render.
///
/// `world_from_view` and `projection` describe the camera. When no level renders anything, the volume
/// is one texel at the camera.
pub fn virtual_shadow_culling_cascade(
    settings: &VirtualShadowMap,
    light_from_world: Mat4,
    world_from_view: Mat4,
    projection: &dyn bevy_camera::CameraProjection,
) -> Cascade {
    let boxes = level_culling_boxes(settings, light_from_world, world_from_view, projection);
    let camera_light = light_from_world.transform_point3(world_from_view.w_axis.truncate());
    let union = boxes
        .iter()
        .flatten()
        .fold(None, |acc: Option<LevelCullingBox>, b| {
            Some(match acc {
                None => *b,
                Some(a) => LevelCullingBox {
                    min: a.min.min(b.min),
                    max: a.max.max(b.max),
                    bottom: a.bottom.min(b.bottom),
                },
            })
        });
    let LevelCullingBox { min, max, bottom } = union.unwrap_or(LevelCullingBox {
        min: camera_light.truncate(),
        max: camera_light.truncate() + Vec2::splat(1e-3),
        bottom: camera_light.z - 1e-3,
    });
    // Above the camera by the depth below it (casters higher up still shade the levels: the near
    // side is not culled, as for cascades).
    let top = camera_light.z + (camera_light.z - bottom).max(1e-3);
    let size = max - min;
    let r = (top - bottom).recip();
    // x and y to -1..1 over the rectangle, z to 0..1 from the bottom to the top (reverse z).
    let clip_from_light = Mat4::from_cols(
        Vec4::new(2.0 / size.x, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / size.y, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, 0.0),
        Vec4::new(
            -(min.x + max.x) / size.x,
            -(min.y + max.y) / size.y,
            -bottom * r,
            1.0,
        ),
    );
    Cascade {
        world_from_cascade: light_from_world.transpose(),
        clip_from_cascade: clip_from_light,
        clip_from_world: clip_from_light * light_from_world,
        texel_size: (size.x.max(size.y)) / settings.sanitized().virtual_size as f32,
        refresh: true,
    }
}

/// A shadow caster whose vertices a shader animates (wind, vertex animation): a dynamic caster for
/// virtual shadow maps near the camera, a static one with its rest pose farther away (see
/// [`classify_animated_shadow_casters`]). Its material's shadow vertex shader must leave the animation
/// out where `bevy_pbr`'s `virtual_shadows::raster::selected_is_dynamic()` is false.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Reflect)]
#[reflect(Component, Default, Debug, Clone, PartialEq)]
pub struct AnimatedShadowCaster {
    /// How far from the camera the caster stays dynamic, in world units; `None` takes
    /// [`VirtualShadowMap::animated_caster_distance`].
    pub distance: Option<f32>,
}

/// A dynamic shadow caster for virtual shadow maps with [`VirtualShadowMap::static_separation`]: the
/// pages under it re-render it every frame instead of caching it. Skinned and morphed meshes are
/// dynamic without it. [`classify_animated_shadow_casters`] adds and removes it on entities with an
/// [`AnimatedShadowCaster`], [`classify_moving_shadow_casters`] on rigid ones that move; where it is set by
/// hand it is left alone.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Eq, Reflect)]
#[reflect(Component, Default, Debug, Clone, PartialEq)]
pub struct DynamicShadowCaster;

/// Whether an animated caster at `distance` from the nearest camera is dynamic, given whether it was
/// (`was_dynamic`) and its distance limit: dynamic within `limit`, static beyond `limit` plus a margin
/// (5 %, at least 1 unit), so that a caster near the limit does not switch (and invalidate its pages)
/// every frame.
pub fn animated_caster_is_dynamic(was_dynamic: bool, distance: f32, limit: f32) -> bool {
    if was_dynamic {
        distance <= limit + (limit * 0.05).max(1.0)
    } else {
        distance < limit
    }
}

/// Gives [`AnimatedShadowCaster`]s near an active camera [`DynamicShadowCaster`] and takes it from those
/// beyond their distance ([`animated_caster_is_dynamic`]), while a directional light has a
/// [`VirtualShadowMap`] with static separation. Each switch pushes the caster's box to
/// [`ShadowCasterChanges`]: the static layer gains or loses the caster.
pub fn classify_animated_shadow_casters(
    mut commands: Commands,
    mut changes: ResMut<ShadowCasterChanges>,
    lights: Query<(&DirectionalLight, &VirtualShadowMap)>,
    cameras: Query<(&Camera, &GlobalTransform)>,
    casters: Query<(
        Entity,
        &AnimatedShadowCaster,
        &GlobalTransform,
        Option<&Aabb>,
        Has<DynamicShadowCaster>,
    )>,
) {
    let Some(settings) = lights
        .iter()
        .find(|(light, settings)| light.shadow_maps_enabled && settings.static_separation)
        .map(|(_, settings)| settings.sanitized())
    else {
        return;
    };
    let eyes: Vec<Vec3A> = cameras
        .iter()
        .filter(|(camera, _)| camera.is_active)
        .map(|(_, transform)| transform.translation_vec3a())
        .collect();
    if eyes.is_empty() {
        return;
    }
    for (entity, animated, transform, aabb, was_dynamic) in &casters {
        let position = aabb.map_or(transform.translation_vec3a(), |aabb| {
            transform.affine().transform_point3a(aabb.center)
        });
        let distance = eyes
            .iter()
            .map(|eye| eye.distance(position))
            .fold(f32::INFINITY, f32::min);
        let limit = animated
            .distance
            .filter(|d| !d.is_nan())
            .unwrap_or(settings.animated_caster_distance)
            .max(0.0);
        let dynamic = animated_caster_is_dynamic(was_dynamic, distance, limit);
        if dynamic == was_dynamic {
            continue;
        }
        if dynamic {
            commands.entity(entity).insert(DynamicShadowCaster);
        } else {
            commands.entity(entity).remove::<DynamicShadowCaster>();
        }
        if let Some(aabb) = aabb {
            changes.boxes.push(WorldBox::from_aabb(aabb, transform));
        }
    }
}

/// Frames in a row a rigid caster must move to become dynamic. One step (a door that snaps shut, a thing
/// set down) stays a change of a static caster.
const MOVING_AFTER: u32 = 2;
/// Time a moving caster must rest to become static again. Long enough that a swing's turning point or a
/// short stop does not invalidate its pages.
const RESTING_AFTER: core::time::Duration = core::time::Duration::from_millis(500);

/// A rigid shadow caster that [`classify_moving_shadow_casters`] made a [`DynamicShadowCaster`].
#[derive(Component, Clone, Copy, Debug)]
pub struct MovingShadowCaster {
    last: GlobalTransform,
    /// Time since it moved.
    rested: core::time::Duration,
}

/// Gives rigid casters that move in frame after frame [`DynamicShadowCaster`], and takes it away when they
/// rest, while a directional light has a [`VirtualShadowMap`] with static separation. Without it every
/// step would invalidate the pages under the caster, and all static casters in them would be drawn again:
/// on the coarsest levels the whole scene, for a tool in a hand.
///
/// Sees casters with an [`Aabb`]. Skinned, morphed and [`AnimatedShadowCaster`]s have their own rules, and a
/// [`DynamicShadowCaster`] set by hand stays.
pub fn classify_moving_shadow_casters(
    mut commands: Commands,
    mut changes: ResMut<ShadowCasterChanges>,
    time: Res<Time>,
    lights: Query<(&DirectionalLight, &VirtualShadowMap)>,
    // Of each caster that changed last frame its place and the moves in a row.
    mut steps: Local<EntityHashMap<(GlobalTransform, u32)>>,
    changed: Query<
        (Entity, &GlobalTransform),
        (
            Changed<GlobalTransform>,
            With<Aabb>,
            Without<SkinnedMesh>,
            Without<MeshMorphWeights>,
            Without<AnimatedShadowCaster>,
            Without<DynamicShadowCaster>,
            Without<NotShadowCaster>,
        ),
    >,
    mut moving: Query<(
        Entity,
        &GlobalTransform,
        Option<&Aabb>,
        &mut MovingShadowCaster,
    )>,
) {
    let separates = lights
        .iter()
        .any(|(light, settings)| light.shadow_maps_enabled && settings.static_separation);
    for (entity, transform, aabb, mut caster) in &mut moving {
        if *transform == caster.last {
            caster.rested = caster.rested.saturating_add(time.delta());
        } else {
            (caster.last, caster.rested) = (*transform, core::time::Duration::ZERO);
        }
        if separates && caster.rested < RESTING_AFTER {
            continue;
        }
        commands
            .entity(entity)
            .remove::<(MovingShadowCaster, DynamicShadowCaster)>();
        // The static layer gains it, in this frame already.
        if let Some(aabb) = aabb {
            changes.boxes.push(WorldBox::from_aabb(aabb, transform));
        }
    }
    if !separates {
        steps.clear();
        return;
    }
    let before = core::mem::take(&mut *steps);
    for (entity, transform) in &changed {
        // The first change may be a write of the same place: a move is two places.
        let moves = match before.get(&entity) {
            Some((last, moves)) if last != transform => moves + 1,
            _ => 0,
        };
        if moves < MOVING_AFTER {
            steps.insert(entity, (*transform, moves));
            continue;
        }
        // The step itself was a change of a static caster: `collect_shadow_caster_changes` has
        // reported it, and with it that the static layer loses the caster.
        commands.entity(entity).insert((
            DynamicShadowCaster,
            MovingShadowCaster {
                last: *transform,
                rested: core::time::Duration::ZERO,
            },
        ));
    }
}

/// The rule of [`VirtualShadowClipmap::level_for_distance`], as the shaders run it
/// (`level_for_distance` in `bevy_pbr`'s `virtual_shadows/types.wesl`).
pub fn level_index(
    distance: f32,
    first_level: i32,
    resolution_lod_bias: f32,
    pages_per_side: u32,
    level_count: u32,
    pixel_footprint: f32,
    virtual_size: u32,
) -> Option<usize> {
    let distance = distance.max(f32::MIN_POSITIVE);
    let reach = 1.0 - 1.0 / (pages_per_side as f32 * 0.5);
    let coverage = ops::log2(distance / reach).ceil();
    // A texel of level `l` is `2^(l + 1) / virtual_size` wide.
    let resolution = if pixel_footprint > 0.0 {
        (ops::log2(distance * pixel_footprint * virtual_size as f32 * 0.5) + resolution_lod_bias)
            .round()
    } else {
        coverage + resolution_lod_bias.round()
    };
    // Coverage decides whether a level reaches at all; resolution may ask for a coarser level than the
    // last, which then serves with finer texels than needed.
    let coverage = (coverage as i32 - first_level).max(0);
    let resolution = (resolution as i32 - first_level).clamp(0, level_count as i32 - 1);
    (coverage < level_count as i32).then_some(coverage.max(resolution) as usize)
}

/// `2^level` for a whole level, exact for the range used here.
fn exp2i(level: i32) -> f32 {
    ops::exp2(level as f32)
}

/// How far the camera may travel along the light before a level's depth anchor moves: the level's
/// half-size, and at least four caster depth margins (4 km at the default 1 km margin). The anchor
/// then stays for kilometres of travel, so a moving camera does not lose a level's cached pages to
/// its reset; the step adds twice its length to the depth range, which still resolves the texel of
/// every level that serves receivers past a metre (about 0.6 mm at the finest ones).
fn depth_anchor_step(level: i32, settings: &VirtualShadowMap) -> f32 {
    exp2i(level).max(settings.caster_depth_margin * 4.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_math::Quat;

    fn settings() -> VirtualShadowMap {
        VirtualShadowMap::default()
    }

    fn sun() -> Mat4 {
        // A sun 40 degrees up, from the south-west.
        let rotation = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.8, -0.7, 0.0);
        Mat4::from_quat(rotation).transpose()
    }

    #[test]
    fn levels_double_and_texels_follow_the_virtual_size() {
        let map = VirtualShadowClipmap::new(&settings(), sun(), Vec3::ZERO, None);
        assert_eq!(map.levels.len(), 13);
        assert_eq!(map.pages_per_side, 128);
        for (i, level) in map.levels.iter().enumerate() {
            assert_eq!(level.level, i as i32);
            let half = ops::exp2(i as f32);
            assert_eq!(level.texel_size, 2.0 * half / 16384.0);
            assert_eq!(level.page_size, level.texel_size * 128.0);
        }
    }

    #[test]
    fn a_camera_moving_less_than_a_page_keeps_every_page() {
        let s = settings();
        let light_from_world = sun();
        let world_from_light = light_from_world.inverse();
        let p0 = settings_page(0);
        let at = |x: f32| world_from_light.transform_point3(Vec3::new(x, 0.3 * p0, 5.0));
        let a = VirtualShadowClipmap::new(&s, light_from_world, at(0.3 * p0), None);
        // A quarter of a level-0 page along light x, staying inside page 0 of every level.
        let b = VirtualShadowClipmap::new(&s, light_from_world, at(0.55 * p0), Some(&a));
        for (la, lb) in a.levels.iter().zip(&b.levels) {
            assert_eq!(la.origin_page, lb.origin_page, "level {}", la.level);
            assert_eq!(la.depth_anchor, lb.depth_anchor);
        }
    }

    #[test]
    fn a_camera_moving_one_page_scrolls_the_region_by_one_page() {
        let s = settings();
        let light_from_world = Mat4::IDENTITY;
        let camera = Vec3::new(0.5, 0.5, 0.0) * settings_page(0);
        let a = VirtualShadowClipmap::new(&s, light_from_world, camera, None);
        let b = VirtualShadowClipmap::new(
            &s,
            light_from_world,
            camera + Vec3::X * settings_page(0),
            Some(&a),
        );
        assert_eq!(b.levels[0].origin_page - a.levels[0].origin_page, IVec2::X);
        // One column of slots changes owner; the others keep theirs.
        let n = a.pages_per_side;
        let mut changed = 0;
        for y in 0..n {
            for x in 0..n {
                let slot = UVec2::new(x, y);
                let owner_a = region_page_in_slot(a.levels[0].origin_page, slot, n);
                let owner_b = region_page_in_slot(b.levels[0].origin_page, slot, n);
                assert_eq!(page_slot(owner_a, n), slot);
                assert!(a.levels[0].contains_page(owner_a, n));
                if owner_a != owner_b {
                    changed += 1;
                }
            }
        }
        assert_eq!(changed, n);
    }

    fn settings_page(level: i32) -> f32 {
        2.0 * ops::exp2(level as f32) / 16384.0 * 128.0
    }

    #[test]
    fn slots_wrap_around_for_negative_pages() {
        assert_eq!(page_slot(IVec2::new(-1, -128), 128), UVec2::new(127, 0));
        assert_eq!(page_slot(IVec2::new(128, 255), 128), UVec2::new(0, 127));
        // Every region of 128 x 128 pages fills every slot exactly once.
        let origin = IVec2::new(-77, 1000);
        let mut seen = vec![false; 128 * 128];
        for y in 0..128 {
            for x in 0..128 {
                let s = page_slot(origin + IVec2::new(x, y), 128);
                let i = (s.y * 128 + s.x) as usize;
                assert!(!seen[i]);
                seen[i] = true;
            }
        }
    }

    #[test]
    fn a_receiver_reads_the_finest_level_that_reaches_it() {
        let map = VirtualShadowClipmap::new(&settings(), sun(), Vec3::ZERO, None);
        assert_eq!(map.level_for_distance(0.0), Some(0));
        assert_eq!(map.level_for_distance(0.5), Some(0));
        // Level 0 reaches 63/64 of a world unit: one unit needs level 1.
        assert_eq!(map.level_for_distance(1.0), Some(1));
        assert_eq!(map.level_for_distance(30.0), Some(5));
        assert_eq!(map.level_for_distance(4000.0), Some(12));
        assert_eq!(map.level_for_distance(4100.0), None);
        // Texels are at most about distance / 4096 wide.
        for d in [1.0_f32, 3.0, 17.0, 250.0, 3000.0] {
            let i = map.level_for_distance(d).unwrap();
            assert!(map.levels[i].texel_size <= d * 1.02 / 4096.0, "{d}");
        }
        // Every receiver within reach lies in its level's region.
        for p in [
            Vec3::new(0.9, 0.0, 0.0),
            Vec3::new(-20.0, 3.0, 11.0),
            Vec3::new(700.0, -40.0, -2000.0),
        ] {
            let i = map.level_for_position(p).unwrap();
            assert_eq!(Some(i), map.level_for_distance(p.length()), "{p}");
        }
    }

    #[test]
    fn with_a_pixel_footprint_a_texel_is_about_a_pixel() {
        // 1080 rows, 60 degrees vertical field of view.
        let footprint = 2.0 * ops::tan(30f32.to_radians()) / 1080.0;
        let map = VirtualShadowClipmap::new(&settings(), sun(), Vec3::ZERO, None)
            .with_pixel_footprint(footprint);
        for d in [2.0_f32, 7.0, 30.0, 300.0] {
            let i = map.level_for_distance(d).unwrap();
            let ratio = map.levels[i].texel_size / (d * footprint);
            assert!((0.7..=1.42).contains(&ratio), "{d}: {ratio}");
        }
        // Far receivers still need a level that reaches them.
        let i = map.level_for_distance(3000.0).unwrap();
        assert!(ops::exp2(map.levels[i].level as f32) >= 3000.0);
    }

    #[test]
    fn the_bias_moves_the_level() {
        let s = VirtualShadowMap {
            resolution_lod_bias: 1.0,
            ..settings()
        };
        let map = VirtualShadowClipmap::new(&s, sun(), Vec3::ZERO, None);
        assert_eq!(map.level_for_distance(30.0), Some(6));
    }

    #[test]
    fn depth_is_linear_larger_nearer_the_light_and_precise() {
        let map = VirtualShadowClipmap::new(&settings(), Mat4::IDENTITY, Vec3::ZERO, None);
        let level = &map.levels[0];
        assert_eq!(level.depth(level.depth_anchor), 0.5);
        assert!(level.depth(1.0) > level.depth(0.0));
        // Half a millimetre apart stays distinguishable in f32 at level 0.
        assert!(level.depth(0.0005) > level.depth(0.0));
        // Far-away casters clamp instead of disappearing.
        assert_eq!(level.depth(1.0e6), 1.0);
        assert_eq!(level.depth(-1.0e6), 0.0);
        // The coarsest level still resolves a centimetre.
        let coarse = map.levels.last().unwrap();
        assert!(coarse.depth(0.01) > coarse.depth(0.0));
    }

    #[test]
    fn the_depth_anchor_stays_while_the_camera_stays_near_it() {
        let s = settings();
        let a = VirtualShadowClipmap::new(&s, Mat4::IDENTITY, Vec3::ZERO, None);
        let b = VirtualShadowClipmap::new(&s, Mat4::IDENTITY, Vec3::new(0.0, 0.0, 200.0), Some(&a));
        assert_eq!(
            a.levels.iter().map(|l| l.depth_anchor).collect::<Vec<_>>(),
            b.levels.iter().map(|l| l.depth_anchor).collect::<Vec<_>>()
        );
        // Kilometres of travel along the light do not move any anchor yet.
        let far =
            VirtualShadowClipmap::new(&s, Mat4::IDENTITY, Vec3::new(0.0, 0.0, 3500.0), Some(&b));
        assert_eq!(
            b.levels.iter().map(|l| l.depth_anchor).collect::<Vec<_>>(),
            far.levels
                .iter()
                .map(|l| l.depth_anchor)
                .collect::<Vec<_>>()
        );
        // Past a step (4 km at the default margin), the levels move their anchor and invalidate.
        let c =
            VirtualShadowClipmap::new(&s, Mat4::IDENTITY, Vec3::new(0.0, 0.0, 4200.0), Some(&far));
        assert_ne!(c.levels[0].depth_anchor, far.levels[0].depth_anchor);
        // Every receiver and caster in reach stays inside the depth range.
        for level in &c.levels {
            let half = ops::exp2(level.level as f32);
            let z = c.camera_light.z;
            assert!(level.depth(z - half) > 0.0);
            assert!(level.depth(z + half + s.caster_depth_margin) < 1.0);
        }
    }

    #[test]
    fn the_depth_anchor_step_keeps_the_depth_resolution_below_the_near_texels() {
        let map = VirtualShadowClipmap::new(&settings(), Mat4::IDENTITY, Vec3::ZERO, None);
        // The levels that serve receivers from about a metre out: a depth step is below their texel.
        for level in &map.levels[3..] {
            let depth_step = level.depth_half_range * f32::EPSILON;
            assert!(
                depth_step < level.texel_size,
                "level {}: depth step {depth_step} m, texel {} m",
                level.level,
                level.texel_size
            );
        }
    }

    #[test]
    fn the_clip_matrix_maps_the_region_to_the_viewport() {
        let s = settings();
        let map = VirtualShadowClipmap::new(&s, sun(), Vec3::new(3.0, 1.0, -2.0), None);
        for index in [0, 4, 12] {
            let level = map.levels[index];
            let clip = map.clip_from_world(index);
            let world_from_light = map.light_from_world.inverse();
            // The region's corner with the smallest light x and y is the top left of the viewport.
            let corner =
                world_from_light.transform_point3(level.origin().extend(level.depth_anchor));
            let ndc = clip.project_point3(corner);
            assert!(
                (ndc - Vec3::new(-1.0, 1.0, 0.5)).abs().max_element() < 1e-3,
                "{ndc}"
            );
            // A point's virtual texel follows from its ndc (row 0 at the top).
            let p = Vec3::new(3.3, 0.7, -2.2);
            let ndc = clip.project_point3(p);
            let light = map.light_from_world.transform_point3(p);
            let texel = level.virtual_texel(light.truncate());
            let from_ndc = Vec2::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5) * s.virtual_size as f32;
            assert!(
                (texel - from_ndc).abs().max_element() < 0.05,
                "{texel} {from_ndc}"
            );
            assert!((ndc.z - level.depth(light.z)).abs() < 1e-5);
        }
    }

    #[test]
    fn a_changed_caster_touches_the_pages_under_it() {
        let map = VirtualShadowClipmap::new(&settings(), Mat4::IDENTITY, Vec3::ZERO, None);
        let caster = WorldBox {
            min: Vec3A::new(0.1, 0.1, -5.0),
            max: Vec3A::new(0.2, 0.15, 3.0),
        };
        let (lo, hi) = map.caster_pages(0, &caster).unwrap();
        let level = &map.levels[0];
        assert_eq!(lo, level.world_page(Vec2::new(0.1, 0.1)));
        assert_eq!(hi, level.world_page(Vec2::new(0.2, 0.15)));
        // Outside a fine level's region: no pages there, but the coarse levels have them.
        let far = WorldBox {
            min: Vec3A::new(100.0, 100.0, 0.0),
            max: Vec3A::new(101.0, 101.0, 1.0),
        };
        assert_eq!(map.caster_pages(0, &far), None);
        let (lo, hi) = map.caster_pages(8, &far).unwrap();
        assert_eq!(lo, hi);
    }

    /// A frustum looking along +x, 1 to 1000 units, 90 degrees wide.
    fn frustum_along_x() -> [Vec3A; 8] {
        [
            Vec3A::new(1.0, -0.5, -0.5),
            Vec3A::new(1.0, 0.5, -0.5),
            Vec3A::new(1.0, 0.5, 0.5),
            Vec3A::new(1.0, -0.5, 0.5),
            Vec3A::new(1000.0, -500.0, -500.0),
            Vec3A::new(1000.0, 500.0, -500.0),
            Vec3A::new(1000.0, 500.0, 500.0),
            Vec3A::new(1000.0, -500.0, 500.0),
        ]
    }

    #[test]
    fn the_culling_rect_is_the_receiver_rect_and_a_page_around_it() {
        let map = VirtualShadowClipmap::new(&settings(), Mat4::IDENTITY, Vec3::ZERO, None);
        let corners = frustum_along_x();
        let (min, max) = map.receiver_rect(4, &corners).unwrap();
        let page = Vec2::splat(map.levels[4].page_size);
        // Clamped to the region, which ends 16 units from the camera.
        let region_max = Vec2::splat(16.0);
        assert_eq!(
            map.culling_rect(4, 0, &corners),
            Some((min - page, (max + page).min(region_max)))
        );
    }

    #[test]
    fn coarse_levels_cull_to_the_square_of_pages_kept_around_the_camera() {
        let map = VirtualShadowClipmap::new(&settings(), Mat4::IDENTITY, Vec3::ZERO, None);
        let last = map.levels.len() - 1;
        let level = &map.levels[last];
        // A frustum that sees nothing of the level still keeps the coarse square.
        let far_away = frustum_along_x().map(|c| c + Vec3A::new(1e7, 0.0, 0.0));
        let (min, max) = map.culling_rect(last, 1, &far_away).unwrap();
        let center = (level.origin_page + IVec2::splat(map.pages_per_side as i32 / 2)).as_vec2();
        let radius = VSM_COARSE_RADIUS_PAGES as f32;
        assert_eq!(min, (center - (radius - 1.0)) * level.page_size);
        assert_eq!(max, (center + radius) * level.page_size);
        // Without coarse levels it renders nothing.
        assert_eq!(map.culling_rect(last, 0, &far_away), None);
    }

    #[test]
    fn a_held_rotation_replaces_the_lights_own() {
        let turned = Quat::from_euler(bevy_math::EulerRot::YXZ, 1.9, -0.4, 0.0);
        let held = Quat::from_euler(bevy_math::EulerRot::YXZ, 0.8, -0.7, 0.0);
        let light =
            GlobalTransform::from(bevy_transform::components::Transform::from_rotation(turned));
        assert_eq!(VirtualShadowRotation::of(None, &light), light.rotation());
        assert_eq!(
            VirtualShadowRotation::of(Some(&VirtualShadowRotation(held)), &light),
            held
        );
        // Not a rotation: the map follows the light.
        for broken in [
            Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
            Quat::from_xyzw(0.0, 3.0, 0.0, 0.0),
            Quat::NAN,
        ] {
            assert_eq!(
                VirtualShadowRotation::of(Some(&VirtualShadowRotation(broken)), &light),
                light.rotation()
            );
        }
    }

    #[test]
    fn level_culling_boxes_hold_the_casters_over_the_rect_above_the_range() {
        use bevy_camera::CameraProjection as _;
        let settings = settings();
        let light_from_world = sun();
        let world_from_view = Mat4::from_translation(Vec3::new(3.0, 2.0, 1.0));
        let projection = bevy_camera::PerspectiveProjection::default();
        let boxes = level_culling_boxes(&settings, light_from_world, world_from_view, &projection);
        assert_eq!(boxes.len(), settings.level_count as usize);
        let map = VirtualShadowClipmap::new(
            &settings,
            light_from_world,
            world_from_view.w_axis.truncate(),
            None,
        );
        let corners = projection
            .get_frustum_corners(0.0, -projection.far)
            .map(|c| world_from_view.transform_point3a(c));
        for (index, b) in boxes.iter().enumerate() {
            let level = &map.levels[index];
            let rect = map.culling_rect(index, settings.coarse_levels, &corners);
            assert_eq!(b.map(|b| (b.min, b.max)), rect, "{index}");
            let Some(b) = b else {
                continue;
            };
            // The lowest depth anchor is a step below the camera, its range reaches
            // `depth_half_range` lower.
            let step = depth_anchor_step(level.level, &settings);
            assert_eq!(b.bottom, map.camera_light.z - step - level.depth_half_range);
        }
    }

    #[test]
    fn the_culling_volume_holds_every_level_box_and_little_else() {
        let settings = settings();
        let light_from_world = sun();
        let world_from_view =
            Mat4::from_translation(Vec3::new(3.0, 2.0, 1.0)) * Mat4::from_rotation_y(0.7);
        let projection = bevy_camera::PerspectiveProjection::default();
        let boxes = level_culling_boxes(&settings, light_from_world, world_from_view, &projection);
        let volume = virtual_shadow_culling_cascade(
            &settings,
            light_from_world,
            world_from_view,
            &projection,
        );
        let world_from_light = light_from_world.transpose();
        let camera_z = light_from_world
            .transform_point3(world_from_view.w_axis.truncate())
            .z;
        let mut union: Option<(Vec2, Vec2)> = None;
        for b in boxes.iter().flatten() {
            let center = (b.min + b.max) * 0.5;
            // Inside: over every level's rectangle, from the bottom of its depth range up to far
            // above (the near side is not culled).
            for z in [b.bottom + 0.5, camera_z, camera_z + 1e4] {
                for xy in [b.min + 1e-3, center, b.max - 1e-3] {
                    let world = world_from_light.transform_point3(xy.extend(z));
                    let clip = volume.clip_from_world.project_point3(world);
                    assert!(clip.x.abs() <= 1.0 && clip.y.abs() <= 1.0, "{clip}");
                    assert!(clip.z >= 0.0, "{clip}");
                }
            }
            union = Some(union.map_or((b.min, b.max), |(min, max)| {
                (min.min(b.min), max.max(b.max))
            }));
        }
        // Outside: beside the union of the rectangles.
        let (_, max) = union.unwrap();
        let beside = world_from_light.transform_point3((max + Vec2::splat(1.0)).extend(camera_z));
        let clip = volume.clip_from_world.project_point3(beside);
        assert!(clip.x > 1.0 && clip.y > 1.0, "{clip}");
        // The coarsest level holds the finer ones.
        let last = boxes.iter().flatten().last().unwrap();
        assert_eq!(union.unwrap(), (last.min, last.max));
    }

    /// A caster under a virtual shadow map, and the systems that watch it.
    fn moving_caster(static_separation: bool) -> (World, Schedule, Entity) {
        let mut world = World::new();
        world.init_resource::<ShadowCasterChanges>();
        world.init_resource::<Time>();
        world.spawn((
            DirectionalLight {
                shadow_maps_enabled: true,
                ..Default::default()
            },
            VirtualShadowMap {
                static_separation,
                ..settings()
            },
        ));
        let aabb = Aabb {
            center: Vec3A::ZERO,
            half_extents: Vec3A::ONE,
        };
        let caster = world.spawn((GlobalTransform::IDENTITY, aabb)).id();
        let mut schedule = Schedule::default();
        schedule.add_systems(
            (
                crate::collect_shadow_caster_changes,
                classify_moving_shadow_casters,
            )
                .chain(),
        );
        schedule.run(&mut world);
        (world, schedule, caster)
    }

    /// Places the caster at `x`, runs a frame lasting `frame`, and returns whether it is dynamic and
    /// how many boxes of static casters changed.
    fn step_frame(
        world: &mut World,
        schedule: &mut Schedule,
        caster: Entity,
        x: f32,
        frame: core::time::Duration,
    ) -> (bool, usize) {
        world.resource_mut::<Time>().advance_by(frame);
        world
            .entity_mut(caster)
            .insert(GlobalTransform::from_xyz(x, 0.0, 0.0));
        schedule.run(world);
        (
            world.entity(caster).contains::<DynamicShadowCaster>(),
            world.resource::<ShadowCasterChanges>().boxes.len(),
        )
    }

    /// One 50 frames per second frame: 25 of them are the 500 ms rest.
    fn step(world: &mut World, schedule: &mut Schedule, caster: Entity, x: f32) -> (bool, usize) {
        step_frame(
            world,
            schedule,
            caster,
            x,
            core::time::Duration::from_millis(20),
        )
    }

    #[test]
    fn a_rigid_caster_that_keeps_moving_is_dynamic_until_it_rests() {
        let (mut world, mut schedule, caster) = moving_caster(true);
        let mut to = |x| step(&mut world, &mut schedule, caster, x);
        // Its first steps are changes of a static caster.
        let steps: Vec<_> = (1..=4).map(|x| to(x as f32)).collect();
        let turned = steps.iter().position(|(dynamic, _)| *dynamic).unwrap();
        assert!((1..=2).contains(&turned), "{steps:?}");
        for (i, (dynamic, boxes)) in steps.into_iter().enumerate() {
            // The step after the turn reports where it was static, then the static casters have peace.
            let expected = [2, 1, 0][i.saturating_sub(turned).min(2)];
            assert_eq!((dynamic, boxes), (i >= turned, expected), "step {i}");
        }
        assert_eq!(to(5.0), (true, 0));
        // The turning point of a swing is no rest: a move at 480 ms starts the rest over.
        for _ in 0..24 {
            assert_eq!(to(5.0), (true, 0));
        }
        assert_eq!(to(6.0), (true, 0));
        for _ in 0..24 {
            assert_eq!(to(6.0), (true, 0));
        }
        assert_eq!(to(6.0), (false, 1), "the static layer gains it");
        assert_eq!(to(6.0), (false, 1), "the collection sees the switch");
        assert_eq!(to(6.0), (false, 0));
        assert_eq!(to(7.0), (false, 2), "one step is one change");
    }

    #[test]
    fn the_rest_is_measured_in_seconds_at_any_frame_rate() {
        for frame_ms in [7_u64, 33] {
            let (mut world, mut schedule, caster) = moving_caster(true);
            let frame = core::time::Duration::from_millis(frame_ms);
            let mut to = |x: f32| step_frame(&mut world, &mut schedule, caster, x, frame);
            assert!(!to(1.0).0);
            assert!(to(2.0).0, "moving in two frames in a row turns it dynamic");
            // A quarter of a second at rest is no rest at either frame rate.
            for _ in 0..250 / frame_ms {
                assert!(
                    to(2.0).0,
                    "{frame_ms} ms frames: still dynamic after 250 ms"
                );
            }
            // Half a second is: static again, whatever the frame rate.
            let mut dynamic = true;
            for _ in 250 / frame_ms..600 / frame_ms {
                dynamic = to(2.0).0;
            }
            assert!(!dynamic, "{frame_ms} ms frames: static after half a second");
        }
    }

    #[test]
    fn a_caster_written_to_the_same_place_every_frame_stays_static() {
        let (mut world, mut schedule, caster) = moving_caster(true);
        for _ in 0..10 {
            assert_eq!(step(&mut world, &mut schedule, caster, 0.0), (false, 0));
        }
    }

    #[test]
    fn moving_casters_are_dynamic_only_where_static_ones_are_kept_apart() {
        let (mut world, mut schedule, caster) = moving_caster(false);
        for x in 1..10 {
            assert_eq!(
                step(&mut world, &mut schedule, caster, x as f32),
                (false, 2)
            );
        }
        // The setting goes while a caster moves.
        let (mut world, mut schedule, caster) = moving_caster(true);
        for x in 1..10 {
            step(&mut world, &mut schedule, caster, x as f32);
        }
        assert!(world.entity(caster).contains::<DynamicShadowCaster>());
        let mut maps = world.query::<&mut VirtualShadowMap>();
        maps.single_mut(&mut world).unwrap().static_separation = false;
        assert!(!step(&mut world, &mut schedule, caster, 10.0).0);
    }

    #[test]
    fn a_dynamic_caster_set_by_hand_stays_dynamic() {
        let (mut world, mut schedule, caster) = moving_caster(true);
        world.entity_mut(caster).insert(DynamicShadowCaster);
        for x in [1.0; 40] {
            assert!(step(&mut world, &mut schedule, caster, x).0);
        }
    }

    #[test]
    fn animated_casters_switch_with_a_margin() {
        // Near: dynamic; far: static.
        assert!(animated_caster_is_dynamic(false, 10.0, 40.0));
        assert!(!animated_caster_is_dynamic(false, 41.0, 40.0));
        // A dynamic caster just beyond the limit stays dynamic, until past the margin (2 units at 40).
        assert!(animated_caster_is_dynamic(true, 41.0, 40.0));
        assert!(animated_caster_is_dynamic(true, 42.0, 40.0));
        assert!(!animated_caster_is_dynamic(true, 42.5, 40.0));
        // A static caster just inside the margin stays static.
        assert!(!animated_caster_is_dynamic(false, 40.5, 40.0));
        // Small limits keep a margin of 1 unit; 0 makes every caster static.
        assert!(animated_caster_is_dynamic(true, 3.5, 3.0));
        assert!(!animated_caster_is_dynamic(false, 0.0, 0.0));
        // An infinite limit keeps every caster dynamic.
        assert!(animated_caster_is_dynamic(false, 1e9, f32::INFINITY));
    }

    #[test]
    fn the_receiver_rect_covers_the_frustum_within_reach() {
        let map = VirtualShadowClipmap::new(&settings(), Mat4::IDENTITY, Vec3::ZERO, None);
        // A frustum looking along +x, 1 to 1000 units.
        let corners = [
            Vec3A::new(1.0, -0.5, -0.5),
            Vec3A::new(1.0, 0.5, -0.5),
            Vec3A::new(1.0, 0.5, 0.5),
            Vec3A::new(1.0, -0.5, 0.5),
            Vec3A::new(1000.0, -500.0, -500.0),
            Vec3A::new(1000.0, 500.0, -500.0),
            Vec3A::new(1000.0, 500.0, 500.0),
            Vec3A::new(1000.0, -500.0, 500.0),
        ];
        let (min, max) = map.receiver_rect(4, &corners).unwrap();
        // Level 4 reaches 16 units: the frustum from its near plane to depth 16, 8 units to the side.
        assert!(
            (min - Vec2::new(1.0, -8.0)).abs().max_element() < 1e-3,
            "{min}"
        );
        assert!(
            (max - Vec2::new(16.0, 8.0)).abs().max_element() < 1e-3,
            "{max}"
        );
    }

    #[test]
    fn sanitizing_clamps_the_settings() {
        let s = VirtualShadowMap {
            level_count: 99,
            virtual_size: 3000,
            pool_pages: 0,
            resolution_lod_bias: f32::NAN,
            coarse_levels: 50,
            ..settings()
        }
        .sanitized();
        assert_eq!(s.level_count, VSM_MAX_LEVELS);
        assert_eq!(s.virtual_size, 4096);
        assert_eq!(s.pool_pages, 1);
        assert_eq!(s.resolution_lod_bias, 0.0);
        assert_eq!(s.coarse_levels, VSM_MAX_LEVELS);
    }
}
