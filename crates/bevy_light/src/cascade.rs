//! Provides shadow cascade configuration and construction helpers.

use bevy_camera::{Camera, Projection};
use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_math::{ops, Mat4, Vec3A, Vec4};
use bevy_reflect::prelude::*;
use bevy_transform::components::GlobalTransform;

use crate::{
    virtual_shadow::virtual_shadow_culling_cascade, DirectionalLight, DirectionalLightShadowMap,
    ShadowCasterChanges, VirtualShadowMap, VirtualShadowRotation,
};

/// Controls how cascaded shadow mapping works.
/// Prefer using [`CascadeShadowConfigBuilder`] to construct an instance.
///
/// ```
/// # use bevy_light::CascadeShadowConfig;
/// # use bevy_light::CascadeShadowConfigBuilder;
/// # use bevy_utils::default;
/// #
/// let config: CascadeShadowConfig = CascadeShadowConfigBuilder {
///   maximum_distance: 100.0,
///   ..default()
/// }.into();
/// ```
#[derive(Component, Clone, Debug, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct CascadeShadowConfig {
    /// The (positive) distance to the far boundary of each cascade.
    pub bounds: Vec<f32>,
    /// The proportion of overlap each cascade has with the previous cascade.
    pub overlap_proportion: f32,
    /// The (positive) distance to the near boundary of the first cascade.
    pub minimum_distance: f32,
}

impl Default for CascadeShadowConfig {
    fn default() -> Self {
        CascadeShadowConfigBuilder::default().into()
    }
}

fn calculate_cascade_bounds(
    num_cascades: usize,
    nearest_bound: f32,
    shadow_maximum_distance: f32,
) -> Vec<f32> {
    if num_cascades == 1 {
        return vec![shadow_maximum_distance];
    }
    let base = ops::powf(
        shadow_maximum_distance / nearest_bound,
        1.0 / (num_cascades - 1) as f32,
    );
    (0..num_cascades)
        .map(|i| nearest_bound * ops::powf(base, i as f32))
        .collect()
}

/// Builder for [`CascadeShadowConfig`].
#[derive(Clone)]
pub struct CascadeShadowConfigBuilder {
    /// The number of shadow cascades.
    /// More cascades increases shadow quality by mitigating perspective aliasing - a phenomenon where areas
    /// nearer the camera are covered by fewer shadow map texels than areas further from the camera, causing
    /// blocky looking shadows.
    ///
    /// This does come at the cost increased rendering overhead, however this overhead is still less
    /// than if you were to use fewer cascades and much larger shadow map textures to achieve the
    /// same quality level.
    ///
    /// In case rendered geometry covers a relatively narrow and static depth relative to camera, it may
    /// make more sense to use fewer cascades and a higher resolution shadow map texture as perspective aliasing
    /// is not as much an issue. Be sure to adjust `minimum_distance` and `maximum_distance` appropriately.
    pub num_cascades: usize,
    /// The minimum shadow distance, which can help improve the texel resolution of the first cascade.
    /// Areas nearer to the camera than this will likely receive no shadows.
    ///
    /// NOTE: Due to implementation details, this usually does not impact shadow quality as much as
    /// `first_cascade_far_bound` and `maximum_distance`. At many view frustum field-of-views, the
    /// texel resolution of the first cascade is dominated by the width / height of the view frustum plane
    /// at `first_cascade_far_bound` rather than the depth of the frustum from `minimum_distance` to
    /// `first_cascade_far_bound`.
    pub minimum_distance: f32,
    /// The maximum shadow distance.
    /// Areas further from the camera than this will likely receive no shadows.
    pub maximum_distance: f32,
    /// Sets the far bound of the first cascade, relative to the view origin.
    /// In-between cascades will be exponentially spaced relative to the maximum shadow distance.
    /// NOTE: This is ignored if there is only one cascade, the maximum distance takes precedence.
    pub first_cascade_far_bound: f32,
    /// Sets the overlap proportion between cascades.
    /// The overlap is used to make the transition from one cascade's shadow map to the next
    /// less abrupt by blending between both shadow maps.
    pub overlap_proportion: f32,
}

impl CascadeShadowConfigBuilder {
    /// Returns the cascade config as specified by this builder.
    pub fn build(&self) -> CascadeShadowConfig {
        assert!(
            self.num_cascades > 0,
            "num_cascades must be positive, but was {}",
            self.num_cascades
        );
        assert!(
            self.minimum_distance >= 0.0,
            "maximum_distance must be non-negative, but was {}",
            self.minimum_distance
        );
        assert!(
            self.num_cascades == 1 || self.minimum_distance < self.first_cascade_far_bound,
            "minimum_distance must be less than first_cascade_far_bound, but was {}",
            self.minimum_distance
        );
        assert!(
            self.maximum_distance > self.minimum_distance,
            "maximum_distance must be greater than minimum_distance, but was {}",
            self.maximum_distance
        );
        assert!(
            (0.0..1.0).contains(&self.overlap_proportion),
            "overlap_proportion must be in [0.0, 1.0) but was {}",
            self.overlap_proportion
        );
        CascadeShadowConfig {
            bounds: calculate_cascade_bounds(
                self.num_cascades,
                self.first_cascade_far_bound,
                self.maximum_distance,
            ),
            overlap_proportion: self.overlap_proportion,
            minimum_distance: self.minimum_distance,
        }
    }
}

impl Default for CascadeShadowConfigBuilder {
    fn default() -> Self {
        // The defaults are chosen to be similar to be Unity, Unreal, and Godot.
        // Unity: first cascade far bound = 10.05, maximum distance = 150.0
        // Unreal Engine 5: maximum distance = 200.0
        // Godot: first cascade far bound = 10.0, maximum distance = 100.0
        Self {
            // Currently only support one cascade in WebGL 2.
            num_cascades: if cfg!(all(
                feature = "webgl",
                target_arch = "wasm32",
                not(feature = "webgpu")
            )) {
                1
            } else {
                4
            },
            minimum_distance: 0.1,
            maximum_distance: 150.0,
            first_cascade_far_bound: 10.0,
            overlap_proportion: 0.2,
        }
    }
}

impl From<CascadeShadowConfigBuilder> for CascadeShadowConfig {
    fn from(builder: CascadeShadowConfigBuilder) -> Self {
        builder.build()
    }
}

/// A [`DirectionalLight`]'s per-view list of [`Cascade`]s.
#[derive(Component, Clone, Debug, Default, Reflect)]
#[reflect(Component, Debug, Default, Clone)]
pub struct Cascades {
    /// Map from a view to the configuration of each of its [`Cascade`]s.
    ///
    /// For a light with a [`VirtualShadowMap`], the cascades of
    /// [`CascadeShadowConfig::bounds`] are followed by the culling volume of the map's clipmap levels
    /// (see [`virtual_shadow_culling_cascade`]).
    pub cascades: EntityHashMap<Vec<Cascade>>,
}

/// A single cascade of a view's shadow map cascade. Several of these are
/// used to cover most of the view to ensure most geometry gets shadows, with
/// some overlap for blending at cascade transitions. Farther away cascades
/// are larger and have a lower effective shadowmap texel per world unit
/// resolution. All cascades have the same pixel dimensions however.
#[derive(Clone, Debug, Reflect)]
#[reflect(Clone, Default)]
pub struct Cascade {
    /// The transform of the light, i.e. the view to world matrix.
    pub world_from_cascade: Mat4,
    /// The orthographic projection for this cascade.
    pub clip_from_cascade: Mat4,
    /// The view-projection matrix for this cascade, converting world space into light clip space.
    /// Importantly, this is derived and stored separately from `view_transform` and `projection` to
    /// ensure shadow stability.
    pub clip_from_world: Mat4,
    /// Size of each shadow map texel in world units.
    pub texel_size: f32,
    /// Whether this cascade's shadow map is drawn this frame.
    ///
    /// Always `true` unless the light has [`StaggeredCascades`]. When `false`, the matrices above are
    /// exactly those of the frame the map was last drawn in, and the renderer keeps that map.
    pub refresh: bool,
}

impl Default for Cascade {
    fn default() -> Self {
        Self {
            world_from_cascade: Mat4::default(),
            clip_from_cascade: Mat4::default(),
            clip_from_world: Mat4::default(),
            texel_size: 0.0,
            refresh: true,
        }
    }
}

/// Redraws the far shadow cascades of a [`DirectionalLight`] only every few frames.
///
/// Between redraws a cascade keeps its matrices, and the renderer keeps its shadow map, so the
/// shadows read the same texels as a fresh map would (cascades are snapped to whole texels). A
/// cascade is redrawn early when its old map no longer covers the camera's view of it, when the
/// projection or shadow map size changes, or when the light turned by more than
/// [`StaggeredCascades::MAX_LIGHT_TURN_DEGREES`] since the cascade was last drawn.
///
/// A kept cascade is also redrawn when a shadow caster inside its map changed this frame (see
/// [`ShadowCasterChanges`]): spawned or despawned, moved, shown or hidden, another mesh or bounds,
/// shadow casting turned on or off, or a [`VisibilityRange`](bevy_camera::visibility::VisibilityRange)
/// boundary crossed. Changes made only in a shader (wind) are not seen.
///
/// With several cameras drawing shadows of the same light, the renderer shares the cascade layers
/// between them and redraws every cascade every frame.
#[derive(Component, Clone, Debug, Reflect)]
#[reflect(Component, Default, Debug, Clone)]
pub struct StaggeredCascades {
    /// The redraw interval in frames per cascade index; 1 redraws every frame. Cascades beyond the
    /// end of the list use its last entry; an empty list redraws every cascade every frame.
    pub intervals: Vec<u32>,
}

impl Default for StaggeredCascades {
    /// The nearest cascade every frame, the next ones every 2nd, 4th and 8th frame.
    fn default() -> Self {
        Self {
            intervals: vec![1, 2, 4, 8],
        }
    }
}

impl StaggeredCascades {
    /// A cascade is redrawn at once when the light turned by more than this since it was drawn.
    pub const MAX_LIGHT_TURN_DEGREES: f32 = 0.5;

    /// Depth range added on both sides of a staggered cascade, as a fraction of its diameter, so
    /// that moving the camera rarely leaves the old map's depth range.
    pub const DEPTH_MARGIN: f32 = 0.5;

    /// Texels kept free at the border of an old map when checking that it still covers the view,
    /// for the filter kernel and the normal bias.
    pub const COVERAGE_BORDER_TEXELS: f32 = 4.0;

    /// The redraw interval of a cascade, at least 1.
    pub fn interval(&self, cascade_index: usize) -> u32 {
        self.intervals
            .get(cascade_index)
            .or(self.intervals.last())
            .copied()
            .unwrap_or(1)
            .max(1)
    }

    /// Whether a cascade is due for its scheduled redraw in `frame`.
    ///
    /// Interval `n` redraws in frames where `(frame + n / 2) % n == 0`, so power-of-two intervals
    /// never share a frame: with 1, 2, 4, 8 a frame draws cascade 0 and at most one other.
    pub fn is_due(&self, cascade_index: usize, frame: u64) -> bool {
        let n = u64::from(self.interval(cascade_index));
        n == 1 || (frame + n / 2).is_multiple_of(n)
    }
}

/// Sets up [`Cascades`] for all shadow mapped [`DirectionalLight`]s.
pub fn build_directional_light_cascades(
    directional_light_shadow_map: Res<DirectionalLightShadowMap>,
    views: Query<(Entity, &GlobalTransform, &Projection, &Camera)>,
    mut lights: Query<(
        &GlobalTransform,
        &DirectionalLight,
        &CascadeShadowConfig,
        &mut Cascades,
        Option<&StaggeredCascades>,
        Option<&VirtualShadowMap>,
        Option<&VirtualShadowRotation>,
    )>,
    caster_changes: Option<Res<ShadowCasterChanges>>,
    mut frame: Local<u64>,
) {
    let frame_index = *frame;
    *frame = frame.wrapping_add(1);

    let views = views
        .iter()
        .filter_map(|(entity, transform, projection, camera)| {
            if camera.is_active {
                Some((entity, projection, transform.to_matrix()))
            } else {
                None
            }
        })
        .collect::<Vec<_>>();

    for (
        transform,
        directional_light,
        cascades_config,
        mut cascades,
        staggered,
        virtual_shadow,
        held_rotation,
    ) in &mut lights
    {
        if !directional_light.shadow_maps_enabled {
            // Shadows that are switched on again after this system ran find no cascades of an
            // earlier frame, and staggered cascades are all drawn.
            if !cascades.cascades.is_empty() {
                cascades.cascades.clear();
            }
            continue;
        }
        let previous = match staggered {
            Some(_) => core::mem::take(&mut cascades.cascades),
            None => {
                cascades.cascades.clear();
                EntityHashMap::default()
            }
        };

        // It is very important to the numerical and thus visual stability of shadows that
        // `world_from_light` has orthogonal upper-left 3x3 and zero translation.
        // Even though only the direction (i.e. rotation) of the light matters, we don't constrain
        // users to not change any other aspects of the transform - there's no guarantee
        // `transform.to_matrix()` will give us a matrix with our desired properties.
        // Instead, we directly create a good matrix from just the rotation.
        let world_from_light = Mat4::from_quat(transform.rotation());
        // The transpose is the inverse for orthogonal matrices.
        let light_from_world = world_from_light.transpose();
        // A virtual shadow map culls with the rotation its pages are drawn with.
        let map_light_from_world =
            Mat4::from_quat(VirtualShadowRotation::of(held_rotation, transform)).transpose();

        for (view_entity, projection, world_from_view) in views.iter().copied() {
            let light_view_from_camera = light_from_world * world_from_view;
            let overlap_factor = 1.0 - cascades_config.overlap_proportion;
            let far_bounds = cascades_config.bounds.iter();
            let near_bounds = [cascades_config.minimum_distance]
                .into_iter()
                .chain(far_bounds.clone().map(|bound| overlap_factor * bound));
            let num_cascades = cascades_config.bounds.len();
            // A light with a virtual shadow map appends the culling volume of its clipmap levels
            // after its cascades (which cameras without the virtual shadow map still draw).
            let num_volumes = usize::from(virtual_shadow.is_some());
            let previous_cascades = previous
                .get(&view_entity)
                .filter(|previous| previous.len() == num_cascades + num_volumes);
            let view_cascades = near_bounds
                .zip(far_bounds)
                .enumerate()
                .map(|(cascade_index, (near_bound, far_bound))| {
                    // Negate bounds as -z is camera forward direction.
                    let corners = projection.get_frustum_corners(-near_bound, -far_bound);
                    let staggered = staggered.filter(|s| s.interval(cascade_index) > 1);
                    let fresh = calculate_cascade(
                        corners,
                        directional_light_shadow_map.size as f32,
                        world_from_light,
                        light_view_from_camera,
                        if staggered.is_some() {
                            StaggeredCascades::DEPTH_MARGIN
                        } else {
                            0.0
                        },
                    );
                    let (Some(staggered), Some(old)) =
                        (staggered, previous_cascades.map(|c| &c[cascade_index]))
                    else {
                        return fresh;
                    };
                    let caster_changed = caster_changes.as_ref().is_some_and(|changes| {
                        changes.all().next().is_some()
                            && changes.shade_slice(
                                &light_from_world,
                                slice_light_bounds(
                                    &corners,
                                    &light_view_from_camera,
                                    StaggeredCascades::COVERAGE_BORDER_TEXELS * fresh.texel_size,
                                ),
                            )
                    });
                    if !staggered.is_due(cascade_index, frame_index)
                        && !caster_changed
                        && old_cascade_still_valid(
                            old,
                            &fresh,
                            world_from_light,
                            world_from_view,
                            &corners,
                            directional_light_shadow_map.size as f32,
                        )
                    {
                        Cascade {
                            refresh: false,
                            ..old.clone()
                        }
                    } else {
                        fresh
                    }
                })
                .collect::<Vec<_>>();
            let mut view_cascades = view_cascades;
            if let Some(virtual_shadow) = virtual_shadow {
                view_cascades.push(virtual_shadow_culling_cascade(
                    virtual_shadow,
                    map_light_from_world,
                    world_from_view,
                    &**projection,
                ));
            }
            cascades.cascades.insert(view_entity, view_cascades);
        }
    }
}

/// The light-space bounds of a view's frustum slice, widened in x and y by `border`.
fn slice_light_bounds(
    frustum_corners: &[Vec3A; 8],
    light_from_camera: &Mat4,
    border: f32,
) -> (Vec3A, Vec3A) {
    let mut min = Vec3A::splat(f32::MAX);
    let mut max = Vec3A::splat(f32::MIN);
    for &corner in frustum_corners {
        let p = light_from_camera.transform_point3a(corner);
        min = min.min(p);
        max = max.max(p);
    }
    let border = Vec3A::new(border, border, 0.0);
    (min - border, max + border)
}

/// Whether a cascade kept from an earlier frame can still be used instead of `fresh`, the cascade
/// fitted to the current view: same texel size, the light turned by less than
/// [`StaggeredCascades::MAX_LIGHT_TURN_DEGREES`] since `old` was drawn (measured against the light
/// direction `old` was drawn with, so a slowly turning sun only lags one interval), and every
/// corner of the view's current frustum slice inside the old map.
fn old_cascade_still_valid(
    old: &Cascade,
    fresh: &Cascade,
    world_from_light: Mat4,
    world_from_view: Mat4,
    frustum_corners: &[Vec3A; 8],
    cascade_texture_size: f32,
) -> bool {
    if old.texel_size != fresh.texel_size {
        return false;
    }
    let old_light_z = old.world_from_cascade.z_axis.truncate();
    let light_z = world_from_light.z_axis.truncate();
    if old_light_z.dot(light_z) < ops::cos(StaggeredCascades::MAX_LIGHT_TURN_DEGREES.to_radians()) {
        return false;
    }
    let clip_from_view = old.clip_from_world * world_from_view;
    let limit = 1.0 - 2.0 * StaggeredCascades::COVERAGE_BORDER_TEXELS / cascade_texture_size;
    frustum_corners.iter().all(|&corner| {
        let clip = clip_from_view.transform_point3a(corner);
        clip.x.abs() <= limit && clip.y.abs() <= limit && (0.0..=1.0).contains(&clip.z)
    })
}

/// Returns a [`Cascade`] for the frustum defined by `frustum_corners`.
///
/// The corner vertices should be specified in the following order:
/// first the bottom right, top right, top left, bottom left for the near plane, then similar for the far plane.
///
/// See this [reference](https://developer.download.nvidia.com/SDK/10.5/opengl/src/cascaded_shadow_maps/doc/cascaded_shadow_maps.pdf) for more details.
fn calculate_cascade(
    frustum_corners: [Vec3A; 8],
    cascade_texture_size: f32,
    world_from_light: Mat4,
    light_from_camera: Mat4,
    depth_margin: f32,
) -> Cascade {
    let mut min = Vec3A::splat(f32::MAX);
    let mut max = Vec3A::splat(f32::MIN);
    for corner_camera_view in frustum_corners {
        let corner_light_view = light_from_camera.transform_point3a(corner_camera_view);
        min = min.min(corner_light_view);
        max = max.max(corner_light_view);
    }

    // NOTE: Use the larger of the frustum slice far plane diagonal and body diagonal lengths as this
    //       will be the maximum possible projection size. Use the ceiling to get an integer which is
    //       very important for floating point stability later. It is also important that these are
    //       calculated using the original camera space corner positions for floating point precision
    //       as even though the lengths using corner_light_view above should be the same, precision can
    //       introduce small but significant differences.
    // NOTE: The size remains the same unless the view frustum or cascade configuration is modified.
    let body_diagonal = (frustum_corners[0] - frustum_corners[6]).length_squared();
    let far_plane_diagonal = (frustum_corners[4] - frustum_corners[6]).length_squared();
    let cascade_diameter = body_diagonal.max(far_plane_diagonal).sqrt().ceil();

    // A staggered cascade is kept for several frames: widen its depth range so that the camera
    // can move towards or away from the light without leaving it.
    if depth_margin > 0.0 {
        min.z -= depth_margin * cascade_diameter;
        max.z += depth_margin * cascade_diameter;
    }

    // NOTE: If we ensure that cascade_texture_size is a power of 2, then as we made cascade_diameter an
    //       integer, cascade_texel_size is then an integer multiple of a power of 2 and can be
    //       exactly represented in a floating point value.
    let cascade_texel_size = cascade_diameter / cascade_texture_size;
    // NOTE: For shadow stability it is very important that the near_plane_center is at integer
    //       multiples of the texel size to be exactly representable in a floating point value.
    let near_plane_center = Vec3A::new(
        (0.5 * (min.x + max.x) / cascade_texel_size).floor() * cascade_texel_size,
        (0.5 * (min.y + max.y) / cascade_texel_size).floor() * cascade_texel_size,
        // NOTE: max.z is the near plane for right-handed y-up
        max.z,
    );

    // It is critical for `cascade_from_world` to be stable. So rather than forming `world_from_cascade`
    // and inverting it, which risks instability due to numerical precision, we directly form
    // `cascade_from_world` as the reference material suggests.
    let world_from_light_transpose = world_from_light.transpose();
    let cascade_from_world = Mat4::from_cols(
        world_from_light_transpose.x_axis,
        world_from_light_transpose.y_axis,
        world_from_light_transpose.z_axis,
        (-near_plane_center).extend(1.0),
    );
    let world_from_cascade = Mat4::from_cols(
        world_from_light.x_axis,
        world_from_light.y_axis,
        world_from_light.z_axis,
        world_from_light * near_plane_center.extend(1.0),
    );

    // Right-handed orthographic projection, centered at `near_plane_center`.
    // NOTE: This is different from the reference material, as we use reverse Z.
    let r = (max.z - min.z).recip();
    let clip_from_cascade = Mat4::from_cols(
        Vec4::new(2.0 / cascade_diameter, 0.0, 0.0, 0.0),
        Vec4::new(0.0, 2.0 / cascade_diameter, 0.0, 0.0),
        Vec4::new(0.0, 0.0, r, 0.0),
        Vec4::new(0.0, 0.0, 1.0, 1.0),
    );

    let clip_from_world = clip_from_cascade * cascade_from_world;
    Cascade {
        world_from_cascade,
        clip_from_cascade,
        clip_from_world,
        texel_size: cascade_texel_size,
        refresh: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_camera::PerspectiveProjection;
    use bevy_ecs::schedule::Schedule;
    use bevy_math::{Quat, Vec3};
    use bevy_transform::components::Transform;

    struct Scene {
        world: World,
        schedule: Schedule,
        camera: Entity,
        light: Entity,
    }

    impl Scene {
        fn new(staggered: Option<StaggeredCascades>) -> Self {
            let mut world = World::new();
            world.insert_resource(DirectionalLightShadowMap { size: 2048 });
            let camera = world
                .spawn((
                    Camera::default(),
                    Projection::Perspective(PerspectiveProjection::default()),
                    GlobalTransform::from(Transform::from_xyz(3.0, 2.0, 1.0)),
                ))
                .id();
            let light = world
                .spawn((
                    DirectionalLight {
                        shadow_maps_enabled: true,
                        ..Default::default()
                    },
                    CascadeShadowConfig::default(),
                    Cascades::default(),
                    GlobalTransform::from(sun(0.0)),
                ))
                .id();
            if let Some(staggered) = staggered {
                world.entity_mut(light).insert(staggered);
            }
            world.init_resource::<ShadowCasterChanges>();
            let mut schedule = Schedule::default();
            schedule.add_systems(
                (
                    crate::collect_shadow_caster_changes,
                    build_directional_light_cascades,
                )
                    .chain(),
            );
            Self {
                world,
                schedule,
                camera,
                light,
            }
        }

        fn frame(&mut self) -> Vec<Cascade> {
            self.schedule.run(&mut self.world);
            self.world
                .get::<Cascades>(self.light)
                .unwrap()
                .cascades
                .get(&self.camera)
                .cloned()
                .unwrap()
        }

        fn set_camera(&mut self, transform: Transform) {
            *self.world.get_mut::<GlobalTransform>(self.camera).unwrap() = transform.into();
        }

        fn set_sun(&mut self, degrees: f32) {
            *self.world.get_mut::<GlobalTransform>(self.light).unwrap() = sun(degrees).into();
        }
    }

    /// The world-to-light rotation of the last cascade: a virtual shadow map's culling volume.
    fn volume_rotation(cascades: &[Cascade]) -> Mat4 {
        cascades.last().unwrap().world_from_cascade
    }

    #[test]
    fn a_virtual_shadow_volume_keeps_its_held_rotation_while_the_light_turns() {
        let mut scene = Scene::new(None);
        let held = sun(0.0).rotation;
        scene
            .world
            .entity_mut(scene.light)
            .insert((VirtualShadowMap::default(), VirtualShadowRotation(held)));
        scene.set_sun(30.0);
        let cascades = scene.frame();
        let config = CascadeShadowConfig::default();
        assert_eq!(cascades.len(), config.bounds.len() + 1);
        // The map's volume stays where its pages were drawn; the cascades follow the light.
        assert_eq!(volume_rotation(&cascades), Mat4::from_quat(held));
        let turned = Mat4::from_quat(sun(30.0).rotation);
        for cascade in &cascades[..config.bounds.len()] {
            // A cascade's matrix also holds where it is centred.
            let light_z = cascade.world_from_cascade.z_axis;
            assert!(light_z.abs_diff_eq(turned.z_axis, 1e-6), "{light_z}");
        }
        // A step of the held rotation moves the volume.
        scene
            .world
            .entity_mut(scene.light)
            .insert(VirtualShadowRotation(sun(20.0).rotation));
        assert_eq!(
            volume_rotation(&scene.frame()),
            Mat4::from_quat(sun(20.0).rotation)
        );
        // Without a held rotation the volume follows the light.
        scene
            .world
            .entity_mut(scene.light)
            .remove::<VirtualShadowRotation>();
        assert!(volume_rotation(&scene.frame()).abs_diff_eq(turned, 1e-6));
    }

    /// A sun 50 degrees up, turned about the vertical axis by `degrees`.
    fn sun(degrees: f32) -> Transform {
        Transform::from_rotation(
            Quat::from_rotation_y(degrees.to_radians()) * Quat::from_rotation_x(-0.87),
        )
    }

    #[test]
    fn a_light_without_shadows_has_no_cascades() {
        for staggered in [None, Some(StaggeredCascades::default())] {
            let mut scene = Scene::new(staggered);
            scene.frame();
            scene
                .world
                .get_mut::<DirectionalLight>(scene.light)
                .unwrap()
                .shadow_maps_enabled = false;
            scene.schedule.run(&mut scene.world);
            let cascades = scene.world.get::<Cascades>(scene.light).unwrap();
            assert!(cascades.cascades.is_empty());
        }
    }

    fn refreshed(cascades: &[Cascade]) -> Vec<bool> {
        cascades.iter().map(|c| c.refresh).collect()
    }

    #[test]
    fn schedule_spreads_far_cascades_over_frames() {
        let staggered = StaggeredCascades::default();
        for frame in 0..64u64 {
            let due: Vec<usize> = (0..4).filter(|&i| staggered.is_due(i, frame)).collect();
            assert_eq!(due[0], 0);
            assert!(due.len() <= 2, "frame {frame} draws {due:?}");
        }
        for (cascade, interval) in [(0, 1), (1, 2), (2, 4), (3, 8)] {
            let draws = (0..64u64).filter(|&f| staggered.is_due(cascade, f)).count();
            assert_eq!(draws, 64 / interval, "cascade {cascade}");
        }
        // Entries beyond the list repeat its last one, an empty list draws every frame.
        assert_eq!(staggered.interval(6), 8);
        let empty = StaggeredCascades { intervals: vec![] };
        assert!((0..8u64).all(|f| empty.is_due(3, f)));
    }

    #[test]
    fn still_camera_draws_on_schedule_and_keeps_matrices() {
        let mut scene = Scene::new(Some(StaggeredCascades::default()));
        let first = scene.frame();
        assert!(first.iter().all(|c| c.refresh), "the first frame draws all");
        let mut draws = [0usize; 4];
        for _ in 0..64 {
            let cascades = scene.frame();
            for (i, cascade) in cascades.iter().enumerate() {
                if cascade.refresh {
                    draws[i] += 1;
                } else {
                    assert_eq!(cascade.clip_from_world, first[i].clip_from_world);
                    assert_eq!(cascade.texel_size, first[i].texel_size);
                }
                // A still camera gives the same fit when redrawn.
                assert_eq!(cascade.clip_from_world, first[i].clip_from_world);
            }
        }
        assert_eq!(draws, [64, 32, 16, 8]);
    }

    #[test]
    fn without_the_component_every_cascade_draws_unchanged() {
        let mut plain = Scene::new(None);
        for _ in 0..3 {
            let cascades = plain.frame();
            assert!(cascades.iter().all(|c| c.refresh));
        }
        // Same fit as an explicit interval of 1 (no depth margin).
        let mut every_frame = Scene::new(Some(StaggeredCascades { intervals: vec![1] }));
        let a = plain.frame();
        let b = every_frame.frame();
        for (a, b) in a.iter().zip(&b) {
            assert_eq!(a.clip_from_world, b.clip_from_world);
            assert!(b.refresh);
        }
    }

    /// Runs frames until every cascade has been drawn once, then returns the next frame's flags
    /// after `change` is applied in a frame where only cascade 0 is due.
    fn flags_after(change: impl FnOnce(&mut Scene)) -> Vec<bool> {
        let mut scene = Scene::new(Some(StaggeredCascades::default()));
        // Frame 0 draws all; frame 8 draws cascade 0 only ((8 + n/2) % n != 0 for n = 2, 4, 8).
        for _ in 0..8 {
            scene.frame();
        }
        change(&mut scene);
        refreshed(&scene.frame())
    }

    #[test]
    fn unchanged_scene_draws_only_cascade_zero_on_frame_eight() {
        assert_eq!(flags_after(|_| {}), [true, false, false, false]);
    }

    #[test]
    fn small_moves_stay_cached() {
        let flags = flags_after(|scene| {
            scene.set_camera(
                Transform::from_xyz(3.5, 2.0, 0.6).with_rotation(Quat::from_rotation_y(0.017)),
            );
        });
        assert_eq!(&flags[2..], [false, false]);
    }

    #[test]
    fn leaving_the_old_map_redraws() {
        let flags = flags_after(|scene| scene.set_camera(Transform::from_xyz(400.0, 2.0, 1.0)));
        assert_eq!(flags, [true; 4]);
    }

    #[test]
    fn turning_around_redraws() {
        let flags = flags_after(|scene| {
            scene.set_camera(
                Transform::from_xyz(3.0, 2.0, 1.0)
                    .with_rotation(Quat::from_rotation_y(core::f32::consts::PI)),
            );
        });
        assert!(flags.iter().all(|&f| f), "{flags:?}");
    }

    #[test]
    fn projection_change_redraws() {
        let flags = flags_after(|scene| {
            *scene.world.get_mut::<Projection>(scene.camera).unwrap() =
                Projection::Perspective(PerspectiveProjection {
                    fov: 1.2,
                    ..Default::default()
                });
        });
        assert_eq!(flags, [true; 4]);
    }

    #[test]
    fn sun_jump_redraws() {
        let flags = flags_after(|scene| scene.set_sun(2.0));
        assert_eq!(flags, [true; 4]);
    }

    #[test]
    fn slowly_turning_sun_keeps_the_schedule() {
        let mut scene = Scene::new(Some(StaggeredCascades::default()));
        scene.frame();
        let mut draws = [0usize; 4];
        for frame in 1..=64 {
            scene.set_sun(0.01 * frame as f32);
            for (i, cascade) in scene.frame().iter().enumerate() {
                draws[i] += usize::from(cascade.refresh);
            }
        }
        assert_eq!(draws, [64, 32, 16, 8]);
    }

    #[test]
    fn cascade_count_change_redraws() {
        let flags = flags_after(|scene| {
            *scene
                .world
                .get_mut::<CascadeShadowConfig>(scene.light)
                .unwrap() = CascadeShadowConfigBuilder {
                num_cascades: 3,
                ..Default::default()
            }
            .into();
        });
        assert_eq!(flags, [true; 3]);
    }

    #[test]
    fn shadows_back_on_redraws() {
        let flags = flags_after(|scene| {
            scene
                .world
                .get_mut::<DirectionalLight>(scene.light)
                .unwrap()
                .shadow_maps_enabled = false;
            scene.schedule.run(&mut scene.world);
            scene
                .world
                .get_mut::<DirectionalLight>(scene.light)
                .unwrap()
                .shadow_maps_enabled = true;
        });
        assert_eq!(flags, [true; 4]);
    }

    fn spawn_caster(scene: &mut Scene, at: Vec3) -> Entity {
        scene
            .world
            .spawn((
                GlobalTransform::from(Transform::from_translation(at)),
                bevy_camera::primitives::Aabb {
                    center: Vec3A::ZERO,
                    half_extents: Vec3A::splat(0.5),
                },
            ))
            .id()
    }

    /// The camera looks along -z from (3, 2, 1): a point 60 m ahead lies in the far cascades only.
    const AHEAD_60M: Vec3 = Vec3::new(3.0, 0.0, -59.0);

    #[test]
    fn a_caster_spawned_in_a_kept_cascade_redraws_it() {
        let flags = flags_after(|scene| {
            spawn_caster(scene, AHEAD_60M);
        });
        assert!(flags[3], "{flags:?}");
        // Cascade 0 (up to 10 m) is drawn anyway; it does not see the caster.
        assert!(flags[0]);
    }

    #[test]
    fn a_caster_far_outside_every_map_redraws_nothing() {
        let flags = flags_after(|scene| {
            spawn_caster(scene, Vec3::new(5000.0, 0.0, 5000.0));
        });
        assert_eq!(flags, [true, false, false, false]);
    }

    #[test]
    fn a_caster_that_moves_hides_or_stops_casting_redraws_its_cascade() {
        // A caster placed before the frames that the helper runs, then changed in frame 8.
        let run = |change: fn(&mut Scene, Entity)| {
            let mut scene = Scene::new(Some(StaggeredCascades::default()));
            let caster = spawn_caster(&mut scene, AHEAD_60M);
            for _ in 0..8 {
                scene.frame();
            }
            change(&mut scene, caster);
            refreshed(&scene.frame())
        };
        let moved = run(|scene, e| {
            *scene.world.get_mut::<GlobalTransform>(e).unwrap() =
                Transform::from_translation(AHEAD_60M + Vec3::X).into();
        });
        assert!(moved[3], "moved: {moved:?}");
        let no_cast = run(|scene, e| {
            scene.world.entity_mut(e).insert(crate::NotShadowCaster);
        });
        assert!(no_cast[3], "NotShadowCaster: {no_cast:?}");
        let despawned = run(|scene, e| {
            scene.world.despawn(e);
        });
        assert!(despawned[3], "despawned: {despawned:?}");
        let untouched = run(|_, _| {});
        assert_eq!(untouched, [true, false, false, false]);
    }

    #[test]
    fn a_ranged_caster_that_starts_casting_redraws_its_cascade() {
        // Like scenery's grass chunks: a caster with a visibility range whose NotShadowCaster is
        // removed once the camera comes near.
        let mut scene = Scene::new(Some(StaggeredCascades::default()));
        let caster = spawn_caster(&mut scene, AHEAD_60M);
        scene.world.entity_mut(caster).insert((
            crate::NotShadowCaster,
            bevy_camera::visibility::VisibilityRange {
                start_margin: 0.0..0.0,
                end_margin: 70.0..80.0,
                use_aabb: false,
            },
        ));
        for _ in 0..8 {
            scene.frame();
        }
        scene
            .world
            .entity_mut(caster)
            .remove::<crate::NotShadowCaster>();
        let flags = refreshed(&scene.frame());
        assert!(flags[3], "{flags:?}");
    }

    #[test]
    fn a_caster_crossing_its_visibility_range_redraws_its_cascade() {
        // `end` is the range's end margin; the camera backs off by 3 m in frame 8, which puts the
        // caster (60 m ahead) at 63 m.
        let run = |end: core::ops::Range<f32>| {
            let mut scene = Scene::new(Some(StaggeredCascades::default()));
            let caster = spawn_caster(&mut scene, AHEAD_60M);
            scene
                .world
                .entity_mut(caster)
                .insert(bevy_camera::visibility::VisibilityRange {
                    start_margin: 0.0..0.0,
                    end_margin: end,
                    use_aabb: false,
                });
            for _ in 0..8 {
                scene.frame();
            }
            scene.set_camera(Transform::from_xyz(3.0, 2.0, 4.0));
            refreshed(&scene.frame())
        };
        // An abrupt end at 62 m: the caster's shadow is gone at once.
        let abrupt = run(62.0..62.0);
        assert!(abrupt[3], "{abrupt:?}");
        // A fade from 62 to 72 m starts fully dithered in: nothing to redraw yet.
        assert_eq!(run(62.0..72.0), [true, false, false, false]);
    }

    #[test]
    fn cascades_snap_to_whole_texels() {
        let mut scene = Scene::new(None);
        let base = scene.frame();
        let world_from_light = Mat4::from_quat(sun(0.0).rotation);
        for offset in [
            Vec3::new(0.37, 0.0, 0.11),
            Vec3::new(-5.3, 1.7, 12.9),
            Vec3::new(101.13, -3.3, 47.71),
        ] {
            scene.set_camera(Transform::from_translation(
                Vec3::new(3.0, 2.0, 1.0) + offset,
            ));
            for (cascade, base) in scene.frame().iter().zip(&base) {
                assert_eq!(cascade.texel_size, base.texel_size, "diameter changed");
                // The cascade origin in light space, in texels.
                let origin = world_from_light.transpose()
                    * cascade.world_from_cascade.w_axis.truncate().extend(0.0);
                for v in [origin.x, origin.y] {
                    let texels = v / cascade.texel_size;
                    assert!(
                        (texels - texels.round()).abs() < 1e-2,
                        "origin {v} is not on whole texels of {}",
                        cascade.texel_size
                    );
                }
            }
        }
    }
}
