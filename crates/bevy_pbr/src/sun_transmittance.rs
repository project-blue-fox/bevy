//! How much of the sun's light arrives at a place of the world, from a map tiled over it ([`SunTransmittance`]),
//! such as the shadows of clouds.

use bevy_app::{App, Plugin};
use bevy_asset::Handle;
use bevy_ecs::{
    change_detection::DetectChanges,
    resource::Resource,
    schedule::IntoScheduleConfigs,
    system::{Commands, Res, ResMut},
};
use bevy_image::Image;
use bevy_math::{Vec3, Vec4};
use bevy_render::{
    render_asset::RenderAssets,
    render_resource::{ShaderType, TextureView, UniformBuffer},
    renderer::{RenderDevice, RenderQueue},
    texture::{FallbackImage, GpuImage},
    Extract, ExtractSchedule, Render, RenderApp, RenderSystems,
};
use bevy_shader::load_shader_library;

/// Main world: a map of how much of one directional light's light arrives, tiled over the world. Lit surfaces
/// (forward, meshlet and deferred materials) multiply the light of that directional light with it, where they
/// apply its shadow. The light's transform stays as it is, so shadow maps and light probes do not see the map.
///
/// # The map
///
/// Its red channel `t` gives the factor `1 + strength * (2 t - 1)`: 0.5 leaves the light as it is, so a map
/// with a mean of 0.5 keeps the mean light. It is read with repeating bilinear filtering; any size, level 0
/// only, in any float format.
///
/// # Use
///
/// Without the resource, shaders, bind group layouts and pictures are those of an app that never had it. Its
/// presence changes the pipelines of every camera, so keep it and set [`Self::strength`] to 0 while there is
/// nothing to show: no texel is read then, and none while [`Self::map`] is not on the GPU yet.
#[derive(Resource, Clone, Debug, PartialEq)]
pub struct SunTransmittance {
    /// The map.
    pub map: Handle<Image>,
    /// Towards the light the map is for (unit length): the directional light with this direction takes it.
    pub direction_to_light: Vec3,
    /// The map's texture coordinates at the world position `p`: `dot(uv_from_world[i], (p, 1))` for u and v.
    pub uv_from_world: [Vec4; 2],
    /// 0: the light arrives as without a map. 1: a red of 0 takes all of it, a red of 1 doubles it.
    pub strength: f32,
}

/// [`SunTransmittance`] as the shaders read it.
#[derive(Clone, Copy, Debug, Default, PartialEq, ShaderType)]
pub struct SunTransmittanceUniform {
    /// `dot(uv_u, (p, 1))` is the map's u at the world position `p`.
    pub uv_u: Vec4,
    /// The same for v.
    pub uv_v: Vec4,
    /// xyz towards the light, w the strength.
    pub direction_strength: Vec4,
}

impl SunTransmittanceUniform {
    /// The uniform of `source`; without its map the strength is 0.
    pub(crate) fn new(source: &SunTransmittance, has_map: bool) -> Self {
        let strength = if has_map { source.strength } else { 0.0 };
        Self {
            uv_u: source.uv_from_world[0],
            uv_v: source.uv_from_world[1],
            direction_strength: source.direction_to_light.extend(strength),
        }
    }
}

/// Render world: what the view bind groups hold of [`SunTransmittance`]; there while that one is.
#[derive(Resource)]
pub struct SunTransmittanceBinding {
    /// The map, or one white texel while it is not on the GPU.
    pub(crate) map: TextureView,
    pub(crate) uniform: UniformBuffer<SunTransmittanceUniform>,
}

/// Keeps the render world's [`SunTransmittance`] as the main world's: there while that one is.
pub(crate) fn extract_sun_transmittance(
    mut commands: Commands,
    source: Extract<Option<Res<SunTransmittance>>>,
    target: Option<Res<SunTransmittance>>,
) {
    match source.as_ref() {
        Some(source) if target.is_none() || source.is_changed() => {
            commands.insert_resource(SunTransmittance::clone(source));
        }
        None if target.is_some() => commands.remove_resource::<SunTransmittance>(),
        _ => {}
    }
}

fn prepare_sun_transmittance(
    mut commands: Commands,
    source: Option<Res<SunTransmittance>>,
    binding: Option<ResMut<SunTransmittanceBinding>>,
    images: Res<RenderAssets<GpuImage>>,
    fallback: Res<FallbackImage>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    let Some(source) = source else {
        if binding.is_some() {
            commands.remove_resource::<SunTransmittanceBinding>();
        }
        return;
    };
    let image = images.get(&source.map);
    let map = image
        .map_or(&fallback.d2.texture_view, |image| &image.texture_view)
        .clone();
    let value = SunTransmittanceUniform::new(&source, image.is_some());
    let write = |uniform: &mut UniformBuffer<SunTransmittanceUniform>| {
        uniform.set(value);
        uniform.write_buffer(&render_device, &render_queue);
    };
    match binding {
        Some(mut binding) => {
            binding.map = map;
            write(&mut binding.uniform);
        }
        None => {
            let mut uniform = UniformBuffer::default();
            write(&mut uniform);
            commands.insert_resource(SunTransmittanceBinding { map, uniform });
        }
    }
}

/// Brings [`SunTransmittance`] to the GPU.
pub(crate) struct SunTransmittancePlugin;

impl Plugin for SunTransmittancePlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "render/sun_transmittance.wesl");
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .add_systems(ExtractSchedule, extract_sun_transmittance)
            .add_systems(
                Render,
                prepare_sun_transmittance.in_set(RenderSystems::PrepareResources),
            );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy_ecs::{system::RunSystemOnce, world::World};
    use bevy_render::MainWorld;

    fn source(strength: f32) -> SunTransmittance {
        SunTransmittance {
            map: Handle::default(),
            direction_to_light: Vec3::new(0.0, 0.6, 0.8),
            uv_from_world: [Vec4::new(1.0, 2.0, 3.0, 4.0), Vec4::new(5.0, 6.0, 7.0, 8.0)],
            strength,
        }
    }

    #[test]
    fn the_uniform_holds_the_resource() {
        let uniform = SunTransmittanceUniform::new(&source(0.5), true);
        assert_eq!(uniform.uv_u, Vec4::new(1.0, 2.0, 3.0, 4.0));
        assert_eq!(uniform.uv_v, Vec4::new(5.0, 6.0, 7.0, 8.0));
        assert_eq!(uniform.direction_strength, Vec4::new(0.0, 0.6, 0.8, 0.5));
    }

    #[test]
    fn a_map_that_is_not_on_the_gpu_yet_changes_no_light() {
        let uniform = SunTransmittanceUniform::new(&source(0.5), false);
        assert_eq!(uniform.direction_strength.w, 0.0);
    }

    #[test]
    fn the_render_world_holds_the_resource_as_long_as_the_main_world() {
        let mut main = MainWorld::default();
        let mut render = World::new();
        let run = |main: &mut MainWorld, render: &mut World| {
            render.insert_resource(core::mem::take(main));
            render.run_system_once(extract_sun_transmittance).unwrap();
            *main = render.remove_resource::<MainWorld>().unwrap();
        };
        run(&mut main, &mut render);
        assert!(!render.contains_resource::<SunTransmittance>());
        main.insert_resource(source(0.5));
        run(&mut main, &mut render);
        assert_eq!(render.resource::<SunTransmittance>(), &source(0.5));
        main.insert_resource(source(0.0));
        run(&mut main, &mut render);
        assert_eq!(render.resource::<SunTransmittance>().strength, 0.0);
        main.remove_resource::<SunTransmittance>();
        run(&mut main, &mut render);
        assert!(!render.contains_resource::<SunTransmittance>());
    }
}
