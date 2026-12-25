use crate::{
    extract_resource::ExtractResource,
    render_resource::{ShaderType, UniformBuffer},
    renderer::{RenderDevice, RenderQueue},
    Extract, ExtractSchedule, GpuResourceAppExt, Render, RenderApp, RenderSystems,
};
use bevy_app::{App, Plugin};
use bevy_diagnostic::FrameCount;
use bevy_ecs::prelude::*;
use bevy_reflect::prelude::*;
use bevy_shader::load_shader_library;
use bevy_time::Time;

pub struct GlobalsPlugin;

impl Plugin for GlobalsPlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "globals.wesl");
        app.init_resource::<SurfaceWetness>()
            .register_type::<SurfaceWetness>()
            .register_type::<DrySurfaces>();
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app
                .init_gpu_resource::<GlobalsBuffer>()
                .init_resource::<Time>()
                .init_resource::<SurfaceWetness>()
                .add_systems(
                    ExtractSchedule,
                    (extract_frame_count, extract_time, extract_surface_wetness),
                )
                .add_systems(
                    Render,
                    prepare_globals_buffer.in_set(RenderSystems::PrepareResources),
                );
        }
    }
}

fn extract_frame_count(mut commands: Commands, frame_count: Extract<Res<FrameCount>>) {
    commands.insert_resource(**frame_count);
}

fn extract_time(mut commands: Commands, time: Extract<Res<Time>>) {
    commands.insert_resource(**time);
}

fn extract_surface_wetness(mut commands: Commands, wetness: Extract<Option<Res<SurfaceWetness>>>) {
    commands.insert_resource(wetness.as_deref().copied().unwrap_or_default());
}

/// How wet surfaces are, from 0 (dry) to 1 (soaked); values outside are clamped.
///
/// Shaders read it as `globals.surface_wetness`. Lit `StandardMaterial`s that are not blended and have
/// `wetness_enabled` get darker and glossier with it (`bevy_pbr::wetness`). The default, 0, leaves every
/// surface as it is, and so does a camera with [`DrySurfaces`].
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Reflect)]
#[reflect(Resource, Default, Clone, PartialEq)]
pub struct SurfaceWetness(pub f32);

/// A camera that shows every surface dry, whatever [`SurfaceWetness`] says.
///
/// For pictures that must not depend on the weather: previews, inventory pictures, thumbnails,
/// impostor atlases and other bakes.
#[derive(Component, Clone, Copy, Debug, Default, PartialEq, Reflect)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct DrySurfaces;

/// Contains global values useful when writing shaders: the time, and how wet surfaces are.
#[derive(Default, Clone, Resource, ExtractResource, Reflect, ShaderType)]
#[reflect(Resource, Default, Clone)]
#[extract_app(RenderApp)]
pub struct GlobalsUniform {
    /// The time since startup in seconds.
    /// Wraps to 0 after 1 hour.
    time: f32,
    /// The delta time since the previous frame in seconds
    delta_time: f32,
    /// Frame count since the start of the app.
    /// It wraps to zero when it reaches `u32::MAX`.
    frame_count: u32,
    /// [`SurfaceWetness`], clamped to 0..1. It also fills the 16 bytes WebGL2 wants a struct to have.
    surface_wetness: f32,
}

/// The buffer containing the [`GlobalsUniform`]
#[derive(Resource, Default)]
pub struct GlobalsBuffer {
    pub buffer: UniformBuffer<GlobalsUniform>,
}

fn prepare_globals_buffer(
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    mut globals_buffer: ResMut<GlobalsBuffer>,
    time: Res<Time>,
    frame_count: Res<FrameCount>,
    wetness: Res<SurfaceWetness>,
) {
    globals_buffer
        .buffer
        .get_mut()
        .set(&time, *frame_count, *wetness);

    globals_buffer
        .buffer
        .write_buffer(&render_device, &render_queue);
}

impl GlobalsUniform {
    fn set(&mut self, time: &Time, frame_count: FrameCount, wetness: SurfaceWetness) {
        self.time = time.elapsed_secs_wrapped();
        self.delta_time = time.delta_secs();
        self.frame_count = frame_count.0;
        self.surface_wetness = wetness.0.clamp(0.0, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render_resource::ShaderSize;

    #[test]
    fn the_shader_struct_has_the_fields_of_the_uniform() {
        let body = include_str!("globals.wesl")
            .split_once("struct Globals {")
            .unwrap()
            .1;
        let fields: Vec<&str> = body
            .lines()
            .map(str::trim)
            .filter(|line| !line.starts_with("//"))
            .filter_map(|line| line.split_once(':').map(|(name, _)| name))
            .collect();
        assert_eq!(
            fields,
            ["time", "delta_time", "frame_count", "surface_wetness"]
        );
        assert_eq!(GlobalsUniform::SHADER_SIZE.get(), 16);
    }

    #[test]
    fn the_wetness_reaches_the_uniform_clamped() {
        let mut uniform = GlobalsUniform::default();
        assert_eq!(
            uniform.surface_wetness,
            SurfaceWetness::default().0,
            "dry by default"
        );
        for (given, held) in [(0.25, 0.25), (1.5, 1.0), (-1.0, 0.0), (0.0, 0.0)] {
            uniform.set(&Time::default(), FrameCount(7), SurfaceWetness(given));
            assert_eq!(uniform.surface_wetness, held, "{given}");
        }
        assert_eq!(uniform.frame_count, 7);
    }
}
