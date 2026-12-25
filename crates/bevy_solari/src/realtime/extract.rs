use super::{prepare::SolariLightingResources, SolariLighting};
use bevy_camera::Camera;
use bevy_ecs::system::{Commands, ResMut};
use bevy_pbr::{deferred::SkipDeferredLighting, RequestStandInGroups, ViewStandInGroups};
use bevy_render::{sync_world::RenderEntity, MainWorld};

pub fn extract_solari_lighting(mut main_world: ResMut<MainWorld>, mut commands: Commands) {
    commands.insert_resource(main_world.resource::<super::RtDiag>().clone());
    let mut cameras_3d = main_world.query::<(RenderEntity, &Camera, Option<&mut SolariLighting>)>();

    for (entity, camera, solari_lighting) in cameras_3d.iter_mut(&mut main_world) {
        let mut entity_commands = commands
            .get_entity(entity)
            .expect("Camera entity wasn't synced.");
        if let Some(mut solari_lighting) = solari_lighting
            && camera.is_active
        {
            // The meshlet renderer resolves this frame's stand-in groups afresh (or none at all).
            entity_commands
                .insert((
                    solari_lighting.clone(),
                    SkipDeferredLighting,
                    RequestStandInGroups,
                ))
                .remove::<ViewStandInGroups>();
            solari_lighting.reset = false;
        } else {
            entity_commands.remove::<(
                SolariLighting,
                SolariLightingResources,
                SkipDeferredLighting,
                RequestStandInGroups,
                ViewStandInGroups,
            )>();
        }
    }
}
