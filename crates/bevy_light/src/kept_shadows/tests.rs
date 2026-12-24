use super::*;
use crate::{collect_shadow_caster_changes, update_point_light_frusta};
use bevy_app::{App, Update};
use bevy_camera::visibility::{SetViewVisibility, ViewVisibility, VisibleEntities};
use bevy_math::Vec3;

struct Scene {
    app: App,
    view: Entity,
    lights: Vec<Entity>,
}

impl Scene {
    /// Lights at `positions` with a range of 10, all of them in view.
    fn new(positions: &[Vec3]) -> Self {
        let mut app = App::new();
        app.init_resource::<ShadowCasterChanges>()
            .init_resource::<KeptPointShadows>()
            .init_resource::<KeptShadowStats>()
            .init_resource::<PointShadowSlots>()
            .init_resource::<PointShadowFaceBudget>()
            .init_resource::<PointShadowRedraws>()
            .init_resource::<PointLightShadowMap>()
            .add_systems(
                Update,
                (
                    update_point_light_frusta,
                    collect_shadow_caster_changes,
                    update_kept_point_shadows,
                )
                    .chain(),
            );
        let view = app.world_mut().spawn(VisibleEntities::default()).id();
        let mut scene = Self {
            app,
            view,
            lights: Vec::new(),
        };
        for &position in positions {
            scene.add_light(position);
        }
        scene
    }

    fn add_light(&mut self, position: Vec3) -> Entity {
        let light = self
            .app
            .world_mut()
            .spawn((
                PointLight {
                    range: 10.0,
                    shadow_maps_enabled: true,
                    ..Default::default()
                },
                KeptShadowMap,
                GlobalTransform::from_translation(position),
                CubemapFrusta::default(),
                ViewVisibility::default(),
            ))
            .id();
        self.app
            .world_mut()
            .get_mut::<ViewVisibility>(light)
            .unwrap()
            .set_visible();
        self.lights.push(light);
        self.look_at(self.lights.clone());
        light
    }

    /// The lights the view's clusters hold.
    fn look_at(&mut self, lights: Vec<Entity>) {
        let mut visible = VisibleEntities::default();
        visible
            .entities
            .insert(TypeId::of::<ClusterVisibilityClass>(), lights);
        self.app.world_mut().entity_mut(self.view).insert(visible);
    }

    /// A caster of half a metre around `position`.
    fn add_crate(&mut self, position: Vec3) -> Entity {
        self.app
            .world_mut()
            .spawn((
                Aabb {
                    center: Vec3A::ZERO,
                    half_extents: Vec3A::splat(0.25),
                },
                GlobalTransform::from_translation(position),
                InheritedVisibility::VISIBLE,
            ))
            .id()
    }

    /// Runs a frame and returns the faces drawn of each light.
    fn frame(&mut self) -> Vec<u8> {
        self.app.update();
        self.lights
            .iter()
            .map(|&light| {
                self.app
                    .world()
                    .get::<PointShadowFaces>(light)
                    .map_or(0, |faces| faces.draw)
            })
            .collect()
    }

    fn slot(&self, light: usize) -> u32 {
        self.app
            .world()
            .get::<PointShadowFaces>(self.lights[light])
            .unwrap()
            .slot
    }

    fn stats(&self) -> KeptShadowStats {
        *self.app.world().resource::<KeptShadowStats>()
    }
}

fn mask(faces: &[usize]) -> u8 {
    faces.iter().fold(0, |mask, &face| mask | 1 << face)
}

// Faces: +X, -X, +Y, -Y, +Z, -Z of the cube, which looks along -Z where the world has +Z.
const POS_X: usize = 0;
const NEG_X: usize = 1;

#[test]
fn a_still_scene_draws_each_face_once() {
    let mut scene = Scene::new(&[Vec3::ZERO, Vec3::new(30.0, 0.0, 0.0)]);
    scene.add_crate(Vec3::new(3.0, 0.0, 0.0));
    assert_eq!(scene.frame(), [ALL_FACES, ALL_FACES]);
    assert_eq!(scene.stats().faces_drawn, 12);
    for _ in 0..3 {
        assert_eq!(scene.frame(), [0, 0]);
    }
    assert_eq!(
        scene.stats(),
        KeptShadowStats {
            faces_drawn: 0,
            faces_kept: 12,
            faces_waiting: 0
        }
    );
}

#[test]
fn a_flickering_light_draws_nothing_and_a_moved_one_everything() {
    let mut scene = Scene::new(&[Vec3::ZERO]);
    scene.frame();
    let light = scene.lights[0];
    for intensity in [500.0, 900.0, 650.0] {
        let mut point = scene.app.world_mut().get_mut::<PointLight>(light).unwrap();
        point.intensity = intensity;
        point.color = bevy_color::Color::srgb(1.0, 0.5, intensity / 1000.0);
        assert_eq!(scene.frame(), [0]);
    }
    scene
        .app
        .world_mut()
        .entity_mut(light)
        .insert(GlobalTransform::from_xyz(0.0, 0.1, 0.0));
    assert_eq!(scene.frame(), [ALL_FACES]);
    scene
        .app
        .world_mut()
        .get_mut::<PointLight>(light)
        .unwrap()
        .range = 8.0;
    assert_eq!(scene.frame(), [ALL_FACES]);
    scene
        .app
        .world_mut()
        .resource_mut::<PointLightShadowMap>()
        .size = 512;
    assert_eq!(scene.frame(), [ALL_FACES]);
    assert_eq!(scene.frame(), [0]);
}

#[test]
fn a_moved_crate_draws_the_faces_at_its_old_and_new_place() {
    let mut scene = Scene::new(&[Vec3::ZERO, Vec3::new(40.0, 0.0, 0.0)]);
    let moved = scene.add_crate(Vec3::new(4.0, 0.0, 0.0));
    scene.frame();
    assert_eq!(scene.frame(), [0, 0]);

    scene
        .app
        .world_mut()
        .entity_mut(moved)
        .insert(GlobalTransform::from_xyz(-4.0, 0.0, 0.0));
    assert_eq!(scene.frame(), [mask(&[POS_X, NEG_X]), 0]);
    assert_eq!(scene.frame(), [0, 0]);

    scene.app.world_mut().despawn(moved);
    assert_eq!(scene.frame(), [mask(&[NEG_X]), 0]);
    scene.add_crate(Vec3::new(200.0, 0.0, 0.0));
    assert_eq!(scene.frame(), [0, 0], "out of every light's range");
}

#[test]
fn a_deforming_caster_draws_its_faces_every_frame() {
    let mut scene = Scene::new(&[Vec3::ZERO]);
    let hero = scene.add_crate(Vec3::new(4.0, 0.0, 0.0));
    scene
        .app
        .world_mut()
        .entity_mut(hero)
        .insert(DynamicShadowCaster);
    scene.frame();
    assert_eq!(scene.frame(), [mask(&[POS_X])]);
    assert_eq!(scene.frame(), [mask(&[POS_X])]);
}

#[test]
fn a_light_switched_off_and_on_leaves_the_others_alone() {
    let mut scene = Scene::new(&[Vec3::ZERO, Vec3::new(30.0, 0.0, 0.0), Vec3::Y * 30.0]);
    scene.frame();
    let slots = [scene.slot(0), scene.slot(1), scene.slot(2)];
    assert_eq!(slots, [0, 1, 2]);
    let off = scene.lights[1];
    let shadows = |scene: &mut Scene, on| {
        scene
            .app
            .world_mut()
            .get_mut::<PointLight>(off)
            .unwrap()
            .shadow_maps_enabled = on;
    };
    shadows(&mut scene, false);
    assert_eq!(scene.frame(), [0, 0, 0]);
    assert!(scene.app.world().get::<PointShadowFaces>(off).is_none());
    assert_eq!((scene.slot(0), scene.slot(2)), (0, 2));
    shadows(&mut scene, true);
    assert_eq!(scene.frame(), [0, ALL_FACES, 0]);
    assert_eq!([scene.slot(0), scene.slot(1), scene.slot(2)], slots);
}

#[test]
fn a_light_out_of_view_draws_when_it_is_seen_again() {
    let mut scene = Scene::new(&[Vec3::ZERO]);
    let moved = scene.add_crate(Vec3::new(4.0, 0.0, 0.0));
    scene.frame();
    scene.look_at(Vec::new());
    scene
        .app
        .world_mut()
        .entity_mut(moved)
        .insert(GlobalTransform::from_xyz(5.0, 0.0, 0.0));
    assert_eq!(scene.frame(), [0]);
    assert_eq!(scene.stats().faces_waiting, 1);
    assert_eq!(scene.frame(), [0]);
    scene.look_at(scene.lights.clone());
    assert_eq!(scene.frame(), [mask(&[POS_X])]);
    assert_eq!(scene.stats().faces_waiting, 0);
}

#[test]
fn a_light_beyond_the_slots_takes_one_from_a_light_out_of_view() {
    let mut scene = Scene::new(&[Vec3::ZERO, Vec3::X * 30.0]);
    scene.app.world_mut().resource_mut::<PointShadowSlots>().0 = 1;
    assert_eq!(scene.frame(), [ALL_FACES, 0]);
    assert_eq!(scene.slot(1), PointShadowFaces::NO_SLOT);
    scene.look_at(alloc::vec![scene.lights[1]]);
    assert_eq!(scene.frame(), [0, ALL_FACES]);
    assert_eq!(
        (scene.slot(0), scene.slot(1)),
        (PointShadowFaces::NO_SLOT, 0)
    );
}

#[test]
fn the_render_world_can_ask_for_faces_again() {
    let mut scene = Scene::new(&[Vec3::ZERO]);
    scene.frame();
    let light = scene.lights[0];
    scene
        .app
        .world()
        .resource::<PointShadowRedraws>()
        .push(light, mask(&[NEG_X]));
    assert_eq!(scene.frame(), [mask(&[NEG_X])]);
    assert_eq!(scene.frame(), [0]);
}

impl Scene {
    fn budget(&mut self, faces: u32) {
        self.app
            .world_mut()
            .insert_resource(PointShadowFaceBudget(faces));
    }

    /// The faces each light draws in one frame.
    fn step(&mut self) -> Vec<u8> {
        self.app.update();
        self.lights
            .iter()
            .map(|&light| {
                self.app
                    .world()
                    .get::<PointShadowFaces>(light)
                    .unwrap()
                    .draw
            })
            .collect()
    }
}

#[test]
fn a_frame_draws_no_more_faces_than_the_budget_and_finishes_the_nearest_light_first() {
    let mut scene = Scene::new(&[Vec3::new(40.0, 0.0, 0.0), Vec3::new(10.0, 0.0, 0.0)]);
    scene
        .app
        .world_mut()
        .entity_mut(scene.view)
        .insert(GlobalTransform::IDENTITY);
    scene.budget(4);
    let frames: Vec<Vec<u8>> = (0..4).map(|_| scene.step()).collect();
    for frame in &frames {
        assert!(frame.iter().map(|d| d.count_ones()).sum::<u32>() <= 4);
    }
    // The near light (the second one) gets its six faces before the far one gets its last.
    assert_eq!(frames[0], [0, 0b00_1111]);
    assert_eq!(frames[1], [0b00_0011, 0b11_0000]);
    assert_eq!(frames[2], [0b00_1111 << 2, 0]);
    assert_eq!(frames[3], [0, 0]);
}

#[test]
fn a_caster_that_moves_in_every_frame_does_not_starve_another_light() {
    let mut scene = Scene::new(&[Vec3::ZERO, Vec3::new(100.0, 0.0, 0.0)]);
    for _ in 0..3 {
        scene.step();
    }
    let dancer = scene.add_crate(Vec3::new(1.0, 0.0, 0.0));
    scene
        .app
        .world_mut()
        .entity_mut(dancer)
        .insert(DynamicShadowCaster);
    scene.step();
    scene.budget(1);
    scene.add_crate(Vec3::new(101.0, 0.0, 0.0));
    assert!(
        (0..3).any(|_| scene.step()[1] != 0),
        "the far light's face is drawn within three frames"
    );
}
