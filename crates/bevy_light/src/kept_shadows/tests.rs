use super::*;
use crate::{
    collect_shadow_caster_changes, update_point_light_frusta, update_spot_light_frusta,
    NotShadowCaster,
};
use bevy_app::{App, Update};
use bevy_camera::visibility::{SetViewVisibility, ViewVisibility, VisibleEntities};
use bevy_math::Vec3;
use bevy_transform::components::Transform;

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
            .init_resource::<PointShadowRedraws>()
            .init_resource::<PointShadowFaceBudget>()
            .init_resource::<PointLightShadowMap>()
            .init_resource::<DirectionalLightShadowMap>()
            .add_systems(
                Update,
                (
                    update_point_light_frusta,
                    update_spot_light_frusta,
                    collect_shadow_caster_changes,
                    update_kept_point_shadows,
                )
                    .chain(),
            );
        // The camera at the origin.
        let view = app
            .world_mut()
            .spawn((VisibleEntities::default(), GlobalTransform::default()))
            .id();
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
            .resource_mut::<PointShadowFaceBudget>()
            .0 = faces;
    }
}

fn faces_in(drawn: &[u8]) -> u32 {
    drawn.iter().map(|faces| faces.count_ones()).sum()
}

#[test]
fn no_frame_draws_more_faces_than_the_budget() {
    let mut scene = Scene::new(&[Vec3::X * 5.0, Vec3::X * 40.0, Vec3::X * 80.0]);
    scene.budget(4);
    let mut drawn = [0u8; 3];
    // 18 faces at 4 a frame.
    for _ in 0..5 {
        let frame = scene.frame();
        assert!(faces_in(&frame) <= 4, "{frame:?}");
        assert_eq!(scene.stats().faces_drawn, faces_in(&frame));
        for (all, now) in drawn.iter_mut().zip(frame) {
            assert_eq!(*all & now, 0, "no face twice while others wait");
            *all |= now;
        }
    }
    assert_eq!(drawn, [ALL_FACES; 3]);
    assert_eq!(scene.frame(), [0, 0, 0]);
    assert_eq!(scene.stats().faces_waiting, 0);
}

#[test]
fn the_nearest_and_largest_light_is_drawn_first() {
    // Spawned farthest first: the order comes from the camera, not from the entities.
    let mut scene = Scene::new(&[Vec3::X * 60.0, Vec3::X * 30.0, Vec3::X * 20.0]);
    let large = scene.lights[1];
    scene
        .app
        .world_mut()
        .get_mut::<PointLight>(large)
        .unwrap()
        .range = 25.0;
    scene.budget(6);
    assert_eq!(scene.frame(), [0, ALL_FACES, 0]);
    assert_eq!(scene.stats().faces_waiting, 12);
    assert_eq!(scene.frame(), [0, 0, ALL_FACES]);
    assert_eq!(scene.frame(), [ALL_FACES, 0, 0]);
    assert_eq!(scene.frame(), [0, 0, 0]);
}

impl Scene {
    /// A moving caster on a diagonal from `light`: it reaches three faces of that cube.
    fn add_hero(&mut self, light: Vec3) -> Entity {
        let hero = self.add_crate(light + Vec3::splat(3.0));
        self.app
            .world_mut()
            .entity_mut(hero)
            .insert(DynamicShadowCaster);
        hero
    }
}

#[test]
fn the_faces_of_a_moving_caster_never_wait_for_the_budget() {
    let mut scene = Scene::new(&[Vec3::ZERO]);
    scene.add_hero(Vec3::ZERO);
    scene.budget(1);
    scene.frame();
    for _ in 0..6 {
        scene.frame();
    }
    for _ in 0..3 {
        assert_eq!(faces_in(&scene.frame()), 3);
        assert_eq!(scene.stats().faces_waiting, 0);
    }
}

#[test]
fn a_still_change_is_drawn_in_the_same_frame_beside_a_moving_caster() {
    let mut scene = Scene::new(&[Vec3::X * 5.0, Vec3::X * 40.0]);
    scene.add_hero(Vec3::X * 5.0);
    let door = scene.add_crate(Vec3::X * 44.0);
    scene.budget(2);
    for _ in 0..12 {
        scene.frame();
    }
    scene
        .app
        .world_mut()
        .entity_mut(door)
        .insert(GlobalTransform::from_xyz(44.0, 0.5, 0.0));
    let frame = scene.frame();
    assert_eq!((frame[0].count_ones(), frame[1]), (3, mask(&[POS_X])));
}

#[test]
fn what_changes_a_shadow_draws_its_face_again() {
    let mut scene = Scene::new(&[Vec3::ZERO]);
    scene.frame();
    let here = Vec3::new(4.0, 0.0, 0.0);
    let face = [mask(&[POS_X])];
    // A model streams in.
    let model = scene.add_crate(here);
    assert_eq!(scene.frame(), face);
    assert_eq!(scene.frame(), [0]);
    // Its level changes: other bounds.
    scene
        .app
        .world_mut()
        .get_mut::<Aabb>(model)
        .unwrap()
        .half_extents = Vec3A::splat(0.3);
    assert_eq!(scene.frame(), face);
    // It is hidden, and shown again.
    for visibility in [InheritedVisibility::HIDDEN, InheritedVisibility::VISIBLE] {
        scene.app.world_mut().entity_mut(model).insert(visibility);
        assert_eq!(scene.frame(), face);
        assert_eq!(scene.frame(), [0]);
    }
    // It stops casting.
    scene
        .app
        .world_mut()
        .entity_mut(model)
        .insert(NotShadowCaster);
    assert_eq!(scene.frame(), face);
    // The light's own settings.
    let light = scene.lights[0];
    scene
        .app
        .world_mut()
        .get_mut::<PointLight>(light)
        .unwrap()
        .shadow_map_near_z = 0.3;
    assert_eq!(scene.frame(), [ALL_FACES]);
    scene
        .app
        .world_mut()
        .get_mut::<PointLight>(light)
        .unwrap()
        .range += 1.0;
    assert_eq!(scene.frame(), [ALL_FACES]);
    // The size of the maps.
    scene
        .app
        .world_mut()
        .resource_mut::<PointLightShadowMap>()
        .size /= 2;
    assert_eq!(scene.frame(), [ALL_FACES]);
    scene
        .app
        .world_mut()
        .entity_mut(light)
        .insert(RenderLayers::from_layers(&[0, 1]));
    assert_eq!(scene.frame(), [ALL_FACES]);
    assert_eq!(scene.frame(), [0]);
}

#[test]
fn a_face_that_waits_is_drawn_within_a_bound_beside_a_moving_caster() {
    let mut scene = Scene::new(&[Vec3::X * 5.0, Vec3::X * 40.0]);
    // It reaches all six faces of the near light and deforms: they are stale again after every draw.
    let hero = scene.add_crate(Vec3::X * 5.0);
    scene
        .app
        .world_mut()
        .entity_mut(hero)
        .insert(DynamicShadowCaster);
    scene.budget(6);
    let mut far = 0u8;
    // The moving caster takes the whole budget; one still face a frame goes on beside it.
    for _ in 0..6 {
        let frame = scene.frame();
        assert_eq!(frame[0], ALL_FACES);
        assert_eq!(frame[1].count_ones(), 1, "{frame:?}");
        far |= frame[1];
    }
    assert_eq!(far, ALL_FACES);
}

#[test]
fn faces_out_of_view_take_nothing_of_the_budget_and_none_draws_none() {
    let mut scene = Scene::new(&[Vec3::X * 5.0, Vec3::X * 40.0]);
    scene.budget(6);
    scene.look_at(alloc::vec![scene.lights[1]]);
    assert_eq!(scene.frame(), [0, ALL_FACES]);
    scene.budget(0);
    scene.look_at(alloc::vec![scene.lights[0]]);
    for _ in 0..3 {
        assert_eq!(scene.frame(), [0, 0]);
    }
    assert_eq!(scene.stats().faces_waiting, 6);
    scene.budget(6);
    assert_eq!(scene.frame(), [ALL_FACES, 0]);
}

impl Scene {
    /// A spot light at `position` with a range of 10, looking along -Z, in view.
    fn add_spot(&mut self, position: Vec3) -> Entity {
        let light = self
            .app
            .world_mut()
            .spawn((
                SpotLight {
                    range: 10.0,
                    outer_angle: 0.6,
                    inner_angle: 0.4,
                    shadow_maps_enabled: true,
                    ..Default::default()
                },
                KeptShadowMap,
                GlobalTransform::from_translation(position),
                Frustum::default(),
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
}

#[test]
fn a_spot_light_keeps_its_one_map() {
    let mut scene = Scene::new(&[]);
    let light = scene.add_spot(Vec3::ZERO);
    let caster = scene.add_crate(Vec3::new(0.0, 0.0, -5.0));
    assert_eq!(scene.frame(), [1]);
    assert_eq!(scene.frame(), [0]);
    assert_eq!(
        scene.stats(),
        KeptShadowStats {
            faces_drawn: 0,
            faces_kept: 1,
            faces_waiting: 0
        }
    );
    // Out of the cone: at its old place it still counts, after that nothing does.
    scene
        .app
        .world_mut()
        .entity_mut(caster)
        .insert(GlobalTransform::from_xyz(0.0, 0.0, 5.0));
    assert_eq!(scene.frame(), [1]);
    scene
        .app
        .world_mut()
        .entity_mut(caster)
        .insert(GlobalTransform::from_xyz(0.0, 0.0, 6.0));
    assert_eq!(scene.frame(), [0]);
    // Turned to look at it.
    let turned = Transform::from_rotation(bevy_math::Quat::from_rotation_y(core::f32::consts::PI));
    scene
        .app
        .world_mut()
        .entity_mut(light)
        .insert(GlobalTransform::from(turned));
    assert_eq!(scene.frame(), [1]);
    assert_eq!(scene.frame(), [0]);
}

#[test]
fn spot_and_point_lights_have_slots_of_their_own_and_share_the_budget() {
    let mut scene = Scene::new(&[Vec3::X * 5.0]);
    scene.add_spot(Vec3::X * 40.0);
    scene.budget(6);
    assert_eq!(
        (scene.frame(), scene.stats().faces_waiting),
        (alloc::vec![ALL_FACES, 0], 1)
    );
    assert_eq!(scene.frame(), [0, 1]);
    assert_eq!((scene.slot(0), scene.slot(1)), (0, 0));
}
