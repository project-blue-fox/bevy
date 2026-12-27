//! The band pass against a pass over every ranged caster in every frame.

extern crate std;

use alloc::vec::Vec;
use std::{eprintln, time::Instant};

use bevy_camera::{
    primitives::Aabb,
    visibility::{InheritedVisibility, VisibilityRange},
    Camera,
};
use bevy_ecs::{
    entity::{EntityHashMap, EntityHashSet},
    entity_disabling::Disabled,
    schedule::{ScheduleLabel, SingleThreadedExecutor},
};
use bevy_math::{Quat, Vec3, Vec3A};
use bevy_mesh::{morph::MeshMorphWeights, skinning::SkinnedMesh, Mesh3d};
use bevy_transform::components::{GlobalTransform, Transform};

use super::{bands::LOOKS, *};

/// What [`full_pass`] remembers per caster between frames.
#[derive(Default)]
struct FullPassRecord {
    casting: EntityHashMap<(WorldBox, bool)>,
    bands: EntityHashMap<u32>,
}

/// [`collect_shadow_caster_changes`] with the band of every ranged caster computed in every frame: what the
/// system has to report.
fn full_pass(
    mut changes: ResMut<ShadowCasterChanges>,
    mut record: Local<FullPassRecord>,
    changed: Query<
        Entity,
        (
            With<Aabb>,
            Or<(
                Changed<GlobalTransform>,
                Changed<Aabb>,
                Changed<InheritedVisibility>,
                Changed<Mesh3d>,
                Added<VisibilityRange>,
                Added<NotShadowCaster>,
                Added<DynamicShadowCaster>,
            )>,
        ),
    >,
    range_changed: Query<Entity, (With<Aabb>, Changed<VisibilityRange>)>,
    casters: Query<(
        &GlobalTransform,
        &Aabb,
        Option<&InheritedVisibility>,
        Option<&VisibilityRange>,
        Has<NotShadowCaster>,
        (
            Has<SkinnedMesh>,
            Has<MeshMorphWeights>,
            Has<DynamicShadowCaster>,
            Has<AnimatedShadowCaster>,
        ),
    )>,
    mut stopped_hiding: RemovedComponents<NotShadowCaster>,
    mut no_longer_dynamic: RemovedComponents<DynamicShadowCaster>,
    mut removed: RemovedComponents<Aabb>,
    ranged: Query<(Entity, &GlobalTransform, &Aabb, &VisibilityRange), Without<NotShadowCaster>>,
    cameras: Query<(&Camera, &GlobalTransform)>,
) {
    changes.boxes.clear();
    changes.dynamic_boxes.clear();
    let FullPassRecord { casting, bands } = &mut *record;
    let eyes = eyes(&cameras);

    // Casters whose components changed (moved, shown or hidden, new mesh, shadow casting turned
    // on or off, removed); others only enter `todo` through their visibility range below.
    let mut component_changed: EntityHashSet = changed.iter().collect();
    component_changed.extend(stopped_hiding.read());
    component_changed.extend(no_longer_dynamic.read());
    component_changed.extend(removed.read());
    // A range that replaced another on an otherwise unchanged caster is judged by its band below,
    // as a camera move is. A caster without a band yet (it had no range or did not cast) changed.
    component_changed.extend(
        range_changed
            .iter()
            .filter(|entity| !bands.contains_key(entity)),
    );
    let mut todo = component_changed.clone();

    // Visibility ranges switch with the camera's distance, not with a component change.
    for (entity, transform, aabb, range) in &ranged {
        let position = range_position(range, transform, aabb);
        let key = eyes.iter().enumerate().fold(0u32, |key, (i, eye)| {
            key | band(range, eye.distance(position)) << (3 * i)
        });
        let Some(old) = bands.insert(entity, key) else {
            continue;
        };
        let switched =
            (0..eyes.len()).any(|i| band_step_switches((old >> (3 * i)) & 7, (key >> (3 * i)) & 7));
        if switched {
            changes.boxes.push(WorldBox::from_aabb(aabb, transform));
        }
        // Entering or leaving the range changes whether the caster counts.
        if old != key {
            todo.insert(entity);
        }
    }
    bands.retain(|entity, _| ranged.contains(*entity));

    for entity in todo {
        // `classify_animated_shadow_casters` reports the box itself when it switches a caster.
        let mut reports_switches = false;
        let now = casters.get(entity).ok().and_then(
            |(
                transform,
                aabb,
                visibility,
                range,
                not_caster,
                (skinned, morphed, dynamic, animated),
            )| {
                reports_switches = animated;
                let casts = !not_caster
                    && visibility.is_none_or(|v| v.get())
                    && range.is_none_or(|range| {
                        in_range(range, range_position(range, transform, aabb), &eyes)
                    });
                casts.then(|| {
                    (
                        WorldBox::from_aabb(aabb, transform),
                        skinned || morphed || dynamic,
                    )
                })
            },
        );
        let before = match now {
            Some(b) => casting.insert(entity, b),
            None => casting.remove(&entity),
        };
        if before == now || reports_switches && before.map(|b| b.0) == now.map(|b| b.0) {
            continue;
        }
        // A caster that starts or stops counting only through its range does so while fully
        // dithered out: no step in its shadow. Every other difference is one.
        if !component_changed.contains(&entity) && before.is_some() != now.is_some() {
            continue;
        }
        for changed in before.into_iter().chain(now) {
            changes.push(changed);
        }
    }
}

/// The same walk on every machine.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn within(&mut self, low: f32, high: f32) -> f32 {
        low + (high - low) * (self.next() >> 40) as f32 / (1u64 << 24) as f32
    }

    fn spot(&mut self, half: f32) -> Vec3 {
        Vec3::new(
            self.within(-half, half),
            self.within(0.0, 5.0),
            self.within(-half, half),
        )
    }
}

/// The ranges of a model's level meshes: where each hands over to the next, with a cross-fade.
const LEVELS: [(f32, f32); 5] = [
    (0.0, 0.0),
    (18.0, 20.0),
    (45.0, 50.0),
    (108.0, 120.0),
    (270.0, 300.0),
];

fn level_range(level: usize, scale: f32) -> VisibilityRange {
    let margin = |(start, end): (f32, f32)| start * scale..end * scale;
    VisibilityRange {
        start_margin: margin(LEVELS[level]),
        end_margin: margin(LEVELS[level + 1]),
        use_aabb: true,
    }
}

/// Models of four level meshes each over a square kilometre, and a camera in the middle.
fn forest(casters: usize) -> (World, Entity) {
    let mut world = World::new();
    world.init_resource::<ShadowCasterChanges>();
    let camera = world
        .spawn((Camera::default(), GlobalTransform::IDENTITY))
        .id();
    let mut random = Random(1);
    for _ in 0..casters / 4 {
        let place = Transform::from_translation(random.spot(500.0))
            .with_rotation(Quat::from_rotation_y(random.within(0.0, 6.0)));
        let scale = random.within(0.5, 1.5);
        for level in 0..4 {
            world.spawn((
                GlobalTransform::from(place),
                Aabb {
                    center: Vec3A::new(0.1 * level as f32, 4.0, 0.0),
                    half_extents: Vec3A::new(2.0, 4.0, 2.0),
                },
                InheritedVisibility::VISIBLE,
                Mesh3d::default(),
                level_range(level, scale),
            ));
        }
    }
    (world, camera)
}

/// Schedules with one system each, run one after the other on the same world as a frame does.
struct Runner(Vec<Schedule>);

impl Runner {
    fn new() -> Self {
        let schedule = |systems: ScheduleConfigs| {
            let mut schedule = Schedule::new(Frame);
            schedule.set_executor(SingleThreadedExecutor::new());
            schedule.add_systems(systems);
            schedule
        };
        Self(alloc::vec![
            schedule(full_pass.into_configs()),
            schedule(collect_shadow_caster_changes.into_configs()),
        ])
    }

    /// One frame of both systems: the boxes the full pass reports and those the system reports, in an order
    /// that does not depend on the hash maps, and how many bands the system computed.
    fn frame(&mut self, world: &mut World) -> ([Vec<[u32; 7]>; 2], usize) {
        let before = LOOKS.get();
        let boxes = [0, 1].map(|i| {
            self.0[i].run(world);
            let changes = world.resource::<ShadowCasterChanges>();
            let row = |b: &WorldBox, dynamic: u32| {
                let ([a, b, c], [d, e, f]) = (b.min.to_array(), b.max.to_array());
                [
                    dynamic,
                    a.to_bits(),
                    b.to_bits(),
                    c.to_bits(),
                    d.to_bits(),
                    e.to_bits(),
                    f.to_bits(),
                ]
            };
            let mut rows: Vec<[u32; 7]> = changes.boxes.iter().map(|b| row(b, 0)).collect();
            rows.extend(changes.dynamic_boxes.iter().map(|b| row(b, 1)));
            rows.sort_unstable();
            rows
        });
        world.clear_trackers();
        (boxes, LOOKS.get() - before)
    }
}

type ScheduleConfigs = bevy_ecs::schedule::ScheduleConfigs<bevy_ecs::system::ScheduleSystem>;

/// A range with random margins, some of them abrupt.
fn random_range(random: &mut Random) -> VisibilityRange {
    let mut margin = |low: f32, high: f32| {
        let start = random.within(low, high);
        let width = if random.below(2) == 0 {
            0.0
        } else {
            random.within(0.0, 8.0)
        };
        start..start + width
    };
    VisibilityRange {
        start_margin: margin(0.0, 40.0),
        end_margin: margin(50.0, 120.0),
        use_aabb: margin(0.0, 1.0).start < 0.5,
    }
}

fn random_place(random: &mut Random) -> GlobalTransform {
    GlobalTransform::from(
        Transform::from_translation(random.spot(120.0))
            .with_rotation(Quat::from_rotation_y(random.within(0.0, 6.0))),
    )
}

/// One random change of one random caster.
fn change_a_caster(world: &mut World, casters: &mut Vec<Entity>, random: &mut Random) {
    let index = random.below(casters.len());
    let mut caster = world.entity_mut(casters[index]);
    match random.below(10) {
        0 => {
            caster.despawn();
            casters.swap_remove(index);
        }
        1 | 2 => {
            let (place, range) = (random_place(random), random_range(random));
            let aabb = Aabb {
                center: Vec3A::new(random.within(-3.0, 3.0), 2.0, 0.0),
                half_extents: Vec3A::ONE,
            };
            let parts = (place, aabb, range, InheritedVisibility::VISIBLE);
            casters.push(world.spawn(parts).id());
        }
        3 | 4 => {
            caster.insert(random_place(random));
        }
        5 | 6 => {
            caster.insert(random_range(random));
        }
        7 if caster.contains::<VisibilityRange>() => {
            caster.remove::<VisibilityRange>();
        }
        8 if caster.contains::<NotShadowCaster>() => {
            caster.remove::<NotShadowCaster>();
        }
        8 => {
            caster.insert(NotShadowCaster);
        }
        _ if caster.contains::<Aabb>() => {
            caster.remove::<Aabb>();
        }
        _ => {
            caster.insert(Aabb {
                center: Vec3A::ZERO,
                half_extents: Vec3A::ONE,
            });
        }
    }
}

#[test]
fn a_random_walk_reports_what_the_full_pass_reports() {
    let (mut reported, mut looks, mut casters_seen) = (0, 0, 0);
    for seed in 0..12 {
        let mut random = Random(seed);
        let mut world = World::new();
        world.init_resource::<ShadowCasterChanges>();
        let mut casters: Vec<Entity> = (0..400)
            .map(|_| {
                let (place, range) = (random_place(&mut random), random_range(&mut random));
                let aabb = Aabb {
                    center: Vec3A::new(0.0, 2.0, 0.0),
                    half_extents: Vec3A::ONE,
                };
                world
                    .spawn((place, aabb, range, InheritedVisibility::VISIBLE))
                    .id()
            })
            .collect();
        let mut at = [Vec3::ZERO, Vec3::new(30.0, 20.0, 0.0)];
        let eyes = at.map(|at| {
            world
                .spawn((Camera::default(), GlobalTransform::from_translation(at)))
                .id()
        });
        let mut runner = Runner::new();
        let mut speed = 0.0;
        for frame in 0..1500 {
            if frame % 50 == 0 {
                speed = [0.0, 0.0, 0.025, 0.2, 1.0, 6.0][random.below(6)];
            }
            for (eye, at) in eyes.iter().zip(&mut at) {
                *at += random.spot(1.0).normalize_or_zero() * speed + Vec3::X * 0.5 * speed;
                // Back to where the casters are, and a jump now and then.
                if at.length() > 150.0 || random.below(400) == 0 {
                    *at = random.spot(100.0);
                }
                world
                    .entity_mut(*eye)
                    .insert(GlobalTransform::from_translation(*at));
            }
            if random.below(200) == 0 {
                let mut eye = world.entity_mut(eyes[1]);
                let mut camera = eye.get_mut::<Camera>().unwrap();
                camera.is_active = !camera.is_active;
            }
            if random.below(3) == 0 {
                change_a_caster(&mut world, &mut casters, &mut random);
            }
            // Now and then nothing needs the changes for some frames and the systems do not run.
            if frame % 300 > 292 {
                world.clear_trackers();
                continue;
            }
            let ([expected, got], looked) = runner.frame(&mut world);
            assert_eq!(got, expected, "seed {seed}, frame {frame}, speed {speed}");
            reported += got.len();
            looks += looked;
            casters_seen += casters.len();
        }
    }
    assert!(reported > 5000, "the walk crosses margins: {reported}");
    assert!(
        looks < casters_seen / 5,
        "{looks} looks for {casters_seen} casters and frames"
    );
}

#[test]
fn a_still_camera_looks_at_what_changed_only() {
    let (mut world, camera) = forest(400);
    let mut runner = Runner::new();
    let mut looks = |world: &mut World| runner.frame(world).1;
    looks(&mut world);
    assert_eq!(looks(&mut world), 0);

    let mut query = world.query_filtered::<Entity, With<VisibilityRange>>();
    let casters: Vec<Entity> = query.iter(&world).take(6).collect();
    world
        .entity_mut(casters[0])
        .insert(GlobalTransform::IDENTITY);
    assert!((1..=2).contains(&looks(&mut world)), "moved");
    world.entity_mut(casters[1]).insert(level_range(3, 2.0));
    assert!((1..=2).contains(&looks(&mut world)), "another range");
    // One that left without being forgotten would make the system look at all of them.
    world.entity_mut(casters[2]).despawn();
    assert_eq!(looks(&mut world), 0, "despawned");
    world.entity_mut(casters[3]).remove::<VisibilityRange>();
    assert_eq!(looks(&mut world), 0, "without a range");
    world.entity_mut(casters[4]).insert(NotShadowCaster);
    assert_eq!(looks(&mut world), 0, "no caster any more");
    world.entity_mut(casters[4]).remove::<NotShadowCaster>();
    assert_eq!(looks(&mut world), 1, "a caster again");
    world.entity_mut(casters[5]).remove::<GlobalTransform>();
    assert_eq!(looks(&mut world), 0, "without a place");

    // Disabling is not seen as a change of any of its components.
    world.entity_mut(casters[0]).insert(Disabled);
    assert!(looks(&mut world) > 300);
    assert_eq!(looks(&mut world), 0);

    world
        .entity_mut(camera)
        .insert(GlobalTransform::from_xyz(0.025, 0.0, 0.0));
    assert!(looks(&mut world) < 20, "a step of a walk");
}

#[test]
fn changes_from_before_a_pause_are_not_lost() {
    let (mut world, _) = forest(400);
    let mut runner = Runner::new();
    let mut query = world.query_filtered::<Entity, With<VisibilityRange>>();
    let casters: Vec<Entity> = query.iter(&world).take(2).collect();
    world.entity_mut(casters[0]).insert(NotShadowCaster);
    runner.frame(&mut world);
    assert_eq!(runner.frame(&mut world).1, 0);
    // No light needs the changes, the systems do not run and the removals are gone when they do again. One
    // caster left and one joined, so the number of casters tells nothing.
    world.entity_mut(casters[0]).remove::<NotShadowCaster>();
    world.entity_mut(casters[1]).despawn();
    (0..3).for_each(|_| world.clear_trackers());
    assert_eq!(runner.frame(&mut world).1, 399);
    assert_eq!(runner.frame(&mut world).1, 0);
}

/// Median, 95th percentile and slowest time in milliseconds of `frames` runs of `system`, with the camera
/// moving `step` metres per frame.
fn time<M>(
    system: impl IntoScheduleConfigs<bevy_ecs::system::ScheduleSystem, M>,
    casters: usize,
    step: f32,
    cold: bool,
) -> [f64; 3] {
    let (mut world, camera) = forest(casters);
    let mut schedule = Schedule::new(Frame);
    schedule.set_executor(SingleThreadedExecutor::new());
    schedule.add_systems(system);
    let mut times = Vec::new();
    // What the rest of a frame leaves of the processor's caches: nothing.
    let mut rest = alloc::vec![0u64; if cold { 8 << 20 } else { 0 }];
    for frame in 0..620 {
        let at = step * frame as f32;
        world
            .entity_mut(camera)
            .insert(GlobalTransform::from_xyz(at * 0.8, 2.0, at * 0.6));
        rest.iter_mut().for_each(|word| *word += 1);
        core::hint::black_box(&mut rest);
        let start = Instant::now();
        schedule.run(&mut world);
        // The first frames fill the record.
        if frame >= 20 {
            times.push(start.elapsed().as_secs_f64() * 1000.0);
        }
        world.clear_trackers();
    }
    times.sort_by(f64::total_cmp);
    [times[300], times[570], times[599]]
}

#[derive(ScheduleLabel, Clone, Debug, PartialEq, Eq, Hash)]
struct Frame;

/// `cargo test --release -p bevy_light -- --ignored --nocapture times_of_the_band_pass`
#[test]
#[ignore = "prints times, checks nothing"]
#[expect(clippy::print_stderr, reason = "the times are what this test is for")]
fn times_of_the_band_pass() {
    let ways = [
        ("still", 0.0),
        ("walking", 1.5),
        ("riding", 12.0),
        ("flying", 60.0),
        ("jumping", 90_000.0),
    ];
    for casters in [10_000, 100_000] {
        for cold in [false, true] {
            for (name, speed) in ways {
                for round in 0..3 {
                    let step = speed / 60.0;
                    let full = time(full_pass, casters, step, cold);
                    let system = time(collect_shadow_caster_changes, casters, step, cold);
                    let caches = if cold { "cold" } else { "warm" };
                    eprintln!(
                        "{casters:>7} {caches} {name:<8} round {round}: full pass {full:.3?} ms, system {system:.3?} ms"
                    );
                }
            }
        }
    }
}
