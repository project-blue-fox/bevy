//! Point lights that keep their shadow maps ([`KeptShadowMap`]).
//!
//! Without the marker a point light's cube is redrawn every frame into a layer that follows the
//! light's place in this frame's light list. With it the light gets a fixed slot in the cube array
//! and a face is redrawn only when something in its reach changed: the light moved, its near plane,
//! range or layers changed, the map size changed, or a shadow caster in the face's frustum spawned,
//! left, moved or changed ([`ShadowCasterChanges`]). Colour and intensity do not count, so a
//! flickering flame redraws nothing.
//!
//! [`PointShadowFaceBudget`] bounds the faces drawn in one frame; a stale face that has to wait shows
//! its old map.
//!
//! Casters that deform without moving (skinned, morphed, [`DynamicShadowCaster`]) count as changed
//! in every frame. Casters animated only in a shader (wind) count as still and keep the pose of the
//! last redraw. Changes to a caster's material are not seen.

use alloc::{sync::Arc, vec::Vec};
use core::any::TypeId;

use bevy_camera::{
    primitives::{Aabb, CubemapFrusta},
    visibility::{InheritedVisibility, RenderLayers, VisibleEntities},
};
use bevy_ecs::{entity::EntityHashMap, prelude::*};
use bevy_math::{Affine3A, Vec3A};
use bevy_mesh::{morph::MeshMorphWeights, skinning::SkinnedMesh};
use bevy_platform::sync::Mutex;
use bevy_reflect::prelude::*;
use bevy_transform::components::GlobalTransform;

use crate::{
    cluster::ClusterVisibilityClass, DynamicShadowCaster, NotShadowCaster, PointLight,
    PointLightShadowMap, ShadowCasterChanges, WorldBox,
};

/// All six faces of a cube.
pub const ALL_FACES: u8 = 0b11_1111;

/// Marks a [`PointLight`] that keeps its shadow map while nothing in its reach changes. See the
/// [module docs](self). The light also needs [`PointLight::shadow_maps_enabled`], and only the first
/// [`PointShadowSlots`] such lights cast.
#[derive(Component, Reflect, Clone, Copy, Debug, Default, PartialEq)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct KeptShadowMap;

/// How many lights with [`KeptShadowMap`] can cast at once. The cube array has room for this many
/// from the start (6 layers of [`PointLightShadowMap::size`] squared each), so that a light that
/// comes or goes leaves the others' maps where they are.
#[derive(Resource, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Resource, Default, Clone, PartialEq)]
pub struct PointShadowSlots(pub u32);

impl Default for PointShadowSlots {
    fn default() -> Self {
        Self(8)
    }
}

/// The most faces of kept maps drawn in one frame. A stale face that does not fit keeps its old map
/// and waits: the lights that look largest from the camera go first, and a face that has waited
/// [`Self::PATIENCE`] frames goes before all others. Without a limit (the default) every stale face
/// of a light in view is drawn at once.
#[derive(Resource, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Resource, Default, Clone, PartialEq)]
pub struct PointShadowFaceBudget(pub u32);

impl PointShadowFaceBudget {
    /// Frames a stale face of a light in view waits before it goes before every younger one.
    pub const PATIENCE: u32 = 8;
}

impl Default for PointShadowFaceBudget {
    fn default() -> Self {
        Self(u32::MAX)
    }
}

/// Written by [`update_kept_point_shadows`] on every light that keeps its map.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq)]
pub struct PointShadowFaces {
    /// The light's cube in the shadow map array; [`Self::NO_SLOT`] while all slots are taken (the
    /// light then casts no shadow).
    pub slot: u32,
    /// The faces to draw this frame, bit `i` for face `i`.
    pub draw: u8,
}

impl PointShadowFaces {
    /// The `slot` of a light without one.
    pub const NO_SLOT: u32 = u32::MAX;
}

/// Counters of the last frame, over all lights with [`KeptShadowMap`] that cast.
#[derive(Resource, Reflect, Clone, Copy, Debug, Default, PartialEq)]
#[reflect(Resource, Default, Clone, PartialEq)]
pub struct KeptShadowStats {
    /// Faces drawn this frame.
    pub faces_drawn: u32,
    /// Faces whose kept map is used.
    pub faces_kept: u32,
    /// Faces that need a draw but get none: their light lights nothing in view or has no slot, or
    /// the frame's budget is used up.
    pub faces_waiting: u32,
}

/// Faces the render world asks to have drawn again, because their map is lost or was drawn before
/// all it needs was ready. Shared by both worlds, keyed by the light's main world entity.
#[derive(Resource, Clone, Default)]
pub struct PointShadowRedraws(Arc<Mutex<Vec<(Entity, u8)>>>);

impl PointShadowRedraws {
    /// Asks for `faces` of `light` to be drawn again.
    pub fn push(&self, light: Entity, faces: u8) {
        self.0.lock().unwrap().push((light, faces));
    }
}

/// What a kept map depends on besides the casters.
#[derive(Clone, Copy, PartialEq)]
struct LightState {
    position: Vec3A,
    near_z: f32,
    range: f32,
    layers: u64,
    map_size: usize,
}

struct KeptLight {
    slot: u32,
    state: Option<LightState>,
    dirty: u8,
    /// Frames each stale face has waited for the budget.
    waited: [u32; 6],
}

/// The slots and the state of every light that keeps its map.
#[derive(Resource, Default)]
pub struct KeptPointShadows(EntityHashMap<KeptLight>);

/// The faces of `frusta` (a light at `position` with `range`) that `world_box` reaches.
pub fn faces_touched(
    frusta: &CubemapFrusta,
    position: Vec3A,
    range: f32,
    world_box: &WorldBox,
) -> u8 {
    let nearest = position.clamp(world_box.min, world_box.max);
    if nearest.distance_squared(position) > range * range {
        return 0;
    }
    let aabb = Aabb {
        center: (world_box.min + world_box.max) * 0.5,
        half_extents: (world_box.max - world_box.min) * 0.5,
    };
    frusta
        .iter()
        .enumerate()
        .filter(|(_, frustum)| frustum.intersects_obb(&aabb, &Affine3A::IDENTITY, true, true))
        .fold(0, |faces, (face, _)| faces | 1 << face)
}

/// A stale face that could be drawn this frame.
struct Candidate {
    light: Entity,
    face: usize,
    /// Frames it has waited, if it has waited long enough to go first; else 0.
    overdue: u32,
    /// How large the light looks from the camera.
    score: f32,
}

/// How large the lit ball of a light with `range` at `position` looks from the nearest of `cameras`.
fn light_score(position: Vec3A, range: f32, cameras: &[Vec3A]) -> f32 {
    let distance_squared = cameras
        .iter()
        .map(|camera| camera.distance_squared(position))
        .reduce(f32::min)
        .unwrap_or(0.0);
    range * range / distance_squared.max(1.0)
}

/// Gives lights with [`KeptShadowMap`] their slots and decides which faces are drawn this frame.
pub fn update_kept_point_shadows(
    mut commands: Commands,
    mut kept: ResMut<KeptPointShadows>,
    mut stats: ResMut<KeptShadowStats>,
    slots: Res<PointShadowSlots>,
    map: Res<PointLightShadowMap>,
    changes: Res<ShadowCasterChanges>,
    redraws: Res<PointShadowRedraws>,
    budget: Res<PointShadowFaceBudget>,
    views: Query<(&VisibleEntities, Option<&GlobalTransform>)>,
    lights: Query<
        (
            Entity,
            &PointLight,
            &GlobalTransform,
            &CubemapFrusta,
            Option<&RenderLayers>,
        ),
        With<KeptShadowMap>,
    >,
    old_faces: Query<Entity, With<PointShadowFaces>>,
    mut faces: Query<&mut PointShadowFaces>,
    deforming: Query<
        (&Aabb, &GlobalTransform, &InheritedVisibility),
        (
            Or<(
                With<SkinnedMesh>,
                With<MeshMorphWeights>,
                With<DynamicShadowCaster>,
            )>,
            Without<NotShadowCaster>,
        ),
    >,
) {
    let casting = |entity: Entity| {
        lights
            .get(entity)
            .is_ok_and(|(_, light, ..)| light.shadow_maps_enabled)
    };
    kept.0.retain(|&entity, _| casting(entity));
    for entity in &old_faces {
        if !casting(entity) {
            commands.entity(entity).remove::<PointShadowFaces>();
        }
    }

    // The lights `check_point_light_mesh_visibility` looks at: only their casters are collected.
    let mut in_view = bevy_ecs::entity::EntityHashSet::default();
    let mut cameras: Vec<Vec3A> = Vec::new();
    for (view, transform) in &views {
        let lights = view.get(TypeId::of::<ClusterVisibilityClass>());
        if lights.is_empty() {
            continue;
        }
        in_view.extend(lights.iter().copied());
        cameras.extend(transform.map(GlobalTransform::translation_vec3a));
    }

    let capacity = slots.0;
    for light in kept.0.values_mut() {
        if light.slot >= capacity {
            light.slot = PointShadowFaces::NO_SLOT;
        }
    }
    let mut waiting: Vec<Entity> = lights
        .iter()
        .filter(|(entity, light, ..)| {
            light.shadow_maps_enabled
                && kept
                    .0
                    .get(entity)
                    .is_none_or(|k| k.slot == PointShadowFaces::NO_SLOT)
        })
        .map(|(entity, ..)| entity)
        .collect();
    waiting.sort_unstable_by_key(|entity| entity.index_u32());
    for entity in waiting {
        let taken: Vec<u32> = kept.0.values().map(|k| k.slot).collect();
        let slot = (0..capacity)
            .find(|slot| !taken.contains(slot))
            .or_else(|| {
                // Take one from a light that lights nothing in view, if this one does.
                if !in_view.contains(&entity) {
                    return None;
                }
                let (&victim, _) = kept
                    .0
                    .iter()
                    .filter(|(other, k)| {
                        k.slot != PointShadowFaces::NO_SLOT && !in_view.contains(*other)
                    })
                    .min_by_key(|(other, _)| **other)?;
                let victim = kept.0.get_mut(&victim)?;
                victim.state = None;
                Some(core::mem::replace(
                    &mut victim.slot,
                    PointShadowFaces::NO_SLOT,
                ))
            })
            .unwrap_or(PointShadowFaces::NO_SLOT);
        let light = kept.0.entry(entity).or_insert(KeptLight {
            slot,
            state: None,
            dirty: ALL_FACES,
            waited: [0; 6],
        });
        light.slot = slot;
        light.state = None;
    }

    let redraws = core::mem::take(&mut *redraws.0.lock().unwrap());
    for (entity, asked) in redraws {
        if let Some(light) = kept.0.get_mut(&entity) {
            light.dirty |= asked;
        }
    }

    let deforming: Vec<WorldBox> = if kept.0.is_empty() {
        Vec::new()
    } else {
        deforming
            .iter()
            .filter(|(_, _, visibility)| visibility.get())
            .map(|(aabb, transform, _)| WorldBox::from_aabb(aabb, transform))
            .collect()
    };

    let mut candidates: Vec<Candidate> = Vec::new();
    for (&entity, light) in &mut kept.0 {
        let Ok((_, point_light, transform, frusta, layers)) = lights.get(entity) else {
            continue;
        };
        let state = LightState {
            position: transform.translation_vec3a(),
            near_z: point_light.shadow_map_near_z,
            range: point_light.range,
            layers: layers_key(layers),
            map_size: map.size,
        };
        if light.state != Some(state) {
            light.state = Some(state);
            light.dirty = ALL_FACES;
        }
        for world_box in changes.boxes.iter().chain(&deforming) {
            if light.dirty == ALL_FACES {
                break;
            }
            light.dirty |= faces_touched(frusta, state.position, state.range, world_box);
        }

        if light.slot != PointShadowFaces::NO_SLOT && in_view.contains(&entity) {
            let score = light_score(state.position, state.range, &cameras);
            for face in 0..6 {
                if light.dirty & (1 << face) != 0 {
                    let waited = light.waited[face];
                    candidates.push(Candidate {
                        light: entity,
                        face,
                        overdue: if waited >= PointShadowFaceBudget::PATIENCE {
                            waited
                        } else {
                            0
                        },
                        score,
                    });
                }
            }
        }
    }

    // Those that have waited longest first, then those of the lights that look largest. Faces of
    // one light stay together: a map is shown only once all six are drawn.
    candidates.sort_unstable_by(|a, b| {
        b.overdue
            .cmp(&a.overdue)
            .then(b.score.total_cmp(&a.score))
            .then(a.light.cmp(&b.light))
            .then(a.face.cmp(&b.face))
    });
    let mut drawn = EntityHashMap::<u8>::default();
    for (index, candidate) in candidates.iter().enumerate() {
        let Some(light) = kept.0.get_mut(&candidate.light) else {
            continue;
        };
        if index < budget.0 as usize {
            *drawn.entry(candidate.light).or_default() |= 1 << candidate.face;
            light.dirty &= !(1 << candidate.face);
            light.waited[candidate.face] = 0;
        } else {
            light.waited[candidate.face] = light.waited[candidate.face].saturating_add(1);
        }
    }

    *stats = KeptShadowStats::default();
    for (&entity, light) in &kept.0 {
        if !lights.contains(entity) {
            continue;
        }
        let draw = drawn.get(&entity).copied().unwrap_or(0);
        stats.faces_drawn += draw.count_ones();
        stats.faces_waiting += light.dirty.count_ones();
        stats.faces_kept += 6 - draw.count_ones() - light.dirty.count_ones();

        let now = PointShadowFaces {
            slot: light.slot,
            draw,
        };
        match faces.get_mut(entity) {
            Ok(mut faces) => {
                faces.set_if_neq(now);
            }
            Err(_) => {
                commands.entity(entity).insert(now);
            }
        }
    }
}

/// A short key of a light's render layers; only compared for equality.
fn layers_key(layers: Option<&RenderLayers>) -> u64 {
    let default = RenderLayers::default();
    layers.unwrap_or(&default).iter().fold(0u64, |key, layer| {
        key.wrapping_mul(131).wrapping_add(layer as u64 + 1)
    })
}

#[cfg(test)]
mod tests;
