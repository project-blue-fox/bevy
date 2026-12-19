use super::{
    meshlet_mesh_manager::MeshletMeshManager, raster_bins::MeshletRasterBins, MeshletMesh,
    MeshletMesh3d,
};
use crate::{
    meshlet::asset::MeshletAabb, MeshFlags, MeshTransforms, MeshUniform, PreviousGlobalTransform,
    RenderMaterialInstances, StandInGroup,
};
use bevy_asset::{AssetEvent, AssetServer, Assets, UntypedAssetId};
use bevy_camera::visibility::{InheritedVisibility, RenderLayers};
use bevy_ecs::{
    entity::{Entities, Entity, EntityHashMap},
    message::MessageReader,
    query::Has,
    resource::Resource,
    system::{Local, Query, Res, ResMut, SystemState},
};
use bevy_light::{NotShadowCaster, NotShadowReceiver};
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    material_bind_groups::{MaterialBindingId, RenderMaterialBindings},
    render_resource::{Face, StorageBuffer},
    sync_world::MainEntity,
    MainWorld,
};
use bevy_transform::components::GlobalTransform;
use core::ops::DerefMut;

/// Manages data for each entity with a [`MeshletMesh`].
#[derive(Resource)]
pub struct InstanceManager {
    /// Amount of instances in the scene.
    pub scene_instance_count: u32,
    /// The max BVH depth of any instance in the scene. This is used to control the number of
    /// dependent dispatches emitted for BVH traversal.
    pub max_bvh_depth: u32,

    /// Per-instance [`MainEntity`], [`RenderLayers`], and [`NotShadowCaster`].
    pub instances: Vec<(MainEntity, RenderLayers, bool)>,
    /// Per-instance [`MeshUniform`].
    pub instance_uniforms: StorageBuffer<Vec<MeshUniform>>,
    /// Per-instance model-space AABB.
    pub instance_aabbs: StorageBuffer<Vec<MeshletAabb>>,
    /// Per-instance material ID.
    pub instance_material_ids: StorageBuffer<Vec<u32>>,
    /// Per-instance raster bin (0: opaque, see `raster_bins.rs`).
    pub instance_raster_bins: StorageBuffer<Vec<u32>>,
    /// Per-instance [`StandInGroup`](crate::StandInGroup) (0 for none), resolved per pixel for views
    /// with [`RequestStandInGroups`](crate::RequestStandInGroups).
    pub instance_stand_in_groups: StorageBuffer<Vec<u32>>,
    /// Per-instance index to the root node of the instance's BVH.
    pub instance_bvh_root_nodes: StorageBuffer<Vec<u32>>,
    /// Per-instance world box of the instance's mesh, for invalidating virtual shadow map pages.
    pub instance_world_boxes: Vec<bevy_light::WorldBox>,
    /// Per-view per-instance visibility bit. Used for [`RenderLayers`] and [`NotShadowCaster`] support.
    pub view_instance_visibility: EntityHashMap<StorageBuffer<Vec<u32>>>,

    /// Next material ID available.
    next_material_id: u32,
    /// Map of material asset to material ID.
    material_id_lookup: HashMap<UntypedAssetId, u32>,
    /// Set of material IDs used in the scene.
    material_ids_present_in_scene: HashSet<u32>,
    /// Materials whose pipeline does not cull back faces, found by the material prepare systems,
    /// with the flags their instances get ([`MeshFlags::MESHLET_TWO_SIDED`] or
    /// [`MeshFlags::MESHLET_CULL_FRONT`]).
    material_face_flags: HashMap<UntypedAssetId, MeshFlags>,
}

impl InstanceManager {
    pub fn new() -> Self {
        Self {
            scene_instance_count: 0,
            max_bvh_depth: 0,

            instances: Vec::new(),
            instance_uniforms: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_uniforms"));
                buffer
            },
            instance_aabbs: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_aabbs"));
                buffer
            },
            instance_material_ids: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_material_ids"));
                buffer
            },
            instance_raster_bins: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_raster_bins"));
                buffer
            },
            instance_stand_in_groups: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_stand_in_groups"));
                buffer
            },
            instance_bvh_root_nodes: {
                let mut buffer = StorageBuffer::default();
                buffer.set_label(Some("meshlet_instance_bvh_root_nodes"));
                buffer
            },
            view_instance_visibility: EntityHashMap::default(),
            instance_world_boxes: Vec::new(),

            next_material_id: 0,
            material_id_lookup: HashMap::default(),
            material_ids_present_in_scene: HashSet::default(),
            material_face_flags: HashMap::default(),
        }
    }

    pub fn add_instance(
        &mut self,
        instance: MainEntity,
        root_bvh_node: u32,
        aabb: MeshletAabb,
        bvh_depth: u32,
        transform: &GlobalTransform,
        previous_transform: Option<&PreviousGlobalTransform>,
        render_layers: Option<&RenderLayers>,
        mesh_material_ids: &RenderMaterialInstances,
        render_material_bindings: &RenderMaterialBindings,
        not_shadow_receiver: bool,
        not_shadow_caster: bool,
        stand_in_group: Option<&StandInGroup>,
    ) {
        self.instance_world_boxes
            .push(bevy_light::WorldBox::from_aabb(
                &bevy_camera::primitives::Aabb {
                    center: aabb.center.into(),
                    half_extents: aabb.half_extent.into(),
                },
                transform,
            ));
        // Build a MeshUniform for the instance
        let transform = transform.affine();
        let previous_transform = previous_transform.map(|t| t.0).unwrap_or(transform);
        let mut flags = if not_shadow_receiver {
            MeshFlags::empty()
        } else {
            MeshFlags::SHADOW_RECEIVER
        };
        if transform.matrix3.determinant().is_sign_positive() {
            flags |= MeshFlags::SIGN_DETERMINANT_MODEL_3X3;
        }
        let transforms = MeshTransforms {
            world_from_local: transform.into(),
            previous_world_from_local: previous_transform.into(),
            flags: flags.bits(),
            visibility_range_center: bevy_math::Vec3::ZERO,
        };

        let mesh_material = mesh_material_ids.mesh_material(instance);
        let mesh_material_binding_id = if let Some(mesh_material) = mesh_material {
            render_material_bindings
                .get(&mesh_material)
                .cloned()
                .unwrap_or_default()
        } else {
            // Use a dummy binding ID if the mesh has no material
            MaterialBindingId::default()
        };

        let mesh_uniform = MeshUniform::new(
            &transforms,
            0,
            mesh_material_binding_id.slot,
            None,
            None,
            None,
            None,
            None,
        );

        // Append instance data
        self.instances.push((
            instance,
            render_layers.cloned().unwrap_or(RenderLayers::default()),
            not_shadow_caster,
        ));
        self.instance_uniforms.get_mut().push(mesh_uniform);
        self.instance_aabbs.get_mut().push(aabb);
        self.instance_material_ids.get_mut().push(0);
        self.instance_raster_bins.get_mut().push(0);
        self.instance_stand_in_groups
            .get_mut()
            .push(StandInGroup::gpu_value(stand_in_group));
        self.instance_bvh_root_nodes.get_mut().push(root_bvh_node);

        self.scene_instance_count += 1;
        self.max_bvh_depth = self.max_bvh_depth.max(bvh_depth);
    }

    /// Get the material ID for a [`crate::Material`].
    pub fn get_material_id(&mut self, material_asset_id: UntypedAssetId) -> u32 {
        *self
            .material_id_lookup
            .entry(material_asset_id)
            .or_insert_with(|| {
                self.next_material_id += 1;
                self.next_material_id
            })
    }

    /// Records the cull mode of a material's specialized pipeline, so the meshlet raster passes
    /// keep the faces the standard path keeps. Called every frame by the material prepare systems,
    /// before [`queue_material_meshlet_meshes`]; [`Self::reset`] forgets it.
    pub fn set_material_cull_mode(
        &mut self,
        material_asset_id: UntypedAssetId,
        cull_mode: Option<Face>,
    ) {
        let flags = match cull_mode {
            None => MeshFlags::MESHLET_TWO_SIDED,
            Some(Face::Front) => MeshFlags::MESHLET_CULL_FRONT,
            Some(Face::Back) => return,
        };
        self.material_face_flags.insert(material_asset_id, flags);
    }

    /// One more than the highest material ID handed out this frame (ID 0 is no material).
    pub fn material_id_count(&self) -> u32 {
        self.next_material_id + 1
    }

    pub fn material_present_in_scene(&self, material_id: &u32) -> bool {
        self.material_ids_present_in_scene.contains(material_id)
    }

    pub fn reset(&mut self, entities: &Entities) {
        self.scene_instance_count = 0;
        self.max_bvh_depth = 0;

        self.instances.clear();
        self.instance_uniforms.get_mut().clear();
        self.instance_aabbs.get_mut().clear();
        self.instance_material_ids.get_mut().clear();
        self.instance_raster_bins.get_mut().clear();
        self.instance_stand_in_groups.get_mut().clear();
        self.instance_bvh_root_nodes.get_mut().clear();
        self.instance_world_boxes.clear();
        self.view_instance_visibility
            .retain(|view_entity, _| entities.contains(*view_entity));
        self.view_instance_visibility
            .values_mut()
            .for_each(|b| b.get_mut().clear());

        self.next_material_id = 0;
        self.material_id_lookup.clear();
        self.material_ids_present_in_scene.clear();
        self.material_face_flags.clear();
    }
}

pub fn extract_meshlet_mesh_entities(
    mut meshlet_mesh_manager: ResMut<MeshletMeshManager>,
    mut instance_manager: ResMut<InstanceManager>,
    // TODO: Replace main_world and system_state when Extract<ResMut<Assets<MeshletMesh>>> is possible
    mut main_world: ResMut<MainWorld>,
    mesh_material_ids: Res<RenderMaterialInstances>,
    render_material_bindings: Res<RenderMaterialBindings>,
    mut system_state: Local<
        Option<
            SystemState<(
                Query<(
                    Entity,
                    &MeshletMesh3d,
                    &InheritedVisibility,
                    &GlobalTransform,
                    Option<&PreviousGlobalTransform>,
                    Option<&RenderLayers>,
                    Has<NotShadowReceiver>,
                    Has<NotShadowCaster>,
                    Option<&StandInGroup>,
                )>,
                Res<AssetServer>,
                ResMut<Assets<MeshletMesh>>,
                MessageReader<AssetEvent<MeshletMesh>>,
            )>,
        >,
    >,
    render_entities: &Entities,
) {
    // Get instances query
    if system_state.is_none() {
        *system_state = Some(SystemState::new(&mut main_world));
    }
    let system_state = system_state.as_mut().unwrap();
    let (instances_query, asset_server, mut assets, mut asset_events) =
        system_state.get_mut(&mut main_world).unwrap();

    // Reset per-frame data
    instance_manager.reset(render_entities);

    // Free GPU buffer space for any modified or dropped MeshletMesh assets
    for asset_event in asset_events.read() {
        if let AssetEvent::Unused { id } | AssetEvent::Modified { id } = asset_event {
            meshlet_mesh_manager.remove(id);
        }
    }

    // Iterate over every instance
    // TODO: Switch to change events to not upload every instance every frame.
    for (
        instance,
        meshlet_mesh,
        visibility,
        transform,
        previous_transform,
        render_layers,
        not_shadow_receiver,
        not_shadow_caster,
        stand_in_group,
    ) in &instances_query
    {
        // Skip hidden instances: the meshlet passes draw every instance that is extracted.
        if !visibility.get() {
            continue;
        }

        // Skip instances with an unloaded MeshletMesh asset
        // TODO: This is a semi-expensive check
        if asset_server.is_managed(meshlet_mesh.id())
            && !asset_server.is_loaded_with_dependencies(meshlet_mesh.id())
        {
            continue;
        }

        // Upload the instance's MeshletMesh asset data if not done already done
        let (root_bvh_node, aabb, bvh_depth) =
            meshlet_mesh_manager.queue_upload_if_needed(meshlet_mesh.id(), &mut assets);

        // Add the instance's data to the instance manager
        instance_manager.add_instance(
            instance.into(),
            root_bvh_node,
            aabb,
            bvh_depth,
            transform,
            previous_transform,
            render_layers,
            &mesh_material_ids,
            &render_material_bindings,
            not_shadow_receiver,
            not_shadow_caster,
            stand_in_group,
        );
    }
}

/// The raster bin of an instance whose material has a masked bin (`None` while it is not ready),
/// and its visibility: no meshlet shadow, and no render layer while the bin is not ready.
fn masked_instance_state(
    bin: Option<u32>,
    layers: &mut RenderLayers,
    not_shadow_caster: &mut bool,
) -> u32 {
    *not_shadow_caster = true;
    match bin {
        Some(bin) => bin,
        None => {
            *layers = RenderLayers::none();
            0
        }
    }
}

/// For each entity in the scene, record what material ID its material was assigned in the `prepare_material_meshlet_meshes` systems,
/// and note that the material is used by at least one entity in the scene.
///
/// Also refreshes each instance's material bind group slot. Extraction took it from the material
/// bindings of the previous frame, but preparing a material can move it to another slot (when its
/// textures change, for example as they finish loading). The material pass binds the material's
/// current bind group, and with the old slot it read another material's data, or past the end of
/// the bind group's arrays.
pub fn queue_material_meshlet_meshes(
    mut instance_manager: ResMut<InstanceManager>,
    render_material_instances: Res<RenderMaterialInstances>,
    render_material_bindings: Res<RenderMaterialBindings>,
    raster_bins: Res<MeshletRasterBins>,
) {
    let instance_manager = instance_manager.deref_mut();

    for (i, (instance, layers, not_shadow_caster)) in
        instance_manager.instances.iter_mut().enumerate()
    {
        let Some(material_instance) = render_material_instances.instances.get(instance) else {
            continue;
        };
        // Masked materials rasterize through their bin (`raster_bins.rs`), in the main view only
        // for now: they cast no meshlet shadow. One whose bin is not ready is not drawn at all
        // (no render layer), rather than drawn without its mask.
        if let Some(bin) = raster_bins.material_bins.get(&material_instance.asset_id) {
            let raster_bin = masked_instance_state(*bin, layers, not_shadow_caster);
            instance_manager.instance_raster_bins.get_mut()[i] = raster_bin;
        }
        let uniform = &mut instance_manager.instance_uniforms.get_mut()[i];
        if let Some(binding) = render_material_bindings.get(&material_instance.asset_id) {
            uniform.material_and_lightmap_bind_group_slot =
                (uniform.material_and_lightmap_bind_group_slot & 0xffff_0000)
                    | u32::from(binding.slot);
        }
        // Two-sided materials keep their back faces in the raster passes (and shade them with the
        // flipped normal, `visibility_buffer_resolve`); front-culling ones keep only those.
        if let Some(flags) = instance_manager
            .material_face_flags
            .get(&material_instance.asset_id)
        {
            uniform.flags |= flags.bits();
        }
        if let Some(material_id) = instance_manager
            .material_id_lookup
            .get(&material_instance.asset_id)
        {
            instance_manager
                .material_ids_present_in_scene
                .insert(*material_id);
            instance_manager.instance_material_ids.get_mut()[i] = *material_id;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meshlet::resource_manager::instance_visibility_words;

    fn visible(words: &[u32], index: usize) -> bool {
        words[index / 32] & (1 << (index % 32)) == 0
    }

    #[test]
    fn a_masked_instance_draws_in_the_camera_but_casts_no_meshlet_shadow() {
        let mut layers = RenderLayers::default();
        let mut not_shadow_caster = false;
        assert_eq!(
            masked_instance_state(Some(2), &mut layers, &mut not_shadow_caster),
            2
        );
        let instances = [(
            MainEntity::from(Entity::PLACEHOLDER),
            layers,
            not_shadow_caster,
        )];
        let camera = instance_visibility_words(&instances, &RenderLayers::default(), false);
        let shadow = instance_visibility_words(&instances, &RenderLayers::default(), true);
        assert!(visible(&camera, 0));
        assert!(!visible(&shadow, 0));
    }

    #[test]
    fn a_masked_instance_whose_bin_is_not_ready_is_not_drawn() {
        let mut layers = RenderLayers::default();
        let mut not_shadow_caster = false;
        assert_eq!(
            masked_instance_state(None, &mut layers, &mut not_shadow_caster),
            0
        );
        let instances = [(
            MainEntity::from(Entity::PLACEHOLDER),
            layers,
            not_shadow_caster,
        )];
        let camera = instance_visibility_words(&instances, &RenderLayers::default(), false);
        assert!(!visible(&camera, 0), "drawn without its mask");
    }
}
