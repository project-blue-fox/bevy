//! Raster bins for masked materials (Nanite's programmable raster bins).
//!
//! Bin 0 is the opaque path: the software and hardware rasters as they are. Every material whose
//! type has a mask shader ([`Material::meshlet_mesh_mask_shader`]) and whose alpha mode is
//! [`AlphaMode::Mask`] gets a masked bin: a hardware raster pipeline (the meshlet vertex stage, the
//! type's mask shader as the fragment stage), a software raster pipeline (the mask shader's compute
//! entry point `rasterize_masked_cluster`) and the material's bind group. Materials of one type that
//! share a bind group (bindless slabs) share a bin. The cluster cull sorts the masked clusters per bin
//! into the software and the hardware raster by the opaque clusters' size test, `raster_bins.wesl`
//! gives every bin a range of the raster cluster list per raster, and the raster passes draw each
//! bin with its pipelines and bind group after the opaque clusters.
//!
//! Masked clusters are drawn in the main view only: masked instances cast no meshlet shadow yet, and
//! an instance whose bin is not ready (a pipeline still compiling, bind group not prepared) is not
//! drawn at all, rather than drawn without its mask.

use super::{pipelines::MeshletPipelines, resource_manager::ResourceManager, InstanceManager};
use crate::*;
use bevy_asset::UntypedAssetId;
use bevy_ecs::{
    resource::Resource,
    system::{Local, Res, ResMut},
};
use bevy_material::{
    key::{ErasedMaterialPipelineKey, ErasedMeshPipelineKey},
    MaterialProperties,
};
use bevy_mesh::MeshVertexBufferLayouts;
use bevy_platform::collections::{HashMap, HashSet};
use bevy_render::{
    erased_render_asset::ErasedRenderAssets, material_bind_groups::MaterialBindGroupAllocators,
    render_resource::*,
};
use bevy_shader::ShaderDefVal;
use core::hash::Hash;

/// The masked raster bins of this frame, see the [module docs](self).
#[derive(Resource, Default)]
pub struct MeshletRasterBins {
    /// The masked bins: bin `i + 1` is `bins[i]`.
    pub(crate) bins: Vec<MeshletRasterBin>,
    /// The bin of each masked material in the scene, `None` while it cannot be drawn yet.
    pub(crate) material_bins: HashMap<UntypedAssetId, Option<u32>>,
}

/// One masked raster bin: its pipelines and the material bind group it draws with.
pub(crate) struct MeshletRasterBin {
    /// The hardware raster (the mask shader's fragment stage).
    pub(crate) pipeline: CachedRenderPipelineId,
    /// The software raster (the mask shader's `rasterize_masked_cluster`).
    pub(crate) software_pipeline: CachedComputePipelineId,
    pub(crate) bind_group: BindGroup,
}

impl MeshletRasterBins {
    /// Bins including the opaque bin 0.
    pub fn bin_count(&self) -> u32 {
        self.bins.len() as u32 + 1
    }

    /// Whether any material draws through a masked bin this frame.
    pub fn has_masked_bins(&self) -> bool {
        !self.bins.is_empty()
    }
}

/// Hands out bins 1, 2, ... for distinct keys (a pipeline and a bind group), the same bin for the
/// same key.
pub(crate) struct RasterBinTable<K> {
    bins: HashMap<K, u32>,
    next: u32,
}

impl<K: Eq + Hash> Default for RasterBinTable<K> {
    fn default() -> Self {
        Self {
            bins: HashMap::default(),
            next: 1,
        }
    }
}

impl<K: Eq + Hash> RasterBinTable<K> {
    /// The bin of `key`, and whether it is new.
    pub(crate) fn bin(&mut self, key: K) -> (u32, bool) {
        if let Some(&bin) = self.bins.get(&key) {
            return (bin, false);
        }
        let bin = self.next;
        self.next += 1;
        self.bins.insert(key, bin);
        (bin, true)
    }
}

/// Whether the meshlet passes draw a material through a masked raster bin: a [`AlphaMode::Mask`]
/// material without transmission whose type has a mask shader.
pub(crate) fn uses_masked_bin(properties: &MaterialProperties) -> bool {
    matches!(properties.alpha_mode, AlphaMode::Mask(_))
        && !properties.reads_view_transmission_texture
        && properties.get_shader(MeshletMaskShader).is_some()
}

/// Whether the meshlet material passes shade a material: opaque, or masked with a mask shader (its
/// coverage was decided by its raster bin).
pub(crate) fn meshlet_material_alpha_drawn(properties: &MaterialProperties) -> bool {
    (properties.alpha_mode == AlphaMode::Opaque && !properties.reads_view_transmission_texture)
        || uses_masked_bin(properties)
}

/// Builds this frame's masked raster bins from the materials in the scene, before
/// [`super::queue_material_meshlet_meshes`] gives every instance its bin.
pub fn prepare_meshlet_raster_bins(
    mut raster_bins: ResMut<MeshletRasterBins>,
    // Keyed by the material pipeline key: materials of one type can need different shader defs.
    mut cache: Local<
        HashMap<
            ErasedMaterialPipelineKey,
            Option<(CachedRenderPipelineId, CachedComputePipelineId)>,
        >,
    >,
    pipeline_cache: Res<PipelineCache>,
    material_pipeline: Res<MaterialPipeline>,
    render_materials: Res<ErasedRenderAssets<PreparedMaterial>>,
    render_material_instances: Res<RenderMaterialInstances>,
    material_bind_group_allocators: Res<MaterialBindGroupAllocators>,
    resource_manager: Res<ResourceManager>,
    meshlet_pipelines: Res<MeshletPipelines>,
    instance_manager: Res<InstanceManager>,
    mut mesh_vertex_buffer_layouts: ResMut<MeshVertexBufferLayouts>,
) {
    let raster_bins = raster_bins.as_mut();
    raster_bins.bins.clear();
    raster_bins.material_bins.clear();
    if instance_manager.scene_instance_count == 0 {
        return;
    }

    let fake_vertex_buffer_layout = &super::material_pipeline_prepare::fake_vertex_buffer_layout(
        &mut mesh_vertex_buffer_layouts,
    );
    // The mask shader needs the material's own shader defs (bindless, the material key's); the view
    // does not matter to it.
    let mesh_key = MeshPipelineKey::from_msaa_samples(1)
        | MeshPipelineKey::from_target_format(TextureFormat::Rgba16Float)
        | MeshPipelineKey::from_primitive_topology_and_strip_index(
            PrimitiveTopology::TriangleList,
            None,
        );

    let mut table = RasterBinTable::default();
    // The materials of the meshlet instances (standard meshes need no bins), in a fixed order so the
    // bins keep their numbers from frame to frame.
    let mut material_ids: Vec<UntypedAssetId> = instance_manager
        .instances
        .iter()
        .filter_map(|(entity, _, _)| render_material_instances.instances.get(entity))
        .map(|instance| instance.asset_id)
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    material_ids.sort_unstable();

    for material_id in material_ids {
        let Some(material) = render_materials.get(material_id) else {
            continue;
        };
        // Forward or deferred: the bin decides coverage, the material passes shade either way.
        if !uses_masked_bin(&material.properties) {
            continue;
        }
        let type_id = material_id.type_id();
        let erased_key = ErasedMaterialPipelineKey {
            mesh_key: ErasedMeshPipelineKey::new(mesh_key),
            material_key: material.properties.material_key.clone(),
            type_id,
        };
        let pipelines = *cache.entry(erased_key.clone()).or_insert_with(|| {
            masked_raster_pipelines(
                &material_pipeline,
                &material.properties,
                erased_key,
                fake_vertex_buffer_layout,
                &resource_manager,
                &meshlet_pipelines,
                &pipeline_cache,
            )
        });
        let bind_group = material_bind_group_allocators
            .get(&type_id)
            .and_then(|allocator| allocator.get(material.binding.group))
            .and_then(|group| group.bind_group().map(|bind_group| (*bind_group).clone()));
        // Both rasters must be ready: the cull sends a bin's clusters to either.
        let bin = match (pipelines, bind_group) {
            (Some((pipeline, software_pipeline)), Some(bind_group))
                if pipeline_cache.get_render_pipeline(pipeline).is_some()
                    && pipeline_cache
                        .get_compute_pipeline(software_pipeline)
                        .is_some() =>
            {
                let (bin, new) = table.bin((pipeline, bind_group.id()));
                if new {
                    raster_bins.bins.push(MeshletRasterBin {
                        pipeline,
                        software_pipeline,
                        bind_group,
                    });
                }
                Some(bin)
            }
            _ => None,
        };
        raster_bins.material_bins.insert(material_id, bin);
    }
}

/// Queues the raster pipelines of a masked bin, both with the material's bind group at group 1: the
/// hardware raster (the meshlet vertex stage with UV0 and the material type's mask shader as the
/// fragment stage) and the software raster (the mask shader's `rasterize_masked_cluster` with
/// `MESHLET_MASKED_SOFTWARE_RASTER`). `None` if the material cannot be specialized.
fn masked_raster_pipelines(
    material_pipeline: &MaterialPipeline,
    properties: &alloc::sync::Arc<MaterialProperties>,
    erased_key: ErasedMaterialPipelineKey,
    fake_vertex_buffer_layout: &bevy_mesh::MeshVertexBufferLayoutRef,
    resource_manager: &ResourceManager,
    meshlet_pipelines: &MeshletPipelines,
    pipeline_cache: &PipelineCache,
) -> Option<(CachedRenderPipelineId, CachedComputePipelineId)> {
    let mask_shader = properties.get_shader(MeshletMaskShader)?.clone();
    let specializer = MaterialPipelineSpecializer {
        pipeline: material_pipeline.clone(),
        properties: properties.clone(),
    };
    let descriptor = specializer
        .specialize(erased_key, fake_vertex_buffer_layout)
        .ok()?;
    let raster_defs: [ShaderDefVal; 3] = [
        "MESHLET_VISIBILITY_BUFFER_RASTER_PASS".into(),
        "MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT".into(),
        "MESHLET_MASKED_RASTER".into(),
    ];
    // The material's own defs, its bind group moved to group 1 (group 0 is the raster's).
    let mut fragment_defs: Vec<ShaderDefVal> = descriptor
        .fragment?
        .shader_defs
        .into_iter()
        .filter(|def| !matches!(def, ShaderDefVal::UInt(name, _) if name == "MATERIAL_BIND_GROUP"))
        .collect();
    fragment_defs.push(ShaderDefVal::UInt(
        "MATERIAL_BIND_GROUP".into(),
        MASKED_RASTER_MATERIAL_BIND_GROUP,
    ));
    fragment_defs.extend(raster_defs.iter().cloned());
    let mut software_defs = fragment_defs.clone();
    software_defs.push("MESHLET_MASKED_SOFTWARE_RASTER".into());
    let layout = vec![
        resource_manager
            .visibility_buffer_masked_raster_bind_group_layout
            .clone(),
        properties.material_layout.as_ref()?.clone(),
    ];

    let software_pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("meshlet_visibility_buffer_masked_software_raster_pipeline".into()),
        layout: layout.clone(),
        // [rightmost_slot, raster_bin]
        immediate_size: 8,
        shader: mask_shader.clone(),
        shader_defs: software_defs,
        entry_point: Some("rasterize_masked_cluster".into()),
        zero_initialize_workgroup_memory: false,
        constants: vec![],
    });

    let pipeline =
        pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some("meshlet_visibility_buffer_masked_raster_pipeline".into()),
            layout,
            // [rightmost_slot, raster_bin]
            immediate_size: 8,
            vertex: VertexState {
                shader: meshlet_pipelines
                    .visibility_buffer_hardware_raster_shader
                    .clone(),
                shader_defs: raster_defs.to_vec(),
                ..Default::default()
            },
            fragment: Some(FragmentState {
                shader: mask_shader,
                shader_defs: fragment_defs,
                targets: vec![Some(ColorTargetState {
                    format: TextureFormat::R8Uint,
                    blend: None,
                    write_mask: ColorWrites::empty(),
                })],
                ..Default::default()
            }),
            ..Default::default()
        });
    Some((pipeline, software_pipeline))
}

/// The material bind group's index in a masked raster pipeline.
const MASKED_RASTER_MATERIAL_BIND_GROUP: u32 = 1;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bins_start_after_the_opaque_bin_and_are_shared_by_equal_keys() {
        let mut table = RasterBinTable::default();
        assert_eq!(table.bin(("leaf pipeline", "slab 0")), (1, true));
        assert_eq!(table.bin(("leaf pipeline", "slab 1")), (2, true));
        assert_eq!(table.bin(("leaf pipeline", "slab 0")), (1, false));
        assert_eq!(table.bin(("other mask shader", "slab 0")), (3, true));
    }
}
