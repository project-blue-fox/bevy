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
//! Shadow views draw the bins too (P5a.3): every bin also has depth-only rasters for the shadow
//! views' `R32Uint` visibility buffer, a hardware raster in a clipped (point and spot lights) and an
//! unclipped variant (directional cascades, `unclipped_depth`, bluefox-engine#519) and a software
//! raster. The mask's gradients then come from the shadow view's projection, so its mip follows the
//! shadow texel size. A virtual shadow map draws them in its batched chain (`virtual_shadow_bins.rs`)
//! with one more pair of rasters, which place each cluster in the clipmap level it carries and write the
//! pages under it (`MESHLET_VIRTUAL_SHADOW_RASTER`). A bin is ready when all seven pipelines and its
//! bind group are; an instance whose bin is not ready is not drawn at all (in no view), rather than
//! drawn without its mask. A changed material keeps the rasters it was drawn with until the new ones
//! are compiled.

use super::{
    material_pipeline_prepare::{meshlet_materials, MeshletMaterialEntities},
    material_readiness::{has_failed, MeshletMaterialVerdicts},
    pipelines::MeshletPipelines,
    resource_manager::ResourceManager,
    virtual_shadow::MeshletVirtualShadowPipelines,
    InstanceManager,
};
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
    pub(crate) pipelines: MaskedRasterPipelines,
    pub(crate) bind_group: BindGroup,
}

/// The rasters of a masked bin for every kind of view.
#[derive(Clone, Copy)]
pub(crate) struct MaskedRasterPipelines {
    /// The hardware raster (the mask shader's fragment stage), camera views.
    pub(crate) hardware: CachedRenderPipelineId,
    /// The software raster (the mask shader's `rasterize_masked_cluster`), camera views.
    pub(crate) software: CachedComputePipelineId,
    /// Depth-only hardware raster of point and spot light shadow views.
    pub(crate) shadow_hardware: CachedRenderPipelineId,
    /// Depth-only hardware raster of directional cascades (`unclipped_depth`).
    pub(crate) shadow_hardware_unclipped: CachedRenderPipelineId,
    /// Depth-only software raster of every shadow view.
    pub(crate) shadow_software: CachedComputePipelineId,
    /// Hardware raster of a virtual shadow map's chain (`virtual_shadow_bins.rs`).
    pub(crate) virtual_shadow_hardware: CachedRenderPipelineId,
    /// Software raster of a virtual shadow map's chain.
    pub(crate) virtual_shadow_software: CachedComputePipelineId,
}

/// The kind of view a masked bin's rasters are queued for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BinRasterView {
    Camera,
    /// The per-view shadow views; `unclipped` for directional cascades.
    Shadow {
        unclipped: bool,
    },
    VirtualShadow,
}

impl MaskedRasterPipelines {
    /// Whether every pipeline is compiled: the cull sends a bin's clusters to either raster, in
    /// every view.
    fn ready(&self, cache: &PipelineCache) -> bool {
        [
            self.hardware,
            self.shadow_hardware,
            self.shadow_hardware_unclipped,
            self.virtual_shadow_hardware,
        ]
        .into_iter()
        .all(|id| cache.get_render_pipeline(id).is_some())
            && [
                self.software,
                self.shadow_software,
                self.virtual_shadow_software,
            ]
            .into_iter()
            .all(|id| cache.get_compute_pipeline(id).is_some())
    }

    /// Whether one of the pipelines will not compile.
    fn failed(&self, cache: &PipelineCache) -> bool {
        [
            self.hardware,
            self.shadow_hardware,
            self.shadow_hardware_unclipped,
            self.virtual_shadow_hardware,
        ]
        .into_iter()
        .any(|id| has_failed(cache.get_render_pipeline_state(id)))
            || [
                self.software,
                self.shadow_software,
                self.virtual_shadow_software,
            ]
            .into_iter()
            .any(|id| has_failed(cache.get_compute_pipeline_state(id)))
    }
}

impl MeshletRasterBins {
    /// Whether every bin can draw into the point and spot light shadow views.
    pub(crate) fn shadow_pipelines_ready(&self, cache: &PipelineCache) -> bool {
        self.bins.iter().all(|bin| {
            cache
                .get_render_pipeline(bin.pipelines.shadow_hardware)
                .is_some()
                && cache
                    .get_compute_pipeline(bin.pipelines.shadow_software)
                    .is_some()
        })
    }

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
    mut cache: Local<HashMap<ErasedMaterialPipelineKey, Option<MaskedRasterPipelines>>>,
    pipeline_cache: Res<PipelineCache>,
    material_pipeline: Res<MaterialPipeline>,
    render_materials: Res<ErasedRenderAssets<PreparedMaterial>>,
    material_bind_group_allocators: Res<MaterialBindGroupAllocators>,
    resource_manager: Res<ResourceManager>,
    meshlet_pipelines: Res<MeshletPipelines>,
    virtual_shadow_pipelines: Res<MeshletVirtualShadowPipelines>,
    instance_manager: Res<InstanceManager>,
    on_their_way: Res<MeshletMaterialEntities>,
    render_material_instances: Res<RenderMaterialInstances>,
    mut verdicts: ResMut<MeshletMaterialVerdicts>,
    // The rasters each material drew its mask with last.
    mut drawn: Local<HashMap<UntypedAssetId, MaskedRasterPipelines>>,
    mut mesh_vertex_buffer_layouts: ResMut<MeshVertexBufferLayouts>,
) {
    let raster_bins = raster_bins.as_mut();
    raster_bins.bins.clear();
    raster_bins.material_bins.clear();
    if instance_manager.scene_instance_count == 0
        && on_their_way.and_loading(&instance_manager).next().is_none()
    {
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
    // The materials of the meshlet instances and of the meshes on their way there (standard meshes
    // need no bins), in a fixed order so the bins keep their numbers from frame to frame.
    let in_scene: HashSet<UntypedAssetId> = instance_manager.materials().collect();
    let mut material_ids: Vec<UntypedAssetId> = meshlet_materials(
        in_scene.iter().copied(),
        on_their_way.and_loading(&instance_manager),
        &render_material_instances,
    )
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
                &virtual_shadow_pipelines,
                &pipeline_cache,
            )
        });
        let bind_group = material_bind_group_allocators
            .get(&type_id)
            .and_then(|allocator| allocator.get(material.binding.group))
            .and_then(|group| group.bind_group().map(|bind_group| (*bind_group).clone()));
        // Every raster must be ready: the cull sends a bin's clusters to either, in every view.
        // While the pipelines of a changed material compile, it keeps the ones it was drawn with:
        // the rasters do not depend on the view, so their bindings are the same.
        let wanted = pipelines;
        let pipelines = wanted
            .filter(|pipelines| pipelines.ready(&pipeline_cache))
            .or_else(|| drawn.get(&material_id).copied())
            .filter(|pipelines| pipelines.ready(&pipeline_cache));
        let bin = match (pipelines, bind_group) {
            (Some(pipelines), Some(bind_group)) if in_scene.contains(&material_id) => {
                drawn.insert(material_id, pipelines);
                let (bin, new) = table.bin((pipelines.hardware, bind_group.id()));
                if new {
                    raster_bins.bins.push(MeshletRasterBin {
                        pipelines,
                        bind_group,
                    });
                }
                Some(bin)
            }
            // On its way: the rasters are built, no bin is needed yet.
            (Some(_), Some(_)) => continue,
            (None, Some(_)) if wanted.is_none_or(|wanted| wanted.failed(&pipeline_cache)) => {
                verdicts.failed.insert(material_id);
                None
            }
            _ => {
                verdicts.waiting.insert(material_id);
                None
            }
        };
        raster_bins.material_bins.insert(material_id, bin);
    }
}

/// Queues the raster pipelines of a masked bin, all with the material's bind group at group 1: the
/// hardware raster (the meshlet vertex stage with UV0 and the material type's mask shader as the
/// fragment stage) and the software raster (the mask shader's `rasterize_masked_cluster` with
/// `MESHLET_MASKED_SOFTWARE_RASTER`), each for camera views and depth-only for shadow views (without
/// `MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT`; the hardware one clipped and unclipped), and for a
/// virtual shadow map (`MESHLET_VIRTUAL_SHADOW_RASTER`, with the map's pages in group 2). `None` if the
/// material cannot be specialized.
fn masked_raster_pipelines(
    material_pipeline: &MaterialPipeline,
    properties: &alloc::sync::Arc<MaterialProperties>,
    erased_key: ErasedMaterialPipelineKey,
    fake_vertex_buffer_layout: &bevy_mesh::MeshVertexBufferLayoutRef,
    resource_manager: &ResourceManager,
    meshlet_pipelines: &MeshletPipelines,
    virtual_shadow_pipelines: &MeshletVirtualShadowPipelines,
    pipeline_cache: &PipelineCache,
) -> Option<MaskedRasterPipelines> {
    let mask_shader = properties.get_shader(MeshletMaskShader)?.clone();
    let specializer = MaterialPipelineSpecializer {
        pipeline: material_pipeline.clone(),
        properties: properties.clone(),
    };
    let descriptor = specializer
        .specialize(erased_key, fake_vertex_buffer_layout)
        .ok()?;
    // The material's own defs, its bind group moved to group 1 (group 0 is the raster's).
    let material_defs: Vec<ShaderDefVal> = descriptor
        .fragment?
        .shader_defs
        .into_iter()
        .filter(|def| !matches!(def, ShaderDefVal::UInt(name, _) if name == "MATERIAL_BIND_GROUP"))
        .chain([ShaderDefVal::UInt(
            "MATERIAL_BIND_GROUP".into(),
            MASKED_RASTER_MATERIAL_BIND_GROUP,
        )])
        .collect();
    let material_layout = properties.material_layout.as_ref()?.clone();

    let queue = |view: BinRasterView| {
        let unclipped = view == BinRasterView::Shadow { unclipped: true };
        let mut raster_defs: Vec<ShaderDefVal> = vec![
            "MESHLET_VISIBILITY_BUFFER_RASTER_PASS".into(),
            "MESHLET_MASKED_RASTER".into(),
        ];
        match view {
            BinRasterView::Camera => {
                raster_defs.push("MESHLET_VISIBILITY_BUFFER_RASTER_PASS_OUTPUT".into());
            }
            BinRasterView::Shadow { .. } => {}
            BinRasterView::VirtualShadow => {
                raster_defs.push("MESHLET_VIRTUAL_SHADOW_RASTER".into());
            }
        }
        let mut fragment_defs = material_defs.clone();
        fragment_defs.extend(raster_defs.iter().cloned());
        let mut layout = vec![
            if view == BinRasterView::Camera {
                resource_manager
                    .visibility_buffer_masked_raster_bind_group_layout
                    .clone()
            } else {
                resource_manager
                    .visibility_buffer_masked_raster_shadow_view_bind_group_layout
                    .clone()
            },
            material_layout.clone(),
        ];
        if view == BinRasterView::VirtualShadow {
            layout.push(virtual_shadow_pipelines.raster_vsm_layout.clone());
        }
        let label = match view {
            BinRasterView::Camera => "",
            BinRasterView::Shadow { .. } => "_shadow_view",
            BinRasterView::VirtualShadow => "_virtual_shadow",
        };
        let software = (!unclipped).then(|| {
            let mut software_defs = fragment_defs.clone();
            software_defs.push("MESHLET_MASKED_SOFTWARE_RASTER".into());
            pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(
                    format!("meshlet_visibility_buffer_masked_software_raster{label}_pipeline")
                        .into(),
                ),
                layout: layout.clone(),
                // [rightmost_slot, raster_bin]
                immediate_size: 8,
                shader: mask_shader.clone(),
                shader_defs: software_defs,
                entry_point: Some("rasterize_masked_cluster".into()),
                zero_initialize_workgroup_memory: false,
                constants: vec![],
            })
        });
        // The fragment stage's input cannot carry clip distances: its defs, copied above, go without.
        if view == BinRasterView::VirtualShadow && virtual_shadow_pipelines.clip_distances {
            raster_defs.push("VSM_CLIP_DISTANCES".into());
        }
        let hardware = pipeline_cache.queue_render_pipeline(RenderPipelineDescriptor {
            label: Some(
                format!(
                    "meshlet_visibility_buffer_masked_raster{label}{}_pipeline",
                    if unclipped { "_unclipped" } else { "" }
                )
                .into(),
            ),
            layout,
            // [rightmost_slot, raster_bin]
            immediate_size: 8,
            vertex: VertexState {
                shader: meshlet_pipelines
                    .visibility_buffer_hardware_raster_shader
                    .clone(),
                shader_defs: raster_defs,
                ..Default::default()
            },
            // Directional cascades clamp casters in front of the near plane onto it, as the opaque
            // `visibility_buffer_hardware_raster_shadow_view_unclipped` pipeline does.
            // A virtual shadow map's clip space is mirrored against the other views' (texel rows grow
            // with light-space y), so the front faces the mask shader asks for are clockwise there.
            primitive: PrimitiveState {
                unclipped_depth: unclipped,
                front_face: if view == BinRasterView::VirtualShadow {
                    FrontFace::Cw
                } else {
                    FrontFace::Ccw
                },
                ..Default::default()
            },
            fragment: Some(FragmentState {
                shader: mask_shader.clone(),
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
        (hardware, software)
    };
    let (hardware, software) = queue(BinRasterView::Camera);
    let (shadow_hardware, shadow_software) = queue(BinRasterView::Shadow { unclipped: false });
    let (shadow_hardware_unclipped, _) = queue(BinRasterView::Shadow { unclipped: true });
    let (virtual_shadow_hardware, virtual_shadow_software) = queue(BinRasterView::VirtualShadow);
    Some(MaskedRasterPipelines {
        hardware,
        software: software?,
        shadow_hardware,
        shadow_hardware_unclipped,
        shadow_software: shadow_software?,
        virtual_shadow_hardware,
        virtual_shadow_software: virtual_shadow_software?,
    })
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

    /// How a cluster gets its slot of `meshlet_raster_clusters`.
    #[derive(Clone, Copy)]
    enum Rule {
        /// `raster_slot_left` in `cull_clusters.wesl`: one count over both ends (keep the two alike).
        OneCount,
        /// Before bluefox-engine#646: each end alone against the capacity.
        PerEnd,
    }

    /// The slots used from the front (software raster) and from the back (hardware raster) after the
    /// culling passes of a camera, each a list of clusters (true: software raster), and the refused ones.
    fn fill(slots: u32, passes: &[&[bool]], rule: Rule) -> (u32, u32, u32) {
        // `meshlet_previous_raster_counts`, which `fill_counts` adds each pass to.
        let mut previous = [0, 0, 0];
        let mut refused = 0;
        for pass in passes {
            let mut counts = [0, 0];
            for (request, &software) in (0u32..).zip(*pass) {
                let end = usize::from(!software);
                let fits = match rule {
                    Rule::OneCount => previous[2] + request < slots,
                    Rule::PerEnd => previous[end] + counts[end] < slots,
                };
                if fits {
                    counts[end] += 1;
                } else {
                    refused += 1;
                }
            }
            previous = [
                previous[0] + counts[0],
                previous[1] + counts[1],
                previous[2] + pass.len() as u32,
            ];
        }
        (previous[0], previous[1], refused)
    }

    #[test]
    fn the_software_and_hardware_ends_of_the_raster_clusters_never_meet() {
        let software_heavy: Vec<bool> = (0..90).map(|i| i % 3 != 0).collect();
        let hardware_heavy: Vec<bool> = (0..90).map(|i| i % 4 == 0).collect();
        let passes: [&[bool]; 3] = [&software_heavy, &hardware_heavy, &software_heavy];
        for slots in [1, 50, 89, 90, 91, 180, 200, 269, 270, 1000] {
            let (front, back, refused) = fill(slots, &passes, Rule::OneCount);
            assert_eq!(front + back, slots.min(270), "every slot, none twice");
            assert_eq!(front + back + refused, 270, "the excess is counted");
        }
        let (front, back, refused) = fill(200, &passes, Rule::PerEnd);
        assert!(
            front + back > 200 && refused == 0,
            "the per-end rule let the ends overlap, uncounted"
        );
    }
}
