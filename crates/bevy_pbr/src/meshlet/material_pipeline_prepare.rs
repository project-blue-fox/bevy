use super::{
    instance_manager::InstanceManager, pipelines::MeshletPipelines,
    raster_bins::meshlet_material_alpha_drawn, resource_manager::ResourceManager,
};
use crate::*;
use bevy_camera::{Camera3d, Projection};
use bevy_core_pipeline::{
    prepass::{DeferredPrepass, DepthPrepass, MotionVectorPrepass, NormalPrepass},
    tonemapping::{DebandDither, Tonemapping},
};
use bevy_derive::{Deref, DerefMut};
use bevy_light::{EnvironmentMapLight, IrradianceVolume, ShadowFilteringMethod};
use bevy_material::{
    key::{ErasedMaterialPipelineKey, ErasedMeshPipelineKey},
    OpaqueRendererMethod,
};
use bevy_mesh::VertexBufferLayout;
use bevy_mesh::{
    Mesh, MeshAttributeCompressionFlags, MeshVertexBufferLayout, MeshVertexBufferLayoutRef,
    MeshVertexBufferLayouts,
};
use bevy_platform::collections::HashMap;
use bevy_render::{camera::ExtractedCamera, erased_render_asset::ErasedRenderAssets};
use bevy_render::{
    camera::TemporalJitter, material_bind_groups::MaterialBindGroupAllocators, render_resource::*,
    view::ExtractedView,
};
use bevy_utils::default;

/// The pipelines queued so far. Material keys that differ can specialize to the same pipeline,
/// which is compiled once.
#[derive(Default)]
pub struct DistinctPipelines(Vec<(RenderPipelineDescriptor, CachedRenderPipelineId)>);

impl DistinctPipelines {
    fn queue(
        &mut self,
        descriptor: RenderPipelineDescriptor,
        queue: impl FnOnce(RenderPipelineDescriptor) -> CachedRenderPipelineId,
    ) -> CachedRenderPipelineId {
        if let Some((_, id)) = self.0.iter().find(|(known, _)| *known == descriptor) {
            return *id;
        }
        let id = queue(descriptor.clone());
        self.0.push((descriptor, id));
        id
    }
}

/// A list of `(Material ID, Pipeline, BindGroup)` for a view for use in [`meshlet_main_opaque_pass`](`super::meshlet_main_opaque_pass`).
#[derive(Component, Deref, DerefMut, Default)]
pub struct MeshletViewMaterialsMainOpaquePass(pub Vec<(u32, CachedRenderPipelineId, BindGroup)>);

/// Prepare [`Material`] pipelines for [`MeshletMesh`](`super::MeshletMesh`) entities for use in [`meshlet_main_opaque_pass`](`super::meshlet_main_opaque_pass`),
/// and register the material with [`InstanceManager`].
pub fn prepare_material_meshlet_meshes_main_opaque_pass(
    resource_manager: ResMut<ResourceManager>,
    mut instance_manager: ResMut<InstanceManager>,
    // Keyed by the whole material pipeline key: materials of one type can need different shader defs
    // (e.g. `StandardMaterial` with and without a normal map), so the first material of a type must not
    // decide the pipeline for all others.
    mut cache: Local<HashMap<ErasedMaterialPipelineKey, (CachedRenderPipelineId, Option<Face>)>>,
    mut distinct: Local<DistinctPipelines>,
    pipeline_cache: Res<PipelineCache>,
    material_pipeline: Res<MaterialPipeline>,
    mesh_pipeline: Res<MeshPipeline>,
    render_materials: Res<ErasedRenderAssets<PreparedMaterial>>,
    meshlet_pipelines: Res<MeshletPipelines>,
    material_bind_group_allocators: Res<MaterialBindGroupAllocators>,
    mut mesh_vertex_buffer_layouts: ResMut<MeshVertexBufferLayouts>,
    sun_transmittance: Option<Res<SunTransmittance>>,
    mut views: Query<
        (
            &mut MeshletViewMaterialsMainOpaquePass,
            &ExtractedCamera,
            &ExtractedView,
            Option<&Tonemapping>,
            Option<&DebandDither>,
            Option<&ShadowFilteringMethod>,
            (
                Has<ScreenSpaceAmbientOcclusion>,
                Has<DistanceFog>,
                Has<virtual_shadows::ViewVirtualShadowMap>,
                Has<virtual_shadows::ViewVirtualShadowMask>,
                Has<ViewDiffuseIndirect>,
            ),
            (
                Has<NormalPrepass>,
                Has<DepthPrepass>,
                Has<MotionVectorPrepass>,
                Has<DeferredPrepass>,
            ),
            Has<TemporalJitter>,
            Option<&Projection>,
            Has<RenderViewLightProbes<EnvironmentMapLight>>,
            Has<RenderViewLightProbes<IrradianceVolume>>,
        ),
        With<Camera3d>,
    >,
) {
    let fake_vertex_buffer_layout = &fake_vertex_buffer_layout(&mut mesh_vertex_buffer_layouts);

    for (
        mut materials,
        camera,
        view,
        tonemapping,
        dither,
        shadow_filter_method,
        (ssao, distance_fog, virtual_shadow_map, virtual_shadow_mask, diffuse_indirect),
        (normal_prepass, depth_prepass, motion_vector_prepass, deferred_prepass),
        temporal_jitter,
        projection,
        has_environment_maps,
        has_irradiance_volumes,
    ) in &mut views
    {
        let mut view_key = MeshPipelineKey::from_msaa_samples(1)
            | MeshPipelineKey::from_target_format(view.target_format);

        if normal_prepass {
            view_key |= MeshPipelineKey::NORMAL_PREPASS;
        }
        if depth_prepass {
            view_key |= MeshPipelineKey::DEPTH_PREPASS;
        }
        if motion_vector_prepass {
            view_key |= MeshPipelineKey::MOTION_VECTOR_PREPASS;
        }
        if deferred_prepass {
            view_key |= MeshPipelineKey::DEFERRED_PREPASS;
        }

        if temporal_jitter {
            view_key |= MeshPipelineKey::TEMPORAL_JITTER;
        }

        if has_environment_maps {
            view_key |= MeshPipelineKey::ENVIRONMENT_MAP;
        }

        if has_irradiance_volumes {
            view_key |= MeshPipelineKey::IRRADIANCE_VOLUME;
        }

        if let Some(projection) = projection {
            view_key |= match projection {
                Projection::Perspective(_) => MeshPipelineKey::VIEW_PROJECTION_PERSPECTIVE,
                Projection::Orthographic(_) => MeshPipelineKey::VIEW_PROJECTION_ORTHOGRAPHIC,
                Projection::Custom(_) => MeshPipelineKey::VIEW_PROJECTION_NONSTANDARD,
            };
        }

        match shadow_filter_method.unwrap_or(&ShadowFilteringMethod::default()) {
            ShadowFilteringMethod::Hardware2x2 => {
                view_key |= MeshPipelineKey::SHADOW_FILTER_METHOD_HARDWARE_2X2;
            }
            ShadowFilteringMethod::Gaussian => {
                view_key |= MeshPipelineKey::SHADOW_FILTER_METHOD_GAUSSIAN;
            }
            ShadowFilteringMethod::Temporal => {
                view_key |= MeshPipelineKey::SHADOW_FILTER_METHOD_TEMPORAL;
            }
        }

        if !camera.hdr
            && let Some(tonemapping) = tonemapping
            && tonemapping.is_enabled()
        {
            view_key |= MeshPipelineKey::TONEMAP_IN_SHADER;
            view_key |= tonemapping_pipeline_key(*tonemapping);
            if let Some(DebandDither::Enabled) = dither {
                view_key |= MeshPipelineKey::DEBAND_DITHER;
            }
        }

        if ssao {
            view_key |= MeshPipelineKey::SCREEN_SPACE_AMBIENT_OCCLUSION;
        }
        if distance_fog {
            view_key |= MeshPipelineKey::DISTANCE_FOG;
        }
        if virtual_shadow_map {
            view_key |= MeshPipelineKey::VIRTUAL_SHADOW_MAP;
        }
        if virtual_shadow_mask {
            view_key |= MeshPipelineKey::VIRTUAL_SHADOW_MASK;
        }
        if diffuse_indirect {
            view_key |= MeshPipelineKey::DIFFUSE_INDIRECT;
        }
        if sun_transmittance.is_some() {
            view_key |= MeshPipelineKey::SUN_TRANSMITTANCE;
        }

        view_key |= MeshPipelineKey::from_primitive_topology_and_strip_index(
            PrimitiveTopology::TriangleList,
            None,
        );

        // Those of the meshlet instances: nothing else is drawn with these pipelines, and a
        // standard mesh's material would compile one for nobody. So a mesh swapped to meshlets while
        // it is on screen is left out for the frames its first such pipeline compiles.
        for material_id in instance_manager.materials().collect::<Vec<_>>() {
            let Some(material) = render_materials.get(material_id) else {
                continue;
            };

            if material.properties.render_method != OpaqueRendererMethod::Forward
                || !meshlet_material_alpha_drawn(&material.properties)
            {
                continue;
            }

            let type_id = material_id.type_id();
            let Some(material_bind_group_allocator) = material_bind_group_allocators.get(&type_id)
            else {
                continue;
            };

            let erased_key = ErasedMaterialPipelineKey {
                mesh_key: ErasedMeshPipelineKey::new(view_key),
                material_key: material.properties.material_key.clone(),
                type_id,
            };
            // With the pipeline: the faces the material culls.
            let (pipeline_id, cull_mode) = if let Some(&cached) = cache.get(&erased_key) {
                cached
            } else {
                let material_pipeline_specializer = MaterialPipelineSpecializer {
                    pipeline: material_pipeline.clone(),
                    properties: material.properties.clone(),
                };
                let Ok(material_pipeline_descriptor) = material_pipeline_specializer
                    .specialize(erased_key.clone(), fake_vertex_buffer_layout)
                else {
                    continue;
                };
                let cull_mode = material_pipeline_descriptor.primitive.cull_mode;
                let material_fragment = material_pipeline_descriptor.fragment.unwrap();

                let mut shader_defs = material_fragment.shader_defs;
                shader_defs.push("MESHLET_MESH_MATERIAL_PASS".into());

                let layout = mesh_pipeline.get_view_layout(view_key.into());
                let layout = vec![
                    layout.main_layout,
                    layout.binding_array_layout,
                    resource_manager.material_shade_bind_group_layout.clone(),
                    material
                        .properties
                        .material_layout
                        .as_ref()
                        .unwrap()
                        .clone(),
                ];

                let pipeline_descriptor = RenderPipelineDescriptor {
                    label: material_pipeline_descriptor.label,
                    layout,
                    immediate_size: 0,
                    vertex: VertexState {
                        shader: meshlet_pipelines.meshlet_mesh_material.clone(),
                        shader_defs: shader_defs.clone(),
                        entry_point: material_pipeline_descriptor.vertex.entry_point,
                        constants: material_pipeline_descriptor.vertex.constants,
                        buffers: Vec::new(),
                    },
                    primitive: PrimitiveState::default(),
                    depth_stencil: Some(DepthStencilState {
                        format: TextureFormat::Depth16Unorm,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(CompareFunction::Equal),
                        stencil: StencilState::default(),
                        bias: DepthBiasState::default(),
                    }),
                    multisample: MultisampleState::default(),
                    fragment: Some(FragmentState {
                        shader: match material.properties.get_shader(MeshletFragmentShader) {
                            Some(shader) => shader.clone(),
                            None => meshlet_pipelines.meshlet_mesh_material.clone(),
                        },
                        shader_defs,
                        entry_point: material_fragment.entry_point,
                        targets: material_fragment.targets,
                        constants: material_fragment.constants,
                    }),
                    zero_initialize_workgroup_memory: false,
                };

                let pipeline_id = distinct.queue(pipeline_descriptor, |descriptor| {
                    pipeline_cache.queue_render_pipeline(descriptor)
                });
                cache.insert(erased_key, (pipeline_id, cull_mode));
                (pipeline_id, cull_mode)
            };
            instance_manager.set_material_cull_mode(material_id, cull_mode);

            let material_id = instance_manager.get_material_id(material_id);
            let Some(material_bind_group) =
                material_bind_group_allocator.get(material.binding.group)
            else {
                continue;
            };
            let Some(bind_group) = material_bind_group.bind_group() else {
                continue;
            };

            materials.push((material_id, pipeline_id, (*bind_group).clone()));
        }
    }
}

/// A list of `(Material ID, Pipeline, BindGroup)` for a view for use in [`meshlet_prepass`](`super::meshlet_prepass`).
#[derive(Component, Deref, DerefMut, Default)]
pub struct MeshletViewMaterialsPrepass(pub Vec<(u32, CachedRenderPipelineId, BindGroup)>);

/// A list of `(Material ID, Pipeline, BindGroup)` for a view for use in [`meshlet_deferred_gbuffer_prepass`](`super::meshlet_deferred_gbuffer_prepass`).
#[derive(Component, Deref, DerefMut, Default)]
pub struct MeshletViewMaterialsDeferredGBufferPrepass(
    pub Vec<(u32, CachedRenderPipelineId, BindGroup)>,
);

/// Prepare [`Material`] pipelines for [`MeshletMesh`](`super::MeshletMesh`) entities for use in [`meshlet_prepass`](`super::meshlet_prepass`),
/// and [`meshlet_deferred_gbuffer_prepass`](`super::meshlet_deferred_gbuffer_prepass`) and register the material with [`InstanceManager`].
pub fn prepare_material_meshlet_meshes_prepass(
    resource_manager: ResMut<ResourceManager>,
    mut instance_manager: ResMut<InstanceManager>,
    // Keyed by the whole material pipeline key: materials of one type can need different shader defs
    // (e.g. `StandardMaterial` with and without a normal map), so the first material of a type must not
    // decide the pipeline for all others.
    mut cache: Local<HashMap<ErasedMaterialPipelineKey, (CachedRenderPipelineId, Option<Face>)>>,
    mut distinct: Local<DistinctPipelines>,
    pipeline_cache: Res<PipelineCache>,
    prepass_pipeline: Res<PrepassPipeline>,
    material_bind_group_allocators: Res<MaterialBindGroupAllocators>,
    render_materials: Res<ErasedRenderAssets<PreparedMaterial>>,
    meshlet_pipelines: Res<MeshletPipelines>,
    mut mesh_vertex_buffer_layouts: ResMut<MeshVertexBufferLayouts>,
    mut views: Query<
        (
            &mut MeshletViewMaterialsPrepass,
            &mut MeshletViewMaterialsDeferredGBufferPrepass,
            &ExtractedView,
            AnyOf<(&NormalPrepass, &MotionVectorPrepass, &DeferredPrepass)>,
        ),
        With<Camera3d>,
    >,
) {
    let fake_vertex_buffer_layout = &fake_vertex_buffer_layout(&mut mesh_vertex_buffer_layouts);

    for (
        mut materials,
        mut deferred_materials,
        view,
        (normal_prepass, motion_vector_prepass, deferred_prepass),
    ) in &mut views
    {
        let mut view_key = MeshPipelineKey::from_msaa_samples(1)
            | MeshPipelineKey::from_target_format(view.target_format);

        if normal_prepass.is_some() {
            view_key |= MeshPipelineKey::NORMAL_PREPASS;
        }
        if motion_vector_prepass.is_some() {
            view_key |= MeshPipelineKey::MOTION_VECTOR_PREPASS;
        }

        view_key |= MeshPipelineKey::from_primitive_topology_and_strip_index(
            PrimitiveTopology::TriangleList,
            None,
        );

        // Those of the meshlet instances: nothing else is drawn with these pipelines, and a
        // standard mesh's material would compile one for nobody. So a mesh swapped to meshlets while
        // it is on screen is left out for the frames its first such pipeline compiles.
        for material_id in instance_manager.materials().collect::<Vec<_>>() {
            let Some(material) = render_materials.get(material_id) else {
                continue;
            };
            let type_id = material_id.type_id();
            let Some(material_bind_group_allocator) = material_bind_group_allocators.get(&type_id)
            else {
                continue;
            };

            if !meshlet_material_alpha_drawn(&material.properties) {
                continue;
            }

            let material_wants_deferred = matches!(
                material.properties.render_method,
                OpaqueRendererMethod::Deferred
            );
            // Per material: a view key changed here would leak into every later material, so a
            // forward material after a deferred one would draw into the G-buffer pass.
            let mut view_key = view_key;
            if deferred_prepass.is_some() && material_wants_deferred {
                view_key |= MeshPipelineKey::DEFERRED_PREPASS;
            } else if normal_prepass.is_none() && motion_vector_prepass.is_none() {
                continue;
            }

            let erased_key = ErasedMaterialPipelineKey {
                mesh_key: ErasedMeshPipelineKey::new(view_key),
                material_key: material.properties.material_key.clone(),
                type_id,
            };
            // With the pipeline: the faces the material culls.
            let (pipeline_id, cull_mode) = if let Some(&cached) = cache.get(&erased_key) {
                cached
            } else {
                let material_pipeline_specializer = PrepassPipelineSpecializer {
                    pipeline: prepass_pipeline.clone(),
                    properties: material.properties.clone(),
                };
                let Ok(material_pipeline_descriptor) = material_pipeline_specializer
                    .specialize(erased_key.clone(), fake_vertex_buffer_layout)
                else {
                    continue;
                };
                let cull_mode = material_pipeline_descriptor.primitive.cull_mode;
                let material_fragment = material_pipeline_descriptor.fragment.unwrap();

                let mut shader_defs = material_fragment.shader_defs;
                shader_defs.push("MESHLET_MESH_MATERIAL_PASS".into());

                let view_layout = if view_key.contains(MeshPipelineKey::MOTION_VECTOR_PREPASS) {
                    prepass_pipeline.view_layout_motion_vectors.clone()
                } else {
                    prepass_pipeline.view_layout_no_motion_vectors.clone()
                };

                let fragment_shader = if view_key.contains(MeshPipelineKey::DEFERRED_PREPASS) {
                    material
                        .properties
                        .get_shader(MeshletDeferredFragmentShader)
                        .unwrap_or(meshlet_pipelines.meshlet_mesh_material.clone())
                } else {
                    material
                        .properties
                        .get_shader(MeshletPrepassFragmentShader)
                        .unwrap_or(meshlet_pipelines.meshlet_mesh_material.clone())
                };

                // The default meshlet material shader has two fragment entry points: `fragment`
                // for the main pass and `prepass_fragment` for the prepasses.
                let entry_point = if fragment_shader == meshlet_pipelines.meshlet_mesh_material {
                    Some("prepass_fragment".into())
                } else {
                    None
                };

                let pipeline_descriptor = RenderPipelineDescriptor {
                    label: material_pipeline_descriptor.label,
                    layout: vec![
                        view_layout,
                        prepass_pipeline.empty_layout.clone(),
                        resource_manager.material_shade_bind_group_layout.clone(),
                        material
                            .properties
                            .material_layout
                            .as_ref()
                            .unwrap()
                            .clone(),
                    ],
                    vertex: VertexState {
                        shader: meshlet_pipelines.meshlet_mesh_material.clone(),
                        shader_defs: shader_defs.clone(),
                        entry_point: material_pipeline_descriptor.vertex.entry_point,
                        constants: material_pipeline_descriptor.vertex.constants,
                        ..default()
                    },
                    primitive: PrimitiveState::default(),
                    depth_stencil: Some(DepthStencilState {
                        format: TextureFormat::Depth16Unorm,
                        depth_write_enabled: Some(false),
                        depth_compare: Some(CompareFunction::Equal),
                        stencil: StencilState::default(),
                        bias: DepthBiasState::default(),
                    }),
                    fragment: Some(FragmentState {
                        shader: fragment_shader,
                        shader_defs,
                        entry_point,
                        targets: material_fragment.targets,
                        constants: material_fragment.constants,
                    }),
                    ..default()
                };

                let pipeline_id = distinct.queue(pipeline_descriptor, |descriptor| {
                    pipeline_cache.queue_render_pipeline(descriptor)
                });
                cache.insert(erased_key, (pipeline_id, cull_mode));
                (pipeline_id, cull_mode)
            };
            instance_manager.set_material_cull_mode(material_id, cull_mode);

            let material_id = instance_manager.get_material_id(material_id);
            let Some(material_bind_group) =
                material_bind_group_allocator.get(material.binding.group)
            else {
                continue;
            };
            let Some(bind_group) = material_bind_group.bind_group() else {
                continue;
            };

            let item = (material_id, pipeline_id, (*bind_group).clone());
            if view_key.contains(MeshPipelineKey::DEFERRED_PREPASS) {
                deferred_materials.push(item);
            } else {
                materials.push(item);
            }
        }
    }
}

// Meshlet materials don't use a traditional vertex buffer, but the material specialization requires one.
pub(super) fn fake_vertex_buffer_layout(
    layouts: &mut MeshVertexBufferLayouts,
) -> MeshVertexBufferLayoutRef {
    layouts.insert(MeshVertexBufferLayout::new(
        vec![
            Mesh::ATTRIBUTE_POSITION.id,
            Mesh::ATTRIBUTE_NORMAL.id,
            Mesh::ATTRIBUTE_UV_0.id,
            Mesh::ATTRIBUTE_TANGENT.id,
        ],
        VertexBufferLayout {
            array_stride: 48,
            step_mode: VertexStepMode::Vertex,
            attributes: vec![
                VertexAttribute {
                    format: Mesh::ATTRIBUTE_POSITION.format,
                    offset: 0,
                    shader_location: 0,
                },
                VertexAttribute {
                    format: Mesh::ATTRIBUTE_NORMAL.format,
                    offset: 12,
                    shader_location: 1,
                },
                VertexAttribute {
                    format: Mesh::ATTRIBUTE_UV_0.format,
                    offset: 24,
                    shader_location: 2,
                },
                VertexAttribute {
                    format: Mesh::ATTRIBUTE_TANGENT.format,
                    offset: 32,
                    shader_location: 3,
                },
            ],
        },
        MeshAttributeCompressionFlags::empty(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_descriptors_are_queued_once() {
        let mut distinct = DistinctPipelines::default();
        let mut queued = 0;
        let mut queue = |label: &'static str| {
            let descriptor = RenderPipelineDescriptor {
                label: Some(label.into()),
                ..default()
            };
            distinct.queue(descriptor, |_| {
                queued += 1;
                CachedRenderPipelineId::new(queued)
            })
        };
        let (first, same, other) = (queue("a"), queue("a"), queue("b"));
        assert_eq!(first, same);
        assert_ne!(first, other);
        assert_eq!(queued, 2);
    }
}
