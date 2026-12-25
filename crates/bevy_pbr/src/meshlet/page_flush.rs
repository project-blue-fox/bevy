//! What a frame does with the pages before its first cull: loads those that wait, writes their bytes
//! into the pool and patches the tables (`patch_tables.wesl`), all submitted before the frame's own
//! work.

use bevy_asset::{load_embedded_asset, AssetServer};
use bevy_ecs::{
    resource::Resource,
    system::{Commands, Res, ResMut},
};
use bevy_render::{
    render_resource::{
        binding_types::{storage_buffer_read_only_sized, storage_buffer_sized},
        BindGroupEntries, BindGroupLayout, BindGroupLayoutDescriptor, BindGroupLayoutEntries,
        BindingResource, BufferInitDescriptor, BufferUsages, CachedComputePipelineId,
        CachedPipelineState, CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline,
        ComputePipelineDescriptor, PipelineCache, ShaderStages,
    },
    renderer::{RenderDevice, RenderQueue},
};
use bevy_shader::ShaderCacheError;

use super::{
    capacity::MeshletCapacityReport, meshlet_mesh_manager::MeshletMeshManager, page_pool::Table,
    page_state::MeshletPages,
};

/// Patches of one dispatch: as many workgroups of 64 as one dimension takes.
const PATCHES_PER_DISPATCH: usize = 65535 * 64;

#[derive(Resource)]
pub struct MeshletPatchPipeline {
    layout: BindGroupLayoutDescriptor,
    pipeline: CachedComputePipelineId,
}

pub fn init_meshlet_patch_pipeline(
    mut commands: Commands,
    pipeline_cache: Res<PipelineCache>,
    asset_server: Res<AssetServer>,
) {
    let layout = BindGroupLayoutDescriptor::new(
        "meshlet_patch_tables_bind_group_layout",
        &BindGroupLayoutEntries::sequential(
            ShaderStages::COMPUTE,
            (
                storage_buffer_read_only_sized(false, None),
                storage_buffer_sized(false, None),
            ),
        ),
    );
    let pipeline = pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
        label: Some("meshlet_patch_tables".into()),
        layout: vec![layout.clone()],
        shader: load_embedded_asset!(asset_server.as_ref(), "patch_tables.wesl"),
        entry_point: Some("patch_tables".into()),
        ..Default::default()
    });
    commands.insert_resource(MeshletPatchPipeline { layout, pipeline });
}

/// Before the pages of a frame are planned: a page of a mesh on the GPU is loaded or evicted only if this frame
/// can patch the tables too. A shader reload takes the pipeline away for some frames.
pub fn check_meshlet_patch_pipeline(
    mut pages: ResMut<MeshletPages>,
    patch_pipeline: Res<MeshletPatchPipeline>,
    pipeline_cache: Res<PipelineCache>,
) {
    pages.set_patch_ready(
        pipeline_cache
            .get_compute_pipeline(patch_pipeline.pipeline)
            .is_some(),
    );
    // A shader that is still loading is an error too, and passes.
    if let CachedPipelineState::Err(
        error @ (ShaderCacheError::ProcessShaderError(_) | ShaderCacheError::CreateShaderModule(_)),
    ) = pipeline_cache.get_compute_pipeline_state(patch_pipeline.pipeline)
    {
        bevy_log::error_once!(
            "The meshlet page patch pipeline failed, meshlet meshes stay coarse: {error}"
        );
    }
}

pub fn flush_meshlet_pages(
    mut pages: ResMut<MeshletPages>,
    mesh_manager: Res<MeshletMeshManager>,
    patch_pipeline: Res<MeshletPatchPipeline>,
    pipeline_cache: Res<PipelineCache>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    report: Res<MeshletCapacityReport>,
) {
    let pipeline = pipeline_cache.get_compute_pipeline(patch_pipeline.pipeline);
    pages.fill();
    pages.write(&render_queue);
    if let Some(pipeline) = pipeline
        && pages.has_patches()
    {
        patch_tables(
            &mut pages,
            [
                (Table::Bvh, mesh_manager.bvh_nodes.binding()),
                (Table::CullData, mesh_manager.meshlet_cull_data.binding()),
                (Table::Meshlets, mesh_manager.meshlets.binding()),
            ],
            pipeline,
            &pipeline_cache.get_bind_group_layout(&patch_pipeline.layout),
            &render_device,
            &render_queue,
        );
    }
    report.set_buffers(mesh_manager.stats(&pages));
}

/// Writes the queued patches into the tables and forgets them.
fn patch_tables(
    pages: &mut MeshletPages,
    tables: [(Table, BindingResource); 3],
    pipeline: &ComputePipeline,
    layout: &BindGroupLayout,
    render_device: &RenderDevice,
    render_queue: &RenderQueue,
) {
    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor {
        label: Some("meshlet_patch_tables"),
    });
    for (table, buffer) in tables {
        for patches in pages.take_patches(table).chunks(PATCHES_PER_DISPATCH) {
            let patch_buffer = render_device.create_buffer_with_data(&BufferInitDescriptor {
                label: Some("meshlet_table_patches"),
                contents: bytemuck::cast_slice(patches),
                usage: BufferUsages::STORAGE,
            });
            let bind_group = render_device.create_bind_group(
                "meshlet_patch_tables_bind_group",
                layout,
                &BindGroupEntries::sequential((patch_buffer.as_entire_binding(), buffer.clone())),
            );
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("meshlet_patch_tables"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &bind_group, &[]);
            pass.dispatch_workgroups((patches.len() as u32).div_ceil(64), 1, 1);
        }
    }
    render_queue.submit([encoder.finish()]);
}

#[cfg(all(test, feature = "meshlet_processor"))]
mod tests {
    use super::*;
    use crate::meshlet::{
        page_state::{MeshletPageId, MeshletPagePolicy},
        pages::tests::terrain,
        MeshletMesh,
    };
    use alloc::{sync::Arc, vec::Vec};
    use bevy_asset::Assets;
    use bevy_platform::future::block_on;
    use bevy_render::render_resource::{Buffer, BufferDescriptor, MapMode, PollType};

    fn read(device: &RenderDevice, queue: &RenderQueue, buffer: &Buffer, size: u64) -> Vec<u32> {
        let copy = device.create_buffer(&BufferDescriptor {
            label: None,
            size,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(buffer, 0, &copy, 0, size);
        queue.submit([encoder.finish()]);
        copy.slice(..).map_async(MapMode::Read, Result::unwrap);
        device.poll(PollType::wait_indefinitely()).unwrap();
        bytemuck::cast_slice(&copy.slice(..).get_mapped_range().unwrap()).to_vec()
    }

    /// What the patch pass writes is what a mesh uploaded with the same pages resident gets.
    #[test]
    #[ignore = "needs a GPU"]
    fn patched_tables_are_those_of_a_fresh_upload() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = block_on(instance.request_adapter(&Default::default())).expect("a GPU");
        let (device, queue) = block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .expect("a device");
        let (device, queue) = (RenderDevice::from(device), RenderQueue::new(queue));

        let shader = device
            .wgpu_device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: None,
                source: wgpu::ShaderSource::Wgsl(include_str!("patch_tables.wesl").into()),
            });
        let pipeline =
            device
                .wgpu_device()
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: None,
                    layout: None,
                    module: &shader,
                    entry_point: Some("patch_tables"),
                    compilation_options: Default::default(),
                    cache: None,
                });
        let layout = BindGroupLayout::from(pipeline.get_bind_group_layout(0));
        let pipeline = ComputePipeline::from(pipeline);

        let mut manager = MeshletMeshManager::new(1 << 30, Default::default(), &device);
        let mut pages = MeshletPages::new(1 << 30, &device);
        pages.set_budget(64 << 20);
        pages.set_policy(MeshletPagePolicy::Manual);
        pages.set_patch_ready(true);
        let mut assets = Assets::<MeshletMesh>::default();
        let mesh = assets
            .add(MeshletMesh::from_flat(&terrain(220, 40.0)).unwrap())
            .id();
        manager.upload([mesh].into_iter(), &mut assets, &mut pages, &device, &queue);
        manager.write(&queue);
        pages.write(&queue);
        let uploaded = pages.meshes().next().unwrap();
        let id = uploaded.id();
        let words: Vec<Arc<[u32]>> = (0..uploaded.page_count())
            .map(|page| uploaded.memory(page).unwrap().into())
            .collect();
        assert!(words.len() > 2, "several pages");

        let check = |pages: &mut MeshletPages, manager: &MeshletMeshManager, what: &str| {
            pages.write(&queue);
            patch_tables(
                pages,
                [
                    (Table::Bvh, manager.bvh_nodes.binding()),
                    (Table::CullData, manager.meshlet_cull_data.binding()),
                    (Table::Meshlets, manager.meshlets.binding()),
                ],
                &pipeline,
                &layout,
                &device,
                &queue,
            );
            let expected = pages.tables(id).unwrap();
            for (buffer, expected) in [
                (manager.bvh_nodes.buffer(), expected.bvh),
                (manager.meshlet_cull_data.buffer(), expected.cull_data),
                (manager.meshlets.buffer(), expected.records),
            ] {
                let size = expected.len() as u64 * 4;
                let found = read(&device, &queue, buffer, size);
                let differing: Vec<_> = (0..expected.len())
                    .filter(|&i| found[i] != expected[i])
                    .collect();
                assert!(
                    differing.is_empty(),
                    "{what}: {} of {} words of a table differ, the first {:?}",
                    differing.len(),
                    expected.len(),
                    differing.first().map(|&i| (i, found[i], expected[i]))
                );
            }
        };
        check(&mut pages, &manager, "nothing resident");
        for (page, words) in words.iter().enumerate() {
            let page = page as u32;
            pages
                .load(MeshletPageId { mesh: id, page }, words.clone())
                .unwrap();
        }
        check(&mut pages, &manager, "all resident");
        let count = words.len() as u32;
        for page in (count / 2..count).rev() {
            pages.evict(MeshletPageId { mesh: id, page }).unwrap();
        }
        check(&mut pages, &manager, "half evicted");
    }
}
