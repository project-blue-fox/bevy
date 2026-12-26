//! The masked raster bins of a virtual shadow map's meshlet chain (`virtual_shadow.rs`), so alpha-masked
//! meshlets cast the shadow of their mask there too (Nanite's programmable raster for virtual shadow maps).
//!
//! The chain's cluster cull queues the masked clusters of every clipmap level in the meshlet passes'
//! shared staging queue and counts them per bin and raster. `virtual_shadow_bins.wesl` gives each bin its
//! ranges of the chain's own cluster list, between the opaque software and hardware clusters, and moves
//! the queued clusters there. Every bin then draws with its two virtual shadow map pipelines
//! ([`super::raster_bins`]): the material type's mask shader, writing the pages under each cluster's
//! clipmap level. Without masked bins in the scene, nothing of this runs but one read per cluster in the
//! cull (its instance's bin).

use super::{
    instance_manager::InstanceManager, meshlet_mesh_manager::MeshletMeshManager,
    page_state::MeshletPages, raster_bins::MeshletRasterBins, resource_manager::ResourceManager,
};
use bevy_asset::{load_embedded_asset, AssetServer};
use bevy_render::{
    render_resource::{binding_types::*, *},
    renderer::RenderDevice,
};
use bevy_utils::default;

/// The pipelines and layouts of the bins' passes (the bins' rasters are in [`MeshletRasterBins`]).
pub(crate) struct VirtualShadowBinPipelines {
    /// Group 1 of the chain's `cull_clusters`.
    pub(crate) cull_layout: BindGroupLayoutDescriptor,
    /// Group 0 of both passes.
    bins_layout: BindGroupLayoutDescriptor,
    /// Group 1 of the reserve.
    args_layout: BindGroupLayoutDescriptor,
    reserve: CachedComputePipelineId,
    scatter: CachedComputePipelineId,
}

impl VirtualShadowBinPipelines {
    pub(crate) fn new(asset_server: &AssetServer, pipeline_cache: &PipelineCache) -> Self {
        let shader = load_embedded_asset!(asset_server, "virtual_shadow_bins.wesl");
        let read = || storage_buffer_read_only_sized(false, None);
        let write = || storage_buffer_sized(false, None);
        let cull_layout = BindGroupLayoutDescriptor::new(
            "meshlet_virtual_shadow_cull_bins_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (read(), write(), write(), write()),
            ),
        );
        let bins_layout = BindGroupLayoutDescriptor::new(
            "meshlet_virtual_shadow_bins_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (write(), read(), read(), write(), read(), write()),
            ),
        );
        let args_layout = BindGroupLayoutDescriptor::new(
            "meshlet_virtual_shadow_bins_args_layout",
            &BindGroupLayoutEntries::sequential(
                ShaderStages::COMPUTE,
                (write(), read(), write(), write(), write()),
            ),
        );
        let compute = |entry: &'static str, layout| {
            pipeline_cache.queue_compute_pipeline(ComputePipelineDescriptor {
                label: Some(format!("meshlet_virtual_shadow_{entry}").into()),
                layout,
                // [bin_count, rightmost_slot, dispatch_width]
                immediate_size: 12,
                shader: shader.clone(),
                entry_point: Some(entry.into()),
                ..default()
            })
        };
        Self {
            reserve: compute(
                "reserve_masked_bins",
                vec![bins_layout.clone(), args_layout.clone()],
            ),
            scatter: compute("scatter_masked_bins", vec![bins_layout.clone()]),
            cull_layout,
            bins_layout,
            args_layout,
        }
    }
}

/// What the bins of one virtual shadow map share with its chain.
pub(crate) struct VirtualShadowBinInputs<'a> {
    pub(crate) state: &'a Buffer,
    pub(crate) software_count: &'a Buffer,
    pub(crate) raster_clusters: &'a Buffer,
    pub(crate) raster_rects: &'a Buffer,
    /// `raster_rects` of the clusters in the staging queue, by their slot there.
    pub(crate) masked_rects: &'a Buffer,
    pub(crate) pool_view: &'a TextureView,
    pub(crate) view: BindingResource<'a>,
}

/// Per camera and frame: the bins' buffers and bind groups.
pub(crate) struct VirtualShadowBinResources {
    /// Group 1 of the chain's `cull_clusters`.
    pub(crate) cull_bind_group: BindGroup,
    /// `None` while the scene has no masked bins.
    draws: Option<BinDraws>,
}

struct BinDraws {
    bin_count: u32,
    bins_bind_group: BindGroup,
    args_bind_group: BindGroup,
    /// Group 0 of the bins' rasters.
    raster_bind_group: BindGroup,
    /// One [`DrawIndirectArgs`] and one [`DispatchIndirectArgs`] per bin (bin 0's unused), written by
    /// the reserve.
    draw_args: Buffer,
    software_args: Buffer,
    scatter_dispatch: Buffer,
}

impl VirtualShadowBinResources {
    pub(crate) fn new(
        device: &RenderDevice,
        pipeline_cache: &PipelineCache,
        pipelines: &VirtualShadowBinPipelines,
        bins: &MeshletRasterBins,
        resource_manager: &ResourceManager,
        instance_manager: &InstanceManager,
        mesh_manager: &MeshletMeshManager,
        mesh_pages: &MeshletPages,
        inputs: VirtualShadowBinInputs,
    ) -> Self {
        let bin_count = bins.bin_count();
        let buffer = |label, size: u64, usage| {
            device.create_buffer(&BufferDescriptor {
                label: Some(label),
                size,
                usage: BufferUsages::STORAGE | usage,
                mapped_at_creation: false,
            })
        };
        // As the per-view chain's (`resource_manager.rs`): a 16-byte head and 32 bytes per bin, zeroed.
        let masked_bins = buffer(
            "meshlet_virtual_shadow_raster_bins",
            16 + 32 * u64::from(bin_count),
            BufferUsages::empty(),
        );
        let staging = resource_manager.masked_staging();
        let instance_raster_bins = instance_manager.instance_raster_bins.binding().unwrap();
        let cull_bind_group = device.create_bind_group(
            "meshlet_virtual_shadow_cull_bins",
            &pipeline_cache.get_bind_group_layout(&pipelines.cull_layout),
            &BindGroupEntries::sequential((
                instance_raster_bins.clone(),
                masked_bins.as_entire_binding(),
                staging.as_entire_binding(),
                inputs.masked_rects.as_entire_binding(),
            )),
        );
        let draws = bins.has_masked_bins().then(|| {
            let draw_args = buffer(
                "meshlet_virtual_shadow_masked_draw_args",
                size_of::<DrawIndirectArgs>() as u64 * u64::from(bin_count),
                BufferUsages::INDIRECT,
            );
            let software_args = buffer(
                "meshlet_virtual_shadow_masked_software_args",
                size_of::<DispatchIndirectArgs>() as u64 * u64::from(bin_count),
                BufferUsages::INDIRECT,
            );
            let scatter_dispatch = buffer(
                "meshlet_virtual_shadow_scatter_dispatch",
                size_of::<DispatchIndirectArgs>() as u64,
                BufferUsages::INDIRECT,
            );
            BinDraws {
                bin_count,
                bins_bind_group: device.create_bind_group(
                    "meshlet_virtual_shadow_bins",
                    &pipeline_cache.get_bind_group_layout(&pipelines.bins_layout),
                    &BindGroupEntries::sequential((
                        masked_bins.as_entire_binding(),
                        instance_raster_bins,
                        staging.as_entire_binding(),
                        inputs.raster_clusters.as_entire_binding(),
                        inputs.masked_rects.as_entire_binding(),
                        inputs.raster_rects.as_entire_binding(),
                    )),
                ),
                args_bind_group: device.create_bind_group(
                    "meshlet_virtual_shadow_bins_args",
                    &pipeline_cache.get_bind_group_layout(&pipelines.args_layout),
                    &BindGroupEntries::sequential((
                        inputs.state.as_entire_binding(),
                        inputs.software_count.as_entire_binding(),
                        draw_args.as_entire_binding(),
                        software_args.as_entire_binding(),
                        scatter_dispatch.as_entire_binding(),
                    )),
                ),
                raster_bind_group: device.create_bind_group(
                    "meshlet_virtual_shadow_masked_raster",
                    &pipeline_cache.get_bind_group_layout(
                        &resource_manager
                            .visibility_buffer_masked_raster_shadow_view_bind_group_layout,
                    ),
                    &BindGroupEntries::sequential((
                        inputs.raster_clusters.as_entire_binding(),
                        mesh_manager.meshlets.binding(),
                        mesh_pages.buffer().as_entire_binding(),
                        instance_manager.instance_uniforms.binding().unwrap(),
                        resource_manager
                            .visibility_buffer_raster_cluster_prev_counts
                            .as_entire_binding(),
                        inputs.software_count.as_entire_binding(),
                        inputs.pool_view,
                        inputs.view,
                        masked_bins.as_entire_binding(),
                    )),
                ),
                draw_args,
                software_args,
                scatter_dispatch,
            }
        });
        Self {
            cull_bind_group,
            draws,
        }
    }

    /// The bins' passes for this frame; `Err` while a pipeline is missing (the frame's pages would be
    /// cached without the masked casters).
    pub(crate) fn passes<'a>(
        &'a self,
        pipelines: &VirtualShadowBinPipelines,
        bins: &'a MeshletRasterBins,
        pipeline_cache: &'a PipelineCache,
        rightmost_slot: u32,
        dispatch_width: u32,
    ) -> Result<Option<VirtualShadowBinPasses<'a>>, PipelinesMissing> {
        let Some(draws) = &self.draws else {
            return Ok(None);
        };
        let compute = |id| {
            pipeline_cache
                .get_compute_pipeline(id)
                .ok_or(PipelinesMissing)
        };
        Ok(Some(VirtualShadowBinPasses {
            draws,
            reserve: compute(pipelines.reserve)?,
            scatter: compute(pipelines.scatter)?,
            bins: bins
                .bins
                .iter()
                .map(|bin| {
                    Ok(BinPipelines {
                        hardware: pipeline_cache
                            .get_render_pipeline(bin.pipelines.virtual_shadow_hardware)
                            .ok_or(PipelinesMissing)?,
                        software: compute(bin.pipelines.virtual_shadow_software)?,
                        material_bind_group: &bin.bind_group,
                    })
                })
                .collect::<Result<_, _>>()?,
            rightmost_slot,
            dispatch_width,
        }))
    }
}

pub(crate) struct PipelinesMissing;

struct BinPipelines<'a> {
    hardware: &'a RenderPipeline,
    software: &'a ComputePipeline,
    material_bind_group: &'a BindGroup,
}

/// Records the bins' passes into the chain's.
pub(crate) struct VirtualShadowBinPasses<'a> {
    draws: &'a BinDraws,
    reserve: &'a ComputePipeline,
    scatter: &'a ComputePipeline,
    /// Bin 1 and up.
    bins: Vec<BinPipelines<'a>>,
    rightmost_slot: u32,
    dispatch_width: u32,
}

impl VirtualShadowBinPasses<'_> {
    /// After `prepare_raster`: the bins' ranges, then the clusters in them.
    pub(crate) fn reserve_and_scatter(&self, pass: &mut ComputePass) {
        let constants = [
            self.draws.bin_count,
            self.rightmost_slot,
            self.dispatch_width,
        ];
        pass.set_pipeline(self.reserve);
        pass.set_bind_group(0, &self.draws.bins_bind_group, &[]);
        pass.set_bind_group(1, &self.draws.args_bind_group, &[]);
        pass.set_immediates(0, bytemuck::cast_slice(&constants));
        pass.dispatch_workgroups(1, 1, 1);
        pass.set_pipeline(self.scatter);
        pass.set_immediates(0, bytemuck::cast_slice(&constants));
        pass.dispatch_workgroups_indirect(&self.draws.scatter_dispatch, 0);
    }

    /// The bins' software rasters, after the opaque one (`vsm_bind_group`: its group 1).
    pub(crate) fn software_raster(
        &self,
        pass: &mut ComputePass,
        vsm_bind_group: &BindGroup,
        view_offset: u32,
    ) {
        for (index, bin) in (1u32..).zip(&self.bins) {
            pass.set_pipeline(bin.software);
            pass.set_bind_group(0, &self.draws.raster_bind_group, &[view_offset]);
            pass.set_bind_group(1, bin.material_bind_group, &[]);
            pass.set_bind_group(2, vsm_bind_group, &[]);
            pass.set_immediates(0, bytemuck::cast_slice(&[self.rightmost_slot, index]));
            pass.dispatch_workgroups_indirect(
                &self.draws.software_args,
                u64::from(index) * size_of::<DispatchIndirectArgs>() as u64,
            );
        }
    }

    /// The bins' hardware rasters, to draw after the opaque clusters in the same pass.
    pub(crate) fn hardware_draws(&self) -> impl Iterator<Item = VirtualShadowBinDraw<'_>> {
        (1u32..)
            .zip(&self.bins)
            .map(|(index, bin)| VirtualShadowBinDraw {
                pipeline: bin.hardware,
                raster_bind_group: &self.draws.raster_bind_group,
                material_bind_group: bin.material_bind_group,
                immediates: [self.rightmost_slot, index],
                args: &self.draws.draw_args,
                args_offset: u64::from(index) * size_of::<DrawIndirectArgs>() as u64,
            })
    }
}

/// One bin's hardware raster: `raster_bind_group` is group 0 (with the view's dynamic offset),
/// `material_bind_group` group 1, the map's bindings are group 2.
pub(crate) struct VirtualShadowBinDraw<'a> {
    pub(crate) pipeline: &'a RenderPipeline,
    pub(crate) raster_bind_group: &'a BindGroup,
    pub(crate) material_bind_group: &'a BindGroup,
    pub(crate) immediates: [u32; 2],
    pub(crate) args: &'a Buffer,
    pub(crate) args_offset: u64,
}

#[cfg(test)]
mod tests {
    use core::ops::Range;

    /// `reserve_masked_bins` of `virtual_shadow_bins.wesl` (keep the two alike): the slots of the cluster
    /// list each bin's software and hardware clusters get, and the clusters dropped. `opaque` and `bins`
    /// are (software, hardware) counts, the opaque ones after `prepare_raster`.
    fn reserve(slots: u32, opaque: (u32, u32), bins: &[(u32, u32)]) -> (Vec<Range<u32>>, u32) {
        let (mut software_offset, mut offset) = opaque;
        let mut free = slots - software_offset - offset;
        let mut dropped = 0;
        let mut ranges = vec![0..opaque.0, slots - opaque.1..slots];
        for &(software, hardware) in bins {
            let software_total = software.min(free);
            free -= software_total;
            ranges.push(software_offset..software_offset + software_total);
            software_offset += software_total;
            let total = hardware.min(free);
            free -= total;
            // The hardware offsets count from the back.
            ranges.push(slots - offset - total..slots - offset);
            offset += total;
            dropped += software + hardware - software_total - total;
        }
        (ranges, dropped)
    }

    #[test]
    fn the_bins_ranges_never_overlap_and_the_excess_is_dropped() {
        let cases: [(u32, (u32, u32), &[(u32, u32)]); 5] = [
            (1000, (10, 20), &[(30, 40), (50, 60)]),
            (100, (10, 20), &[(30, 40), (50, 60)]),
            (100, (60, 40), &[(1, 1)]),
            (100, (0, 0), &[(200, 5), (0, 7)]),
            (100, (0, 0), &[(0, 99), (1, 1)]),
        ];
        for (slots, opaque, bins) in cases {
            let (ranges, dropped) = reserve(slots, opaque, bins);
            let mut used = vec![false; slots as usize];
            for slot in ranges.into_iter().flatten() {
                assert!(!used[slot as usize], "slot {slot} has two clusters");
                used[slot as usize] = true;
            }
            let wanted = bins.iter().map(|b| b.0 + b.1).sum::<u32>() + opaque.0 + opaque.1;
            let drawn = used.iter().filter(|used| **used).count() as u32;
            assert_eq!(drawn, wanted.min(slots));
            assert_eq!(drawn + dropped, wanted);
        }
    }
}
