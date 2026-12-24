//! Diffuse indirect light from a texture of the host ([`ViewDiffuseIndirect`]), such as the output of
//! a screen-space or ray-traced global illumination pass.

use bevy_ecs::{
    component::Component,
    resource::Resource,
    world::{FromWorld, World},
};
use bevy_render::{
    render_resource::{
        Extent3d, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages, TextureView,
        TextureViewDescriptor,
    },
    renderer::RenderDevice,
};

use crate::MeshPipelineKey;

/// Render world, on a camera: the diffuse indirect light of its opaque and alpha-masked surfaces comes
/// from a texture, one texel per pixel. For those it takes the place of irradiance volumes and of the
/// diffuse part of environment maps; only a lightmap goes before it. Specular light, the light that
/// passes through a surface from behind and the ambient light (which adds to every source) stay.
///
/// # The texture
///
/// - **Format**: [`TextureFormat::R32Uint`], each texel an RGB9E5 colour in the bit layout of
///   [`TextureFormat::Rgb9e5Ufloat`] (`vec3_to_rgb9e5_` in `render/rgb9e5.wesl`). A compute shader can
///   write `r32uint` everywhere, but neither `rgb9e5ufloat` nor, on every device, `rg11b10ufloat`; and it
///   takes half the memory of `rgba16float`.
/// - **Value**: irradiance divided by pi, that is the mean of the incoming radiance weighted by the
///   cosine, without albedo and before exposure: the unit of an environment map times its intensity
///   (cd/m²), at most 65408. A constant texture lights like a uniform environment map of that radiance.
///   Screen-space ambient occlusion and occlusion maps still apply to it.
/// - **Size**: at least the camera's viewport. Texel (0, 0) is the viewport's first pixel.
///
/// # Use
///
/// Insert the component in `ExtractSchedule`, because the view's pipelines are chosen from its presence
/// before resources are prepared. Set [`Self::texture`] up to `RenderSystems::PrepareResources`, and
/// write the texture before the main pass. While it is `None`, the light is black. Without the
/// component, the camera's shaders and bind group layouts are those of a camera that never had it.
///
/// Forward materials need a [`DepthPrepass`](bevy_core_pipeline::prepass::DepthPrepass) and no
/// multisampling: they read the texture only where their fragment is the surface in the prepass, the one
/// the texture was made for. Other fragments (blended and transmissive surfaces, materials without a
/// prepass) keep the other sources. A lightmapped surface that renders deferred gets the texture's light
/// on top of its lightmap, as it gets that of an environment map: the G-buffer does not tell them apart.
#[derive(Component, Clone, Debug, Default)]
pub struct ViewDiffuseIndirect {
    /// A 2D view of the texture.
    pub texture: Option<TextureView>,
}

/// One black texel, for views whose [`ViewDiffuseIndirect`] has no texture yet.
#[derive(Resource)]
pub struct DiffuseIndirectFallback(pub(crate) TextureView);

impl FromWorld for DiffuseIndirectFallback {
    fn from_world(world: &mut World) -> Self {
        // wgpu clears a texture that nothing wrote.
        let texture = world
            .resource::<RenderDevice>()
            .create_texture(&TextureDescriptor {
                label: Some("diffuse_indirect_fallback"),
                size: Extent3d::default(),
                mip_level_count: 1,
                sample_count: 1,
                dimension: TextureDimension::D2,
                format: TextureFormat::R32Uint,
                usage: TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
        Self(texture.create_view(&TextureViewDescriptor::default()))
    }
}

/// Whether the shader of a mesh pipeline with this key reads the texture: blended surfaces are not in the
/// depth prepass, so the texture holds the light of what lies behind them.
pub(crate) fn reads_diffuse_indirect(key: MeshPipelineKey) -> bool {
    key.contains(MeshPipelineKey::DIFFUSE_INDIRECT)
        && key.intersection(MeshPipelineKey::BLEND_RESERVED_BITS) == MeshPipelineKey::BLEND_OPAQUE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_opaque_surfaces_of_a_view_with_the_texture_read_it() {
        let view = MeshPipelineKey::DIFFUSE_INDIRECT | MeshPipelineKey::DEPTH_PREPASS;
        assert!(reads_diffuse_indirect(view));
        assert!(reads_diffuse_indirect(view | MeshPipelineKey::MAY_DISCARD));
        for blend in [
            MeshPipelineKey::BLEND_ALPHA,
            MeshPipelineKey::BLEND_PREMULTIPLIED_ALPHA,
            MeshPipelineKey::BLEND_MULTIPLY,
        ] {
            assert!(!reads_diffuse_indirect(view | blend));
        }
        assert!(!reads_diffuse_indirect(
            MeshPipelineKey::all()
                - MeshPipelineKey::DIFFUSE_INDIRECT
                - MeshPipelineKey::BLEND_RESERVED_BITS
        ));
    }
}
