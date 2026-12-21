//! The level of detail error the meshlet cull passes allow, see [`MeshletLodError`].

use bevy_ecs::{
    reflect::ReflectResource,
    resource::Resource,
    system::{Commands, Res},
};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::Extract;

/// How coarse the meshlet level of detail may be: clusters are drawn at the coarsest level whose
/// simplification error stays below this.
///
/// The default of 1.0 is the near-seamless cut. A higher value draws fewer, coarser clusters, for
/// example while the culling queues are nearly full (see [`MeshletCapacity`](super::MeshletCapacity),
/// which reports the value its numbers were measured with). Both occlusion passes of every view use
/// one value per frame, so the cut of a view never mixes two thresholds.
///
/// Values that are not finite or not positive count as 1.0.
#[derive(Resource, Reflect, Clone, Copy, Debug, PartialEq)]
#[reflect(Resource, Default, Clone, PartialEq)]
pub struct MeshletLodError {
    /// The threshold of the camera's and the cascades' views, in pixels (cascades: texels).
    pub pixels: f32,
    /// The threshold of the virtual shadow map, in texels of the clipmap level. Its pages are cached,
    /// so a change renders every page again: change it rarely, in coarse steps.
    pub shadow_texels: f32,
}

impl Default for MeshletLodError {
    fn default() -> Self {
        Self {
            pixels: 1.0,
            shadow_texels: 1.0,
        }
    }
}

impl MeshletLodError {
    /// The values the GPU gets.
    pub(crate) fn sanitized(self) -> Self {
        let usable = |v: f32| if v.is_finite() && v > 0.0 { v } else { 1.0 };
        Self {
            pixels: usable(self.pixels),
            shadow_texels: usable(self.shadow_texels),
        }
    }
}

/// Render world: this frame's [`MeshletLodError`], fixed for every pass of the frame.
pub(crate) fn extract_meshlet_lod_error(
    mut commands: Commands,
    error: Extract<Res<MeshletLodError>>,
) {
    commands.insert_resource(error.sanitized());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unusable_thresholds_count_as_one_pixel() {
        for bad in [0.0, -2.0, f32::NAN, f32::INFINITY] {
            let error = MeshletLodError {
                pixels: bad,
                shadow_texels: bad,
            };
            assert_eq!(error.sanitized(), MeshletLodError::default(), "{bad}");
        }
        let fine = MeshletLodError {
            pixels: 2.5,
            shadow_texels: 4.0,
        };
        assert_eq!(fine.sanitized(), fine);
    }
}
