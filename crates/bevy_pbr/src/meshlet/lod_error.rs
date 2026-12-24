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
    use bevy_math::{Mat4, Vec3};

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

    /// `lod_error_is_imperceptible` (`cull_shared.wesl`) up to its comparison: the pixels an error in the
    /// mesh's units covers, for a sphere `center` away from the camera (unscaled `radius`).
    fn error_pixels(
        projection: Mat4,
        height: f32,
        scale: f32,
        center: Vec3,
        radius: f32,
        error: f32,
    ) -> f32 {
        let world_error = error * scale;
        if projection.w_axis.w == 1.0 {
            return world_error / (2.0 / projection.y_axis.y) * height;
        }
        let near = projection.w_axis.z;
        let d = center.length() - radius * scale;
        world_error / d.max(near) * projection.y_axis.y * 0.5 * height
    }

    #[test]
    fn a_scaled_instance_has_the_error_of_a_mesh_modelled_at_that_size() {
        let center = Vec3::new(3.0, -2.0, -40.0);
        for projection in [
            Mat4::perspective_infinite_reverse_rh(0.9, 1.6, 0.1),
            Mat4::orthographic_rh(-16.0, 16.0, -10.0, 10.0, 100.0, 0.0),
        ] {
            let modelled =
                |size: f32| error_pixels(projection, 1080.0, 1.0, center, 2.0 * size, 0.01 * size);
            for scale in [0.25, 1.0, 4.0, 500.0] {
                let scaled = error_pixels(projection, 1080.0, scale, center, 2.0, 0.01);
                let expected = modelled(scale);
                assert!(
                    (scaled / expected - 1.0).abs() < 1e-5,
                    "scale {scale}: {scaled} and {expected} pixels"
                );
            }
        }
    }

    /// The mirror above proves nothing if the shader does something else: no branch may use the error
    /// before the instance's scale is on it.
    #[test]
    fn the_shader_scales_the_error_in_every_branch() {
        let source = include_str!("cull_shared.wesl");
        let function = source
            .split_once("fn lod_error_pixels(")
            .and_then(|(_, rest)| rest.split_once("\n}"))
            .unwrap()
            .0;
        let body = function.split_once('{').unwrap().1;
        assert_eq!(body.matches("simplification_error").count(), 1, "{body}");
        assert!(body.contains("let world_error = simplification_error * world_scale;"));
        assert_eq!(body.matches("let norm_error = world_error / ").count(), 2);
        // The culls' test is that function against the threshold, nothing else.
        assert!(source.contains(
            "return lod_error_pixels(lod_sphere, simplification_error, instance_id) < max_error_pixels;"
        ));
    }
}
