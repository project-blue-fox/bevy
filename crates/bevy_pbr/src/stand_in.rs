//! Stand-in groups: which drawn object a coarse ray-tracing stand-in stands in for.
//!
//! Ray-traced lighting can trace a coarse stand-in in place of finer geometry that is drawn (for
//! example a simplified level of a virtual geometry mesh). A ray that starts on the drawn surface can
//! begin just inside its own stand-in and hit the stand-in's back face at once. Such a hit may be
//! skipped, but only on the object the ray started on: other objects' stand-ins, thin geometry and
//! interiors must still be hit. A [`StandInGroup`] names the object; the meshlet renderer resolves it
//! per pixel ([`ViewStandInGroups`]) for views that ask for it ([`RequestStandInGroups`]).

use bevy_ecs::{component::Component, reflect::ReflectComponent};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::render_resource::TextureView;
use core::num::NonZeroU32;

/// The drawn object a ray-tracing stand-in stands in for. Every drawn meshlet mesh of the object and
/// every stand-in of it (all its levels) carry the same group.
#[derive(Component, Clone, Copy, Debug, PartialEq, Eq, Hash, Reflect)]
#[reflect(Component, Default, Clone, PartialEq)]
pub struct StandInGroup(pub NonZeroU32);

impl Default for StandInGroup {
    fn default() -> Self {
        Self(NonZeroU32::MIN)
    }
}

impl StandInGroup {
    /// The value the GPU sees: the group, or 0 for none.
    pub fn gpu_value(group: Option<&Self>) -> u32 {
        group.map_or(0, |g| g.0.get())
    }
}

/// Render world, on a view: asks the meshlet renderer for [`ViewStandInGroups`] in this frame.
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct RequestStandInGroups;

/// Render world, on a view that asked with [`RequestStandInGroups`] and draws virtual geometry: the
/// [`StandInGroup`] of the meshlet instance each pixel shows (`R32Uint`, 0 for none, for no group
/// and where no meshlet was drawn). Valid for the frame it was made in.
#[derive(Component, Clone)]
pub struct ViewStandInGroups(pub TextureView);
