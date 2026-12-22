//! The GPU range of the meshlet instances: slots behind the entities' own in the per-instance buffers
//! that compute passes write every frame. The only producer so far is the expansion of assemblies
//! (`assembly_manager.rs`, `expand_assemblies.wesl`).

use bevy_ecs::{
    reflect::ReflectResource,
    resource::Resource,
    system::{Commands, Res},
};
use bevy_reflect::{std_traits::ReflectDefault, Reflect};
use bevy_render::Extract;

/// How many meshlet instances compute passes may write per frame (the parts of all
/// [`MeshletAssembly3d`](super::MeshletAssembly3d)s). They live behind the entities' instances in the
/// same buffers, at about 230 bytes each. Only as much as the scene's assemblies can use is allocated,
/// nothing while it has none.
///
/// The parts of near assemblies share what the far representations of all assemblies leave: when they
/// do not fit, the assemblies that are smallest on screen are drawn far. When the far representations
/// alone need more than the budget, the range grows to hold them: geometry is never missing.
#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Reflect)]
#[reflect(Resource, Default, Clone, Debug, PartialEq)]
pub struct MeshletGpuInstanceBudget(pub u32);

impl Default for MeshletGpuInstanceBudget {
    fn default() -> Self {
        Self(1 << 18)
    }
}

/// Render world: this frame's [`MeshletGpuInstanceBudget`].
pub(crate) fn extract_meshlet_gpu_instance_budget(
    mut commands: Commands,
    budget: Extract<Res<MeshletGpuInstanceBudget>>,
) {
    commands.insert_resource(**budget);
}

/// Threads per workgroup of the expansion and of the instance culls: the GPU range is a multiple.
const WORKGROUP: u32 = 128;

/// The instances the assemblies of one prototype need.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct PartCounts {
    /// Parts near and far; 0 while that representation is not loaded, or if there is none.
    pub(crate) near: u32,
    pub(crate) far: u32,
    /// Visible assemblies of the prototype.
    pub(crate) assemblies: u32,
}

/// The size of the GPU range.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuRangePlan {
    /// Slots of the buffers.
    pub(crate) reserved: u32,
    /// How many of them the assemblies may use: the budget, or `mandatory` if that is more.
    pub(crate) limit: u32,
    /// Instances drawn whatever the budget: each assembly's far parts, or its near ones without far.
    pub(crate) mandatory: u32,
}

impl GpuRangePlan {
    /// Sizes the range for the assemblies in the scene. `reserved` is its size now, kept while it is
    /// large enough and not far too large: a new size makes the instance buffers again.
    pub(crate) fn new(
        budget: u32,
        reserved: u32,
        prototypes: impl Iterator<Item = PartCounts>,
    ) -> Self {
        let (mut mandatory, mut all_near) = (0u64, 0u64);
        for PartCounts {
            near,
            far,
            assemblies,
        } in prototypes
        {
            let least = if far == 0 { near } else { far };
            mandatory += u64::from(least) * u64::from(assemblies);
            all_near += u64::from(least.max(near)) * u64::from(assemblies);
        }
        // Far beyond what a buffer can hold, so the cast loses nothing that works.
        let clamp = |v: u64| v.min(u64::from(u32::MAX / 2)) as u32;
        let (mandatory, all_near) = (clamp(mandatory), clamp(all_near));
        if all_near == 0 {
            return Self::default();
        }
        let limit = budget.min(u32::MAX / 2).max(mandatory);
        let needed = all_near.min(limit).next_multiple_of(WORKGROUP);
        let roomy = needed
            .next_power_of_two()
            .min(limit.next_multiple_of(WORKGROUP));
        Self {
            reserved: if (needed..=roomy.saturating_mul(4)).contains(&reserved) {
                reserved
            } else {
                roomy
            },
            limit,
            mandatory,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const BUCKETS: usize = 128;

    /// `wish` of `expand_assemblies.wesl`.
    fn wish(ratio: f32) -> u32 {
        if ratio < 1.0 {
            return 0;
        }
        1 + (bevy_math::ops::log2(ratio) * 8.0).clamp(0.0, (BUCKETS - 1) as f32) as u32
    }

    /// `find_cut` of `expand_assemblies.wesl`.
    fn find_cut(plan: &GpuRangePlan, near_parts: &[u32; BUCKETS]) -> u32 {
        let mut left = plan.limit - plan.limit.min(plan.mandatory);
        for bucket in (0..BUCKETS).rev() {
            if near_parts[bucket] > left {
                return bucket as u32 + 1;
            }
            left -= near_parts[bucket];
        }
        0
    }

    /// The whole decision for assemblies of one prototype: whether each is near, and the instances
    /// written.
    fn decide(budget: u32, near: u32, far: u32, ratios: &[f32]) -> (Vec<bool>, u32, GpuRangePlan) {
        let counts = PartCounts {
            near,
            far,
            assemblies: ratios.len() as u32,
        };
        let plan = GpuRangePlan::new(budget, 0, [counts].into_iter());
        let mut near_parts = [0; BUCKETS];
        for &ratio in ratios {
            let own = wish(ratio);
            if own != 0 && near > far && far != 0 {
                near_parts[own as usize - 1] += near - far;
            }
        }
        let cut = find_cut(&plan, &near_parts);
        let is_near: Vec<bool> = ratios
            .iter()
            .map(|&ratio| far == 0 || wish(ratio) > cut)
            .collect();
        let written = is_near.iter().map(|&n| if n { near } else { far }).sum();
        (is_near, written, plan)
    }

    #[test]
    fn an_assembly_is_near_while_its_far_error_would_show() {
        let (near, written, _) = decide(1 << 18, 100, 2, &[0.5, 0.99, 1.0, 4.0, f32::INFINITY]);
        assert_eq!(near, [false, false, true, true, true]);
        assert_eq!(written, 2 * 2 + 3 * 100);
        let (near, ..) = decide(1 << 18, 100, 0, &[0.001]);
        assert_eq!(
            near,
            [true],
            "without a far representation it is always near"
        );
    }

    #[test]
    fn past_the_budget_the_smallest_on_screen_go_far_and_nothing_is_missing() {
        // Five assemblies want 100 parts each; far they need 2. 10 are mandatory, and a near one
        // takes 98 more: 206 hold two of them.
        let ratios = [2.0, 16.0, 4.0, 64.0, 0.1];
        let (near, written, plan) = decide(206, 100, 2, &ratios);
        assert_eq!(plan.mandatory, 10);
        assert_eq!(near, [false, true, false, true, false]);
        assert_eq!(written, 206);
        // One less and the second does not fit any more.
        assert_eq!(
            decide(205, 100, 2, &ratios).0,
            [false, false, false, true, false]
        );
        // The order of the assemblies does not matter.
        let reversed: Vec<f32> = ratios.iter().rev().copied().collect();
        let (mut other, ..) = decide(206, 100, 2, &reversed);
        other.reverse();
        assert_eq!(other, near);
    }

    #[test]
    fn a_smaller_assembly_does_not_take_the_room_a_larger_one_did_not_fit_in() {
        let plan = GpuRangePlan {
            reserved: 128,
            limit: 100,
            mandatory: 0,
        };
        let mut near_parts = [0; BUCKETS];
        near_parts[20] = 90;
        near_parts[10] = 50;
        near_parts[5] = 5;
        assert_eq!(
            find_cut(&plan, &near_parts),
            11,
            "bucket 5 is not drawn near"
        );
    }

    #[test]
    fn the_range_grows_past_the_budget_for_what_must_be_drawn() {
        let (near, written, plan) = decide(4, 100, 2, &[8.0; 50]);
        assert!(near.iter().all(|&n| !n));
        assert_eq!(written, 100);
        assert_eq!(plan.limit, 100);
        assert!(plan.reserved >= written);
        let (_, written, plan) = decide(4, 100, 0, &[8.0; 50]);
        assert_eq!(written, 5000, "no far representation to fall back to");
        assert!(plan.reserved >= written);
    }

    #[test]
    fn the_range_is_as_large_as_the_scene_needs() {
        let plan = |budget, reserved, assemblies| {
            let counts = PartCounts {
                near: 100,
                far: 1,
                assemblies,
            };
            GpuRangePlan::new(budget, reserved, [counts].into_iter()).reserved
        };
        assert_eq!(plan(1 << 18, 0, 0), 0, "no range without assemblies");
        assert_eq!(plan(1 << 18, 0, 1), 128);
        assert_eq!(plan(1 << 18, 0, 5), 512);
        assert_eq!(plan(1 << 18, 0, 1 << 14), 1 << 18, "never past the budget");
        assert_eq!(plan(1000, 0, 100), 1024, "a multiple of a workgroup");
        assert_eq!(plan(1 << 18, 1024, 5), 1024, "kept while it fits");
        assert_eq!(plan(1 << 18, 4096, 5), 512, "but not when far too large");
    }
}
