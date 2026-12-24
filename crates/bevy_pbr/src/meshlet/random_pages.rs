//! A debug switch of geometry streaming: random closed page sets instead of the loader's. Every view
//! then has to draw each piece of the surface exactly once, at whatever level is resident
//! (engine `scripts/check-meshlet-streaming.sh`). Also the switch for logging what the views ask for.

use alloc::{vec, vec::Vec};
use bevy_ecs::{
    resource::Resource,
    system::{Commands, Res, ResMut},
};
use bevy_render::Extract;

use super::page_state::{MeshletPageId, MeshletPagePolicy, MeshletPages};

/// Debugging of meshlet geometry streaming, in the main world. Without it nothing happens.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq)]
pub struct MeshletPageDebug {
    /// Hold random closed page sets instead of loading every page. Set it before the first meshlet mesh
    /// is uploaded.
    pub random_pages: Option<MeshletRandomPages>,
    /// Log the pages the views asked for, per kind of view, every this many readbacks (0: never): those
    /// of all readbacks since the log before. The virtual shadow map renders every page again after each
    /// log, so that the next one has all that its shadows ask for.
    pub log_wanted: u32,
}

/// The page sets of [`MeshletPageDebug::random_pages`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshletRandomPages {
    pub seed: u64,
    /// The chance of a page whose parents are resident to be resident too.
    pub keep: f32,
    /// Frames until another set is drawn (0: the set stays).
    pub frames: u32,
}

/// [`MeshletPageDebug`] in the render world.
#[derive(Resource, Default)]
pub(crate) struct MeshletPageDebugState {
    debug: MeshletPageDebug,
    frame: u64,
    /// Frames until the virtual shadow map renders every page again, while the wanted pages are logged.
    until_redraw: u32,
}

impl MeshletPageDebugState {
    pub fn log_wanted_every(&self) -> u32 {
        self.debug.log_wanted
    }

    /// Whether the virtual shadow map should render every page again this frame.
    pub fn redraw_shadows(&mut self) -> bool {
        if self.debug.log_wanted == 0 {
            return false;
        }
        if self.until_redraw > 0 {
            self.until_redraw -= 1;
            return false;
        }
        self.until_redraw = self.debug.log_wanted - 1;
        true
    }
}

pub(crate) fn extract_meshlet_page_debug(
    mut commands: Commands,
    debug: Extract<Option<Res<MeshletPageDebug>>>,
    state: Option<ResMut<MeshletPageDebugState>>,
    pages: Option<ResMut<MeshletPages>>,
) {
    let debug = debug.as_deref().copied().unwrap_or_default();
    // Before the frame's meshes are uploaded: they then keep their pages in memory.
    if debug.random_pages.is_some()
        && let Some(mut pages) = pages
        && pages.policy() != MeshletPagePolicy::Manual
    {
        pages.set_policy(MeshletPagePolicy::Manual);
    }
    match state {
        Some(mut state) => state.debug = debug,
        None => commands.insert_resource(MeshletPageDebugState {
            debug,
            ..Default::default()
        }),
    }
}

/// Which pages of a mesh the set of `epoch` holds: each by chance, if all its parents are held. Parents
/// come before their children.
pub(crate) fn closed_set<'a>(
    random: MeshletRandomPages,
    epoch: u64,
    mesh: u32,
    parents: impl Iterator<Item = &'a [u32]>,
) -> Vec<bool> {
    let mut held: Vec<bool> = Vec::new();
    for (page, parents) in parents.enumerate() {
        let mut word = random
            .seed
            .wrapping_add(epoch.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .wrapping_add(
                (u64::from(mesh) << 32 | page as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9),
            );
        word ^= word >> 30;
        word = word.wrapping_mul(0x94d0_49bb_1331_11eb);
        word ^= word >> 31;
        let chance = (word >> 40) as f32 / (1u64 << 24) as f32;
        held.push(chance < random.keep && parents.iter().all(|&parent| held[parent as usize]));
    }
    held
}

/// Loads and evicts until the resident pages are the debug switch's set.
pub(crate) fn hold_random_meshlet_pages(
    mut state: ResMut<MeshletPageDebugState>,
    mut pages: ResMut<MeshletPages>,
) {
    let Some(random) = state.debug.random_pages else {
        return;
    };
    let epoch = state
        .frame
        .checked_div(u64::from(random.frames))
        .unwrap_or(0);
    state.frame += 1;

    let mut evict = Vec::new();
    let mut load = Vec::new();
    for mesh in pages.meshes() {
        let id = mesh.id();
        let held = closed_set(
            random,
            epoch,
            id,
            (0..mesh.page_count()).map(|page| mesh.parents(page)),
        );
        let mut leaving = vec![];
        for (page, &held) in held.iter().enumerate() {
            let page = page as u32;
            if held != mesh.is_resident(page) {
                let id = MeshletPageId { mesh: id, page };
                if held {
                    if let Some(words) = mesh.memory(page) {
                        load.push((id, words.into()));
                    }
                } else {
                    leaving.push(id);
                }
            }
        }
        // Children first.
        evict.extend(leaving.into_iter().rev());
    }
    // What the pass that patches the tables is not ready for is tried again next frame.
    for page in evict {
        let _ = pages.evict(page);
    }
    for (page, words) in load {
        let _ = pages.load(page, words);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sets_are_closed_and_differ_by_seed_and_epoch() {
        // A chain of 64 pages with a second parent every third page.
        let parents: Vec<Vec<u32>> = (0..64u32)
            .map(|page| match page {
                0..8 => Vec::new(),
                _ if page % 3 == 0 => vec![page - 8, page - 7],
                _ => vec![page - 8],
            })
            .collect();
        let set = |seed, keep, epoch| {
            let random = MeshletRandomPages {
                seed,
                keep,
                frames: 0,
            };
            closed_set(random, epoch, 3, parents.iter().map(Vec::as_slice))
        };
        assert!(set(1, 1.0, 0).iter().all(|&held| held));
        assert!(!set(1, 0.0, 0).iter().any(|&held| held));
        let some = set(1, 0.8, 0);
        assert!(some.iter().any(|&held| held) && !some.iter().all(|&held| held));
        for (page, parents) in parents.iter().enumerate() {
            assert!(!some[page] || parents.iter().all(|&parent| some[parent as usize]));
        }
        assert_ne!(some, set(2, 0.8, 0));
        assert_ne!(some, set(1, 0.8, 1));
    }
}
