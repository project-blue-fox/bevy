//! Temporary measurement code.
#![allow(missing_docs, clippy::all, clippy::pedantic)]
use std::{collections::BTreeMap, sync::Mutex, time::Instant};

static TIMES: Mutex<BTreeMap<&'static str, Vec<u32>>> = Mutex::new(BTreeMap::new());
static COUNTS: Mutex<BTreeMap<&'static str, u64>> = Mutex::new(BTreeMap::new());

pub struct Span(&'static str, Instant);
pub fn span(name: &'static str) -> Span {
    Span(name, Instant::now())
}
impl Drop for Span {
    fn drop(&mut self) {
        let ns = self.1.elapsed().as_nanos() as u32;
        TIMES.lock().unwrap().entry(self.0).or_default().push(ns);
    }
}
pub fn count(name: &'static str, n: u64) {
    *COUNTS.lock().unwrap().entry(name).or_default() += n;
}
/// Called once per rendered frame; every 100 frames logs medians, means and counts of those frames.
pub fn frame(instances: usize, live: usize) {
    static FRAMES: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    if (FRAMES.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1) % 100 != 0 {
        return;
    }
    let mut line = format!("G2DIAG instances={instances} live={live}");
    for (name, n) in core::mem::take(&mut *COUNTS.lock().unwrap()) {
        line += &format!(" {name}={n}");
    }
    for (name, mut ns) in core::mem::take(&mut *TIMES.lock().unwrap()) {
        ns.sort_unstable();
        let sum: u64 = ns.iter().map(|&n| n as u64).sum();
        line += &format!(" {name}:med={:.1},mean={:.1},max={:.1}", ns[ns.len() / 2] as f64 / 1e3, sum as f64 / 1e3 / ns.len() as f64, ns[ns.len() - 1] as f64 / 1e3);
    }
    tracing::info!("{line}");
}

static MOVED: Mutex<Vec<bevy_ecs::entity::Entity>> = Mutex::new(Vec::new());
pub fn moved(entity: bevy_ecs::entity::Entity) {
    MOVED.lock().unwrap().push(entity);
}
/// Counts the moved instances by name.
pub fn name_moved(name: impl Fn(bevy_ecs::entity::Entity) -> Option<String>) {
    static NAMES: Mutex<BTreeMap<String, u32>> = Mutex::new(BTreeMap::new());
    static CALLS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let mut names = NAMES.lock().unwrap();
    for entity in MOVED.lock().unwrap().drain(..) {
        *names.entry(name(entity).unwrap_or_else(|| "?".into())).or_default() += 1;
    }
    if (CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1) % 1000 == 0 {
        let mut all: Vec<_> = core::mem::take(&mut *names).into_iter().collect();
        all.sort_by_key(|n| std::cmp::Reverse(n.1));
        all.truncate(12);
        tracing::info!("G2MOVED in 1000 frames: {all:?}");
    }
}
