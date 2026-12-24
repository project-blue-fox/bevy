//! Diagnosis only: when each system of each schedule run became ready, was handed out, started and ended.
//! `BF_GAP=<file>`: a thread waits for `<file>.go` (holding a number of milliseconds), records that long and
//! writes `<file>.bin` (records) and `<file>.names`, then `<file>.done`. Off, a call costs one relaxed load.
#![allow(missing_docs, clippy::all, reason = "diagnosis")]
use alloc::{string::String, sync::Arc, vec::Vec};
use bevy_platform::sync::LazyLock;
use core::{cell::RefCell, sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed}};
use std::{sync::Mutex, time::Instant};

pub const RUN: u32 = 0;
pub const SCOPE_END: u32 = 1;
pub const RUN_END: u32 = 2;
pub const READY: u32 = 3;
pub const SPAWN: u32 = 4;
pub const START: u32 = 5;
pub const END: u32 = 6;
pub const TICK: u32 = 7;
pub const TICK_END: u32 = 8;
pub const SKIP: u32 = 9;
pub const CLOSURE: u32 = 10;

#[derive(Clone, Copy)]
#[repr(C)]
struct Rec { t: u64, run: u32, sys: u32, kind: u32, tid: u32 }

static ON: AtomicBool = AtomicBool::new(false);
static NEXT_RUN: AtomicU32 = AtomicU32::new(1);
static NEXT_EXEC: AtomicU32 = AtomicU32::new(1);
static T0: LazyLock<Instant> = LazyLock::new(Instant::now);
static NAMES: Mutex<Vec<String>> = Mutex::new(Vec::new());
type Buf = Arc<Mutex<Vec<Rec>>>;
static BUFS: Mutex<Vec<(u32, String, Buf)>> = Mutex::new(Vec::new());
/// `BF_SYNC=old`: every sync point is applied on the main thread.
pub static OLD_SYNC: LazyLock<bool> = LazyLock::new(|| std::env::var("BF_SYNC").is_ok_and(|v| v == "old"));
pub static TICK_GLOBAL: LazyLock<bool> = LazyLock::new(|| std::env::var_os("BF_TICK_GLOBAL").is_some());

std::thread_local! {
    static MINE: RefCell<Option<(u32, Buf)>> = const { RefCell::new(None) };
    static LABEL: RefCell<String> = const { RefCell::new(String::new()) };
}

pub fn set_label(label: &dyn core::fmt::Debug) {
    LABEL.with(|l| *l.borrow_mut() = alloc::format!("{label:?}"));
}

/// Names of a schedule's systems; answers the executor's id.
pub fn register(executor: &str, systems: impl Iterator<Item = (String, bool, bool)>) -> u32 {
    let id = NEXT_EXEC.fetch_add(1, Relaxed);
    let label = LABEL.with(|l| l.borrow().clone());
    let mut lines = alloc::vec![alloc::format!("E\t{id}\t{executor}\t{label}")];
    for (i, (name, send, exclusive)) in systems.enumerate() {
        lines.push(alloc::format!("S\t{id}\t{i}\t{}\t{}\t{name}", send as u8, exclusive as u8));
    }
    NAMES.lock().unwrap().extend(lines);
    id
}

pub fn new_run() -> u32 {
    if ON.load(Relaxed) { NEXT_RUN.fetch_add(1, Relaxed) } else { 0 }
}

#[inline]
pub fn rec(kind: u32, run: u32, sys: usize) {
    if run != 0 && ON.load(Relaxed) { push(kind, run, sys as u32); }
}

fn push(kind: u32, run: u32, sys: u32) {
    let t = T0.elapsed().as_nanos() as u64;
    MINE.with(|m| {
        let mut m = m.borrow_mut();
        let (tid, buf) = m.get_or_insert_with(|| {
            let tid = std::fs::read_link("/proc/thread-self").ok()
                .and_then(|p| p.file_name()?.to_str()?.parse().ok()).unwrap_or(0);
            let buf: Buf = Arc::new(Mutex::new(Vec::with_capacity(1 << 20)));
            let name = std::thread::current().name().unwrap_or("?").into();
            BUFS.lock().unwrap().push((tid, name, buf.clone()));
            (tid, buf)
        });
        buf.lock().unwrap().push(Rec { t, run, sys, kind, tid: *tid });
    });
}

/// Starts the waiting thread when `BF_GAP` is set.
pub fn start() {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if STARTED.swap(true, Relaxed) { return; }
    let _ = *T0;
    let Some(path) = std::env::var("BF_GAP").ok() else { return };
    std::thread::Builder::new().name("gap recorder".into()).spawn(move || {
        let (go, tmp, bin) = (alloc::format!("{path}.go"), alloc::format!("{path}.tmp"), alloc::format!("{path}.bin"));
        loop {
            std::thread::sleep(core::time::Duration::from_millis(50));
            let Ok(ms) = std::fs::read_to_string(&go) else { continue };
            let _ = std::fs::remove_file(&go);
            ON.store(true, Relaxed);
            std::thread::sleep(core::time::Duration::from_millis(ms.trim().parse().unwrap_or(4000)));
            ON.store(false, Relaxed);
            std::thread::sleep(core::time::Duration::from_millis(100));
            let mut bytes: Vec<u8> = Vec::new();
            let mut threads = String::new();
            for (tid, name, buf) in BUFS.lock().unwrap().iter() {
                threads.push_str(&alloc::format!("T\t{tid}\t{name}\n"));
                for r in buf.lock().unwrap().drain(..) {
                    bytes.extend(r.t.to_le_bytes());
                    for v in [r.run, r.sys, r.kind, r.tid] { bytes.extend(v.to_le_bytes()); }
                }
            }
            let _ = std::fs::write(&tmp, &bytes);
            let _ = std::fs::write(alloc::format!("{path}.names"), NAMES.lock().unwrap().join("\n") + "\n" + &threads);
            let _ = std::fs::rename(&tmp, &bin);
            let _ = std::fs::write(alloc::format!("{path}.done"), "");
        }
    }).unwrap();
}
