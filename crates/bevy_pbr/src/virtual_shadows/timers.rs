//! Opt-in GPU timers of the virtual shadow map passes, for benchmarks.
//!
//! Bevy's render diagnostics time spans with `write_timestamp` inside encoders and passes, which Metal
//! does not offer (`TIMESTAMP_QUERY_INSIDE_ENCODERS` / `_INSIDE_PASSES`), and they create a timestamp
//! query set per frame in flight, which exhausts Metal's counter sample buffers (about 32 per process)
//! and loses the device. These timers use only what Metal has, pass-boundary `timestamp_writes`
//! (`TIMESTAMP_QUERY`):
//!
//! - ONE timestamp [`QuerySet`] for the whole run, split into a ring of [`FRAME_SLOTS`] frame ranges of
//!   [`QUERIES_PER_FRAME`] queries. A frame that needs more passes leaves the rest untimed; a frame
//!   whose range is still being read back is not timed.
//! - Every virtual shadow map pass takes two queries in its descriptor (begin and end of the pass);
//!   every timed pass dispatches or draws (Metal drops empty passes, and their timestamps read 0).
//! - Frame N's range is resolved in frame N+1, in a command buffer of its own: Metal does not make an
//!   end-of-pass sample visible to a resolve in the same command buffer (spans came back reversed).
//! - Zero or reversed spans are discarded and counted.
//! - [`TOTAL_LABEL`]: from the start of the first timed virtual shadow map pass of the frame to the
//!   end of the last one, the time the whole chain takes on the GPU (other work in between included). Pass spans are
//!   durations and may overlap; their sum is not the total.
//! - The directional light's shadow cascades are timed too, under labels with [`CASCADE_PREFIX`] and
//!   their sum per frame as [`CASCADE_TOTAL_LABEL`], to compare the two. A span over several passes
//!   ([`VirtualShadowTimerState::span`]) has its begin written by the first pass and its end by the
//!   last.
//!
//! The main pass's sampling of the map is not a pass of its own and is not timed.
//!
//! Insert [`VirtualShadowGpuTimers`] in the main world to turn them on; read and reset its samples
//! there.

use alloc::{collections::BTreeMap, string::String, sync::Arc, vec::Vec};
use core::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;

use bevy_ecs::prelude::*;
use bevy_log::warn_once;
use bevy_render::{
    render_resource::*,
    renderer::{PendingCommandBuffers, RenderDevice, RenderQueue},
    settings::WgpuFeatures,
    Extract,
};

/// Frame ranges of the query set (frames between recording and reading back a range).
pub const FRAME_SLOTS: u32 = 8;
/// Queries per frame range: two per timed pass.
pub const QUERIES_PER_FRAME: u32 = 128;
/// The label of the span over the whole chain.
pub const TOTAL_LABEL: &str = "virtual_shadow_total";
/// The label of [`TOTAL_LABEL`]'s span in the frames that drew every page again
/// (`VirtualShadowRedrawCause`); those frames are in [`TOTAL_LABEL`] too.
pub const FULL_REDRAW_LABEL: &str = "virtual_shadow_total_full_redraw";
/// Part of the label of every pass of the virtual shadow map, the meshlets' too. Only these are in
/// [`TOTAL_LABEL`]: other passes may use the timers.
const CHAIN_LABEL_PART: &str = "virtual_shadow_";
/// The prefix of the labels of the cascade shadow passes.
pub const CASCADE_PREFIX: &str = "cascade_";
/// The label of the sum of the cascade shadow passes (they run in two places of the frame, the
/// meshlets' raster and the shadow pass: a span would hold the work between).
pub const CASCADE_TOTAL_LABEL: &str = "cascade_shadow_total";

/// Main world: the samples of the virtual shadow map GPU timers. Insert it to time the passes (on
/// devices with `TIMESTAMP_QUERY`); the render world adds a sample per timed frame.
#[derive(Resource, Clone, Default)]
pub struct VirtualShadowGpuTimers(Arc<Mutex<VirtualShadowGpuTimerSamples>>);

/// What [`VirtualShadowGpuTimers`] collected.
#[derive(Clone, Debug, Default)]
pub struct VirtualShadowGpuTimerSamples {
    /// Per pass label, the GPU time of each timed frame in milliseconds (passes of one label in a
    /// frame are added up). [`TOTAL_LABEL`] holds the chain's span.
    pub passes: BTreeMap<String, Vec<f32>>,
    /// Frames read back.
    pub frames: u32,
    /// Spans discarded because a timestamp was zero or the end came before the begin.
    pub skipped: u32,
    /// Passes left untimed because their frame's range was full or still being read back.
    pub untimed: u32,
}

impl VirtualShadowGpuTimers {
    /// The samples so far, which are cleared.
    pub fn take(&self) -> VirtualShadowGpuTimerSamples {
        core::mem::take(&mut *self.lock())
    }

    /// A copy of the samples so far.
    pub fn snapshot(&self) -> VirtualShadowGpuTimerSamples {
        self.lock().clone()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, VirtualShadowGpuTimerSamples> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

/// Render world: the timers resource of the main world, while it is there.
#[derive(Resource, Clone)]
pub(super) struct ExtractedVirtualShadowGpuTimers(VirtualShadowGpuTimers);

pub(super) fn extract_virtual_shadow_gpu_timers(
    mut commands: Commands,
    timers: Extract<Option<Res<VirtualShadowGpuTimers>>>,
    extracted: Option<Res<ExtractedVirtualShadowGpuTimers>>,
) {
    match (timers.as_deref(), extracted.is_some()) {
        (Some(timers), false) => {
            commands.insert_resource(ExtractedVirtualShadowGpuTimers(timers.clone()));
        }
        (None, true) => commands.remove_resource::<ExtractedVirtualShadowGpuTimers>(),
        _ => {}
    }
}

const SLOT_IDLE: u8 = 0;
const SLOT_RECORDED: u8 = 1;
const SLOT_COPIED: u8 = 2;
const SLOT_MAPPING: u8 = 3;
const SLOT_MAPPED: u8 = 4;

struct Slot {
    readback: Buffer,
    state: Arc<AtomicU8>,
    /// The label of each timed pass, in query order (two queries each).
    labels: Vec<&'static str>,
    /// The frame drew every page again.
    full_redraw: bool,
}

/// The passes of the frame being recorded.
#[derive(Default)]
struct Recording {
    /// The frame range, if this frame is timed.
    slot: Option<usize>,
    labels: Vec<&'static str>,
    full_redraw: bool,
    untimed: u32,
}

/// Render world: the query set, the readback ring and the frame being recorded.
#[derive(Resource)]
pub struct VirtualShadowTimerState {
    samples: VirtualShadowGpuTimers,
    query_set: QuerySet,
    resolve: Buffer,
    slots: Vec<Slot>,
    recording: Mutex<Recording>,
    /// The range recorded last frame, resolved this frame.
    pending: Option<usize>,
    frame: u32,
    period_ns: f32,
}

impl VirtualShadowTimerState {
    fn new(device: &RenderDevice, queue: &RenderQueue, samples: VirtualShadowGpuTimers) -> Self {
        let bytes = u64::from(QUERIES_PER_FRAME) * 8;
        Self {
            samples,
            query_set: device.wgpu_device().create_query_set(&QuerySetDescriptor {
                label: Some("virtual_shadow_gpu_timers"),
                ty: QueryType::Timestamp,
                count: FRAME_SLOTS * QUERIES_PER_FRAME,
            }),
            resolve: device.create_buffer(&BufferDescriptor {
                label: Some("virtual_shadow_gpu_timers_resolve"),
                size: bytes * u64::from(FRAME_SLOTS),
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            slots: (0..FRAME_SLOTS)
                .map(|_| Slot {
                    readback: device.create_buffer(&BufferDescriptor {
                        label: Some("virtual_shadow_gpu_timers_readback"),
                        size: bytes,
                        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    state: Arc::new(AtomicU8::new(SLOT_IDLE)),
                    labels: Vec::new(),
                    full_redraw: false,
                })
                .collect(),
            recording: Mutex::new(Recording::default()),
            pending: None,
            frame: 0,
            period_ns: queue.get_timestamp_period(),
        }
    }

    /// Two queries of this frame's range for a pass labelled `label`, or `None` when the frame is
    /// not timed or its range is full.
    fn take_queries(&self, label: &'static str) -> Option<u32> {
        let mut recording = self
            .recording
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(slot) = recording.slot else {
            recording.untimed += 1;
            return None;
        };
        let index = recording.labels.len() as u32 * 2;
        if index + 2 > QUERIES_PER_FRAME {
            recording.untimed += 1;
            return None;
        }
        recording.labels.push(label);
        Some(slot as u32 * QUERIES_PER_FRAME + index)
    }

    /// Says that the frame being recorded draws every page of a map again ([`FULL_REDRAW_LABEL`]).
    pub(super) fn mark_full_redraw(&self) {
        self.recording
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .full_redraw = true;
    }

    /// The `timestamp_writes` of a compute pass labelled `label` (`None`: not timed).
    pub fn compute_pass(&self, label: &'static str) -> Option<ComputePassTimestampWrites<'_>> {
        self.take_queries(label)
            .map(|index| ComputePassTimestampWrites {
                query_set: &self.query_set,
                beginning_of_pass_write_index: Some(index),
                end_of_pass_write_index: Some(index + 1),
            })
    }

    /// The `timestamp_writes` of a render pass labelled `label` (`None`: not timed).
    pub fn render_pass(&self, label: &'static str) -> Option<RenderPassTimestampWrites<'_>> {
        self.take_queries(label)
            .map(|index| RenderPassTimestampWrites {
                query_set: &self.query_set,
                beginning_of_pass_write_index: Some(index),
                end_of_pass_write_index: Some(index + 1),
            })
    }

    /// The queries of a span labelled `label` over several passes (`None`: not timed): the first
    /// pass takes [`Self::span_begin_compute`], the last [`Self::span_end_render`]. Both must
    /// dispatch or draw.
    pub fn span(&self, label: &'static str) -> Option<u32> {
        self.take_queries(label)
    }

    /// The `timestamp_writes` of the compute pass that begins the span `span`.
    pub fn span_begin_compute(&self, span: Option<u32>) -> Option<ComputePassTimestampWrites<'_>> {
        span.map(|index| ComputePassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: Some(index),
            end_of_pass_write_index: None,
        })
    }

    /// The `timestamp_writes` of the render pass that ends the span `span`.
    pub fn span_end_render(&self, span: Option<u32>) -> Option<RenderPassTimestampWrites<'_>> {
        span.map(|index| RenderPassTimestampWrites {
            query_set: &self.query_set,
            beginning_of_pass_write_index: None,
            end_of_pass_write_index: Some(index + 1),
        })
    }
}

/// The timer state's `compute_pass`, when there are timers.
pub fn timed_compute_pass<'a>(
    timers: Option<&'a VirtualShadowTimerState>,
    label: &'static str,
) -> Option<ComputePassTimestampWrites<'a>> {
    timers.and_then(|timers| timers.compute_pass(label))
}

/// The timer state's `render_pass`, when there are timers.
pub fn timed_render_pass<'a>(
    timers: Option<&'a VirtualShadowTimerState>,
    label: &'static str,
) -> Option<RenderPassTimestampWrites<'a>> {
    timers.and_then(|timers| timers.render_pass(label))
}

/// Render, `PrepareResources`: reads the ranges that came back, then opens this frame's range.
pub(super) fn prepare_virtual_shadow_gpu_timers(
    mut commands: Commands,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    extracted: Option<Res<ExtractedVirtualShadowGpuTimers>>,
    state: Option<ResMut<VirtualShadowTimerState>>,
) {
    let Some(extracted) = extracted else {
        if state.is_some() {
            commands.remove_resource::<VirtualShadowTimerState>();
        }
        return;
    };
    let Some(mut state) = state else {
        if device.features().contains(WgpuFeatures::TIMESTAMP_QUERY) {
            commands.insert_resource(VirtualShadowTimerState::new(
                &device,
                &queue,
                extracted.0.clone(),
            ));
        } else {
            warn_once!(
                "Virtual shadow map GPU timers need TIMESTAMP_QUERY, which this device lacks"
            );
        }
        return;
    };
    let state = &mut *state;

    // Ranges that came back.
    for slot in &mut state.slots {
        if slot.state.load(Ordering::Acquire) != SLOT_MAPPED {
            continue;
        }
        let timestamps: Option<Vec<u64>> =
            slot.readback.slice(..).get_mapped_range().ok().map(|view| {
                view.as_chunks::<8>()
                    .0
                    .iter()
                    .take(slot.labels.len() * 2)
                    .map(|bytes| u64::from_le_bytes(*bytes))
                    .collect()
            });
        slot.readback.unmap();
        slot.state.store(SLOT_IDLE, Ordering::Release);
        if let Some(timestamps) = timestamps {
            let frame = frame_spans(&slot.labels, &timestamps, state.period_ns);
            let mut samples = state.samples.lock();
            samples.frames += 1;
            samples.skipped += frame.skipped;
            for (label, ms) in frame.spans {
                if slot.full_redraw && label == TOTAL_LABEL {
                    let redraws = samples.passes.entry(FULL_REDRAW_LABEL.into());
                    redraws.or_default().push(ms);
                }
                samples.passes.entry(label.into()).or_default().push(ms);
            }
        }
    }

    // This frame's range, unless it is still on its way back.
    let mut recording = state
        .recording
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let untimed = core::mem::take(&mut recording.untimed);
    state.samples.lock().untimed += untimed;
    let slot = (state.frame % FRAME_SLOTS) as usize;
    state.frame = state.frame.wrapping_add(1);
    recording.labels.clear();
    recording.full_redraw = false;
    recording.slot = (state.slots[slot].state.load(Ordering::Acquire) == SLOT_IDLE).then_some(slot);
}

/// One frame's spans: per label the summed milliseconds, then [`TOTAL_LABEL`] over the virtual shadow
/// map's labels and [`CASCADE_TOTAL_LABEL`], the sum of the cascades' ([`CASCADE_PREFIX`]).
#[derive(Debug, Default, PartialEq)]
pub(crate) struct FrameSpans {
    pub spans: Vec<(&'static str, f32)>,
    pub skipped: u32,
}

/// The spans of one frame range: pass `i` (`labels[i]`) began at `timestamps[2 i]` and ended at
/// `timestamps[2 i + 1]`, in ticks of `period_ns`. Zero or reversed spans are skipped.
pub(crate) fn frame_spans(
    labels: &[&'static str],
    timestamps: &[u64],
    period_ns: f32,
) -> FrameSpans {
    let mut out = FrameSpans::default();
    // The virtual shadow map's passes: the first begin and the last end. The cascades': the sum.
    let mut first = u64::MAX;
    let mut last = 0u64;
    let mut cascades: Option<f32> = None;
    for (i, label) in labels.iter().enumerate() {
        let (Some(&begin), Some(&end)) = (timestamps.get(2 * i), timestamps.get(2 * i + 1)) else {
            out.skipped += 1;
            continue;
        };
        if begin == 0 || end <= begin {
            out.skipped += 1;
            continue;
        }
        let ms = ((end - begin) as f64 * f64::from(period_ns) / 1e6) as f32;
        if label.starts_with(CASCADE_PREFIX) {
            *cascades.get_or_insert(0.0) += ms;
        } else if label.contains(CHAIN_LABEL_PART) {
            first = first.min(begin);
            last = last.max(end);
        }
        match out.spans.iter_mut().find(|(l, _)| l == label) {
            Some((_, sum)) => *sum += ms,
            None => out.spans.push((label, ms)),
        }
    }
    if last > first {
        out.spans.push((
            TOTAL_LABEL,
            ((last - first) as f64 * f64::from(period_ns) / 1e6) as f32,
        ));
    }
    if let Some(ms) = cascades {
        out.spans.push((CASCADE_TOTAL_LABEL, ms));
    }
    out
}

/// Render graph, after the frame's passes: resolves last frame's range (its own command buffer, a
/// frame after the passes wrote it) into its readback buffer, and keeps this frame's for the next.
pub(super) fn resolve_virtual_shadow_gpu_timers(
    state: Option<ResMut<VirtualShadowTimerState>>,
    device: Res<RenderDevice>,
    mut pending: ResMut<PendingCommandBuffers>,
) {
    let Some(mut state) = state else {
        return;
    };
    let state = &mut *state;
    if let Some(slot) = state.pending.take() {
        let count = state.slots[slot].labels.len() as u32 * 2;
        let mut encoder = device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("virtual_shadow_gpu_timers_resolve"),
        });
        let first = slot as u32 * QUERIES_PER_FRAME;
        let offset = u64::from(first) * 8;
        encoder.resolve_query_set(
            &state.query_set,
            first..first + count,
            &state.resolve,
            offset,
        );
        encoder.copy_buffer_to_buffer(
            &state.resolve,
            offset,
            &state.slots[slot].readback,
            0,
            u64::from(count) * 8,
        );
        pending.push_encoder(encoder, "virtual_shadow_gpu_timers_resolve");
        state.slots[slot]
            .state
            .store(SLOT_COPIED, Ordering::Release);
    }
    let mut recording = state
        .recording
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(slot) = recording.slot.take() {
        if recording.labels.is_empty() {
            return;
        }
        let labels = core::mem::take(&mut recording.labels);
        let full_redraw = recording.full_redraw;
        drop(recording);
        state.slots[slot].labels = labels;
        state.slots[slot].full_redraw = full_redraw;
        state.slots[slot]
            .state
            .store(SLOT_RECORDED, Ordering::Release);
        state.pending = Some(slot);
    }
}

/// After submission: maps the resolved ranges.
pub(super) fn map_virtual_shadow_gpu_timers(state: Option<Res<VirtualShadowTimerState>>) {
    let Some(state) = state else {
        return;
    };
    for slot in &state.slots {
        if slot
            .state
            .compare_exchange(
                SLOT_COPIED,
                SLOT_MAPPING,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_err()
        {
            continue;
        }
        let flag = slot.state.clone();
        slot.readback
            .slice(..)
            .map_async(MapMode::Read, move |result| {
                flag.store(
                    if result.is_ok() {
                        SLOT_MAPPED
                    } else {
                        SLOT_IDLE
                    },
                    Ordering::Release,
                );
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_add_up_per_label_and_skip_broken_ones() {
        let [a, b, c, d] = [
            "virtual_shadow_a",
            "meshlet_virtual_shadow_b",
            "virtual_shadow_c",
            "virtual_shadow_d",
        ];
        let labels = [a, b, a, c, d];
        // a: 1 ms, b: 2 ms, a again: 0.5 ms, c reversed, d with a zero begin.
        let ts = [
            1_000_000, 2_000_000, 2_000_000, 4_000_000, 4_000_000, 4_500_000, 9, 5, 0, 7,
        ];
        let frame = frame_spans(&labels, &ts, 1.0);
        assert_eq!(frame.skipped, 2);
        assert_eq!(frame.spans, vec![(a, 1.5), (b, 2.0), (TOTAL_LABEL, 3.5)]);
    }

    #[test]
    fn the_total_spans_overlapping_passes_once() {
        // Two passes that overlap: the total is the union, not the sum.
        let [x, y] = ["virtual_shadow_x", "virtual_shadow_y"];
        let frame = frame_spans(&[x, y], &[1_000, 4_000, 2_000, 5_000], 1000.0);
        assert_eq!(frame.spans, vec![(x, 3.0), (y, 3.0), (TOTAL_LABEL, 4.0)]);
    }

    #[test]
    fn cascades_have_a_total_of_their_own() {
        let frame = frame_spans(
            &["virtual_shadow_x", "cascade_a", "cascade_b"],
            &[1_000, 2_000, 3_000, 4_000, 6_000, 9_000],
            1000.0,
        );
        assert_eq!(
            frame.spans,
            vec![
                ("virtual_shadow_x", 1.0),
                ("cascade_a", 1.0),
                ("cascade_b", 3.0),
                (TOTAL_LABEL, 1.0),
                (CASCADE_TOTAL_LABEL, 4.0)
            ]
        );
    }

    #[test]
    fn passes_of_others_are_timed_but_not_in_the_total() {
        // Long before the shadow passes, as the pass that writes the assemblies' parts.
        let (other, shadow) = ("meshlet_expand_assemblies", "virtual_shadow_x");
        let frame = frame_spans(&[other, shadow], &[1_000, 2_000, 6_000, 9_000], 1000.0);
        assert_eq!(
            frame.spans,
            vec![(other, 1.0), (shadow, 3.0), (TOTAL_LABEL, 3.0)]
        );
        let frame = frame_spans(&[other], &[1_000, 2_000], 1000.0);
        assert_eq!(frame.spans, vec![(other, 1.0)], "no shadow pass, no total");
    }

    #[test]
    fn missing_timestamps_count_as_skipped() {
        let frame = frame_spans(&["virtual_shadow_x", "virtual_shadow_y"], &[10, 20], 1.0);
        assert_eq!(frame.skipped, 1);
        assert_eq!(frame.spans.len(), 2);
    }
}
