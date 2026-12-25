//! Diagnostics for a texture that is read as white from a material slab. Not to land.
//!
//! `BF_CHECK=1` switches it on. Every frame each material's slab entries are compared with what it was prepared
//! with, with the current `GpuImage` of its images, and with what the live bind group was made of. A difference
//! prints a `BFWRONG` line. Once a second the materials of `BF_MODEL` (default `berghaus_klein`) are printed
//! (`BFHOUSE`), and their index table, data and texture levels are read back from the GPU (`BFGPU`), unless
//! `BF_GPU=0`. `BF_FAULT=slab|view|table|bound` makes one fault on purpose, to see that the check finds it.
//!
//! `BF_REBUILD=<file>`: when the file appears, the slabs of the model's materials get a new bind group in the next
//! frame (the file says `bindgroup`), or new table and data buffers as well (`buffers`), and the file is removed.
//! Nothing in the bookkeeping changes: a picture that is right afterwards was wrong on the GPU side only.

use super::*;
use crate::texture::GpuImage;
use bevy_asset::AssetServer;
use bevy_ecs::system::Local;
use bevy_image::Image;
use std::sync::{atomic::AtomicU64, atomic::Ordering::Relaxed, LazyLock, Mutex};
use std::time::{Instant, SystemTime};

/// Bindless index of `StandardMaterial::emissive_texture`.
const EMISSIVE: u32 = 3;
/// Frames a material may keep the old view of an image before it counts as wrong.
const STALE: u64 = 30;

/// Whether the check is on.
pub fn on() -> bool {
    static ON: LazyLock<bool> = LazyLock::new(|| std::env::var_os("BF_CHECK").is_some());
    *ON
}

fn gpu() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| on() && std::env::var("BF_GPU").as_deref() != Ok("0"));
    *ON
}

/// Extra usage of buffers and textures that are read back.
pub fn read_usage() -> BufferUsages {
    if gpu() {
        BufferUsages::COPY_SRC
    } else {
        BufferUsages::empty()
    }
}

/// UTC time of day, to compare with a screenshot.
pub fn now() -> String {
    let ms = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let s = ms / 1000;
    format!(
        "{:02}:{:02}:{:02}.{:03}Z",
        s / 3600 % 24,
        s / 60 % 60,
        s % 60,
        ms % 1000
    )
}

/// What a material was prepared with.
struct Expected {
    allocator: TypeId,
    type_name: &'static str,
    resources: Vec<(u32, BindingResourceId)>,
    data: Vec<(u32, Vec<u8>)>,
    /// How many times it was prepared.
    generation: u64,
}

static EXPECTED: LazyLock<Mutex<HashMap<UntypedAssetId, Expected>>> =
    LazyLock::new(Default::default);
static WATCHED: LazyLock<Mutex<HashSet<UntypedAssetId>>> = LazyLock::new(Default::default);
static FRAME: AtomicU64 = AtomicU64::new(0);

/// The materials of the watched model.
pub fn watched() -> Vec<UntypedAssetId> {
    WATCHED.lock().unwrap().iter().copied().collect()
}

/// True once a second for each `Local`.
pub fn second(last: &mut Option<Instant>) -> bool {
    if last.is_some_and(|last| last.elapsed().as_millis() < 1000) {
        return false;
    }
    *last = Some(Instant::now());
    true
}

/// Records what a material is prepared with.
pub(super) fn expect<M: 'static>(id: UntypedAssetId, builder: &BindGroupBuilder) {
    let mut resources: Vec<_> = Vec::new();
    let mut data = Vec::new();
    for (index, resource) in builder.binding_resources.iter() {
        match resource {
            UnpreparedBindingResource::Data(range) => data.push((
                *index,
                builder.data_buffer[(range.start as usize)..(range.end as usize)].to_vec(),
            )),
            _ => resources.push((*index, BindingResourceId::from(resource))),
        }
    }
    resources.sort_by_key(|(index, _)| *index);
    let mut all = EXPECTED.lock().unwrap();
    let generation = all.get(&id).map_or(0, |old| old.generation) + 1;
    all.insert(
        id,
        Expected {
            allocator: TypeId::of::<M>(),
            type_name: std::any::type_name::<M>(),
            resources,
            data,
            generation,
        },
    );
}

pub(super) type Restore = Option<(usize, MaterialBindlessBinding<TextureView>)>;

/// What a slab's live bind group was made of.
#[derive(Default)]
pub(super) struct Bound {
    textures: HashMap<BindlessResourceType, Vec<Option<BindingResourceId>>>,
    samplers: HashMap<BindlessResourceType, Vec<Option<BindingResourceId>>>,
    buffers: Vec<Option<BufferId>>,
}

fn held<R: GetBindingResourceId>(
    array: &MaterialBindlessBindingArray<R>,
) -> Vec<Option<BindingResourceId>> {
    array
        .bindings
        .iter()
        .map(|b| {
            b.as_ref()
                .map(|b| b.resource.binding_resource_id(array.resource_type))
        })
        .collect()
}

impl MaterialBindlessSlab {
    fn bf_buffers(&self) -> Vec<Option<BufferId>> {
        let tables = self.bindless_index_tables.iter().map(|t| t.buffer.buffer());
        let mut data: Vec<_> = self.data_buffers.iter().collect();
        data.sort_by_key(|(index, _)| index.0);
        tables
            .chain(data.into_iter().map(|(_, d)| d.buffer.buffer()))
            .map(|b| b.map(Buffer::id))
            .collect()
    }

    /// Called right after the bind group was made.
    pub(super) fn bf_note_bound(&mut self) {
        if !on() {
            return;
        }
        self.bf_bound = Bound {
            textures: self.textures.iter().map(|(t, a)| (*t, held(a))).collect(),
            samplers: self.samplers.iter().map(|(t, a)| (*t, held(a))).collect(),
            buffers: self.bf_buffers(),
        };
        // The `bound` fault: the slab has its texture back, the live bind group keeps the fallback.
        if let Some((at, binding)) = self.bf_restore.take()
            && let Some(array) = self.textures.get_mut(&BindlessResourceType::Texture2d)
        {
            array.bindings[at] = Some(binding);
        }
    }

    /// The resource in the slab, and the one in the live bind group, at an array slot. `None`: the fallback.
    fn bf_at(
        &self,
        want: BindingResourceId,
        slot: u32,
    ) -> (Option<BindingResourceId>, Option<BindingResourceId>) {
        let slot = slot as usize;
        match want {
            BindingResourceId::TextureView(dimension, _) => {
                let kind = BindlessResourceType::from(dimension);
                let now = self.textures.get(&kind).and_then(|a| {
                    let b = a.bindings.get(slot)?.as_ref()?;
                    Some(b.resource.binding_resource_id(kind))
                });
                let bound = self.bf_bound.textures.get(&kind);
                (now, bound.and_then(|b| *b.get(slot)?))
            }
            BindingResourceId::Sampler(_) => {
                // The array of the sampler's type: the one that holds the sampler, else the filtering one.
                let kind = self
                    .samplers
                    .iter()
                    .find(|(_, a)| a.slot_references(slot as u32, want))
                    .map_or(BindlessResourceType::SamplerFiltering, |(kind, _)| *kind);
                let now = self.samplers.get(&kind).and_then(|a| {
                    let b = a.bindings.get(slot)?.as_ref()?;
                    Some(b.resource.binding_resource_id(kind))
                });
                let bound = self.bf_bound.samplers.get(&kind);
                (now, bound.and_then(|b| *b.get(slot)?))
            }
            _ => (Some(want), Some(want)),
        }
    }

    /// The next `prepare` makes the bind group again, with `buffers` also the table and data buffers.
    fn bf_rebuild(&mut self, buffers: bool) {
        self.bind_group = None;
        if !buffers {
            return;
        }
        for table in &mut self.bindless_index_tables {
            table.buffer.bf_remake();
        }
        for data in self.data_buffers.values_mut() {
            data.buffer.bf_remake();
        }
    }

    fn bf_slot(&self, material: MaterialBindGroupSlot, index: u32) -> Option<u32> {
        let index = BindlessIndex(index);
        self.get_bindless_index_table(index)?
            .get_binding(material, index)
    }
}

impl<T: Pod> RetainedRawBufferVec<T> {
    fn bf_remake(&mut self) {
        // Another label is what makes `RawBufferVec::reserve` create the buffer again at the same size.
        static COUNT: AtomicU64 = AtomicU64::new(0);
        let label = format!("bf_remade_{}", COUNT.fetch_add(1, Relaxed));
        self.buffer.set_label(Some(&label));
        self.dirty = BufferDirtyState::NeedsReserve;
    }
}

/// Copies `expected.len()` bytes of `source` back and compares them.
pub fn read_back(
    device: &RenderDevice,
    queue: &RenderQueue,
    source: &Buffer,
    offset: u64,
    expected: Vec<u8>,
    what: String,
) {
    if !gpu() || expected.is_empty() {
        return;
    }
    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("bf_read_back"),
        size: expected.len() as u64,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(source, offset, &staging, 0, expected.len() as u64);
    queue.submit([encoder.finish()]);
    let (frame, time, keep) = (FRAME.load(Relaxed), now(), staging.clone());
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, move |result| {
            let Ok(Ok(view)) = result.map(|()| keep.slice(..).get_mapped_range()) else {
                println!("BFGPU {time} {frame} {what} not readable");
                return;
            };
            match view.iter().zip(&expected).position(|(a, b)| a != b) {
                None => println!("BFGPU {time} {frame} {what} same"),
                Some(at) => println!(
                    "BFWRONG {time} {frame} gpu {what} differs at byte {at}: {:02x?} want {:02x?}",
                    &view[at / 4 * 4..(at / 4 * 4 + 16).min(expected.len())],
                    &expected[at / 4 * 4..(at / 4 * 4 + 16).min(expected.len())],
                ),
            }
        });
}

/// Hashes of texture levels by image and level width, from the first time each was read.
static LEVELS: LazyLock<Mutex<HashMap<(AssetId<Image>, u32), u64>>> =
    LazyLock::new(Default::default);

/// Reads the levels up to 1024 texels of `image` back and compares each with its first reading.
fn read_levels(
    device: &RenderDevice,
    queue: &RenderQueue,
    id: AssetId<Image>,
    image: &GpuImage,
    name: String,
) {
    if !gpu() {
        return;
    }
    let texture = &image.texture;
    if !texture.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        println!("BFGPU {} {name} has no COPY_SRC", now());
        return;
    }
    let format = texture.format();
    let (block_w, block_h) = format.block_dimensions();
    let Some(block) = format.block_copy_size(None) else {
        return;
    };
    let mut regions = Vec::new();
    let mut size = 0u64;
    for level in 0..texture.mip_level_count() {
        let width = (texture.width() >> level).max(1);
        let height = (texture.height() >> level).max(1);
        if width.max(height) > 1024 {
            continue;
        }
        let (columns, rows) = (width.div_ceil(block_w), height.div_ceil(block_h));
        let row = columns * block;
        let pitch = row.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT);
        regions.push((level, width, size, columns, rows, row, pitch));
        size += u64::from(pitch) * u64::from(rows);
    }
    if regions.is_empty() {
        return;
    }
    let staging = device.create_buffer(&BufferDescriptor {
        label: Some("bf_read_levels"),
        size,
        usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    for &(level, _, offset, columns, rows, _, pitch) in &regions {
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                mip_level: level,
                ..texture.as_image_copy()
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset,
                    bytes_per_row: Some(pitch),
                    rows_per_image: Some(rows),
                },
            },
            wgpu::Extent3d {
                width: columns * block_w,
                height: rows * block_h,
                depth_or_array_layers: 1,
            },
        );
    }
    queue.submit([encoder.finish()]);
    let (frame, time, keep) = (FRAME.load(Relaxed), now(), staging.clone());
    staging.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let Ok(Ok(view)) = result.map(|()| keep.slice(..).get_mapped_range()) else {
            println!("BFGPU {time} {frame} {name} levels not readable");
            return;
        };
        let bytes: Vec<u8> = view.to_vec();
        let mut first = LEVELS.lock().unwrap();
        let (mut same, mut new) = (0, 0);
        for (_, width, offset, _, rows, row, pitch) in regions {
            // FNV-1a over the rows without their padding.
            let mut hash = 0xcbf2_9ce4_8422_2325_u64;
            for y in 0..u64::from(rows) {
                let start = (offset + y * u64::from(pitch)) as usize;
                for byte in &bytes[start..start + row as usize] {
                    hash = (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
            match first.entry((id, width)) {
                Entry::Vacant(entry) => {
                    entry.insert(hash);
                    new += 1;
                }
                Entry::Occupied(entry) if *entry.get() == hash => same += 1,
                Entry::Occupied(entry) => println!(
                    "BFWRONG {time} {frame} gpu {name} level {width}: hash {hash:016x} first {:016x}, starts {:02x?}",
                    entry.get(),
                    &bytes[offset as usize..][..16.min(row as usize)]
                ),
            }
        }
        println!("BFGPU {time} {frame} {name} levels {same} same {new} new");
    });
}

/// What the check remembers between frames.
#[derive(Default)]
pub struct Memory {
    views: HashMap<TextureViewId, AssetId<Image>>,
    /// Entries that differ from their image's `GpuImage`, since which frame.
    stale: HashMap<(UntypedAssetId, u32), u64>,
    /// Differences already printed, with the material's generation.
    printed: HashSet<(UntypedAssetId, u32, u64, &'static str)>,
    second: Option<Instant>,
    seconds: u64,
    fault_done: bool,
}

/// Compares every slab with what its materials were prepared with, the images and the live bind groups.
pub fn check_bindings(
    mut allocators: ResMut<MaterialBindGroupAllocators>,
    bindings: Res<RenderMaterialBindings>,
    mut images: ResMut<RenderAssets<GpuImage>>,
    asset_server: Res<AssetServer>,
    device: Res<RenderDevice>,
    queue: Res<RenderQueue>,
    mut memory: Local<Memory>,
) {
    if !on() {
        return;
    }
    let frame = FRAME.fetch_add(1, Relaxed) + 1;
    let memory = &mut *memory;
    for (id, image) in images.iter() {
        memory.views.entry(image.texture_view.id()).or_insert(id);
    }
    let expected = EXPECTED.lock().unwrap();
    let second = second(&mut memory.second);
    if second {
        memory.seconds += 1;
        find_watched(&expected, &memory.views, &asset_server);
    }
    let watched: HashSet<UntypedAssetId> = watched().into_iter().collect();

    let (mut checked, mut wrong) = (0, 0);
    for (id, binding) in bindings.iter() {
        let Some(want) = expected.get(id) else {
            continue;
        };
        let Some(MaterialBindGroupAllocator::Bindless(allocator)) = allocators.get(&want.allocator)
        else {
            continue;
        };
        let slab = &allocator.slabs[binding.group.0 as usize];
        let (group, slot) = (binding.group.0, binding.slot.0);
        checked += 1;
        let mut report = |index: u32, kind: &'static str, text: String| {
            wrong += 1;
            if memory.printed.insert((*id, index, want.generation, kind)) {
                println!(
                    "BFWRONG {} {frame} {kind} {id:?} {group}/{slot} gen {} index {index}: {text}",
                    now(),
                    want.generation
                );
            }
        };
        if slab.bind_group.is_none() {
            report(u32::MAX, "bindgroup", "the slab has none".into());
        } else if slab.bf_buffers() != slab.bf_bound.buffers {
            report(
                u32::MAX,
                "buffers",
                format!("{:?} bound {:?}", slab.bf_buffers(), slab.bf_bound.buffers),
            );
        }
        for (index, resource) in &want.resources {
            let Some(at) = slab.bf_slot(binding.slot, *index) else {
                continue;
            };
            let (now_held, bound) = slab.bf_at(*resource, at);
            if now_held != Some(*resource) {
                report(
                    *index,
                    "slab",
                    format!("at {at} {now_held:?} want {resource:?}"),
                );
            }
            if slab.bind_group.is_some() && bound != now_held {
                report(
                    *index,
                    "bound",
                    format!("at {at} {bound:?} slab {now_held:?}"),
                );
            }
            // The image's view or sampler was replaced and the material still has the old one.
            let stale = match resource {
                BindingResourceId::TextureView(_, view) => memory
                    .views
                    .get(view)
                    .is_some_and(|i| images.get(*i).is_none_or(|i| i.texture_view.id() != *view)),
                // `StandardMaterial` has each texture's sampler right after it. Without a texture there both
                // are fallbacks.
                BindingResourceId::Sampler(sampler) if *index <= 30 => {
                    want.resources.iter().any(|(other, texture)| match texture {
                        BindingResourceId::TextureView(_, view) if other + 1 == *index => memory
                            .views
                            .get(view)
                            .and_then(|image| images.get(*image))
                            .is_some_and(|image| image.sampler.id() != *sampler),
                        _ => false,
                    })
                }
                _ => false,
            };
            let key = (*id, *index);
            if stale {
                let since = *memory.stale.entry(key).or_insert(frame);
                // The material is prepared again a few frames after its image.
                if frame - since == STALE {
                    report(
                        *index,
                        "stale",
                        format!("{resource:?} is not its image's since {since}"),
                    );
                }
            } else if let Some(since) = memory.stale.remove(&key)
                && frame - since >= STALE
            {
                println!(
                    "BFFINE {} {frame} {id:?} index {index} after {} frames",
                    now(),
                    frame - since
                );
            }
        }
        for (index, bytes) in &want.data {
            let Some(at) = slab.bf_slot(binding.slot, *index) else {
                continue;
            };
            let Some(buffer) = slab.data_buffers.get(&BindlessIndex(*index)) else {
                continue;
            };
            let size = buffer.aligned_element_size as usize;
            if buffer.buffer.values()[at as usize * size..][..size] != bytes[..] {
                report(*index, "data", format!("at {at}"));
            }
        }
        if second && watched.contains(id) {
            log_material(
                frame,
                *id,
                *binding,
                want,
                slab,
                memory,
                &images,
                &asset_server,
                &device,
                &queue,
            );
        }
    }
    if second && memory.seconds.is_multiple_of(5) {
        println!(
            "BFCHECK {} {frame} materials {checked} wrong {wrong} watched {}",
            now(),
            watched.len()
        );
    }
    rebuild(&expected, &watched, &bindings, &mut allocators);
    if !memory.fault_done && memory.seconds >= 45 && !watched.is_empty() {
        memory.fault_done = true;
        make_fault(
            &expected,
            &watched,
            &bindings,
            &mut allocators,
            &mut images,
            &memory.views,
            &queue,
        );
    }
}

/// A material is the model's when one of its images comes from the model's file.
fn find_watched(
    expected: &HashMap<UntypedAssetId, Expected>,
    views: &HashMap<TextureViewId, AssetId<Image>>,
    asset_server: &AssetServer,
) {
    static MODEL: LazyLock<String> =
        LazyLock::new(|| std::env::var("BF_MODEL").unwrap_or_else(|_| "berghaus_klein".into()));
    let mut watched = WATCHED.lock().unwrap();
    for (id, want) in expected {
        if watched.contains(id) {
            continue;
        }
        let is_model = want.resources.iter().any(|(_, resource)| match resource {
            BindingResourceId::TextureView(_, view) => views
                .get(view)
                .and_then(|image| asset_server.get_path(*image))
                .is_some_and(|path| path.to_string().contains(&*MODEL)),
            _ => false,
        });
        if is_model {
            println!("BFHOUSE {} watching {id:?} {}", now(), want.type_name);
            watched.insert(*id);
        }
    }
}

fn view_id(resource: Option<BindingResourceId>) -> String {
    match resource {
        Some(BindingResourceId::TextureView(_, view)) => format!("{view:?}"),
        Some(other) => format!("{other:?}"),
        None => "fallback".into(),
    }
}

fn log_material(
    frame: u64,
    id: UntypedAssetId,
    binding: MaterialBindingId,
    want: &Expected,
    slab: &MaterialBindlessSlab,
    memory: &Memory,
    images: &RenderAssets<GpuImage>,
    asset_server: &AssetServer,
    device: &RenderDevice,
    queue: &RenderQueue,
) {
    let time = now();
    println!(
        "BFHOUSE {time} {frame} {id:?} group {} slot {} gen {} bindgroup {:?}",
        binding.group.0,
        binding.slot.0,
        want.generation,
        slab.bind_group.as_ref().map(BindGroup::id)
    );
    if let Some((_, resource)) = want.resources.iter().find(|(index, _)| *index == EMISSIVE)
        && let Some(at) = slab.bf_slot(binding.slot, EMISSIVE)
    {
        let (held, bound) = slab.bf_at(*resource, at);
        let image = match resource {
            BindingResourceId::TextureView(_, view) => memory.views.get(view),
            _ => None,
        }
        .and_then(|image| images.get(*image));
        println!(
            "BFLINE {time} {frame} group {} slot {} emissive index {at} slab {} bound {} image {} {}",
            binding.group.0,
            binding.slot.0,
            view_id(held),
            view_id(bound),
            view_id(image.map(|i| BindingResourceId::TextureView(
                TextureViewDimension::D2,
                i.texture_view.id()
            ))),
            image.map_or("none".to_string(), |i| format!(
                "{:?} {}x{} mips {}",
                i.texture.format(),
                i.texture.width(),
                i.texture.height(),
                i.texture.mip_level_count()
            ))
        );
    }
    for (index, resource) in &want.resources {
        let Some(at) = slab.bf_slot(binding.slot, *index) else {
            continue;
        };
        let (held, bound) = slab.bf_at(*resource, at);
        let image = match resource {
            BindingResourceId::TextureView(_, view) => memory.views.get(view).copied(),
            _ => None,
        };
        let gpu_image = image.and_then(|image| images.get(image));
        // Materials without a texture at an index hold the fallback there.
        if image.is_none() && *index > EMISSIVE + 1 {
            continue;
        }
        let name = image.map_or("no image (fallback)".to_string(), |image| {
            asset_server
                .get_path(image)
                .map_or_else(|| format!("{image:?}"), |path| path.to_string())
        });
        println!(
            "BFHOUSE {time} {frame}   index {index}{} at {at} held {held:?} bound {bound:?} current {:?} {name} {}",
            if *index == EMISSIVE { " EMISSIVE" } else { "" },
            gpu_image.map(|i| i.texture_view.id()),
            gpu_image.map_or(String::new(), |i| format!(
                "{}x{} mips {} {:?}",
                i.texture.width(),
                i.texture.height(),
                i.texture.mip_level_count(),
                i.texture.format()
            ))
        );
        if let (Some(image), Some(gpu_image)) = (image, gpu_image)
            && (*index == EMISSIVE || *index == 1)
        {
            read_levels(device, queue, image, gpu_image, format!("image {name}"));
        }
    }
    for table in &slab.bindless_index_tables {
        let row = table.get(binding.slot);
        if let Some(buffer) = table.buffer.buffer() {
            let offset = size_of_val(row) as u64 * u64::from(binding.slot.0);
            let bytes = bytemuck::cast_slice(row).to_vec();
            read_back(
                device,
                queue,
                buffer,
                offset,
                bytes,
                format!("table {id:?}"),
            );
        }
    }
    for (index, bytes) in &want.data {
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        println!("BFHOUSE {time} {frame}   data {index} {hex}");
        let (Some(at), Some(data)) = (
            slab.bf_slot(binding.slot, *index),
            slab.data_buffers.get(&BindlessIndex(*index)),
        ) else {
            continue;
        };
        if let Some(buffer) = data.buffer.buffer() {
            let offset = u64::from(at) * u64::from(data.aligned_element_size);
            read_back(
                device,
                queue,
                buffer,
                offset,
                bytes.clone(),
                format!("data {id:?}"),
            );
        }
    }
}

/// Does what the file `BF_REBUILD` names asks for.
fn rebuild(
    expected: &HashMap<UntypedAssetId, Expected>,
    watched: &HashSet<UntypedAssetId>,
    bindings: &RenderMaterialBindings,
    allocators: &mut MaterialBindGroupAllocators,
) {
    static FILE: LazyLock<Option<std::path::PathBuf>> =
        LazyLock::new(|| std::env::var_os("BF_REBUILD").map(Into::into));
    let Some(what) = FILE.as_ref().and_then(|file| {
        let what = std::fs::read_to_string(file).ok()?;
        std::fs::remove_file(file).ok()?;
        Some(what)
    }) else {
        return;
    };
    let buffers = what.trim() == "buffers";
    let mut slabs = HashSet::<(TypeId, u32)>::default();
    for id in watched {
        if let (Some(want), Some(binding)) = (expected.get(id), bindings.get(id))
            && slabs.insert((want.allocator, binding.group.0))
            && let Some(MaterialBindGroupAllocator::Bindless(allocator)) =
                allocators.get_mut(&want.allocator)
        {
            allocator.slabs[binding.group.0 as usize].bf_rebuild(buffers);
            println!(
                "BFREBUILD {} {} {} of slab {}",
                now(),
                FRAME.load(Relaxed),
                if buffers {
                    "buffers and bind group"
                } else {
                    "bind group"
                },
                binding.group.0
            );
        }
    }
}

/// Makes the fault `BF_FAULT` names in the watched materials' emissive texture.
fn make_fault(
    expected: &HashMap<UntypedAssetId, Expected>,
    watched: &HashSet<UntypedAssetId>,
    bindings: &RenderMaterialBindings,
    allocators: &mut MaterialBindGroupAllocators,
    images: &mut RenderAssets<GpuImage>,
    views: &HashMap<TextureViewId, AssetId<Image>>,
    queue: &RenderQueue,
) {
    let Ok(fault) = std::env::var("BF_FAULT") else {
        return;
    };
    for id in watched {
        let (Some(want), Some(binding)) = (expected.get(id), bindings.get(id)) else {
            continue;
        };
        let Some(MaterialBindGroupAllocator::Bindless(allocator)) =
            allocators.get_mut(&want.allocator)
        else {
            continue;
        };
        let slab = &mut allocator.slabs[binding.group.0 as usize];
        let Some(at) = slab.bf_slot(binding.slot, EMISSIVE) else {
            continue;
        };
        println!("BFFAULT {} {fault} {id:?} at {at}", now());
        match fault.as_str() {
            "slab" => {
                if let Some(array) = slab.textures.get_mut(&BindlessResourceType::Texture2d) {
                    array.bindings[at as usize] = None;
                }
                slab.bind_group = None;
            }
            "bound" => {
                if let Some(array) = slab.textures.get_mut(&BindlessResourceType::Texture2d) {
                    slab.bf_restore = array.bindings[at as usize].take().map(|b| (at as usize, b));
                }
                slab.bind_group = None;
            }
            "view" => {
                let image = want
                    .resources
                    .iter()
                    .find_map(|(index, resource)| match resource {
                        BindingResourceId::TextureView(_, view) if *index == EMISSIVE => {
                            views.get(view).copied()
                        }
                        _ => None,
                    });
                if let Some(image) = image.and_then(|image| images.get_mut(image)) {
                    image.texture_view = image.texture.create_view(&Default::default());
                }
            }
            "table" => {
                let table = &slab.bindless_index_tables[0];
                let row = size_of_val(table.get(binding.slot)) as u64;
                if let Some(buffer) = table.buffer.buffer() {
                    let offset = row * u64::from(binding.slot.0) + 4 * u64::from(EMISSIVE);
                    queue.write_buffer(buffer, offset, &0u32.to_le_bytes());
                }
            }
            other => println!("BFFAULT unknown {other}"),
        }
    }
}
