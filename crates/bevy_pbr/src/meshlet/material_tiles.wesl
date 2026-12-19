//! Material tiles: the screen tiles each material covers, so that the material passes draw a quad
//! per covered tile instead of a fullscreen triangle per material in the scene.
//!
//! Three dispatches, after the material depth resolve:
//! 1. `count_material_tiles`: one workgroup per tile collects the material IDs in its tile and
//!    counts the tile for each of them.
//! 2. `allocate_material_tiles`: one thread per material takes a range of the tile list for the
//!    material's tiles, and writes the material's indirect draw.
//! 3. `write_material_tiles`: collects the IDs again and writes each tile into the ranges.
//!
//! Collecting twice reads the material depth (2 bytes per pixel) twice, which is cheaper than
//! storing every tile's material set in between: a tile has up to 4096 materials.

import package::meshlet::bindings::{MESHLET_MATERIAL_TILE_SIZE, MESHLET_MATERIAL_TILES_ALL};
import bevy_render::view::View;

struct DrawIndirectArgs {
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
}

@group(0) @binding(0) var meshlet_material_depth: texture_depth_2d;
/// Tiles per material. Material ID 0 is no material (the material depth's clear value) and never
/// counted: its slot is the tile list allocator instead.
@group(0) @binding(1) var<storage, read_write> meshlet_material_tile_counts: array<atomic<u32>>; // Per material
@group(0) @binding(2) var<storage, read_write> meshlet_material_tile_offsets: array<u32>; // Per material
@group(0) @binding(3) var<storage, read_write> meshlet_material_tiles: array<u32>; // Many per material
@group(0) @binding(4) var<storage, read_write> meshlet_material_tile_draws: array<DrawIndirectArgs>; // Per material
@group(0) @binding(5) var<uniform> view: View;

/// One bit per material ID. The material depth is 16 bit, so there are at most 65536 IDs.
var<workgroup> tile_materials: array<atomic<u32>, 2048>;

const WORKGROUP_EDGE = 16u;
const PIXELS_PER_THREAD_EDGE = MESHLET_MATERIAL_TILE_SIZE / WORKGROUP_EDGE;
const WORDS_PER_THREAD = 2048u / (WORKGROUP_EDGE * WORKGROUP_EDGE);

/// Tiles in x and y of the main pass viewport. The material vertex shader places the tiles with
/// the same viewport, so both agree on the tile IDs.
fn tile_grid() -> vec2<u32> {
    let size = vec2<u32>(view.main_pass_viewport.zw);
    return (size + MESHLET_MATERIAL_TILE_SIZE - 1u) / MESHLET_MATERIAL_TILE_SIZE;
}

/// Sets the bit of every material ID in the workgroup's tile in `tile_materials`.
fn collect_tile_materials(tile: vec2<u32>, local_id: vec2<u32>, local_index: u32) {
    for (var i = 0u; i < WORDS_PER_THREAD; i++) {
        atomicStore(&tile_materials[local_index * WORDS_PER_THREAD + i], 0u);
    }
    workgroupBarrier();

    // The material passes run with the main pass viewport, and the resolve wrote the material
    // depth only there.
    let viewport = vec4<u32>(view.main_pass_viewport);
    let tile_origin = tile * MESHLET_MATERIAL_TILE_SIZE;
    var previous_material_id = 0u;
    // Neighbouring threads read neighbouring pixels.
    for (var y = 0u; y < PIXELS_PER_THREAD_EDGE; y++) {
        for (var x = 0u; x < PIXELS_PER_THREAD_EDGE; x++) {
            let pixel = tile_origin + local_id + vec2(x, y) * WORKGROUP_EDGE;
            if all(pixel < viewport.zw) {
                let depth = textureLoad(meshlet_material_depth, viewport.xy + pixel, 0);
                // Exact: the resolve wrote `material_id / 65535` into a 16 bit unorm target.
                let material_id = u32(round(depth * 65535.0));
                // Most pixels repeat the material of the pixel before them: skip their atomic.
                if material_id != 0u && material_id != previous_material_id {
                    atomicOr(&tile_materials[material_id >> 5u], 1u << (material_id & 31u));
                    previous_material_id = material_id;
                }
            }
        }
    }
    workgroupBarrier();
}

@compute
@workgroup_size(16, 16, 1)
fn count_material_tiles(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    collect_tile_materials(tile.xy, local_id.xy, local_index);

    let material_count = arrayLength(&meshlet_material_tile_offsets);
    for (var i = 0u; i < WORDS_PER_THREAD; i++) {
        let word_index = local_index * WORDS_PER_THREAD + i;
        var word = atomicLoad(&tile_materials[word_index]);
        while word != 0u {
            let material_id = word_index * 32u + firstTrailingBit(word);
            word &= word - 1u;
            if material_id < material_count {
                atomicAdd(&meshlet_material_tile_counts[material_id], 1u);
            }
        }
    }
}

@compute
@workgroup_size(64, 1, 1)
fn allocate_material_tiles(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let material_id = global_id.x;
    // Material 0 is never drawn, and its count slot is the allocator.
    if material_id == 0u || material_id >= arrayLength(&meshlet_material_tile_offsets) {
        return;
    }

    // The count becomes the material's cursor for `write_material_tiles`.
    let tile_count = atomicExchange(&meshlet_material_tile_counts[material_id], 0u);
    var offset = MESHLET_MATERIAL_TILES_ALL;
    var instance_count = 0u;
    if tile_count != 0u {
        // The ranges need not be in material order, so one atomic allocates them.
        let start = atomicAdd(&meshlet_material_tile_counts[0], tile_count);
        if start + tile_count <= arrayLength(&meshlet_material_tiles) {
            offset = start;
            instance_count = tile_count;
        } else {
            // The list is sized for an average number of materials per tile. A material that does
            // not fit draws every tile, as slow as a fullscreen triangle but still correct.
            let grid = tile_grid();
            instance_count = grid.x * grid.y;
        }
    }

    meshlet_material_tile_offsets[material_id] = offset;
    // 6 vertices per tile; the first vertex carries the material ID to the vertex shader without
    // needing `first_instance` in indirect draws (`INDIRECT_FIRST_INSTANCE`).
    meshlet_material_tile_draws[material_id] = DrawIndirectArgs(6u, instance_count, material_id * 6u, 0u);
}

@compute
@workgroup_size(16, 16, 1)
fn write_material_tiles(
    @builtin(workgroup_id) tile: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    collect_tile_materials(tile.xy, local_id.xy, local_index);

    let material_count = arrayLength(&meshlet_material_tile_offsets);
    let tile_id = tile.y * tile_grid().x + tile.x;
    for (var i = 0u; i < WORDS_PER_THREAD; i++) {
        let word_index = local_index * WORDS_PER_THREAD + i;
        var word = atomicLoad(&tile_materials[word_index]);
        while word != 0u {
            let material_id = word_index * 32u + firstTrailingBit(word);
            word &= word - 1u;
            if material_id >= material_count {
                continue;
            }
            let offset = meshlet_material_tile_offsets[material_id];
            if offset != MESHLET_MATERIAL_TILES_ALL {
                let slot = atomicAdd(&meshlet_material_tile_counts[material_id], 1u);
                meshlet_material_tiles[offset + slot] = tile_id;
            }
        }
    }
}
