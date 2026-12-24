//! Writes single words of the BVH, cull data and cluster record tables: what tells the culls and the
//! rasters that a page has landed or left (`page_state.rs`). One dispatch per table, before the first
//! cull of the frame. Every word is in the list once.

struct Patch {
    word: u32,
    value: u32,
}

@group(0) @binding(0) var<storage, read> patches: array<Patch>;
@group(0) @binding(1) var<storage, read_write> table: array<u32>;

@compute
@workgroup_size(64, 1, 1)
fn patch_tables(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= arrayLength(&patches) { return; }
    let patch_word = patches[id.x];
    table[patch_word.word] = patch_word.value;
}
