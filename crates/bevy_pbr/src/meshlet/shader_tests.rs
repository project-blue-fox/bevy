//! Tests of what the meshlet shaders compute, on mirrors of the shader functions in Rust. Each mirror is held
//! to its shader by a look at the source.

/// `get_meshlet_pool_bits` (`bindings.wesl`), and the last word it read.
fn pool_bits(pool: &[u32], word: usize, bit: u32, width: u32) -> (u32, usize) {
    let first = word + bit as usize / 32;
    let shift = bit & 31;
    let last = first + width.min(1) as usize;
    let bits = pool[first] >> shift | (pool[last] << (31 - shift)) << 1;
    let mask = ((1_u64 << width) - 1) as u32;
    (bits & mask, last)
}

fn function<'a>(source: &'a str, name: &str) -> &'a str {
    let (_, rest) = source.split_once(&format!("fn {name}(")).unwrap();
    rest.split_once("\n}").unwrap().0
}

#[test]
fn pool_bits_are_read_at_every_offset_and_width() {
    let pool = [0x9e37_79b9_u32, 0x7f4a_7c15, 0xf39c_c060, 0x5ced_c834];
    let whole = pool
        .iter()
        .rev()
        .fold(0_u128, |bits, &word| bits << 32 | u128::from(word));
    for bit in 0..64 {
        for width in 0..=32 {
            let expected = (whole >> bit) as u64 & ((1_u64 << width) - 1);
            let (read, _) = pool_bits(&pool, 0, bit, width);
            assert_eq!(u64::from(read), expected, "{width} bits from {bit}");
        }
    }
    // An empty field at the very end of the pool reads nothing behind it.
    assert_eq!(pool_bits(&pool, 3, 0, 0), (0, 3));

    let body = function(include_str!("bindings.wesl"), "get_meshlet_pool_bits");
    assert!(body.contains("meshlet_pool[first + min(width, 1u)]"));
    assert!(body.contains("<< (31u - shift)) << 1u"));
}

/// The software rasters skip a triangle whose box holds no pixel centre and scan only the box, so no pixel
/// the edge functions accept may lie outside it.
#[test]
fn the_pixel_box_holds_every_covered_pixel() {
    let edge = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
        (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    };
    let mut state = 1_u32;
    let mut random = |size: f32| {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 8) as f32 / (1 << 24) as f32 * size
    };
    let (mut covered, mut empty) = (0, 0);
    for size in [0.4, 1.0, 3.0, 12.0] {
        for _ in 0..5_000 {
            let at = [random(100.0), random(100.0)];
            let v = [(); 3].map(|()| [at[0] + random(size), at[1] + random(size)]);
            if edge(v[0], v[1], v[2]) <= 0.0 {
                continue;
            }
            let low = |i: usize| (v[0][i].min(v[1][i]).min(v[2][i]) - 0.5).ceil();
            let high = |i: usize| (v[0][i].max(v[1][i]).max(v[2][i]) - 0.5).floor();
            empty += usize::from(low(0) > high(0) || low(1) > high(1));
            for y in at[1] as i32 - 1..=(at[1] + size) as i32 + 1 {
                for x in at[0] as i32 - 1..=(at[0] + size) as i32 + 1 {
                    let (x, y) = (x as f32, y as f32);
                    let p = [x + 0.5, y + 0.5];
                    let inside = edge(v[1], v[2], p) >= 0.0
                        && edge(v[2], v[0], p) >= 0.0
                        && edge(v[0], v[1], p) >= 0.0;
                    if inside {
                        covered += 1;
                        assert!(
                            (low(0)..=high(0)).contains(&x) && (low(1)..=high(1)).contains(&y),
                            "pixel {x}, {y} of {v:?}"
                        );
                    }
                }
            }
        }
    }
    assert!(covered > 10_000 && empty > 1_000, "{covered} {empty}");

    for source in [
        include_str!("visibility_buffer_software_raster.wesl"),
        include_str!("masked_software_raster.wesl"),
        include_str!("virtual_shadow_raster.wesl"),
    ] {
        assert!(source.contains("max(ceil(min(vertex_0.xy, min(vertex_1.xy, vertex_2.xy)) - 0.5)"));
        assert!(source.contains("min(floor(max(vertex_0.xy, max(vertex_1.xy, vertex_2.xy)) - 0.5)"));
    }
}

/// `page_clip_distances` (`virtual_shadow_pages.wesl`) of a texel for a rectangle packed by `pack_rect`.
fn page_clip_distances(packed: [u32; 2], texel: [f32; 2]) -> [f32; 4] {
    const PAGE_SIZE: u32 = 128;
    let low = [packed[0] & 0xffff, packed[0] >> 16].map(|page| (page * PAGE_SIZE) as f32);
    let high = [packed[1] & 0xffff, packed[1] >> 16].map(|page| ((page + 1) * PAGE_SIZE) as f32);
    [
        texel[0] - low[0],
        high[0] - texel[0],
        texel[1] - low[1],
        high[1] - texel[1],
    ]
}

/// A large masked caster covers millions of shadow texels while few of its pages render: its draws are clipped
/// to those pages as the opaque ones are, and one without a rectangle is drawn whole.
#[test]
fn masked_shadow_draws_are_clipped_to_their_pages() {
    let kept = |packed, texel| {
        page_clip_distances(packed, texel)
            .iter()
            .all(|distance| *distance >= 0.0)
    };
    let packed = [3 | (5 << 16), 4 | (5 << 16)];
    assert!(kept(packed, [3.0 * 128.0, 5.0 * 128.0]) && kept(packed, [639.0, 767.0]));
    for outside in [
        [383.0, 700.0],
        [641.0, 700.0],
        [500.0, 639.0],
        [500.0, 769.0],
    ] {
        assert!(!kept(packed, outside), "{outside:?}");
    }
    let bins = include_str!("virtual_shadow_bins.wesl");
    assert!(bins.contains("const ALL_PAGES = vec2(0u, 0xFFFFFFFFu);"));
    let all_pages = [0, u32::MAX];
    assert!(kept(all_pages, [0.0, 0.0]) && kept(all_pages, [32768.0, 32768.0]));

    // The rectangle goes from the cluster's slot in the queue to the place its draw reads.
    let cull = include_str!("virtual_shadow_cull.wesl");
    assert!(
        function(cull, "queue_masked_cluster").contains("masked_rects[slot] = pack_rect(rect);")
    );
    let scatter = function(bins, "scatter_masked_bins");
    assert!(scatter.contains("rect = masked_rects[staging_slot];"));
    assert!(scatter.contains("raster_clusters[constants.rightmost_slot - slot] = cluster;"));
    assert!(scatter.contains("raster_rects[slot] = rect;"));
    let raster = include_str!("visibility_buffer_hardware_raster.wesl");
    let cluster = "meshlet_raster_bins.bins[masked_raster.raster_bin].offset + instance_index";
    assert_eq!(raster.matches(cluster).count(), 2);
    assert!(raster.contains("page_clip_distances(cluster_in_draw, v.position.xy)"));
}
