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
