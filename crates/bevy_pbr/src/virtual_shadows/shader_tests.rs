//! Tests of what the virtual shadow map shaders say, by a look at their source.

use alloc::{collections::BTreeSet, vec::Vec};
use bevy_math::ops;

/// The numbers of the first `vec4(...)` after `name` in `source`.
fn vec4_after(source: &str, name: &str) -> Vec<f32> {
    let (_, rest) = source.split_once(name).unwrap();
    let (_, rest) = rest.split_once("vec4(").unwrap();
    let (numbers, _) = rest.split_once(')').unwrap();
    let number = |text: &str| match text.trim() {
        "g1" => {
            assert!(source.contains("let g1 = 0.70710678;"));
            ops::sqrt(0.5)
        }
        "g2" => 0.5,
        "g4" => 0.25,
        text => text.parse().unwrap(),
    };
    numbers.split(',').map(number).collect()
}

/// The four gathers of the mask filter read the eight texels around the pixel and the four at two pixels,
/// each once with its Gaussian weight, in the order a gather returns them.
#[test]
fn the_mask_filter_gathers_its_twelve_neighbours() {
    let source = include_str!("mask_filter.wesl");
    let mut neighbours = BTreeSet::new();
    for (block, corner) in [
        ("A", [-1.0, 0.0]),
        ("B", [1.0, -1.0]),
        ("C", [2.0, 1.0]),
        ("E", [0.0, 2.0]),
    ] {
        let x = vec4_after(source, &format!("const {block}_X: vec4<i32> ="));
        let y = vec4_after(source, &format!("const {block}_Y: vec4<i32> ="));
        let name = block.to_lowercase();
        let near = vec4_after(
            source,
            &format!("sum_block(surface, {block}_X, {block}_Y, select(vec4(0.0),"),
        );
        assert!(source.contains(&format!(
            "let at_{name} = (vec2<f32>(pixel) + vec2({:?}, {:?})) * texel;",
            corner[0], corner[1]
        )));
        // The texels around the corner: (0, 1), (1, 1), (1, 0), (0, 0) from the one at its top left.
        for (i, [dx, dy]) in [[-1.0, 0.0], [0.0, 0.0], [0.0, -1.0], [-1.0, -1.0]]
            .into_iter()
            .enumerate()
        {
            assert_eq!(
                [x[i], y[i]],
                [corner[0] + dx, corner[1] + dy],
                "{block} {i}"
            );
            let square = x[i] * x[i] + y[i] * y[i];
            if near[i] > 0.0 {
                assert!(
                    (near[i] - ops::exp2(-0.5 * square)).abs() < 1e-6,
                    "{block} {i}"
                );
                assert!(neighbours.insert((x[i] as i32, y[i] as i32)));
            } else {
                assert_eq!(square, 5.0, "{block} {i}");
            }
        }
    }
    assert_eq!(neighbours.len(), 12);
}

/// A clipmap level copied from the uniform into a variable inside a loop costs several times as much as the
/// fields it is read for, on Apple GPUs.
#[test]
fn no_shader_copies_a_clipmap_level() {
    for source in [
        include_str!("sample.wesl"),
        include_str!("projection.wesl"),
        include_str!("mask_filter.wesl"),
        include_str!("management.wesl"),
    ] {
        for line in source.lines().filter(|line| line.contains("levels[")) {
            let copies = line.trim_end().ends_with("];") && !line.contains("= &");
            assert!(!copies, "{line}");
        }
    }
}

/// `block_mip_offset` of `management.wesl`: 8 x 8, 4 x 4, 2 x 2 and 1 cells, one after the other.
#[test]
fn the_mips_of_a_mask_block_follow_each_other() {
    let source = include_str!("management.wesl");
    assert!(source.contains("return (256u - (1024u >> (2u * mip))) / 3u;"));
    assert!(source.contains("const BLOCK_MIP_CELLS: u32 = 85u;"));
    assert!(source.contains(&format!("const MASK_BLOCK: u32 = {}u;", super::MASK_BLOCK)));
    let offset = |mip: u32| (256 - (1024 >> (2 * mip))) / 3;
    let mut next = 0;
    for mip in 1..=super::MASK_BLOCK.trailing_zeros() {
        assert_eq!(offset(mip), next);
        next += (super::MASK_BLOCK >> mip).pow(2);
    }
    assert_eq!(next, 85);
}

/// The cascades' constant world-space depth bias is not a virtual shadow map's: with a texel about a
/// pixel wide, 2 cm would move the receiver 2.5 to 40 texels towards the light up close. Only the
/// normal bias, scaled by the read level's texel size, moves it.
#[test]
fn the_virtual_shadow_map_has_no_depth_bias() {
    for source in [
        include_str!("sample.wesl"),
        include_str!("types.wesl"),
        include_str!("projection.wesl"),
    ] {
        assert!(
            !source.contains("shadow_depth_bias"),
            "a depth bias in a virtual shadow shader"
        );
    }
    let shadows = include_str!("../render/shadows.wesl");
    let (_, call) = shadows.split_once("fetch_virtual_shadow(").unwrap();
    let (arguments, _) = call.split_once(");").unwrap();
    assert!(!arguments.contains("shadow_depth_bias"), "{arguments}");
    assert!(
        shadows.contains("(*light).shadow_depth_bias"),
        "the cascades keep theirs"
    );
}
