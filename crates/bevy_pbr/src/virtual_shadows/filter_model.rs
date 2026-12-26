//! A CPU model of the ray-traced filter in `sample.wesl` (`ray_traced_visibility`), for tests: the same
//! rules over a height field that is read per shadow texel, as the map is.

use bevy_math::{ops, FloatPow, Vec2};
use core::f32::consts::TAU;

/// World size of a texel of the level the receiver reads.
const TEXEL: f32 = 0.002;
const TAN_SOURCE_RADIUS: f32 = 0.004675;
const RAY_LENGTH: f32 = 64.0;
/// `sample.wesl`'s `BASE_TEXELS`.
const BASE_TEXELS: f32 = 2.0;

/// A receiver plane that rises by `slope` along x, under a caster: `caster(xy)` is its height above the
/// light-space plane z = 0, if any.
struct Scene {
    slope: f32,
    caster: fn(Vec2) -> Option<f32>,
}

impl Scene {
    /// `occluder_height`: the height of the nearest surface to the light in the texel at `xy`.
    fn height(&self, level: i32, xy: Vec2) -> f32 {
        let texel = level_texel(level);
        let center = ((xy / texel).floor() + 0.5) * texel;
        let ground = self.slope * center.x;
        (self.caster)(center).map_or(ground, |h| h.max(ground))
    }
}

fn level_texel(level: i32) -> f32 {
    TEXEL * ops::exp2(level as f32)
}

/// `level_for_reach`, relative to the receiver's level.
fn level_for_reach(reach: f32) -> i32 {
    let ratio = reach / (8.0 * TEXEL);
    if ratio <= 1.0 {
        0
    } else {
        ops::ceil(ops::log2(ratio)) as i32
    }
}

/// `cone_radius`.
fn cone_radius(height: f32) -> f32 {
    BASE_TEXELS * TEXEL + TAN_SOURCE_RADIUS * height
}

/// `interleaved_gradient_noise` of `render/utils.wesl`.
fn noise(pixel: Vec2, frame: u32) -> f32 {
    let p = pixel + 5.588238 * (frame % 64) as f32;
    (52.982_918 * (0.06711056 * p.x + 0.00583715 * p.y).fract()).fract()
}

/// `ray_traced_visibility`.
fn visibility(scene: &Scene, xy: Vec2, pixel: Vec2, frame: u32, rays: u32, samples: u32) -> f32 {
    // The normal offset of the light (1.8 texels, scaled by the square root of two) on the plane.
    let normal = Vec2::new(-scene.slope, 1.0).normalize();
    let offset = 1.8 * core::f32::consts::SQRT_2 * TEXEL * normal;
    let receiver = Vec2::new(xy.x + offset.x, xy.y);
    let receiver_z = scene.slope * xy.x + offset.y;

    let noise = noise(pixel, frame);
    let pairs = rays.div_ceil(2);
    let covered = scene.height(0, receiver) > receiver_z;
    let mut seen = covered;
    let mut lit = 0;
    for ray in 0..rays {
        let pair = ray / 2;
        let ring = (noise * 7.0 + pair as f32 * 0.618034).fract();
        let radius = ops::sqrt(1.0 - (pair as f32 + ring) / pairs as f32);
        let turn = noise + 0.5 * (ray % 2) as f32 + 0.5 * pair as f32 / pairs as f32;
        let direction = radius * Vec2::from_angle(TAU * turn);
        let shift = (noise * 13.0 + ray as f32 * 0.5698).fract();
        let mut hit = false;
        for probe in 0..=samples {
            let height = if probe == 0 {
                0.0
            } else {
                ((probe - 1) as f32 + shift).squared() / samples.pow(2) as f32 * RAY_LENGTH
            };
            let (above, rise) = scene.above(receiver, receiver_z, direction, height);
            if above <= rise {
                continue;
            }
            seen |= radius * cone_radius(height) < 2.0 * cone_radius(above);
            if above >= height {
                hit = true;
            } else {
                let (there, rise) = scene.above(receiver, receiver_z, direction, above);
                hit = there > rise.max(0.5 * above);
            }
            if hit {
                break;
            }
        }
        lit += u32::from(!hit);
        if ray == 1 && rays > 2 && ((lit == 0 && covered) || (lit == 2 && !seen)) {
            return lit as f32 * 0.5;
        }
    }
    lit as f32 / rays.max(1) as f32
}

impl Scene {
    /// `probe_ray`: the surface under the ray at `height`, over the receiver, and what the receiver's own
    /// plane may reach there.
    fn above(&self, receiver: Vec2, receiver_z: f32, direction: Vec2, height: f32) -> (f32, f32) {
        let offset = direction * cone_radius(height);
        let level = level_for_reach(offset.length());
        let rise = self.slope.min(8.0) * (offset.length() + level_texel(level) - TEXEL);
        (self.height(level, receiver + offset) - receiver_z, rise)
    }
}

/// Mean and largest standard deviation per pixel of the visibility around `x`, over 40 x 40 pixels of four
/// frames.
fn around(scene: &Scene, x: f32) -> (f32, f32) {
    let (mut sum, mut squares, mut count) = (0.0, 0.0, 0.0);
    for frame in 0..4 {
        for i in 0..40 {
            for j in 0..40 {
                let xy = Vec2::new(x + (i % 7) as f32 * TEXEL / 7.0, j as f32 * TEXEL * 0.7);
                let pixel = Vec2::new(100.5 + i as f32, 200.5 + j as f32);
                let v = visibility(scene, xy, pixel, frame, 4, 4);
                sum += v;
                squares += v * v;
                count += 1.0;
            }
        }
    }
    let mean: f32 = sum / count;
    (mean, ops::sqrt((squares / count - mean * mean).max(0.0)))
}

#[test]
fn a_probe_reads_the_finest_level_whose_texels_span_an_eighth_of_its_reach() {
    for i in 0..2000 {
        let reach = i as f32 * 0.001;
        let level = level_for_reach(reach);
        assert!(level_texel(level) * 8.0 >= reach * 0.9999, "reach {reach}");
        assert!(
            level == 0 || level_texel(level - 1) * 8.0 < reach * 1.0001,
            "reach {reach}"
        );
    }
}

#[test]
fn a_lit_slope_has_no_dark_dots() {
    for slope in [0.0, 0.5, 1.0, 2.0, 5.0] {
        let scene = Scene {
            slope,
            caster: |_| None,
        };
        assert_eq!(around(&scene, 0.0), (1.0, 0.0), "slope {slope}");
    }
}

/// A caster over x < 0, 1 m above the receiver: its penumbra reaches 4.7 mm to each side.
#[test]
fn a_shadow_is_dark_inside_and_lit_outside_its_border() {
    let scene = Scene {
        slope: 0.5,
        caster: |xy| (xy.x < 0.0).then_some(1.0),
    };
    assert_eq!(around(&scene, -0.012), (0.0, 0.0));
    assert_eq!(around(&scene, 0.014), (1.0, 0.0));
    let border: Vec<f32> = (-4..=6)
        .map(|i| around(&scene, i as f32 * 0.002).0)
        .collect();
    assert!(border.is_sorted_by(|a, b| *a <= b + 0.02), "{border:?}");
}

#[test]
fn the_grain_in_a_penumbra_is_small() {
    let scene = Scene {
        slope: 0.5,
        caster: |xy| (xy.x < 0.0).then_some(5.0),
    };
    // The middle of the outer half of the penumbra: two rays that decide alone would give 0 or 1 here.
    let (mean, deviation) = around(&scene, 0.0117);
    assert!((0.65..0.9).contains(&mean), "{mean}");
    assert!(deviation < 0.2, "{deviation}");
}

/// The shadow of a low caster starts at its foot and its border stays where the caster ends.
#[test]
fn a_contact_shadow_keeps_its_length() {
    let scene = Scene {
        slope: 0.5,
        caster: |xy| (xy.x < 0.0).then_some(0.02),
    };
    assert_eq!(around(&scene, -0.01), (0.0, 0.0));
    assert!(around(&scene, -0.004).0 < 0.15);
    assert!(around(&scene, 0.004).0 > 0.85);
}

#[test]
fn thin_casters_keep_their_shadow() {
    let casters: [(&str, fn(Vec2) -> Option<f32>); 3] = [
        ("a 1 cm twig at 2 m", |xy| {
            (xy.x.abs() < 0.005).then_some(2.0)
        }),
        ("a 2 cm wire at 15 m", |xy| {
            (xy.x.abs() < 0.01).then_some(15.0)
        }),
        ("a 4 cm rail at 1 m", |xy| {
            (xy.x.abs() < 0.02).then_some(1.0)
        }),
    ];
    for (name, caster) in casters {
        let scene = Scene { slope: 0.5, caster };
        // The normal offset moves the receiver to the side: look for the core of the shadow.
        let core = (-4..=4)
            .map(|i| around(&scene, i as f32 * 0.001).0)
            .fold(1.0, f32::min);
        assert!(core < 0.1, "{name}: {core}");
    }
}
