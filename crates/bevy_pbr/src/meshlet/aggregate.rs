//! Coarser levels of thin aggregate geometry ([`MeshletBuildOptions::aggregate_thin_parts`]), made where
//! simplification gets no further.
//!
//! A tuft of grass or a bush is many thin parts that lie apart. Collapsing edges either keeps them or
//! takes their surface away, so its groups get stuck, and every far instance draws them. Here the
//! surface is kept in another way: the triangles of one cell of a grid that face the same way become
//! one rhombus of their area, at their centre, stretched the way they are stretched. The error of
//! such a level is half its cell, about how far a point of the surface moved.
//!
//! [`MeshletBuildOptions::aggregate_thin_parts`]: super::MeshletBuildOptions::aggregate_thin_parts

use alloc::{collections::BTreeMap, vec::Vec};
use bevy_math::{ops, Mat3, Vec2, Vec3};

/// The longest a rhombus may be, over its width.
const MAX_STRETCH: f32 = 4.0;

/// The longest diagonal of a rhombus, over its cell, so that none stands out of the shape. A square
/// one of more area than that takes is left as it is.
const MAX_LENGTH: f32 = 1.5;

/// The error of a level, over its cell.
const ERROR_PER_CELL: f32 = 0.5;

/// One vertex of the builder's packed vertex buffer.
#[derive(Clone, Copy, Debug)]
pub(super) struct Vertex {
    pub(super) position: Vec3,
    pub(super) normal: Vec3,
    pub(super) uv: Vec2,
}

impl Vertex {
    pub(super) fn from_floats([x, y, z, nx, ny, nz, u, v]: [f32; 8]) -> Self {
        Self {
            position: Vec3::new(x, y, z),
            normal: Vec3::new(nx, ny, nz),
            uv: Vec2::new(u, v),
        }
    }

    pub(super) fn to_floats(self) -> [f32; 8] {
        let (p, n) = (self.position, self.normal);
        [p.x, p.y, p.z, n.x, n.y, n.z, self.uv.x, self.uv.y]
    }
}

/// The triangles of one cell that face one way.
struct Cell {
    area: f32,
    /// Sums over the triangles: centres, vertex normals and face normals weighted by area, and the
    /// second moments of their surface.
    centre: Vec3,
    normal: Vec3,
    face_normal: Vec3,
    moments: Mat3,
    /// The corners of its largest triangle, whose texture the rhombus shows.
    largest: (f32, [Vertex; 3]),
}

/// Which of the six axis directions `normal` is closest to.
fn facing(normal: Vec3) -> u8 {
    let abs = normal.abs();
    let axis = if abs.x >= abs.y && abs.x >= abs.z {
        0
    } else if abs.y >= abs.z {
        1
    } else {
        2
    };
    axis * 2 + u8::from(normal[axis as usize] < 0.0)
}

/// A level of rhombi in place of a group of triangles.
pub(super) struct Rhombi {
    pub(super) vertices: Vec<Vertex>,
    /// Into `vertices`.
    pub(super) indices: Vec<u32>,
    /// The error of the level.
    pub(super) error: f32,
}

/// The share of the triangles a level keeps at most.
const KEPT: f32 = 0.55;

/// [`rhombi`] of the smallest cell that keeps at most [`KEPT`] of the triangles, `None` when no cell
/// of the size of the group or less does.
pub(super) fn half(triangles: &[[Vertex; 3]]) -> Option<Rhombi> {
    let positions = || triangles.iter().flatten().map(|vertex| vertex.position);
    let size = positions().fold(Vec3::MIN, Vec3::max) - positions().fold(Vec3::MAX, Vec3::min);
    let area: f32 = triangles
        .iter()
        .map(|[a, b, c]| {
            (b.position - a.position)
                .cross(c.position - a.position)
                .length()
                * 0.5
        })
        .sum();
    let wanted = (triangles.len() as f32 * KEPT / 2.0).max(1.0);
    // A surface of this area covers about `wanted` cells of this size.
    let mut cell = ops::sqrt(area / wanted);
    while cell > 0.0 && cell < size.length() * 2.0 {
        let (vertices, indices) = rhombi(triangles.iter().copied(), cell);
        if !indices.is_empty() && indices.len() as f32 <= triangles.len() as f32 * 3.0 * KEPT {
            return Some(Rhombi {
                vertices,
                indices,
                error: cell * ERROR_PER_CELL,
            });
        }
        cell *= 1.3;
    }
    None
}

/// Rhombi of the area of `triangles`, one per cell of `cell` units and direction: four vertices and
/// six indices each, in an order that depends on the triangles only.
pub(super) fn rhombi(
    triangles: impl Iterator<Item = [Vertex; 3]>,
    cell: f32,
) -> (Vec<Vertex>, Vec<u32>) {
    let mut cells = BTreeMap::<([i32; 3], u8), Cell>::new();
    for corners in triangles {
        let [a, b, c] = corners.map(|vertex| vertex.position);
        let cross = (b - a).cross(c - a);
        let area = cross.length() * 0.5;
        if area <= 0.0 || !area.is_finite() {
            continue;
        }
        let centre = (a + b + c) / 3.0;
        let key = ((centre / cell).floor().as_ivec3().to_array(), facing(cross));
        let sum = cells.entry(key).or_insert(Cell {
            area: 0.0,
            centre: Vec3::ZERO,
            normal: Vec3::ZERO,
            face_normal: Vec3::ZERO,
            moments: Mat3::ZERO,
            largest: (0.0, corners),
        });
        sum.area += area;
        sum.centre += centre * area;
        sum.normal += corners.iter().map(|vertex| vertex.normal).sum::<Vec3>() * (area / 3.0);
        sum.face_normal += cross * 0.5;
        // The second moments of a triangle: a twelfth of its area times the outer products of its
        // corners and nine times that of its centre.
        for (position, weight) in [(a, 1.0), (b, 1.0), (c, 1.0), (centre, 9.0)] {
            sum.moments += Mat3::from_cols(
                position * position.x,
                position * position.y,
                position * position.z,
            ) * (area * weight / 12.0);
        }
        if area > sum.largest.0 {
            sum.largest = (area, corners);
        }
    }

    let mut vertices = Vec::with_capacity(cells.len() * 4);
    let mut indices = Vec::with_capacity(cells.len() * 6);
    for sum in cells.into_values() {
        let centre = sum.centre / sum.area;
        let face = sum.face_normal.normalize_or(Vec3::Y);
        let shading = sum.normal.normalize_or(face);

        // The longer axis of the vertices within the rhombus' plane, and how much longer it is.
        let spread = sum.moments
            - Mat3::from_cols(centre * centre.x, centre * centre.y, centre * centre.z) * sum.area;
        let (u, v) = face.any_orthonormal_pair();
        let (uu, uv, vv) = (u.dot(spread * u), u.dot(spread * v), v.dot(spread * v));
        let angle = 0.5 * ops::atan2(2.0 * uv, uu - vv);
        let (sin, cos) = ops::sin_cos(angle);
        let long = u * cos + v * sin;
        let wide = face.cross(long);
        let longest = long.dot(spread * long).max(0.0);
        let narrowest = wide.dot(spread * wide).max(longest * 1e-6);
        let stretch = if longest > 0.0 {
            ops::sqrt(longest / narrowest).clamp(1.0, MAX_STRETCH)
        } else {
            1.0
        };
        let longest_allowed = MAX_LENGTH * cell;
        let stretch = stretch
            .min(longest_allowed * longest_allowed / (2.0 * sum.area))
            .max(1.0);
        let half_long = ops::sqrt(2.0 * sum.area * stretch) * 0.5;
        let half_wide = sum.area / (2.0 * half_long);

        // As many texels per unit as the largest triangle has, about its middle.
        let [a, b, c] = sum.largest.1;
        let uv_centre = (a.uv + b.uv + c.uv) / 3.0;
        let density = ops::sqrt((b.uv - a.uv).perp_dot(c.uv - a.uv).abs() * 0.5 / sum.largest.0);

        let first = vertices.len() as u32;
        for offset in [
            Vec2::new(half_long, 0.0),
            Vec2::new(0.0, half_wide),
            Vec2::new(-half_long, 0.0),
            Vec2::new(0.0, -half_wide),
        ] {
            vertices.push(Vertex {
                position: centre + long * offset.x + wide * offset.y,
                normal: shading,
                uv: uv_centre + offset * density,
            });
        }
        indices.extend([0, 1, 2, 0, 2, 3].map(|corner| first + corner));
    }
    (vertices, indices)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex(position: Vec3) -> Vertex {
        Vertex {
            position,
            normal: Vec3::Z,
            uv: position.truncate(),
        }
    }

    /// A blade: `segments` quads of 1 cm width along x, 1 cm long each, facing +z.
    fn blade(segments: usize) -> Vec<[Vertex; 3]> {
        (0..segments)
            .flat_map(|i| {
                let x = i as f32 * 0.01;
                let [a, b, c, d] = [
                    Vec3::new(x, 0.0, 0.0),
                    Vec3::new(x + 0.01, 0.0, 0.0),
                    Vec3::new(x + 0.01, 0.01, 0.0),
                    Vec3::new(x, 0.01, 0.0),
                ]
                .map(vertex);
                [[a, b, c], [a, c, d]]
            })
            .collect()
    }

    fn area(vertices: &[Vertex], indices: &[u32]) -> f32 {
        indices
            .as_chunks::<3>()
            .0
            .iter()
            .map(|t| {
                let [a, b, c] = t.map(|i| vertices[i as usize].position);
                (b - a).cross(c - a).length() * 0.5
            })
            .sum()
    }

    #[test]
    fn a_blade_becomes_a_rhombus_of_its_area_along_it() {
        let (vertices, indices) = rhombi(blade(8).into_iter(), 1.0);
        assert_eq!((vertices.len(), indices.len()), (4, 6));
        assert!((area(&vertices, &indices) - 0.0008).abs() < 1e-7);
        let long = vertices[0].position - vertices[2].position;
        let wide = vertices[1].position - vertices[3].position;
        assert!(long.x.abs() > 0.079 && long.y.abs() < 1e-4, "{long}");
        assert!((long.length() / wide.length() - MAX_STRETCH).abs() < 1e-3);
        // Its front is the blade's front.
        let [a, b, c] = [0, 1, 2].map(|i| vertices[indices[i] as usize].position);
        assert!((b - a).cross(c - a).z > 0.0);
    }

    #[test]
    fn cells_and_both_sides_stay_apart() {
        let mut both = blade(8);
        both.extend(blade(8).into_iter().map(|[a, b, c]| [a, c, b]));
        let (vertices, indices) = rhombi(both.iter().copied(), 1.0);
        assert_eq!(vertices.len(), 8, "one per side");
        assert!((area(&vertices, &indices) - 0.0016).abs() < 1e-7);
        let (small, small_indices) = rhombi(both.into_iter(), 0.02);
        assert_eq!(small.len(), 32, "a cell holds two segments");
        assert!((area(&small, &small_indices) - 0.0016).abs() < 1e-7);
    }

    fn point_triangle(p: Vec3, [a, b, c]: [Vec3; 3]) -> f32 {
        let (ab, ac, ap) = (b - a, c - a, p - a);
        let (d1, d2) = (ab.dot(ap), ac.dot(ap));
        if d1 <= 0.0 && d2 <= 0.0 {
            return ap.length();
        }
        let bp = p - b;
        let (d3, d4) = (ab.dot(bp), ac.dot(bp));
        if d3 >= 0.0 && d4 <= d3 {
            return bp.length();
        }
        let vc = d1 * d4 - d3 * d2;
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            return (ap - ab * (d1 / (d1 - d3))).length();
        }
        let cp = p - c;
        let (d5, d6) = (ab.dot(cp), ac.dot(cp));
        if d6 >= 0.0 && d5 <= d6 {
            return cp.length();
        }
        let vb = d5 * d2 - d1 * d6;
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            return (ap - ac * (d2 / (d2 - d6))).length();
        }
        let va = d3 * d6 - d5 * d4;
        if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
            return (p - (b + (c - b) * ((d4 - d3) / (d4 - d3 + d5 - d6)))).length();
        }
        let denom = 1.0 / (va + vb + vc);
        (ap - ab * (vb * denom) - ac * (vc * denom)).length()
    }

    /// Distances of the points to the nearest of the triangles, sorted.
    fn distances(points: &[Vec3], triangles: &[[Vec3; 3]]) -> Vec<f32> {
        let mut out: Vec<f32> = points
            .iter()
            .map(|&p| {
                triangles
                    .iter()
                    .map(|&t| point_triangle(p, t))
                    .fold(f32::MAX, f32::min)
            })
            .collect();
        out.sort_by(f32::total_cmp);
        out
    }

    /// Corners, edge middles and centres: enough points for a distance between two surfaces.
    fn samples(triangles: &[[Vec3; 3]]) -> Vec<Vec3> {
        triangles
            .iter()
            .flat_map(|&[a, b, c]| {
                [a, b, c, (a + b) / 2.0, (b + c) / 2.0, (c + a) / 2.0, (a + b + c) / 3.0]
            })
            .collect()
    }

    fn random(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (*state >> 8) as f32 / 16_777_216.0
    }

    /// Grass: bent blades 8 mm wide and about 30 cm tall in a circle of 20 cm.
    fn tuft(blades: u32) -> Vec<[Vertex; 3]> {
        let mut seed = 7;
        let mut out = Vec::new();
        for _ in 0..blades {
            let foot = Vec3::new(random(&mut seed) - 0.5, 0.0, random(&mut seed) - 0.5) * 0.4;
            let turn = random(&mut seed) * core::f32::consts::TAU;
            let (side, lean) = (
                Vec3::new(ops::cos(turn), 0.0, ops::sin(turn)),
                Vec3::new(-ops::sin(turn), 0.0, ops::cos(turn)),
            );
            let height = 0.2 + 0.2 * random(&mut seed);
            let at = |i: u32, right: f32| {
                let t = i as f32 / 6.0;
                vertex(foot + Vec3::Y * (height * t) + lean * (0.12 * t * t) + side * (right * 0.004 * (1.0 - t)))
            };
            for i in 0..6 {
                let [a, b, c, d] = [at(i, -1.0), at(i, 1.0), at(i + 1, 1.0), at(i + 1, -1.0)];
                out.extend([[a, b, c], [a, c, d]]);
            }
        }
        out
    }

    /// A bush: leaves 4 cm long and 2 cm wide, turned at random, in a ball of 30 cm radius.
    fn bush(leaves: u32) -> Vec<[Vertex; 3]> {
        let mut seed = 11;
        let mut out = Vec::new();
        while out.len() < leaves as usize * 2 {
            let mut unit = || Vec3::new(random(&mut seed), random(&mut seed), random(&mut seed)) * 2.0 - 1.0;
            let centre = unit();
            let (long, other) = (unit().normalize_or(Vec3::X), unit());
            if centre.length() > 1.0 {
                continue;
            }
            let centre = centre * 0.3;
            let wide = long.cross(other).normalize_or(Vec3::Y);
            let [a, b, c, d] = [long * 0.02, wide * 0.01, long * -0.02, wide * -0.01]
                .map(|offset| vertex(centre + offset));
            out.extend([[a, b, c], [a, c, d]]);
        }
        out
    }

    #[test]
    #[ignore = "measures: how far the levels of thin geometry lie from their source"]
    fn error_against_distance() {
        for (name, source) in [("tuft", tuft(200)), ("bush", bush(1000))] {
            let original: Vec<[Vec3; 3]> = source.iter().map(|t| t.map(|v| v.position)).collect();
            let mut level = source;
            for step in 1..=5 {
                let Some(next) = half(&level) else { break };
                level = next
                    .indices
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .map(|t| t.map(|i| next.vertices[i as usize]))
                    .collect();
                let now: Vec<[Vec3; 3]> = level.iter().map(|t| t.map(|v| v.position)).collect();
                let lost = distances(&samples(&original), &now);
                let added = distances(&samples(&now), &original);
                let at = |d: &[f32], share: f32| d[((d.len() - 1) as f32 * share) as usize] / next.error;
                println!(
                    "{name} level {step}: {} triangles, error {:.4} m; source to level / error: p50 {:.2} p95 {:.2} p99 {:.2} max {:.2}; level to source / error: p50 {:.2} p95 {:.2} p99 {:.2} max {:.2}",
                    now.len(),
                    next.error,
                    at(&lost, 0.5),
                    at(&lost, 0.95),
                    at(&lost, 0.99),
                    at(&lost, 1.0),
                    at(&added, 0.5),
                    at(&added, 0.95),
                    at(&added, 0.99),
                    at(&added, 1.0),
                );
            }
        }
    }
}
