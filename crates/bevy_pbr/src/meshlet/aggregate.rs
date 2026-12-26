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

/// [`rhombi`] of the smallest cell that keeps at most [`KEPT`] of the triangles. `None` when the
/// error of that is not below `limit` (the error of the simplification), or the cell outgrows the group.
pub(super) fn half(triangles: &[[Vertex; 3]], limit: Option<f32>) -> Option<Rhombi> {
    let positions = || triangles.iter().flatten().map(|vertex| vertex.position);
    let size = positions().fold(Vec3::MIN, Vec3::max) - positions().fold(Vec3::MAX, Vec3::min);
    let area: f32 = triangles
        .iter()
        .map(|[a, b, c]| (b.position - a.position).cross(c.position - a.position).length() * 0.5)
        .sum();
    let wanted = (triangles.len() as f32 * KEPT / 2.0).max(1.0);
    // A surface of this area covers about `wanted` cells of this size.
    let mut cell = ops::sqrt(area / wanted);
    let largest = (limit.unwrap_or(f32::MAX) / ERROR_PER_CELL).min(size.length() * 2.0);
    while cell > 0.0 && cell < largest {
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
        let stretch = stretch.min(longest_allowed * longest_allowed / (2.0 * sum.area)).max(1.0);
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
}
