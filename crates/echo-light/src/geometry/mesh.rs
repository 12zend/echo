//! Indexed triangle meshes with a SAH bounding volume hierarchy.
//!
//! Intersection uses the watertight ray–triangle test of Woop, Benthin and Wald,
//! "Watertight Ray/Triangle Intersection", Journal of Computer Graphics Techniques 2(1), 2013.
//! Shared edges and vertices are tested with bit-identical arithmetic from both sides, so a
//! ray that crosses a closed mesh never slips through a seam.
//!
//! Units: vertices and lengths are in metres (SI, `f64`), following the rest of `geometry`.
//!
//! Terms: PH-08-002

use std::collections::HashMap;

use echo_core::math::Vec3;

use super::bvh::Bvh;
use super::ray::{Hit, Ray};

/// Errors from building or validating a mesh.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MeshError {
    /// A triangle refers to a vertex index that does not exist.
    IndexOutOfRange,
    /// A triangle lists the same vertex twice.
    RepeatedIndex,
    /// The per-vertex normal list does not match the vertex count.
    NormalCountMismatch,
    /// A generator parameter is outside its admissible range (see the message in the caller).
    InvalidParameter,
}

/// Sentinel for "no triangle" inside the traversal.
const NO_TRIANGLE: u32 = u32::MAX;

/// An indexed triangle mesh (no acceleration structure).
///
/// Triangles are counter-clockwise seen from the outside of a closed surface, so the
/// winding normal `normalize((v1 - v0) x (v2 - v0))` points outward.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub struct TriangleMesh {
    /// Vertex positions in metres.
    pub vertices: Vec<Vec3<f64>>,
    /// Vertex indices of each triangle.
    pub triangles: Vec<[u32; 3]>,
    /// Optional unit vertex normals for shading (dimensionless).
    pub normals: Option<Vec<Vec3<f64>>>,
}

impl TriangleMesh {
    /// Creates a mesh and checks that every index is in range and no triangle repeats a vertex.
    ///
    /// Terms: PH-08-002
    pub fn new(vertices: Vec<Vec3<f64>>, triangles: Vec<[u32; 3]>) -> Result<Self, MeshError> {
        let n = vertices.len() as u64;
        for tri in &triangles {
            if tri.iter().any(|&i| u64::from(i) >= n) {
                return Err(MeshError::IndexOutOfRange);
            }
            if tri[0] == tri[1] || tri[1] == tri[2] || tri[0] == tri[2] {
                return Err(MeshError::RepeatedIndex);
            }
        }
        Ok(Self {
            vertices,
            triangles,
            normals: None,
        })
    }

    /// Attaches one unit shading normal per vertex.
    ///
    /// Terms: PH-08-002
    pub fn with_normals(mut self, normals: Vec<Vec3<f64>>) -> Result<Self, MeshError> {
        if normals.len() != self.vertices.len() {
            return Err(MeshError::NormalCountMismatch);
        }
        self.normals = Some(normals);
        Ok(self)
    }

    /// Positions of the three vertices of triangle `i`.
    fn corners(&self, i: usize) -> [Vec3<f64>; 3] {
        let [a, b, c] = self.triangles[i];
        [
            self.vertices[a as usize],
            self.vertices[b as usize],
            self.vertices[c as usize],
        ]
    }

    /// Surface area in m², the sum of triangle areas.
    ///
    /// Terms: PH-08-002
    pub fn surface_area(&self) -> f64 {
        (0..self.triangles.len())
            .map(|i| {
                let [a, b, c] = self.corners(i);
                0.5 * (b - a).cross(c - a).norm()
            })
            .sum()
    }

    /// Enclosed volume in m³ by the divergence theorem, `sum v0 · (v1 x v2) / 6`.
    ///
    /// Positive for a closed mesh with outward winding. Meaningful only when
    /// [`TriangleMesh::is_closed`] is `true`.
    ///
    /// Terms: PH-08-002
    pub fn signed_volume(&self) -> f64 {
        (0..self.triangles.len())
            .map(|i| {
                let [a, b, c] = self.corners(i);
                a.dot(b.cross(c)) / 6.0
            })
            .sum()
    }

    /// `true` when the triangles form a closed, consistently oriented 2-manifold.
    ///
    /// Every directed edge `(a, b)` must occur exactly once and its reverse `(b, a)` must occur
    /// exactly once. This rules out holes, T-junctions, duplicated faces and mixed winding.
    ///
    /// Terms: PH-08-002
    pub fn is_closed(&self) -> bool {
        if self.triangles.is_empty() {
            return false;
        }
        let mut directed: HashMap<(u32, u32), u32> = HashMap::new();
        for &[a, b, c] in &self.triangles {
            for e in [(a, b), (b, c), (c, a)] {
                *directed.entry(e).or_insert(0) += 1;
            }
        }
        directed
            .iter()
            .all(|(&(a, b), &count)| count == 1 && directed.get(&(b, a)).copied() == Some(1))
    }

    /// Reverses every triangle's winding (flips all normals).
    pub(crate) fn flip_winding(&mut self) {
        for tri in &mut self.triangles {
            tri.swap(1, 2);
        }
    }
}

/// A triangle mesh with its bounding volume hierarchy.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub struct Mesh {
    mesh: TriangleMesh,
    bvh: Bvh,
    /// Corners in the order of the leaves, next to each other in memory.
    near: Vec<[Vec3<f64>; 3]>,
}

/// Nearest hit on a [`Mesh`].
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeshHit {
    /// Hit record. `normal` is the geometric (winding) normal, as for [`super::Triangle`].
    pub hit: Hit,
    /// Index of the hit triangle.
    pub triangle: u32,
    /// Shading normal: the barycentric blend of vertex normals when present, otherwise the
    /// geometric normal. Not renormalised to the front side.
    pub shading_normal: Vec3<f64>,
}

impl Mesh {
    /// Builds the BVH for `mesh`.
    ///
    /// Terms: PH-08-002
    pub fn new(mesh: TriangleMesh) -> Self {
        let corners: Vec<[Vec3<f64>; 3]> =
            (0..mesh.triangles.len()).map(|i| mesh.corners(i)).collect();
        let bvh = Bvh::build(&corners);
        let near = bvh.order().iter().map(|&i| corners[i as usize]).collect();
        Self { mesh, bvh, near }
    }

    /// The underlying triangle data.
    ///
    /// Terms: PH-08-002
    pub fn mesh(&self) -> &TriangleMesh {
        &self.mesh
    }

    /// Box around the triangles, `None` without any.
    ///
    /// Terms: PH-08-002
    pub fn bounds(&self) -> Option<(Vec3<f64>, Vec3<f64>)> {
        self.near
            .iter()
            .flatten()
            .map(|&p| (p, p))
            .reduce(|(a, b), (p, _)| {
                (
                    Vec3::new(a.x.min(p.x), a.y.min(p.y), a.z.min(p.z)),
                    Vec3::new(b.x.max(p.x), b.y.max(p.y), b.z.max(p.z)),
                )
            })
    }

    /// Nearest hit within `[ray.t_min, ray.t_max]`, found through the BVH.
    ///
    /// Ties in `t` go to the smaller triangle index, so the result is identical to
    /// [`Mesh::intersect_brute_force`].
    ///
    /// Terms: PH-08-002
    pub fn intersect(&self, ray: &Ray) -> Option<MeshHit> {
        let setup = RaySetup::new(ray);
        let mut best = Best::new(ray.t_max);
        self.bvh.visit(&setup, ray.t_max, |k, _| {
            let (t, bary) = hit_triangle(&setup, &self.near[k], best.t)?;
            best.offer(t, self.bvh.order()[k], bary);
            Some(best.t)
        });
        self.finish(ray, best)
    }

    /// Whether anything is hit within the interval of the ray. Stops at the first hit.
    ///
    /// Terms: PH-08-087
    pub fn blocks(&self, ray: &Ray) -> bool {
        let setup = RaySetup::new(ray);
        let mut met = false;
        self.bvh.visit(&setup, ray.t_max, |k, limit| {
            if !met && hit_triangle(&setup, &self.near[k], limit).is_some() {
                met = true;
            }
            // No box is left on an empty interval.
            met.then_some(f64::NEG_INFINITY)
        });
        met
    }

    /// Nearest hit by testing every triangle. Reference for [`Mesh::intersect`].
    ///
    /// Terms: PH-08-002
    pub fn intersect_brute_force(&self, ray: &Ray) -> Option<MeshHit> {
        let setup = RaySetup::new(ray);
        let mut best = Best::new(ray.t_max);
        for i in 0..self.mesh.triangles.len() {
            let corners = self.mesh.corners(i);
            if let Some((t, bary)) = hit_triangle(&setup, &corners, best.t) {
                best.offer(t, i as u32, bary);
            }
        }
        self.finish(ray, best)
    }

    fn finish(&self, ray: &Ray, best: Best) -> Option<MeshHit> {
        if best.tri == NO_TRIANGLE {
            return None;
        }
        let i = best.tri as usize;
        let [a, b, c] = self.mesh.triangles[i];
        let corners = self.mesh.corners(i);
        let geometric = (corners[1] - corners[0])
            .cross(corners[2] - corners[0])
            .normalized();
        let point = ray.at(best.t);
        let [w0, w1, w2] = best.bary;
        let shading_normal = match &self.mesh.normals {
            Some(n) => {
                let blended = n[a as usize] * w0 + n[b as usize] * w1 + n[c as usize] * w2;
                blended.normalized()
            }
            None => geometric,
        };
        let mut hit = Hit::new(best.t, point, geometric, ray.dir);
        hit.smooth = shading_normal;
        Some(MeshHit {
            hit,
            triangle: best.tri,
            shading_normal,
        })
    }
}

/// Running nearest candidate. `t` starts at the ray's `t_max` (inclusive bound).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Best {
    pub(crate) t: f64,
    pub(crate) tri: u32,
    pub(crate) bary: [f64; 3],
}

impl Best {
    fn new(t_max: f64) -> Self {
        Self {
            t: t_max,
            tri: NO_TRIANGLE,
            bary: [0.0; 3],
        }
    }

    /// Accepts a candidate if it is nearer, or equally near with a smaller index.
    pub(crate) fn offer(&mut self, t: f64, tri: u32, bary: [f64; 3]) {
        if self.tri == NO_TRIANGLE || t < self.t || (t == self.t && tri < self.tri) {
            self.t = t;
            self.tri = tri;
            self.bary = bary;
        }
    }
}

/// Per-ray constants of the watertight test (Woop et al. 2013, section 4).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RaySetup {
    pub(crate) origin: [f64; 3],
    pub(crate) inv_dir: [f64; 3],
    pub(crate) kx: usize,
    pub(crate) ky: usize,
    pub(crate) kz: usize,
    sx: f64,
    sy: f64,
    sz: f64,
    pub(crate) t_min: f64,
}

impl RaySetup {
    pub(crate) fn new(ray: &Ray) -> Self {
        let d = [ray.dir.x, ray.dir.y, ray.dir.z];
        let mut kz = 0;
        for k in 1..3 {
            if d[k].abs() > d[kz].abs() {
                kz = k;
            }
        }
        let mut kx = (kz + 1) % 3;
        let mut ky = (kx + 1) % 3;
        if d[kz] < 0.0 {
            core::mem::swap(&mut kx, &mut ky);
        }
        let sx = d[kx] / d[kz];
        let sy = d[ky] / d[kz];
        let sz = 1.0 / d[kz];
        Self {
            origin: [ray.origin.x, ray.origin.y, ray.origin.z],
            inv_dir: [1.0 / d[0], 1.0 / d[1], 1.0 / d[2]],
            kx,
            ky,
            kz,
            sx,
            sy,
            sz,
            t_min: ray.t_min,
        }
    }
}

/// Watertight ray–triangle test. Returns `t` and the barycentric weights of the three
/// vertices, accepted when `t` lies in `[t_min, t_max]`.
pub(crate) fn hit_triangle(
    s: &RaySetup,
    corners: &[Vec3<f64>; 3],
    t_max: f64,
) -> Option<(f64, [f64; 3])> {
    let pick = |p: Vec3<f64>| {
        let c = [p.x, p.y, p.z];
        [
            c[s.kx] - s.origin[s.kx],
            c[s.ky] - s.origin[s.ky],
            c[s.kz] - s.origin[s.kz],
        ]
    };
    let a = pick(corners[0]);
    let b = pick(corners[1]);
    let c = pick(corners[2]);
    // Shear and scale the triangle so the ray runs along +z.
    let ax = a[0] - s.sx * a[2];
    let ay = a[1] - s.sy * a[2];
    let bx = b[0] - s.sx * b[2];
    let by = b[1] - s.sy * b[2];
    let cx = c[0] - s.sx * c[2];
    let cy = c[1] - s.sy * c[2];
    // Scaled barycentric coordinates: weights of v0, v1, v2.
    let u = cx * by - cy * bx;
    let v = ax * cy - ay * cx;
    let w = bx * ay - by * ax;
    if (u < 0.0 || v < 0.0 || w < 0.0) && (u > 0.0 || v > 0.0 || w > 0.0) {
        return None;
    }
    let det = u + v + w;
    if det == 0.0 || det.is_nan() {
        return None;
    }
    let az = s.sz * a[2];
    let bz = s.sz * b[2];
    let cz = s.sz * c[2];
    // `t * det` without the division, so the sign tests are exact.
    let t_num = u * az + v * bz + w * cz;
    if det < 0.0 && (t_num >= 0.0 || t_num < t_max * det) {
        return None;
    }
    if det > 0.0 && (t_num <= 0.0 || t_num > t_max * det) {
        return None;
    }
    let rdet = 1.0 / det;
    let t = t_num * rdet;
    if t < s.t_min || t > t_max || t.is_nan() {
        return None;
    }
    Some((t, [u * rdet, v * rdet, w * rdet]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_out_of_range_index() {
        let v = vec![Vec3::new(0.0, 0.0, 0.0); 3];
        assert_eq!(
            TriangleMesh::new(v, vec![[0, 1, 3]]),
            Err(MeshError::IndexOutOfRange)
        );
    }

    /// A ray that is not a number hits nothing, and the search ends.
    #[test]
    fn a_ray_that_is_not_a_number_ends() {
        let step = |i: u32, k: f64| (f64::from(i) * k).sin();
        let vertices: Vec<_> = (0..90)
            .map(|i| Vec3::new(step(i, 1.3), step(i, 2.1), step(i, 3.7)))
            .collect();
        let triangles = (0..30).map(|i| [3 * i, 3 * i + 1, 3 * i + 2]).collect();
        let mesh = Mesh::new(TriangleMesh::new(vertices, triangles).unwrap());
        let (n, inf) = (f64::NAN, f64::INFINITY);
        for (o, d) in [
            ([n, 0.0, 0.0], [0.0, 0.0, 1.0]),
            ([0.0; 3], [n; 3]),
            ([0.0; 3], [0.0; 3]),
            ([inf, 0.0, 0.0], [1.0, 0.0, 0.0]),
            ([0.0, inf, n], [n, 1.0, 0.0]),
        ] {
            let v = |a: [f64; 3]| Vec3::new(a[0], a[1], a[2]);
            let mut ray = Ray::new(Vec3::new(0.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0));
            (ray.origin, ray.dir) = (v(o), v(d));
            assert!(
                mesh.intersect(&ray).is_none() && !mesh.blocks(&ray),
                "{o:?} {d:?}"
            );
        }
    }
}
