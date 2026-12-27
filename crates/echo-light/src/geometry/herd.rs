//! Many copies of a few meshes: grass, gravel, leaves, a forest.
//!
//! A copy is a mesh, a rotation, a size and a place. A tree of boxes over the copies finds the few that
//! a ray can meet, and the ray is then followed in the frame of the mesh.
//!
//! Terms: PH-08-002

use std::sync::Arc;

use echo_core::math::{Mat3, Vec3};

use super::bvh::Bvh;
use super::mesh::{Mesh, RaySetup};
use super::ray::{Hit, Ray};

/// Copy of a mesh.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Copy {
    /// Index of the mesh in the herd.
    pub mesh: u32,
    /// Rotation matrix.
    pub rotation: Mat3<f64>,
    /// Size factor, positive.
    pub scale: f64,
    /// Where the origin of the mesh goes, m.
    pub position: Vec3<f64>,
}

impl Copy {
    /// World point of a point of the mesh.
    pub fn point(&self, p: Vec3<f64>) -> Vec3<f64> {
        self.rotation.mul_vec(p) * self.scale + self.position
    }
}

/// Copies of meshes with one material.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, PartialEq)]
pub struct Herd {
    meshes: Vec<Arc<Mesh>>,
    /// Corners of the box around each mesh.
    boxes: Vec<(Vec3<f64>, Vec3<f64>)>,
    copies: Vec<Copy>,
    tree: Bvh,
}

impl Herd {
    /// Herd of `copies`; those of an unknown mesh, or without a positive size, are left out.
    ///
    /// Terms: PH-08-002
    pub fn new(meshes: Vec<Arc<Mesh>>, copies: Vec<Copy>) -> Self {
        let boxes: Vec<(Vec3<f64>, Vec3<f64>)> = meshes
            .iter()
            .map(|m| {
                let far = Vec3::new(f64::INFINITY, f64::INFINITY, f64::INFINITY);
                m.mesh().vertices.iter().fold((far, -far), |(a, b), p| {
                    (
                        Vec3::new(a.x.min(p.x), a.y.min(p.y), a.z.min(p.z)),
                        Vec3::new(b.x.max(p.x), b.y.max(p.y), b.z.max(p.z)),
                    )
                })
            })
            .collect();
        let copies: Vec<Copy> = copies
            .into_iter()
            .filter(|c| c.scale > 0.0 && (c.mesh as usize) < meshes.len())
            .collect();
        let corners: Vec<[Vec3<f64>; 3]> = copies
            .iter()
            .map(|c| {
                let (lo, hi) = around(c, boxes[c.mesh as usize]);
                [lo, hi, lo]
            })
            .collect();
        Self {
            tree: Bvh::single(&corners),
            meshes,
            boxes,
            copies,
        }
    }

    /// The meshes.
    pub fn meshes(&self) -> &[Arc<Mesh>] {
        &self.meshes
    }

    /// The copies.
    pub fn copies(&self) -> &[Copy] {
        &self.copies
    }

    /// Box around all copies, `None` without any.
    pub fn bounds(&self) -> Option<(Vec3<f64>, Vec3<f64>)> {
        self.copies
            .iter()
            .map(|c| around(c, self.boxes[c.mesh as usize]))
            .reduce(|(a, b), (c, d)| {
                (
                    Vec3::new(a.x.min(c.x), a.y.min(c.y), a.z.min(c.z)),
                    Vec3::new(b.x.max(d.x), b.y.max(d.y), b.z.max(d.z)),
                )
            })
    }

    /// Whether a copy is hit within the interval of the ray.
    ///
    /// Terms: PH-08-087
    pub fn blocks(&self, ray: &Ray) -> bool {
        let setup = RaySetup::new(ray);
        let mut met = false;
        self.tree.visit(&setup, ray.t_max, |k, _| {
            if !met {
                let i = self.tree.order()[k];
                let c = &self.copies[i as usize];
                met = self.meshes[c.mesh as usize].blocks(&local(c, ray, ray.t_max));
            }
            met.then_some(f64::NEG_INFINITY)
        });
        met
    }

    /// Nearest hit. The tag of the hit is the index of the copy.
    ///
    /// Terms: PH-08-002
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let setup = RaySetup::new(ray);
        let mut best: Option<Hit> = None;
        self.tree.visit(&setup, ray.t_max, |k, t_max| {
            let i = self.tree.order()[k];
            let c = &self.copies[i as usize];
            let m = self.meshes[c.mesh as usize].intersect(&local(c, ray, t_max))?;
            let t = m.hit.t * c.scale;
            // Rounding may put an equal hit a hair behind the best one.
            // Between equal hits the first copy counts, in whatever order they are met.
            if t > t_max || best.is_some_and(|b| t == b.t && i > b.tag) {
                return None;
            }
            let mut hit = Hit::new(t, ray.at(t), c.rotation.mul_vec(m.hit.normal), ray.dir);
            hit.smooth = c.rotation.mul_vec(m.shading_normal);
            hit.tag = i;
            best = Some(hit);
            Some(t)
        });
        best
    }
}

/// The ray in the frame of the mesh of a copy, up to `t_max`.
fn local(c: &Copy, ray: &Ray, t_max: f64) -> Ray {
    let back = c.rotation.transpose();
    let k = 1.0 / c.scale;
    let mut out = Ray::new(
        back.mul_vec(ray.origin - c.position) * k,
        back.mul_vec(ray.dir),
    );
    out.t_min = ray.t_min * k;
    out.t_max = t_max * k;
    out
}

/// Box around a copy: the middle moves, and the half sides add up by the size of the matrix entries.
fn around(c: &Copy, (lo, hi): (Vec3<f64>, Vec3<f64>)) -> (Vec3<f64>, Vec3<f64>) {
    let (m, h) = (c.point((lo + hi) * 0.5), (hi - lo) * (0.5 * c.scale));
    let r = |a: Vec3<f64>| {
        let v = c.rotation.transpose().mul_vec(a);
        v.x.abs() * h.x + v.y.abs() * h.y + v.z.abs() * h.z
    };
    let e = Vec3::new(
        r(Vec3::new(1.0, 0.0, 0.0)),
        r(Vec3::new(0.0, 1.0, 0.0)),
        r(Vec3::new(0.0, 0.0, 1.0)),
    );
    (m - e, m + e)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::{TriangleMesh, icosphere};
    use echo_core::rng::Rng;

    /// A herd is hit exactly where one mesh made of all the copies is.
    #[test]
    fn a_herd_is_the_union_of_its_copies() {
        let ball = icosphere(0.5, 1).unwrap();
        let rng = Rng::new(3, 1);
        let mut all = (Vec::new(), Vec::new());
        let copies: Vec<Copy> = (0..200u32)
            .map(|i| {
                let u = |k| rng.uniform_f64(i, 0, k);
                let (s, c) = (6.0 * u(0)).sin_cos();
                let copy = Copy {
                    mesh: 0,
                    rotation: Mat3::from_rows([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]]),
                    scale: 0.2 + u(1),
                    position: Vec3::new(u(2), u(3), u(4)) * 12.0,
                };
                let n = all.0.len() as u32;
                all.0.extend(ball.vertices.iter().map(|&p| copy.point(p)));
                all.1
                    .extend(ball.triangles.iter().map(|t| t.map(|i| i + n)));
                copy
            })
            .collect();
        let herd = Herd::new(vec![Arc::new(Mesh::new(ball))], copies);
        let one = Mesh::new(TriangleMesh::new(all.0, all.1).unwrap());
        let mut hits = 0;
        for i in 0..3000u32 {
            let u = |k| rng.uniform_f64(i, 1, k);
            let o = Vec3::new(u(0), u(1), u(2)) * 12.0;
            let d = Vec3::new(u(3) - 0.5, u(4) - 0.5, u(5) - 0.5).normalized();
            let ray = Ray::new(o, d);
            let (a, b) = (herd.intersect(&ray), one.intersect(&ray));
            assert_eq!(herd.blocks(&ray), a.is_some());
            assert_eq!(a.is_some(), b.is_some(), "ray {i}");
            if let (Some(a), Some(b)) = (a, b) {
                hits += 1;
                assert!((a.t - b.hit.t).abs() < 1e-9 && a.normal.dot(b.hit.normal) > 0.999_999);
            }
        }
        assert!(hits > 500, "{hits}");
    }
}
