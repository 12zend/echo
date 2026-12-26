//! Rays and ray–surface hit records.
//!
//! Units: positions are in metres (SI, `f64`, AGENTS.md §4 reference precision).
//! The ray parameter `t` is a length along the unit direction, so `t` is in metres too.

use echo_core::math::Vec3;

/// A half-line `origin + t * dir`, valid for `t` in `[t_min, t_max]`.
///
/// `dir` is a unit vector (enforced by [`Ray::new`]). Positions in metres.
///
/// Terms: PH-08-001, PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    /// Origin in metres.
    pub origin: Vec3<f64>,
    /// Unit direction (dimensionless).
    pub dir: Vec3<f64>,
    /// Smallest admissible ray parameter, in metres along `dir`.
    pub t_min: f64,
    /// Largest admissible ray parameter, in metres along `dir`.
    pub t_max: f64,
}

impl Ray {
    /// Creates a ray with `t_min = 0` and `t_max = +inf`. `dir` is normalized.
    ///
    /// Terms: PH-08-001
    pub fn new(origin: Vec3<f64>, dir: Vec3<f64>) -> Self {
        Self {
            origin,
            dir: dir.normalized(),
            t_min: 0.0,
            t_max: f64::INFINITY,
        }
    }

    /// Point at ray parameter `t`, in metres.
    ///
    /// Terms: PH-08-001
    pub fn at(&self, t: f64) -> Vec3<f64> {
        self.origin + self.dir * t
    }
}

/// Result of a ray–surface intersection.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hit {
    /// Ray parameter of the hit, in metres along the ray direction.
    pub t: f64,
    /// Hit position in metres.
    pub point: Vec3<f64>,
    /// Geometric unit normal, pointing outward from the surface.
    ///
    /// For a [`super::Plane`] this is the stored normal; for a [`super::Triangle`] it is the
    /// winding normal `normalize((v1 - v0) x (v2 - v0))`.
    pub normal: Vec3<f64>,
    /// `true` when the ray arrives from the side the normal points to (`dir · normal < 0`).
    pub front_face: bool,
    /// Unit normal of the smooth surface that the triangles of a mesh stand for; `normal` where there is
    /// none.
    pub smooth: Vec3<f64>,
    /// Index of the copy in a [`super::Herd`], 0 otherwise.
    pub tag: u32,
}

impl Hit {
    /// Builds a hit from its parts, deriving `front_face` from the ray direction.
    ///
    /// Terms: PH-08-002
    pub(crate) fn new(t: f64, point: Vec3<f64>, outward_normal: Vec3<f64>, dir: Vec3<f64>) -> Self {
        Self {
            t,
            point,
            normal: outward_normal,
            front_face: dir.dot(outward_normal) < 0.0,
            smooth: outward_normal,
            tag: 0,
        }
    }
}
