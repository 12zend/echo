//! Analytic shapes: sphere, infinite plane, triangle.
//!
//! All intersection routines accept hits with `t` in the closed interval `[t_min, t_max]`
//! of the ray and return the nearest admissible one. Surfaces are two-sided: a ray can hit
//! from either side and `Hit::front_face` tells which side.

use echo_core::math::Vec3;

use super::curved::{Annulus, Cylinder, Torus};
use super::ray::{Hit, Ray};

/// Sphere in metres.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sphere {
    /// Centre in metres.
    pub center: Vec3<f64>,
    /// Radius in metres (`> 0`).
    pub radius: f64,
}

impl Sphere {
    /// Creates a sphere.
    ///
    /// Terms: PH-08-002
    pub fn new(center: Vec3<f64>, radius: f64) -> Self {
        Self { center, radius }
    }

    /// Nearest hit in `[ray.t_min, ray.t_max]`, or `None`.
    ///
    /// A tangent ray (zero discriminant) yields a single hit. A ray starting inside the
    /// sphere hits the far side with `front_face == false`.
    ///
    /// The discriminant is built from the perpendicular miss distance `|oc - (oc·d) d|`
    /// instead of `(oc·d)^2 - (|oc|^2 - r^2)`. The latter cancels catastrophically when the
    /// centre is far from the origin (e.g. 1 AU away with a 1 m radius). The absolute error of
    /// the roots is about `eps * |oc|`.
    ///
    /// Terms: PH-08-002
    #[inline]
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let oc = ray.origin - self.center;
        // `ray.dir` is unit: `b` is minus the signed distance to the closest approach.
        let b = oc.dot(ray.dir);
        let perp = oc - ray.dir * b;
        let h2 = self.radius * self.radius - perp.norm_sq();
        if h2 < 0.0 {
            return None;
        }
        let h = h2.sqrt();
        let t1 = -b - h;
        let t = if t1 >= ray.t_min && t1 <= ray.t_max {
            t1
        } else {
            let t2 = -b + h;
            if t2 >= ray.t_min && t2 <= ray.t_max {
                t2
            } else {
                return None;
            }
        };
        let point = ray.at(t);
        let outward = (point - self.center) * (1.0 / self.radius);
        Some(Hit::new(t, point, outward, ray.dir))
    }
}

/// Infinite plane through `point` with unit normal `normal`.
///
/// The normal is the outward side: rays arriving against it are front-face hits.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Plane {
    /// A point on the plane, in metres.
    pub point: Vec3<f64>,
    /// Unit normal (dimensionless).
    pub normal: Vec3<f64>,
}

impl Plane {
    /// Creates a plane. `normal` is normalized.
    ///
    /// Terms: PH-08-002
    pub fn new(point: Vec3<f64>, normal: Vec3<f64>) -> Self {
        Self {
            point,
            normal: normal.normalized(),
        }
    }

    /// Nearest hit in `[ray.t_min, ray.t_max]`, or `None` (also when parallel).
    ///
    /// Terms: PH-08-002
    #[inline]
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let denom = ray.dir.dot(self.normal);
        if denom == 0.0 {
            return None;
        }
        let t = (self.point - ray.origin).dot(self.normal) / denom;
        if t < ray.t_min || t > ray.t_max {
            return None;
        }
        let point = ray.at(t);
        Some(Hit::new(t, point, self.normal, ray.dir))
    }
}

/// Triangle with counter-clockwise vertices seen from the normal side.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    /// Vertices in metres.
    pub v: [Vec3<f64>; 3],
}

impl Triangle {
    /// Creates a triangle from its three vertices in metres.
    ///
    /// Terms: PH-08-002
    pub fn new(v0: Vec3<f64>, v1: Vec3<f64>, v2: Vec3<f64>) -> Self {
        Self { v: [v0, v1, v2] }
    }

    /// Nearest hit in `[ray.t_min, ray.t_max]`, or `None`.
    ///
    /// Möller–Trumbore intersection (Möller & Trumbore, J. Graphics Tools 2(1), 1997).
    /// Degenerate triangles (zero determinant) are never hit.
    ///
    /// Terms: PH-08-002
    #[inline]
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        let [v0, v1, v2] = self.v;
        let e1 = v1 - v0;
        let e2 = v2 - v0;
        let p = ray.dir.cross(e2);
        let det = e1.dot(p);
        if det == 0.0 {
            return None;
        }
        let inv_det = 1.0 / det;
        let s = ray.origin - v0;
        let u = s.dot(p) * inv_det;
        if !(0.0..=1.0).contains(&u) {
            return None;
        }
        let q = s.cross(e1);
        let v = ray.dir.dot(q) * inv_det;
        if v < 0.0 || u + v > 1.0 {
            return None;
        }
        let t = e2.dot(q) * inv_det;
        if t < ray.t_min || t > ray.t_max {
            return None;
        }
        let point = ray.at(t);
        let outward = e1.cross(e2).normalized();
        Some(Hit::new(t, point, outward, ray.dir))
    }
}

/// A shape that can be placed in a [`super::Scene`].
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Shape {
    /// A sphere.
    Sphere(Sphere),
    /// An infinite plane.
    Plane(Plane),
    /// A triangle.
    Triangle(Triangle),
    /// The lateral side of a finite cylinder (CPU only).
    Cylinder(Cylinder),
    /// A flat annulus, or a disc when the inner radius is zero (CPU only).
    Annulus(Annulus),
    /// A torus segment cut by meridian angles (CPU only).
    Torus(Torus),
}

impl Shape {
    /// Nearest hit of this shape in the ray interval, or `None`.
    ///
    /// Terms: PH-08-002
    #[inline]
    pub fn intersect(&self, ray: &Ray) -> Option<Hit> {
        match self {
            Shape::Sphere(s) => s.intersect(ray),
            Shape::Plane(p) => p.intersect(ray),
            Shape::Triangle(t) => t.intersect(ray),
            Shape::Cylinder(c) => c.intersect(ray),
            Shape::Annulus(a) => a.intersect(ray),
            Shape::Torus(t) => t.intersect(ray),
        }
    }
}
