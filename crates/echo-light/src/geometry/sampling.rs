//! Direction and surface sampling from uniform numbers.
//!
//! The functions take two uniform samples `u1, u2` in `[0, 1)`. Callers draw them from
//! [`echo_core::rng::Rng`] so that results stay deterministic (AGENTS.md §1.6).
//!
//! Pdf conventions:
//! - Uniform sphere directions: pdf per unit solid angle, `1 / (4 pi)`.
//! - Points on a sphere surface: pdf per unit area, `1 / (4 pi r^2)`.
//! - Cosine-weighted hemisphere: pdf per unit solid angle, `cos(theta) / pi`.

use core::f64::consts::PI;

use echo_core::math::Vec3;

use super::shape::Sphere;

/// Uniform direction on the unit sphere (Archimedes: uniform `z`, uniform azimuth).
///
/// Pdf per unit solid angle is [`UNIFORM_SPHERE_PDF`].
///
/// Terms: PH-08-001
pub fn uniform_sphere_direction(u1: f64, u2: f64) -> Vec3<f64> {
    let z = 1.0 - 2.0 * u1;
    let r = (1.0 - z * z).max(0.0).sqrt();
    let phi = 2.0 * PI * u2;
    Vec3::new(r * phi.cos(), r * phi.sin(), z)
}

/// Pdf of [`uniform_sphere_direction`] per unit solid angle, `1 / (4 pi)`.
///
/// Terms: PH-08-001
pub const UNIFORM_SPHERE_PDF: f64 = 1.0 / (4.0 * PI);

/// A point sampled on a sphere surface.
///
/// Terms: PH-08-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceSample {
    /// Point in metres.
    pub point: Vec3<f64>,
    /// Outward unit normal at `point`.
    pub normal: Vec3<f64>,
    /// Pdf per unit area (m^-2), `1 / (4 pi r^2)`.
    pub pdf_area: f64,
}

/// Uniform point on the surface of `sphere`, with its pdf per unit area.
///
/// Terms: PH-08-002
pub fn sample_sphere_surface(sphere: &Sphere, u1: f64, u2: f64) -> SurfaceSample {
    let normal = uniform_sphere_direction(u1, u2);
    let point = sphere.center + normal * sphere.radius;
    let area = 4.0 * PI * sphere.radius * sphere.radius;
    SurfaceSample {
        point,
        normal,
        pdf_area: 1.0 / area,
    }
}

/// A cosine-weighted direction around a normal.
///
/// Terms: PH-08-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CosineSample {
    /// Unit direction on the side of `normal`.
    pub dir: Vec3<f64>,
    /// Pdf per unit solid angle, `cos(theta) / pi`.
    pub pdf: f64,
}

/// Cosine-weighted direction on the hemisphere around the unit vector `normal`.
///
/// Local sample (Malley's method): the disc point `(sqrt(u1) cos, sqrt(u1) sin)` is lifted to
/// the hemisphere, then rotated into the frame of `normal` with the orthonormal basis of
/// Duff et al., "Building an Orthonormal Basis, Revisited", JCGT (2017).
///
/// Terms: PH-08-001
pub fn cosine_hemisphere(normal: Vec3<f64>, u1: f64, u2: f64) -> CosineSample {
    let r = u1.sqrt();
    let phi = 2.0 * PI * u2;
    let local_z = (1.0 - u1).max(0.0).sqrt();
    let (t, b) = orthonormal_basis(normal);
    let dir = t * (r * phi.cos()) + b * (r * phi.sin()) + normal * local_z;
    CosineSample {
        dir,
        pdf: local_z / PI,
    }
}

/// Pdf of [`cosine_hemisphere`] for a direction at angle `theta` from the normal.
///
/// Terms: PH-08-001
pub fn cosine_hemisphere_pdf(cos_theta: f64) -> f64 {
    cos_theta.max(0.0) / PI
}

/// Two unit vectors that, with unit `n`, form a right-handed orthonormal basis.
fn orthonormal_basis(n: Vec3<f64>) -> (Vec3<f64>, Vec3<f64>) {
    let sign = 1.0_f64.copysign(n.z);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = Vec3::new(1.0 + sign * n.x * n.x * a, sign * b, -sign * n.x);
    let bt = Vec3::new(b, sign + n.y * n.y * a, -n.y);
    (t, bt)
}
