//! Vertex geometry for polarized transport (ADR-0005 §1, §3, §4).
//!
//! At a vertex with outgoing direction `wo` (towards the camera) and incoming direction `wi`
//! (towards the light), the plane of incidence is spanned by `wo` and `wi`. Its normal
//! `ŝ` is shared by the incident and exitant frames. Each frame takes `e₁ = k̂ × ŝ` as the S1
//! axis, where `k̂` is the direction of propagation of the light in that frame, so
//! `e₂ = k̂ × e₁ = −ŝ` in both. The vertex Jones matrix is then `diag(·, ·)` in these bases.
//!
//! Terms: PH-08-033, PH-08-079

use echo_core::math::Vec3;
use echo_optmat::fresnel::{ComplexIor, amplitudes};

use super::mueller::{Mueller, frame_rotation};
use super::stokes::Frame;

/// Unit normal `ŝ` of the plane of incidence spanned by `wo` and `wi`.
///
/// At normal incidence (`wi ∥ ±wo`) the plane is undefined, and any unit vector orthogonal to
/// `wo` is returned. The choice does not change the result, because both frames of a vertex
/// use the same `ŝ`.
///
/// Terms: PH-08-033
pub fn scattering_normal(wo: Vec3<f64>, wi: Vec3<f64>) -> Vec3<f64> {
    let c = wo.cross(wi);
    if c.norm() > 1e-12 {
        return c.normalized();
    }
    // Degenerate: pick the coordinate axis least parallel to `wo`.
    let (ax, ay, az) = (wo.x.abs(), wo.y.abs(), wo.z.abs());
    let axis = if ax <= ay && ax <= az {
        Vec3::new(1.0, 0.0, 0.0)
    } else if ay <= az {
        Vec3::new(0.0, 1.0, 0.0)
    } else {
        Vec3::new(0.0, 0.0, 1.0)
    };
    wo.cross(axis).normalized()
}

/// Frame of the light leaving the vertex towards the camera: propagation `wo`, S1 axis `wo × ŝ`.
///
/// Terms: PH-08-033
pub fn exitant_frame(wo: Vec3<f64>, wi: Vec3<f64>) -> Frame {
    let s = scattering_normal(wo, wi);
    Frame::new(wo, wo.cross(s))
}

/// Frame of the light arriving at the vertex from the direction `wi`: propagation `−wi`,
/// S1 axis `(−wi) × ŝ`.
///
/// Terms: PH-08-033
pub fn incident_frame(wo: Vec3<f64>, wi: Vec3<f64>) -> Frame {
    let s = scattering_normal(wo, wi);
    let k = -wi;
    Frame::new(k, k.cross(s))
}

/// Mueller matrix that re-expresses Stokes components from frame `from` in frame `to`.
///
/// Both frames must have the same propagation direction. `to`'s reference axis is `from`'s
/// rotated by `θ` about it, and the matrix is `frame_rotation(θ)`. The first column is `e₀`, so
/// unpolarized light is unchanged by it.
///
/// Terms: PH-08-033
#[inline]
pub fn frame_change(from: &Frame, to: &Frame) -> Mueller {
    let a = from.reference();
    let b = to.reference();
    let angle = a.cross(b).dot(from.propagation()).atan2(a.dot(b));
    frame_rotation(angle)
}

/// Divides a Jones diagonal Mueller matrix by its unpolarized response, so that the first
/// column starts with `1`. Zero when both amplitudes vanish.
///
/// Terms: PH-08-033
pub fn normalized_jones(a: (f64, f64), b: (f64, f64)) -> Mueller {
    let mut m = Mueller::jones_diagonal(a, b);
    let avg = 0.5 * (a.0 * a.0 + a.1 * a.1 + b.0 * b.0 + b.1 * b.1);
    if avg <= 0.0 {
        return Mueller::from_rows([[0.0; 4]; 4]);
    }
    for row in m.m.iter_mut() {
        for entry in row.iter_mut() {
            *entry /= avg;
        }
    }
    m
}

/// Unit-response Mueller shape of an interface vertex.
///
/// `n_incident` is the index on the side the light comes from, and `n_second` the index on the
/// other side of the interface, in the sense of `echo_optmat::fresnel::amplitudes`. For a
/// reflection `n_second` is the index on the far side from the incident light. For a
/// transmission it is the index on the side the light leaves to. `cos_i` is the cosine of the
/// incidence angle in the incident medium. For a rough interface this is measured from the
/// microfacet normal.
///
/// The result is `normalized_jones` of `(r_p, r_s)` or `(t_p, t_s)`. Its unpolarized response
/// is 1. The energy flux factor cancels in the normalization, and the scalar weight (for
/// example `η²` in transmission) is applied by the caller. The expected Mueller matrix of the
/// interface is therefore `weight × shape` with `weight` the scalar BSDF value.
///
/// Terms: PH-08-008, PH-08-033, PH-08-079
pub fn interface_shape(
    n_incident: ComplexIor,
    n_second: ComplexIor,
    cos_i: f64,
    transmitted: bool,
) -> Mueller {
    let theta = cos_i.clamp(0.0, 1.0).acos();
    let a = amplitudes(n_incident, n_second, theta);
    let (p, s) = if transmitted {
        (a.t_p, a.t_s)
    } else {
        (a.r_p, a.r_s)
    };
    normalized_jones((p.re, p.im), (s.re, s.im))
}
