//! Reference frames for Stokes vectors in a spherical atmosphere, and vertex Mueller matrices.
//!
//! Conventions (ADR-0005 §1 applies):
//! - A beam with propagation unit vector `p` carries a frame `(e1, e2)` with `e1 ⊥ p`,
//!   `e2 = p × e1`. `S1 = |E1|² − |E2|²`, `S2 = 2 Re(E1 E2*)`, `S3 = 2 Im(E1 E2*)`.
//! - The Q reference (`e1`) of a scattering vertex is the **scattering plane**: the plane through
//!   the incident and the scattered propagation directions. Both the incident and the scattered
//!   beam use this plane for their `e1`. The phase matrix of `echo_optmat::molecular::phase`
//!   is written in exactly this pair of frames (canonical: incident `e1 = x̂`, scattered
//!   `e1 = θ̂`). Its sign conventions for `S1` and `S2` are unchanged by a sign flip of `e1`
//!   (which also flips `e2`), so the choice of the sign of `e1` does not matter.
//! - The emergent (observer) beam uses the **meridian** plane as Q reference: `e1` is the
//!   component of the local vertical perpendicular to `p`. This is the reference of the
//!   Hovenier & van der Mee (1983) / Chandrasekhar (1950) Stokes definitions that the
//!   Natraj & Hovenier (2011) tables use (see `data/validation/rayleigh_tables/README.md`).
//!
//! Frame change between two frames of the same beam is a rotation by `χ` about `p`,
//! `e1' = cos χ e1 + sin χ e2`. In Stokes components this is
//! `S1' = cos 2χ S1 + sin 2χ S2`, `S2' = −sin 2χ S1 + cos 2χ S2`, `S0, S3` unchanged.
//!
//! Terms: PH-08-106, PH-08-013

use echo_optmat::molecular::phase::{Matrix4, phase_matrix};

/// Unit-free 3-vector (Cartesian components).
pub type Vec3f = [f64; 3];

/// `a · b`.
#[inline]
pub fn dot(a: Vec3f, b: Vec3f) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `a × b`.
#[inline]
pub fn cross(a: Vec3f, b: Vec3f) -> Vec3f {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Unit vector along `a` (panics on a zero vector).
#[inline]
pub fn unit(a: Vec3f) -> Vec3f {
    let n = dot(a, a).sqrt();
    assert!(n > 0.0, "cannot normalize a zero vector");
    [a[0] / n, a[1] / n, a[2] / n]
}

/// Some unit vector perpendicular to the unit vector `p` (deterministic choice).
#[inline]
pub fn any_perpendicular(p: Vec3f) -> Vec3f {
    let helper = if p[0].abs() < 0.9 {
        [1.0, 0.0, 0.0]
    } else {
        [0.0, 1.0, 0.0]
    };
    unit(cross(p, helper))
}

/// Unit vector in the plane of `a` and `b`, perpendicular to `b`: `(a − (a·b) b)` normalized.
///
/// Used as the Q reference of a beam with propagation `b` whose scattering partner is `a`.
/// The sign is arbitrary (see the module docs). Falls back to an arbitrary perpendicular when
/// `a ∥ b`, where the scattering angle is 0 or π and the Mueller matrix does not depend on it.
#[inline]
pub fn in_plane_reference(a: Vec3f, b: Vec3f) -> Vec3f {
    let c = dot(a, b);
    let v = [a[0] - c * b[0], a[1] - c * b[1], a[2] - c * b[2]];
    if dot(v, v).sqrt() < 1e-12 {
        any_perpendicular(b)
    } else {
        unit(v)
    }
}

/// Mueller matrix (4×4, row-major, acting on `[S0, S1, S2, S3]`) that maps the Stokes vector in
/// frame `from` into frame `to`, for beams with propagation `p`. Both `from` and `to` must be
/// unit vectors perpendicular to `p`.
///
/// Terms: PH-08-106
#[inline]
pub fn frame_rotation(p: Vec3f, from: Vec3f, to: Vec3f) -> Matrix4 {
    let e2 = cross(p, from);
    let s = dot(to, e2);
    let c = dot(to, from);
    let denom = c * c + s * s;
    let (s2, c2) = if denom == 0.0 {
        (0.0, 1.0)
    } else {
        ((2.0 * s * c) / denom, (c * c - s * s) / denom)
    };
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, c2, s2, 0.0],
        [0.0, -s2, c2, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Scattering-vertex Mueller matrix in the scattering-plane frames.
///
/// `cos_theta = p_in · p_out` is the cosine of the scattering angle. `king` is the King factor
/// (`1` for isotropic molecules). The returned matrix maps the Stokes vector of the incident beam
/// in its scattering-plane frame to the scattered beam in its scattering-plane frame, and is
/// normalized so that `∫ P11 dΩ / 4π = 1`.
///
/// Terms: PH-08-013, PH-08-106
#[inline]
pub fn vertex_phase(cos_theta: f64, king: f64) -> Matrix4 {
    phase_matrix(cos_theta.clamp(-1.0, 1.0), king)
}

/// Matrix product `a · b` of two 4×4 matrices.
#[inline]
pub fn mat_mul(a: &Matrix4, b: &Matrix4) -> Matrix4 {
    let mut out = [[0.0; 4]; 4];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = (0..4).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

/// `m · v` for a 4×4 matrix and a Stokes vector.
#[inline]
pub fn mat_vec(m: &Matrix4, v: [f64; 4]) -> [f64; 4] {
    let mut out = [0.0; 4];
    for (i, o) in out.iter_mut().enumerate() {
        *o = (0..4).map(|k| m[i][k] * v[k]).sum();
    }
    out
}

/// Scaled copy of `m`.
#[inline]
pub fn mat_scale(m: &Matrix4, s: f64) -> Matrix4 {
    let mut out = *m;
    for row in out.iter_mut() {
        for v in row.iter_mut() {
            *v *= s;
        }
    }
    out
}

/// Identity matrix.
#[inline]
pub fn identity() -> Matrix4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]
}

/// Projector onto `S0` (the Mueller matrix of an unpolarized, depolarizing reflection
/// keeps only the intensity: output `= (S0, 0, 0, 0)`).
#[inline]
pub fn depolarizer() -> Matrix4 {
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0],
    ]
}
