//! Specular glint of a wind-roughened sea: a microfacet BRDF with a Gaussian slope density,
//! Fresnel reflection by complex-index water, and Smith's shadowing (height-correlated).
//!
//! Model (per direction pair, both directions in the upper hemisphere, `z` up):
//! - `h = normalize(wi + wo)`, `cos_d = wi·h`, `theta_d = acos(cos_d)`.
//! - Normal distribution `D(h) = p(zx, zy) / h_z⁴` with `zx = −h_x/h_z`, `zy = −h_y/h_z`
//!   (Heitz 2014, Eq. (68); the slope density of [`super::slopes::GaussianSlopes`]).
//! - Masking-shadowing `G = 1 / (1 + Λ(wi) + Λ(wo))` (height-correlated, Heitz 2014, Eq. (99)),
//!   with `Λ` from [`super::shadowing::smith_lambda`]. [`ShadowingMode::None`] sets `G = 1`.
//! - BRDF as a 4×4 Mueller matrix: `f = D G M_F / (4 cos_i cos_o)`, where `M_F` is the Mueller
//!   matrix of the Fresnel amplitudes `(r_p, r_s)` of the facet, written in the facet's own
//!   plane-of-incidence basis (ADR-0005 §1: `S2' = Re(c) S2 − Im(c) S3`, `c = r_p r_s*`).
//!
//! Basis: the Stokes vectors of the incident and reflected beams are taken in the plane of
//! incidence of the facet that reflects them (`e1 = p`), which is basis-dependent. Rotating
//! to the global frames of the source and the observer is left to the caller (open item).
//!
//! Terms: (none in coverage yet)

use echo_core::math::Vec3;

use super::shadowing::smith_lambda;
use super::slopes::{GaussianSlopes, SlopeVariance};
use crate::fresnel::{Complex, ComplexIor, amplitudes};

/// Whether the height-correlated masking-shadowing term is applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShadowingMode {
    /// `G = 1` (no masking or shadowing). Used for comparisons with direct facet sampling.
    None,
    /// Smith's function for Gaussian slopes (Heitz 2014, Eqs. (69), (80), (99)).
    Smith,
}

/// Real 4×4 Mueller matrix of a sea glint, acting on `[S0, S1, S2, S3]`.
///
/// Terms: (none in coverage yet)
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeaMueller {
    /// Row-major: `m[row][col]`.
    pub m: [[f64; 4]; 4],
}

/// Mueller matrix of a reflection with complex amplitudes `(a, b) = (r_p, r_s)`, in the
/// ADR-0005 convention (`exp(−iωt)`, `S3 = 2 Im(E1 E2*)`). Same form as
/// `echo_light::polarization::Mueller::jones_diagonal`, which cannot be used here because
/// `echo-light` depends on this crate.
fn jones_mueller(a: Complex, b: Complex) -> [[f64; 4]; 4] {
    let a2 = a.re * a.re + a.im * a.im;
    let b2 = b.re * b.re + b.im * b.im;
    // c = a · b*
    let c_re = a.re * b.re + a.im * b.im;
    let c_im = a.im * b.re - a.re * b.im;
    [
        [0.5 * (a2 + b2), 0.5 * (a2 - b2), 0.0, 0.0],
        [0.5 * (a2 - b2), 0.5 * (a2 + b2), 0.0, 0.0],
        [0.0, 0.0, c_re, -c_im],
        [0.0, 0.0, c_im, c_re],
    ]
}

/// Wind-roughened sea surface (air above, water below).
///
/// Terms: (none in coverage yet)
#[derive(Clone, Copy, Debug)]
pub struct SeaSurface {
    slopes: GaussianSlopes,
    water: ComplexIor,
    shadowing: ShadowingMode,
}

impl SeaSurface {
    /// Builds the surface from the slope variances, the water index (`n + ik`, at the working
    /// wavelength), and the shadowing mode.
    ///
    /// # Panics
    /// Panics if a slope variance is not positive.
    pub fn new(variance: SlopeVariance, water: ComplexIor, shadowing: ShadowingMode) -> Self {
        Self {
            slopes: GaussianSlopes::from_variance(variance),
            water,
            shadowing,
        }
    }

    /// The slope density of the surface.
    pub fn slopes(&self) -> &GaussianSlopes {
        &self.slopes
    }

    /// Normal distribution `D(h)` in solid angle: `p(zx, zy) / h_z⁴`. Zero below the horizon.
    pub fn normal_distribution(&self, h: Vec3<f64>) -> f64 {
        if h.z <= 0.0 {
            return 0.0;
        }
        let zx = -h.x / h.z;
        let zy = -h.y / h.z;
        let h2 = h.z * h.z;
        self.slopes.density(zx, zy) / (h2 * h2)
    }

    /// Mueller matrix of the glint for the incident direction `wi` (towards the source) and the
    /// outgoing direction `wo` (towards the observer). Both are unit vectors. Returns `None` if
    /// either lies at or below the horizon, or the facet is degenerate.
    ///
    /// Terms: (none in coverage yet)
    pub fn brdf_mueller(&self, wi: Vec3<f64>, wo: Vec3<f64>) -> Option<SeaMueller> {
        if wi.z <= 0.0 || wo.z <= 0.0 {
            return None;
        }
        let hv = wi + wo;
        if hv.norm() < 1e-12 {
            return None;
        }
        let h = hv.normalized();
        if h.z <= 0.0 {
            return None;
        }
        let cos_d = wi.dot(h).clamp(0.0, 1.0);
        if cos_d <= 0.0 {
            return None;
        }
        let amp = amplitudes(ComplexIor::real(1.0), self.water, cos_d.acos());
        let fm = jones_mueller(amp.r_p, amp.r_s);
        let scale = self.normal_distribution(h) * self.masking(wi, wo) / (4.0 * wi.z * wo.z);
        let mut m = fm;
        for row in m.iter_mut() {
            for v in row.iter_mut() {
                *v *= scale;
            }
        }
        Some(SeaMueller { m })
    }

    /// Scalar (unpolarised) BRDF in sr⁻¹: the `S0 → S0` element of the Mueller matrix.
    ///
    /// Terms: (none in coverage yet)
    pub fn brdf(&self, wi: Vec3<f64>, wo: Vec3<f64>) -> Option<f64> {
        self.brdf_mueller(wi, wo).map(|m| m.m[0][0])
    }

    /// `G = 1 / (1 + Λ_i + Λ_o)`, or 1 without shadowing.
    fn masking(&self, wi: Vec3<f64>, wo: Vec3<f64>) -> f64 {
        match self.shadowing {
            ShadowingMode::None => 1.0,
            ShadowingMode::Smith => 1.0 / (1.0 + self.lambda(wi) + self.lambda(wo)),
        }
    }

    /// Smith's Λ for one direction, using the slope variance along its azimuth.
    fn lambda(&self, w: Vec3<f64>) -> f64 {
        let sin = (w.x * w.x + w.y * w.y).sqrt();
        if sin == 0.0 {
            return 0.0;
        }
        let cot = w.z / sin;
        let phi = w.y.atan2(w.x);
        smith_lambda(cot, self.slopes.variance_towards(phi).sqrt())
    }
}
