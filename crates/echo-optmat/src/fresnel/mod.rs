//! Fresnel equations for planar interfaces (complex refractive index).
//!
//! Sign convention: Born & Wolf, *Principles of Optics*, sec. 1.5.
//! - s-polarization (TE): `r_s = (n1 cos_i - n2 cos_t) / (n1 cos_i + n2 cos_t)`,
//!   `t_s = 2 n1 cos_i / (n1 cos_i + n2 cos_t)`.
//! - p-polarization (TM), with the field amplitude defined as in Born & Wolf:
//!   `r_p = (n2 cos_i - n1 cos_t) / (n2 cos_i + n1 cos_t)`,
//!   `t_p = 2 n1 cos_i / (n2 cos_i + n1 cos_t)`.
//!   At normal incidence `r_p = (n2 - n1)/(n2 + n1)`, so `r_s` and `r_p` have
//!   opposite signs there. Only the energy quantities are convention-free.
//! - Complex indices `n~ = n + i k`, with `k >= 0` for absorbing media. Time
//!   dependence `exp(-i omega t)`. The transmitted `cos_t` is chosen with the
//!   principal square root of `n2^2 - n1^2 sin^2 i`, so evanescent waves decay
//!   into medium 2 (imaginary `n2 cos_t`).
//! - Energy reflectance `R = |r|^2`. Energy transmittance is
//!   `T = Re(n2 cos_t) / Re(n1 cos_i) * |t|^2`, which is the exact flux ratio
//!   for lossless media. For absorbing medium 2 it is the real-part flux
//!   approximation; `A = 1 - R - T` then reports the absorbed fraction.
//! - Angles are in radians (`f64`). Refractive indices are dimensionless.
//!
//! Terms: PH-08-008, PH-08-009, PH-08-078, PH-08-079

/// Complex number type shared with the rest of echo (`echo_core::math::complex::Complex64`).
/// Kept under the name `Complex` so that the fresnel API is unchanged.
pub use echo_core::math::complex::Complex64 as Complex;

/// Complex refractive index `n~ = n + i k`. Dimensionless.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ComplexIor {
    /// Real part (phase index).
    pub n: f64,
    /// Extinction coefficient (`k >= 0` for absorbing media).
    pub k: f64,
}

impl ComplexIor {
    /// Builds `n + i k`.
    #[inline]
    pub fn new(n: f64, k: f64) -> Self {
        Self { n, k }
    }

    /// Lossless medium with real index `n`.
    #[inline]
    pub fn real(n: f64) -> Self {
        Self { n, k: 0.0 }
    }

    /// The index as a [`Complex`] number.
    #[inline]
    pub fn as_complex(self) -> Complex {
        Complex::new(self.n, self.k)
    }
}

/// Complex amplitude coefficients of an interface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Amplitudes {
    /// Amplitude reflection coefficient, s-polarization.
    pub r_s: Complex,
    /// Amplitude reflection coefficient, p-polarization.
    pub r_p: Complex,
    /// Amplitude transmission coefficient, s-polarization.
    pub t_s: Complex,
    /// Amplitude transmission coefficient, p-polarization.
    pub t_p: Complex,
}

/// Energy (power) reflectance and transmittance of an interface.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Energy {
    /// Reflectance, s-polarization.
    pub reflectance_s: f64,
    /// Reflectance, p-polarization.
    pub reflectance_p: f64,
    /// Transmittance, s-polarization.
    pub transmittance_s: f64,
    /// Transmittance, p-polarization.
    pub transmittance_p: f64,
}

impl Energy {
    /// Unpolarized reflectance `R = (R_s + R_p) / 2`.
    #[inline]
    pub fn reflectance(&self) -> f64 {
        0.5 * (self.reflectance_s + self.reflectance_p)
    }

    /// Unpolarized transmittance `T = (T_s + T_p) / 2`.
    #[inline]
    pub fn transmittance(&self) -> f64 {
        0.5 * (self.transmittance_s + self.transmittance_p)
    }
}

/// Internal intermediate values shared by the public functions.
struct Intermediate {
    /// `n2 cos_t` (complex). Its real part is the transmitted flux factor.
    n2_cos_t: Complex,
    /// `n1 cos_i` (complex).
    n1_cos_i: Complex,
    amplitudes: Amplitudes,
}

#[inline]
fn intermediate(n1: ComplexIor, n2: ComplexIor, theta_i: f64) -> Intermediate {
    let (sin_i_r, cos_i_r) = theta_i.sin_cos();
    intermediate_trig(n1, n2, cos_i_r, sin_i_r)
}

#[inline]
fn intermediate_trig(n1: ComplexIor, n2: ComplexIor, cos_i_r: f64, sin_i_r: f64) -> Intermediate {
    let ni1 = n1.as_complex();
    let ni2 = n2.as_complex();
    let cos_i = Complex::real(cos_i_r);
    let sin_i = Complex::real(sin_i_r);

    // Snell's law: n1 sin_i = n2 sin_t. Then n2 cos_t = sqrt(n2^2 - n1^2 sin_i^2).
    let n2_cos_t = (ni2 * ni2 - ni1 * ni1 * sin_i * sin_i).sqrt();
    let n1_cos_i = ni1 * cos_i;

    let r_s = (n1_cos_i - n2_cos_t) / (n1_cos_i + n2_cos_t);
    let t_s = (n1_cos_i * Complex::real(2.0)) / (n1_cos_i + n2_cos_t);

    // p: with n1 cos_t = n1 (n2 cos_t) / n2, multiply numerator and denominator of
    // the Born & Wolf form by n2. This avoids dividing by n2 when n2 is complex-valued
    // in a way that loses precision, and keeps the expression in terms of n2 cos_t.
    let n2_sq_cos_i = ni2 * ni2 * cos_i;
    let n1_n2_cos_t = ni1 * n2_cos_t;
    let r_p = (n2_sq_cos_i - n1_n2_cos_t) / (n2_sq_cos_i + n1_n2_cos_t);
    let t_p = (ni1 * cos_i * ni2 * Complex::real(2.0)) / (n2_sq_cos_i + n1_n2_cos_t);

    Intermediate {
        n2_cos_t,
        n1_cos_i,
        amplitudes: Amplitudes { r_s, r_p, t_s, t_p },
    }
}

/// Amplitude reflection and transmission coefficients at a planar interface.
///
/// `theta_i` is the angle of incidence in medium 1 (radians, `0 <= theta_i < pi/2`).
///
/// Terms: PH-08-008, PH-08-078
#[inline]
pub fn amplitudes(n1: ComplexIor, n2: ComplexIor, theta_i: f64) -> Amplitudes {
    intermediate(n1, n2, theta_i).amplitudes
}

/// Energy reflectance and transmittance at a planar interface.
///
/// Returns `R = |r|^2` and `T = Re(n2 cos_t) / Re(n1 cos_i) * |t|^2` for each polarization.
/// Under total internal reflection (lossless, `theta_i` above the critical angle)
/// `Re(n2 cos_t) = 0`, so `R = 1` and `T = 0`.
///
/// Terms: PH-08-008, PH-08-009, PH-08-078
#[inline]
pub fn energy(n1: ComplexIor, n2: ComplexIor, theta_i: f64) -> Energy {
    energy_from_intermediate(intermediate(n1, n2, theta_i))
}

/// Energy reflectance and transmittance given the incidence cosine directly (avoids `acos`).
///
/// Terms: PH-08-008, PH-08-009, PH-08-078
#[inline]
pub fn energy_cos(n1: ComplexIor, n2: ComplexIor, cos_i: f64) -> Energy {
    let c = cos_i.abs().min(1.0);
    let s = (1.0 - c * c).max(0.0).sqrt();
    energy_from_intermediate(intermediate_trig(n1, n2, c, s))
}

#[inline]
fn energy_from_intermediate(im: Intermediate) -> Energy {
    let a = im.amplitudes;
    let flux = if im.n1_cos_i.re > 0.0 {
        im.n2_cos_t.re / im.n1_cos_i.re
    } else {
        // Grazing incidence (theta_i = pi/2): no incident flux along the normal.
        0.0
    };
    Energy {
        reflectance_s: a.r_s.norm_sqr(),
        reflectance_p: a.r_p.norm_sqr(),
        transmittance_s: flux * a.t_s.norm_sqr(),
        transmittance_p: flux * a.t_p.norm_sqr(),
    }
}

/// Refraction: the complex cosine of the transmitted angle, `cos_t = sqrt(1 - (n1 sin_i / n2)^2)`,
/// with the branch of [`amplitudes`].
///
/// For a lossless transmitted medium with `n1 sin_i <= n2`, this is the real cosine
/// of the Snell angle. Otherwise it is complex (evanescent or total reflection).
///
/// Terms: PH-08-008
pub fn refracted_cos(n1: ComplexIor, n2: ComplexIor, theta_i: f64) -> Complex {
    intermediate(n1, n2, theta_i).n2_cos_t / n2.as_complex()
}

/// Brewster angle `atan(n2 / n1)` for a lossless interface (p-reflectance is zero there).
///
/// Terms: PH-08-079
pub fn brewster_angle(n1: f64, n2: f64) -> f64 {
    (n2 / n1).atan()
}

/// Critical angle `asin(n2 / n1)` for light going from medium 1 into a less dense medium 2.
/// Returns `None` when `n1 <= n2` (no total internal reflection).
///
/// Terms: PH-08-009
pub fn critical_angle(n1: f64, n2: f64) -> Option<f64> {
    if n1 > n2 {
        Some((n2 / n1).asin())
    } else {
        None
    }
}
