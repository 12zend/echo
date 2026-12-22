//! Mie scattering by a homogeneous sphere (exact series), with absorption.
//!
//! Terms: PH-08-014
//!
//! # Conventions (ADR-0005 and Bohren & Huffman)
//!
//! - Time dependence `exp(-i omega t)`. The complex refractive index is `n + i k`
//!   with `k >= 0` for absorbing media. This is the same convention as
//!   [`crate::fresnel`] and ADR-0005 §1; the ADR's canonical form is used unchanged.
//! - Relative index `m = (n_p + i k_p) / n_medium`, size parameter `x = 2 pi n_medium a / lambda_0`.
//! - Mie coefficients `a_n`, `b_n` and amplitudes `S1`, `S2` follow
//!   C. F. Bohren and D. R. Huffman, *Absorption and Scattering of Light by Small
//!   Particles* (Wiley, 1983), sec. 4.3 (eqs. 4.56–4.57, 4.74–4.75, 4.61–4.62,
//!   4.63 for `g`). `S1` multiplies the component perpendicular to the scattering
//!   plane and `S2` the parallel one.
//! - Wiscombe (Appl. Opt. 19, 1505 (1980); MIEV0) uses `m = n - i k` with the
//!   opposite time dependence. Its amplitudes are the complex conjugates of this
//!   module's for the same physical particle:
//!   `S_here(n + i k) = conj(S_W(n - i k))`, `a_n` and `b_n` likewise. Published
//!   values quoted in the tests are converted with this rule and never mixed.
//! - Mueller matrix in the ADR-0005 Stokes basis: `e1 = k_i x s` (parallel to the
//!   plane of incidence), `e2 = -s` (perpendicular), `S3 = 2 Im(E1 E2*)`. With
//!   `E1' = S2 E1` and `E2' = S1 E2` (up to a common factor), the off-diagonal sign
//!   of the `S2`–`S3` block is fixed by ADR-0005's Jones-to-Mueller rule. See
//!   [`mueller_matrix`].
//!
//! # Scope
//!
//! Single sphere, exact series. The size distribution average is in
//! [`distribution`]. Non-spherical particles, and multiple scattering, are out of scope.

pub mod distribution;
mod special;

use echo_core::math::complex::Complex64 as Complex;
use echo_core::units::{Area, Length};

use crate::fresnel::ComplexIor;
use special::{log_derivative, psi_xi_real};

/// Errors from the Mie routines.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MieError {
    /// The size parameter must be finite and strictly positive.
    InvalidSizeParameter,
    /// The refractive index must be finite and have a non-negative imaginary part.
    InvalidIndex,
    /// The medium index must be finite and positive.
    InvalidMediumIndex,
    /// A size distribution parameter is out of range.
    InvalidDistribution,
}

/// Mie coefficients `a_n` (electric) and `b_n` (magnetic), `n = 1..=nmax`.
///
/// `a[k]` holds `a_{k+1}`.
#[derive(Debug, Clone, PartialEq)]
pub struct Coefficients {
    /// Electric multipole coefficients `a_1..a_nmax`.
    pub a: Vec<Complex>,
    /// Magnetic multipole coefficients `b_1..b_nmax`.
    pub b: Vec<Complex>,
}

impl Coefficients {
    /// Number of multipole orders kept.
    pub fn nmax(&self) -> usize {
        self.a.len()
    }
}

/// Efficiencies and asymmetry of a single sphere (dimensionless).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Efficiencies {
    /// Extinction efficiency `Q_ext = C_ext / (pi a^2)`.
    pub q_ext: f64,
    /// Scattering efficiency `Q_sca = C_sca / (pi a^2)`.
    pub q_sca: f64,
    /// Absorption efficiency `Q_abs = Q_ext - Q_sca`.
    pub q_abs: f64,
    /// Backscattering efficiency `Q_back = 4 pi |S(180 deg)|^2 / (k^2 pi a^2)`.
    pub q_back: f64,
    /// Asymmetry factor `g = <cos theta>` weighted by the scattered intensity.
    pub asymmetry: f64,
}

/// Size parameter `x = 2 pi n_medium a / lambda_0`.
///
/// Terms: PH-08-014
pub fn size_parameter(radius: Length, wavelength_vacuum: Length, n_medium: f64) -> f64 {
    2.0 * std::f64::consts::PI * n_medium * radius.value() / wavelength_vacuum.value()
}

/// Relative complex index `m = (n_p + i k_p) / n_medium`.
///
/// Terms: PH-08-014
pub fn relative_index(particle: ComplexIor, n_medium: f64) -> Result<Complex, MieError> {
    if !(n_medium.is_finite() && n_medium > 0.0) {
        return Err(MieError::InvalidMediumIndex);
    }
    let m = Complex::new(particle.n / n_medium, particle.k / n_medium);
    check_index(m)?;
    Ok(m)
}

fn check_size(x: f64) -> Result<(), MieError> {
    if x.is_finite() && x > 0.0 {
        Ok(())
    } else {
        Err(MieError::InvalidSizeParameter)
    }
}

fn check_index(m: Complex) -> Result<(), MieError> {
    if m.re.is_finite() && m.im.is_finite() && m.im >= 0.0 && m.re > 0.0 {
        Ok(())
    } else {
        Err(MieError::InvalidIndex)
    }
}

/// Number of multipole orders for size parameter `x` (`x + 4 x^(1/3) + 2`).
///
/// Terms: PH-08-014
fn nmax_for(x: f64) -> usize {
    (x + 4.0 * x.cbrt() + 2.0).ceil() as usize
}

/// Mie coefficients `a_n`, `b_n` for `n = 1..=nmax` (Bohren & Huffman eqs. 4.88–4.89,
/// written with the logarithmic derivative `D_n(mx)`).
///
/// Terms: PH-08-014
pub fn coefficients(x: f64, m: Complex) -> Result<Coefficients, MieError> {
    check_size(x)?;
    check_index(m)?;
    let nmax = nmax_for(x);
    let (psi, xi) = psi_xi_real(x, nmax);
    let d = log_derivative(m * Complex::real(x), nmax);
    let mut a = Vec::with_capacity(nmax);
    let mut b = Vec::with_capacity(nmax);
    for n in 1..=nmax {
        let nx = Complex::real(n as f64 / x);
        let psi_n = Complex::real(psi[n]);
        let psi_nm1 = Complex::real(psi[n - 1]);
        // a_n = [(D/m + n/x) psi_n - psi_{n-1}] / [(D/m + n/x) xi_n - xi_{n-1}]
        let ta = d[n] / m + nx;
        a.push((ta * psi_n - psi_nm1) / (ta * xi[n] - xi[n - 1]));
        // b_n = [(m D + n/x) psi_n - psi_{n-1}] / [(m D + n/x) xi_n - xi_{n-1}]
        let tb = m * d[n] + nx;
        b.push((tb * psi_n - psi_nm1) / (tb * xi[n] - xi[n - 1]));
    }
    Ok(Coefficients { a, b })
}

/// Efficiencies and asymmetry factor of one sphere.
///
/// Formulas (Bohren & Huffman eqs. 4.61, 4.62, 4.63 and the Q_back definition):
/// `Q_ext = (2/x^2) sum (2n+1) Re(a_n + b_n)`,
/// `Q_sca = (2/x^2) sum (2n+1) (|a_n|^2 + |b_n|^2)`,
/// `Q_back = |sum (2n+1)(-1)^n (a_n - b_n)|^2 / x^2`,
/// `g = 4/(x^2 Q_sca) [sum n(n+2)/(n+1) Re(a_n a_{n+1}* + b_n b_{n+1}*)
///      + sum (2n+1)/(n(n+1)) Re(a_n b_n*)]`.
///
/// Terms: PH-08-014
pub fn efficiencies(x: f64, m: Complex) -> Result<Efficiencies, MieError> {
    let c = coefficients(x, m)?;
    let x2 = x * x;
    let mut ext = 0.0;
    let mut sca = 0.0;
    let mut back = Complex::ZERO;
    for (k, (&a, &b)) in c.a.iter().zip(c.b.iter()).enumerate() {
        let n = (k + 1) as f64;
        let w = 2.0 * n + 1.0;
        ext += w * (a + b).re;
        sca += w * (a.norm_sqr() + b.norm_sqr());
        let sign = if (k + 1) % 2 == 0 { 1.0 } else { -1.0 };
        back = back + Complex::real(sign * w) * (a - b);
    }
    let q_ext = 2.0 * ext / x2;
    let q_sca = 2.0 * sca / x2;
    let q_back = back.norm_sqr() / x2;

    let nmax = c.nmax();
    let mut g_sum = 0.0;
    for n in 1..nmax {
        let nf = n as f64;
        g_sum += nf * (nf + 2.0) / (nf + 1.0)
            * (c.a[n - 1] * c.a[n].conj() + c.b[n - 1] * c.b[n].conj()).re;
    }
    for (k, (&a, &b)) in c.a.iter().zip(c.b.iter()).enumerate() {
        let nf = (k + 1) as f64;
        g_sum += (2.0 * nf + 1.0) / (nf * (nf + 1.0)) * (a * b.conj()).re;
    }
    let asymmetry = 4.0 * g_sum / (x2 * q_sca);

    Ok(Efficiencies {
        q_ext,
        q_sca,
        q_abs: q_ext - q_sca,
        q_back,
        asymmetry,
    })
}

/// Scattering amplitudes `(S1, S2)` at `mu = cos(theta)`.
///
/// `S1 = sum (2n+1)/(n(n+1)) (a_n pi_n + b_n tau_n)`,
/// `S2 = sum (2n+1)/(n(n+1)) (a_n tau_n + b_n pi_n)`, with
/// `pi_n = P_n^1 / sin theta` and `tau_n = dP_n^1/dtheta` (Bohren & Huffman eqs. 4.74–4.75).
///
/// Terms: PH-08-014
pub fn amplitudes(coefs: &Coefficients, mu: f64) -> (Complex, Complex) {
    let nmax = coefs.nmax();
    // pi[n] for n = 0..=nmax+1 (pi[0] = 0, pi[1] = 1) and tau[n] for n = 1..=nmax.
    let mut pi = vec![0.0_f64; nmax + 2];
    pi[1] = 1.0;
    for n in 2..=nmax {
        let nf = n as f64;
        pi[n] = (2.0 * nf - 1.0) / (nf - 1.0) * mu * pi[n - 1] - nf / (nf - 1.0) * pi[n - 2];
    }
    let mut s1 = Complex::ZERO;
    let mut s2 = Complex::ZERO;
    for n in 1..=nmax {
        let nf = n as f64;
        let tau = nf * mu * pi[n] - (nf + 1.0) * pi[n - 1];
        let w = (2.0 * nf + 1.0) / (nf * (nf + 1.0));
        let a = coefs.a[n - 1];
        let b = coefs.b[n - 1];
        s1 = s1 + Complex::real(w * pi[n]) * a + Complex::real(w * tau) * b;
        s2 = s2 + Complex::real(w * tau) * a + Complex::real(w * pi[n]) * b;
    }
    (s1, s2)
}

/// Mueller matrix (ADR-0005 Stokes basis) built from the amplitudes `S1`, `S2`.
///
/// With `E1' = S2 E1` and `E2' = S1 E2`, the Jones-to-Mueller rule of ADR-0005 §1 gives
/// `c = a b* = S2 S1*`, `S2' = Re(c) S2 - Im(c) S3`, `S3' = Im(c) S2 + Re(c) S3`.
/// The returned matrix is normalized so that `M11 = (|S1|^2 + |S2|^2)/2`.
///
/// Terms: PH-08-014
pub fn mueller_matrix(s1: Complex, s2: Complex) -> [[f64; 4]; 4] {
    let p = 0.5 * (s1.norm_sqr() + s2.norm_sqr());
    let q = 0.5 * (s2.norm_sqr() - s1.norm_sqr());
    let c = s2 * s1.conj();
    [
        [p, q, 0.0, 0.0],
        [q, p, 0.0, 0.0],
        [0.0, 0.0, c.re, -c.im],
        [0.0, 0.0, c.im, c.re],
    ]
}

/// Differential scattering cross section `dC_sca/dOmega = M11 / k^2`, with
/// `k = 2 pi n_medium / lambda_0`.
///
/// Terms: PH-08-014
pub fn differential_cross_section(m11: f64, wavelength_vacuum: Length, n_medium: f64) -> Area {
    let k_inv = wavelength_vacuum.value() / (2.0 * std::f64::consts::PI * n_medium);
    Area::new(m11 * k_inv * k_inv)
}
