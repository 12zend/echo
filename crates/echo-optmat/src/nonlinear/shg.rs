//! Second harmonic generation by the coupled-wave equations.
//!
//! In the slowly varying envelope approximation with amplitudes of the fundamental
//! `A1` and second harmonic `A2` (both in V/m),
//!
//! `dA1/dz = i kappa A1* A2 exp(-i dk z)`
//! `dA2/dz = i (kappa / 2) A1^2 exp(+i dk z)`
//!
//! with `dk = 2 k1 - k2`, conserving `|A1|^2 + 2 |A2|^2` (Manley-Rowe) and, for phase
//! matching, solved by `A1 = A0 sech(kappa A0 z / sqrt(2))`,
//! `A2 = i A0 / sqrt(2) tanh(...)` (Boyd, *Nonlinear Optics*, 3rd ed.; card PH-08-070).
//!
//! Terms: PH-08-070

use echo_core::math::complex::Complex64;
use echo_core::units::{Length, Velocity};

use super::{NonlinearError, positive};

/// One propagation step of the SHG coupled-wave solution.
///
/// Terms: PH-08-070
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShgStep {
    /// Propagation distance (m).
    pub z: f64,
    /// Fundamental field amplitude (V/m, complex envelope).
    pub a1: Complex64,
    /// Second harmonic field amplitude (V/m, complex envelope).
    pub a2: Complex64,
    /// Energy conversion fraction into the second harmonic, `2 |A2|^2 / (|A1|^2 + 2 |A2|^2)`.
    pub conversion: f64,
}

/// Coupling coefficient `kappa = 2 pi d_eff / (n lambda)` in 1/V for a second-order
/// nonlinear coefficient `d_eff` (m/V), index `n` at the fundamental wavelength
/// `wavelength`.
///
/// Terms: PH-08-070
pub fn coupling(d_eff: f64, wavelength: Length, n_index: f64) -> Result<f64, NonlinearError> {
    let d = d_eff;
    if !d.is_finite() {
        return Err(super::invalid("d_eff must be finite"));
    }
    let lambda = positive(wavelength.value(), "wavelength")?;
    let n = positive(n_index, "refractive index")?;
    Ok(2.0 * std::f64::consts::PI * d / (n * lambda))
}

/// Integrates the coupled-wave equations with RK4 for `steps` steps over `[0, length]`.
///
/// Terms: PH-08-070
pub fn solve(
    a1_initial: Complex64,
    a2_initial: Complex64,
    kappa: f64,
    delta_k: f64,
    length: Length,
    steps: usize,
) -> Result<Vec<ShgStep>, NonlinearError> {
    let l = positive(length.value(), "length")?;
    if !kappa.is_finite() || !delta_k.is_finite() {
        return Err(super::invalid("kappa and delta_k must be finite"));
    }
    if steps == 0 {
        return Err(super::invalid("steps must be positive"));
    }
    let dz = l / steps as f64;
    let phase = |z: f64| Complex64::from_polar(1.0, delta_k * z);
    let deriv = |a1: Complex64, a2: Complex64, z: f64| -> (Complex64, Complex64) {
        let e = phase(z);
        let e_conj = e.conj();
        let unit_i = Complex64::imag(1.0);
        let d1 = unit_i * Complex64::real(kappa) * a1.conj() * a2 * e_conj;
        let d2 = unit_i * Complex64::real(0.5 * kappa) * a1 * a1 * e;
        (d1, d2)
    };
    let conversion = |a1: Complex64, a2: Complex64| -> f64 {
        let p1 = a1.norm_sqr();
        let p2 = 2.0 * a2.norm_sqr();
        let total = p1 + p2;
        if total > 0.0 { p2 / total } else { 0.0 }
    };
    let (mut a1, mut a2) = (a1_initial, a2_initial);
    let mut out = Vec::with_capacity(steps + 1);
    out.push(ShgStep {
        z: 0.0,
        a1,
        a2,
        conversion: conversion(a1, a2),
    });
    for k in 1..=steps {
        let z = (k - 1) as f64 * dz;
        let (d1a, d2a) = deriv(a1, a2, z);
        let (d1b, d2b) = deriv(
            a1 + Complex64::real(0.5 * dz) * d1a,
            a2 + Complex64::real(0.5 * dz) * d2a,
            z + 0.5 * dz,
        );
        let (d1c, d2c) = deriv(
            a1 + Complex64::real(0.5 * dz) * d1b,
            a2 + Complex64::real(0.5 * dz) * d2b,
            z + 0.5 * dz,
        );
        let (d1d, d2d) = deriv(
            a1 + Complex64::real(dz) * d1c,
            a2 + Complex64::real(dz) * d2c,
            z + dz,
        );
        let sixth = Complex64::real(dz / 6.0);
        a1 = a1 + sixth * (d1a + Complex64::real(2.0) * d1b + Complex64::real(2.0) * d1c + d1d);
        a2 = a2 + sixth * (d2a + Complex64::real(2.0) * d2b + Complex64::real(2.0) * d2c + d2d);
        out.push(ShgStep {
            z: k as f64 * dz,
            a1,
            a2,
            conversion: conversion(a1, a2),
        });
    }
    Ok(out)
}

/// Fundamental-wavelength coupling helper using the speed of light; the velocity
/// argument documents the SI convention (the result depends on `c` only through
/// `omega = 2 pi c / lambda`).
///
/// Terms: PH-08-070
pub fn coupling_with_speed(
    d_eff: f64,
    wavelength: Length,
    n_index: f64,
    c: Velocity,
) -> Result<f64, NonlinearError> {
    let speed = positive(c.value(), "speed of light")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    let omega = 2.0 * std::f64::consts::PI * speed / lambda;
    let n = positive(n_index, "refractive index")?;
    if !d_eff.is_finite() {
        return Err(super::invalid("d_eff must be finite"));
    }
    Ok(omega * d_eff / (n * speed))
}
