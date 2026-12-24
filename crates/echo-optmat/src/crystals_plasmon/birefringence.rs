//! Crystal birefringence: index ellipsoid, retardance and Jones propagator.
//!
//! For a uniaxial crystal the extraordinary index at angle `theta` to the optic
//! axis obeys `1/n^2(theta) = cos^2(theta)/n_o^2 + sin^2(theta)/n_e^2` and the
//! retardance of a plate of thickness `d` is `delta = 2 pi d (n_e - n_o) / lambda`
//! (Born & Wolf, *Principles of Optics*, 7th ed., crystal optics; card PH-08-034).
//!
//! Terms: PH-08-034

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::Length;

use super::{CrystalsError, invalid, non_negative, positive};

/// Phase retardance `delta = 2 pi d delta_n / lambda` (radians) of a birefringent
/// plate of thickness `thickness` and index difference `delta_n = n_e - n_o`.
///
/// `delta_n` is signed: negative for calcite, positive for quartz.
///
/// Terms: PH-08-034
pub fn retardance(
    delta_n: f64,
    thickness: Length,
    wavelength: Length,
) -> Result<f64, CrystalsError> {
    if !delta_n.is_finite() {
        return Err(invalid("delta_n must be finite"));
    }
    let d = non_negative(thickness.value(), "thickness")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    Ok(2.0 * PI * d * delta_n / lambda)
}

/// Extraordinary refractive index `n(theta)` from the index ellipsoid,
/// `1/n^2 = cos^2(theta)/n_o^2 + sin^2(theta)/n_e^2`.
///
/// `theta` is the angle (radians) between the wave normal and the optic axis.
///
/// Terms: PH-08-034
pub fn extraordinary_index(n_o: f64, n_e: f64, theta: f64) -> Result<f64, CrystalsError> {
    let no = positive(n_o, "ordinary index")?;
    let ne = positive(n_e, "extraordinary index")?;
    if !theta.is_finite() {
        return Err(invalid("theta must be finite"));
    }
    let inv_sq = (theta.cos() / no).powi(2) + (theta.sin() / ne).powi(2);
    Ok(1.0 / inv_sq.sqrt())
}

/// Jones matrix of a linear retarder with fast axis at angle `axis` (radians) from
/// the x axis, retardance `delta` (radians) and common phase `phase` (radians).
///
/// The matrix is `R(-axis) diag(exp(i(phase - delta/2)), exp(i(phase + delta/2))) R(axis)`.
///
/// Terms: PH-08-034
pub fn retarder_jones(
    delta: f64,
    axis: f64,
    phase: f64,
) -> Result<[[Complex64; 2]; 2], CrystalsError> {
    if !(delta.is_finite() && axis.is_finite() && phase.is_finite()) {
        return Err(invalid("retarder parameters must be finite"));
    }
    let c = axis.cos();
    let s = axis.sin();
    let e_fast = Complex64::from_polar(1.0, phase - 0.5 * delta);
    let e_slow = Complex64::from_polar(1.0, phase + 0.5 * delta);
    let real = |v: f64| Complex64::new(v, 0.0);
    let r = [[real(c), real(-s)], [real(s), real(c)]];
    let ri = [[real(c), real(s)], [real(-s), real(c)]];
    let d = [[e_fast, Complex64::ZERO], [Complex64::ZERO, e_slow]];
    Ok(multiply(&multiply(&r, &d), &ri))
}

fn multiply(a: &[[Complex64; 2]; 2], b: &[[Complex64; 2]; 2]) -> [[Complex64; 2]; 2] {
    let mut out = [[Complex64::ZERO; 2]; 2];
    for i in 0..2 {
        for j in 0..2 {
            out[i][j] = a[i][0] * b[0][j] + a[i][1] * b[1][j];
        }
    }
    out
}

/// Applies a Jones matrix to a two-component field vector.
///
/// Terms: PH-08-034
pub fn apply_jones(jones: &[[Complex64; 2]; 2], field: [Complex64; 2]) -> [Complex64; 2] {
    [
        jones[0][0] * field[0] + jones[0][1] * field[1],
        jones[1][0] * field[0] + jones[1][1] * field[1],
    ]
}

/// Transmitted intensity between crossed polarizers for a retarder of retardance
/// `delta` with its fast axis at `axis` to the input polarization direction.
///
/// `I / I0 = sin^2(2 axis) sin^2(delta / 2)` (unit input amplitude along x, analyzer
/// along y).
///
/// Terms: PH-08-034, PH-08-099
pub fn crossed_transmission(delta: f64, axis: f64) -> f64 {
    let s2 = (2.0 * axis).sin();
    let sd = (0.5 * delta).sin();
    s2 * s2 * sd * sd
}

/// Magnitude of linear birefringence `delta_n` needed for a waveplate of retardance
/// `delta` at `wavelength`: `delta_n = delta lambda / (2 pi thickness)`.
///
/// Terms: PH-08-034
pub fn delta_n_for_retardance(
    delta: f64,
    thickness: Length,
    wavelength: Length,
) -> Result<f64, CrystalsError> {
    if !delta.is_finite() {
        return Err(invalid("delta must be finite"));
    }
    let d = positive(thickness.value(), "thickness")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    Ok(delta * lambda / (2.0 * PI * d))
}

/// Absorption term for a complex index; helper validation not used directly.
///
/// Terms: PH-08-034
pub fn index_difference(n_e: f64, n_o: f64) -> Result<f64, CrystalsError> {
    let no = positive(n_o, "ordinary index")?;
    let ne = non_negative(n_e, "extraordinary index")?;
    Ok(ne - no)
}
