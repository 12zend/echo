//! Inviscid Burgers equation in retarded time and the Fubini series (PH-17-020).
//!
//! For a plane sinusoidal source the lossless Burgers equation has the exact
//! pre-shock implicit solution `u = u0 sin(ωτ + σ u/u0)` with
//! `σ = x · β ω p0 / (ρ c³) = x / x_s`. Its Fourier harmonics are the Fubini
//! series `u/u0 = 2 Σ_{n≥1} J_n(nσ)/(nσ) sin(nωτ)` (Fubini 1935; Hamilton &
//! Blackstock 1998 — citation not opened here, unverified).
//!
//! Terms: PH-17-020

use std::f64::consts::PI;

use echo_core::units::{Density, Frequency, Length, Pressure, Velocity};

use super::NonlinearError;

/// Acoustic Mach number `M = p_peak / (ρ c²)`.
///
/// Terms: PH-17-020
pub fn acoustic_mach_number(
    p_peak: Pressure,
    rho: Density,
    c: Velocity,
) -> Result<f64, NonlinearError> {
    let denom = rho.value() * c.value() * c.value();
    if !(denom.is_finite() && denom > 0.0) || !p_peak.value().is_finite() {
        return Err(NonlinearError::OutOfRange(
            "density and sound speed must be positive",
        ));
    }
    Ok(p_peak.value() / denom)
}

/// Plane-wave shock formation distance `x_s = ρ c³ / (β ω p_peak)`.
///
/// `p_peak` is the peak pressure amplitude, not the rms value.
/// Terms: PH-17-020
pub fn shock_formation_distance(
    p_peak: Pressure,
    rho: Density,
    c: Velocity,
    beta: f64,
    frequency: Frequency,
) -> Result<Length, NonlinearError> {
    let omega = 2.0 * PI * frequency.value();
    let denom = beta * omega * p_peak.value();
    if !(rho.value() > 0.0 && c.value() > 0.0)
        || !(beta > 0.0 && p_peak.value() > 0.0 && frequency.value() > 0.0)
        || !denom.is_finite()
    {
        return Err(NonlinearError::OutOfRange(
            "rho, c, beta, p_peak and frequency must be positive",
        ));
    }
    Ok(Length::new(rho.value() * c.value().powi(3) / denom))
}

/// Integer-order Bessel function of the first kind `J_n(x)` by its power series.
///
/// Terms: PH-17-020
pub fn bessel_j(n: usize, x: f64) -> Result<f64, NonlinearError> {
    if n > 64 || !x.is_finite() || x.abs() > 80.0 {
        return Err(NonlinearError::OutOfRange(
            "Bessel order <= 64 and |x| <= 80",
        ));
    }
    if x == 0.0 {
        return Ok(if n == 0 { 1.0 } else { 0.0 });
    }
    let half = 0.5 * x;
    let mut term = 1.0;
    for k in 1..=n {
        term *= half / k as f64;
    }
    let mut sum = term;
    let y = half * half;
    for k in 1..=400 {
        term *= -y / ((k as f64) * (k + n) as f64);
        sum += term;
        if term.abs() <= 1e-16 * sum.abs().max(1e-300) {
            break;
        }
    }
    Ok(sum)
}

/// Fubini harmonic amplitude ratio `p_n / p_1` for `σ < 1`.
///
/// `p_n / p_1 = J_n(n σ) / (n J_1(σ))`. Terms: PH-17-020
pub fn fubini_harmonic_ratio(n: usize, sigma: f64) -> Result<f64, NonlinearError> {
    if n == 0 {
        return Err(NonlinearError::OutOfRange("harmonic index must be >= 1"));
    }
    if !(sigma.is_finite() && (0.0..1.0).contains(&sigma)) {
        return Err(NonlinearError::OutOfRange(
            "Fubini series requires 0 <= sigma < 1",
        ));
    }
    let den = f64::from(n as u32) * bessel_j(1, sigma)?;
    if den.abs() < 1e-300 {
        return Err(NonlinearError::OutOfRange("fundamental vanishes"));
    }
    Ok(bessel_j(n, f64::from(n as u32) * sigma)? / den)
}

/// Fubini waveform `p/p_peak` at retarded phase `theta = ωτ` for `0 <= σ < 1`.
///
/// Sums harmonics `n = 1..=harmonics`. Terms: PH-17-020
pub fn fubini_waveform(sigma: f64, theta: f64, harmonics: usize) -> Result<f64, NonlinearError> {
    if !(sigma.is_finite() && (0.0..1.0).contains(&sigma)) || harmonics == 0 {
        return Err(NonlinearError::OutOfRange(
            "0 <= sigma < 1 and at least one harmonic",
        ));
    }
    let mut sum = 0.0;
    for n in 1..=harmonics {
        let nf = f64::from(n as u32);
        let ns = nf * sigma;
        let coeff = if ns.abs() < 1e-14 {
            if n == 1 { 0.5 } else { 0.0 }
        } else {
            bessel_j(n, ns)? / ns
        };
        sum += coeff * (nf * theta).sin();
    }
    Ok(2.0 * sum)
}

/// Exact implicit lossless-Burgers waveform `y = sin(θ + σ y)` for `0 <= σ < 1`.
///
/// The solution is single-valued before shock formation (`σ < 1`). This is a
/// different representation from the Fubini Bessel series.
/// Terms: PH-17-020
pub fn implicit_waveform(sigma: f64, theta: f64) -> Result<f64, NonlinearError> {
    if !(sigma.is_finite() && (0.0..1.0).contains(&sigma)) {
        return Err(NonlinearError::OutOfRange(
            "implicit Burgers solution requires 0 <= sigma < 1",
        ));
    }
    // Bracket y in [-1, 1]; f(y) = y - sin(theta + sigma y) is monotone because
    // |sigma cos(theta + sigma y)| < 1.
    let mut lo = -1.0_f64;
    let mut hi = 1.0_f64;
    let f = |y: f64| y - (theta + sigma * y).sin();
    let flo = f(lo);
    if flo > 0.0 {
        return Ok(lo);
    }
    if f(hi) < 0.0 {
        return Ok(hi);
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}
