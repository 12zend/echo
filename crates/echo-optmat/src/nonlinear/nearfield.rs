//! Near-field optics: evanescent decay, dipole near field and finite tip
//! resolution of a scanning near-field probe.
//!
//! The evanescent wave has `k_x = n1 k0 sin(theta)` and decays with intensity
//! `exp(-2 z / d)` where `d = 1 / k_z` and
//! `k_z = sqrt(k_x^2 - n2^2 k0^2)` (Born & Wolf, *Principles of Optics*, sec. 1.5;
//! card PH-08-076). An aperture tip of radius `a` averages a surface harmonic
//! `cos(k_x x)` to the transfer factor `2 J1(k_x a) / (k_x a)`.
//!
//! Terms: PH-08-076

use std::f64::consts::PI;

use echo_core::units::Length;

use crate::wave_optics::bessel::j1;

use super::{NonlinearError, non_negative, out_of_range, positive};

/// Evanescent decay length `d = 1 / sqrt(k_x^2 - n2^2 k0^2)` (m) for lateral wave
/// number `kx` (rad/m), vacuum `wavelength` and medium index `n2`.
///
/// Returns `OutOfRange` when `kx <= n2 k0` (not evanescent).
///
/// Terms: PH-08-076
pub fn decay_length_from_kx(
    kx: f64,
    wavelength: Length,
    n_substrate: f64,
) -> Result<Length, NonlinearError> {
    let lambda = positive(wavelength.value(), "wavelength")?;
    let n2 = positive(n_substrate, "substrate index")?;
    if !kx.is_finite() {
        return Err(super::invalid("kx must be finite"));
    }
    let k0 = 2.0 * PI / lambda;
    let kz_sq = kx * kx - n2 * n2 * k0 * k0;
    if kz_sq <= 0.0 {
        return Err(out_of_range("wave is not evanescent: kx <= n2 k0"));
    }
    Ok(Length::new(1.0 / kz_sq.sqrt()))
}

/// Evanescent decay length for total internal reflection at incidence angle `theta`
/// (radians) from medium `n1` into medium `n2`.
///
/// Terms: PH-08-076
pub fn decay_length_tir(
    wavelength: Length,
    n1: f64,
    n2: f64,
    theta: f64,
) -> Result<Length, NonlinearError> {
    let lambda = positive(wavelength.value(), "wavelength")?;
    let i1 = positive(n1, "incident index")?;
    let i2 = positive(n2, "transmitted index")?;
    if !theta.is_finite() {
        return Err(super::invalid("angle must be finite"));
    }
    let k0 = 2.0 * PI / lambda;
    let kx = i1 * k0 * theta.sin();
    decay_length_from_kx(kx, Length::new(lambda), i2)
}

/// Evanescent field intensity at `depth` below the surface, `I(z) = I0 exp(-2 z / d)`.
///
/// Terms: PH-08-076
pub fn evanescent_intensity(
    surface_intensity: f64,
    depth: Length,
    decay: Length,
) -> Result<f64, NonlinearError> {
    let i0 = non_negative(surface_intensity, "surface intensity")?;
    let d = positive(decay.value(), "decay length")?;
    let z = positive(depth.value(), "depth")?;
    Ok(i0 * (-2.0 * z / d).exp())
}

/// Transfer factor `2 J1(k a) / (k a)` of a circular aperture tip of radius `a`
/// averaging a surface harmonic with wave number `k` (limit 1 as `k a -> 0`).
///
/// Terms: PH-08-076
pub fn tip_transfer(k: f64, radius: f64) -> Result<f64, NonlinearError> {
    if !(k.is_finite() && k >= 0.0) {
        return Err(super::invalid("wave number must be finite and >= 0"));
    }
    let a = non_negative(radius, "tip radius")?;
    let x = k * a;
    if x.abs() < 1e-9 {
        return Ok(1.0 - x * x / 8.0);
    }
    Ok(2.0 * j1(x) / x)
}

/// Measured contrast of a harmonic surface field of `period` (m) by a tip of
/// `tip_radius` (m) at height `height` (m) above a surface with decay length
/// `decay` (m):
/// `C = exp(-height / decay) * 2 J1(k_x tip_radius) / (k_x tip_radius)`.
///
/// Terms: PH-08-076
pub fn near_field_contrast(
    period: Length,
    tip_radius: Length,
    height: Length,
    decay: Length,
) -> Result<f64, NonlinearError> {
    let p = positive(period.value(), "period")?;
    let a = non_negative(tip_radius.value(), "tip radius")?;
    let h = non_negative(height.value(), "height")?;
    let d = positive(decay.value(), "decay length")?;
    let kx = 2.0 * PI / p;
    Ok((-h / d).exp() * tip_transfer(kx, a)?)
}
