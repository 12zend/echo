//! Rayleigh–Taylor instability with magnetic tension.
//!
//! Without a field: `gamma^2 = A g k`, `A = (rho_upper - rho_lower)/(rho_upper + rho_lower)`.
//! With a uniform field `B` at angle `theta` to the wave vector `k`:
//! `gamma^2 = A g k - 2 (k B cos theta)^2 / (mu_0 (rho_upper + rho_lower))`.
//!
//! References: Chandrasekhar, *Hydrodynamic and Hydromagnetic Stability* (1961),
//! unverified edition.
//!
//! Terms: PH-21-011

use echo_core::units::{Acceleration, Density, InverseLength};

use super::MhdError;
use crate::plasma::MagneticFluxDensity;
use crate::plasma::constants::MU_0;

fn positive(value: f64, what: &'static str) -> Result<f64, MhdError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MhdError::InvalidInput(what))
    }
}

fn nonnegative(value: f64, what: &'static str) -> Result<f64, MhdError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(MhdError::InvalidInput(what))
    }
}

/// Atwood number `A = (rho_upper - rho_lower)/(rho_upper + rho_lower)`.
///
/// Terms: PH-21-011
pub fn atwood_number(upper: Density, lower: Density) -> Result<f64, MhdError> {
    let r2 = positive(upper.value(), "upper density")?;
    let r1 = positive(lower.value(), "lower density")?;
    Ok((r2 - r1) / (r2 + r1))
}

/// Field-free Rayleigh–Taylor growth rate squared `A g k` in s^-2.
///
/// Terms: PH-21-011
pub fn rayleigh_taylor_growth_squared(
    upper: Density,
    lower: Density,
    gravity: Acceleration,
    wavenumber: InverseLength,
) -> Result<f64, MhdError> {
    let a = atwood_number(upper, lower)?;
    let g = nonnegative(gravity.value(), "gravity")?;
    let k = nonnegative(wavenumber.value(), "wavenumber")?;
    Ok(a * g * k)
}

/// Rayleigh–Taylor growth rate squared with magnetic tension, in s^-2.
///
/// `angle_rad` is the angle between the wave vector and the magnetic field;
/// `tension_scale` multiplies the magnetic-tension term (default 1).
///
/// Terms: PH-21-011
pub fn rayleigh_taylor_magnetic_growth_squared(
    upper: Density,
    lower: Density,
    gravity: Acceleration,
    wavenumber: InverseLength,
    field: MagneticFluxDensity,
    angle_rad: f64,
    tension_scale: f64,
) -> Result<f64, MhdError> {
    let a = atwood_number(upper, lower)?;
    let g = nonnegative(gravity.value(), "gravity")?;
    let k = nonnegative(wavenumber.value(), "wavenumber")?;
    let b = nonnegative(field.value(), "magnetic field")?;
    let r2 = positive(upper.value(), "upper density")?;
    let r1 = positive(lower.value(), "lower density")?;
    let ts = nonnegative(tension_scale, "tension scale")?;
    if !angle_rad.is_finite() {
        return Err(MhdError::InvalidInput("angle"));
    }
    let kb = k * b * angle_rad.cos();
    Ok(a * g * k - ts * 2.0 * kb * kb / (MU_0 * (r1 + r2)))
}

/// Linear growth rate `gamma = sqrt(max(gamma^2, 0))` in s^-1 from `gamma^2`.
///
/// Returns 0 when the mode is stable (`gamma^2 <= 0`).
///
/// Terms: PH-21-011
pub fn growth_rate(growth_squared: f64) -> Result<f64, MhdError> {
    if !growth_squared.is_finite() {
        return Err(MhdError::InvalidInput("growth rate squared"));
    }
    Ok(if growth_squared > 0.0 {
        growth_squared.sqrt()
    } else {
        0.0
    })
}
