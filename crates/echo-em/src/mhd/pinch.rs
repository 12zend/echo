//! Uniform-current Z-pinch field and pressure balance.
//!
//! For a uniform axial current density `J_z = I / (pi a^2)`:
//! `B_theta(r) = mu_0 I r / (2 pi a^2)` inside, `mu_0 I / (2 pi r)` outside.
//! Radial balance `dp/dr = -J_z B_theta` gives
//! `p(r) = p(a) + mu_0 I^2 (a^2 - r^2) / (4 pi^2 a^4)`.
//!
//! References: Chen, *Introduction to Plasma Physics and Controlled Fusion*
//! (edition unverified); standard Z-pinch equilibrium.
//!
//! Terms: PH-21-010

use echo_core::units::{ElectricCurrent, Length, Pressure};

use super::{CurrentDensity, MhdError};
use crate::plasma::MagneticFluxDensity;
use crate::plasma::constants::MU_0;

fn positive(value: f64, what: &'static str) -> Result<f64, MhdError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MhdError::InvalidInput(what))
    }
}

/// Azimuthal magnetic field `B_theta(r)` of a uniform-current cylinder.
///
/// `r = 0` returns zero; `r > radius` uses the exterior `1/r` form.
///
/// Terms: PH-21-010
pub fn pinch_magnetic_field(
    current: ElectricCurrent,
    radius: Length,
    r: Length,
) -> Result<MagneticFluxDensity, MhdError> {
    let i = current.value().abs();
    let a = positive(radius.value(), "pinch radius")?;
    let rv = r.value();
    if !(i.is_finite() && rv.is_finite() && rv >= 0.0) {
        return Err(MhdError::InvalidInput("current or radius"));
    }
    let value = if rv <= a {
        MU_0 * i * rv / (2.0 * core::f64::consts::PI * a * a)
    } else {
        MU_0 * i / (2.0 * core::f64::consts::PI * rv)
    };
    Ok(MagneticFluxDensity::new(value))
}

/// Uniform axial current density `J_z = I / (pi a^2)`.
///
/// Terms: PH-21-010
pub fn pinch_current_density(
    current: ElectricCurrent,
    radius: Length,
) -> Result<CurrentDensity, MhdError> {
    let i = current.value().abs();
    let a = positive(radius.value(), "pinch radius")?;
    if !i.is_finite() {
        return Err(MhdError::InvalidInput("current"));
    }
    Ok(CurrentDensity::new(i / (core::f64::consts::PI * a * a)))
}

/// Magnetic pressure `B^2 / (2 mu_0)`.
///
/// Terms: PH-21-010
pub fn magnetic_pressure(field: MagneticFluxDensity) -> Result<Pressure, MhdError> {
    let b = field.value();
    if !(b.is_finite() && b >= 0.0) {
        return Err(MhdError::InvalidInput("magnetic field"));
    }
    Ok(Pressure::new(b * b / (2.0 * MU_0)))
}

/// Radial gas-pressure profile inside the pinch, anchored at `p(a) = outer_pressure`.
///
/// Terms: PH-21-010
pub fn pinch_pressure_profile(
    current: ElectricCurrent,
    radius: Length,
    outer_pressure: Pressure,
    r: Length,
) -> Result<Pressure, MhdError> {
    let i = current.value().abs();
    let a = positive(radius.value(), "pinch radius")?;
    let p_edge = outer_pressure.value();
    let rv = r.value();
    if !(i.is_finite() && p_edge.is_finite() && rv.is_finite() && rv >= 0.0) {
        return Err(MhdError::InvalidInput("pressure, current or radius"));
    }
    if rv > a {
        return Err(MhdError::OutsideDomain(
            "pressure profile only defined for r <= a",
        ));
    }
    let delta = MU_0 * i * i * (a * a - rv * rv)
        / (4.0 * core::f64::consts::PI * core::f64::consts::PI * a.powi(4));
    Ok(Pressure::new(p_edge + delta))
}

/// Surface magnetic pressure `mu_0 I^2 / (8 pi^2 a^2)`.
///
/// Terms: PH-21-010
pub fn pinch_surface_magnetic_pressure(
    current: ElectricCurrent,
    radius: Length,
) -> Result<Pressure, MhdError> {
    let b = pinch_magnetic_field(current, radius, radius)?;
    magnetic_pressure(b)
}
