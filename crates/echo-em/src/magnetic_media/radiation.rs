//! Classical electromagnetic radiation from accelerated charges.
//!
//! Larmor formula `P = q^2 a^2 / (6 pi eps0 c^3)`; Liénard form
//! `P = (q^2 gamma^6 / (6 pi eps0 c^3)) (a^2 - (v x a)^2 / c^2)`;
//! non-relativistic dipole far field `E = q a sin(theta) / (4 pi eps0 c^2 r)`
//! and angular pattern `dP/dOmega = 3 P sin^2(theta) / (8 pi)`.
//!
//! References: Jackson, *Classical Electrodynamics*, 3rd ed., §14 (unverified).
//!
//! Terms: PH-07-024

use echo_core::units::{Acceleration, ElectricCharge, Length, Power, Velocity};

use super::MagneticMediaError;
use crate::plasma::ElectricField;
use crate::plasma::constants::{EPSILON_0, SPEED_OF_LIGHT};

fn finite_positive(value: f64, what: &'static str) -> Result<f64, MagneticMediaError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MagneticMediaError::InvalidInput(what))
    }
}

/// Larmor radiated power `P = q^2 a^2 / (6 pi eps0 c^3)` (non-relativistic).
///
/// Terms: PH-07-024
pub fn larmor_power(
    charge: ElectricCharge,
    acceleration: Acceleration,
) -> Result<Power, MagneticMediaError> {
    let q = charge.value();
    let a = acceleration.value();
    if !q.is_finite() || !a.is_finite() {
        return Err(MagneticMediaError::InvalidInput("charge or acceleration"));
    }
    let denom = 6.0 * core::f64::consts::PI * EPSILON_0 * SPEED_OF_LIGHT.powi(3);
    Ok(Power::new(q * q * a * a / denom))
}

/// Relativistic Liénard radiated power with `a_perp` and `a_parallel` relative to `v`.
///
/// `P = q^2 gamma^6 / (6 pi eps0 c^3) [a_par^2 + a_perp^2 (1 - beta^2)]`.
///
/// Terms: PH-07-024
pub fn lienard_power(
    charge: ElectricCharge,
    speed: Velocity,
    accel_parallel: Acceleration,
    accel_perpendicular: Acceleration,
) -> Result<Power, MagneticMediaError> {
    let q = charge.value();
    let beta = speed.value() / SPEED_OF_LIGHT;
    if !q.is_finite() || !beta.is_finite() || beta.abs() >= 1.0 {
        return Err(MagneticMediaError::InvalidInput("charge or speed"));
    }
    let ap = accel_parallel.value();
    let at = accel_perpendicular.value();
    if !ap.is_finite() || !at.is_finite() {
        return Err(MagneticMediaError::InvalidInput("acceleration"));
    }
    let gamma2 = 1.0 / (1.0 - beta * beta);
    let denom = 6.0 * core::f64::consts::PI * EPSILON_0 * SPEED_OF_LIGHT.powi(3);
    let bracket = ap * ap + at * at * (1.0 - beta * beta);
    Ok(Power::new(q * q * gamma2.powi(3) * bracket / denom))
}

/// Magnitude of the non-relativistic dipole radiation electric field at angle `theta`.
///
/// `E = |q| |a| sin(theta) / (4 pi eps0 c^2 r)`, in V m^-1.
///
/// Terms: PH-07-024
pub fn radiation_electric_field(
    charge: ElectricCharge,
    acceleration: Acceleration,
    distance: Length,
    theta_rad: f64,
) -> Result<ElectricField, MagneticMediaError> {
    let q = charge.value().abs();
    let a = acceleration.value().abs();
    let r = finite_positive(distance.value(), "distance")?;
    if !q.is_finite() || !a.is_finite() || !theta_rad.is_finite() {
        return Err(MagneticMediaError::InvalidInput(
            "charge, acceleration or angle",
        ));
    }
    let denom = 4.0 * core::f64::consts::PI * EPSILON_0 * SPEED_OF_LIGHT * SPEED_OF_LIGHT * r;
    Ok(ElectricField::new(q * a * theta_rad.sin().abs() / denom))
}

/// Angular radiated power density `dP/dOmega = 3 P sin^2(theta) / (8 pi)`.
///
/// Returned as `Power` with the convention W sr^-1 (sr dimensionless).
///
/// Terms: PH-07-024
pub fn angular_power_density(
    charge: ElectricCharge,
    acceleration: Acceleration,
    theta_rad: f64,
) -> Result<Power, MagneticMediaError> {
    if !theta_rad.is_finite() {
        return Err(MagneticMediaError::InvalidInput("angle"));
    }
    let total = larmor_power(charge, acceleration)?.value();
    let s = theta_rad.sin();
    Ok(Power::new(
        total * 3.0 * s * s / (8.0 * core::f64::consts::PI),
    ))
}
