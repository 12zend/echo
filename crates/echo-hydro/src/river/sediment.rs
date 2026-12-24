//! Bed sediment: the Shields number, the Meyer-Peter & Müller bedload relation, and the
//! Exner equation solved by a conservative upwind update on given face fluxes.
//!
//! Exner (1925): `(1 - p) dz_b/dt + dq_s/dx = 0`, with bed height `z_b` (m), porosity
//! `p` (dimensionless) and unit-width bedload discharge `q_s` (m^2 s^-1). Positive flux
//! is downstream. Where the flux increases downstream, the bed lowers (erosion).
//!
//! Meyer-Peter & Müller (1948) bedload: `q* = 8 (theta - theta_c)^(3/2)` for
//! `theta > theta_c`, with `theta_c = 0.047` and `q* = q_s / sqrt((s - 1) g D^3)`,
//! `s = rho_s / rho`. The coefficient 8 and the value 0.047 are from the 1948 paper,
//! which has not been checked here (unverified).
//!
//! Terms: PH-10-019

use echo_core::units::{Acceleration, Density, Length, Pressure, Time};

use super::RiverError;
use crate::shallow_water::UnitDischarge;

/// Shields number `theta = tau / ((rho_s - rho) g D)`, dimensionless.
///
/// Terms: PH-10-019
pub fn shields_number(
    shear: Pressure<f64>,
    grain_density: Density<f64>,
    fluid_density: Density<f64>,
    gravity: Acceleration<f64>,
    grain_diameter: Length<f64>,
) -> Result<f64, RiverError> {
    let vals = [
        shear.value(),
        grain_density.value(),
        fluid_density.value(),
        gravity.value(),
        grain_diameter.value(),
    ];
    let [tau, rho_s, rho, g, d] = vals;
    if !vals.iter().all(|v| v.is_finite())
        || tau < 0.0
        || rho_s <= rho
        || rho <= 0.0
        || g <= 0.0
        || d <= 0.0
    {
        return Err(RiverError::OutOfRange);
    }
    Ok(tau / ((rho_s - rho) * g * d))
}

/// Meyer-Peter & Müller dimensionless bedload `q* = 8 (theta - theta_c)^(3/2)`, zero
/// below the threshold.
///
/// Terms: PH-10-019
pub fn meyer_peter_muller(theta: f64, theta_c: f64) -> Result<f64, RiverError> {
    if !theta.is_finite() || !theta_c.is_finite() || theta < 0.0 || theta_c < 0.0 {
        return Err(RiverError::OutOfRange);
    }
    if theta <= theta_c {
        return Ok(0.0);
    }
    Ok(8.0 * (theta - theta_c).powf(1.5))
}

/// One explicit Exner step on a one-dimensional bed.
///
/// `flux` has one entry per face: `bed.len() + 1` faces, face `0` the upstream boundary
/// and face `bed.len()` the downstream boundary. Each cell changes by
/// `-dt / ((1 - p) dx) (q_{i+1/2} - q_{i-1/2})`, so the total sediment volume changes
/// only by the boundary fluxes.
///
/// Terms: PH-10-019
pub fn exner_step(
    bed: &mut [Length<f64>],
    flux: &[UnitDischarge<f64>],
    dx: Length<f64>,
    dt: Time<f64>,
    porosity: f64,
) -> Result<(), RiverError> {
    let n = bed.len();
    let (dx, dt) = (dx.value(), dt.value());
    if n == 0
        || flux.len() != n + 1
        || !(dx > 0.0 && dx.is_finite())
        || !(dt >= 0.0 && dt.is_finite())
        || !(0.0..1.0).contains(&porosity)
    {
        return Err(RiverError::InvalidGrid);
    }
    let factor = dt / ((1.0 - porosity) * dx);
    for (i, z) in bed.iter_mut().enumerate() {
        let dq = flux[i + 1].value() - flux[i].value();
        *z = Length::new(z.value() - factor * dq);
    }
    Ok(())
}
