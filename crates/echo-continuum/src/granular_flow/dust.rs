//! Dust emission by wind: Bagnold threshold and Owen saltation flux (T1).
//!
//! Threshold friction velocity (Bagnold 1941):
//! `u*_t = A sqrt((rho_p - rho_a) g d / rho_a)`.
//! Transport rate above threshold (Owen 1964):
//! `q = C (rho_a / g) u*^3 (1 - u*_t^2 / u*^2)`, zero below threshold, in
//! kg m^-1 s^-1.
//!
//! The coefficients `A`, `C` are unverified laboratory constants.
//!
//! Terms: PH-04-027

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Velocity};

use super::{GranularFlowError, MassFlux, non_negative, positive};

/// Threshold friction velocity `u*_t` (Bagnold).
///
/// Terms: PH-04-027
pub fn threshold_friction_velocity(
    particle_density: Density,
    air_density: Density,
    gravity: Acceleration,
    diameter: Length,
    coefficient: Dimensionless,
) -> Result<Velocity, GranularFlowError> {
    let rho_p = positive("particle_density", particle_density.value())?;
    let rho_a = positive("air_density", air_density.value())?;
    let g = positive("gravity", gravity.value())?;
    let d = positive("diameter", diameter.value())?;
    let a = positive("threshold_coefficient", coefficient.value())?;
    if rho_p <= rho_a {
        return Err(GranularFlowError::InvalidParameter("particle_density"));
    }
    Ok(Velocity::new(a * ((rho_p - rho_a) * g * d / rho_a).sqrt()))
}

/// Saltation mass flux per unit width `q` (kg m^-1 s^-1).
///
/// Returns zero at or below threshold. `friction_velocity` is `u*`.
///
/// Terms: PH-04-027
pub fn transport_rate(
    friction_velocity: Velocity,
    threshold: Velocity,
    air_density: Density,
    gravity: Acceleration,
    coefficient: Dimensionless,
) -> Result<MassFlux, GranularFlowError> {
    let u = non_negative("friction_velocity", friction_velocity.value())?;
    let ut = non_negative("threshold_velocity", threshold.value())?;
    let rho_a = positive("air_density", air_density.value())?;
    let g = positive("gravity", gravity.value())?;
    let c = non_negative("transport_coefficient", coefficient.value())?;
    if u <= ut {
        return Ok(MassFlux::new(0.0));
    }
    let ratio = ut / u;
    let one_minus = 1.0 - ratio * ratio;
    Ok(MassFlux::new(c * (rho_a / g) * u * u * u * one_minus))
}

/// Bagnold-Owen transport as a function of the threshold ratio `u* / u*_t`.
///
/// Convenience wrapper returning `(u*/u*_t, q)` pairs for curves.
///
/// Terms: PH-04-027
pub fn transport_curve(
    threshold: Velocity,
    air_density: Density,
    gravity: Acceleration,
    coefficient: Dimensionless,
    ratios: &[f64],
) -> Result<Vec<(f64, f64)>, GranularFlowError> {
    let ut = positive("threshold_velocity", threshold.value())?;
    let mut out = Vec::with_capacity(ratios.len());
    for &r in ratios {
        let q = transport_rate(
            Velocity::new(r * ut),
            threshold,
            air_density,
            gravity,
            coefficient,
        )?;
        out.push((r, q.value()));
    }
    Ok(out)
}
