//! Ekman pumping and upwelling (PH-10-004 T0).
//!
//! The divergence of the surface Ekman transport is balanced by vertical motion. For a
//! steady wind over a wide region, the Ekman pumping velocity is
//! `w_E = curl(tau) / (rho_0 f)`, positive upward, with
//! `curl(tau) = d(tau_y)/dx - d(tau_x)/dy` (Ekman, 1905; Gill, 1982; unverified).
//! A cyclonic wind in the northern hemisphere (`curl > 0`, `f > 0`) lifts deep water.
//!
//! The relation holds where the wind stress is smooth on the Ekman scale. Coastal
//! upwelling from alongshore stress (PH-10-004 T1) is not implemented here.
//!
//! Terms: PH-10-004

use echo_core::units::{Density, Frequency, Velocity};

use super::{CirculationError, StressCurl, require_positive};

/// Ekman pumping velocity `w_E = curl(tau) / (rho_0 f)`, positive upward.
///
/// Returns [`CirculationError::OutOfRange`] when `f` is zero.
///
/// Terms: PH-10-004
pub fn ekman_pumping_velocity(
    wind_stress_curl: StressCurl<f64>,
    density: Density<f64>,
    coriolis: Frequency<f64>,
) -> Result<Velocity<f64>, CirculationError> {
    require_positive(density.value())?;
    let f = coriolis.value();
    if !f.is_finite() || f == 0.0 {
        return Err(CirculationError::OutOfRange);
    }
    Ok(Velocity::new(
        wind_stress_curl.value() / (density.value() * f),
    ))
}
