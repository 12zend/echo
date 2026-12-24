//! Sverdrup balance of the interior wind-driven transport (PH-10-002 T1, PH-10-001).
//!
//! In the interior of a basin, the planetary-vorticity balance is
//! `beta V = curl(tau) / rho_0`, where `V` is the meridional transport per unit width
//! integrated over the water column. The solution is `V = curl(tau) / (rho_0 beta)`
//! (Sverdrup, 1947, *Proc. Natl. Acad. Sci.* 33, 318–326; the text is unverified here).
//!
//! Terms: PH-10-002, PH-10-001

use echo_core::units::{Density, Frequency, Length};

use super::{Beta, CirculationError, StressCurl, require_positive};
use crate::shallow_water::UnitDischarge;

/// Meridional gradient of the Coriolis parameter on a sphere,
/// `beta = 2 Omega cos(latitude) / R`.
///
/// `radius` is the planet's equatorial radius (`params/astro/earth.toml` for the Earth,
/// through the `env.planet` parameters). The formula is the standard `beta`-plane
/// approximation (Pedlosky, 1987, *Geophysical Fluid Dynamics*; the edition is
/// unverified).
///
/// Terms: PH-10-002
pub fn beta_parameter(
    omega: Frequency<f64>,
    radius: Length<f64>,
    latitude_rad: f64,
) -> Result<Beta<f64>, CirculationError> {
    require_positive(radius.value())?;
    Ok(Beta::new(
        2.0 * omega.value() * latitude_rad.cos() / radius.value(),
    ))
}

/// Sverdrup transport `V = curl(tau) / (rho_0 beta)`, per unit width (`m^2 s^-1`).
///
/// `beta` must be positive. A negative `beta` is rejected.
///
/// Terms: PH-10-002
pub fn sverdrup_transport(
    wind_stress_curl: StressCurl<f64>,
    density: Density<f64>,
    beta: Beta<f64>,
) -> Result<UnitDischarge<f64>, CirculationError> {
    require_positive(density.value())?;
    require_positive(beta.value())?;
    Ok(UnitDischarge::new(
        wind_stress_curl.value() / (density.value() * beta.value()),
    ))
}
