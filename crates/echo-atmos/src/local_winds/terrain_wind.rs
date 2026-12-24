//! Neutral surface-layer wind profile over flat terrain (PH-09-004, T1).
//!
//! `U(z) = (u* / kappa) ln(z / z0)` (Stull 1988, edition unverified; card PH-09-004).
//! Returns zero at and below z0 (card PH-09-067 convention).

use echo_core::units::{Dimensionless, Length, Velocity};

use super::{LocalWindError, positive};

/// Neutral logarithmic wind speed at height `z`.
///
/// `friction_velocity` is `u*`, `roughness_length` is `z0`, `von_karman` is `kappa`.
/// Returns zero for `z <= z0`.
///
/// Terms: PH-09-004
pub fn log_wind_speed(
    friction_velocity: Velocity,
    roughness_length: Length,
    height: Length,
    von_karman: Dimensionless,
) -> Result<Velocity, LocalWindError> {
    let u_star = super::non_negative("friction velocity", friction_velocity.value())?;
    let z0 = positive("roughness length", roughness_length.value())?;
    let kappa = positive("von Karman constant", von_karman.value())?;
    let z = super::non_negative("height", height.value())?;
    if z <= z0 {
        return Ok(Velocity::new(0.0));
    }
    Ok(Velocity::new(u_star / kappa * (z / z0).ln()))
}

/// Vertical wind shear `dU/dz = u* / (kappa z)` of the log profile, s^-1.
///
/// Terms: PH-09-004
pub fn log_wind_shear(
    friction_velocity: Velocity,
    height: Length,
    von_karman: Dimensionless,
) -> Result<echo_core::units::Frequency, LocalWindError> {
    let u_star = super::non_negative("friction velocity", friction_velocity.value())?;
    let z = positive("height", height.value())?;
    let kappa = positive("von Karman constant", von_karman.value())?;
    Ok(echo_core::units::Frequency::new(u_star / (kappa * z)))
}
