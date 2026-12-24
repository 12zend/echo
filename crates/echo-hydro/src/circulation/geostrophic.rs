//! Geostrophic surface currents from the sea-surface slope (PH-10-001 T0).
//!
//! Balance of the Coriolis force and the pressure gradient (Gill, 1982,
//! *Atmosphere-Ocean Dynamics*; the edition is unverified):
//!
//! `f u = -g d(eta)/dy`, `f v = g d(eta)/dx`,
//!
//! where `eta` is the sea-surface height (upward positive), `f` the Coriolis parameter
//! (positive in the northern hemisphere), `g` the gravitational acceleration, and `u`,
//! `v` the eastward and northward velocities. The velocity is parallel to the contours
//! of `eta`. The relation breaks down near the equator, where `f -> 0` and `g/f` diverges,
//! so [`geostrophic_velocity_at_latitude`] rejects latitudes below
//! [`EQUATORIAL_LIMIT_RAD`].
//!
//! Terms: PH-10-001

use echo_core::units::{Acceleration, Dimensionless, Frequency, Velocity};

use super::{CirculationError, coriolis_parameter};

/// Lower latitude limit of the geostrophic relation, in radians (5 degrees).
///
/// The card gives "about 5 degrees, to be confirmed". This value is the card's
/// working estimate and is not a physical constant. It is unverified.
///
/// Terms: PH-10-001
pub const EQUATORIAL_LIMIT_RAD: f64 = 5.0 * std::f64::consts::PI / 180.0;

/// Geostrophic velocity `(u, v)` for the sea-surface slopes `d eta/dx` and `d eta/dy`
/// (both dimensionless, `m/m`).
///
/// Returns an error when `f` is zero or not finite.
///
/// Terms: PH-10-001
pub fn geostrophic_velocity(
    gravity: Acceleration<f64>,
    coriolis: Frequency<f64>,
    slope_x: Dimensionless<f64>,
    slope_y: Dimensionless<f64>,
) -> Result<(Velocity<f64>, Velocity<f64>), CirculationError> {
    let f = coriolis.value();
    if !f.is_finite() || f == 0.0 {
        return Err(CirculationError::OutOfRange);
    }
    let g_over_f = gravity.value() / f;
    Ok((
        Velocity::new(-g_over_f * slope_y.value()),
        Velocity::new(g_over_f * slope_x.value()),
    ))
}

/// Geostrophic velocity at a latitude `latitude_rad` for a planet rotating at `omega`.
///
/// Returns [`CirculationError::OutOfRange`] when `|latitude|` is below
/// [`EQUATORIAL_LIMIT_RAD`].
///
/// Terms: PH-10-001
pub fn geostrophic_velocity_at_latitude(
    gravity: Acceleration<f64>,
    omega: Frequency<f64>,
    latitude_rad: f64,
    slope_x: Dimensionless<f64>,
    slope_y: Dimensionless<f64>,
) -> Result<(Velocity<f64>, Velocity<f64>), CirculationError> {
    if !latitude_rad.is_finite() || latitude_rad.abs() < EQUATORIAL_LIMIT_RAD {
        return Err(CirculationError::OutOfRange);
    }
    geostrophic_velocity(
        gravity,
        coriolis_parameter(omega, latitude_rad),
        slope_x,
        slope_y,
    )
}
