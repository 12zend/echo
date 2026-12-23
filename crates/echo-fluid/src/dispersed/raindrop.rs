//! Raindrop terminal speed, oblateness and breakup threshold.
//!
//! Terms: PH-05-086

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Velocity};

use super::terminal_velocity::schiller_naumann_terminal_velocity;
use super::{DispersedError, DynamicViscosity, require_non_negative, require_positive};

/// Diameter range of the sea-level terminal-speed fit, in metres.
const RAINDROP_FIT_MIN_DIAMETER: f64 = 0.5e-3;
/// Upper diameter range of the sea-level terminal-speed fit, in metres.
const RAINDROP_FIT_MAX_DIAMETER: f64 = 5.8e-3;
/// Upper diameter of the low-Reynolds drizzle branch, in metres.
const DRIZZLE_MAX_DIAMETER: f64 = 0.5e-3;
/// Upper diameter of the axis-ratio relation, in metres.
const AXIS_RATIO_MAX_DIAMETER: f64 = 6.0e-3;

/// Air and water properties for the low-Reynolds drizzle branch.
///
/// Terms: PH-05-086
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RaindropEnvironment {
    /// Air density `rho_a`.
    pub air_density: Density,
    /// Air dynamic viscosity `mu_a`.
    pub air_dynamic_viscosity: DynamicViscosity,
    /// Water density `rho_w`.
    pub water_density: Density,
    /// Gravity `g`.
    pub gravity: Acceleration,
}

/// Terminal fall speed of a raindrop in standard sea-level air from the radar fit
/// `v = 9.65 - 10.3 exp(-0.6 D)` (m/s, `D` in mm), valid for `0.5 mm <= D <= 5.8 mm`.
///
/// The fit is the one used by the radar community (Atlas, Srivastava & Sekhon 1973), as
/// quoted by secondary sources; the primary paper was not opened on this branch, so the
/// correlation is marked unverified. The test cross-checks it against the Gunn–Kinzer
/// (1949) measured table (values transcribed from secondary reproductions; the original
/// table was not opened here either).
///
/// # Errors
///
/// Returns [`DispersedError::OutOfRange`] outside `0.5 mm <= D <= 5.8 mm`.
///
/// Terms: PH-05-086
pub fn raindrop_terminal_velocity(diameter: Length) -> Result<Velocity, DispersedError> {
    let d = require_positive(diameter.value(), "raindrop diameter")?;
    if !(RAINDROP_FIT_MIN_DIAMETER..=RAINDROP_FIT_MAX_DIAMETER).contains(&d) {
        return Err(DispersedError::OutOfRange {
            quantity: "raindrop terminal velocity fit",
            range: "0.5 mm <= D <= 5.8 mm",
        });
    }
    let d_mm = d * 1.0e3;
    let speed = 9.65 - 10.3 * (-0.6 * d_mm).exp();
    Ok(Velocity::new(speed))
}

/// Terminal fall speed of a small drizzle drop from the Schiller–Naumann drag balance in
/// air, valid for `0 < D <= 0.5 mm`.
///
/// Uses the caller's air and water properties. The correlation is continuous with the
/// large-drop fit at `D = 0.5 mm` to about 0.03 m/s (1.4 % against the measured table).
///
/// # Errors
///
/// Returns [`DispersedError::OutOfRange`] for `D > 0.5 mm`, and propagates input errors from
/// the drag solver.
///
/// Terms: PH-05-086
pub fn drizzle_terminal_velocity(
    diameter: Length,
    environment: &RaindropEnvironment,
) -> Result<Velocity, DispersedError> {
    let d = require_positive(diameter.value(), "drizzle diameter")?;
    if d > DRIZZLE_MAX_DIAMETER {
        return Err(DispersedError::OutOfRange {
            quantity: "drizzle terminal velocity",
            range: "0 < D <= 0.5 mm",
        });
    }
    schiller_naumann_terminal_velocity(
        environment.water_density,
        environment.air_density,
        environment.gravity,
        diameter,
        environment.air_dynamic_viscosity,
    )
}

/// Oblateness (axis ratio, minor vertical over major horizontal axis) of a falling raindrop
/// from the Pruppacher–Beard relation `b/a = 1.03 - 0.062 D` (`D` in mm), with the ratio
/// capped at 1 for `D < 0.484 mm` so that very small drops are spherical.
///
/// The empirical relation is quoted from Pruppacher & Beard (1970) / Pruppacher & Pitter
/// (1971) in radar literature (for example Ryzhkov & Zrnić 1995); the primary paper was not
/// opened on this branch (unverified against the original coefficient table). The relation
/// is evaluated up to `D = 6 mm`; above that the shape model is outside its range.
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for non-positive diameter and
/// [`DispersedError::OutOfRange`] for `D > 6 mm`.
///
/// Terms: PH-05-086
pub fn raindrop_axis_ratio(diameter: Length) -> Result<Dimensionless, DispersedError> {
    let d = require_positive(diameter.value(), "raindrop diameter")?;
    if d > AXIS_RATIO_MAX_DIAMETER {
        return Err(DispersedError::OutOfRange {
            quantity: "raindrop axis ratio",
            range: "0 < D <= 6 mm",
        });
    }
    let d_mm = d * 1.0e3;
    let ratio = (1.03 - 0.062 * d_mm).min(1.0);
    Ok(Dimensionless::new(ratio))
}

/// Breakup test: a drop breaks up when its Weber number exceeds the critical value.
///
/// `critical_weber` is supplied by the caller because the literature range is about 6–20 and
/// the card's value 12 is provisional (PH-05-086, unverified).
///
/// # Errors
///
/// Returns [`DispersedError::InvalidInput`] for a negative Weber number or non-positive
/// critical Weber number.
///
/// Terms: PH-05-086
pub fn raindrop_breaks_up(
    weber: Dimensionless,
    critical_weber: Dimensionless,
) -> Result<bool, DispersedError> {
    let we = require_non_negative(weber.value(), "Weber number")?;
    let we_c = require_positive(critical_weber.value(), "critical Weber number")?;
    Ok(we > we_c)
}
