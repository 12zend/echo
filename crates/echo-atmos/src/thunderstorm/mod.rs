//! Thunderstorm electricity: cloud charge separation, dielectric breakdown,
//! return-stroke fields, lightning emission and thunder.
//!
//! Terms: PH-09-024, PH-09-025, PH-09-026, PH-09-027
//!
//! The modules follow the tier T1 models of the cards:
//!
//! - [`electrostatics`]: finite-difference solvers for the planar, spherical and
//!   two-dimensional Laplace/Poisson problems used by the charge and discharge models.
//! - [`charge`]: one-dimensional non-inductive collisional charging and conservative
//!   transport of graupel and ice charge, with the breakdown field scaled by air density.
//! - [`discharge`]: two-dimensional dielectric-breakdown model (DBM) with a
//!   counter-based random number generator.
//! - [`return_stroke`]: double-exponential current waveform and a transmission-line
//!   return stroke with retarded electric and magnetic fields above a perfect ground.
//! - [`emission`]: optically thick/thin channel radiation (Planck, Wien, visible
//!   fraction) and a deterministic flash sequence.
//! - [`thunder`]: linear/weak-shock spreading, N-wave synthesis from a curved channel,
//!   atmospheric absorption, wind advection and refractive shadow distance.

pub mod charge;
pub mod discharge;
pub mod electrostatics;
pub mod emission;
pub mod return_stroke;
pub mod thunder;

use core::fmt;
use core::ops::{Div, Mul};

use echo_core::units::{
    Area, ElectricCharge, ElectricCurrent, Energy, Force, Length, Power, Temperature, Volume,
};

/// Errors returned by the thunderstorm models.
///
/// Terms: PH-09-024, PH-09-025, PH-09-026, PH-09-027
#[derive(Debug, Clone, PartialEq)]
pub enum ThunderstormError {
    /// A scalar argument is outside its domain (for example a negative temperature).
    InvalidInput(&'static str),
    /// A value is outside the documented range of the model.
    OutOfRange {
        /// Name of the offending quantity.
        name: &'static str,
        /// Requested value in SI units.
        value: f64,
        /// Lower bound in SI units.
        min: f64,
        /// Upper bound in SI units.
        max: f64,
    },
    /// A non-finite value was encountered.
    NonFinite(&'static str),
    /// An iterative solver did not reach its tolerance.
    NotConverged {
        /// Number of iterations performed.
        iterations: usize,
        /// Maximum update or residual at the last iteration.
        residual: f64,
    },
    /// A linear system was singular or a grid was too small.
    Degenerate(&'static str),
}

impl fmt::Display for ThunderstormError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::OutOfRange {
                name,
                value,
                min,
                max,
            } => write!(f, "{name} = {value} is outside [{min}, {max}]"),
            Self::NonFinite(name) => write!(f, "{name} is not finite"),
            Self::NotConverged {
                iterations,
                residual,
            } => write!(
                f,
                "iterative solver did not converge after {iterations} iterations (residual {residual:e})"
            ),
            Self::Degenerate(msg) => write!(f, "degenerate problem: {msg}"),
        }
    }
}

impl std::error::Error for ThunderstormError {}

/// Electric potential in volts (V = J/C).
///
/// Terms: PH-09-024
pub type ElectricPotential = <Energy as Div<ElectricCharge>>::Output;

/// Electric field strength in volts per metre (V/m = N/C).
///
/// Terms: PH-09-024
pub type ElectricField = <Force as Div<ElectricCharge>>::Output;

/// Volume charge density in coulombs per cubic metre (C/m^3).
///
/// Terms: PH-09-024
pub type ChargeDensity = <ElectricCharge as Div<Volume>>::Output;

/// Surface charge density in coulombs per square metre (C/m^2).
///
/// Terms: PH-09-024
pub type SurfaceChargeDensity = <ElectricCharge as Div<Area>>::Output;

/// Vacuum permittivity in farads per metre (F/m = C/(V m)).
///
/// Terms: PH-09-024
pub type Permittivity = <ElectricCharge as Div<<ElectricField as Mul<Area>>::Output>>::Output;

/// Electrical conductivity in siemens per metre (S/m = A/(V m)).
///
/// Terms: PH-09-024
pub type Conductivity =
    <ElectricCurrent as Div<<ElectricPotential as Mul<Length>>::Output>>::Output;

/// Radiant exitance in watts per square metre (W/m^2).
///
/// Terms: PH-09-026
pub type Exitance = <Power as Div<Area>>::Output;

/// Energy per unit length in joules per metre (J/m).
///
/// Terms: PH-09-027
pub type EnergyPerLength = <Energy as Div<Length>>::Output;

/// Magnetic flux density in tesla (T = N/(A m)).
///
/// Terms: PH-09-025
pub type MagneticFluxDensity = <Force as Div<<ElectricCurrent as Mul<Length>>::Output>>::Output;

/// Returns an error when `value` is not finite.
pub(crate) fn finite(value: f64, name: &'static str) -> Result<f64, ThunderstormError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ThunderstormError::NonFinite(name))
    }
}

/// Checks that a temperature is finite and positive.
pub(crate) fn positive_temperature(
    temperature: Temperature,
    name: &'static str,
) -> Result<f64, ThunderstormError> {
    let t = finite(temperature.value(), name)?;
    if t <= 0.0 {
        return Err(ThunderstormError::InvalidInput(name));
    }
    Ok(t)
}
