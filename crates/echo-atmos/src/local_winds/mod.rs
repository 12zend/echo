//! Local winds, terrain flows, atmospheric moisture and urban heat.
//!
//! Models for T-0359: local wind profiles, sea and slope breezes, turbulence and gusts,
//! temperature inversions, fog, dew, dust devils, mountain waves with lenticular clouds, and
//! the urban heat island energy budget. All models use SI unit types from `echo_core::units`
//! where the dimension has an alias.
//!
//! Terms: PH-09-004, PH-09-005, PH-09-006, PH-09-009, PH-09-011, PH-09-022, PH-09-052,
//! PH-09-053, PH-09-054, PH-09-056, PH-09-057, PH-09-066

use core::ops::{Div, Mul};
use std::fmt;

use echo_core::units::{
    Area, Dimensionless, Energy, Frequency, Length, Mass, Power, Temperature, Time, Volume,
};

pub mod dew;
pub mod dust_devil;
pub mod fog;
pub mod inversion;
pub mod mountain_wave;
pub mod sea_breeze;
pub mod slope_wind;
pub mod terrain_wind;
pub mod turbulence;
pub mod urban_heat;

/// Squared frequency, s^-2.
pub type FrequencySquared = <Frequency as Mul<Frequency>>::Output;

/// Temperature lapse rate, K m^-1.
pub type LapseRate = <Temperature as Div<Length>>::Output;

/// Vortex circulation, m^2 s^-1.
pub type Circulation = <Area as Div<Time>>::Output;

/// Areal heat capacity, J m^-2 K^-1.
pub type SurfaceHeatCapacity = <<Energy as Div<Area>>::Output as Div<Temperature>>::Output;

/// Heat flux, W m^-2.
pub type HeatFlux = <Power as Div<Area>>::Output;

/// Heat transfer coefficient, W m^-2 K^-1.
pub type HeatTransferCoefficient = <HeatFlux as Div<Temperature>>::Output;

/// Mass per unit area, kg m^-2.
pub type MassPerArea = <Mass as Div<Area>>::Output;

/// Number density, m^-3.
pub type NumberDensity = <Dimensionless as Div<Volume>>::Output;

/// Liquid water content, kg m^-3.
pub type LiquidWaterContent = <Mass as Div<Volume>>::Output;

/// Errors of the local-wind models.
#[derive(Debug, Clone, PartialEq)]
pub enum LocalWindError {
    /// A quantity that must be strictly positive was not.
    NonPositive(&'static str, f64),
    /// A value is outside the domain of the model.
    OutOfRange(&'static str, f64),
    /// The input profile or grid is invalid.
    Invalid(&'static str),
}

impl fmt::Display for LocalWindError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LocalWindError::NonPositive(what, value) => {
                write!(f, "{what} must be positive, got {value}")
            }
            LocalWindError::OutOfRange(what, value) => {
                write!(f, "{what} is out of range: {value}")
            }
            LocalWindError::Invalid(what) => write!(f, "invalid input: {what}"),
        }
    }
}

impl std::error::Error for LocalWindError {}

pub(crate) fn positive(what: &'static str, value: f64) -> Result<f64, LocalWindError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(LocalWindError::NonPositive(what, value))
    }
}

pub(crate) fn non_negative(what: &'static str, value: f64) -> Result<f64, LocalWindError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(LocalWindError::OutOfRange(what, value))
    }
}

pub(crate) fn finite(what: &'static str, value: f64) -> Result<f64, LocalWindError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(LocalWindError::OutOfRange(what, value))
    }
}
