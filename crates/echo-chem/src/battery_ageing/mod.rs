//! Battery ageing models: solid-electrolyte interphase (SEI) growth, metal dendrite onset,
//! capacity and resistance ageing, and lumped thermal runaway.
//!
//! Modules:
//! - [`sei`]: Tafel side-reaction current, mass-balance film growth, diffusion-limited
//!   (Peled-type) growth and the film's ohmic resistance (PH-24-004).
//! - [`dendrite`]: Sand's time, the finite-gap limiting current and the plating
//!   criterion on the negative-electrode potential (PH-24-005).
//! - [`degradation`]: Arrhenius calendar ageing, square-root cycle ageing and the
//!   resistance increase (PH-24-006).
//! - [`thermal`]: lumped heat balance with an Arrhenius side reaction, the entropic
//!   term, adiabatic temperature rise and the Semenov criterion (PH-24-007).
//!
//! All models are deterministic and use SI units. Quantities with an alias in
//! `echo_core::units` or `crate::electrochemistry::units` use it; the remaining
//! dimensions are aliased here.
//!
//! Terms: PH-24-004, PH-24-005, PH-24-006, PH-24-007

pub mod degradation;
pub mod dendrite;
pub mod sei;
pub mod thermal;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, Z0};

pub use crate::electrochemistry::units::{
    Concentration, CurrentDensity, Diffusivity, HeatCapacity, MolarEnergy, Resistance,
    ResistanceArea, Voltage,
};
pub use echo_core::units::{
    Area, Density, Dimensionless, ElectricCharge, ElectricCurrent, Energy, Frequency, Length, Mass,
    Power, Pressure, Temperature, Time, Velocity, Volume,
};

/// Molar mass, kg mol⁻¹.
///
/// Terms: PH-24-004
pub type MolarMass<T = f64> = Quantity<Dim<Z0, P1, Z0, Z0, Z0, N1, Z0>, T>;

/// Electrical conductivity, S m⁻¹.
///
/// Terms: PH-24-004
pub type Conductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;

/// Specific heat capacity, J kg⁻¹ K⁻¹.
///
/// Terms: PH-24-007
pub type SpecificHeat<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, T>;

/// Specific reaction heat, J kg⁻¹.
///
/// Terms: PH-24-007
pub type SpecificEnergy<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Heat-transfer coefficient, W m⁻² K⁻¹.
///
/// Terms: PH-24-007
pub type HeatTransfer<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Error of the battery ageing models.
///
/// Terms: PH-24-004, PH-24-005, PH-24-006, PH-24-007
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatteryError {
    /// A parameter is non-finite, out of its physical range or structurally invalid.
    InvalidInput(&'static str),
    /// The inputs lie outside the validity of the model.
    OutsideValidity(&'static str),
}

impl core::fmt::Display for BatteryError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::OutsideValidity(msg) => write!(f, "outside validity: {msg}"),
        }
    }
}

impl std::error::Error for BatteryError {}

/// Result type of the battery ageing models.
pub type BatteryResult<T> = core::result::Result<T, BatteryError>;

pub(crate) fn positive(x: f64, msg: &'static str) -> BatteryResult<f64> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(BatteryError::InvalidInput(msg))
    }
}

pub(crate) fn non_negative(x: f64, msg: &'static str) -> BatteryResult<f64> {
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(BatteryError::InvalidInput(msg))
    }
}

pub(crate) fn non_empty_electrons(n: u32) -> BatteryResult<f64> {
    if n == 0 {
        Err(BatteryError::InvalidInput("electron count must be >= 1"))
    } else {
        Ok(f64::from(n))
    }
}
