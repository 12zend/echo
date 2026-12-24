//! Phase change in fluids: boiling, evaporation, condensation, melting, solidification,
//! sublimation, frost, bubbles, foam drainage and the Leidenfrost effect.
//!
//! Terms: PH-05-018, PH-05-019, PH-05-020, PH-05-021, PH-05-022, PH-05-023,
//! PH-05-024, PH-05-044, PH-05-045, PH-05-046, PH-05-064

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

pub mod boiling;
pub mod bubbles;
pub mod evaporation;
pub mod melting;
pub mod sublimation;

/// Heat flux, W m^-2.
///
/// Terms: PH-05-018, PH-05-019, PH-05-020, PH-05-064
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Mass flux, kg m^-2 s^-1.
///
/// Terms: PH-05-019, PH-05-020, PH-05-023, PH-05-024
pub type MassFlux<T = f64> = Quantity<Dim<N2, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Surface tension, N m^-1 (= kg s^-2).
///
/// Terms: PH-05-044, PH-05-045, PH-05-046, PH-05-064
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Thermal conductivity, W m^-1 K^-1.
///
/// Terms: PH-05-021, PH-05-022, PH-05-064
pub type ThermalConductivity<T = f64> = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Specific energy (latent heat), J kg^-1.
///
/// Terms: PH-05-019, PH-05-021, PH-05-022, PH-05-023
pub type SpecificEnergy<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Specific heat capacity, J kg^-1 K^-1.
///
/// Terms: PH-05-019, PH-05-021, PH-05-022
pub type SpecificHeat<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, T>;

/// Mass transfer coefficient, m s^-1.
///
/// Terms: PH-05-024
pub type MassTransferCoefficient<T = f64> = Quantity<Dim<P1, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Errors returned by the phase-change models.
///
/// Terms: PH-05-018, PH-05-019, PH-05-020, PH-05-021, PH-05-022, PH-05-023,
/// PH-05-024, PH-05-044, PH-05-045, PH-05-046, PH-05-064
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhaseError {
    /// A state or property is outside the range of the equation or is not finite.
    OutOfRange {
        /// Name of the quantity.
        quantity: &'static str,
        /// Short description of the violated bound.
        bound: &'static str,
    },
    /// A root search did not find a solution.
    NoSolution {
        /// Name of the quantity being solved for.
        quantity: &'static str,
    },
}

impl fmt::Display for PhaseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange { quantity, bound } => {
                write!(f, "{quantity} is outside its validity range ({bound})")
            }
            Self::NoSolution { quantity } => write!(f, "no solution found for {quantity}"),
        }
    }
}

impl std::error::Error for PhaseError {}

pub(crate) fn positive(name: &'static str, x: f64) -> Result<f64, PhaseError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(PhaseError::OutOfRange {
            quantity: name,
            bound: "finite and > 0",
        })
    }
}

pub(crate) fn non_negative(name: &'static str, x: f64) -> Result<f64, PhaseError> {
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(PhaseError::OutOfRange {
            quantity: name,
            bound: "finite and >= 0",
        })
    }
}

pub(crate) fn finite(name: &'static str, x: f64) -> Result<f64, PhaseError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(PhaseError::OutOfRange {
            quantity: name,
            bound: "finite",
        })
    }
}

/// Universal gas constant, J mol^-1 K^-1. Exact SI definition (`k_B N_A`), CODATA 2018.
///
/// Terms: PH-05-019, PH-05-020, PH-05-023
pub const GAS_CONSTANT: f64 = 8.314_462_618;

/// Molar mass of water, kg mol^-1. IAPWS-95 value 18.015268 g/mol (未照合).
///
/// Terms: PH-05-019, PH-05-020, PH-05-023
pub const MOLAR_MASS_WATER: f64 = 0.018_015_268;

/// Specific gas constant of water vapour, J kg^-1 K^-1, derived from `GAS_CONSTANT / MOLAR_MASS_WATER`.
///
/// Terms: PH-05-023, PH-05-024
pub const SPECIFIC_GAS_CONSTANT_WATER: f64 = GAS_CONSTANT / MOLAR_MASS_WATER;

/// Density of liquid water at 20 °C, kg m^-3 (PH-05-044 §4, 未照合).
///
/// Terms: PH-05-044, PH-05-045, PH-05-046
pub const WATER_DENSITY_20C: f64 = 998.0;

/// Dynamic viscosity of liquid water at 20 °C, Pa s (PH-05-045 §4, 未照合).
///
/// Terms: PH-05-045
pub const WATER_VISCOSITY_20C: f64 = 1.002e-3;

/// Surface tension of water at 20 °C, N m^-1 (PH-05-044 §4, 未照合).
///
/// Terms: PH-05-044, PH-05-045, PH-05-046
pub const WATER_SURFACE_TENSION_20C: f64 = 0.0728;

/// Standard gravity, m s^-2 (CGPM 1901).
///
/// Terms: PH-05-021, PH-05-022, PH-05-044, PH-05-064
pub const STANDARD_GRAVITY: f64 = 9.806_65;
