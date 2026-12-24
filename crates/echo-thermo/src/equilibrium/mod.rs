//! Thermal equilibrium, thermodynamic potentials, phase points and coupled
//! heat-transport phenomena (PH-06-006, 007, 010–014, 021, 022, 055, 057–060, 062).
//!
//! Modules:
//!
//! - [`expansion`]: quasi-harmonic lattice modes, thermal expansion and
//!   contraction, negative thermal expansion (PH-06-006, 007, 055).
//! - [`heat`]: two-body heat exchange, entropy production, reversible
//!   adiabatic path, ideal-gas Helmholtz free energy (PH-06-010–014).
//! - [`phase_points`]: van der Waals critical point and exponents, triple
//!   point and Clausius–Clapeyron curves (PH-06-021, 022).
//! - [`transport`]: thermophoresis and the Soret effect in one dimension
//!   (PH-06-057, 058).
//! - [`thermoacoustic`]: Rayleigh criterion and a linearly amplified acoustic
//!   mode in a temperature gradient (PH-06-059).
//! - [`runaway`]: Frank-Kamenetskii thermal explosion of a slab (PH-06-060).
//! - [`oxide`]: parabolic oxide growth and thin-film interference colours
//!   (PH-06-062).
//!
//! Terms: PH-06-006, PH-06-007, PH-06-010, PH-06-011, PH-06-012, PH-06-013,
//! PH-06-014, PH-06-021, PH-06-022, PH-06-055, PH-06-057, PH-06-058, PH-06-059,
//! PH-06-060, PH-06-062

use core::fmt;
use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, Z0};

pub mod expansion;
pub mod heat;
pub mod oxide;
pub mod phase_points;
pub mod runaway;
pub mod thermoacoustic;
pub mod transport;

/// Molar entropy or heat capacity, J mol^-1 K^-1.
///
/// Terms: PH-06-011, PH-06-013
pub type MolarHeatCapacity<T = f64> = Quantity<Dim<P2, P1, N2, Z0, N1, Z0, Z0>, T>;

/// Specific entropy or heat capacity, J kg^-1 K^-1.
///
/// Terms: PH-06-011, PH-06-013
pub type SpecificHeatCapacity<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, T>;

/// Entropy, J K^-1.
///
/// Terms: PH-06-011, PH-06-013
pub type Entropy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, N1, Z0, Z0>, T>;

/// Heat capacity, J K^-1.
///
/// Terms: PH-06-010, PH-06-013
pub type HeatCapacity<T = f64> = Quantity<Dim<P2, P1, N2, Z0, N1, Z0, Z0>, T>;

/// Linear or volumetric thermal expansion coefficient, K^-1.
///
/// Terms: PH-06-006, PH-06-055
pub type ExpansionCoefficient<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, N1, Z0, Z0>, T>;

/// Thermal conductance, W K^-1.
///
/// Terms: PH-06-010, PH-06-013
pub type ThermalConductance<T = f64> = Quantity<Dim<P2, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Diffusivity, m^2 s^-1.
///
/// Terms: PH-06-057, PH-06-058
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Molar volume, m^3 mol^-1.
///
/// Terms: PH-06-021
pub type MolarVolume<T = f64> = Quantity<Dim<P3, Z0, Z0, Z0, Z0, N1, Z0>, T>;

/// Errors returned by the equilibrium models.
///
/// Terms: PH-06-006, PH-06-010, PH-06-021, PH-06-057
#[derive(Debug, Clone, PartialEq)]
pub enum EquilibriumError {
    /// A state or property is outside the model's range of validity.
    OutOfRange {
        /// Name of the quantity that was requested.
        quantity: &'static str,
        /// Short description of the violated bound.
        bound: &'static str,
    },
    /// A root search did not bracket a solution.
    NoBracket {
        /// Name of the quantity being solved for.
        quantity: &'static str,
    },
    /// A parameter is not finite or not physically meaningful.
    Invalid {
        /// Name of the bad input.
        quantity: &'static str,
    },
}

impl fmt::Display for EquilibriumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EquilibriumError::OutOfRange { quantity, bound } => {
                write!(f, "{quantity} is outside its validity range ({bound})")
            }
            EquilibriumError::NoBracket { quantity } => {
                write!(f, "no bracket found for {quantity}")
            }
            EquilibriumError::Invalid { quantity } => write!(f, "{quantity} is not valid"),
        }
    }
}

impl std::error::Error for EquilibriumError {}

pub(crate) fn positive(value: f64, quantity: &'static str) -> Result<f64, EquilibriumError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(EquilibriumError::OutOfRange {
            quantity,
            bound: "finite and > 0",
        })
    }
}

pub(crate) fn finite(value: f64, quantity: &'static str) -> Result<f64, EquilibriumError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(EquilibriumError::Invalid { quantity })
    }
}
