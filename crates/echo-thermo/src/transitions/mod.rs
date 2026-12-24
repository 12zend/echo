//! Phase transitions and ordering models: glass transition, diffusion-controlled
//! phase separation, magnetic ordering, superconductivity, superfluidity,
//! Bose-Einstein condensation, adsorption/desorption, eutectic solidification
//! and liquid-crystal ordering.
//!
//! Terms: PH-06-027, PH-06-028, PH-06-029, PH-06-030, PH-06-031, PH-06-032,
//! PH-06-046, PH-06-047, PH-06-050, PH-06-053

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, P1, Z0};

pub mod adsorption;
pub mod bec;
pub mod diffusion;
pub mod eutectic;
pub mod glass;
pub mod liquid_crystal;
pub mod magnetic;
pub mod superconducting;
pub mod superfluid;

/// Dynamic viscosity, Pa s.
///
/// Terms: PH-06-027
pub type Viscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Errors returned by the phase-transition models.
///
/// Terms: PH-06-027, PH-06-028, PH-06-029, PH-06-030, PH-06-031, PH-06-032,
/// PH-06-046, PH-06-047, PH-06-050, PH-06-053
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransitionsError {
    /// An input lies outside the model's validity range.
    OutOfRange {
        /// Name of the quantity that was rejected.
        quantity: &'static str,
        /// Short description of the violated bound.
        bound: &'static str,
    },
    /// A numerical root search or iteration did not converge.
    NoSolution {
        /// Name of the quantity being solved for.
        quantity: &'static str,
    },
}

impl fmt::Display for TransitionsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransitionsError::OutOfRange { quantity, bound } => {
                write!(f, "{quantity} is outside its validity range ({bound})")
            }
            TransitionsError::NoSolution { quantity } => {
                write!(f, "no converged solution for {quantity}")
            }
        }
    }
}

impl std::error::Error for TransitionsError {}

pub(crate) fn positive(x: f64, quantity: &'static str) -> Result<f64, TransitionsError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(TransitionsError::OutOfRange {
            quantity,
            bound: "finite and > 0",
        })
    }
}

pub(crate) fn non_negative(x: f64, quantity: &'static str) -> Result<f64, TransitionsError> {
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(TransitionsError::OutOfRange {
            quantity,
            bound: "finite and >= 0",
        })
    }
}

pub(crate) fn finite(x: f64, quantity: &'static str) -> Result<f64, TransitionsError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(TransitionsError::OutOfRange {
            quantity,
            bound: "finite",
        })
    }
}
