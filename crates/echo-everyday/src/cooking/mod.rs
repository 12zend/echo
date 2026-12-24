//! Cooking: heat, moisture and surface colour of food (`docs/01_architecture.md` §11, §27).
//!
//! The submodules are kept free of material databases: every material value (activation
//! energy, pre-exponential factor, thresholds, transport coefficients) is passed in as an
//! argument, so that tests can state the value they use and sources stay with the data.
//!
//! - [`kinetics`]: first-order Arrhenius reactions (denaturation, browning, charring).
//! - [`drying`]: wet-bulb surface temperature, a boiling-capped wet layer with heat and
//!   water balance, and the quasi-steady receding drying front.
//! - [`optics`]: Kubelka-Munk reflectance of a browned surface.
//!
//! Terms: PH-27-001, PH-27-004, PH-27-005, PH-27-007, PH-27-009, PH-27-012

pub mod drying;
pub mod kinetics;
pub mod optics;

use std::fmt;

/// Molar gas constant R, J mol^-1 K^-1.
///
/// Source: CODATA 2018 recommended value, 8.314462618 (exact SI product N_A * k).
///
/// Terms: PH-27-004
pub const GAS_CONSTANT: f64 = 8.314_462_618;

/// Error for parameters or inputs outside the range where the model applies.
///
/// Terms: PH-27-009
#[derive(Debug, Clone, PartialEq)]
pub enum CookingError {
    /// A material or control parameter is not finite or not in its physical range.
    InvalidParameter {
        /// Parameter name as used in the documentation.
        name: &'static str,
        /// Offending value, in SI units of the parameter.
        value: f64,
    },
    /// The model was asked for a state outside its domain of validity.
    OutOfDomain {
        /// Short description of the violated condition.
        what: &'static str,
    },
}

impl fmt::Display for CookingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter { name, value } => {
                write!(f, "invalid parameter {name} = {value}")
            }
            Self::OutOfDomain { what } => write!(f, "outside the model domain: {what}"),
        }
    }
}

impl std::error::Error for CookingError {}

/// Checks that a value is finite and strictly positive.
pub(crate) fn positive(name: &'static str, value: f64) -> Result<f64, CookingError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(CookingError::InvalidParameter { name, value })
    }
}
