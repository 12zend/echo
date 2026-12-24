//! Premixed combustion: flame speed, mixture composition, ignition delay and the G-equation.
//!
//! Modules:
//! - [`mixture`]: stoichiometry, mass-based equivalence ratio and the flammability range (PH-12-003).
//! - [`reaction`]: one-step Arrhenius reaction in nondimensional form and the ZFK limit (PH-12-002).
//! - [`flame1d`]: steady 1-D planar flame, the flame speed as an eigenvalue (PH-12-002).
//!
//! Scope: laminar, mild flames (candles, gas burners). Detonation is not modelled.
//!
//! Terms: PH-12-002, PH-12-003

use core::fmt;

pub mod flame1d;
pub mod gequation;
pub mod ignition;
pub mod mixture;
pub mod reaction;

/// Errors of the premixed-flame module.
///
/// Terms: PH-12-002
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PremixedError {
    /// A parameter is outside its valid range. The message names the rule.
    InvalidParameter(&'static str),
    /// The Newton iteration or a linear solve did not converge.
    NoConvergence,
}

impl fmt::Display for PremixedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::NoConvergence => write!(f, "premixed flame solver did not converge"),
        }
    }
}

impl std::error::Error for PremixedError {}
