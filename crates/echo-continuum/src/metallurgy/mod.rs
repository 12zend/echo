//! Metallurgy models: dislocation glide and twinning, recrystallisation and grain
//! growth, quenching and annealing, age hardening, martensite and shape memory,
//! and rubber-like superelasticity.
//!
//! All numerical values are SI. Material constants are arguments; the default
//! material values used by the labs live in `params/continuum/metallurgy.toml`.
//!
//! Terms: PH-04-032, PH-04-033, PH-04-034, PH-04-035, PH-04-036, PH-04-037,
//! PH-04-038, PH-04-039, PH-04-040, PH-04-041

pub mod age_hardening;
pub mod anneal;
pub mod dislocation;
pub mod grain_growth;
pub mod hyperelasticity;
pub mod martensite;
pub mod quench;
pub mod recrystallization;
pub mod shape_memory;
pub mod twinning;

use std::fmt;

/// Errors returned by the metallurgy models.
///
/// Terms: PH-04-032, PH-04-033, PH-04-034, PH-04-035, PH-04-036, PH-04-037,
/// PH-04-038, PH-04-039, PH-04-040, PH-04-041
#[derive(Debug, Clone, PartialEq)]
pub enum MetallurgyError {
    /// A material parameter is non-physical (negative modulus, zero temperature, ...).
    InvalidInput(&'static str),
    /// The input is outside the validity range of the model.
    OutOfRange(&'static str),
    /// An iterative solver did not reach its tolerance.
    NoConvergence(&'static str),
}

impl fmt::Display for MetallurgyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(what) => write!(f, "invalid input: {what}"),
            Self::OutOfRange(what) => write!(f, "outside the validity range: {what}"),
            Self::NoConvergence(what) => write!(f, "no convergence: {what}"),
        }
    }
}

impl std::error::Error for MetallurgyError {}

/// Result type of this module.
pub type Result<T> = std::result::Result<T, MetallurgyError>;

pub(crate) fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

pub(crate) fn non_negative(x: f64) -> bool {
    x.is_finite() && x >= 0.0
}
