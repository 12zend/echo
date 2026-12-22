//! Participating media: homogeneous absorption and scattering, and the Henyey–Greenstein
//! phase function. The path tracer does not use these yet (integration is a later task).
//!
//! Terms: PH-08-093, PH-08-022, PH-08-029

mod homogeneous;
mod phase;

use core::fmt;

pub use homogeneous::{Collision, CollisionEvent, HomogeneousMedium};
pub use phase::HenyeyGreenstein;

/// Invalid medium or phase-function parameters.
///
/// Terms: PH-08-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MediumError {
    /// A coefficient at sample index `index` was negative or not finite.
    InvalidCoefficient { index: usize, value: f64 },
    /// The Henyey–Greenstein asymmetry parameter was outside `(−1, 1)`.
    InvalidAsymmetry(f64),
}

impl fmt::Display for MediumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCoefficient { index, value } => {
                write!(
                    f,
                    "coefficient {value} at wavelength index {index} must be finite and >= 0"
                )
            }
            Self::InvalidAsymmetry(g) => write!(f, "asymmetry g = {g} must lie in (-1, 1)"),
        }
    }
}

impl std::error::Error for MediumError {}
