//! Small numerical experiments for the foundational terms of §1 (T-0330).
//!
//! Each submodule is a minimal deterministic model whose result is compared with an
//! independent value in the corresponding lab and test: analytic solutions, conservation
//! laws, symmetries and published reference values.

pub mod constitutive;
pub mod diffusion;
pub mod gas;
pub mod heat;
pub mod particles;
pub mod scale;
pub mod wave;

use core::fmt;

/// Error returned by a foundations model when its inputs are outside the supported range.
///
/// Terms: PH-01-004, PH-01-005, PH-01-008, PH-01-009, PH-01-010, PH-01-016,
/// PH-01-017, PH-01-018, PH-01-022, PH-01-023, PH-01-024, PH-01-025, PH-01-026,
/// PH-01-027, PH-01-028, PH-01-029
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoundationsError(pub String);

impl fmt::Display for FoundationsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for FoundationsError {}

impl FoundationsError {
    /// Builds an error with a short explanation.
    pub fn new(message: impl Into<String>) -> Self {
        Self(message.into())
    }
}
