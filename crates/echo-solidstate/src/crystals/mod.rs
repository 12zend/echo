//! Crystalline and amorphous solids: structure, phonons, defects, diffusion and
//! quasicrystals (§22, PH-22-001, PH-22-002, PH-22-006, PH-22-007, PH-22-015,
//! PH-22-016, PH-22-018).
//!
//! Terms: PH-22-001, PH-22-002, PH-22-006, PH-22-007, PH-22-015, PH-22-016,
//! PH-22-018

use std::fmt;

pub mod amorphous;
pub mod defect;
pub mod diffusion;
pub mod phonon;
pub mod quasicrystal;
pub mod structure;

/// Error returned for non-physical inputs or inputs outside a model's range.
///
/// Terms: PH-22-001
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrystalError(pub String);

impl fmt::Display for CrystalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CrystalError {}

/// Result type of the crystals module.
///
/// Terms: PH-22-001
pub type CrystalResult<T> = Result<T, CrystalError>;

pub(crate) fn require_positive(value: f64, name: &str) -> CrystalResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(CrystalError(format!("{name} must be finite and > 0")))
    }
}

pub(crate) fn require_non_negative(value: f64, name: &str) -> CrystalResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(CrystalError(format!("{name} must be finite and >= 0")))
    }
}

pub(crate) fn require_finite(value: f64, name: &str) -> CrystalResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CrystalError(format!("{name} must be finite")))
    }
}
