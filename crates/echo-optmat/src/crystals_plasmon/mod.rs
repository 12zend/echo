//! Models of T-0356: crystal optics (birefringence, optical activity,
//! photoelasticity), surface and localized plasmons, and optical-fibre
//! guidance.
//!
//! Terms: PH-08-034, PH-08-035, PH-08-099, PH-08-100, PH-08-101, PH-08-118

#![allow(clippy::too_many_arguments)] // grid kernels with many physical inputs

pub mod birefringence;
pub mod fiber;
pub mod photoelastic;
pub mod plasmon;
pub mod rotation;

/// Errors of the crystal-optics and plasmon models.
#[derive(Debug, Clone, PartialEq)]
pub enum CrystalsError {
    /// An input is not finite or outside its physical domain.
    InvalidInput(String),
    /// The requested state is outside the validity of the approximation.
    OutOfRange(String),
}

impl core::fmt::Display for CrystalsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(message) | Self::OutOfRange(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for CrystalsError {}

pub(crate) fn invalid(message: impl Into<String>) -> CrystalsError {
    CrystalsError::InvalidInput(message.into())
}

pub(crate) fn out_of_range(message: impl Into<String>) -> CrystalsError {
    CrystalsError::OutOfRange(message.into())
}

pub(crate) fn positive(value: f64, name: &str) -> Result<f64, CrystalsError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

pub(crate) fn non_negative(value: f64, name: &str) -> Result<f64, CrystalsError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(invalid(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}
