//! Measurement and observation limits (§20).
//!
//! This module collects the instrument-side models used when evaluating what an
//! observer can measure:
//!
//! - [`response`]: first- and second-order response with optional pure delay
//!   (PH-20-013);
//! - [`resolution`]: Airy PSF, Rayleigh and Sparrow two-point limits, and
//!   uniform quantization noise (PH-20-003);
//! - [`deadtime`]: non-paralyzable and paralyzable dead-time loss (PH-20-014);
//! - [`noise`]: deterministic band-limited power-law (`1/f^alpha`) noise
//!   synthesis (PH-20-016);
//! - [`calibration`]: linear calibration, residual covariance and drift
//!   (PH-20-011, PH-20-012);
//! - [`clock`]: Allan variance and clock noise processes (PH-20-021);
//! - [`info`]: Shannon entropy, mutual information and channel capacity
//!   (PH-20-006, PH-20-007);
//! - [`attenuation`]: Beer-Lambert path attenuation (PH-20-008).
//!
//! Terms: PH-20-003, PH-20-006, PH-20-007, PH-20-008, PH-20-011, PH-20-012,
//! PH-20-013, PH-20-014, PH-20-016, PH-20-021

pub mod attenuation;
pub mod calibration;
pub mod clock;
pub mod deadtime;
pub mod info;
pub mod noise;
pub mod resolution;
pub mod response;

use core::fmt;

/// Error returned by the measurement models.
///
/// Terms: PH-20-003, PH-20-006, PH-20-007, PH-20-008, PH-20-011, PH-20-012,
/// PH-20-013, PH-20-014, PH-20-016, PH-20-021
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeasurementError {
    /// A parameter is outside its valid range (negative time constant,
    /// non-positive bandwidth, and so on).
    InvalidParameter(&'static str),
    /// The requested inputs are outside the validity domain of the model
    /// (scalar diffraction with an aperture smaller than a wavelength, a
    /// frequency band with no Fourier bins, and so on).
    OutOfDomain(&'static str),
    /// A probability vector or joint distribution is not a valid distribution.
    InvalidProbability(&'static str),
    /// Too few observations for the requested fit or statistic.
    InsufficientData(&'static str),
    /// An input or intermediate value was not finite.
    NonfiniteInput(&'static str),
}

impl fmt::Display for MeasurementError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(what) => write!(f, "invalid parameter: {what}"),
            Self::OutOfDomain(what) => write!(f, "out of domain: {what}"),
            Self::InvalidProbability(what) => write!(f, "invalid probability: {what}"),
            Self::InsufficientData(what) => write!(f, "insufficient data: {what}"),
            Self::NonfiniteInput(what) => write!(f, "non-finite input: {what}"),
        }
    }
}

impl std::error::Error for MeasurementError {}

/// Checks that a value is finite.
pub(crate) fn require_finite(value: f64, what: &'static str) -> Result<(), MeasurementError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(MeasurementError::NonfiniteInput(what))
    }
}
