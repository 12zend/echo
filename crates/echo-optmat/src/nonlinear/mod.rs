//! Models of T-0355: photon statistics, Cherenkov radiation, gain and laser
//! oscillation, Kerr nonlinearity, self-phase modulation, second harmonic
//! generation, two-photon absorption, radiation pressure, optical tweezers and
//! near-field optics.
//!
//! All public inputs and outputs use SI units. Quantities without a typed alias
//! in `echo_core::units` are documented with their unit.
//!
//! Terms: PH-08-004, PH-08-066, PH-08-067, PH-08-068, PH-08-069, PH-08-070,
//! PH-08-071, PH-08-072, PH-08-096, PH-08-073, PH-08-074, PH-08-075, PH-08-076

pub mod cherenkov;
pub mod gain;
pub mod kerr;
pub mod laser;
pub mod nearfield;
pub mod quantum;
pub mod radiation;
pub mod shg;
pub mod spm;
pub mod tweezers;
pub mod two_photon;

/// Errors of the nonlinear-optics models.
#[derive(Debug, Clone, PartialEq)]
pub enum NonlinearError {
    /// An input is not finite or lies outside its physical domain.
    InvalidInput(String),
    /// The requested state is outside the validity range of the model.
    OutOfRange(String),
}

impl core::fmt::Display for NonlinearError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(message) | Self::OutOfRange(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for NonlinearError {}

pub(crate) fn invalid(message: impl Into<String>) -> NonlinearError {
    NonlinearError::InvalidInput(message.into())
}

pub(crate) fn out_of_range(message: impl Into<String>) -> NonlinearError {
    NonlinearError::OutOfRange(message.into())
}

pub(crate) fn positive(value: f64, name: &str) -> Result<f64, NonlinearError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

pub(crate) fn non_negative(value: f64, name: &str) -> Result<f64, NonlinearError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(invalid(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}
