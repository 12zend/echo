//! Error type for the ice, hail and icing models.
//!
//! Terms: PH-09-016, PH-09-046, PH-09-048

use core::fmt;

/// Error returned by the ice, hail and icing routines.
///
/// Terms: PH-09-016, PH-09-046, PH-09-048
#[derive(Debug, Clone, PartialEq)]
pub enum IceError {
    /// A physical input was outside its domain (non-positive density, radius,
    /// temperature, or a fraction outside `[0, 1]`). The string names the input.
    InvalidArgument(&'static str),
    /// A calculation did not converge or produced a non-finite value.
    NonFinite(&'static str),
    /// The Reynolds number of a terminal-velocity solution fell outside the
    /// validity interval of the drag correlation or drag law.
    ReynoldsOutOfRange {
        /// Reynolds number of the attempted solution.
        reynolds: f64,
        /// Smallest valid Reynolds number.
        min: f64,
        /// Largest valid Reynolds number.
        max: f64,
    },
    /// No terminal velocity lies in the allowed Reynolds-number interval.
    NoTerminalVelocity,
    /// A requested spheroid shape is not of the required type (for example an
    /// oblate spheroid with polar radius larger than the equatorial radius).
    UnsupportedShape(&'static str),
}

impl fmt::Display for IceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(name) => write!(f, "invalid argument: {name}"),
            Self::NonFinite(name) => write!(f, "non-finite result from {name}"),
            Self::ReynoldsOutOfRange { reynolds, min, max } => {
                write!(
                    f,
                    "Reynolds number {reynolds} outside valid range [{min}, {max}]"
                )
            }
            Self::NoTerminalVelocity => {
                write!(f, "no terminal velocity in the allowed Reynolds range")
            }
            Self::UnsupportedShape(msg) => write!(f, "unsupported shape: {msg}"),
        }
    }
}

impl std::error::Error for IceError {}

/// Result alias for the ice module.
///
/// Terms: PH-09-016
pub type IceResult<T> = Result<T, IceError>;

pub(crate) fn positive(value: f64, name: &'static str) -> IceResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(IceError::InvalidArgument(name))
    }
}

pub(crate) fn nonnegative(value: f64, name: &'static str) -> IceResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(IceError::InvalidArgument(name))
    }
}

pub(crate) fn fraction(value: f64, name: &'static str) -> IceResult<f64> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(IceError::InvalidArgument(name))
    }
}

pub(crate) fn finite(value: f64, name: &'static str) -> IceResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(IceError::NonFinite(name))
    }
}
