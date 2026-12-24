//! Appearance models used by the T-0358 laboratories: wave-optical films and gratings,
//! subsurface scattering, retroreflection, ambient occlusion, crepuscular rays and earthshine.
//!
//! Each submodule holds the physical model of one appearance effect; the runnable scenes and
//! their independent checks live in [`crate::labs::appearance`].
//!
//! Terms: PH-08-003, PH-08-081, PH-08-082, PH-08-088, PH-08-111, PH-08-116

pub mod ao;
pub mod bssrdf;
pub mod crepuscular;
pub mod earthshine;
pub mod retro;
pub mod wave;

/// Error of an appearance model: an argument outside its physical domain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppearanceError {
    /// Description of the rejected input.
    pub message: String,
}

impl AppearanceError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl core::fmt::Display for AppearanceError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for AppearanceError {}

pub(crate) fn finite_positive(name: &str, value: f64) -> Result<f64, AppearanceError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(AppearanceError::new(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}

pub(crate) fn finite_nonnegative(name: &str, value: f64) -> Result<f64, AppearanceError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(AppearanceError::new(format!(
            "{name} must be finite and non-negative, got {value}"
        )))
    }
}
