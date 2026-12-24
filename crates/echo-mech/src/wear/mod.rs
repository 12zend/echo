//! Wear, contact damage and friction-induced vibration models.
//!
//! This module implements the models of the §25 wear terms:
//!
//! - [`lubrication`]: film-thickness ratio, lubrication regimes and mixed friction
//!   (PH-25-005).
//! - [`seizure`]: flash temperature in the slow and fast Peclet limits and the seizure
//!   criterion (PH-25-006).
//! - [`fretting`]: full-slip Coulomb spring-slider hysteresis, Mindlin partial slip and
//!   Archard / energy wear (PH-25-007).
//! - [`fatigue`]: Hertz point/line contact pressure, subsurface maximum shear and the
//!   ISO 281 basic rating life with linear damage accumulation (PH-25-008).
//! - [`squeal`]: one-degree-of-freedom negative-damping instability and two-degree-of-
//!   freedom friction mode coupling (PH-25-010).
//!
//! All public inputs and outputs use [`echo_core::units`] quantities; numerical kernels
//! work in SI `f64`. Citations in the submodules inherit the status written in the cards:
//! several empirical coefficients and material values are marked unverified there and are
//! not promoted to validated defaults here.
//!
//! Terms: PH-25-005, PH-25-006, PH-25-007, PH-25-008, PH-25-010

#![allow(clippy::too_many_arguments)] // grid kernels with many physical inputs

use core::fmt;

pub mod fatigue;
pub mod fretting;
pub mod lubrication;
pub mod seizure;
pub mod squeal;

/// Errors returned by the wear models.
///
/// Terms: PH-25-005, PH-25-006, PH-25-007, PH-25-008, PH-25-010
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WearError {
    /// A physical input is non-finite or outside its physical domain.
    InvalidInput {
        /// Name of the offending quantity.
        quantity: &'static str,
        /// Why the value is rejected.
        reason: &'static str,
    },
    /// A value lies outside the range where the model applies.
    OutOfRange {
        /// Name of the quantity or model.
        quantity: &'static str,
        /// Accepted range.
        range: &'static str,
    },
}

impl fmt::Display for WearError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { quantity, reason } => {
                write!(f, "invalid {quantity}: {reason}")
            }
            Self::OutOfRange { quantity, range } => {
                write!(f, "{quantity} outside the supported range: {range}")
            }
        }
    }
}

impl std::error::Error for WearError {}

pub(crate) fn require_finite(value: f64, quantity: &'static str) -> Result<f64, WearError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(WearError::InvalidInput {
            quantity,
            reason: "must be finite",
        })
    }
}

pub(crate) fn require_positive(value: f64, quantity: &'static str) -> Result<f64, WearError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(WearError::InvalidInput {
            quantity,
            reason: "must be finite and strictly positive",
        })
    }
}

pub(crate) fn require_non_negative(value: f64, quantity: &'static str) -> Result<f64, WearError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(WearError::InvalidInput {
            quantity,
            reason: "must be finite and non-negative",
        })
    }
}

pub(crate) fn require_unit_interval(value: f64, quantity: &'static str) -> Result<f64, WearError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(WearError::OutOfRange {
            quantity,
            range: "0 <= value <= 1",
        })
    }
}
