//! Nonlinear dynamics: maps, ODE trajectories, Lyapunov exponents, bifurcations,
//! noise-driven escape and hysteresis.
//!
//! The models here are the reference implementations (CPU, `f64`) used to check
//! physical modules. Parameters that belong to a material or a scene are passed
//! by the caller; no physical default is baked into this module except the
//! dimensionless normalisation of each model (documented on the item).
//!
//! Terms: PH-19-001, PH-19-002, PH-19-003, PH-19-021, PH-19-022, PH-19-023,
//! PH-19-024, PH-19-025, PH-19-027, PH-19-028, PH-19-029

pub mod bifurcation;
pub mod hysteresis;
pub mod map;
pub mod noise;
pub mod ode;

use core::fmt;

/// Errors from the nonlinear-dynamics reference routines.
///
/// Terms: PH-19-001
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicsError {
    /// A parameter that must be strictly positive was zero or negative.
    NonPositiveParameter,
    /// A parameter lies outside the range where the model is defined.
    OutOfRange,
    /// An iterative solver (Newton, bisection, event location) did not converge.
    DidNotConverge,
    /// Two input slices that must have the same length do not.
    LengthMismatch,
    /// The maximum number of integration steps was reached before the event.
    StepLimitReached,
}

impl fmt::Display for DynamicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let msg = match self {
            Self::NonPositiveParameter => "parameter must be strictly positive",
            Self::OutOfRange => "parameter is outside the model's range",
            Self::DidNotConverge => "iterative solver did not converge",
            Self::LengthMismatch => "input slices have different lengths",
            Self::StepLimitReached => "integration step limit reached before the event",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for DynamicsError {}
