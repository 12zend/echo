//! Contact, friction, rolling, stability, spin, tipping, jumping, bouncing and whipping.
//!
//! This module holds the reference models of T-0337:
//!
//! - [`contact`]: Hertz elastic contact and the bounce of a sphere on a rigid plane (PH-03-023).
//! - [`friction`]: Coulomb friction, the static threshold on an incline and sliding stop (PH-03-024, PH-03-056).
//! - [`rolling`]: rolling resistance of a solid sphere and the no-slip constraint (PH-03-027).
//! - [`stability`]: linear and nonlinear stability of the simple and inverted pendulum (PH-03-036).
//! - [`inertia`]: angular-momentum conserving spin with time-varying inertia and the free Euler top (PH-03-051).
//! - [`tipping`]: tipping of a box on an incline and the dynamic fall about its edge (PH-03-053).
//! - [`jump`]: projectile jump and the spring-damper leg at landing (PH-03-054).
//! - [`bounce`]: oblique impact of a solid sphere with Coulomb friction (PH-03-058).
//! - [`whip`]: a tapered elastic rod driven at its root (PH-03-059).
//!
//! Public API physical quantities use `echo_core::units` types (local aliases are
//! provided for dimensions that have no common alias).
//!
//! Terms: PH-03-023, PH-03-024, PH-03-027, PH-03-036, PH-03-051, PH-03-053, PH-03-054,
//! PH-03-056, PH-03-058, PH-03-059

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, P1, P2, Z0};

pub mod bounce;
pub mod contact;
pub mod friction;
pub mod inertia;
pub mod jump;
pub mod rolling;
pub mod stability;
pub mod tipping;
pub mod whip;

/// Angular velocity (rad s^-1). The radian is dimensionless, so the dimension is T^-1.
///
/// Terms: PH-03-051, PH-03-059
pub type AngularVelocity = Quantity<Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>>;

/// Angular acceleration (rad s^-2). Dimension T^-2.
///
/// Terms: PH-03-036, PH-03-051, PH-03-053
pub type AngularAcceleration = Quantity<Dim<Z0, Z0, N2, Z0, Z0, Z0, Z0>>;

/// Angular frequency (rad s^-1).
///
/// Terms: PH-03-036, PH-03-059
pub type AngularFrequency = AngularVelocity;

/// Moment of inertia (kg m^2).
///
/// Terms: PH-03-051, PH-03-058
pub type MomentOfInertia = Quantity<Dim<P2, P1, Z0, Z0, Z0, Z0, Z0>>;

/// Torque or moment of force (N m = kg m^2 s^-2).
///
/// Terms: PH-03-051, PH-03-053
pub type Torque = Quantity<Dim<P2, P1, N2, Z0, Z0, Z0, Z0>>;

/// Linear spring stiffness (N m^-1 = kg s^-2).
///
/// Terms: PH-03-054
pub type SpringStiffness = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>>;

/// Viscous damping coefficient (N s m^-1 = kg s^-1).
///
/// Terms: PH-03-054
pub type DampingCoefficient = Quantity<Dim<Z0, P1, N1, Z0, Z0, Z0, Z0>>;

/// Errors returned by the contact-motion models.
///
/// Terms: PH-03-023, PH-03-024, PH-03-027, PH-03-036, PH-03-051, PH-03-053, PH-03-054,
/// PH-03-056, PH-03-058, PH-03-059
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContactMotionError {
    /// A parameter was NaN or infinite.
    NonFinite {
        /// Name of the offending parameter.
        name: &'static str,
    },
    /// A parameter that must be strictly positive was zero or negative.
    NotPositive {
        /// Name of the offending parameter.
        name: &'static str,
    },
    /// A parameter was outside the range where the model is defined.
    OutOfRange {
        /// Name of the offending parameter.
        name: &'static str,
    },
    /// An iterative solver did not converge.
    NotConverged {
        /// Name of the solver or quantity.
        name: &'static str,
    },
    /// A simulation reached its step or event limit.
    StepLimit,
}

impl fmt::Display for ContactMotionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { name } => write!(f, "parameter `{name}` must be finite"),
            Self::NotPositive { name } => write!(f, "parameter `{name}` must be positive"),
            Self::OutOfRange { name } => write!(f, "parameter `{name}` is outside its range"),
            Self::NotConverged { name } => write!(f, "solver `{name}` did not converge"),
            Self::StepLimit => f.write_str("step or event limit exceeded"),
        }
    }
}

impl std::error::Error for ContactMotionError {}

/// Checks that `value` is finite.
pub(crate) fn ensure_finite(value: f64, name: &'static str) -> Result<(), ContactMotionError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(ContactMotionError::NonFinite { name })
    }
}

/// Checks that `value` is finite and strictly positive.
pub(crate) fn ensure_positive(value: f64, name: &'static str) -> Result<(), ContactMotionError> {
    ensure_finite(value, name)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(ContactMotionError::NotPositive { name })
    }
}

/// Checks that `value` is finite and non-negative.
pub(crate) fn ensure_non_negative(
    value: f64,
    name: &'static str,
) -> Result<(), ContactMotionError> {
    ensure_finite(value, name)?;
    if value >= 0.0 {
        Ok(())
    } else {
        Err(ContactMotionError::OutOfRange { name })
    }
}
