//! Kinematics: translational, relative, constrained and orbital motion, work,
//! energy conversion, impulse, tension and the catenary.
//!
//! The public API uses `echo_core::units` types; inside each kernel all values are
//! SI `f64` so that the arithmetic stays readable. Dimensionless quantities (angles,
//! restitution coefficients) are plain `f64` or [`echo_core::units::Dimensionless`]
//! as noted in each item.
//!
//! Terms: PH-03-001, PH-03-003, PH-03-004, PH-03-007, PH-03-011, PH-03-012,
//! PH-03-013, PH-03-014, PH-03-034, PH-03-035, PH-03-040, PH-03-041, PH-03-042,
//! PH-03-043

pub mod catenary;
pub mod constraints;
pub mod energy;
pub mod impulse;
pub mod orbit;
pub mod relative;
pub mod tension;
pub mod translation;

use core::fmt;
use echo_core::units::{Dim, Momentum, Quantity};
use typenum::consts::{N1, N2, P1, P2, P3, Z0};

/// Line density `λ`, M L⁻¹ (kg m⁻¹).
///
/// Terms: PH-03-042, PH-03-043
pub type LineDensity = Quantity<Dim<N1, P1, Z0, Z0, Z0, Z0, Z0>>;

/// Spring stiffness `k`, M T⁻² (N m⁻¹).
///
/// Terms: PH-03-034, PH-03-035
pub type Stiffness = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>>;

/// Viscous damping coefficient `c`, M T⁻¹ (N s m⁻¹ = kg s⁻¹).
///
/// Terms: PH-03-003, PH-03-035
pub type DampingCoefficient = Quantity<Dim<Z0, P1, N1, Z0, Z0, Z0, Z0>>;

/// Gravitational parameter `GM`, L³ T⁻² (m³ s⁻²).
///
/// Terms: PH-03-007
pub type GravitationalParameter = Quantity<Dim<P3, Z0, N2, Z0, Z0, Z0, Z0>>;

/// Specific mechanical energy, L² T⁻² (J kg⁻¹).
///
/// Terms: PH-03-007
pub type SpecificEnergy = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>>;

/// Specific angular momentum `r × v`, L² T⁻¹ (m² s⁻¹).
///
/// Terms: PH-03-007
pub type SpecificAngularMomentum = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>>;

/// Angular velocity (rad s⁻¹, dimension T⁻¹).
///
/// Terms: PH-03-013
pub type AngularVelocity = Quantity<Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>>;

/// Linear impulse `J`, same SI dimension as momentum (N s = kg m s⁻¹).
///
/// Terms: PH-03-040, PH-03-041
pub type Impulse = Momentum;

/// Errors of the kinematics models.
///
/// Terms: PH-03-001, PH-03-003, PH-03-004, PH-03-007, PH-03-011, PH-03-012,
/// PH-03-013, PH-03-014, PH-03-034, PH-03-035, PH-03-040, PH-03-041, PH-03-042,
/// PH-03-043
#[derive(Debug, Clone, PartialEq)]
pub enum KinematicsError {
    /// An input was NaN or infinite.
    NonFinite {
        /// Name of the offending quantity.
        name: &'static str,
    },
    /// A quantity that must be strictly positive was zero or negative.
    NotPositive {
        /// Name of the offending quantity.
        name: &'static str,
    },
    /// An input was outside the domain of the model.
    OutOfRange {
        /// Name of the offending quantity.
        name: &'static str,
    },
    /// An iterative solver did not converge.
    NotConverged {
        /// Name of the solver.
        name: &'static str,
    },
    /// A system without any point mass was given.
    EmptySystem,
}

impl fmt::Display for KinematicsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { name } => write!(f, "quantity `{name}` must be finite"),
            Self::NotPositive { name } => write!(f, "quantity `{name}` must be positive"),
            Self::OutOfRange { name } => write!(f, "quantity `{name}` is out of range"),
            Self::NotConverged { name } => write!(f, "solver `{name}` did not converge"),
            Self::EmptySystem => write!(f, "a system needs at least one point mass"),
        }
    }
}

impl std::error::Error for KinematicsError {}

/// Rejects non-finite values.
pub(crate) fn ensure_finite(value: f64, name: &'static str) -> Result<(), KinematicsError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(KinematicsError::NonFinite { name })
    }
}

/// Rejects non-finite and non-positive values.
pub(crate) fn ensure_positive(value: f64, name: &'static str) -> Result<(), KinematicsError> {
    ensure_finite(value, name)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(KinematicsError::NotPositive { name })
    }
}
