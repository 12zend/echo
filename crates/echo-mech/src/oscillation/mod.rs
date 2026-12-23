//! Oscillatory systems (`docs/01_architecture.md` §3.3).
//!
//! This module collects the classical one- and few-degree-of-freedom oscillators:
//!
//! - [`pendulum`]: finite-amplitude pendulum, with the exact period in terms of the
//!   complete elliptic integral of the first kind.
//! - [`linear`]: damped linear oscillator (under-, critically and over-damped) and
//!   the periodically forced oscillator with its steady-state resonance curve.
//! - [`coupled`]: general linear coupled oscillators `M x'' + K x = 0`, solved by
//!   a symmetric Jacobi eigensolver and integrated with velocity Verlet.
//! - [`parametric`]: Mathieu-type parametric excitation, Floquet multipliers and the
//!   stability chart.
//! - [`duffing`]: cubic nonlinear oscillator (hardening and softening).
//! - [`stickslip`]: event-driven mass-spring-belt stick-slip oscillator with Coulomb
//!   static and kinetic friction.
//!
//! Angles are radians (dimensionless) and angular frequencies/rates have dimension
//! `T^-1`, because radians are dimensionless in the SI type system.
//!
//! Terms: PH-03-015, PH-03-017, PH-03-018, PH-03-019, PH-03-046, PH-03-047,
//! PH-03-048, PH-03-052, PH-03-057

pub mod coupled;
pub mod duffing;
pub mod linear;
pub mod parametric;
pub mod pendulum;
pub mod stickslip;

pub use coupled::{CoupledModes, CoupledOscillator};
pub use duffing::{CubicSpringConstant, DuffingOscillator};
pub use linear::{DampingRegime, ForcedOscillator, LinearOscillator, SteadyState};
pub use parametric::{FloquetAnalysis, MathieuOscillator};
pub use pendulum::{Pendulum, complete_elliptic_k};
pub use stickslip::{
    ContactMode, StickSlipSegment, StickSlipState, StickSlipSystem, StickSlipTrace,
    simulate_stick_slip,
};

use core::fmt;
use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, P1, Z0};

/// Angular frequency or angular rate (rad s^-1). Dimension T^-1 because radians
/// are dimensionless.
///
/// Terms: PH-03-015, PH-03-017, PH-03-018, PH-03-046, PH-03-047
pub type AngularFrequency = Quantity<Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>>;

/// Angular velocity (rad s^-1), the same SI dimension as [`AngularFrequency`].
///
/// Terms: PH-03-015, PH-03-048
pub type AngularVelocity = AngularFrequency;

/// Angular acceleration (rad s^-2). Dimension T^-2.
///
/// Terms: PH-03-015, PH-03-048
pub type AngularAcceleration = Quantity<Dim<Z0, Z0, N2, Z0, Z0, Z0, Z0>>;

/// Linear growth/decay rate (s^-1), the same SI dimension as an angular frequency.
///
/// Terms: PH-03-017, PH-03-047
pub type GrowthRate = AngularFrequency;

/// Viscous damping coefficient `c` (N s m^-1 = kg s^-1). Dimension M T^-1.
///
/// Terms: PH-03-017, PH-03-018
pub type DampingCoefficient = Quantity<Dim<Z0, P1, N1, Z0, Z0, Z0, Z0>>;

/// Errors returned for non-physical inputs or failed numerical solves.
///
/// Terms: PH-03-015, PH-03-017, PH-03-018, PH-03-019, PH-03-046, PH-03-047,
/// PH-03-048, PH-03-052, PH-03-057
#[derive(Debug, Clone, PartialEq)]
pub enum OscillationError {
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
    /// The event-driven simulation reached its event limit.
    EventLimit,
}

impl fmt::Display for OscillationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite { name } => write!(f, "parameter `{name}` must be finite"),
            Self::NotPositive { name } => write!(f, "parameter `{name}` must be positive"),
            Self::OutOfRange { name } => write!(f, "parameter `{name}` is outside its range"),
            Self::NotConverged { name } => write!(f, "solver `{name}` did not converge"),
            Self::EventLimit => write!(f, "stick-slip event limit exceeded"),
        }
    }
}

impl std::error::Error for OscillationError {}

/// Checks that `value` is finite.
pub(crate) fn ensure_finite(value: f64, name: &'static str) -> Result<(), OscillationError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(OscillationError::NonFinite { name })
    }
}

/// Checks that `value` is finite and strictly positive.
pub(crate) fn ensure_positive(value: f64, name: &'static str) -> Result<(), OscillationError> {
    ensure_finite(value, name)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(OscillationError::NotPositive { name })
    }
}
