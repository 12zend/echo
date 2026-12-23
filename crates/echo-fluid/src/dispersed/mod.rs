//! Dispersed phases: bubbles, droplets, settling particles and cavitation.
//!
//! 担当用語: PH-05-017（キャビテーション）、PH-05-040（液滴形成）、
//! PH-05-060（プラトー・レイリー不安定性）、PH-05-082（気泡上昇）、
//! PH-05-083（粒子沈降）、PH-05-086（雨滴の変形）。
//!
//! Public functions take typed SI quantities from [`echo_core::units`]; the
//! numerical kernels work in `f64` and convert at the boundary.
//!
//! Terms: PH-05-017, PH-05-040, PH-05-060, PH-05-082, PH-05-083, PH-05-086

use std::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::{N1, N2, P1, Z0};

pub mod bubble;
pub mod instability;
pub mod raindrop;
pub mod terminal_velocity;

pub use bubble::{
    BubbleModel, BubbleSample, BubbleState, IntegrationOptions, InternalPressure,
    cavitation_inception, cavitation_number, integrate_bubble, linearized_angular_frequency,
    linearized_damping_rate, minnaert_frequency, minnaert_frequency_with_surface_tension,
    rayleigh_collapse_time, rayleigh_plesset_acceleration,
};
pub use instability::{
    UnstableMode, laplace_pressure, most_unstable_mode, plateau_rayleigh_growth_rate,
    plateau_rayleigh_omega_squared, tate_drop_mass, tate_drop_volume,
};
pub use raindrop::{
    RaindropEnvironment, drizzle_terminal_velocity, raindrop_axis_ratio, raindrop_breaks_up,
    raindrop_terminal_velocity,
};
pub use terminal_velocity::{
    BubbleInterface, bond_number, bubble_terminal_velocity, eotvos_number,
    hadamard_rybczynski_velocity, morton_number, reynolds_number, rigid_sphere_rise_velocity,
    schiller_naumann_drag_coefficient, schiller_naumann_terminal_velocity,
    stokes_settling_velocity, weber_number,
};

/// Dynamic viscosity, M L^-1 T^-1 (Pa s = kg m^-1 s^-1).
///
/// Terms: PH-05-082
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Surface tension, M T^-2 (N m^-1 = kg s^-2).
///
/// Terms: PH-05-040
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Angular growth or oscillation rate, T^-1 (s^-1, rad s^-1).
///
/// Terms: PH-05-060
pub type GrowthRate<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Squared angular rate, T^-2 (s^-2).
///
/// Terms: PH-05-060
pub type FrequencySquared<T = f64> = Quantity<Dim<Z0, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Errors returned when an input is non-physical or outside a correlation's range.
///
/// Terms: PH-05-017, PH-05-040, PH-05-060, PH-05-082, PH-05-083, PH-05-086
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DispersedError {
    /// A quantity must be strictly positive or non-negative.
    InvalidInput {
        /// Name of the offending quantity.
        quantity: &'static str,
        /// Why the value is rejected.
        reason: &'static str,
    },
    /// A value lies outside the range where the model or correlation is defined.
    OutOfRange {
        /// Name of the model or quantity.
        quantity: &'static str,
        /// Accepted range, written in SI or dimensionless form.
        range: &'static str,
    },
    /// An iterative procedure did not converge within its iteration budget.
    NotConverged {
        /// Name of the procedure.
        procedure: &'static str,
    },
}

impl fmt::Display for DispersedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { quantity, reason } => {
                write!(f, "invalid {quantity}: {reason}")
            }
            Self::OutOfRange { quantity, range } => {
                write!(f, "{quantity} outside the supported range: {range}")
            }
            Self::NotConverged { procedure } => write!(f, "{procedure} did not converge"),
        }
    }
}

impl std::error::Error for DispersedError {}

pub(crate) fn require_positive(value: f64, quantity: &'static str) -> Result<f64, DispersedError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(DispersedError::InvalidInput {
            quantity,
            reason: "must be finite and > 0",
        })
    }
}

pub(crate) fn require_non_negative(
    value: f64,
    quantity: &'static str,
) -> Result<f64, DispersedError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(DispersedError::InvalidInput {
            quantity,
            reason: "must be finite and >= 0",
        })
    }
}

pub(crate) fn require_finite(value: f64, quantity: &'static str) -> Result<f64, DispersedError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(DispersedError::InvalidInput {
            quantity,
            reason: "must be finite",
        })
    }
}
