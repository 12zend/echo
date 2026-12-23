//! Rheology: non-Newtonian flow laws, thixotropy and viscoelasticity.
//!
//! 担当用語: PH-05-061（マランゴニ対流の物質則）、PH-05-061 系の材料則に加え、
//! PH-05-072（非ニュートン流体挙動）、PH-05-073（ずり減粘）、
//! PH-05-074（ずり増粘）、PH-05-075（チキソトロピー）、PH-05-076（降伏応力流体）、
//! PH-05-077（ワイセンベルク効果）、PH-05-078（ダイスウェル）。
//!
//! Public functions accept typed SI quantities from [`echo_core::units`]; the
//! numerical kernels operate on `f64` values in SI units.
//!
//! Sources: the constitutive equations are the forms written in the cards
//! (`cards/s05/PH-05-072.md` .. `PH-05-078.md`). The cards themselves mark most
//! bibliographic details as unverified; this module labels each equation whose
//! primary source was not opened on this branch as "unverified".
//!
//! Terms: PH-05-072, PH-05-073, PH-05-074, PH-05-075, PH-05-076, PH-05-077, PH-05-078

use std::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, P1, Z0};

pub mod die_swell;
pub mod generalized_newtonian;
pub mod thixotropy;
pub mod viscoelastic;

pub use die_swell::{
    NEWTONIAN_CREEPING_SWELL_RATIO, NEWTONIAN_HIGH_REYNOLDS_SWELL_RATIO, die_swell_ratio,
    jet_velocity_for_ratio,
};
pub use generalized_newtonian::{
    Bingham, Carreau, FlowLaw, FlowRate, FlowRatePerWidth, HerschelBulkley, PowerLaw,
    inclined_film_power_law, pipe_flow_bingham, pipe_flow_herschel_bulkley, pipe_flow_numeric,
    pipe_flow_power_law, pipe_flow_regularized_bingham, plane_flow_bingham, plane_flow_power_law,
    plug_radius, wall_shear_stress,
};
pub use thixotropy::{ThixotropyModel, integrate_structure_schedule};
pub use viscoelastic::{
    ExtensionalState, OldroydB, SimpleShearStress, SymmetricStress, VelocityGradient,
    newtonian_free_surface_depression, weissenberg_climb_height,
};

/// Dynamic viscosity, M L^-1 T^-1 (Pa s = kg m^-1 s^-1).
///
/// Terms: PH-05-072
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Shear rate (rate of strain), T^-1 (s^-1).
///
/// Terms: PH-05-072
pub type ShearRate<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Shear stress (and pressure), M L^-1 T^-2 (Pa).
///
/// Terms: PH-05-072
pub type ShearStress<T = f64> = Quantity<Dim<N1, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Spatial pressure gradient, M L^-2 T^-2 (Pa m^-1).
///
/// Terms: PH-05-072
pub type PressureGradient<T = f64> = Quantity<Dim<N2, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Consistency index `K` of a power law, with units `Pa s^n`.
///
/// The dimension of `K` depends on the exponent `n` (`M L^-1 T^(n-2)`), so it
/// cannot be a fixed `Quantity` dimension. The value is always in `Pa s^n` for
/// the exponent supplied alongside it.
///
/// Terms: PH-05-072
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Consistency(f64);

impl Consistency {
    /// Creates a consistency value in `Pa s^n`.
    ///
    /// Terms: PH-05-072
    pub const fn new(value_pa_s_n: f64) -> Self {
        Self(value_pa_s_n)
    }

    /// Returns the numeric value in `Pa s^n`.
    ///
    /// Terms: PH-05-072
    pub const fn value(self) -> f64 {
        self.0
    }
}

/// Errors from the rheology models and flow solvers.
///
/// Terms: PH-05-072, PH-05-073, PH-05-074, PH-05-075, PH-05-076, PH-05-077, PH-05-078
#[derive(Debug, Clone, PartialEq)]
pub enum RheologyError {
    /// An input is non-physical (negative where positive is required, or not finite).
    InvalidInput {
        /// Name of the offending quantity.
        quantity: &'static str,
        /// Why the value is rejected.
        reason: &'static str,
    },
    /// A value lies outside the range where the model or correlation applies.
    OutOfRange {
        /// Name of the model or quantity.
        quantity: &'static str,
        /// Accepted range.
        range: &'static str,
    },
    /// An iterative solver did not converge.
    NotConverged {
        /// Name of the procedure.
        procedure: &'static str,
    },
}

impl fmt::Display for RheologyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { quantity, reason } => {
                write!(f, "invalid {quantity}: {reason}")
            }
            Self::OutOfRange { quantity, range } => {
                write!(f, "{quantity} outside the supported range: {range}")
            }
            Self::NotConverged { procedure } => {
                write!(f, "{procedure} did not converge")
            }
        }
    }
}

impl std::error::Error for RheologyError {}

pub(crate) fn require_finite(value: f64, quantity: &'static str) -> Result<f64, RheologyError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(RheologyError::InvalidInput {
            quantity,
            reason: "must be finite",
        })
    }
}

pub(crate) fn require_positive(value: f64, quantity: &'static str) -> Result<f64, RheologyError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(RheologyError::InvalidInput {
            quantity,
            reason: "must be finite and strictly positive",
        })
    }
}

pub(crate) fn require_non_negative(
    value: f64,
    quantity: &'static str,
) -> Result<f64, RheologyError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(RheologyError::InvalidInput {
            quantity,
            reason: "must be finite and non-negative",
        })
    }
}
