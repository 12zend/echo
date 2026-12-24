//! Fluid instabilities and the stratified states that support them.
//!
//! This module provides the reference implementations for the terms of T-0343:
//! - [`stratification`]: Brunt–Väisälä frequency of a stratified fluid (PH-05-033) and
//!   internal gravity waves with their dispersion and group velocity (PH-05-034).
//! - [`interface`]: Rayleigh–Taylor (PH-05-056) and Kelvin–Helmholtz (PH-05-057)
//!   dispersion, with finite-difference normal-direction boundary-value solvers.
//! - [`convection`]: Rayleigh–Bénard linear dispersion and growth (PH-05-058).
//! - [`displacement`]: Saffman–Taylor/Hele-Shaw dispersion and a finite-difference
//!   Darcy boundary-value solver (PH-05-059).
//! - [`transition`]: Orr–Sommerfeld eigenvalue problem for plane Poiseuille flow
//!   (PH-05-004).
//! - [`vortex`]: swirl number, angular-momentum invariant, and a quasi-cylindrical
//!   viscous diffusion model of vortex breakdown (PH-05-069).
//!
//! Public quantities use [`echo_core::units`] aliases where they exist; quantities
//! whose dimensions are not aliased there use SI `f64` with the unit in the doc.
//!
//! Terms: PH-05-004, PH-05-033, PH-05-034, PH-05-056, PH-05-057, PH-05-058,
//! PH-05-059, PH-05-069

use std::fmt;

use echo_core::math::complex::Complex64;
use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N4, P1, P2, Z0};

pub mod convection;
pub mod displacement;
pub mod interface;
pub mod stratification;
pub mod transition;
pub mod vortex;

/// Dynamic viscosity, M L^-1 T^-1 (Pa s = kg m^-1 s^-1).
///
/// Terms: PH-05-059
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Kinematic viscosity, L^2 T^-1 (m^2 s^-1).
///
/// Terms: PH-05-004, PH-05-058, PH-05-069
pub type KinematicViscosity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Surface tension, M T^-2 (N m^-1 = kg s^-2).
///
/// Terms: PH-05-056, PH-05-057, PH-05-059
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Density gradient with height, M L^-4 (kg m^-4).
///
/// Terms: PH-05-033
pub type DensityGradient<T = f64> = Quantity<Dim<N4, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Potential-temperature gradient with height, K m^-1.
///
/// Terms: PH-05-033
pub type TemperatureGradient<T = f64> = Quantity<Dim<N1, Z0, Z0, Z0, P1, Z0, Z0>, T>;

/// Circulation, L^2 T^-1 (m^2 s^-1).
///
/// Terms: PH-05-069
pub type Circulation<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Coefficient of thermal expansion, K^-1.
///
/// Terms: PH-05-058
pub type ThermalExpansion<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, N1, Z0, Z0>, T>;

/// Errors returned when an input is non-physical or outside the model's range.
///
/// Terms: PH-05-004, PH-05-033, PH-05-034, PH-05-056, PH-05-057, PH-05-058,
/// PH-05-059, PH-05-069
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InstabilityError {
    /// A quantity is non-finite or violates a sign condition.
    InvalidInput {
        /// Name of the offending quantity.
        quantity: &'static str,
        /// Why the value is rejected.
        reason: &'static str,
    },
    /// A value lies outside the range where the approximation is valid.
    OutOfRange {
        /// Name of the quantity or model.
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

impl fmt::Display for InstabilityError {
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

impl std::error::Error for InstabilityError {}

pub(crate) fn require_positive(
    value: f64,
    quantity: &'static str,
) -> Result<f64, InstabilityError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(InstabilityError::InvalidInput {
            quantity,
            reason: "must be finite and > 0",
        })
    }
}

pub(crate) fn require_non_negative(
    value: f64,
    quantity: &'static str,
) -> Result<f64, InstabilityError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(InstabilityError::InvalidInput {
            quantity,
            reason: "must be finite and >= 0",
        })
    }
}

pub(crate) fn require_finite(value: f64, quantity: &'static str) -> Result<f64, InstabilityError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(InstabilityError::InvalidInput {
            quantity,
            reason: "must be finite",
        })
    }
}

/// Multiply a complex value by a real scalar.
pub(crate) fn cscale(c: Complex64, s: f64) -> Complex64 {
    Complex64::new(c.re * s, c.im * s)
}
