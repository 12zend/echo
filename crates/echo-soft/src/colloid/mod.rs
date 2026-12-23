//! Colloids, emulsions and electrokinetics (§23, PH-23-001 to PH-23-003,
//! PH-23-006 to PH-23-008, PH-23-014 and PH-23-015).
//!
//! Modules:
//! - [`double_layer`]: ion strength, Debye length, Gouy–Chapman and Poisson–Boltzmann.
//! - [`dlvo`]: van der Waals attraction, electrostatic repulsion, DLVO potential and
//!   the Fuchs stability ratio.
//! - [`aggregation`]: collision kernels and the discretised Smoluchowski equation.
//! - [`sedimentation`]: Stokes settling / creaming, hindered settling and the
//!   sedimentation–diffusion equilibrium.
//! - [`emulsion`]: Kolmogorov–Hinze maximum droplet diameter and Laplace pressure.
//! - [`pickering`]: spherical-particle detachment energy from a fluid interface.
//! - [`electrophoresis`]: Henry's function, Hückel and Smoluchowski mobilities.
//!
//! Public functions take typed SI quantities from [`echo_core::units`]; the
//! numerical kernels work in `f64` and convert at the boundary. Fundamental
//! constants are collected in this module; material and system properties
//! (relative permittivity, viscosity, Hamaker constant, surface tension,
//! temperature, densities, ...) are passed by the caller.
//!
//! # Sources
//!
//! - Boltzmann constant, elementary charge and Avogadro constant: SI 2019
//!   defining values (BIPM, *SI Brochure*, 9th ed.). The decimal expansions below
//!   were not checked against the brochure text in this worker's run (unverified).
//! - Vacuum permittivity: CODATA 2018 recommended value (unverified text).
//! - Formulas and model coefficients are documented on each function; values
//!   quoted in the cards that were not checked against the source text are
//!   marked unverified.
//!
//! Terms: PH-23-001, PH-23-002, PH-23-003, PH-23-006, PH-23-007, PH-23-008,
//! PH-23-014, PH-23-015

use std::fmt;

use echo_core::units::{Dim, Dimensionless, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, Z0};

pub mod aggregation;
pub mod dlvo;
pub mod double_layer;
pub mod electrophoresis;
pub mod emulsion;
pub mod pickering;
pub mod sedimentation;

/// Electric potential, M L^2 T^-3 I^-1 (V = kg m^2 s^-3 A^-1).
///
/// Terms: PH-23-014, PH-23-015
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Electric field strength, M L T^-3 I^-1 (V m^-1).
///
/// Terms: PH-23-014
pub type ElectricField<T = f64> = Quantity<Dim<P1, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Electrophoretic mobility, M^-1 T^2 I (m^2 V^-1 s^-1).
///
/// Terms: PH-23-014
pub type Mobility<T = f64> = Quantity<Dim<Z0, N1, P2, P1, Z0, Z0, Z0>, T>;

/// Molar concentration, N L^-3 (mol m^-3).
///
/// Terms: PH-23-015
pub type MolarConcentration<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Number density, L^-3 (m^-3).
///
/// Terms: PH-23-001, PH-23-002, PH-23-015
pub type NumberDensity<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Surface charge density, L^-2 T I (C m^-2).
///
/// Terms: PH-23-015
pub type SurfaceChargeDensity<T = f64> = Quantity<Dim<N2, Z0, P1, P1, Z0, Z0, Z0>, T>;

/// Dynamic viscosity, M L^-1 T^-1 (Pa s).
///
/// Terms: PH-23-001, PH-23-002, PH-23-006, PH-23-007, PH-23-014
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Interfacial tension, M T^-2 (N m^-1 = J m^-2).
///
/// Terms: PH-23-006, PH-23-007, PH-23-008
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Diffusion coefficient, L^2 T^-1 (m^2 s^-1).
///
/// Terms: PH-23-001, PH-23-007
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Specific energy dissipation rate per unit mass, L^2 T^-3 (W kg^-1 = m^2 s^-3).
///
/// Terms: PH-23-006
pub type SpecificPower<T = f64> = Quantity<Dim<P2, Z0, N3, Z0, Z0, Z0, Z0>, T>;

/// Smoluchowski collision kernel, L^3 T^-1 (m^3 s^-1).
///
/// Terms: PH-23-002, PH-23-003
pub type CollisionKernel<T = f64> = Quantity<Dim<P3, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Plane angle in radians (dimensionless SI derived unit).
///
/// Terms: PH-23-008
pub type Angle<T = f64> = Dimensionless<T>;

/// Boltzmann constant k_B, J K^-1 (SI 2019 exact defining value; unverified text).
///
/// Terms: PH-23-001, PH-23-014, PH-23-015
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Elementary charge e, C (SI 2019 exact defining value; unverified text).
///
/// Terms: PH-23-014, PH-23-015
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;

/// Avogadro constant N_A, mol^-1 (SI 2019 exact defining value; unverified text).
///
/// Terms: PH-23-001, PH-23-015
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// Vacuum permittivity ε_0, F m^-1 (CODATA 2018 recommended value; unverified text).
///
/// Terms: PH-23-001, PH-23-014, PH-23-015
pub const VACUUM_PERMITTIVITY: f64 = 8.854_187_812_8e-12;

/// Errors returned for non-physical inputs or inputs outside a model's validity range.
///
/// Terms: PH-23-001, PH-23-002, PH-23-014, PH-23-015
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColloidError {
    /// A quantity is non-finite, non-positive where positive is required, or otherwise invalid.
    InvalidInput {
        /// Name of the offending quantity.
        quantity: &'static str,
        /// Why the value is rejected.
        reason: &'static str,
    },
    /// A value lies outside the range where the model is defined.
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

impl fmt::Display for ColloidError {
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

impl std::error::Error for ColloidError {}

/// Result type of the colloid module.
///
/// Terms: PH-23-001
pub type ColloidResult<T> = core::result::Result<T, ColloidError>;

pub(crate) fn require_positive(value: f64, quantity: &'static str) -> ColloidResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ColloidError::InvalidInput {
            quantity,
            reason: "must be finite and > 0",
        })
    }
}

pub(crate) fn require_non_negative(value: f64, quantity: &'static str) -> ColloidResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(ColloidError::InvalidInput {
            quantity,
            reason: "must be finite and >= 0",
        })
    }
}

pub(crate) fn require_finite(value: f64, quantity: &'static str) -> ColloidResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ColloidError::InvalidInput {
            quantity,
            reason: "must be finite",
        })
    }
}
