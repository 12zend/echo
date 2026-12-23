//! Kinetic theory, Brownian motion, gas thermodynamics and small-system fluctuations.
//!
//! Modules:
//!
//! - [`distribution`]: Maxwell-Boltzmann velocity distribution, sampling and moments
//!   (PH-06-001, PH-06-036).
//! - [`mean_free_path`]: hard-sphere mean free path, collision time and Knudsen number
//!   (PH-06-037).
//! - [`dsmc`]: homogeneous direct simulation Monte Carlo with elastic hard-sphere collisions
//!   (PH-06-036 T2, PH-06-037 T2).
//! - [`brownian`]: Stokes drag, Stokes-Einstein relation and an exact free Langevin
//!   propagator for all times from ballistic to diffusive (PH-06-015).
//! - [`adiabatic`]: reversible adiabatic expansion and compression of an ideal gas and
//!   of a van der Waals gas (PH-06-040, PH-06-041).
//! - [`joule_thomson`]: van der Waals Joule-Thomson coefficient and inversion temperature
//!   (PH-06-042).
//! - [`fluctuation`]: equilibrium fluctuation formulas (PH-06-016) and a driven harmonic
//!   trap for the Jarzynski and Crooks relations (PH-06-061).
//!
//! All random draws come from [`echo_core::rng::Rng`] (counter-based, deterministic).
//! Constants that depend on the substance are arguments or struct fields; no material
//! data is stored here.
//!
//! Terms: PH-06-001, PH-06-015, PH-06-016, PH-06-036, PH-06-037, PH-06-040, PH-06-041,
//! PH-06-042, PH-06-061

use core::fmt;
use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, N4, P1, P2, P3, P4, P5, Z0};

pub mod adiabatic;
pub mod brownian;
pub mod distribution;
pub mod dsmc;
pub mod fluctuation;
pub mod joule_thomson;
pub mod mean_free_path;

mod random;

/// Boltzmann constant, J/K. Exact SI 2019 definition value (BIPM SI Brochure 9th ed., 2019).
///
/// Terms: PH-06-001, PH-06-036, PH-06-037, PH-06-040, PH-06-061
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Avogadro constant, 1/mol. Exact SI 2019 definition value (BIPM SI Brochure 9th ed., 2019).
///
/// Terms: PH-06-036, PH-06-042
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// Molar gas constant R = N_A k_B, J/(mol K). Derived from the exact SI 2019 constants.
///
/// Terms: PH-06-040, PH-06-042
pub const GAS_CONSTANT: f64 = BOLTZMANN * AVOGADRO;

/// Number density, m^-3.
///
/// Terms: PH-06-037
pub type NumberDensity<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Molar density, mol m^-3.
///
/// Terms: PH-06-042
pub type AmountDensity<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, P1, Z0>, T>;

/// Molar volume, m^3 mol^-1.
///
/// Terms: PH-06-042
pub type MolarVolume<T = f64> = Quantity<Dim<P3, Z0, Z0, Z0, Z0, N1, Z0>, T>;

/// Molar energy, J mol^-1.
///
/// Terms: PH-06-042
pub type MolarEnergy<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, T>;

/// Molar heat capacity (or molar entropy), J mol^-1 K^-1.
///
/// Terms: PH-06-040, PH-06-042
pub type MolarHeatCapacity<T = f64> = Quantity<Dim<P2, P1, N2, Z0, N1, N1, Z0>, T>;

/// van der Waals cohesion parameter a, Pa m^6 mol^-2.
///
/// Terms: PH-06-042
pub type MolarCohesion<T = f64> = Quantity<Dim<P5, P1, N2, Z0, Z0, N2, Z0>, T>;

/// Friction coefficient (drag), kg s^-1.
///
/// Terms: PH-06-015, PH-06-061
pub type DragCoefficient<T = f64> = Quantity<Dim<Z0, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Diffusion coefficient, m^2 s^-1.
///
/// Terms: PH-06-015
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Dynamic viscosity, Pa s.
///
/// Terms: PH-06-015
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Speed probability density per unit speed, s m^-1.
///
/// Terms: PH-06-036
pub type SpeedPdf<T = f64> = Quantity<Dim<N1, Z0, P1, Z0, Z0, Z0, Z0>, T>;

/// Joule-Thomson coefficient, K Pa^-1.
///
/// Terms: PH-06-042
pub type JouleThomsonCoefficient<T = f64> = Quantity<Dim<P1, N1, P2, Z0, P1, Z0, Z0>, T>;

/// Harmonic spring stiffness, N m^-1.
///
/// Terms: PH-06-016, PH-06-061
pub type Stiffness<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Isothermal compressibility, Pa^-1.
///
/// Terms: PH-06-016
pub type IsothermalCompressibility<T = f64> = Quantity<Dim<P1, N1, P2, Z0, Z0, Z0, Z0>, T>;

/// Heat capacity at constant volume, J K^-1.
///
/// Terms: PH-06-016
pub type HeatCapacity<T = f64> = Quantity<Dim<P2, P1, N2, Z0, N1, Z0, Z0>, T>;

/// Variance of energy, J^2.
///
/// Terms: PH-06-016
pub type EnergyVariance<T = f64> = Quantity<Dim<P4, P2, N4, Z0, Z0, Z0, Z0>, T>;

/// Errors returned by the kinetic-theory functions.
///
/// Terms: PH-06-001, PH-06-015, PH-06-016, PH-06-036, PH-06-037, PH-06-040, PH-06-041,
/// PH-06-042, PH-06-061
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KineticError {
    /// A physical input lies outside the validity range of the formula.
    OutOfRange {
        /// Name of the quantity that was rejected.
        quantity: &'static str,
        /// Short description of the violated bound.
        bound: &'static str,
    },
    /// A numerical root search or iteration did not converge.
    NoConvergence {
        /// Name of the quantity being solved for.
        quantity: &'static str,
    },
    /// An array or schedule argument has an invalid size.
    InvalidInput {
        /// What was wrong with the input.
        reason: &'static str,
    },
}

impl fmt::Display for KineticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            KineticError::OutOfRange { quantity, bound } => {
                write!(f, "{quantity} is outside its validity range ({bound})")
            }
            KineticError::NoConvergence { quantity } => {
                write!(f, "no converged solution for {quantity}")
            }
            KineticError::InvalidInput { reason } => write!(f, "invalid input: {reason}"),
        }
    }
}

impl std::error::Error for KineticError {}

/// Checks that `x` is finite and strictly positive.
pub(crate) fn positive(x: f64, quantity: &'static str) -> Result<f64, KineticError> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(KineticError::OutOfRange {
            quantity,
            bound: "finite and > 0",
        })
    }
}
