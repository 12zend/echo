//! Reaction kinetics and aqueous acid–base equilibria (§11, PH-11-007..009, 014, 015, 033, 035, 037, 038, 041).
//!
//! Modules:
//! - [`mechanism`]: elementary reactions with mass-action rates and Arrhenius constants,
//!   element-balance validation, and the stiff ODE for concentrations.
//! - [`ode`]: the L-stable ROS2 Rosenbrock integrator with step-size control.
//! - [`equilibrium`]: proton balance of acids, polyprotic acids, buffers and titration
//!   (ideal dilute solution, activity coefficients set to 1).
//!
//! Units: concentrations are `Concentration` (mol m⁻³), temperatures `Temperature` (K),
//! times `Time` (s), molar energies `MolarEnergy` (J mol⁻¹). pH and pKₐ are `Dimensionless`.
//! Inside the solvers the values are plain `f64` in those SI units; a rate constant is
//! documented by its unit where it is created.
//!
//! Terms: PH-11-007

pub mod chain;
pub mod equilibrium;
pub mod gibbs;
pub mod mechanism;
pub mod ode;
pub mod photo;
pub mod reactor;

/// Errors for inputs outside the validity range of a model, invalid inputs, and solver failures.
///
/// Terms: PH-11-007
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KineticsError {
    /// A parameter is non-finite, out of range, or structurally invalid (for example an
    /// element-unbalanced reaction).
    InvalidInput(&'static str),
    /// The solver did not reach a solution (step limit, singular stage, non-finite state).
    NotConverged(&'static str),
    /// The adaptive step fell below the smallest allowed step.
    StepUnderflow,
}

impl core::fmt::Display for KineticsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::NotConverged(msg) => write!(f, "not converged: {msg}"),
            Self::StepUnderflow => write!(f, "step size underflow"),
        }
    }
}

impl std::error::Error for KineticsError {}

/// Result type of this module.
///
/// Terms: PH-11-007
pub type KineticsResult<T> = core::result::Result<T, KineticsError>;
