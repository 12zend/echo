//! Compressible ideal-gas flow, shock relations and expansion waves.
//!
//! Terms: PH-05-012, PH-05-014, PH-05-015, PH-05-016
//!
//! 担当用語: PH-05-012（圧縮性流れ）、PH-05-014（音速流れ）、
//! PH-05-015（衝撃波）、PH-05-016（膨張波）。
//!
//! Model. A calorically perfect ideal gas with constant ratio of specific
//! heats `gamma` and specific gas constant `R_s`:
//! `p = rho R_s T`, `e = p / ((gamma - 1) rho)`, `a = sqrt(gamma p / rho)`.
//! The compressible Euler equations are advanced in conservative finite-volume
//! form on uniform 1-D and 2-D Cartesian grids, with MUSCL reconstruction,
//! slope limiters, the HLLC approximate Riemann solver (HLLE fallback for
//! non-physical star states) and SSP-RK2/RK3 time integration.
//!
//! Analytic tools: exact 1-D Riemann solver, normal and oblique Rankine-Hugoniot
//! relations, Prandtl-Meyer expansion, isentropic nozzle area-Mach relations,
//! and the Prandtl-Glauert subsonic pressure correction.
//!
//! Scope. Inviscid Euler only; viscous and heat-conduction terms are not
//! implemented (they are optional in T-0236). No detonation or weapon-design
//! model is provided. A density field can be obtained for the refractive-index
//! field through the Gladstone-Dale helper.
//!
//! Sources (form used): Anderson, *Modern Compressible Flow* (equations as
//! quoted in the phenomenon cards; the card editions are not yet verified
//! against a primary copy). Toro, *Riemann Solvers and Numerical Methods for
//! Fluid Dynamics*, 2nd ed. (1999), for the exact Riemann solver and HLLC
//! formulas; those book pages were not re-opened for this task, so page-level
//! verification is marked unverified in the report.

use std::fmt;

use echo_core::units::{Density, Dimensionless, Pressure, Quantity, Temperature, Velocity};

/// Errors from the compressible-flow module.
///
/// Terms: PH-05-012, PH-05-014, PH-05-015, PH-05-016
#[derive(Debug, Clone, PartialEq)]
pub enum CompressibleError {
    /// A scalar input is non-finite or outside its physical range.
    InvalidInput {
        /// Name of the input.
        quantity: &'static str,
        /// Why it is rejected.
        reason: &'static str,
    },
    /// A model input lies outside the range where the relation is defined.
    OutOfRange {
        /// Name of the quantity/model.
        quantity: &'static str,
        /// Accepted range.
        range: &'static str,
    },
    /// An iterative solve (Riemann star pressure, oblique shock angle, nozzle
    /// Mach) did not converge or had no root.
    NotConverged {
        /// Name of the solve.
        procedure: &'static str,
    },
    /// A numerical update produced non-positive density or pressure.
    NonPhysicalState {
        /// Which operation detected it.
        operation: &'static str,
    },
}

impl fmt::Display for CompressibleError {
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
            Self::NonPhysicalState { operation } => {
                write!(f, "{operation} produced a non-physical state")
            }
        }
    }
}

impl std::error::Error for CompressibleError {}

pub(crate) fn require_positive(
    value: f64,
    quantity: &'static str,
) -> Result<f64, CompressibleError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(CompressibleError::InvalidInput {
            quantity,
            reason: "must be finite and > 0",
        })
    }
}

/// One-dimensional primitive flow state.
///
/// Terms: PH-05-012, PH-05-015, PH-05-016
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State1D {
    /// Mass density.
    pub density: Density,
    /// Velocity along x.
    pub velocity: Velocity,
    /// Thermodynamic pressure.
    pub pressure: Pressure,
}

impl State1D {
    /// Builds a state from typed SI quantities.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn new(density: Density, velocity: Velocity, pressure: Pressure) -> Self {
        Self {
            density,
            velocity,
            pressure,
        }
    }

    pub(crate) fn raw(self) -> [f64; 3] {
        [
            self.density.value(),
            self.velocity.value(),
            self.pressure.value(),
        ]
    }
}
/// Two-dimensional primitive flow state.
///
/// Terms: PH-05-012, PH-05-014
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct State2D {
    /// Mass density.
    pub density: Density,
    /// Velocity components `[u, v]`.
    pub velocity: [Velocity; 2],
    /// Thermodynamic pressure.
    pub pressure: Pressure,
}

impl State2D {
    /// Builds a state from typed SI quantities.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn new(density: Density, velocity: [Velocity; 2], pressure: Pressure) -> Self {
        Self {
            density,
            velocity,
            pressure,
        }
    }
}

/// Conservative cell-average state in one dimension.
///
/// Terms: PH-05-012
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConservativeState1D {
    /// Mass density `rho`.
    pub density: Density,
    /// x-momentum density `rho u`.
    pub momentum: MomentumDensity,
    /// Total energy density `rho E`.
    pub total_energy: EnergyDensity,
}

/// Conservative cell-average state in two dimensions.
///
/// Terms: PH-05-012
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConservativeState2D {
    /// Mass density `rho`.
    pub density: Density,
    /// x-momentum density `rho u`.
    pub momentum_x: MomentumDensity,
    /// y-momentum density `rho v`.
    pub momentum_y: MomentumDensity,
    /// Total energy density `rho E`.
    pub total_energy: EnergyDensity,
}

/// Temperature as a typed quantity (K).
///
/// Terms: PH-05-012
pub type GasTemperature = Temperature;

/// Thermodynamic pressure as a typed quantity (Pa).
///
/// Terms: PH-05-012
pub type GasPressure = Pressure;

/// Specific gas constant, L^2 T^-2 Theta^-1 (J kg^-1 K^-1).
///
/// Terms: PH-05-012
pub type SpecificGasConstant<T = f64> = Quantity<
    echo_core::units::Dim<
        typenum::consts::P2,
        typenum::consts::Z0,
        typenum::consts::N2,
        typenum::consts::Z0,
        typenum::consts::N1,
        typenum::consts::Z0,
        typenum::consts::Z0,
    >,
    T,
>;

/// Specific entropy, L^2 T^-2 Theta^-1 (J kg^-1 K^-1).
///
/// Terms: PH-05-012, PH-05-015
pub type SpecificEntropy<T = f64> = SpecificGasConstant<T>;

/// Specific energy, L^2 T^-2 (J kg^-1 = m^2 s^-2).
///
/// Terms: PH-05-012
pub type SpecificEnergy<T = f64> = Quantity<
    echo_core::units::Dim<
        typenum::consts::P2,
        typenum::consts::Z0,
        typenum::consts::N2,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
    >,
    T,
>;

/// Momentum density / mass flux, M L^-2 T^-1 (kg m^-2 s^-1).
///
/// Terms: PH-05-012
pub type MomentumDensity<T = f64> = Quantity<
    echo_core::units::Dim<
        typenum::consts::N2,
        typenum::consts::P1,
        typenum::consts::N1,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
    >,
    T,
>;

/// Mass flux per unit area, M L^-2 T^-1 (kg m^-2 s^-1).
///
/// Terms: PH-05-012
pub type MassFlux<T = f64> = MomentumDensity<T>;

/// Energy density, M L^-1 T^-2 (J m^-3 = Pa).
///
/// Terms: PH-05-012
pub type EnergyDensity<T = f64> = Pressure<T>;

/// Gladstone-Dale constant, L^3 M^-1 (m^3 kg^-1).
///
/// Terms: PH-05-012
pub type GladstoneDale<T = f64> = Quantity<
    echo_core::units::Dim<
        typenum::consts::P3,
        typenum::consts::N1,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
        typenum::consts::Z0,
    >,
    T,
>;

/// Angle or Mach number (dimensionless).
///
/// Terms: PH-05-015, PH-05-016
pub type MachNumber = Dimensionless;

mod flux;
mod gas;
mod relations;
mod riemann;
mod solver;

pub use gas::IdealGas;
pub use relations::{
    NormalShockRatios, NozzleBranch, NozzleState, ObliqueBranch, ObliqueShock, PrandtlMeyerState,
    area_mach_ratio, choked_mass_flux, isentropic_nozzle_state, mach_angle, mach_from_area_ratio,
    mach_from_prandtl_meyer, normal_shock_ratios, normal_shock_state, oblique_shock_from_beta,
    oblique_shock_from_deflection, prandtl_glauert_cp, prandtl_meyer, prandtl_meyer_expansion,
};
pub use riemann::{ExactRiemannSolution, WaveKind, exact_riemann};
pub use solver::{
    BoundaryCondition, Limiter, Scheme, Solver1D, Solver2D, TimeIntegrator, refractive_index,
};
