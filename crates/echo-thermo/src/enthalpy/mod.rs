//! Enthalpy method for conduction with melting and solidification (ADR-0006 §3).
//!
//! The conserved variable is the volumetric enthalpy `H` (J/m³). Temperature and
//! liquid fraction are derived from `H` through the material's phase relation.
//! Diffusion is implicit (backward Euler). Each step solves the nonlinear system
//! by Newton iteration, with a Jacobi-preconditioned BiCGSTAB inner solve.
//!
//! Limitations (recorded in ADR-0006 and not hidden here):
//! - One density per material. The volume change between ice and water is not modelled.
//! - Mixed-phase cells use a conductivity that is linear in the liquid fraction.
//! - Serial only. Results are deterministic for a given input and do not depend on threads.
//!
//! Terms: PH-06-002, PH-06-005, PH-06-009, PH-06-018

pub mod linalg;
pub mod material;
pub mod mesh;
pub mod solver;
pub mod table;
pub mod water;

pub use material::{
    ConstantMaterial, PhaseLaw, PhaseMaterial, SpecificEnergy, SpecificHeat, ThermalConductivity,
};
pub use mesh::{Boundary, HeatFlux, HeatTransferCoefficient, Mesh};
pub use solver::{EnthalpySolver, SolveError, SolverSettings, StepReport};
pub use table::{PropertyTable, TableError};
