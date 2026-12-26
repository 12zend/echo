//! Temperature transport and buoyancy-driven (natural) convection on the MAC grid.
//!
//! - [`Energy`]: advection-diffusion of T with Dirichlet or adiabatic walls, conservative.
//! - [`Boussinesq`]: couples the incompressible solver with T through the buoyancy term.
//!
//! Terms: PH-05-029, PH-05-030, PH-06-003

pub mod boussinesq;
pub mod energy;
pub mod low_mach;
pub mod mushy;

pub use boussinesq::Boussinesq;
pub use energy::{Energy, Wall};
pub use low_mach::{
    Boundary, BurnerPatch, ChemilumBand, CombustionParams, GasProperties, LowMachSolver,
    LowMachStepReport, SootParams, ViscosityModel,
};
pub use mushy::{MushyEnergy, MushyFlow};
