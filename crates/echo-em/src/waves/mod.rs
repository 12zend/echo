//! Electromagnetic waves in two dimensions: FDTD (TM and TE), absorbing layers,
//! conduction loss and the skin effect, parallel-plate waveguide modes, and the fields
//! of a Hertz dipole.
//!
//! Scope of this module (wave 15, T-0293):
//! - `fdtd`: Yee-grid FDTD for TM_z and TE_z fields, with a CPML-type absorbing layer
//!   and a conduction loss term. Dispersive media (Debye, Drude) are not implemented yet.
//! - `skin`: skin depth and the complex propagation constant of a lossy medium.
//! - `waveguide`: cutoff and propagation constants of parallel-plate TM_n modes.
//! - `dipole`: full near and far field of a Hertz dipole, and the radiated power.
//!
//! Not implemented here: the cylinder scattering series, shielding effectiveness, Debye and
//! Drude dispersion, and the near-to-far-field transformation.
//!
//! Terms: PH-07-023, PH-07-026, PH-07-032, PH-07-033, PH-07-038, PH-07-067

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, P1, Z0};

pub mod dipole;
pub mod fdtd;
pub mod mie2d;
pub mod nfft2d;
pub mod skin;
pub mod waveguide;

/// Magnetic field strength `H`, `L^-1 I^1` (A m^-1).
///
/// Terms: PH-07-023
pub type MagneticField<T = f64> = Quantity<Dim<N1, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Electric dipole moment `p`, `L^1 T^1 I^1` (C m).
///
/// Terms: PH-07-026
pub type DipoleMoment<T = f64> = Quantity<Dim<P1, Z0, P1, P1, Z0, Z0, Z0>, T>;

/// Impedance of free space `eta_0 = sqrt(mu_0 / eps_0)`, ohm, from the CODATA 2022 values
/// in `crate::plasma::constants`.
///
/// Terms: PH-07-023
pub fn free_space_impedance() -> f64 {
    (crate::plasma::constants::MU_0 / crate::plasma::constants::EPSILON_0).sqrt()
}

/// Error returned when a wave computation receives a configuration or input outside its
/// domain of validity.
///
/// Terms: PH-07-023
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WaveError {
    /// A configuration value is invalid (for example, a Courant number above the stability limit).
    InvalidConfig(&'static str),
    /// The input lies outside the domain where the formula is valid (for example, below cutoff).
    OutsideDomain(&'static str),
}

impl std::fmt::Display for WaveError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WaveError::InvalidConfig(m) => write!(f, "invalid configuration: {m}"),
            WaveError::OutsideDomain(m) => write!(f, "outside the domain of validity: {m}"),
        }
    }
}

impl std::error::Error for WaveError {}
