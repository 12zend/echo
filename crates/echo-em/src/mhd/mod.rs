//! Magnetohydrodynamics, reconnection, pinch, plasma instability, magnetic
//! confinement and cold-plasma ionization.
//!
//! Scope (textbook forms; editions unverified):
//! - 1D ideal/resistive MHD solver (linear Alfvén wave, resistive diffusion and
//!   the Brio–Wu shock tube) (PH-21-007);
//! - Sweet–Parker and plasmoid-regime reconnection rates (PH-21-009);
//! - uniform-current Z-pinch field and pressure balance (PH-21-010);
//! - Rayleigh–Taylor growth with magnetic tension (PH-21-011);
//! - single-particle gyration, E×B drift (PH-21-012);
//! - cold-plasma Saha ionization and detailed-balance rate equation (PH-21-014).
//!
//! Terms: PH-21-007, PH-21-009, PH-21-010, PH-21-011, PH-21-012, PH-21-014

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, Z0};

pub mod cold_plasma;
pub mod confinement;
pub mod ideal;
pub mod instability;
pub mod pinch;
pub mod reconnection;

/// Error of an MHD model evaluation.
///
/// Terms: PH-21-007
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MhdError {
    /// A physical input is invalid.
    InvalidInput(&'static str),
    /// The state is outside the model's domain of validity.
    OutsideDomain(&'static str),
    /// A numerical step failed (e.g. negative density or pressure).
    Numerical(&'static str),
}

impl fmt::Display for MhdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(what) => write!(f, "invalid MHD input: {what}"),
            Self::OutsideDomain(what) => write!(f, "outside MHD model domain: {what}"),
            Self::Numerical(what) => write!(f, "MHD numerical failure: {what}"),
        }
    }
}

impl std::error::Error for MhdError {}

/// Electrical conductivity, `L^-3 M^-1 T^3 I^2` (S m^-1).
///
/// Terms: PH-21-007
pub type ElectricalConductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;
/// Current density, `L^-2 I` (A m^-2).
///
/// Terms: PH-21-010
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;
