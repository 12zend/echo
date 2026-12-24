//! Superconducting currents, electromagnetic radiation, shielding, magnetic loss,
//! absorption, magnetic domains, spin waves and electrorheological fluids.
//!
//! Scope (textbook forms; referenced editions and pages unverified unless stated):
//! - London penetration depth, Meissner screening, Josephson effects and the RCSJ
//!   junction (PH-07-010, PH-07-061, PH-07-062);
//! - Larmor and Liénard radiation and the dipole radiation pattern (PH-07-024);
//! - plane-wave shielding and slab transmission (PH-07-027);
//! - Debye magnetic loss and power dissipation (PH-07-029);
//! - complex propagation and absorption in a lossy medium (PH-07-030);
//! - Bloch domain walls and Barkhausen jumps (PH-07-059, PH-07-060);
//! - exchange spin waves and Gilbert-damped LLG precession (PH-07-064);
//! - Bingham flow and ER/MR yield stress (PH-07-070).
//!
//! Terms: PH-07-010, PH-07-024, PH-07-027, PH-07-029, PH-07-030, PH-07-059,
//! PH-07-060, PH-07-061, PH-07-062, PH-07-064, PH-07-070

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, P4, Z0};

pub mod domains;
pub mod em_waves;
pub mod radiation;
pub mod rheology;
pub mod spin_wave;
pub mod superconductivity;

/// Error of a magnetic-media model evaluation.
///
/// Terms: PH-07-010
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MagneticMediaError {
    /// A physical input is invalid (non-positive, non-finite, or inconsistent).
    InvalidInput(&'static str),
    /// The input is outside the model's domain of validity.
    OutsideDomain(&'static str),
}

impl fmt::Display for MagneticMediaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(what) => write!(f, "invalid magnetic-media input: {what}"),
            Self::OutsideDomain(what) => write!(f, "outside magnetic-media model domain: {what}"),
        }
    }
}

impl std::error::Error for MagneticMediaError {}

/// Magnetic flux density, `M T^-2 I^-1` (T).
///
/// Terms: PH-07-061
pub type MagneticFluxDensity<T = f64> = Quantity<Dim<Z0, P1, N2, N1, Z0, Z0, Z0>, T>;
/// Magnetic field strength, `L^-1 I` (A m^-1).
///
/// Terms: PH-07-070
pub type MagneticFieldStrength<T = f64> = Quantity<Dim<N1, Z0, Z0, P1, Z0, Z0, Z0>, T>;
/// Electrical conductivity, `L^-3 M^-1 T^3 I^2` (S m^-1).
///
/// Terms: PH-07-027
pub type ElectricalConductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;
/// Resistance, `L^2 M T^-3 I^-2` (ohm).
///
/// Terms: PH-07-027
pub type Resistance<T = f64> = Quantity<Dim<P2, P1, N3, N2, Z0, Z0, Z0>, T>;
/// Voltage, `L^2 M T^-3 I^-1` (V).
///
/// Terms: PH-07-062
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;
/// Capacitance, `L^-2 M^-1 T^4 I^2` (F).
///
/// Terms: PH-07-062
pub type Capacitance<T = f64> = Quantity<Dim<N2, N1, P4, P2, Z0, Z0, Z0>, T>;
/// Exchange stiffness `A`, `L^1 M^1 T^-2` (J m^-1).
///
/// Terms: PH-07-059
pub type ExchangeStiffness<T = f64> = Quantity<Dim<P1, P1, N2, Z0, Z0, Z0, Z0>, T>;
/// Uniaxial anisotropy constant `K`, `L^-1 M^1 T^-2` (J m^-3).
///
/// Terms: PH-07-059
pub type AnisotropyConstant<T = f64> = Quantity<Dim<N1, P1, N2, Z0, Z0, Z0, Z0>, T>;
/// Energy density, `L^-1 M T^-2` (J m^-3).
///
/// Terms: PH-07-059
pub type EnergyDensity<T = f64> = Quantity<Dim<N1, P1, N2, Z0, Z0, Z0, Z0>, T>;
/// Power density, `L^-1 M T^-3` (W m^-3).
///
/// Terms: PH-07-029
pub type PowerDensity<T = f64> = Quantity<Dim<N1, P1, N3, Z0, Z0, Z0, Z0>, T>;
/// Saturation magnetization `M_s`, `L^-1 I` (A m^-1).
///
/// Terms: PH-07-064
pub type SaturationMagnetization<T = f64> = Quantity<Dim<N1, Z0, Z0, P1, Z0, Z0, Z0>, T>;
/// Dynamic viscosity, `L^-1 M T^-1` (Pa s).
///
/// Terms: PH-07-070
pub type Viscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;
/// Inverse length, `L^-1` (m^-1).
///
/// Terms: PH-07-027
pub type InverseLength<T = f64> = Quantity<Dim<N1, Z0, Z0, Z0, Z0, Z0, Z0>, T>;
/// Surface energy density, kept as `N m^-1` (J m^-2 = N m^-1? use energy density).
///
/// Terms: PH-07-059
pub type WallEnergy<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;
