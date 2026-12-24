//! Gas discharges, electrical breakdown and electron emission.
//!
//! The module collects the models of §7 terms PH-07-048..PH-07-055:
//!
//! - [`breakdown`]: Paschen/Townsend gas breakdown, Weibull solid breakdown,
//!   the RLC spark circuit and the ambipolar positive-column mode of a glow;
//! - [`spark`]: deterministic stochastic branching of a spark channel;
//! - [`corona`]: Peek onset field and numerically integrated space-charge-limited
//!   ion drift;
//! - [`arc`]: radial Elenbaas-Heller column with a linearised radiation loss;
//! - [`emission`]: Richardson-Dushman thermionic emission, Fowler-Nordheim field
//!   emission and the secondary-electron yield;
//! - [`spectra`]: representative emission-line spectra for the lab colours.
//!
//! Terms: PH-07-048, PH-07-049, PH-07-050, PH-07-051, PH-07-052, PH-07-053,
//! PH-07-054, PH-07-055

use core::fmt;
use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, P4, Z0};

/// Error of a discharge model.
///
/// Terms: PH-07-048
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DischargeError(pub String);

impl fmt::Display for DischargeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DischargeError {}

pub(crate) fn err(message: impl Into<String>) -> DischargeError {
    DischargeError(message.into())
}

/// Electric field, `M L T^-3 I^-1` (V m^-1).
///
/// Terms: PH-07-048
pub type ElectricField<T = f64> = Quantity<Dim<N1, P1, N3, N1, Z0, Z0, Z0>, T>;
/// Electric potential, `M L^2 T^-3 I^-1` (V).
///
/// Terms: PH-07-048
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;
/// Electric current density, `L^-2 I` (A m^-2).
///
/// Terms: PH-07-053
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;
/// Charge density, `L^-3 T I` (C m^-3).
///
/// Terms: PH-07-049
pub type ChargeDensity<T = f64> = Quantity<Dim<N3, Z0, P1, P1, Z0, Z0, Z0>, T>;
/// Electrical conductivity, `L^-3 M^-1 T^3 I^2` (S m^-1).
///
/// Terms: PH-07-050
pub type Conductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;
/// Thermal conductivity, `L M T^-3 K^-1` (W m^-1 K^-1).
///
/// Terms: PH-07-050
pub type ThermalConductivity<T = f64> = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, T>;
/// Linearised volumetric radiation coefficient, `L^-1 M T^-3 K^-1` (W m^-3 K^-1).
///
/// Terms: PH-07-050
pub type RadiationCoefficient<T = f64> = Quantity<Dim<N1, P1, N3, Z0, N1, Z0, Z0>, T>;
/// Ion mobility, `M^-1 T^2 I` (m^2 V^-1 s^-1).
///
/// Terms: PH-07-049
pub type Mobility<T = f64> = Quantity<Dim<Z0, N1, P2, P1, Z0, Z0, Z0>, T>;
/// Capacitance, `L^-2 M^-1 T^4 I^2` (F).
///
/// Terms: PH-07-051
pub type Capacitance<T = f64> = Quantity<Dim<N2, N1, P4, P2, Z0, Z0, Z0>, T>;
/// Resistance, `L^2 M T^-3 I^-2` (ohm).
///
/// Terms: PH-07-051
pub type Resistance<T = f64> = Quantity<Dim<P2, P1, N3, N2, Z0, Z0, Z0>, T>;
/// Inductance, `L^2 M T^-2 I^-2` (H).
///
/// Terms: PH-07-051
pub type Inductance<T = f64> = Quantity<Dim<P2, P1, N2, N2, Z0, Z0, Z0>, T>;

pub mod arc;
pub mod breakdown;
pub mod corona;
pub mod emission;
pub mod spark;
pub mod spectra;
