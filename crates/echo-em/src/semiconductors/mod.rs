//! Semiconductor conduction, quantum and magnetotransport, tunnel junctions and pn junctions.
//!
//! Scope (textbook models; edition/page of the references to be confirmed):
//! - conduction: mass-action law and charge neutrality for electrons and holes, with
//!   the temperature scaling of the intrinsic density of silicon (PH-07-009);
//! - quantum Hall plateaus and Landau levels (PH-07-040);
//! - anisotropic and two-carrier low-field magnetoresistance (PH-07-041);
//! - Julliere tunnel magnetoresistance (PH-07-042);
//! - ideal diode rectification (PH-07-056), photovoltaic current and open-circuit
//!   voltage (PH-07-057), and Miller avalanche multiplication (PH-07-058).
//!
//! Sources: Sze, *Physics of Semiconductor Devices*; von Klitzing, Dorda & Pepper,
//! Phys. Rev. Lett. 45, 494 (1980); Julliere, Phys. Lett. A 54, 225 (1975);
//! Shockley (1949); Miller (1955); Chynoweth (1958). Volumes and editions are
//! unverified unless stated in a function's doc comment.
//!
//! Terms: PH-07-009, PH-07-040, PH-07-041, PH-07-042, PH-07-056, PH-07-057, PH-07-058

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, Z0};

pub mod conduction;
pub mod junction;
pub mod magnetotransport;

/// Elementary charge in coulombs (SI 2019 exact value).
///
/// Terms: PH-07-009
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;
/// Boltzmann constant in J K^-1 (SI 2019 exact value).
///
/// Terms: PH-07-009
pub const BOLTZMANN: f64 = 1.380_649e-23;
/// Planck constant in J s (SI 2019 exact value).
///
/// Terms: PH-07-040
pub const PLANCK: f64 = 6.626_070_15e-34;
/// Reduced Planck constant in J s (h / 2 pi).
///
/// Terms: PH-07-040
pub const HBAR: f64 = 1.054_571_817_646_156e-34;
/// Electron rest mass in kg (CODATA 2022).
///
/// Terms: PH-07-040
pub const ELECTRON_MASS: f64 = 9.109_383_713_9e-31;
/// Speed of light in m s^-1 (SI 2019 exact value).
///
/// Terms: PH-07-057
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;
/// Silicon bandgap at 300 K in J (1.12 eV; Sze, unverified edition).
///
/// Terms: PH-07-009
pub const SILICON_BANDGAP_J: f64 = 1.12 * ELEMENTARY_CHARGE;
/// Intrinsic carrier density of silicon at 300 K in m^-3 (1.0e10 cm^-3).
///
/// Terms: PH-07-009
pub const SILICON_INTRINSIC_DENSITY_300K: f64 = 1.0e16;
/// Electron mobility of low-doped silicon at 300 K in m^2 V^-1 s^-1.
///
/// Terms: PH-07-009
pub const SILICON_ELECTRON_MOBILITY: f64 = 0.14;
/// Hole mobility of low-doped silicon at 300 K in m^2 V^-1 s^-1.
///
/// Terms: PH-07-009
pub const SILICON_HOLE_MOBILITY: f64 = 0.045;

/// Error of a semiconductor model evaluation.
///
/// Terms: PH-07-009
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SemiconductorError {
    /// A physical input is non-positive, non-finite or otherwise invalid.
    InvalidInput(&'static str),
    /// The input is outside the model's domain of validity.
    OutsideDomain(&'static str),
}

impl fmt::Display for SemiconductorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(what) => write!(f, "invalid semiconductor input: {what}"),
            Self::OutsideDomain(what) => write!(f, "outside semiconductor model domain: {what}"),
        }
    }
}

impl std::error::Error for SemiconductorError {}

/// Carrier density, `L^-3` (m^-3).
///
/// Terms: PH-07-009
pub type CarrierDensity<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, Z0, Z0>, T>;
/// Sheet carrier density, `L^-2` (m^-2).
///
/// Terms: PH-07-040
pub type SheetDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, Z0, Z0, Z0, Z0>, T>;
/// Carrier mobility, `M^-1 T^2 I` (m^2 V^-1 s^-1).
///
/// Terms: PH-07-009
pub type Mobility<T = f64> = Quantity<Dim<Z0, N1, P2, P1, Z0, Z0, Z0>, T>;
/// Electrical conductivity, `L^-3 M^-1 T^3 I^2` (S m^-1).
///
/// Terms: PH-07-009
pub type Conductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;
/// Electrical resistivity, `L^3 M T^-3 I^-2` (ohm m).
///
/// Terms: PH-07-041
pub type Resistivity<T = f64> = Quantity<Dim<P3, P1, N3, N2, Z0, Z0, Z0>, T>;
/// Resistance, `L^2 M T^-3 I^-2` (ohm).
///
/// Terms: PH-07-040
pub type Resistance<T = f64> = Quantity<Dim<P2, P1, N3, N2, Z0, Z0, Z0>, T>;
/// Voltage, `L^2 M T^-3 I^-1` (V).
///
/// Terms: PH-07-056
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;
/// Current density, `L^-2 I` (A m^-2).
///
/// Terms: PH-07-057
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;
/// Magnetic flux density, `M T^-2 I^-1` (T).
///
/// Terms: PH-07-040
pub type MagneticFluxDensity<T = f64> = Quantity<Dim<Z0, P1, N2, N1, Z0, Z0, Z0>, T>;
/// Electric field strength, `L M T^-3 I^-1` (V m^-1).
///
/// Terms: PH-07-058
pub type ElectricField<T = f64> = Quantity<Dim<P1, P1, N3, N1, Z0, Z0, Z0>, T>;
