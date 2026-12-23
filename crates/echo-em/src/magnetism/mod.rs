//! Magnetostatics, magnetic materials, hysteresis and magnetically driven forces.
//!
//! Scope: fields of permanent magnets and currents, dipole interactions, the thermal
//! response of paramagnets, ferro- and antiferromagnets in mean field, Jiles-Atherton
//! hysteresis, the Hall effect in the single-carrier Drude model, diamagnetic levitation
//! and the linear Rosensweig instability of a ferrofluid surface.
//!
//! Public APIs use SI quantities from `echo_core::units`; internal arithmetic is `f64`.
//! Constants are the CODATA/SI values in `crate::plasma::constants` plus the Bohr magneton
//! and Avogadro constant listed in [`constants`].
//!
//! References (textbook forms; page/version unverified unless stated in a doc comment):
//! - Jackson, *Classical Electrodynamics*, 3rd ed., Wiley, 1999 (dipole fields, forces).
//! - Ashcroft & Mermin, *Solid State Physics*, 1976 (Drude Hall coefficient).
//! - Jiles & Atherton, *J. Magn. Magn. Mater.* 61 (1986) 48-60 (hysteresis model).
//! - Cowley & Rosensweig, *J. Fluid Mech.* 30 (1967) 671 (ferrofluid instability).
//!
//! Terms: PH-07-012, PH-07-017, PH-07-018, PH-07-019, PH-07-020, PH-07-021, PH-07-022,
//! PH-07-034, PH-07-039, PH-07-046, PH-07-063, PH-07-071

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, N4, P1, P2, P3, P4, Z0};

pub mod dipole;
pub mod ferrofluid;
pub mod hysteresis;
pub mod levitation;
pub mod magnet;
pub mod magnetostriction;
pub mod thermal;
pub mod transport;

/// Magnetic flux density `B`, `M T^-2 I^-1` (T = kg A^-1 s^-2).
///
/// Terms: PH-07-012
pub type MagneticFluxDensity<T = f64> = Quantity<Dim<Z0, P1, N2, N1, Z0, Z0, Z0>, T>;

/// Magnetic field strength `H`, `L^-1 I` (A m^-1).
///
/// Terms: PH-07-012
pub type MagneticFieldStrength<T = f64> = Quantity<Dim<N1, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Magnetization `M`, `L^-1 I` (A m^-1).
///
/// Terms: PH-07-017
pub type Magnetization<T = f64> = Quantity<Dim<N1, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Magnetic dipole moment `m`, `L^2 I` (A m^2).
///
/// Terms: PH-07-012
pub type MagneticDipoleMoment<T = f64> = Quantity<Dim<P2, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Magnetic flux `Phi`, `L^2 M T^-2 I^-1` (Wb).
///
/// Terms: PH-07-012
pub type MagneticFlux<T = f64> = Quantity<Dim<P2, P1, N2, N1, Z0, Z0, Z0>, T>;

/// Energy density, `L^-1 M T^-2` (J m^-3).
///
/// Terms: PH-07-022
pub type EnergyDensity<T = f64> = Quantity<Dim<N1, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Magnetic field gradient `dB/dz`, `L^-1 M T^-2 I^-1` (T m^-1).
///
/// Terms: PH-07-063
pub type MagneticFieldGradient<T = f64> = Quantity<Dim<N1, P1, N2, N1, Z0, Z0, Z0>, T>;

/// Gradient of `B^2`, `L^-1 M^2 T^-4 I^-2` (T^2 m^-1).
///
/// Terms: PH-07-063
pub type B2Gradient<T = f64> = Quantity<Dim<N1, P2, N4, N2, Z0, Z0, Z0>, T>;

/// Hall coefficient `R_H`, `L^3 T^-1 I^-1` (m^3 C^-1).
///
/// Terms: PH-07-039
pub type HallCoefficient<T = f64> = Quantity<Dim<P3, Z0, N1, N1, Z0, Z0, Z0>, T>;

/// Voltage, `L^2 M T^-3 I^-1` (V).
///
/// Terms: PH-07-039
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Electrical conductivity `sigma`, `L^-3 M^-1 T^3 I^2` (S m^-1).
///
/// Terms: PH-07-039
pub type ElectricalConductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;

/// Electrical resistivity `rho`, `L^3 M T^-3 I^-2` (ohm m).
///
/// Terms: PH-07-039
pub type ElectricalResistivity<T = f64> = Quantity<Dim<P3, P1, N3, N2, Z0, Z0, Z0>, T>;

/// Squared angular frequency, `T^-2` (rad^2 s^-2).
///
/// Terms: PH-07-071
pub type AngularFrequencySquared<T = f64> = Quantity<Dim<Z0, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Surface tension, `M T^-2` (N m^-1).
///
/// Terms: PH-07-071
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Energy moment `L^2 M T^-2` (J) used for torque, `N m`.
///
/// Terms: PH-07-034
pub type Torque<T = f64> = Quantity<Dim<P2, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Additional length alias used by magnet shapes.
///
/// Terms: PH-07-012
pub type Length<T = f64> = Quantity<Dim<P1, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Fourth power of length, used only in intermediate conversions.
///
/// Terms: PH-07-063
pub type Length4<T = f64> = Quantity<Dim<P4, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Source constants used by the magnetism modules.
///
/// `MU_0_2018` is the CODATA 2018 value quoted in the cards; the numerical difference
/// from the CODATA 2022 value used by the plasma constants is below `1e-8` relative.
///
/// Terms: PH-07-012, PH-07-017, PH-07-063, PH-07-071
pub mod constants {
    /// Bohr magneton, J T^-1 (CODATA 2018, Tiesinga et al. 2021; version unverified).
    pub const BOHR_MAGNETON: f64 = 9.2740100783e-24;
    /// Avogadro constant, mol^-1 (exact SI 2019 definition).
    pub const AVOGADRO: f64 = 6.02214076e23;
    /// Vacuum permeability from the cards, N A^-2 (CODATA 2018; version unverified).
    pub const MU_0_CARD: f64 = 1.25663706212e-6;
}

/// Errors returned by the magnetism modules when inputs fall outside the model range.
///
/// Terms: PH-07-012
#[derive(Debug, Clone, PartialEq)]
pub enum MagnetismError {
    /// Two points coincide where a field or force is singular.
    ZeroSeparation,
    /// A material or geometry parameter is outside its valid range.
    InvalidParameter(&'static str),
    /// The requested equilibrium or root does not exist in the given range.
    NoEquilibrium,
    /// A solver did not converge.
    NoConvergence,
}

impl fmt::Display for MagnetismError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroSeparation => write!(f, "zero separation"),
            Self::InvalidParameter(name) => write!(f, "invalid parameter: {name}"),
            Self::NoEquilibrium => write!(f, "no equilibrium in the bracket"),
            Self::NoConvergence => write!(f, "iteration did not converge"),
        }
    }
}

impl std::error::Error for MagnetismError {}

/// Returns true for a finite, strictly positive value.
pub(crate) fn positive(x: f64) -> bool {
    x > 0.0 && x.is_finite()
}

/// Returns true for a finite, non-negative value.
pub(crate) fn nonnegative(x: f64) -> bool {
    x >= 0.0 && x.is_finite()
}

/// Returns true for a finite, strictly negative value.
pub(crate) fn negative(x: f64) -> bool {
    x < 0.0 && x.is_finite()
}

pub(crate) fn ensure_finite(value: f64, name: &'static str) -> Result<(), MagnetismError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(MagnetismError::InvalidParameter(name))
    }
}
