//! Chemical bonding, intermolecular forces, solvation, polymorphism, isotope effects and
//! chirality.
//!
//! The models are textbook-level: Morse and harmonic bond potentials (H2), ionic
//! Coulomb + Born–Landé lattice energy and a Madelung sum, a second-moment (Gupta/Cleri–Rosato)
//! metal potential for fcc copper, a hydrogen-bond Morse well, Lennard-Jones dispersion,
//! the Born solvation energy, classical nucleation theory for polymorphs, the zero-point
//! energy isotope effect (simple exponential and harmonic partition function ratio) and
//! Biot's law for optical rotation.
//!
//! Physical constants below are the SI 2019 defining values or CODATA 2018 recommended values;
//! the text of the sources was not opened in this worker's run (marked "unverified" in the
//! per-model notes and in `params/chem/bonding.toml`).
//!
//! Terms: PH-11-001, PH-11-002, PH-11-003, PH-11-004, PH-11-005, PH-11-006, PH-11-017,
//! PH-11-057, PH-11-058, PH-11-060

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, P1, P2, Z0};

pub mod chirality;
pub mod hydrogen_bond;
pub mod ionic;
pub mod isotope;
pub mod lennard_jones;
pub mod metal;
pub mod molecular_orbital;
pub mod morse;
pub mod polymorph;
pub mod solvation;

/// Boltzmann constant k_B, J K⁻¹ (SI 2019 defining value; unverified text).
///
/// Terms: PH-11-001
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Avogadro constant N_A, mol⁻¹ (SI 2019 defining value; unverified text).
///
/// Terms: PH-11-001
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// Planck constant h, J s (SI 2019 defining value; unverified text).
///
/// Terms: PH-11-058
pub const PLANCK: f64 = 6.626_070_15e-34;

/// Speed of light in vacuum c, m s⁻¹ (SI defining value; unverified text).
///
/// Terms: PH-11-058
pub const LIGHT_SPEED: f64 = 299_792_458.0;

/// Elementary charge e, C (SI 2019 defining value; unverified text).
///
/// Terms: PH-11-003
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;

/// Vacuum electric permittivity ε₀, F m⁻¹ (CODATA 2018; unverified text).
///
/// Terms: PH-11-003, PH-11-017
pub const VACUUM_PERMITTIVITY: f64 = 8.854_187_812_8e-12;

/// Atomic mass unit u, kg (CODATA 2018; unverified text).
///
/// Terms: PH-11-002
pub const ATOMIC_MASS_UNIT: f64 = 1.660_539_066_60e-27;

/// Molar gas constant R = k_B N_A, J mol⁻¹ K⁻¹.
///
/// Terms: PH-11-058
pub const GAS_CONSTANT: f64 = BOLTZMANN * AVOGADRO;

/// Coulomb constant k_e = 1/(4π ε₀), N m² C⁻².
///
/// Terms: PH-11-003
pub fn coulomb_constant() -> f64 {
    1.0 / (4.0 * std::f64::consts::PI * VACUUM_PERMITTIVITY)
}

/// Molar energy, J mol⁻¹ (M L² T⁻² N⁻¹).
///
/// Terms: PH-11-005, PH-11-017, PH-11-057, PH-11-058
pub type MolarEnergy = Quantity<Dim<P2, P1, N2, Z0, Z0, N1, Z0>, f64>;

/// Molar entropy, J mol⁻¹ K⁻¹ (M L² T⁻² Θ⁻¹ N⁻¹).
///
/// Terms: PH-11-057
pub type MolarEntropy = Quantity<Dim<P2, P1, N2, Z0, N1, N1, Z0>, f64>;

/// Surface (interface) energy, J m⁻² (M T⁻²).
///
/// Terms: PH-11-057
pub type SurfaceTension = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, f64>;

/// Specific optical rotation, rad m² kg⁻¹ (L² M⁻¹).
///
/// Terms: PH-11-060
pub type SpecificRotation = Quantity<Dim<P2, N1, Z0, Z0, Z0, Z0, Z0>, f64>;

/// Molar concentration, mol m⁻³ (L⁻³ N).
///
/// Terms: PH-11-057
pub type MolarConcentration = Quantity<Dim<typenum::consts::N3, Z0, Z0, Z0, Z0, P1, Z0>, f64>;

/// Error of a bonding model.
///
/// Terms: PH-11-001
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BondingError {
    /// An input was outside the domain of the model.
    InvalidInput(&'static str),
}

impl fmt::Display for BondingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(message) => f.write_str(message),
        }
    }
}

impl std::error::Error for BondingError {}

/// Result of a bonding model.
///
/// Terms: PH-11-001
pub type BondingResult<T> = Result<T, BondingError>;

/// Requires a finite strictly positive value.
pub(crate) fn positive(value: f64, message: &'static str) -> BondingResult<f64> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(BondingError::InvalidInput(message))
    }
}

/// Requires a finite non-negative value.
pub(crate) fn non_negative(value: f64, message: &'static str) -> BondingResult<f64> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(BondingError::InvalidInput(message))
    }
}

/// Requires a finite value.
pub(crate) fn finite(value: f64, message: &'static str) -> BondingResult<f64> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(BondingError::InvalidInput(message))
    }
}

/// Converts molar energy (J mol⁻¹) to energy per molecule (J).
///
/// Terms: PH-11-002
pub fn molar_to_molecular(j_per_mol: f64) -> f64 {
    j_per_mol / AVOGADRO
}

/// Converts energy per molecule (J) to molar energy (kJ mol⁻¹).
///
/// Terms: PH-11-002
pub fn molecular_to_kj_per_mol(j: f64) -> f64 {
    j * AVOGADRO / 1000.0
}
