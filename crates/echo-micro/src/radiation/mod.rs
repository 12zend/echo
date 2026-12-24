//! Radioactive decay, nuclear radiation and electromagnetic interaction models.
//!
//! The models are phenomenological and limited to what is needed for observation
//! and verification (cards PH-02-023..053). Public quantities use `echo_core::units`
//! where an alias exists; quantities without an alias (for example stopping power
//! or mass thickness) are SI `f64` values documented at each item.
//!
//! Terms: PH-02-023, PH-02-024, PH-02-025, PH-02-026, PH-02-030, PH-02-040,
//! PH-02-041, PH-02-047, PH-02-048, PH-02-049, PH-02-050, PH-02-051, PH-02-052,
//! PH-02-053

pub mod air_shower;
pub mod alpha;
pub mod beta;
pub mod bremsstrahlung;
pub mod compton;
pub mod decay;
pub mod electron_capture;
pub mod gamma;
pub mod internal_conversion;
pub mod neutrino;
pub mod photoelectric;
pub mod stopping;

use echo_core::units::{Mass, Velocity};

/// Speed of light in vacuum (m s^-1), SI 2019 exact value.
///
/// Terms: PH-02-024, PH-02-025, PH-02-026, PH-02-049
pub const SPEED_OF_LIGHT: Velocity = Velocity::new(299_792_458.0);

/// Planck constant (J s), SI 2019 exact value.
///
/// Terms: PH-02-026, PH-02-048, PH-02-049
pub const PLANCK: f64 = 6.626_070_15e-34;

/// Reduced Planck constant (J s), CODATA 2022 derived value h / 2π.
///
/// Terms: PH-02-026, PH-02-048
pub const HBAR: f64 = 1.054_571_817_646_156e-34;

/// Elementary charge (C), SI 2019 exact value (eV <-> J conversion).
///
/// Terms: PH-02-026, PH-02-048, PH-02-049
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;

/// Electron mass (kg), CODATA 2022.
///
/// Terms: PH-02-025, PH-02-049, PH-02-051
pub const ELECTRON_MASS: Mass = Mass::new(9.109_383_713_9e-31);

/// Proton mass (kg), CODATA 2022.
///
/// Terms: PH-02-051
pub const PROTON_MASS: Mass = Mass::new(1.672_621_925_95e-27);

/// Unified atomic mass unit (kg), CODATA 2022.
///
/// Terms: PH-02-024, PH-02-026
pub const ATOMIC_MASS_UNIT: Mass = Mass::new(1.660_539_066_60e-27);

/// Avogadro constant (mol^-1), SI 2019 exact value.
///
/// Terms: PH-02-051
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// Fine-structure constant (dimensionless), CODATA 2022.
///
/// Terms: PH-02-049, PH-02-051
pub const FINE_STRUCTURE: f64 = 7.297_352_564_3e-3;

/// One MeV in joules (J).
///
/// Terms: PH-02-024, PH-02-025, PH-02-026, PH-02-048, PH-02-049, PH-02-050, PH-02-051
pub const MEV_IN_J: f64 = 1.602_176_634e-13;

/// Classical electron radius r_e = α ħ / (m_e c) (m).
///
/// Terms: PH-02-049, PH-02-051
pub fn classical_electron_radius() -> f64 {
    FINE_STRUCTURE * HBAR / (ELECTRON_MASS.value() * SPEED_OF_LIGHT.value())
}
