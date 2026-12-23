//! Physical constants and the reference state for electrochemistry.
//!
//! Sources (values not yet checked against the source text are marked "unverified"):
//! - Faraday constant, gas constant, elementary charge, Boltzmann and Avogadro
//!   constants: SI 2019 exact defining values (BIPM, *SI Brochure* 9th ed.).
//!   The numerical values below are the exact decimal expansions of these
//!   definitions. Unverified against the brochure text in this worker's run.
//! - Vacuum permittivity: CODATA 2018 recommended value. Unverified.
//! - Standard pressure p° = 1 bar = 1 × 10⁵ Pa (IUPAC standard state). Unverified.
//!
//! Terms: PH-24-002

use echo_core::units::{Quantity, Temperature};

use super::units::{FaradayConstant, GasConstant};

/// Faraday constant F = e N_A, C mol⁻¹ (SI 2019, exact definition; unverified text).
///
/// Terms: PH-24-002
pub const FARADAY: FaradayConstant = Quantity::new(96_485.332_12);

/// Molar gas constant R = k_B N_A, J mol⁻¹ K⁻¹ (SI 2019, exact definition; unverified text).
///
/// Terms: PH-24-002
pub const GAS_CONSTANT: GasConstant = Quantity::new(8.314_462_618);

/// Elementary charge e, C (SI 2019, exact; unverified text).
///
/// Terms: PH-24-010
pub const ELEMENTARY_CHARGE: f64 = 1.602_176_634e-19;

/// Boltzmann constant k_B, J K⁻¹ (SI 2019, exact; unverified text).
///
/// Terms: PH-24-010
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Avogadro constant N_A, mol⁻¹ (SI 2019, exact; unverified text).
///
/// Terms: PH-24-010
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// Vacuum permittivity ε₀, F m⁻¹ (CODATA 2018 recommended value; unverified text).
///
/// Terms: PH-24-010
pub const VACUUM_PERMITTIVITY: f64 = 8.854_187_812_8e-12;

/// Standard pressure p° = 1 bar, Pa (IUPAC; unverified text).
///
/// Terms: PH-24-008
pub const STANDARD_PRESSURE: f64 = 1.0e5;

/// Reference temperature 298.15 K (25 °C), the value used in the cards.
///
/// Terms: PH-24-002
pub const REFERENCE_TEMPERATURE: Temperature = Quantity::new(298.15);

/// Returns RT/F in volts for the given temperature.
///
/// This is the thermal voltage used in Nernst and Butler–Volmer expressions.
///
/// Terms: PH-24-002
#[must_use]
pub fn thermal_voltage(t: Temperature) -> super::units::Voltage {
    Quantity::new(GAS_CONSTANT.value() * t.value() / FARADAY.value())
}
