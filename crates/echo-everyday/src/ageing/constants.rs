//! Physical constants and atomic masses used by the ageing models.
//!
//! Sources (status of each value against its source text is stated):
//! - Faraday constant, Planck constant, speed of light, Avogadro constant:
//!   SI 2019 exact defining values (BIPM, *SI Brochure* 9th ed.). The decimal
//!   expansions are the exact values of those definitions. Unverified against the
//!   brochure text in this worker's run.
//! - Standard atomic weights of Fe, O, H: IUPAC (2013 abridged table, values to
//!   the given digits). Unverified against the IUPAC page in this worker's run.
//!
//! Material data (density, Tafel slopes, diffusivity, Pilling–Bedworth ratio) are
//! not stored here. Callers pass them as arguments; see `params/` once registered.
//!
//! Terms: PH-27-017

use echo_core::units::Quantity;

use super::units::{Density, FaradayConstant, MolarMass};

/// Faraday constant F = e N_A, C mol⁻¹ (SI 2019, exact definition; unverified text).
///
/// Terms: PH-11-028
pub const FARADAY: FaradayConstant = Quantity::new(96_485.332_12);

/// Planck constant h, J s (SI 2019, exact; unverified text).
///
/// Terms: PH-27-018
pub const PLANCK: f64 = 6.626_070_15e-34;

/// Speed of light in vacuum c, m s⁻¹ (SI, exact; unverified text).
///
/// Terms: PH-27-018
pub const SPEED_OF_LIGHT: f64 = 299_792_458.0;

/// Avogadro constant N_A, mol⁻¹ (SI 2019, exact; unverified text).
///
/// Terms: PH-27-018
pub const AVOGADRO: f64 = 6.022_140_76e23;

/// Natural logarithm of 10, used to convert a decadic absorptivity to a natural one.
///
/// Terms: PH-27-018
pub const LN_10: f64 = core::f64::consts::LN_10;

/// Molar mass of iron, kg mol⁻¹ (IUPAC standard atomic weight 55.845, unverified text).
///
/// Terms: PH-27-017
pub const MOLAR_MASS_FE: MolarMass = Quantity::new(0.055_845);

/// Molar mass of oxygen (O₂), kg mol⁻¹ (IUPAC atomic weight 15.999 × 2, unverified text).
///
/// Terms: PH-27-017
pub const MOLAR_MASS_O2: MolarMass = Quantity::new(0.031_998);

/// Molar mass of water, kg mol⁻¹ (H 1.008, O 15.999; unverified text).
///
/// Terms: PH-27-017
pub const MOLAR_MASS_H2O: MolarMass = Quantity::new(0.018_015);

/// Molar mass of iron(II) hydroxide Fe(OH)₂, kg mol⁻¹ (Fe 55.845, O 15.999, H 1.008; unverified text).
///
/// Terms: PH-27-017
pub const MOLAR_MASS_FE_OH2: MolarMass = Quantity::new(0.089_859);

/// Density of metallic iron, kg m⁻³ (CRC Handbook, value 7874; the edition is unverified).
///
/// Terms: PH-27-017
pub const DENSITY_FE: Density = Quantity::new(7874.0);
