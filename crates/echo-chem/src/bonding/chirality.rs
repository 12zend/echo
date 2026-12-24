//! Chirality: optical rotation (Biot's law) and rotatory dispersion.
//!
//! `α = [α] l c` with specific rotation `[α]`, path length `l` and mass concentration `c`.
//! SI units: `[α]` in rad m² kg⁻¹, `l` in m, `c` in kg m⁻³. The legacy unit
//! deg dm⁻¹ (g mL⁻¹)⁻¹ equals `π / 18000` rad m² kg⁻¹. Enantiomers have opposite signs and
//! a racemic mixture has zero rotation. A simple Drude rotatory dispersion
//! `[α](λ) = [α]_D (λ_D / λ)²` gives the wavelength dependence used for the polariscope
//! image (Biot; Drude; unverified text).
//!
//! Sucrose `[α]_D²⁰ = +66.5` deg dm⁻¹ (g mL⁻¹)⁻¹ (CRC Handbook; unverified text).
//!
//! Terms: PH-11-060

use super::{BondingResult, SpecificRotation, finite, non_negative, positive};
use echo_core::units::{Density, Dimensionless, Length};

/// Sodium D-line wavelength, m (589.3 nm).
///
/// Terms: PH-11-060
pub const SODIUM_D_WAVELENGTH: f64 = 589.3e-9;

/// Converts legacy specific rotation deg dm⁻¹ (g mL⁻¹)⁻¹ to SI rad m² kg⁻¹.
///
/// # Errors
///
/// Returns an error for a non-finite value.
///
/// Terms: PH-11-060
pub fn specific_rotation_from_legacy(legacy: f64) -> BondingResult<SpecificRotation> {
    let v = finite(legacy, "specific rotation must be finite")?;
    Ok(SpecificRotation::new(v * std::f64::consts::PI / 18_000.0))
}

/// Identity of a chiral solute.
///
/// Terms: PH-11-060
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Handedness {
    /// Dextrorotatory enantiomer (positive rotation).
    Dextrorotatory,
    /// Levorotatory enantiomer (negative rotation).
    Levorotatory,
    /// Equal mixture of both enantiomers (zero rotation).
    Racemic,
}

impl Handedness {
    /// Sign multiplying the specific rotation (+1, −1, 0).
    ///
    /// Terms: PH-11-060
    #[must_use]
    pub fn sign(self) -> f64 {
        match self {
            Self::Dextrorotatory => 1.0,
            Self::Levorotatory => -1.0,
            Self::Racemic => 0.0,
        }
    }
}

/// Biot rotation angle `α = [α] l c`, rad (stored in a dimensionless quantity).
///
/// # Errors
///
/// Returns an error for negative/non-finite path or concentration, or non-finite rotation.
///
/// Terms: PH-11-060
pub fn biot_rotation(
    specific_rotation: SpecificRotation,
    path: Length,
    concentration: Density,
) -> BondingResult<Dimensionless> {
    let s = finite(
        specific_rotation.value(),
        "specific rotation must be finite",
    )?;
    let l = non_negative(path.value(), "path length must be non-negative")?;
    let c = non_negative(concentration.value(), "concentration must be non-negative")?;
    Ok(Dimensionless::new(s * l * c))
}

/// Optical rotation of a given enantiomer or racemate, rad.
///
/// # Errors
///
/// Propagates [`biot_rotation`] errors.
///
/// Terms: PH-11-060
pub fn rotation_of(
    specific_rotation: SpecificRotation,
    path: Length,
    concentration: Density,
    handedness: Handedness,
) -> BondingResult<Dimensionless> {
    let alpha = biot_rotation(specific_rotation, path, concentration)?;
    Ok(Dimensionless::new(alpha.value() * handedness.sign()))
}

/// Drude rotatory dispersion: `[α](λ) = [α](λ_ref) (λ_ref / λ)²`.
///
/// # Errors
///
/// Returns an error for non-positive/non-finite wavelengths.
///
/// Terms: PH-11-060
pub fn rotatory_dispersion(
    specific_reference: SpecificRotation,
    wavelength: Length,
    reference_wavelength: Length,
) -> BondingResult<SpecificRotation> {
    let s = finite(
        specific_reference.value(),
        "specific rotation must be finite",
    )?;
    let lambda = positive(wavelength.value(), "wavelength must be positive")?;
    let lambda_ref = positive(
        reference_wavelength.value(),
        "reference wavelength must be positive",
    )?;
    let ratio = lambda_ref / lambda;
    Ok(SpecificRotation::new(s * ratio * ratio))
}
