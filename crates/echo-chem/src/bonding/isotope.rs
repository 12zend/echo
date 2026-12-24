//! Kinetic isotope effect from zero-point energy differences.
//!
//! Zero-point energy of one vibrational mode: `E_ZPE = ½ h c ν̃` per molecule
//! (`½ h c N_A ν̃` per mole). In the simple transition-state picture (no transition-state
//! vibrations) `k_H / k_D = exp((E_ZPE,H − E_ZPE,D) / (R T))` (Bigeleisen & Mayer 1947,
//! simplified; unverified text). The harmonic partition-function ratio adds the thermal
//! excitation factor `(1 − e^{-u_H}) / (1 − e^{-u_D})` with `u = h c ν̃ / (k_B T)`.
//!
//! For C–H / C–D stretching at 2900 / 2100 cm⁻¹ the zero-point difference is 4.79 kJ mol⁻¹
//! and the room-temperature simple ratio is about 6.9, inside the measured 6–7 range for
//! C–H bond cleavage (card PH-11-058; unverified text).
//!
//! Terms: PH-11-058

use super::{
    AVOGADRO, BOLTZMANN, BondingResult, GAS_CONSTANT, LIGHT_SPEED, MolarEnergy, PLANCK, positive,
};
use echo_core::units::{Dimensionless, InverseLength, Temperature};

/// Zero-point energy of one vibrational mode, J mol⁻¹.
///
/// `E_ZPE = ½ h c N_A ν̃`, with `ν̃` in m⁻¹.
///
/// # Errors
///
/// Returns an error for a negative or non-finite wavenumber.
///
/// Terms: PH-11-058
pub fn zero_point_energy(wavenumber: InverseLength) -> BondingResult<MolarEnergy> {
    let nu = super::non_negative(wavenumber.value(), "wavenumber must be non-negative")?;
    Ok(MolarEnergy::new(0.5 * PLANCK * LIGHT_SPEED * AVOGADRO * nu))
}

/// Difference `E_ZPE(ν_H) − E_ZPE(ν_D)`, J mol⁻¹.
///
/// # Errors
///
/// Returns an error for negative/non-finite wavenumbers.
///
/// Terms: PH-11-058
pub fn zpe_difference(nu_h: InverseLength, nu_d: InverseLength) -> BondingResult<MolarEnergy> {
    let zh = zero_point_energy(nu_h)?.value();
    let zd = zero_point_energy(nu_d)?.value();
    Ok(MolarEnergy::new(zh - zd))
}

/// Simple transition-state kinetic isotope ratio `k_H / k_D` (dimensionless).
///
/// `exp(zpe_scale * ΔZPE / (R T))`. Equal wavenumbers give exactly 1.
///
/// # Errors
///
/// Returns an error for invalid inputs.
///
/// Terms: PH-11-058
pub fn kinetic_ratio_simple(
    nu_h: InverseLength,
    nu_d: InverseLength,
    temperature: Temperature,
    zpe_scale: Dimensionless,
) -> BondingResult<Dimensionless> {
    let t = positive(temperature.value(), "temperature must be positive")?;
    let scale = super::non_negative(zpe_scale.value(), "zpe scale must be non-negative")?;
    let h = super::non_negative(nu_h.value(), "wavenumber must be non-negative")?;
    let d = super::non_negative(nu_d.value(), "wavenumber must be non-negative")?;
    if h == d {
        return Ok(Dimensionless::new(1.0));
    }
    let dzpe = zpe_difference(nu_h, nu_d)?.value();
    Ok(Dimensionless::new(
        (scale * dzpe / (GAS_CONSTANT * t)).exp(),
    ))
}

/// Harmonic partition-function kinetic isotope ratio `k_H / k_D`.
///
/// `exp(zpe_scale ΔZPE/(R T)) · (1 − e^{-u_H}) / (1 − e^{-u_D})`,
/// with `u = h c ν̃ / (k_B T)`. Equal wavenumbers give exactly 1.
///
/// # Errors
///
/// Returns an error for invalid inputs or a wavenumber so large that `exp(-u)` underflows
/// to zero (both sides then approach 1; handled explicitly).
///
/// Terms: PH-11-058
pub fn kinetic_ratio_partition(
    nu_h: InverseLength,
    nu_d: InverseLength,
    temperature: Temperature,
    zpe_scale: Dimensionless,
) -> BondingResult<Dimensionless> {
    let t = positive(temperature.value(), "temperature must be positive")?;
    let scale = super::non_negative(zpe_scale.value(), "zpe scale must be non-negative")?;
    let zh = zero_point_energy(nu_h)?;
    let zd = zero_point_energy(nu_d)?;
    if nu_h.value() == nu_d.value() {
        return Ok(Dimensionless::new(1.0));
    }
    let u_h = PLANCK * LIGHT_SPEED * positive(nu_h.value(), "wavenumber must be positive")?
        / (BOLTZMANN * t);
    let u_d = PLANCK * LIGHT_SPEED * positive(nu_d.value(), "wavenumber must be positive")?
        / (BOLTZMANN * t);
    let excitation = (1.0 - (-u_h).exp()) / (1.0 - (-u_d).exp());
    let zpe = ((scale * (zh.value() - zd.value())) / (GAS_CONSTANT * t)).exp();
    Ok(Dimensionless::new(zpe * excitation))
}
