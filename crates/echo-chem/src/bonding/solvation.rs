//! Solvation: the Born model of an ion in a dielectric continuum.
//!
//! `ΔG_solv = −z² e² N_A / (8π ε₀ a) · (1 − 1/ε_r)`, with ion charge number `z`,
//! effective radius `a`, and relative permittivity `ε_r` (Born 1920; textbook form).
//! For water at 25 °C, `ε_r = 78.4` (CRC Handbook; unverified text). The Na⁺ hydration
//! enthalpy is about −405 kJ mol⁻¹ and Cl⁻ about −364 kJ mol⁻¹ (Marcus, Chem. Soc. Rev.
//! 1993; unverified text). With `a = 0.2 nm` the Born estimate for Na⁺ is −343 kJ mol⁻¹,
//! about 85 % of the tabulated enthalpy (card PH-11-017).
//!
//! Terms: PH-11-017

use super::{
    AVOGADRO, BondingResult, ELEMENTARY_CHARGE, MolarEnergy, VACUUM_PERMITTIVITY, positive,
};
use echo_core::units::{Dimensionless, Length};

/// An ion in a dielectric continuum (Born model).
///
/// Terms: PH-11-017
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BornSolvation {
    charge_number: f64,
    radius: f64,
    relative_permittivity: f64,
}

impl BornSolvation {
    /// Builds the model from charge number `z`, ion radius `a` and relative permittivity `ε_r`.
    ///
    /// # Errors
    ///
    /// Returns an error for non-positive/non-finite `z` or `a`, or `ε_r < 1`.
    ///
    /// Terms: PH-11-017
    pub fn new(
        charge_number: Dimensionless,
        radius: Length,
        relative_permittivity: Dimensionless,
    ) -> BondingResult<Self> {
        let z = positive(charge_number.value(), "charge number must be positive")?;
        let a = positive(radius.value(), "ion radius must be positive")?;
        let eps = positive(
            relative_permittivity.value(),
            "relative permittivity must be positive",
        )?;
        if eps < 1.0 {
            return Err(super::BondingError::InvalidInput(
                "relative permittivity must be at least 1",
            ));
        }
        Ok(Self {
            charge_number: z,
            radius: a,
            relative_permittivity: eps,
        })
    }

    /// Solvation free energy `ΔG_solv`, J mol⁻¹ (negative for stabilization).
    ///
    /// # Errors
    ///
    /// Returns an error if the result is not finite.
    ///
    /// Terms: PH-11-017
    pub fn solvation_energy(&self) -> BondingResult<MolarEnergy> {
        let z2 = self.charge_number * self.charge_number;
        let vacuum = -AVOGADRO * z2 * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE
            / (8.0 * std::f64::consts::PI * VACUUM_PERMITTIVITY * self.radius);
        let energy = vacuum * (1.0 - 1.0 / self.relative_permittivity);
        Ok(MolarEnergy::new(super::finite(
            energy,
            "solvation energy is not finite",
        )?))
    }

    /// Vacuum self-energy of the same sphere (the `1/ε_r → 0` limit), J mol⁻¹.
    ///
    /// # Errors
    ///
    /// Returns an error if the result is not finite.
    ///
    /// Terms: PH-11-017
    pub fn vacuum_self_energy(&self) -> BondingResult<MolarEnergy> {
        let z2 = self.charge_number * self.charge_number;
        let energy = -AVOGADRO * z2 * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE
            / (8.0 * std::f64::consts::PI * VACUUM_PERMITTIVITY * self.radius);
        Ok(MolarEnergy::new(energy))
    }
}

/// Measured hydration enthalpy of Na⁺, J mol⁻¹ (Marcus 1993; unverified text).
///
/// Terms: PH-11-017
pub const SODIUM_HYDRATION_ENTHALPY: f64 = -405_000.0;

/// Measured hydration enthalpy of Cl⁻, J mol⁻¹ (Marcus 1993; unverified text).
///
/// Terms: PH-11-017
pub const CHLORIDE_HYDRATION_ENTHALPY: f64 = -364_000.0;

/// Water relative permittivity at 25 °C (CRC Handbook; unverified text).
///
/// Terms: PH-11-017
pub const WATER_RELATIVE_PERMITTIVITY: f64 = 78.4;
