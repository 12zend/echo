//! Gas production and consumption by Faraday's law (PH-24-009).
//!
//! `n = ε I t / (z F)` moles of product, where `z` is the number of electrons per
//! molecule of the product (`z = 2` for H₂ and `z = 4` for O₂ from water, as in the
//! card's equation (18)) and `ε` is the current efficiency (1 by default).
//!
//! Terms: PH-24-009

use echo_core::units::{
    AmountOfSubstance, Dimensionless, ElectricCharge, ElectricCurrent, Pressure, Temperature,
    Volume,
};

use super::constants::{FARADAY, GAS_CONSTANT};
use super::units::MolarFlowRate;
use super::{ElectrochemError, ElectrochemResult};

/// Molar production rate `ε I / (z F)` in mol s⁻¹.
///
/// Terms: PH-24-009
pub fn molar_rate(
    current: ElectricCurrent,
    electrons_per_molecule: u32,
    efficiency: Dimensionless,
) -> ElectrochemResult<MolarFlowRate> {
    check(electrons_per_molecule, efficiency.value())?;
    Ok(MolarFlowRate::new(
        efficiency.value() * current.value()
            / (f64::from(electrons_per_molecule) * FARADAY.value()),
    ))
}

/// Amount of product `ε Q / (z F)` in mol for a total charge `Q`.
///
/// Terms: PH-24-009
pub fn moles_from_charge(
    charge: ElectricCharge,
    electrons_per_molecule: u32,
    efficiency: Dimensionless,
) -> ElectrochemResult<AmountOfSubstance> {
    check(electrons_per_molecule, efficiency.value())?;
    Ok(AmountOfSubstance::new(
        efficiency.value() * charge.value() / (f64::from(electrons_per_molecule) * FARADAY.value()),
    ))
}

/// Ideal-gas volume `n R T / p` of an amount of gas at temperature and pressure.
///
/// Terms: PH-24-009
pub fn ideal_gas_volume(
    amount: AmountOfSubstance,
    t: Temperature,
    p: Pressure,
) -> ElectrochemResult<Volume> {
    if !(p.value() > 0.0 && p.value().is_finite()) {
        return Err(ElectrochemError::InvalidInput("pressure must be > 0"));
    }
    if !(t.value() > 0.0 && t.value().is_finite()) {
        return Err(ElectrochemError::InvalidInput("temperature must be > 0 K"));
    }
    Ok(Volume::new(
        amount.value() * GAS_CONSTANT.value() * t.value() / p.value(),
    ))
}

fn check(z: u32, efficiency: f64) -> ElectrochemResult<()> {
    if z == 0 {
        return Err(ElectrochemError::InvalidInput(
            "electron count must be >= 1",
        ));
    }
    if !(efficiency > 0.0 && efficiency <= 1.0) {
        return Err(ElectrochemError::InvalidInput(
            "current efficiency must be in (0, 1]",
        ));
    }
    Ok(())
}
