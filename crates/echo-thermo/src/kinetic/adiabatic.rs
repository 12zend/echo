//! Reversible adiabatic expansion and compression (PH-06-040, PH-06-041).
//!
//! Ideal gas relations:
//!
//! ```text
//! p V^gamma = const,   T V^(gamma - 1) = const,   gamma = C_p / C_v
//! W_by_gas = (p1 V1 - p2 V2) / (gamma - 1) = -Delta U
//! ```
//!
//! For a van der Waals gas with constant `C_v`, the adiabatic relation is
//! `T (V_m - b)^(R / C_v) = const` (this follows from `dU_m = C_v dT + a dV_m / V_m^2`
//! and `dW = p dV_m`). Free expansion of an ideal gas has zero work and zero
//! temperature change.
//!
//! Terms: PH-06-040, PH-06-041

use echo_core::units::{AmountOfSubstance, Energy, Pressure, Temperature, Volume};

use super::joule_thomson::VanDerWaals;
use super::{GAS_CONSTANT, KineticError, MolarEnergy, MolarHeatCapacity, MolarVolume, positive};

fn check_gamma(gamma: f64) -> Result<f64, KineticError> {
    if gamma.is_finite() && gamma > 1.0 {
        Ok(gamma)
    } else {
        Err(KineticError::OutOfRange {
            quantity: "heat capacity ratio gamma",
            bound: "finite and > 1",
        })
    }
}

/// Molar heat capacity at constant volume `C_v = R / (gamma - 1)`.
///
/// Terms: PH-06-040, PH-06-041
pub fn ideal_gas_cv(gamma: f64) -> Result<MolarHeatCapacity, KineticError> {
    let g = check_gamma(gamma)?;
    Ok(MolarHeatCapacity::new(GAS_CONSTANT / (g - 1.0)))
}

/// Molar heat capacity at constant pressure `C_p = gamma R / (gamma - 1)`.
///
/// Terms: PH-06-040, PH-06-041
pub fn ideal_gas_cp(gamma: f64) -> Result<MolarHeatCapacity, KineticError> {
    let g = check_gamma(gamma)?;
    Ok(MolarHeatCapacity::new(GAS_CONSTANT * g / (g - 1.0)))
}

/// Adiabatic temperature after a volume change: `T2 = T1 (V1/V2)^(gamma-1)`.
///
/// Works for both expansion (`V2 > V1`, cooling) and compression
/// (`V2 < V1`, heating).
///
/// Terms: PH-06-040, PH-06-041
pub fn ideal_gas_adiabatic_temperature(
    t1: Temperature,
    v1: Volume,
    v2: Volume,
    gamma: f64,
) -> Result<Temperature, KineticError> {
    let t = positive(t1.value(), "temperature")?;
    let vol1 = positive(v1.value(), "initial volume")?;
    let vol2 = positive(v2.value(), "final volume")?;
    let g = check_gamma(gamma)?;
    Ok(Temperature::new(t * (vol1 / vol2).powf(g - 1.0)))
}

/// Adiabatic pressure after a volume change: `p2 = p1 (V1/V2)^gamma`.
///
/// Terms: PH-06-040, PH-06-041
pub fn ideal_gas_adiabatic_pressure(
    p1: Pressure,
    v1: Volume,
    v2: Volume,
    gamma: f64,
) -> Result<Pressure, KineticError> {
    let p = positive(p1.value(), "pressure")?;
    let vol1 = positive(v1.value(), "initial volume")?;
    let vol2 = positive(v2.value(), "final volume")?;
    let g = check_gamma(gamma)?;
    Ok(Pressure::new(p * (vol1 / vol2).powf(g)))
}

/// Work done by an ideal gas during a reversible adiabatic volume change.
///
/// `W = (p1 V1 - p2 V2) / (gamma - 1)` with `p2 V2 = p1 V1 (V1/V2)^(gamma-1)`.
/// Positive for expansion, negative for compression.
///
/// Terms: PH-06-040, PH-06-041
pub fn ideal_gas_adiabatic_work_by_gas(
    p1: Pressure,
    v1: Volume,
    v2: Volume,
    gamma: f64,
) -> Result<Energy, KineticError> {
    let p = positive(p1.value(), "pressure")?;
    let vol1 = positive(v1.value(), "initial volume")?;
    let vol2 = positive(v2.value(), "final volume")?;
    let g = check_gamma(gamma)?;
    let p2v2 = p * vol1 * (vol1 / vol2).powf(g - 1.0);
    Ok(Energy::new((p * vol1 - p2v2) / (g - 1.0)))
}

/// Molar internal energy of an ideal gas `U_m = C_v T`.
///
/// The additive constant is arbitrary; differences are physical.
///
/// Terms: PH-06-040, PH-06-041
pub fn ideal_gas_molar_internal_energy(
    temperature: Temperature,
    cv: MolarHeatCapacity,
) -> Result<MolarEnergy, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let c = positive(cv.value(), "C_v")?;
    Ok(MolarEnergy::new(c * t))
}

/// Internal energy of `moles` of an ideal gas `U = n C_v T`.
///
/// Terms: PH-06-040, PH-06-041
pub fn ideal_gas_internal_energy(
    temperature: Temperature,
    moles: AmountOfSubstance,
    cv: MolarHeatCapacity,
) -> Result<Energy, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let n = positive(moles.value(), "amount of substance")?;
    let c = positive(cv.value(), "C_v")?;
    Ok(Energy::new(n * c * t))
}

/// Temperature after free expansion of an ideal gas: unchanged (`T2 = T1`).
///
/// Ideal gas internal energy depends only on temperature, and free expansion
/// into vacuum does no work and exchanges no heat.
///
/// Terms: PH-06-040
pub fn ideal_gas_free_expansion_temperature(t1: Temperature) -> Result<Temperature, KineticError> {
    let t = positive(t1.value(), "temperature")?;
    Ok(Temperature::new(t))
}

/// Adiabatic temperature of a van der Waals gas with constant `C_v`:
///
/// `T2 = T1 ((V_m1 - b)/(V_m2 - b))^(R/C_v)`.
///
/// The cohesion parameter `a` cancels from the temperature-volume relation.
///
/// Terms: PH-06-040, PH-06-041
pub fn van_der_waals_adiabatic_temperature(
    t1: Temperature,
    vm1: MolarVolume,
    vm2: MolarVolume,
    cv: MolarHeatCapacity,
    vdw: VanDerWaals,
) -> Result<Temperature, KineticError> {
    let t = positive(t1.value(), "temperature")?;
    let v1 = vm1.value();
    let v2 = vm2.value();
    let b = vdw.b.value();
    let c = positive(cv.value(), "C_v")?;
    if !(v1.is_finite() && v1 > b) || !(v2.is_finite() && v2 > b) {
        return Err(KineticError::OutOfRange {
            quantity: "molar volume",
            bound: "V_m > b",
        });
    }
    Ok(Temperature::new(
        t * ((v1 - b) / (v2 - b)).powf(GAS_CONSTANT / c),
    ))
}

/// Molar internal energy of a van der Waals gas `U_m = C_v T - a/V_m`.
///
/// The zero is arbitrary; differences are physical.
///
/// Terms: PH-06-040, PH-06-041
pub fn van_der_waals_molar_internal_energy(
    temperature: Temperature,
    molar_volume: MolarVolume,
    cv: MolarHeatCapacity,
    vdw: VanDerWaals,
) -> Result<MolarEnergy, KineticError> {
    let t = positive(temperature.value(), "temperature")?;
    let c = positive(cv.value(), "C_v")?;
    let vm = molar_volume.value();
    if !(vm.is_finite() && vm > vdw.b.value()) {
        return Err(KineticError::OutOfRange {
            quantity: "molar volume",
            bound: "V_m > b",
        });
    }
    Ok(MolarEnergy::new(c * t - vdw.a.value() / vm))
}

/// Work done by one mole of van der Waals gas during an adiabatic volume change.
///
/// `W_m = -Delta U_m = -[C_v (T2 - T1) - a (1/V_m2 - 1/V_m1)]`.
///
/// Terms: PH-06-040, PH-06-041
pub fn van_der_waals_adiabatic_work_per_mole(
    t1: Temperature,
    vm1: MolarVolume,
    vm2: MolarVolume,
    cv: MolarHeatCapacity,
    vdw: VanDerWaals,
) -> Result<MolarEnergy, KineticError> {
    let t2 = van_der_waals_adiabatic_temperature(t1, vm1, vm2, cv, vdw)?;
    let u1 = van_der_waals_molar_internal_energy(t1, vm1, cv, vdw)?;
    let u2 = van_der_waals_molar_internal_energy(t2, vm2, cv, vdw)?;
    Ok(MolarEnergy::new(-(u2.value() - u1.value())))
}
