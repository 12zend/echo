//! Annealing: Arrhenius relaxation time, exponential residual-stress relaxation
//! and hardness recovery tied to the recrystallised fraction.
//!
//! Terms: PH-04-037

use echo_core::units::{Dimensionless, Pressure, Temperature, Time};

use super::{MetallurgyError, Result, non_negative, positive};

/// Arrhenius relaxation time `τ_r = τ_0 exp(Q/(R T))` (s).
///
/// `pre_exponential` is in s, `activation_energy_mol` in J mol^-1 and `r_gas`
/// in J mol^-1 K^-1.
///
/// Terms: PH-04-037
pub fn relaxation_time(
    pre_exponential: Time,
    activation_energy_mol: f64,
    r_gas: f64,
    temperature: Temperature,
) -> Result<Time> {
    let tau0 = pre_exponential.value();
    let t = temperature.value();
    if !(positive(tau0) && non_negative(activation_energy_mol) && positive(r_gas) && positive(t)) {
        return Err(MetallurgyError::InvalidInput(
            "relaxation time needs τ_0 > 0, Q ≥ 0, R > 0 and T > 0",
        ));
    }
    Ok(Time::new(
        tau0 * (activation_energy_mol / (r_gas * t)).exp(),
    ))
}

/// Residual stress `σ_r(t) = σ_0 exp(−t/τ_r)` (Pa).
///
/// Terms: PH-04-037
pub fn residual_stress(initial: Pressure, time: Time, tau: Time) -> Result<Pressure> {
    if !positive(tau.value()) || time.value() < 0.0 {
        return Err(MetallurgyError::OutOfRange(
            "relaxation needs τ > 0 and t ≥ 0",
        ));
    }
    Ok(Pressure::new(
        initial.value() * (-time.value() / tau.value()).exp(),
    ))
}

/// Relaxation rate `dσ_r/dt = −σ_r/τ_r` (Pa s^-1).
///
/// Terms: PH-04-037
pub fn relaxation_rate(stress: Pressure, tau: Time) -> Result<f64> {
    if !positive(tau.value()) {
        return Err(MetallurgyError::InvalidInput(
            "relaxation time must be positive",
        ));
    }
    Ok(-stress.value() / tau.value())
}

/// Hardness after recovery `H = H_0 − (H_0 − H_f) X`, where `X` is the
/// recrystallised fraction (Pa).
///
/// Terms: PH-04-037
pub fn hardness(
    initial_hardness: Pressure,
    final_hardness: Pressure,
    recrystallized_fraction: Dimensionless,
) -> Result<Pressure> {
    let x = recrystallized_fraction.value();
    if !(0.0..=1.0).contains(&x) {
        return Err(MetallurgyError::OutOfRange(
            "recrystallised fraction must lie in 0..=1",
        ));
    }
    let h0 = initial_hardness.value();
    let hf = final_hardness.value();
    Ok(Pressure::new(h0 - (h0 - hf) * x))
}
