//! Battery ageing: calendar loss, cycle loss and internal-resistance growth (PH-24-006).
//!
//! Calendar ageing follows an Arrhenius rate `k_cal(T) = k_ref exp[-(E_a/R)(1/T - 1/T_ref)]`
//! and grows linearly in time. Cycle ageing follows the square-root law
//! `Q_loss = kappa_cyc sqrt(Q_thr)` (diffusion-limited SEI growth). The internal
//! resistance grows with the lost capacity, `R_int = R_int,0 (1 + beta Q_loss / Q_max)`.
//!
//! Note on dimensions: the card PH-24-006 writes `dQ_loss/dt = k_cal(T) f(SOC)` with
//! `k_cal` in s⁻¹ and `Q_loss` in C, which is dimensionally inconsistent. Here `k_cal`
//! is the fractional loss rate (s⁻¹) and the loss is
//! `Q_loss = k_cal f(SOC) Q_max t` (C); this is recorded as a card correction.
//!
//! Terms: PH-24-006

use super::{
    BatteryError, BatteryResult, ElectricCharge, Frequency, MolarEnergy, Resistance, Temperature,
    Time, non_negative, positive,
};
use crate::electrochemistry::constants::GAS_CONSTANT;

/// Arrhenius factor `exp[-(E_a/R)(1/T - 1/T_ref)]` (dimensionless).
///
/// # Errors
///
/// `InvalidInput` for a non-positive or non-finite temperature, or a non-finite
/// activation energy or reference temperature.
///
/// Terms: PH-24-006
pub fn arrhenius_factor(
    activation_energy: MolarEnergy,
    temperature: Temperature,
    reference_temperature: Temperature,
) -> BatteryResult<f64> {
    let t = positive(temperature.value(), "temperature must be > 0 K")?;
    let t_ref = positive(
        reference_temperature.value(),
        "reference temperature must be > 0 K",
    )?;
    if !activation_energy.value().is_finite() {
        return Err(BatteryError::InvalidInput(
            "activation energy must be finite",
        ));
    }
    Ok((-(activation_energy.value() / GAS_CONSTANT.value()) * (1.0 / t - 1.0 / t_ref)).exp())
}

/// Calendar loss rate constant `k_cal(T) = k_ref exp[-(E_a/R)(1/T - 1/T_ref)]` (s⁻¹).
///
/// # Errors
///
/// `InvalidInput` for a non-positive reference rate or non-finite inputs; see also
/// [`arrhenius_factor`].
///
/// Terms: PH-24-006
pub fn calendar_rate(
    reference_rate: Frequency,
    activation_energy: MolarEnergy,
    temperature: Temperature,
    reference_temperature: Temperature,
) -> BatteryResult<Frequency> {
    let k = positive(reference_rate.value(), "reference rate must be > 0")?;
    let factor = arrhenius_factor(activation_energy, temperature, reference_temperature)?;
    Ok(Frequency::new(k * factor))
}

/// Calendar capacity loss `Q_loss = k_cal(T) f(SOC) Q_max t` (C).
///
/// `soc_factor` is `f(SOC)` (non-negative, 1 for a mid-SOC storage at the reference).
///
/// # Errors
///
/// `InvalidInput` for negative `soc_factor`, time or capacity, or a negative or non-finite
/// rate.
///
/// Terms: PH-24-006
pub fn calendar_capacity_loss(
    rate: Frequency,
    soc_factor: f64,
    max_capacity: ElectricCharge,
    duration: Time,
) -> BatteryResult<ElectricCharge> {
    let k = non_negative(rate.value(), "rate must be >= 0")?;
    let f = non_negative(soc_factor, "SOC factor must be >= 0")?;
    let q = non_negative(max_capacity.value(), "capacity must be >= 0")?;
    let t = non_negative(duration.value(), "time must be >= 0")?;
    Ok(ElectricCharge::new(k * f * q * t))
}

/// Cycle capacity loss `Q_loss = kappa_cyc sqrt(Q_thr)` (C).
///
/// `kappa_cyc` is in C^(1/2), `throughput` (`Q_thr`) in C. The caller can scale the
/// coefficient, for example by the counterfactual `chem.aging.cycle.scale`.
///
/// # Errors
///
/// `InvalidInput` for a negative coefficient or throughput.
///
/// Terms: PH-24-006
pub fn cycle_capacity_loss(
    kappa_cyc: f64,
    throughput: ElectricCharge,
) -> BatteryResult<ElectricCharge> {
    let kappa = non_negative(kappa_cyc, "cycle coefficient must be >= 0")?;
    let q = non_negative(throughput.value(), "throughput must be >= 0")?;
    Ok(ElectricCharge::new(kappa * q.sqrt()))
}

/// Internal resistance after degradation `R_int = R_int,0 (1 + beta_eff Q_loss / Q_max)`
/// (Ω).
///
/// `resistance_scale` multiplies `beta` (`chem.aging.resistance.scale`).
///
/// # Errors
///
/// `InvalidInput` for a negative reference resistance, `beta`, scale, loss or capacity,
/// or a zero maximum capacity.
///
/// Terms: PH-24-006
pub fn degraded_resistance(
    reference_resistance: Resistance,
    beta: f64,
    resistance_scale: f64,
    capacity_loss: ElectricCharge,
    max_capacity: ElectricCharge,
) -> BatteryResult<Resistance> {
    let r0 = non_negative(
        reference_resistance.value(),
        "reference resistance must be >= 0",
    )?;
    let b = non_negative(beta, "beta must be >= 0")?;
    let scale = positive(resistance_scale, "resistance scale must be > 0")?;
    let ql = non_negative(capacity_loss.value(), "capacity loss must be >= 0")?;
    let qmax = positive(max_capacity.value(), "maximum capacity must be > 0")?;
    Ok(Resistance::new(r0 * (1.0 + b * scale * ql / qmax)))
}
