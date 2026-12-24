//! Recrystallisation kinetics: JMAK (Johnson–Mehl–Avrami–Kolmogorov) fraction,
//! its time derivative and an Arrhenius rate constant.
//!
//! Terms: PH-04-034

use echo_core::units::{Dimensionless, Frequency, Temperature, Time};

use super::{MetallurgyError, Result, non_negative, positive};

/// JMAK recrystallised fraction `X(t) = 1 − exp(−k t^n)`.
///
/// Terms: PH-04-034
pub fn jmak_fraction(k: f64, n: f64, time: Time) -> Result<Dimensionless> {
    let t = time.value();
    if !(positive(k) && positive(n)) || t < 0.0 {
        return Err(MetallurgyError::InvalidInput(
            "JMAK needs positive k and n and non-negative time",
        ));
    }
    let x = 1.0 - (-k * t.powf(n)).exp();
    Ok(Dimensionless::new(x.clamp(0.0, 1.0)))
}

/// Time derivative `dX/dt = n k t^(n−1) exp(−k t^n)` (s^-1).
///
/// Terms: PH-04-034
pub fn jmak_rate(k: f64, n: f64, time: Time) -> Result<Frequency> {
    let t = time.value();
    if !(positive(k) && positive(n)) || t < 0.0 {
        return Err(MetallurgyError::InvalidInput(
            "JMAK needs positive k and n and non-negative time",
        ));
    }
    if t == 0.0 {
        if n > 1.0 {
            return Ok(Frequency::new(0.0));
        }
        if n == 1.0 {
            return Ok(Frequency::new(k));
        }
        return Err(MetallurgyError::OutOfRange(
            "dX/dt diverges at t = 0 for n < 1",
        ));
    }
    let rate = n * k * t.powf(n - 1.0) * (-k * t.powf(n)).exp();
    Ok(Frequency::new(rate))
}

/// Arrhenius rate constant `k(T) = k_0 exp(−Q/(R T))`; `r_gas` in J mol^-1 K^-1
/// and `activation_energy_mol` in J mol^-1.
///
/// Terms: PH-04-034
pub fn arrhenius_rate(
    pre_exponential: f64,
    activation_energy_mol: f64,
    r_gas: f64,
    temperature: Temperature,
) -> Result<f64> {
    let t = temperature.value();
    if !(positive(pre_exponential)
        && non_negative(activation_energy_mol)
        && positive(r_gas)
        && positive(t))
    {
        return Err(MetallurgyError::InvalidInput(
            "Arrhenius rate needs k_0 > 0, Q ≥ 0, R > 0 and T > 0",
        ));
    }
    Ok(pre_exponential * (-activation_energy_mol / (r_gas * t)).exp())
}
