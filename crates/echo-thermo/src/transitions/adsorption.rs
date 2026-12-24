//! Langmuir/BET adsorption isotherms and Polanyi–Wigner desorption kinetics.
//!
//! Langmuir (1918), Brunauer–Emmett–Teller (1938), Polanyi–Wigner desorption
//! `dtheta/dt = -nu theta^n exp(-E_d / (R T))`. Bibliographic details are
//! unverified here.
//!
//! Terms: PH-06-046, PH-06-047

use echo_core::units::{Pressure, Temperature, Time};

use super::{TransitionsError, finite, non_negative, positive};

/// Universal gas constant R, J/(mol K), CODATA 2018.
pub const GAS_CONSTANT: f64 = 8.314_462_618;

/// Langmuir coverage `theta = K P / (1 + K P)`.
///
/// `k_per_pa` is the Langmuir equilibrium constant in Pa^-1.
///
/// Terms: PH-06-046
pub fn langmuir_coverage(k_per_pa: f64, pressure: Pressure) -> Result<f64, TransitionsError> {
    let k = positive(k_per_pa, "Langmuir equilibrium constant")?;
    let p = non_negative(pressure.value(), "pressure")?;
    let x = k * p;
    Ok(x / (1.0 + x))
}

/// Langmuir equilibrium constant from an adsorption heat and a pre-exponential
/// factor: `K(T) = K0 exp(Q / (R T))` (Q in J/mol, K0 in Pa^-1).
///
/// Terms: PH-06-046
pub fn langmuir_k_from_heat(
    k0_per_pa: f64,
    adsorption_heat: f64,
    temperature: Temperature,
) -> Result<f64, TransitionsError> {
    let k0 = positive(k0_per_pa, "pre-exponential Langmuir constant")?;
    let q = finite(adsorption_heat, "adsorption heat")?;
    let t = positive(temperature.value(), "temperature")?;
    Ok(k0 * (q / (GAS_CONSTANT * t)).exp())
}

/// BET adsorbed amount `v(x) = vm c x / ((1 - x)(1 + (c - 1) x))`.
///
/// `x = p / p_sat` in `[0, 1)`, `c = exp((Q1 - QL)/(R T))` dimensionless.
///
/// Terms: PH-06-046
pub fn bet_amount(
    monolayer_capacity: f64,
    c: f64,
    relative_pressure: f64,
) -> Result<f64, TransitionsError> {
    let vm = positive(monolayer_capacity, "monolayer capacity")?;
    let c = positive(c, "BET c parameter")?;
    let x = finite(relative_pressure, "relative pressure")?;
    if !(0.0..1.0).contains(&x) {
        return Err(TransitionsError::OutOfRange {
            quantity: "relative pressure",
            bound: "0 <= x < 1",
        });
    }
    Ok(vm * c * x / ((1.0 - x) * (1.0 + (c - 1.0) * x)))
}

/// Polanyi–Wigner desorption rate `-dtheta/dt`
/// `= nu theta^n exp(-E_d / (R T))` in s^-1.
///
/// Terms: PH-06-047
pub fn desorption_rate(
    coverage: f64,
    frequency_factor: f64,
    order: f64,
    activation_energy: f64,
    temperature: Temperature,
) -> Result<f64, TransitionsError> {
    let theta = non_negative(coverage, "coverage")?;
    let nu = positive(frequency_factor, "frequency factor")?;
    let n = positive(order, "desorption order")?;
    let ed = finite(activation_energy, "desorption activation energy")?;
    let t = positive(temperature.value(), "temperature")?;
    Ok(nu * theta.powf(n) * (-ed / (GAS_CONSTANT * t)).exp())
}

/// Polanyi–Wigner desorption advanced by RK4 from `initial_coverage`.
///
/// Returns the coverage after `time`; the rate is frozen at zero when the
/// coverage would cross below zero.
///
/// Terms: PH-06-047
pub fn desorb_rk4(
    initial_coverage: f64,
    frequency_factor: f64,
    order: f64,
    activation_energy: f64,
    temperature: Temperature,
    time: Time,
    steps: usize,
) -> Result<f64, TransitionsError> {
    let mut theta = non_negative(initial_coverage, "initial coverage")?;
    if !(0.0..=1.0).contains(&theta) {
        return Err(TransitionsError::OutOfRange {
            quantity: "initial coverage",
            bound: "0 <= theta <= 1",
        });
    }
    let total = non_negative(time.value(), "time")?;
    if total == 0.0 {
        return Ok(theta);
    }
    if steps == 0 {
        return Err(TransitionsError::OutOfRange {
            quantity: "steps",
            bound: ">= 1",
        });
    }
    let h = total / steps as f64;
    let k = -1.0;
    let rhs = |th: f64| -> Result<f64, TransitionsError> {
        let clamped = if th > 0.0 { th } else { 0.0 };
        Ok(k * desorption_rate(
            clamped,
            frequency_factor,
            order,
            activation_energy,
            temperature,
        )?)
    };
    for _ in 0..steps {
        let k1 = rhs(theta)?;
        let k2 = rhs(theta + 0.5 * h * k1)?;
        let k3 = rhs(theta + 0.5 * h * k2)?;
        let k4 = rhs(theta + h * k3)?;
        theta += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        if theta < 0.0 {
            theta = 0.0;
        }
    }
    Ok(theta)
}
