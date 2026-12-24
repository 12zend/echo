//! Cold-plasma ionization: Saha equilibrium and the detailed-balance rate equation.
//!
//! Saha (for one ionization step, statistical weight factor `2 g_i / g_g`):
//! `n_e n_i / n_g = (2 pi m_e k T / h^2)^{3/2} * weight * exp(-E_i / (k T))`.
//! The ionization rate equation with finite neutral depletion is
//! `dn_e/dt = k_iz (N - n_e) n_e - k_rec n_e^3`,
//! and detailed balance fixes `k_rec = k_iz / K(T)` where `K(T)` is the Saha ratio.
//!
//! References: Saha (1920); Lieberman & Lichtenberg (2005), unverified chapter.
//!
//! Terms: PH-21-014

use echo_core::units::{Energy, Temperature, Time};

use super::MhdError;
use crate::plasma::NumberDensity;
use crate::plasma::constants::{BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE, PLANCK};

fn positive(value: f64, what: &'static str) -> Result<f64, MhdError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MhdError::InvalidInput(what))
    }
}

fn nonnegative(value: f64, what: &'static str) -> Result<f64, MhdError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(MhdError::InvalidInput(what))
    }
}

/// Electron temperature in kelvin from an energy `k_B T` in eV.
///
/// `T = e * T_e[eV] / k_B`; the exact conversion constant comes from SI constants.
///
/// Terms: PH-21-014
pub fn temperature_of_ev(electron_temperature_ev: f64) -> Result<Temperature, MhdError> {
    let te = positive(electron_temperature_ev, "electron temperature (eV)")?;
    Ok(Temperature::new(ELEMENTARY_CHARGE * te / BOLTZMANN))
}

/// Saha ratio `K(T) = n_e n_i / n_g` in m^-3.
///
/// `weight` is the statistical-weight factor `2 g_i / g_g`.
///
/// Terms: PH-21-014
pub fn saha_ratio(
    temperature: Temperature,
    ionization_energy: Energy,
    weight: f64,
) -> Result<NumberDensity, MhdError> {
    let t = positive(temperature.value(), "temperature")?;
    let ei = positive(ionization_energy.value(), "ionization energy")?;
    let w = positive(weight, "statistical weight")?;
    let kt = BOLTZMANN * t;
    let thermal = 2.0 * core::f64::consts::PI * ELECTRON_MASS * kt / (PLANCK * PLANCK);
    Ok(NumberDensity::new(thermal.powf(1.5) * w * (-ei / kt).exp()))
}

/// Electron density at Saha equilibrium with total particle density `N`.
///
/// Solves `n_e^2 / (N - n_e) = K` in the numerically stable form
/// `n_e = 2 N / (1 + sqrt(1 + 4 N / K))`.
///
/// Terms: PH-21-014
pub fn saha_electron_density(
    total_density: NumberDensity,
    temperature: Temperature,
    ionization_energy: Energy,
    weight: f64,
) -> Result<NumberDensity, MhdError> {
    let n_total = positive(total_density.value(), "total density")?;
    let k = saha_ratio(temperature, ionization_energy, weight)?.value();
    if k == 0.0 {
        return Ok(NumberDensity::new(0.0));
    }
    if !k.is_finite() {
        return Ok(NumberDensity::new(n_total));
    }
    let x = 2.0 * n_total / (1.0 + (1.0 + 4.0 * n_total / k).sqrt());
    Ok(NumberDensity::new(x))
}

/// Three-body recombination coefficient from detailed balance `k_rec = k_iz / K`.
///
/// `k_ion` has units m^3 s^-1 and the result m^6 s^-1.
///
/// Terms: PH-21-014
pub fn detailed_balance_recombination(
    k_ion: f64,
    saha_ratio_value: NumberDensity,
) -> Result<f64, MhdError> {
    let k = positive(k_ion, "ionization rate coefficient")?;
    let s = positive(saha_ratio_value.value(), "Saha ratio")?;
    Ok(k / s)
}

/// Net electron production rate `dn_e/dt` in m^-3 s^-1.
///
/// Terms: PH-21-014
pub fn ionization_rate(
    electron_density: NumberDensity,
    total_density: NumberDensity,
    k_ion: f64,
    k_rec: f64,
) -> Result<f64, MhdError> {
    let n = positive(total_density.value(), "total density")?;
    let x = nonnegative(electron_density.value(), "electron density")?;
    let ki = nonnegative(k_ion, "ionization rate coefficient")?;
    let kr = nonnegative(k_rec, "recombination coefficient")?;
    if x > n {
        return Err(MhdError::OutsideDomain(
            "electron density exceeds total density",
        ));
    }
    Ok(ki * (n - x) * x - kr * x * x * x)
}

/// Integrates `dn_e/dt = k_ion (N - n_e) n_e - k_rec n_e^3` by RK4.
///
/// Terms: PH-21-014
pub fn evolve_ionization(
    initial: NumberDensity,
    total_density: NumberDensity,
    k_ion: f64,
    k_rec: f64,
    dt: Time,
    steps: usize,
) -> Result<Vec<(Time, NumberDensity)>, MhdError> {
    let n_total = positive(total_density.value(), "total density")?;
    let h = positive(dt.value(), "time step")?;
    if steps == 0 {
        return Err(MhdError::InvalidInput("steps"));
    }
    let mut x = nonnegative(initial.value(), "initial electron density")?;
    if x > n_total {
        return Err(MhdError::InvalidInput(
            "electron density exceeds total density",
        ));
    }
    let f = |y: f64| -> f64 { k_ion * (n_total - y) * y - k_rec * y * y * y };
    let mut out = Vec::with_capacity(steps + 1);
    out.push((Time::new(0.0), NumberDensity::new(x)));
    for i in 0..steps {
        let k1 = f(x);
        let k2 = f(x + 0.5 * h * k1);
        let k3 = f(x + 0.5 * h * k2);
        let k4 = f(x + h * k3);
        let next = x + h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        if !(next.is_finite() && next >= 0.0 && next <= n_total) {
            return Err(MhdError::Numerical("ionization density left [0, N]"));
        }
        x = next;
        out.push((Time::new((i + 1) as f64 * h), NumberDensity::new(x)));
    }
    Ok(out)
}
