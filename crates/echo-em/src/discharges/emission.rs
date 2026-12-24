//! Electron emission: thermionic, field and secondary emission.
//!
//! Physical constants are the CODATA 2022 values also stored in
//! `params/core/constants.toml` and `echo_em::plasma::constants`.
//!
//! Terms: PH-07-053, PH-07-054, PH-07-055

use echo_core::units::{Energy, Temperature};

use crate::plasma::constants::{BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, PLANCK};

use super::{CurrentDensity, DischargeError, ElectricField, err};

const HBAR: f64 = PLANCK / (2.0 * core::f64::consts::PI);

/// Theoretical Richardson constant `A_G = 4 pi m_e e k_B^2 / h^3` in
/// `A m^-2 K^-2`.
///
/// Terms: PH-07-053
pub fn richardson_constant() -> f64 {
    4.0 * core::f64::consts::PI * ELECTRON_MASS * ELEMENTARY_CHARGE * BOLTZMANN * BOLTZMANN
        / (PLANCK * PLANCK * PLANCK)
}

/// First Fowler-Nordheim constant `a = e^2 / (8 pi h)` in `A eV V^-2`
/// when `phi` is in eV.
///
/// Terms: PH-07-054
pub fn fowler_nordheim_a() -> f64 {
    ELEMENTARY_CHARGE * ELEMENTARY_CHARGE / (8.0 * core::f64::consts::PI * PLANCK)
}

/// Second Fowler-Nordheim constant `b = (4 / 3 hbar) sqrt(2 m_e e)` in
/// `V m^-1 eV^-3/2` when `phi` is in eV.
///
/// Terms: PH-07-054
pub fn fowler_nordheim_b() -> f64 {
    4.0 / (3.0 * HBAR) * (2.0 * ELECTRON_MASS * ELEMENTARY_CHARGE).sqrt()
}

/// Richardson-Dushman thermionic current density
/// `J = A_G T^2 exp(-W / (k_B T))`.
///
/// `work_function` is the energy in J (use `4.5 * e` for 4.5 eV).
///
/// Terms: PH-07-053
pub fn thermionic_current_density(
    temperature: Temperature,
    work_function: Energy,
) -> Result<CurrentDensity, DischargeError> {
    let (t, w) = (temperature.value(), work_function.value());
    if !(t.is_finite() && t > 0.0) {
        return Err(err("temperature must be positive and finite"));
    }
    if !(w.is_finite() && w >= 0.0) {
        return Err(err("work function must be non-negative and finite"));
    }
    let ag = richardson_constant();
    let j = ag * t * t * (-w / (BOLTZMANN * t)).exp();
    Ok(CurrentDensity::new(j))
}

/// Fowler-Nordheim Nordheim image-charge correction `y`.
///
/// `y = sqrt(e F / (4 pi eps0)) / phi` with both quantities in eV/V; fails
/// when the work function is not positive.
///
/// Terms: PH-07-054
pub fn fowler_nordheim_y(
    field: ElectricField,
    work_function: Energy,
) -> Result<f64, DischargeError> {
    let (f, w) = (field.value(), work_function.value());
    if !(f.is_finite() && f > 0.0) {
        return Err(err("field must be positive and finite"));
    }
    let phi_ev = w / ELEMENTARY_CHARGE;
    if !(phi_ev.is_finite() && phi_ev > 0.0) {
        return Err(err("work function must be positive and finite"));
    }
    let delta_phi = (ELEMENTARY_CHARGE * f / (4.0 * core::f64::consts::PI * EPSILON_0)).sqrt();
    Ok(delta_phi / phi_ev)
}

/// Forbes-Deane correction `v(f) = 1 - f + (f ln f) / 6` for `0 < f <= 1`.
///
/// Terms: PH-07-054
pub fn fn_v(f: f64) -> Result<f64, DischargeError> {
    if !(f.is_finite() && f > 0.0 && f <= 1.0) {
        return Err(err("f must be in (0, 1]"));
    }
    Ok(1.0 - f + f * f.ln() / 6.0)
}

/// Forbes-Deane correction `t(f) = 1 + f/9 - (f ln f) / 18` for `0 < f <= 1`.
///
/// Terms: PH-07-054
pub fn fn_t(f: f64) -> Result<f64, DischargeError> {
    if !(f.is_finite() && f > 0.0 && f <= 1.0) {
        return Err(err("f must be in (0, 1]"));
    }
    Ok(1.0 + f / 9.0 - f * f.ln() / 18.0)
}

/// Fowler-Nordheim barrier-lowering exponent `G = b v(f) phi^(3/2) / F`
/// with `phi` in eV and `F` in V m^-1.
///
/// Terms: PH-07-054
pub fn fowler_nordheim_exponent(
    field: ElectricField,
    work_function: Energy,
) -> Result<f64, DischargeError> {
    let f = field.value();
    let phi_ev = work_function.value() / ELEMENTARY_CHARGE;
    if !(f.is_finite() && f > 0.0 && phi_ev.is_finite() && phi_ev > 0.0) {
        return Err(err("field and work function must be positive and finite"));
    }
    let y = fowler_nordheim_y(field, work_function)?;
    let ff = y * y;
    if !(ff > 0.0 && ff <= 1.0) {
        return Err(err("barrier-lowering parameter f is outside (0, 1]"));
    }
    Ok(fowler_nordheim_b() * fn_v(ff)? * phi_ev.powf(1.5) / f)
}

/// Fowler-Nordheim field-emission current density
/// `J = a F^2 / (phi t^2) exp(-G)` with `phi` in eV.
///
/// Fails when `f = y^2 > 1` (outside the range of the T1 formula).
///
/// Terms: PH-07-054
pub fn fowler_nordheim_current_density(
    field: ElectricField,
    work_function: Energy,
) -> Result<CurrentDensity, DischargeError> {
    let f = field.value();
    let phi_ev = work_function.value() / ELEMENTARY_CHARGE;
    if !(f.is_finite() && f > 0.0 && phi_ev.is_finite() && phi_ev > 0.0) {
        return Err(err("field and work function must be positive and finite"));
    }
    let y = fowler_nordheim_y(field, work_function)?;
    let ff = y * y;
    if !(ff > 0.0 && ff <= 1.0) {
        return Err(err("barrier-lowering parameter f is outside (0, 1]"));
    }
    let v = fn_v(ff)?;
    let t = fn_t(ff)?;
    let a = fowler_nordheim_a();
    let b = fowler_nordheim_b();
    let g = b * v * phi_ev.powf(1.5) / f;
    let j = a * f * f / (phi_ev * t * t) * (-g).exp();
    if !j.is_finite() {
        return Err(err("field-emission current is not finite"));
    }
    Ok(CurrentDensity::new(j))
}

/// Secondary-electron yield `delta(E) = delta_max s exp(1 - s)` with
/// `s = E / E_max` (Vaughan-style single-peak form).
///
/// `energy` and `e_max` are in J; `delta_max` is the peak yield.
///
/// Terms: PH-07-055
pub fn secondary_yield(
    energy: Energy,
    e_max: Energy,
    delta_max: f64,
) -> Result<f64, DischargeError> {
    let (e, em) = (energy.value(), e_max.value());
    if !(e.is_finite() && e > 0.0) {
        return Err(err("incident energy must be positive and finite"));
    }
    if !(em.is_finite() && em > 0.0) {
        return Err(err("peak energy must be positive and finite"));
    }
    if !(delta_max.is_finite() && delta_max >= 0.0) {
        return Err(err("peak yield must be non-negative and finite"));
    }
    let s = e / em;
    Ok(delta_max * s * (1.0 - s).exp())
}
