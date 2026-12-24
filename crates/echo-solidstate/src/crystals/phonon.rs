//! Lattice vibrations and phonon thermal transport (PH-22-002, PH-22-018).
//!
//! Terms: PH-22-002, PH-22-018

use echo_core::units::{Length, Temperature};

use super::{CrystalResult, require_non_negative, require_positive};

/// Dispersion of a 1D monatomic chain: `ω(k) = 2 sqrt(K/m) |sin(k a / 2)|`.
///
/// Returns angular frequency in rad s⁻¹.
///
/// Terms: PH-22-002
pub fn chain_dispersion(k: f64, spacing: Length, spring: f64, mass: f64) -> CrystalResult<f64> {
    let a = require_positive(spacing.value(), "spacing")?;
    let kk = require_positive(spring, "spring constant")?;
    let m = require_positive(mass, "mass")?;
    let kv = super::require_finite(k, "wavenumber")?;
    Ok(2.0 * (kk / m).sqrt() * (0.5 * kv * a).sin().abs())
}

/// Debye integral `∫_0^{x_max} x⁴ e^x / (e^x - 1)² dx` by composite Simpson's rule.
///
/// The integrand decays as `x⁴ e^{-x}`; the upper limit is capped at 60 where the
/// remaining tail is below 1e-20.
///
/// Terms: PH-22-002
pub fn debye_integral(x_max: f64) -> CrystalResult<f64> {
    let xm = require_non_negative(x_max, "x_max")?;
    if xm == 0.0 {
        return Ok(0.0);
    }
    let upper = xm.min(60.0);
    let n = 2000usize;
    let h = upper / n as f64;
    let f = |x: f64| -> f64 {
        if x == 0.0 {
            0.0
        } else {
            let ex = x.exp();
            x.powi(4) * ex / (ex - 1.0).powi(2)
        }
    };
    let mut sum = f(0.0) + f(upper);
    for i in 1..n {
        sum += if i % 2 == 0 { 2.0 } else { 4.0 } * f(i as f64 * h);
    }
    Ok(sum * h / 3.0)
}

/// Debye heat capacity `C_V = 9 N k_B (T/θ_D)³ ∫_0^{θ_D/T} x⁴ e^x/(e^x-1)² dx`.
///
/// Returns J K⁻¹.
///
/// Terms: PH-22-002
pub fn debye_heat_capacity(
    temperature: Temperature,
    debye_temperature: Temperature,
    atom_count: f64,
    k_b: f64,
) -> CrystalResult<f64> {
    let t = require_positive(temperature.value(), "temperature")?;
    let theta = require_positive(debye_temperature.value(), "Debye temperature")?;
    let n = require_non_negative(atom_count, "atom count")?;
    let kb = require_positive(k_b, "Boltzmann constant")?;
    let ratio = t / theta;
    let integral = debye_integral(theta / t)?;
    Ok(9.0 * n * kb * ratio.powi(3) * integral)
}

/// Callaway-type phonon thermal conductivity with Umklapp and boundary scattering.
///
/// `1/τ(ω) = B ω² T exp(-θ_D/(3T)) + v/L`, and
/// `κ = (k_B / (2π² v)) (k_B T / ħ)³ ∫ τ(x) x⁴ e^x/(e^x-1)² dx`.
/// `umklapp_coefficient` is `B` in s K⁻¹ and `boundary_length` is the sample size `L` in m.
///
/// Terms: PH-22-018
pub fn callaway_conductivity(
    temperature: Temperature,
    debye_temperature: Temperature,
    sound_velocity: f64,
    umklapp_coefficient: f64,
    boundary_length: Length,
    k_b: f64,
    hbar: f64,
) -> CrystalResult<f64> {
    let t = require_positive(temperature.value(), "temperature")?;
    let theta = require_positive(debye_temperature.value(), "Debye temperature")?;
    let v = require_positive(sound_velocity, "sound velocity")?;
    let b = require_non_negative(umklapp_coefficient, "Umklapp coefficient")?;
    let l = require_positive(boundary_length.value(), "boundary length")?;
    let kb = require_positive(k_b, "Boltzmann constant")?;
    let h = require_positive(hbar, "reduced Planck constant")?;
    let x_max = theta / t;
    let upper = x_max.min(60.0);
    let n = 2000usize;
    let hstep = upper / n as f64;
    let umklapp_prefactor = b * t * (-theta / (3.0 * t)).exp();
    let boundary_rate = v / l;
    let integrand = |x: f64| -> f64 {
        if x == 0.0 {
            return 0.0;
        }
        let omega = x * kb * t / h;
        let inv_tau = umklapp_prefactor * omega * omega + boundary_rate;
        let tau = 1.0 / inv_tau;
        let ex = x.exp();
        tau * x.powi(4) * ex / (ex - 1.0).powi(2)
    };
    let mut sum = integrand(0.0) + integrand(upper);
    for i in 1..n {
        sum += if i % 2 == 0 { 2.0 } else { 4.0 } * integrand(i as f64 * hstep);
    }
    let integral = sum * hstep / 3.0;
    let prefactor = kb / (2.0 * core::f64::consts::PI.powi(2) * v) * (kb * t / h).powi(3);
    Ok(prefactor * integral)
}
