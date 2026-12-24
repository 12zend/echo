//! Bloch domain walls and stochastic Barkhausen jumps.
//!
//! The 180-degree Bloch wall uses the standard micromagnetic energy density
//! `A (dtheta/dx)^2 + K sin^2(theta)` (exchange convention without 1/2), whose
//! minimizer has `delta = sqrt(A/K)`, width `delta_w = pi delta` and energy density
//! `sigma_w = 4 sqrt(A K)`. Barkhausen jumps are generated deterministically from
//! the counter-based RNG `echo_core::rng`.
//!
//! References: Landau & Lifshitz (1935); Hubert & Schäfer (1998); Alessandro et al.
//! (1990); Bertotti (1998). Editions and pages unverified.
//!
//! Terms: PH-07-059, PH-07-060

use echo_core::rng::Rng;
use echo_core::units::{Area, Length, Time};

use super::{
    AnisotropyConstant, EnergyDensity, ExchangeStiffness, MagneticFluxDensity, MagneticMediaError,
    Voltage, WallEnergy,
};

fn positive(value: f64, what: &'static str) -> Result<f64, MagneticMediaError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(MagneticMediaError::InvalidInput(what))
    }
}

/// Bloch wall width `delta_w = pi sqrt(A / K)`.
///
/// Terms: PH-07-059
pub fn bloch_wall_width(
    exchange: ExchangeStiffness,
    anisotropy: AnisotropyConstant,
) -> Result<Length, MagneticMediaError> {
    let a = positive(exchange.value(), "exchange stiffness")?;
    let k = positive(anisotropy.value(), "anisotropy constant")?;
    Ok(Length::new(core::f64::consts::PI * (a / k).sqrt()))
}

/// Characteristic wall scale `delta = sqrt(A / K) = delta_w / pi`.
///
/// Terms: PH-07-059
pub fn bloch_wall_delta(
    exchange: ExchangeStiffness,
    anisotropy: AnisotropyConstant,
) -> Result<Length, MagneticMediaError> {
    let a = positive(exchange.value(), "exchange stiffness")?;
    let k = positive(anisotropy.value(), "anisotropy constant")?;
    Ok(Length::new((a / k).sqrt()))
}

/// Bloch wall energy per area `sigma_w = 4 sqrt(A K)` (J m^-2).
///
/// Terms: PH-07-059
pub fn bloch_wall_energy(
    exchange: ExchangeStiffness,
    anisotropy: AnisotropyConstant,
) -> Result<WallEnergy, MagneticMediaError> {
    let a = positive(exchange.value(), "exchange stiffness")?;
    let k = positive(anisotropy.value(), "anisotropy constant")?;
    Ok(WallEnergy::new(4.0 * (a * k).sqrt()))
}

/// Bloch wall angle profile `theta(x) = 2 atan(exp(x / delta))` in radians.
///
/// Terms: PH-07-059
pub fn bloch_wall_angle(x: Length, delta: Length) -> Result<f64, MagneticMediaError> {
    let d = positive(delta.value(), "wall scale")?;
    let u = x.value() / d;
    if !u.is_finite() {
        return Err(MagneticMediaError::InvalidInput("position"));
    }
    Ok(2.0 * u.exp().atan())
}

/// Local wall energy density `A theta'^2 + K sin^2 theta = 2 K sech^2(x/delta)`.
///
/// Terms: PH-07-059
pub fn bloch_wall_energy_density_at(
    x: Length,
    exchange: ExchangeStiffness,
    anisotropy: AnisotropyConstant,
) -> Result<EnergyDensity, MagneticMediaError> {
    let delta = bloch_wall_delta(exchange, anisotropy)?.value();
    let k = positive(anisotropy.value(), "anisotropy constant")?;
    let u = x.value() / delta;
    if !u.is_finite() {
        return Err(MagneticMediaError::InvalidInput("position"));
    }
    let c = u.cosh();
    let value = if c.is_finite() {
        2.0 * k / (c * c)
    } else {
        0.0
    };
    Ok(EnergyDensity::new(value))
}

/// Deterministic Barkhausen jump sizes with a power-law-like weight distribution.
///
/// Weights `w_i = u_i^{-1/exponent}` are drawn from `echo_core::rng::Rng` and
/// normalized so that the jumps sum to `total_change`. `exponent > 0`.
///
/// Terms: PH-07-060
pub fn barkhausen_flux_jumps(
    seed: u64,
    count: usize,
    total_change: MagneticFluxDensity,
    exponent: f64,
) -> Result<Vec<MagneticFluxDensity>, MagneticMediaError> {
    if count == 0 {
        return Err(MagneticMediaError::InvalidInput("jump count"));
    }
    let total = positive(total_change.value().abs(), "total flux change")?;
    let exp = positive(exponent, "jump exponent")?;
    let rng = Rng::new(seed, 0);
    let mut weights = Vec::with_capacity(count);
    let mut sum = 0.0;
    for i in 0..count {
        let u = rng.uniform_f64(i as u32, 0, 0).max(1e-6);
        let w = u.powf(-1.0 / exp);
        weights.push(w);
        sum += w;
    }
    Ok(weights
        .into_iter()
        .map(|w| MagneticFluxDensity::new(total * w / sum))
        .collect())
}

/// Magnitude of the average coil voltage during a flux jump:
/// `|V| = N A_s Delta B / Delta t`.
///
/// Faraday's law gives `integral V dt = -N A_s Delta B`; the magnitude is returned.
///
/// Terms: PH-07-060
pub fn coil_pulse_voltage(
    turns: f64,
    sample_area: Area,
    delta_b: MagneticFluxDensity,
    duration: Time,
) -> Result<Voltage, MagneticMediaError> {
    let n = positive(turns, "turns")?;
    let a = positive(sample_area.value(), "sample area")?;
    let db = delta_b.value().abs();
    let dt = positive(duration.value(), "duration")?;
    if !db.is_finite() {
        return Err(MagneticMediaError::InvalidInput("flux density change"));
    }
    Ok(Voltage::new(n * a * db / dt))
}
