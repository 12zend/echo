//! Electroluminescence: carrier injection, recombination and light extraction.
//!
//! The active-region carrier density obeys
//!
//! ```text
//! dn/dt = I / (e V) - n / tau
//! ```
//!
//! with current `I`, active volume `V`, elementary charge `e` and carrier lifetime `tau`.
//! The radiative fraction is `eta_int`, the extraction efficiency `eta_out`, so the extracted
//! photon rate is `eta_int eta_out (n V / tau)`. Its steady state is
//! `eta_int eta_out I / e` (external quantum efficiency `EQE = eta_int eta_out`).
//!
//! Terms: PH-08-065

use std::fmt;

use echo_core::units::{Area, ElectricCharge, ElectricCurrent, Length, Time, Volume};

/// Errors of the electroluminescence model.
///
/// Terms: PH-08-065
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElectricError {
    /// Current must be finite and positive.
    NonPositiveCurrent,
    /// Volume must be finite and positive.
    NonPositiveVolume,
    /// Lifetime must be finite and positive.
    NonPositiveLifetime,
    /// An efficiency must lie in `[0, 1]`.
    EfficiencyOutOfRange,
    /// A time span or step count is invalid.
    InvalidIntegration,
}

impl fmt::Display for ElectricError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveCurrent => f.write_str("current must be positive"),
            Self::NonPositiveVolume => f.write_str("active volume must be positive"),
            Self::NonPositiveLifetime => f.write_str("carrier lifetime must be positive"),
            Self::EfficiencyOutOfRange => f.write_str("efficiency must lie in [0, 1]"),
            Self::InvalidIntegration => f.write_str("time span and step count must be positive"),
        }
    }
}

impl std::error::Error for ElectricError {}

fn check_positive(value: f64, err: ElectricError) -> Result<f64, ElectricError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(err)
    }
}

fn check_efficiency(value: f64) -> Result<f64, ElectricError> {
    if value.is_finite() && (0.0..=1.0).contains(&value) {
        Ok(value)
    } else {
        Err(ElectricError::EfficiencyOutOfRange)
    }
}

/// Time evolution of an electroluminescent element.
///
/// Terms: PH-08-065
#[derive(Debug, Clone, PartialEq)]
pub struct LedEvolution {
    /// Carrier density in m^-3.
    pub density: Vec<(Time, f64)>,
    /// Extracted photon rate in photons s^-1.
    pub photon_rate: Vec<(Time, f64)>,
    /// Cumulative extracted photons (dimensionless count).
    pub cumulative_photons: Vec<(Time, f64)>,
}

/// Active-region volume of the reference LED: 1 mm^2 area times 1 um thickness.
///
/// Terms: PH-08-065
pub fn active_volume(area: Area, thickness: Length) -> Volume {
    Volume::new(area.value() * thickness.value())
}

/// Drive parameters of an electroluminescent element.
///
/// Terms: PH-08-065
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LedDrive {
    /// Forward current in amperes.
    pub current: ElectricCurrent,
    /// Active-region volume in m^3.
    pub volume: Volume,
    /// Carrier lifetime in seconds.
    pub lifetime: Time,
    /// Internal radiative quantum efficiency `eta_int` in `[0, 1]`.
    pub internal_qe: f64,
    /// Light extraction efficiency `eta_out` in `[0, 1]`.
    pub extraction_efficiency: f64,
    /// Elementary charge in coulombs.
    pub elementary_charge: ElectricCharge,
}

/// Integrates `dn/dt = I/(e V) - n/tau` with RK4 and counts extracted photons.
///
/// Terms: PH-08-065
pub fn integrate_led(
    drive: &LedDrive,
    t_end: Time,
    steps: usize,
) -> Result<LedEvolution, ElectricError> {
    let i = check_positive(drive.current.value(), ElectricError::NonPositiveCurrent)?;
    let v = check_positive(drive.volume.value(), ElectricError::NonPositiveVolume)?;
    let tau = check_positive(drive.lifetime.value(), ElectricError::NonPositiveLifetime)?;
    let eta_int = check_efficiency(drive.internal_qe)?;
    let eta_out = check_efficiency(drive.extraction_efficiency)?;
    let e = check_positive(
        drive.elementary_charge.value(),
        ElectricError::NonPositiveCurrent,
    )?;
    let t_end_value = t_end.value();
    if !(t_end_value.is_finite() && t_end_value > 0.0) || steps == 0 {
        return Err(ElectricError::InvalidIntegration);
    }
    let generation = i / (e * v);
    let dt = t_end_value / steps as f64;
    let derivative = |n: f64| generation - n / tau;
    let mut n = 0.0;
    let mut photons = 0.0;
    let mut density = Vec::with_capacity(steps + 1);
    let mut photon_rate = Vec::with_capacity(steps + 1);
    let mut cumulative_photons = Vec::with_capacity(steps + 1);
    let rate_of = |density: f64| eta_int * eta_out * density * v / tau;
    density.push((Time::new(0.0), n));
    photon_rate.push((Time::new(0.0), rate_of(n)));
    cumulative_photons.push((Time::new(0.0), 0.0));
    for step in 1..=steps {
        let k1 = derivative(n);
        let k2 = derivative(n + 0.5 * dt * k1);
        let k3 = derivative(n + 0.5 * dt * k2);
        let k4 = derivative(n + dt * k3);
        let next = (n + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)).max(0.0);
        photons += 0.5 * (rate_of(n) + rate_of(next)) * dt;
        n = next;
        let t = Time::new(step as f64 * dt);
        density.push((t, n));
        photon_rate.push((t, rate_of(n)));
        cumulative_photons.push((t, photons));
    }
    Ok(LedEvolution {
        density,
        photon_rate,
        cumulative_photons,
    })
}
