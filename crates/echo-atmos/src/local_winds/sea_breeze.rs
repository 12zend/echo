//! Linear diurnal sea-breeze model (PH-09-005, T1).
//!
//! Two surface heat reservoirs (land and sea) are forced by a sinusoidal net surface flux
//! `Q(t) = Q0 sin(omega t)`. Their temperature anomaly drives a linear boundary-layer wind
//! with Coriolis parameter `f` and Rayleigh drag `r`:
//!
//! - `C_l dT_l/dt = Q(t) - lambda T_l`, `C_s dT_s/dt = Q(t) - lambda T_s`
//! - `du/dt = g (T_l - T_s) / T_a - f v - r u`, `dv/dt = f u - r v`
//!
//! `u` is positive onshore (from sea toward land), `v` alongshore. With equal land and sea
//! heat capacities the temperature difference and wind are identically zero. Swapping land
//! and sea while flipping the sign of `f` mirrors the wind (`u -> -u`, `v -> v`), which is
//! the symmetry required by card PH-09-005 (Haurwitz 1947 linear model, edition unverified).

use std::f64::consts::TAU;

use echo_core::units::{Acceleration, Frequency, Temperature, Time, Velocity};

use super::{HeatTransferCoefficient, LocalWindError, SurfaceHeatCapacity, positive};

/// Settings of the linear sea-breeze model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeaBreezeSettings {
    /// Land effective areal heat capacity, J m^-2 K^-1.
    pub land_heat_capacity: SurfaceHeatCapacity,
    /// Sea mixed-layer areal heat capacity, J m^-2 K^-1.
    pub sea_heat_capacity: SurfaceHeatCapacity,
    /// Linear relaxation coefficient `lambda`, W m^-2 K^-1.
    pub relaxation: HeatTransferCoefficient,
    /// Amplitude of the sinusoidal net surface heat flux, W m^-2.
    pub solar_flux_amplitude: super::HeatFlux,
    /// Gravity acceleration, m s^-2.
    pub gravity: Acceleration,
    /// Reference air temperature, K.
    pub air_temperature: Temperature,
    /// Coriolis parameter, s^-1.
    pub coriolis: Frequency,
    /// Linear drag rate, s^-1.
    pub drag_rate: Frequency,
    /// Diurnal period, s.
    pub period: Time,
    /// Integration time step, s.
    pub time_step: Time,
}

/// One sample of the sea-breeze state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeaBreezeSample {
    /// Time since start, s.
    pub time: Time,
    /// Land temperature anomaly relative to the reference air temperature, K.
    pub land_anomaly: Temperature,
    /// Sea temperature anomaly relative to the reference air temperature, K.
    pub sea_anomaly: Temperature,
    /// Cross-shore wind (positive from sea to land), m s^-1.
    pub wind_onshore: Velocity,
    /// Along-shore wind, m s^-1.
    pub wind_alongshore: Velocity,
}

/// Runs the linear sea-breeze model for `days` complete days and returns the last day sampled
/// at every time step (including the start and end samples).
///
/// Terms: PH-09-005
pub fn sea_breeze(
    settings: &SeaBreezeSettings,
    days: usize,
) -> Result<Vec<SeaBreezeSample>, LocalWindError> {
    if days == 0 {
        return Err(LocalWindError::Invalid("days must be at least 1"));
    }
    let c_l = positive("land heat capacity", settings.land_heat_capacity.value())?;
    let c_s = positive("sea heat capacity", settings.sea_heat_capacity.value())?;
    let lambda = positive("relaxation", settings.relaxation.value())?;
    let q0 = super::finite(
        "solar flux amplitude",
        settings.solar_flux_amplitude.value(),
    )?;
    let g = positive("gravity", settings.gravity.value())?;
    let t_a = positive("air temperature", settings.air_temperature.value())?;
    let f = super::finite("coriolis", settings.coriolis.value())?;
    let r = super::finite("drag rate", settings.drag_rate.value())?;
    let period = positive("period", settings.period.value())?;
    let dt = positive("time step", settings.time_step.value())?;
    let steps_per_day = (period / dt).round() as usize;
    if steps_per_day < 4 {
        return Err(LocalWindError::Invalid("too few steps per period"));
    }
    let omega = TAU / period;
    let total_steps = days
        .checked_mul(steps_per_day)
        .ok_or(LocalWindError::Invalid("too many days"))?;
    let mut state = [0.0_f64; 4]; // T_l, T_s, u, v
    let rhs = |t: f64, s: [f64; 4]| -> [f64; 4] {
        let q = q0 * (omega * t).sin();
        let b = g * (s[0] - s[1]) / t_a;
        [
            (q - lambda * s[0]) / c_l,
            (q - lambda * s[1]) / c_s,
            b - f * s[3] - r * s[2],
            f * s[2] - r * s[3],
        ]
    };
    let mut out = Vec::with_capacity(steps_per_day + 1);
    let last_day_start = (days - 1) * steps_per_day;
    for step in 0..=total_steps {
        if step >= last_day_start {
            let t = step as f64 * dt;
            out.push(SeaBreezeSample {
                time: Time::new(t),
                land_anomaly: Temperature::new(state[0]),
                sea_anomaly: Temperature::new(state[1]),
                wind_onshore: Velocity::new(state[2]),
                wind_alongshore: Velocity::new(state[3]),
            });
        }
        if step == total_steps {
            break;
        }
        let t = step as f64 * dt;
        let k1 = rhs(t, state);
        let mut s2 = state;
        for i in 0..4 {
            s2[i] += 0.5 * dt * k1[i];
        }
        let k2 = rhs(t + 0.5 * dt, s2);
        let mut s3 = state;
        for i in 0..4 {
            s3[i] += 0.5 * dt * k2[i];
        }
        let k3 = rhs(t + 0.5 * dt, s3);
        let mut s4 = state;
        for i in 0..4 {
            s4[i] += dt * k3[i];
        }
        let k4 = rhs(t + dt, s4);
        for i in 0..4 {
            state[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
    }
    Ok(out)
}
