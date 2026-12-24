//! Diurnal slope wind model (PH-09-006, T1 linear buoyancy-slope balance).
//!
//! The slope surface temperature anomaly `dT = T_surface - T_env` obeys
//! `C d(dT)/dt = Q_net(t) - lambda dT`, with the net surface flux
//! `Q_net(t) = S0 * max(0, incidence(t)) - L0`.
//! The along-slope wind in quasi-steady balance with linear drag `r` is
//! `u = g (dT / T_env) sin(alpha) / r`, positive upslope.
//!
//! The solar incidence uses equinox geometry at latitude 45 degrees (card PH-09-006,
//! Defant 1949 / Whiteman 2000, editions unverified): sun elevation `sin(e) = cos(lat) cos(h)`
//! where `h = omega t` is the hour angle from noon, and the slope normal is tilted by
//! `slope_angle` toward azimuth `aspect` (0 = south, pi = north).

use std::f64::consts::TAU;

use echo_core::units::{Acceleration, Dimensionless, Frequency, Temperature, Time, Velocity};

use super::{
    HeatFlux, HeatTransferCoefficient, LocalWindError, SurfaceHeatCapacity, finite, positive,
};

/// Settings of the diurnal slope wind model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlopeWindSettings {
    /// Slope inclination from horizontal, rad (0 <= alpha < pi/2).
    pub slope_angle: Dimensionless,
    /// Slope aspect azimuth, rad (0 = south-facing, pi = north-facing).
    pub aspect: Dimensionless,
    /// Peak clear-sky surface solar flux normal to the beam, W m^-2.
    pub solar_flux: HeatFlux,
    /// Net longwave cooling magnitude, W m^-2.
    pub longwave_cooling: HeatFlux,
    /// Surface areal heat capacity, J m^-2 K^-1.
    pub heat_capacity: SurfaceHeatCapacity,
    /// Linear relaxation coefficient, W m^-2 K^-1.
    pub relaxation: HeatTransferCoefficient,
    /// Linear drag rate in `u = g dT/T sin(alpha) / r`, s^-1.
    pub drag_rate: Frequency,
    /// Environmental air temperature, K.
    pub air_temperature: Temperature,
    /// Gravity acceleration, m s^-2.
    pub gravity: Acceleration,
    /// Diurnal period, s.
    pub period: Time,
    /// Integration time step, s.
    pub time_step: Time,
    /// Latitude, rad (used for the equinox sun elevation).
    pub latitude: Dimensionless,
}

/// One sample of the slope wind.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SlopeWindSample {
    /// Time from the start of the day, s.
    pub time: Time,
    /// Surface temperature anomaly relative to the environment, K.
    pub temperature_anomaly: Temperature,
    /// Along-slope wind (positive upslope), m s^-1.
    pub wind: Velocity,
    /// Net surface heat flux into the slope, W m^-2.
    pub net_heat_flux: HeatFlux,
}

/// Cosine of the incidence angle of the sun on a tilted slope.
///
/// `sin_elev` and `cos_elev` are the sine and cosine of the solar elevation, `slope_angle`
/// is the inclination from horizontal and `aspect` is the azimuth relative to south
/// (0 = south-facing). Negative values mean the sun is behind the slope and are returned
/// as the cosine is (clamped to zero by the caller).
///
/// Terms: PH-09-006
pub fn slope_insolation(sin_elev: f64, cos_elev: f64, slope_angle: f64, aspect: f64) -> f64 {
    slope_angle.cos() * sin_elev + slope_angle.sin() * cos_elev * aspect.cos()
}

/// Net surface heat flux into the slope at hour angle `hour_angle` from noon, W m^-2.
///
/// Terms: PH-09-006
pub fn slope_net_flux(settings: &SlopeWindSettings, hour_angle: f64) -> f64 {
    let sin_elev = settings.latitude.value().cos() * hour_angle.cos();
    let cos_elev = (1.0 - sin_elev * sin_elev).max(0.0).sqrt();
    let incidence = if sin_elev > 0.0 {
        slope_insolation(
            sin_elev,
            cos_elev,
            settings.slope_angle.value(),
            settings.aspect.value(),
        )
        .max(0.0)
    } else {
        0.0
    };
    settings.solar_flux.value() * incidence - settings.longwave_cooling.value()
}

/// Runs the diurnal slope wind model for `days` complete days and returns the last day.
///
/// Terms: PH-09-006
pub fn slope_wind(
    settings: &SlopeWindSettings,
    days: usize,
) -> Result<Vec<SlopeWindSample>, LocalWindError> {
    if days == 0 {
        return Err(LocalWindError::Invalid("days must be at least 1"));
    }
    let alpha = finite("slope angle", settings.slope_angle.value())?;
    if !(0.0..std::f64::consts::FRAC_PI_2).contains(&alpha) {
        return Err(LocalWindError::OutOfRange("slope angle", alpha));
    }
    let _aspect = finite("slope aspect", settings.aspect.value())?;
    let c = positive("heat capacity", settings.heat_capacity.value())?;
    let lambda = positive("relaxation", settings.relaxation.value())?;
    let drag = positive("drag rate", settings.drag_rate.value())?;
    let g = positive("gravity", settings.gravity.value())?;
    let t_env = positive("air temperature", settings.air_temperature.value())?;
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
    let mut anomaly = 0.0_f64;
    let mut out = Vec::with_capacity(steps_per_day + 1);
    let last_day_start = (days - 1) * steps_per_day;
    for step in 0..=total_steps {
        let t = step as f64 * dt;
        let q = slope_net_flux(settings, omega * (t - 0.5 * period));
        if step >= last_day_start {
            let wind = g * anomaly / t_env * alpha.sin() / drag;
            out.push(SlopeWindSample {
                time: Time::new(t - last_day_start as f64 * dt),
                temperature_anomaly: Temperature::new(anomaly),
                wind: Velocity::new(wind),
                net_heat_flux: HeatFlux::new(q),
            });
        }
        if step == total_steps {
            break;
        }
        let q_rhs = |time: f64, temp: f64| -> f64 {
            (slope_net_flux(settings, omega * (time - 0.5 * period)) - lambda * temp) / c
        };
        let k1 = q_rhs(t, anomaly);
        let k2 = q_rhs(t + 0.5 * dt, anomaly + 0.5 * dt * k1);
        let k3 = q_rhs(t + 0.5 * dt, anomaly + 0.5 * dt * k2);
        let k4 = q_rhs(t + dt, anomaly + dt * k3);
        anomaly += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Ok(out)
}

/// Clear-sky noon sun elevation in radians for a latitude and zero declination (equinox).
///
/// Terms: PH-09-006
pub fn equinox_noon_elevation(latitude: Dimensionless) -> Result<Dimensionless, LocalWindError> {
    let lat = finite("latitude", latitude.value())?;
    if !(-std::f64::consts::FRAC_PI_2..=std::f64::consts::FRAC_PI_2).contains(&lat) {
        return Err(LocalWindError::OutOfRange("latitude", lat));
    }
    Ok(Dimensionless::new(
        (std::f64::consts::FRAC_PI_2 - lat.abs()).max(0.0),
    ))
}
