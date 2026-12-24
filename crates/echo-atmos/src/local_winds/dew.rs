//! Dew point and nocturnal dew formation (PH-09-056, T1).
//!
//! - Magnus dew point: `gamma = ln(RH) + b T / (c + T)`, `T_d = c gamma / (b - gamma)`
//!   with `b = 17.625`, `c = 243.04 deg C` (Alduchov & Eskridge 1996, edition unverified;
//!   card PH-09-056).
//! - Lumped surface cooling: `C dT_s/dt = -eps sigma (T_s^4 - T_sky^4) - h (T_s - T_a)
//!   + L_v dm_dew/dt`, with `dm_dew/dt` active when `T_s` reaches the dew point and the net
//!   flux is cooling. The latent heat keeps the surface at the dew point and the condensing
//!   mass is the removed energy divided by `L_v`.

use echo_core::units::{Dimensionless, Pressure, Temperature, Time};

use super::{
    HeatFlux, HeatTransferCoefficient, LocalWindError, MassPerArea, SurfaceHeatCapacity, positive,
};

/// Magnus coefficient b (dimensionless).
pub const MAGNUS_B: f64 = 17.625;
/// Magnus coefficient c in degrees Celsius.
pub const MAGNUS_C: f64 = 243.04;
/// Offset between kelvin and degrees Celsius, K.
pub const KELVIN_OFFSET: f64 = 273.15;
/// Stefan-Boltzmann constant, W m^-2 K^-4 (CODATA 2022, exact derived value; matches
/// `params/core/constants.toml` `const.sigma_SB`).
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419_184e-8;
/// Latent heat of vaporization of water near 20 degrees C, J kg^-1 (unverified textbook
/// value).
pub const LATENT_HEAT_VAPORIZATION: f64 = 2.501e6;

/// Saturation vapour pressure by the Magnus formula, Pa.
///
/// `e_s(T) = 611.2 Pa exp(b T_C / (c + T_C))` (constant 611.2 Pa, unverified).
///
/// Terms: PH-09-056
pub fn magnus_saturation_pressure(temperature: Temperature) -> Result<Pressure, LocalWindError> {
    let t_c = temperature.value() - KELVIN_OFFSET;
    if !temperature.value().is_finite() || MAGNUS_C + t_c <= 0.0 {
        return Err(LocalWindError::OutOfRange(
            "temperature",
            temperature.value(),
        ));
    }
    Ok(Pressure::new(
        611.2 * (MAGNUS_B * t_c / (MAGNUS_C + t_c)).exp(),
    ))
}

/// Dew point from temperature and relative humidity (fraction 0 < RH <= 1), K.
///
/// Terms: PH-09-056
pub fn dew_point_magnus(
    temperature: Temperature,
    relative_humidity: Dimensionless,
) -> Result<Temperature, LocalWindError> {
    let t = temperature.value();
    let rh = relative_humidity.value();
    if !rh.is_finite() || !(0.0 < rh && rh <= 1.0) {
        return Err(LocalWindError::OutOfRange("relative humidity", rh));
    }
    let t_c = t - KELVIN_OFFSET;
    if !t.is_finite() || MAGNUS_C + t_c <= 0.0 {
        return Err(LocalWindError::OutOfRange("temperature", t));
    }
    let gamma = rh.ln() + MAGNUS_B * t_c / (MAGNUS_C + t_c);
    let denom = MAGNUS_B - gamma;
    if denom <= 0.0 {
        return Err(LocalWindError::OutOfRange("Magnus denominator", denom));
    }
    Ok(Temperature::new(MAGNUS_C * gamma / denom + KELVIN_OFFSET))
}

/// Settings of the nocturnal surface cooling and dew model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DewSettings {
    /// Surface areal heat capacity, J m^-2 K^-1.
    pub surface_heat_capacity: SurfaceHeatCapacity,
    /// Surface longwave emissivity, 0..=1.
    pub emissivity: Dimensionless,
    /// Sensible heat transfer coefficient, W m^-2 K^-1.
    pub heat_transfer: HeatTransferCoefficient,
    /// Air temperature, K.
    pub air_temperature: Temperature,
    /// Effective radiating sky temperature, K.
    pub sky_temperature: Temperature,
    /// Relative humidity (fraction).
    pub relative_humidity: Dimensionless,
    /// Initial surface temperature, K.
    pub initial_surface_temperature: Temperature,
    /// Integration duration, s.
    pub duration: Time,
    /// Output and integration step, s.
    pub time_step: Time,
}

/// One sample of the surface cooling and dew simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DewSample {
    /// Time since the start, s.
    pub time: Time,
    /// Surface temperature, K.
    pub surface_temperature: Temperature,
    /// Dew point of the air, K.
    pub dew_point: Temperature,
    /// Condensed dew mass per unit area, kg m^-2.
    pub dew_mass: MassPerArea,
    /// Net cooling flux `eps sigma (T_s^4 - T_sky^4) + h (T_s - T_a)`, W m^-2
    /// (positive means the surface is losing energy).
    pub cooling_flux: HeatFlux,
}

/// Net surface cooling flux in W m^-2 (positive when the surface loses energy).
///
/// Terms: PH-09-056
pub fn surface_cooling_flux(
    surface_temperature: Temperature,
    air_temperature: Temperature,
    sky_temperature: Temperature,
    emissivity: Dimensionless,
    heat_transfer: HeatTransferCoefficient,
) -> Result<HeatFlux, LocalWindError> {
    let ts = positive("surface temperature", surface_temperature.value())?;
    let ta = positive("air temperature", air_temperature.value())?;
    let tsky = positive("sky temperature", sky_temperature.value())?;
    let eps = emissivity.value();
    if !(0.0..=1.0).contains(&eps) {
        return Err(LocalWindError::OutOfRange("emissivity", eps));
    }
    let h = super::non_negative("heat transfer", heat_transfer.value())?;
    let rad = eps * STEFAN_BOLTZMANN * (ts.powi(4) - tsky.powi(4));
    Ok(HeatFlux::new(rad + h * (ts - ta)))
}

/// Integrates the nocturnal surface cooling and dew formation.
///
/// Terms: PH-09-056
pub fn simulate_dew(settings: &DewSettings) -> Result<Vec<DewSample>, LocalWindError> {
    let c = positive(
        "surface heat capacity",
        settings.surface_heat_capacity.value(),
    )?;
    let eps = settings.emissivity.value();
    if !(0.0..=1.0).contains(&eps) {
        return Err(LocalWindError::OutOfRange("emissivity", eps));
    }
    let h = super::non_negative("heat transfer", settings.heat_transfer.value())?;
    let ta = positive("air temperature", settings.air_temperature.value())?;
    let _ = positive("sky temperature", settings.sky_temperature.value())?;
    let duration = positive("duration", settings.duration.value())?;
    let dt = positive("time step", settings.time_step.value())?;
    let steps = (duration / dt).round() as usize;
    if steps == 0 {
        return Err(LocalWindError::Invalid("duration shorter than time step"));
    }
    let t_d = dew_point_magnus(settings.air_temperature, settings.relative_humidity)?.value();
    let mut temperature = positive(
        "initial surface temperature",
        settings.initial_surface_temperature.value(),
    )?;
    let mut mass = 0.0_f64;
    let mut out = Vec::with_capacity(steps + 1);

    for step in 0..=steps {
        let time = step as f64 * dt;
        let flux = surface_cooling_flux(
            Temperature::new(temperature),
            settings.air_temperature,
            settings.sky_temperature,
            settings.emissivity,
            settings.heat_transfer,
        )?
        .value();
        out.push(DewSample {
            time: Time::new(time),
            surface_temperature: Temperature::new(temperature),
            dew_point: Temperature::new(t_d),
            dew_mass: MassPerArea::new(mass),
            cooling_flux: HeatFlux::new(flux),
        });
        if step == steps {
            break;
        }
        let flux_at = |temp: f64| -> f64 {
            eps * STEFAN_BOLTZMANN * (temp.powi(4) - settings.sky_temperature.value().powi(4))
                + h * (temp - ta)
        };
        let f1 = -flux_at(temperature) / c;
        let t2 = temperature + 0.5 * dt * f1;
        let f2 = -flux_at(t2) / c;
        let t3 = temperature + 0.5 * dt * f2;
        let f3 = -flux_at(t3) / c;
        let t4 = temperature + dt * f3;
        let f4 = -flux_at(t4) / c;
        let trial = temperature + dt / 6.0 * (f1 + 2.0 * f2 + 2.0 * f3 + f4);
        if trial < t_d {
            // Fraction of the step spent cooling from the start temperature to the dew point.
            let frac = if temperature > t_d {
                ((temperature - t_d) / (temperature - trial)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let remaining = (1.0 - frac) * dt;
            let q_dew = flux_at(t_d);
            let dm = q_dew.max(0.0) * remaining / LATENT_HEAT_VAPORIZATION;
            mass += dm;
            temperature = t_d;
        } else {
            temperature = trial;
        }
    }
    Ok(out)
}
