//! Urban canopy energy budget and heat island (PH-09-057, T1).
//!
//! A single-layer canopy with areal heat capacity `C` and temperature `T` obeys
//!
//! `Q* + Q_F = Q_H + Q_E + C dT/dt`
//!
//! (net all-wave radiation `Q*`, anthropogenic heat `Q_F`, sensible heat `Q_H`, latent heat
//! `Q_E`; Oke 1982 framework, edition unverified). The card writes `Q* = Q_H + Q_E + ΔQ_S +
//! Q_F`, which is the same balance only if `Q_F` is a loss; physically anthropogenic heat
//! enters the canopy and is added on the left, so the card was corrected in this wave.
//! Components:
//!
//! - `Q_sw = S0 max(0, sin(omega t)) (1 - albedo)`
//! - `Q_lw = -eps sigma SVF (T^4 - T_sky^4)`
//! - `Q_H = h (T - T_a)`
//! - `Q_E = beta Q_sw` (evaporative fraction beta)
//!
//! Street-canyon sky view factor `SVF = 1 / sqrt(1 + (H/W)^2)`.

use std::f64::consts::TAU;

use echo_core::units::{Dimensionless, Length, Temperature, Time};

use super::{
    HeatFlux, HeatTransferCoefficient, LocalWindError, SurfaceHeatCapacity, non_negative, positive,
};
use crate::local_winds::dew::STEFAN_BOLTZMANN;

/// Surface energy-budget parameters of one land-cover type.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceSettings {
    /// Solar albedo, 0..1.
    pub albedo: Dimensionless,
    /// Sky view factor, 0..1.
    pub sky_view_factor: Dimensionless,
    /// Evaporative fraction of absorbed solar flux, 0..1.
    pub evaporative_fraction: Dimensionless,
    /// Areal heat capacity, J m^-2 K^-1.
    pub storage_capacity: SurfaceHeatCapacity,
    /// Anthropogenic heat flux into the canopy, W m^-2.
    pub anthropogenic_heat: HeatFlux,
    /// Longwave emissivity, 0..1.
    pub emissivity: Dimensionless,
    /// Sensible heat transfer coefficient, W m^-2 K^-1.
    pub heat_transfer: HeatTransferCoefficient,
}

/// Settings of the urban-rural heat-island model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrbanHeatSettings {
    /// Peak clear-sky solar flux, W m^-2.
    pub solar_flux: HeatFlux,
    /// Air temperature, K.
    pub air_temperature: Temperature,
    /// Effective sky temperature, K.
    pub sky_temperature: Temperature,
    /// Diurnal period, s.
    pub period: Time,
    /// Time step, s.
    pub time_step: Time,
    /// Urban surface.
    pub urban: SurfaceSettings,
    /// Rural surface.
    pub rural: SurfaceSettings,
}

/// Surface energy budget components, all in W m^-2.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CanopyFluxes {
    /// Absorbed shortwave radiation.
    pub shortwave: HeatFlux,
    /// Net longwave radiation (negative when cooling).
    pub longwave: HeatFlux,
    /// Net all-wave radiation `shortwave + longwave`.
    pub net_radiation: HeatFlux,
    /// Sensible heat flux away from the surface.
    pub sensible: HeatFlux,
    /// Latent heat flux away from the surface.
    pub latent: HeatFlux,
    /// Anthropogenic heat flux into the canopy.
    pub anthropogenic: HeatFlux,
    /// Storage flux `C dT/dt` (positive warming).
    pub storage: HeatFlux,
}

/// One sample of the urban and rural surface states.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UrbanHeatSample {
    /// Time from the start of the last day, s.
    pub time: Time,
    /// Urban surface temperature, K.
    pub urban_temperature: Temperature,
    /// Rural surface temperature, K.
    pub rural_temperature: Temperature,
    /// Urban energy budget.
    pub urban_fluxes: CanopyFluxes,
    /// Rural energy budget.
    pub rural_fluxes: CanopyFluxes,
}

/// Street-canyon sky view factor `1 / sqrt(1 + (H/W)^2)` for an infinite uniform canyon.
///
/// Terms: PH-09-057
pub fn street_canyon_sky_view_factor(
    building_height: Length,
    street_width: Length,
) -> Result<Dimensionless, LocalWindError> {
    let h = non_negative("building height", building_height.value())?;
    let w = positive("street width", street_width.value())?;
    Ok(Dimensionless::new(1.0 / (1.0 + (h / w) * (h / w)).sqrt()))
}

/// Evaluates the canopy energy budget for a surface temperature and time of day.
///
/// The storage flux returned is the residual `Q* + Q_F - Q_H - Q_E` so that the budget
/// closes identically.
///
/// Terms: PH-09-057
pub fn canopy_fluxes(
    surface: &SurfaceSettings,
    solar_flux: HeatFlux,
    air_temperature: Temperature,
    sky_temperature: Temperature,
    daytime_factor: f64,
    surface_temperature: Temperature,
) -> Result<CanopyFluxes, LocalWindError> {
    let albedo = surface.albedo.value();
    if !(0.0..=1.0).contains(&albedo) {
        return Err(LocalWindError::OutOfRange("albedo", albedo));
    }
    let svf = surface.sky_view_factor.value();
    if !(0.0..=1.0).contains(&svf) {
        return Err(LocalWindError::OutOfRange("sky view factor", svf));
    }
    let beta = surface.evaporative_fraction.value();
    if !(0.0..=1.0).contains(&beta) {
        return Err(LocalWindError::OutOfRange("evaporative fraction", beta));
    }
    let eps = surface.emissivity.value();
    if !(0.0..=1.0).contains(&eps) {
        return Err(LocalWindError::OutOfRange("emissivity", eps));
    }
    let ts = positive("surface temperature", surface_temperature.value())?;
    let ta = positive("air temperature", air_temperature.value())?;
    let tsky = positive("sky temperature", sky_temperature.value())?;
    let h = non_negative("heat transfer", surface.heat_transfer.value())?;
    let sw = solar_flux.value() * daytime_factor.max(0.0) * (1.0 - albedo);
    let lw = -eps * STEFAN_BOLTZMANN * svf * (ts.powi(4) - tsky.powi(4));
    let sensible = h * (ts - ta);
    let latent = beta * sw;
    let qf = surface.anthropogenic_heat.value();
    let net = sw + lw;
    let storage = net + qf - sensible - latent;
    Ok(CanopyFluxes {
        shortwave: HeatFlux::new(sw),
        longwave: HeatFlux::new(lw),
        net_radiation: HeatFlux::new(net),
        sensible: HeatFlux::new(sensible),
        latent: HeatFlux::new(latent),
        anthropogenic: HeatFlux::new(qf),
        storage: HeatFlux::new(storage),
    })
}

/// Integrates the urban and rural surface temperatures for `days` days; returns the last day.
///
/// Terms: PH-09-057
pub fn simulate_urban_heat(
    settings: &UrbanHeatSettings,
    days: usize,
) -> Result<Vec<UrbanHeatSample>, LocalWindError> {
    if days == 0 {
        return Err(LocalWindError::Invalid("days must be at least 1"));
    }
    let c_u = positive(
        "urban heat capacity",
        settings.urban.storage_capacity.value(),
    )?;
    let c_r = positive(
        "rural heat capacity",
        settings.rural.storage_capacity.value(),
    )?;
    let period = positive("period", settings.period.value())?;
    let dt = positive("time step", settings.time_step.value())?;
    let steps = (period / dt).round() as usize;
    if steps < 4 {
        return Err(LocalWindError::Invalid("too few steps per period"));
    }
    let omega = TAU / period;
    let total = days
        .checked_mul(steps)
        .ok_or(LocalWindError::Invalid("too many days"))?;
    let mut t_u = settings.air_temperature.value();
    let mut t_r = settings.air_temperature.value();
    let mut out = Vec::with_capacity(steps + 1);
    let last_start = (days - 1) * steps;
    let rhs = |surface: &SurfaceSettings,
               capacity: f64,
               time: f64,
               temp: f64|
     -> Result<f64, LocalWindError> {
        let sf = canopy_fluxes(
            surface,
            settings.solar_flux,
            settings.air_temperature,
            settings.sky_temperature,
            (omega * time).sin().max(0.0),
            Temperature::new(temp),
        )?;
        Ok(sf.storage.value() / capacity)
    };
    for step in 0..=total {
        let time = step as f64 * dt;
        if step >= last_start {
            let day_t = time - last_start as f64 * dt;
            let factor = (omega * time).sin().max(0.0);
            let uf = canopy_fluxes(
                &settings.urban,
                settings.solar_flux,
                settings.air_temperature,
                settings.sky_temperature,
                factor,
                Temperature::new(t_u),
            )?;
            let rf = canopy_fluxes(
                &settings.rural,
                settings.solar_flux,
                settings.air_temperature,
                settings.sky_temperature,
                factor,
                Temperature::new(t_r),
            )?;
            out.push(UrbanHeatSample {
                time: Time::new(day_t),
                urban_temperature: Temperature::new(t_u),
                rural_temperature: Temperature::new(t_r),
                urban_fluxes: uf,
                rural_fluxes: rf,
            });
        }
        if step == total {
            break;
        }
        let k1u = rhs(&settings.urban, c_u, time, t_u)?;
        let k2u = rhs(&settings.urban, c_u, time + 0.5 * dt, t_u + 0.5 * dt * k1u)?;
        let k3u = rhs(&settings.urban, c_u, time + 0.5 * dt, t_u + 0.5 * dt * k2u)?;
        let k4u = rhs(&settings.urban, c_u, time + dt, t_u + dt * k3u)?;
        t_u += dt / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
        let k1r = rhs(&settings.rural, c_r, time, t_r)?;
        let k2r = rhs(&settings.rural, c_r, time + 0.5 * dt, t_r + 0.5 * dt * k1r)?;
        let k3r = rhs(&settings.rural, c_r, time + 0.5 * dt, t_r + 0.5 * dt * k2r)?;
        let k4r = rhs(&settings.rural, c_r, time + dt, t_r + dt * k3r)?;
        t_r += dt / 6.0 * (k1r + 2.0 * k2r + 2.0 * k3r + k4r);
    }
    Ok(out)
}

/// One sample of the single-layer constant-forcing relaxation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StorageSample {
    /// Time, s.
    pub time: Time,
    /// Surface temperature, K.
    pub temperature: Temperature,
}

/// Integrates a single storage layer `C dT/dt = F - h (T - T_a)` under constant forcing.
///
/// Terms: PH-09-057
pub fn single_layer_response(
    initial: Temperature,
    forcing_flux: HeatFlux,
    capacity: SurfaceHeatCapacity,
    heat_transfer: HeatTransferCoefficient,
    air_temperature: Temperature,
    time_step: Time,
    steps: usize,
) -> Result<Vec<StorageSample>, LocalWindError> {
    let c = positive("heat capacity", capacity.value())?;
    let h = non_negative("heat transfer", heat_transfer.value())?;
    let ta = positive("air temperature", air_temperature.value())?;
    let dt = positive("time step", time_step.value())?;
    let f = forcing_flux.value();
    let mut temp = positive("initial temperature", initial.value())?;
    let mut out = Vec::with_capacity(steps + 1);
    let derivative = |t: f64| (f - h * (t - ta)) / c;
    for step in 0..=steps {
        out.push(StorageSample {
            time: Time::new(step as f64 * dt),
            temperature: Temperature::new(temp),
        });
        if step == steps {
            break;
        }
        let k1 = derivative(temp);
        let k2 = derivative(temp + 0.5 * dt * k1);
        let k3 = derivative(temp + 0.5 * dt * k2);
        let k4 = derivative(temp + dt * k3);
        temp += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Ok(out)
}
