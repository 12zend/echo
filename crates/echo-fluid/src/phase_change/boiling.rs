//! Boiling threshold, superheat and the Leidenfrost vapour film.
//!
//! Water saturation properties use the IAPWS-IF97 region 4 implementation already
//! present in `echo-thermo`. The Leidenfrost model is the vapour-film conduction
//! resistance `q = k_v (T_w - T_sat) / delta` and the Rayleigh-Taylor wavelength
//! `lambda_c = 2 pi sqrt(sigma / (g (rho_l - rho_v)))` (Taylor instability; the fastest
//! growing wavelength is `sqrt(3) lambda_c`).
//!
//! Terms: PH-05-018, PH-05-064

use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature};
use echo_thermo::water::saturation;

use super::{HeatFlux, PhaseError, SurfaceTension, ThermalConductivity, finite, positive};

/// Saturation temperature of water at `pressure` (wrapper of the IF97 saturation line).
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] outside the saturation line of IF97.
///
/// Terms: PH-05-018
pub fn boiling_temperature(pressure: Pressure) -> Result<Temperature, PhaseError> {
    saturation::saturation_temperature(pressure).map_err(|_| PhaseError::OutOfRange {
        quantity: "boiling temperature",
        bound: "pressure on the water saturation line",
    })
}

/// Saturation pressure of water at `temperature` (wrapper of the IF97 saturation line).
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] outside 273.15 K to 647.096 K.
///
/// Terms: PH-05-018, PH-05-019, PH-05-020
pub fn saturation_pressure(temperature: Temperature) -> Result<Pressure, PhaseError> {
    saturation::saturation_pressure(temperature).map_err(|_| PhaseError::OutOfRange {
        quantity: "saturation pressure",
        bound: "273.15 K <= T <= 647.096 K",
    })
}

/// Wall superheat `T_wall - T_sat(p)`, K (negative means subcooled, no boiling).
///
/// Terms: PH-05-018
pub fn superheat(
    wall_temperature: Temperature,
    pressure: Pressure,
) -> Result<Temperature, PhaseError> {
    let t_sat = boiling_temperature(pressure)?;
    Ok(Temperature::new(wall_temperature.value() - t_sat.value()))
}

/// Heat flux through a vapour film of thickness `thickness`, W m^-2.
///
/// The film is a stagnant conducting layer: `q = k_v (T_w - T_sat) / delta`.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive thickness/conductivity or
/// a wall temperature below the saturation temperature.
///
/// Terms: PH-05-064
pub fn vapour_film_heat_flux(
    wall_temperature: Temperature,
    saturation_temperature: Temperature,
    thickness: Length,
    vapour_conductivity: ThermalConductivity,
) -> Result<HeatFlux, PhaseError> {
    let delta = positive("vapour film thickness", thickness.value())?;
    let k = positive("vapour conductivity", vapour_conductivity.value())?;
    let dt = wall_temperature.value() - saturation_temperature.value();
    if dt < 0.0 {
        return Err(PhaseError::OutOfRange {
            quantity: "wall superheat for film boiling",
            bound: "T_wall >= T_sat",
        });
    }
    Ok(HeatFlux::new(k * dt / delta))
}

/// Critical Rayleigh-Taylor wavelength `lambda_c = 2 pi sqrt(sigma / (g (rho_l - rho_v)))`, m.
///
/// This is the shortest unstable wavelength (marginal stability of the vapour-liquid
/// interface with the liquid above the vapour).
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive inputs or `rho_l <= rho_v`.
///
/// Terms: PH-05-064
pub fn taylor_critical_wavelength(
    surface_tension: SurfaceTension,
    liquid_density: Density,
    vapour_density: Density,
    gravity: Acceleration,
) -> Result<Length, PhaseError> {
    let sigma = positive("surface tension", surface_tension.value())?;
    let rho_l = positive("liquid density", liquid_density.value())?;
    let rho_v = positive("vapour density", vapour_density.value())?;
    let g = positive("gravity", gravity.value())?;
    let drho = rho_l - rho_v;
    if drho <= 0.0 {
        return Err(PhaseError::OutOfRange {
            quantity: "density difference",
            bound: "rho_l > rho_v",
        });
    }
    Ok(Length::new(
        2.0 * std::f64::consts::PI * (sigma / (g * drho)).sqrt(),
    ))
}

/// Fastest-growing Rayleigh-Taylor wavelength, m (`sqrt(3)` times the critical one).
///
/// The dispersion relation with surface tension gives the maximum growth rate at
/// wavenumber `k = sqrt(g (rho_l - rho_v) / (3 sigma))`.
///
/// # Errors
///
/// Propagates [`taylor_critical_wavelength`].
///
/// Terms: PH-05-064
pub fn taylor_most_unstable_wavelength(
    surface_tension: SurfaceTension,
    liquid_density: Density,
    vapour_density: Density,
    gravity: Acceleration,
) -> Result<Length, PhaseError> {
    let critical =
        taylor_critical_wavelength(surface_tension, liquid_density, vapour_density, gravity)?;
    Ok(Length::new(3.0_f64.sqrt() * critical.value()))
}

/// Leidenfrost threshold temperature, `T_sat + base_superheat * scale`, K.
///
/// `base_superheat` is the empirical minimum superheat for a stable vapour film
/// (roughly 100 K for water at 1 atm, i.e. about 200 °C surface temperature); `scale`
/// is the counterfactual multiplier.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for a negative base superheat or non-positive scale.
///
/// Terms: PH-05-064
pub fn leidenfrost_temperature(
    saturation_temperature: Temperature,
    base_superheat: Temperature,
    scale: f64,
) -> Result<Temperature, PhaseError> {
    let base = positive("Leidenfrost base superheat", base_superheat.value())?;
    let s = positive("Leidenfrost threshold scale", scale)?;
    let ts = finite("saturation temperature", saturation_temperature.value())?;
    Ok(Temperature::new(ts + base * s))
}

/// Whether a stable vapour film (Leidenfrost state) exists at `wall_temperature`.
///
/// Terms: PH-05-064
pub fn vapour_film_exists(
    wall_temperature: Temperature,
    threshold: Temperature,
) -> Result<bool, PhaseError> {
    let t = finite("wall temperature", wall_temperature.value())?;
    let th = finite("Leidenfrost threshold", threshold.value())?;
    Ok(t >= th)
}
