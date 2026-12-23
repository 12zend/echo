//! Vapour-diffusion growth of a single ice crystal (capacitance method).
//!
//! The mass growth rate of an ice crystal at temperature `T` with capacitance
//! `C` is (PH-09-016 T1):
//!
//! ```text
//! dm/dt = 4 pi C (S_i - 1) /
//!         [ (L_s / (K T)) (L_s / (R_v T) - 1) + R_v T / (e_si D) ]
//! ```
//!
//! where `S_i = e / e_si(T)` is the saturation ratio over ice, `L_s` the
//! sublimation latent heat, `K` the thermal conductivity of air, `D` the
//! water-vapour diffusivity in air and `R_v` the specific gas constant of
//! water vapour. The same expression is the heat-and-vapour quasi-steady
//! balance of a sphere; for a sphere `C = r`, and mass conservation
//! `dm/dt = 4 pi r^2 rho_i dr/dt` removes the density and gives
//! `r dr/dt = const`.
//!
//! Terms: PH-09-016

use core::f64::consts::PI;

use echo_core::units::{Dimensionless, Length, Pressure, Temperature};

use crate::ice::capacitance::sphere_capacitance;
use crate::ice::error::{IceResult, nonnegative, positive};
use crate::ice::units::{Diffusivity, MassRate, SpecificEnergy, SpecificHeat, ThermalConductivity};

/// Dimensionless epsilon so `0` is never confused with a missing value.
fn check_temperature(t: f64) -> IceResult<f64> {
    positive(t, "temperature")
}

/// Ventilation-free diffusion growth rate of an ice crystal.
///
/// `saturation_ratio_ice` is `S_i = e / e_si(T)` (not `S_i - 1`). Values below
/// 1 give sublimation (negative mass rate). `capacitance` follows the
/// convention [`crate::ice::capacitance`] (metres, sphere radius for a sphere).
/// The capacitance method is the electrostatic analog of the steady diffusion
/// field; it neglects ventilation, curvature and solute effects and crystal
/// collisions (those belong to later tiers, see PH-09-016 §11).
///
/// Returns an error if any physical input is non-positive or non-finite, or if
/// the denominator of the quasi-steady balance is non-positive.
///
/// Terms: PH-09-016
#[allow(clippy::too_many_arguments)]
pub fn ice_crystal_mass_rate(
    capacitance: Length,
    saturation_ratio_ice: Dimensionless,
    temperature: Temperature,
    saturation_vapour_pressure_ice: Pressure,
    thermal_conductivity: ThermalConductivity,
    vapour_diffusivity: Diffusivity,
    vapour_gas_constant: SpecificHeat,
    sublimation_latent_heat: SpecificEnergy,
) -> IceResult<MassRate> {
    let cap = nonnegative(capacitance.value(), "capacitance")?;
    let s = nonnegative(saturation_ratio_ice.value(), "saturation_ratio_ice")?;
    let t = check_temperature(temperature.value())?;
    let e_si = positive(
        saturation_vapour_pressure_ice.value(),
        "saturation_vapour_pressure_ice",
    )?;
    let k = positive(thermal_conductivity.value(), "thermal_conductivity")?;
    let d = positive(vapour_diffusivity.value(), "vapour_diffusivity")?;
    let r_v = positive(vapour_gas_constant.value(), "vapour_gas_constant")?;
    let l_s = positive(sublimation_latent_heat.value(), "sublimation_latent_heat")?;

    let heat_term = (l_s / (k * t)) * (l_s / (r_v * t) - 1.0);
    let vapour_term = r_v * t / (e_si * d);
    let denominator = heat_term + vapour_term;
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(crate::ice::IceError::InvalidArgument(
            "diffusion_growth_denominator",
        ));
    }
    if cap == 0.0 {
        return Ok(MassRate::new(0.0));
    }
    let rate = 4.0 * PI * cap * (s - 1.0) / denominator;
    if !rate.is_finite() {
        return Err(crate::ice::IceError::NonFinite("ice_crystal_mass_rate"));
    }
    Ok(MassRate::new(rate))
}

/// Convenience wrapper for a spherical crystal using `sphere_capacitance`.
///
/// Terms: PH-09-016
#[allow(clippy::too_many_arguments)]
pub fn spherical_ice_mass_rate(
    radius: Length,
    saturation_ratio_ice: Dimensionless,
    temperature: Temperature,
    saturation_vapour_pressure_ice: Pressure,
    thermal_conductivity: ThermalConductivity,
    vapour_diffusivity: Diffusivity,
    vapour_gas_constant: SpecificHeat,
    sublimation_latent_heat: SpecificEnergy,
) -> IceResult<MassRate> {
    let cap = sphere_capacitance(radius)?;
    ice_crystal_mass_rate(
        cap,
        saturation_ratio_ice,
        temperature,
        saturation_vapour_pressure_ice,
        thermal_conductivity,
        vapour_diffusivity,
        vapour_gas_constant,
        sublimation_latent_heat,
    )
}
