//! Evaporation and condensation at a liquid-vapour interface.
//!
//! The interface flux is the Hertz-Knudsen-Schrage expression
//! `j = alpha (p_sat(T_s) - p_v) sqrt(M / (2 pi R T_s))`, positive for evaporation
//! (liquid to vapour) and negative for condensation. The evaporation of a thin
//! layer loses sensible heat `L j` and cools the liquid; the coupled ODE is
//! integrated with classical RK4.
//!
//! Terms: PH-05-019, PH-05-020

use echo_core::units::{Area, Mass, Pressure, Temperature, Time};

use super::boiling::saturation_pressure;
use super::{
    GAS_CONSTANT, HeatFlux, MOLAR_MASS_WATER, MassFlux, PhaseError, SpecificEnergy, SpecificHeat,
    positive,
};

/// Kinetic factor `sqrt(M / (2 pi R T))`, in s m^-1.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive inputs.
///
/// Terms: PH-05-019, PH-05-020, PH-05-023
pub fn kinetic_factor(
    molar_mass_kg_per_mol: f64,
    temperature: Temperature,
    gas_constant: f64,
) -> Result<f64, PhaseError> {
    let m = positive("molar mass", molar_mass_kg_per_mol)?;
    let t = positive("surface temperature", temperature.value())?;
    let r = positive("gas constant", gas_constant)?;
    Ok((m / (2.0 * std::f64::consts::PI * r * t)).sqrt())
}

/// Net interface mass flux for a prescribed saturation pressure, kg m^-2 s^-1.
///
/// Positive is evaporation (surface to vapour), negative is condensation. The
/// formula is `alpha (p_sat - p_v) sqrt(M / (2 pi R T_s))`.
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive `T_s`, `p_sat`, molar mass
/// or gas constant, or an accommodation coefficient outside (0, 1].
///
/// Terms: PH-05-019, PH-05-020
pub fn interface_mass_flux_with_saturation(
    surface_temperature: Temperature,
    vapour_pressure: Pressure,
    saturation_pressure: Pressure,
    accommodation: f64,
    molar_mass_kg_per_mol: f64,
    gas_constant: f64,
) -> Result<MassFlux, PhaseError> {
    let t = positive("surface temperature", surface_temperature.value())?;
    let p_sat = super::non_negative("saturation pressure", saturation_pressure.value())?;
    let p_v = super::non_negative("vapour pressure", vapour_pressure.value())?;
    if !(accommodation > 0.0 && accommodation <= 1.0 && accommodation.is_finite()) {
        return Err(PhaseError::OutOfRange {
            quantity: "accommodation coefficient",
            bound: "0 < alpha <= 1",
        });
    }
    let factor = kinetic_factor(molar_mass_kg_per_mol, Temperature::new(t), gas_constant)?;
    Ok(MassFlux::new(accommodation * (p_sat - p_v) * factor))
}

/// Net interface mass flux of water, kg m^-2 s^-1 (positive evaporation).
///
/// Saturation pressure comes from the IF97 saturation line in `echo-thermo`.
///
/// # Errors
///
/// Propagates [`saturation_pressure`] and [`interface_mass_flux_with_saturation`].
///
/// Terms: PH-05-019, PH-05-020
pub fn water_interface_flux(
    surface_temperature: Temperature,
    vapour_pressure: Pressure,
    accommodation: f64,
) -> Result<MassFlux, PhaseError> {
    let p_sat = saturation_pressure(surface_temperature)?;
    interface_mass_flux_with_saturation(
        surface_temperature,
        vapour_pressure,
        p_sat,
        accommodation,
        MOLAR_MASS_WATER,
        GAS_CONSTANT,
    )
}

/// Evaporation mass flux of water, positive into the vapour phase, kg m^-2 s^-1.
///
/// Terms: PH-05-019
pub fn water_evaporation_flux(
    surface_temperature: Temperature,
    vapour_pressure: Pressure,
    accommodation: f64,
) -> Result<MassFlux, PhaseError> {
    water_interface_flux(surface_temperature, vapour_pressure, accommodation)
}

/// Condensation mass flux of water, positive into the liquid phase, kg m^-2 s^-1.
///
/// Terms: PH-05-020
pub fn water_condensation_flux(
    surface_temperature: Temperature,
    vapour_pressure: Pressure,
    accommodation: f64,
) -> Result<MassFlux, PhaseError> {
    let j = water_interface_flux(surface_temperature, vapour_pressure, accommodation)?;
    Ok(MassFlux::new(-j.value()))
}

/// Heat absorbed by evaporation (or released by condensation with negative flux), W m^-2.
///
/// Terms: PH-05-019, PH-05-020
pub fn latent_heat_flux(
    mass_flux: MassFlux,
    latent_heat: SpecificEnergy,
) -> Result<HeatFlux, PhaseError> {
    let l = positive("latent heat", latent_heat.value())?;
    Ok(HeatFlux::new(mass_flux.value() * l))
}

/// State of a lumped evaporating liquid layer.
///
/// Terms: PH-05-019
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerState {
    /// Remaining liquid mass, kg.
    ///
    /// Terms: PH-05-019
    pub mass: Mass,
    /// Liquid temperature, K.
    ///
    /// Terms: PH-05-019
    pub temperature: Temperature,
}

/// Settings of a lumped evaporating liquid layer.
///
/// Terms: PH-05-019, PH-05-020
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerSettings {
    /// Surface area of the liquid, m².
    ///
    /// Terms: PH-05-019
    pub area: Area,
    /// Specific heat capacity of the liquid, J kg^-1 K^-1.
    ///
    /// Terms: PH-05-019
    pub heat_capacity: SpecificHeat,
    /// Latent heat of vaporisation, J kg^-1.
    ///
    /// Terms: PH-05-019
    pub latent_heat: SpecificEnergy,
    /// Ambient vapour pressure, Pa.
    ///
    /// Terms: PH-05-019, PH-05-020
    pub ambient_vapour_pressure: Pressure,
    /// Accommodation coefficient, 0 < alpha <= 1.
    ///
    /// Terms: PH-05-019, PH-05-020
    pub accommodation: f64,
    /// Integration duration, s.
    ///
    /// Terms: PH-05-019
    pub duration: Time,
    /// Number of RK4 steps.
    ///
    /// Terms: PH-05-019
    pub steps: usize,
}

/// Integrates a lumped liquid layer losing mass by evaporation and sensible heat by `L j`.
///
/// ODE: `dm/dt = -A j(T, p_v)`, `m c_p dT/dt = -A j L`. Along the solution
/// `T - (L / c_p) ln m` is conserved (the invariant checked by the lab).
///
/// # Errors
///
/// Returns [`PhaseError::OutOfRange`] for non-positive mass, area, heat capacity,
/// latent heat or duration, and propagates saturation-line errors during the steps.
///
/// Terms: PH-05-019, PH-05-020
pub fn evolve_evaporating_layer(
    initial: LayerState,
    settings: &LayerSettings,
) -> Result<Vec<LayerState>, PhaseError> {
    let a = positive("area", settings.area.value())?;
    let cp = positive("heat capacity", settings.heat_capacity.value())?;
    let l = positive("latent heat", settings.latent_heat.value())?;
    let total_time = positive("duration", settings.duration.value())?;
    if settings.steps == 0 {
        return Err(PhaseError::OutOfRange {
            quantity: "steps",
            bound: ">= 1",
        });
    }
    let dt = total_time / settings.steps as f64;
    positive("initial mass", initial.mass.value())?;
    positive("initial temperature", initial.temperature.value())?;

    let derivative = |state: LayerState| -> Result<(f64, f64), PhaseError> {
        let j = water_interface_flux(
            state.temperature,
            settings.ambient_vapour_pressure,
            settings.accommodation,
        )?
        .value();
        let dm = -a * j;
        let dt_dt = -a * j * l / (state.mass.value() * cp);
        Ok((dm, dt_dt))
    };

    let mut state = initial;
    let mut out = Vec::with_capacity(settings.steps + 1);
    out.push(state);
    for _ in 0..settings.steps {
        let (k1m, k1t) = derivative(state)?;
        let s2 = LayerState {
            mass: Mass::new(state.mass.value() + 0.5 * dt * k1m),
            temperature: Temperature::new(state.temperature.value() + 0.5 * dt * k1t),
        };
        let (k2m, k2t) = derivative(s2)?;
        let s3 = LayerState {
            mass: Mass::new(state.mass.value() + 0.5 * dt * k2m),
            temperature: Temperature::new(state.temperature.value() + 0.5 * dt * k2t),
        };
        let (k3m, k3t) = derivative(s3)?;
        let s4 = LayerState {
            mass: Mass::new(state.mass.value() + dt * k3m),
            temperature: Temperature::new(state.temperature.value() + dt * k3t),
        };
        let (k4m, k4t) = derivative(s4)?;
        let new_mass = state.mass.value() + dt / 6.0 * (k1m + 2.0 * k2m + 2.0 * k3m + k4m);
        let new_temp = state.temperature.value() + dt / 6.0 * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        if !(new_mass.is_finite() && new_temp.is_finite()) || new_mass <= 0.0 {
            return Err(PhaseError::OutOfRange {
                quantity: "evaporating layer state",
                bound: "mass > 0 and finite",
            });
        }
        state = LayerState {
            mass: Mass::new(new_mass),
            temperature: Temperature::new(new_temp),
        };
        out.push(state);
    }
    Ok(out)
}

/// The conserved quantity `T - (L / c_p) ln m` of [`evolve_evaporating_layer`], in K.
///
/// Terms: PH-05-019
pub fn cooling_invariant(
    state: LayerState,
    heat_capacity: SpecificHeat,
    latent_heat: SpecificEnergy,
) -> Result<f64, PhaseError> {
    let cp = positive("heat capacity", heat_capacity.value())?;
    let l = positive("latent heat", latent_heat.value())?;
    let m = positive("mass", state.mass.value())?;
    Ok(state.temperature.value() - (l / cp) * m.ln())
}
