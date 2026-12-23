//! Moist atmospheric thermodynamics and balanced winds.
//!
//! Contents:
//! - [`thermo`]: dry and pseudo-adiabatic lapse rates, LCL, equivalent potential
//!   temperature, Brunt-Vaisala frequency, Foehn descent, boundary-layer wind profiles.
//! - [`parcel`]: lifted parcel analysis over an environment profile (LFC, EL, CAPE, CIN).
//! - [`wind`]: Coriolis parameter, geostrophic and gradient wind.
//!
//! Saturation vapor pressure is always supplied as a function argument.
//!
//! Terms: PH-09-002, PH-09-003, PH-09-007, PH-09-010, PH-09-012, PH-09-039, PH-09-067,
//! PH-06-040

pub mod parcel;
pub mod thermo;
pub mod wind;

pub use parcel::{
    EnvironmentLevel, EnvironmentProfile, ParcelAnalysis, ParcelState, analyze_parcel,
    dry_parcel_temperature, parcel_buoyancy, updraft_speed_from_energy,
};
pub use thermo::{
    FoehnResult, FrequencySquared, LapseRate, LiftingCondensationLevel, MoistError,
    MoistThermoConstants, PressureGradient, SpecificEnergy, SpecificHeat, StabilityParams,
    brunt_vaisala_frequency, brunt_vaisala_squared_dry, brunt_vaisala_squared_from_theta,
    buoyancy_acceleration, dew_point, dry_adiabatic_lapse_rate, foehn_pseudo_adiabatic,
    lifting_condensation_level, moist_adiabatic_lapse_rate, monin_obukhov_psi_m,
    potential_temperature, pseudo_equivalent_potential_temperature, saturation_mixing_ratio,
    temperature_from_potential_temperature, vapor_pressure_from_mixing_ratio,
    virtual_potential_temperature, virtual_temperature, wind_speed_log_law,
    wind_speed_monin_obukhov, wind_speed_power_law,
};
pub use wind::{
    HorizontalWind, PressureGradient2, PressureSystem, coriolis_parameter, geostrophic_wind,
    gradient_wind_rotation_sign, gradient_wind_speed, pressure_gradient,
    pressure_gradient_magnitude,
};
