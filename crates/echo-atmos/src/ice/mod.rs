//! Ice crystals, freezing, hail growth and surface icing (section 9).
//!
//! This module implements the reduced (T1) process models for:
//! - vapour diffusion growth of ice crystals through electrostatic capacitance
//!   (PH-09-016),
//! - the Wegener–Bergeron–Findeisen mixed-phase parcel (PH-09-016, PH-09-020),
//! - homogeneous and heterogeneous freezing probabilities (PH-09-019),
//! - terminal fall speeds of ice particles and hail,
//! - hail collection, wet/dry growth and the Schumann–Ludlam limit
//!   (PH-09-046),
//! - riming of snow into graupel (PH-09-047),
//! - rime/glaze icing on surfaces and cylinders and freezing-rain ice layers
//!   (PH-09-021, PH-09-048).
//!
//! Saturation vapour pressure and latent heats are supplied by the caller as
//! functions of temperature everywhere in the public API. The empirical drag
//! correlation and the graupel rime-fraction threshold are documented as
//! unverified against the original literature where they are defined.
//!
//! Terms: PH-09-016, PH-09-017, PH-09-019, PH-09-020, PH-09-021, PH-09-046,
//! PH-09-047, PH-09-048

pub mod capacitance;
mod error;
pub mod fall_speed;
pub mod freezing;
pub mod growth;
pub mod hail;
pub mod icing;
pub mod riming;
pub mod saturation;
pub mod units;
pub mod wbf;

pub use capacitance::{
    oblate_spheroid_capacitance, plate_capacitance, prolate_spheroid_capacitance,
    sphere_capacitance, spheroid_capacitance,
};
pub use error::{IceError, IceResult};
pub use fall_speed::{
    DragLaw, hail_terminal_velocity, snowflake_terminal_velocity, sphere_drag_coefficient,
    sphere_drag_law, terminal_velocity, terminal_velocity_sphere,
};
pub use freezing::{
    FreezingAccumulator, classical_nucleation_barrier, classical_nucleation_rate,
    heterogeneous_survival, heterogeneous_survival_at_temperature,
    homogeneous_survival_at_temperature, poisson_freezing_probability, poisson_survival,
};
pub use growth::{ice_crystal_mass_rate, spherical_ice_mass_rate};
pub use hail::{
    HailGrowthRegime, HailGrowthState, HailParticle, collection_mass_rate,
    hail_surface_heat_balance, mass_from_radius, wet_growth_limit_lwc, wet_growth_limit_mass_rate,
};
pub use icing::{
    CylinderIcing, IcingRegime, PrecipitationType, SurfaceIcing, classify_precipitation,
    cylinder_capture_rate_per_length, cylinder_icing, freezing_fraction_from_heat_flux,
    freezing_rain_ice_thickness_rate, ice_thickness_after, surface_icing, windward_factor,
};
pub use riming::{GRAUPEL_RIME_FRACTION_THRESHOLD, RimeClass, classify_graupel, riming_mass_rate};
pub use saturation::{
    PeakSupersaturation, clausius_clapeyron_pressure, peak_supersaturation_over_ice,
};
pub use units::{
    ActiveSiteDensity, CapacitancePerMass, Diffusivity, DynamicViscosity, EnergyPerTemperature,
    HeatFlux, HeatTransferCoefficient, MassFlux, MassPerLength, MassRate, MassRatePerLength,
    NucleationRate, NumberDensity, NumberPerMass, SpecificEnergy, SpecificHeat, SurfaceEnergy,
    ThermalConductivity,
};
pub use wbf::{MixedPhaseParcel, PhaseThermodynamics, evolve_mixed_phase, step_mixed_phase};

/// Reference Celsius zero in kelvin: 0 °C = 273.15 K by definition of the
/// degree Celsius (SI, BIPM).
///
/// Terms: PH-09-020, PH-09-021
pub const CELSIUS_ZERO_K: f64 = 273.15;
