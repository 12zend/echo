//! Physical quantity aliases used by the ice and hail module.
//!
//! All aliases are built from `echo_core::units` dimensions so that public API
//! signatures stay dimension-checked.
//!
//! Terms: PH-09-016, PH-09-046

use core::ops::Div;

use echo_core::units::{
    Area, Dimensionless, Energy, Length, Mass, Power, Temperature, Time, Volume,
};

/// Specific energy (J kg^-1), e.g. latent heat.
///
/// Terms: PH-09-016
pub type SpecificEnergy = <Energy as Div<Mass>>::Output;

/// Specific heat capacity (J kg^-1 K^-1).
///
/// Terms: PH-09-016
pub type SpecificHeat = <SpecificEnergy as Div<Temperature>>::Output;

/// Energy per unit temperature (J K^-1).
///
/// Terms: PH-09-019
pub type EnergyPerTemperature = <Energy as Div<Temperature>>::Output;

/// Mass rate (kg s^-1).
///
/// Terms: PH-09-016
pub type MassRate = <Mass as Div<Time>>::Output;

/// Mass flux onto a surface (kg m^-2 s^-1).
///
/// Terms: PH-09-021
pub type MassFlux = <MassRate as Div<Area>>::Output;

/// Mass rate per unit length (kg m^-1 s^-1).
///
/// Terms: PH-09-021
pub type MassRatePerLength = <MassRate as Div<Length>>::Output;

/// Mass per unit length (kg m^-1).
///
/// Terms: PH-09-048
pub type MassPerLength = <Mass as Div<Length>>::Output;

/// Heat flux (W m^-2).
///
/// Terms: PH-09-021
pub type HeatFlux = <Power as Div<Area>>::Output;

/// Convective heat transfer coefficient (W m^-2 K^-1).
///
/// Terms: PH-09-021
pub type HeatTransferCoefficient = <HeatFlux as Div<Temperature>>::Output;

/// Power per unit length (W m^-1).
///
/// Terms: PH-09-016
pub type PowerPerLength = <Power as Div<Length>>::Output;

/// Thermal conductivity (W m^-1 K^-1).
///
/// Terms: PH-09-016
pub type ThermalConductivity = <PowerPerLength as Div<Temperature>>::Output;

/// Diffusivity or kinematic viscosity (m^2 s^-1).
///
/// Terms: PH-09-016
pub type Diffusivity = <Area as Div<Time>>::Output;

/// Dynamic viscosity (kg m^-1 s^-1 = Pa s).
///
/// Terms: PH-09-046
pub type DynamicViscosity = <MassPerLength as Div<Time>>::Output;

/// Surface energy density or surface tension (J m^-2).
///
/// Terms: PH-09-019
pub type SurfaceEnergy = <Energy as Div<Area>>::Output;

/// Number density (m^-3).
///
/// Terms: PH-09-019
pub type NumberDensity = <Dimensionless as Div<Volume>>::Output;

/// Nucleation rate coefficient (m^-3 s^-1).
///
/// Terms: PH-09-019
pub type NucleationRate = <NumberDensity as Div<Time>>::Output;

/// Active ice-nucleating site density on a surface (m^-2).
///
/// Terms: PH-09-019
pub type ActiveSiteDensity = <Dimensionless as Div<Area>>::Output;

/// Capacitance per unit mass of dry air (m kg^-1).
///
/// Terms: PH-09-016
pub type CapacitancePerMass = <Length as Div<Mass>>::Output;

/// Particle number per unit mass of dry air (kg^-1).
///
/// Terms: PH-09-016
pub type NumberPerMass = <Dimensionless as Div<Mass>>::Output;
