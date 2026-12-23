//! Snow, sea ice, frozen ground and frost action in the hydrosphere.
//!
//! Scope: Stefan-type ice growth with and without a snow cover, brine rejection by
//! salt conservation (PH-10-012, PH-10-027), permafrost active-layer thaw and an
//! enthalpy column solver (PH-10-018), degree-day and energy-balance snowmelt
//! (PH-10-033), isothermal snow grain growth and a steady compaction profile
//! (PH-10-034), and frost needles and frost heave with an explicit water budget
//! (PH-10-035, PH-10-036).
//!
//! Material properties are passed as arguments or struct fields by the caller; this
//! module does not carry hidden default values. Thermodynamic constants whose
//! origins are unverified are documented as such at the point of use.
//!
//! Terms: PH-10-012, PH-10-018, PH-10-027, PH-10-033, PH-10-034, PH-10-035, PH-10-036

pub mod frost;
pub mod permafrost;
pub mod sea_ice;
pub mod snow;

use echo_core::units::{Dim, Quantity};
use typenum::{N1, N2, N3, P1, P2, Z0};

/// Thermal conductivity, W m^-1 K^-1.
///
/// Terms: PH-10-012, PH-10-018, PH-10-033
pub type ThermalConductivity<T = f64> = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Volumetric heat capacity, J m^-3 K^-1.
///
/// Terms: PH-10-018
pub type VolumetricHeatCapacity<T = f64> = Quantity<Dim<N1, P1, N2, Z0, N1, Z0, Z0>, T>;

/// Volumetric latent heat, J m^-3.
///
/// Terms: PH-10-018
pub type VolumetricLatentHeat<T = f64> = Quantity<Dim<N1, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Specific energy, J kg^-1.
///
/// Terms: PH-10-012, PH-10-018, PH-10-027, PH-10-033
pub type SpecificEnergy<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Heat flux per unit area, W m^-2.
///
/// Terms: PH-10-033
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Temperature gradient, K m^-1.
///
/// Terms: PH-10-035, PH-10-036
pub type TemperatureGradient<T = f64> = Quantity<Dim<N1, Z0, Z0, Z0, P1, Z0, Z0>, T>;

/// Mass flux per unit area, kg m^-2 s^-1.
///
/// Terms: PH-10-034
pub type MassFlux<T = f64> = Quantity<Dim<N2, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Dynamic viscosity, Pa s (kg m^-1 s^-1).
///
/// Terms: PH-10-034
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Specific surface area, m^2 kg^-1.
///
/// Terms: PH-10-034
pub type AreaPerMass<T = f64> = Quantity<Dim<P2, N1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Energy per unit area, J m^-2.
///
/// Terms: PH-10-018, PH-10-035
pub type ArealEnergy<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Errors from the cryosphere models.
///
/// Terms: PH-10-012, PH-10-018, PH-10-027, PH-10-033, PH-10-034, PH-10-035, PH-10-036
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CryosphereError {
    /// A material or geometric parameter is negative, zero where positivity is required,
    /// or not finite.
    InvalidParameter(&'static str),
    /// A state or one of the inputs lies outside the model's applicability range.
    OutOfRange(&'static str),
    /// An iterative solver did not converge.
    NoConvergence,
}

impl std::fmt::Display for CryosphereError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidParameter(name) => write!(f, "invalid cryosphere parameter: {name}"),
            Self::OutOfRange(name) => {
                write!(f, "cryosphere input outside applicability range: {name}")
            }
            Self::NoConvergence => write!(f, "cryosphere iteration did not converge"),
        }
    }
}

impl std::error::Error for CryosphereError {}

/// Requires a finite, positive value.
pub(crate) fn positive(value: f64, name: &'static str) -> Result<f64, CryosphereError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(CryosphereError::InvalidParameter(name))
    }
}

/// Requires a finite, non-negative value.
pub(crate) fn non_negative(value: f64, name: &'static str) -> Result<f64, CryosphereError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(CryosphereError::InvalidParameter(name))
    }
}

/// Requires a finite value.
pub(crate) fn finite(value: f64, name: &'static str) -> Result<f64, CryosphereError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CryosphereError::InvalidParameter(name))
    }
}
