//! Climate and surface types of a procedural planet (T-0237).
//!
//! The chain is: orbit and spin → daily insolation ([`orbit`]) → a one-dimensional
//! (latitude) energy balance model with a seasonal cycle ([`ebm`]) → the zonal warmest and
//! coldest month temperatures, the precipitation shape and the potential evaporation → the
//! surface class fractions at each place, with the elevation lapse ([`classes`]).
//!
//! What this module does not do: it does not mix spectra (the caller mixes the reflectance
//! tables of `echo-optmat::natural` with the returned fractions), and it does not use real
//! maps or real elevation data (the caller supplies the elevation of a procedural terrain).
//!
//! Terms: PH-09-035, PH-08-007

pub mod classes;
pub mod ebm;
pub mod moisture;
pub mod orbit;

use std::fmt;

use typenum::consts::{N3, P1, Z0};

use echo_core::units::{Dim, Quantity};

/// Irradiance (power per area, W m⁻²). The SI dimension is kg s⁻³.
///
/// Terms: PH-09-035
pub type Irradiance<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Error of the climate module: a parameter is outside its range.
#[derive(Debug, Clone, PartialEq)]
pub struct ClimateError(pub String);

impl fmt::Display for ClimateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "climate: {}", self.0)
    }
}

impl std::error::Error for ClimateError {}

/// Kelvin and degree Celsius differ by this offset (exact by definition).
pub const KELVIN_OFFSET: f64 = 273.15;
