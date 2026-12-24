//! Granular-flow and powder phenomena of T-0340.
//!
//! The module implements the T1 models of the cards
//! PH-04-014 (wear), PH-04-015 (erosion), PH-04-017 (adhesion),
//! PH-04-024 (particle segregation), PH-04-026 (avalanche),
//! PH-04-027 (dust emission), PH-04-056 (dilatancy),
//! PH-04-059 (Brazil-nut effect, small 2D DEM) and
//! PH-04-061 (caking).
//!
//! Terms: PH-04-014, PH-04-015, PH-04-017, PH-04-024, PH-04-026,
//! PH-04-027, PH-04-056, PH-04-059, PH-04-061

pub mod adhesion;
pub mod avalanche;
pub mod brazil_nut;
pub mod caking;
pub mod dilatancy;
pub mod dust;
pub mod erosion;
pub mod segregation;
pub mod wear;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, P1, P2, Z0};

pub use adhesion::{
    dmt_pull_off, hertz_contact_radius, jkr_contact_radius, jkr_force_displacement,
    jkr_normal_load, jkr_pull_off, work_of_adhesion,
};
pub use avalanche::{
    block_slide, sliding_acceleration, start_slope_threshold, stop_slope_threshold,
};
pub use brazil_nut::{BrazilNutResult, simulate_brazil_nut};
pub use caking::{
    capillary_force_sphere_plane, capillary_force_spheres, contact_angle_young, merge_bridges,
    surface_work,
};
pub use dilatancy::{
    dilatancy_rate, initial_void_ratio_from_height, peak_friction_angle, shear_layer,
};
pub use dust::{threshold_friction_velocity, transport_rate};
pub use erosion::{
    brittle_angle_factor, ductile_angle_factor, erode_wavy_surface, particle_erosion_rate,
    shear_erosion_rate,
};
pub use segregation::{segregation_profile, segregation_stationary_top, segregation_step};
pub use wear::{WearField, wear_field};

/// Surface energy / surface tension, M^1 T^-2 (J m^-2 = N m^-1 = kg s^-2).
///
/// Terms: PH-04-017, PH-04-061
pub type SurfaceEnergy<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Diffusivity, L^2 T^-1 (m^2 s^-1).
///
/// Terms: PH-04-024
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Mass flux per unit width, M^1 L^-1 T^-1 (kg m^-1 s^-1).
///
/// Terms: PH-04-027
pub type MassFlux<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Mass flux per unit area, M^1 L^-2 T^-1 (kg m^-2 s^-1).
///
/// Terms: PH-04-015
pub type MassFluxDensity<T = f64> = Quantity<Dim<N2, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Areal mass (fluence), M^1 L^-2 (kg m^-2).
///
/// Terms: PH-04-015
pub type ArealMass<T = f64> = Quantity<Dim<N2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Plane angle (dimensionless, rad).
///
/// Terms: PH-04-026, PH-04-056
pub type Angle<T = f64> = echo_core::units::Dimensionless<T>;

/// Errors reported when a granular-flow relation is used outside its domain.
///
/// Terms: PH-04-014, PH-04-015, PH-04-017, PH-04-024, PH-04-026,
/// PH-04-027, PH-04-056, PH-04-059, PH-04-061
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GranularFlowError {
    /// A parameter was non-finite or outside its documented range.
    InvalidParameter(&'static str),
}

impl core::fmt::Display for GranularFlowError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidParameter(name) => {
                write!(f, "invalid granular-flow parameter: {name}")
            }
        }
    }
}

impl std::error::Error for GranularFlowError {}

/// Validates a finite positive scalar.
pub(crate) fn positive(name: &'static str, value: f64) -> Result<f64, GranularFlowError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(GranularFlowError::InvalidParameter(name))
    }
}

/// Validates a finite non-negative scalar.
pub(crate) fn non_negative(name: &'static str, value: f64) -> Result<f64, GranularFlowError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(GranularFlowError::InvalidParameter(name))
    }
}
