//! Granular media: discrete-element particles, Hertz-Mindlin contacts,
//! rigid walls, Janssen stress and the angle of repose.
//!
//! This module is the T2 DEM realisation of the granular cards:
//!
//! - PH-04-023 granular flow: spherical particles, Hertz normal force with
//!   viscous damping, Mindlin incremental tangential force with Coulomb
//!   friction, rolling resistance, plane/cylinder/triangle walls, cell-list
//!   neighbour search and deterministic parallelism.
//! - PH-04-025 arch formation: Janssen's vertical-stress law and cylindrical
//!   containers (wall friction supports part of the weight).
//! - PH-04-057 jamming: Hertz contact law `F_n ~ delta^(3/2)`.
//! - PH-04-058 force chains: Hertz contact and Janssen stress.
//! - PH-04-060 angle of repose: Coulomb infinite-slope criterion and DEM
//!   piles whose slope angle increases with friction.
//!
//! # Determinism
//!
//! Contacts are built in sorted key order, evaluated in parallel, and reduced
//! sequentially in that order. The result does not depend on the Rayon thread
//! count or on the order in which particles were added (up to floating-point
//! summation order, which is fixed by the sorted keys).
//!
//! Terms: PH-04-023, PH-04-025, PH-04-057, PH-04-058, PH-04-060

mod analytic;
mod contact;
mod math;
mod particle;
mod wall;
mod world;

pub use analytic::{
    Angle, Stiffness, coulomb_critical_angle, coulomb_slope_stable, hertz_contact_time,
    hertz_elastic_force, jansen_saturation_stress, jansen_vertical_stress,
    mindlin_tangential_stiffness,
};
pub use contact::Material;
pub use particle::{MomentOfInertia, Particle};
pub use wall::Wall;
pub use world::World;

/// Errors reported when a granular relation is used outside its documented
/// domain of applicability.
///
/// Terms: PH-04-023, PH-04-025, PH-04-057, PH-04-060
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GranularError {
    /// A parameter was non-finite or outside its physical range.
    InvalidParameter(&'static str),
}

impl core::fmt::Display for GranularError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidParameter(name) => {
                write!(f, "invalid granular parameter: {name}")
            }
        }
    }
}

impl std::error::Error for GranularError {}
