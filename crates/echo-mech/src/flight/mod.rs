//! Flight mechanics: falling, projectile motion, drag, buoyancy, added mass,
//! rotating-sphere lift, wind fields, rotating frames, variable-mass rockets,
//! and adaptive integration with ground-impact detection.
//!
//! This module implements terms PH-03-005 (falling), PH-03-006 (projectile
//! motion), PH-03-028 (drag), PH-03-029 (lift), PH-03-030 (buoyancy),
//! PH-03-031 (centrifugal), PH-03-032 (Coriolis), PH-03-044 (reaction
//! propulsion) and PH-03-045 (variable mass).
//!
//! Equations and model assumptions are documented in each submodule. All
//! public quantities use `echo_core::units` typed values; internal integration
//! works in `f64` SI components.
//!
//! Terms: PH-03-005, PH-03-006, PH-03-028, PH-03-029, PH-03-030, PH-03-031, PH-03-032, PH-03-044, PH-03-045

pub mod drag;
pub mod dynamics;
pub mod integrate;
pub mod rotating;
pub mod variable_mass;
pub mod vector;

pub use drag::{
    DragLaw, DynamicViscosity, SPHERE_DRAG_MAX_REYNOLDS, quadratic_drag_force,
    sphere_drag_coefficient, sphere_reynolds_number, stokes_drag_force,
};
pub use dynamics::{
    ConstantWind, FlightConfig, FlightState, GroundImpact, LinearShearWind, NoWind,
    SPHERE_ADDED_MASS_COEFFICIENT, WindField, added_mass, added_mass_sphere, buoyant_force,
    flight_acceleration, integrate_flight, lift_force_from_coefficient, magnus_force,
    simulate_to_ground, sphere_cross_section, sphere_volume, submerged_sphere_volume,
};
pub use integrate::{IntegrationOptions, StepTolerance};
pub use rotating::{
    AngularVelocity, RotatingFrame, centrifugal_acceleration, coriolis_acceleration,
    inertial_velocity_from_rotating, rotating_frame_acceleration, rotating_velocity_from_inertial,
    rotation_vector_local,
};
pub use variable_mass::{
    MassFlowRate, RocketConfig, RocketState, meshchersky_acceleration, simulate_rocket_burn,
    tsiolkovsky_delta_v,
};
pub use vector::Vector3;

use core::fmt;

/// Errors returned by the flight module.
///
/// Terms: PH-03-005, PH-03-006, PH-03-028, PH-03-044
#[derive(Debug, Clone, PartialEq)]
pub enum FlightError {
    /// A physical or numerical argument is invalid.
    InvalidArgument(&'static str),
    /// The sphere drag correlation was evaluated outside `0 < Re <= 1e6`.
    ReynoldsOutOfRange {
        /// The offending Reynolds number.
        reynolds: f64,
    },
    /// No ground crossing occurred within the requested time window.
    GroundNotReached,
    /// The adaptive step size underflowed before reaching the requested time.
    StepSizeUnderflow,
    /// The integration exceeded its maximum number of step attempts.
    StepLimitExceeded,
    /// The derivative or state contained a non-finite value.
    IntegrationFailed,
}

impl fmt::Display for FlightError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArgument(msg) => write!(f, "invalid flight argument: {msg}"),
            Self::ReynoldsOutOfRange { reynolds } => {
                write!(f, "Reynolds number {reynolds} is outside (0, 1e6]")
            }
            Self::GroundNotReached => write!(f, "ground was not reached in the time window"),
            Self::StepSizeUnderflow => write!(f, "adaptive step size underflowed"),
            Self::StepLimitExceeded => write!(f, "maximum number of integration steps exceeded"),
            Self::IntegrationFailed => write!(f, "flight integration failed"),
        }
    }
}

impl std::error::Error for FlightError {}
