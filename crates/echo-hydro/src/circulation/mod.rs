//! Ocean circulation, tides and stratification (T-0286).
//!
//! Scope (PH-10-001, PH-10-002, PH-10-004, PH-10-006, PH-10-007, PH-10-011, PH-10-022):
//!
//! - `ekman`: the steady Ekman layer under a constant eddy viscosity (Ekman, 1905):
//!   the closed-form spiral, the depth scale `D = sqrt(2 A_z / |f|)`, and the
//!   transport `M = (tau_y, -tau_x) / (rho_0 f)` (NH sign convention).
//! - `geostrophic`: the geostrophic balance `f u = -g d(eta)/dy`, `f v = g d(eta)/dx`.
//! - `sverdrup`: the Sverdrup (1947) interior transport `V = curl(tau) / (rho_0 beta)`.
//! - `stommel`: the exact separable solution of the Stommel (1948) gyre for a sinusoidal
//!   wind curl, with the western boundary layer of width `delta = r / beta`. The
//!   Sverdrup interior is recovered only when `r -> 0`.
//! - `upwelling`: the Ekman pumping velocity `w_E = curl(tau) / (rho_0 f)`.
//! - `beta_plane`: the linear shallow-water dispersion on an f-plane and the
//!   quasi-geostrophic Rossby wave on a beta-plane, and the Kelvin wave decay scale.
//! - `bay`: the Merian seiche periods, the tidal-current amplitude of a progressive
//!   wave, and the free oscillation of a closed rectangular basin.
//! - `stratification`: the buoyancy frequency and the linear equation of state.
//!
//! Not implemented here: the coastal upwelling from alongshore stress (PH-10-004 T1,
//! the offshore-transport boundary condition is not verified), the three-layer and
//! three-dimensional models (T2/T3), the Munk (1950) western layer, the convection
//! adjustment (PH-10-005) and the Laplace tidal equation for the open ocean (PH-10-006 T1).
//!
//! Constants are not stored here. Physical constants and seawater properties are
//! passed in as typed arguments, and their sources are listed in each module's docs.
//!
//! Terms: PH-10-001, PH-10-002, PH-10-004, PH-10-006, PH-10-007, PH-10-011, PH-10-022

pub mod bay;
pub mod beta_plane;
pub mod ekman;
pub mod geostrophic;
pub mod stommel;
pub mod stratification;
pub mod sverdrup;
pub mod upwelling;

use core::fmt;

use echo_core::units::{Dim, Frequency, Quantity};
use typenum::{N1, N2, P2, P3, Z0};

/// Kinematic viscosity or diffusivity, in `m^2 s^-1`.
///
/// Terms: PH-10-002
pub type KinematicViscosity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Volume transport streamfunction `psi`, in `m^3 s^-1`. Its x-gradient is the
/// per-unit-width meridional transport.
///
/// Terms: PH-10-002
pub type VolumeFlux<T = f64> = Quantity<Dim<P3, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Curl of a wind stress, in `Pa m^-1`, that is `kg m^-2 s^-2`.
///
/// Terms: PH-10-002, PH-10-004
pub type StressCurl<T = f64> = Quantity<Dim<N2, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Meridional gradient of the Coriolis parameter `beta`, in `m^-1 s^-1`.
///
/// Terms: PH-10-001, PH-10-002
pub type Beta<T = f64> = Quantity<Dim<N1, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Errors from the circulation relations.
///
/// Terms: PH-10-001, PH-10-002
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CirculationError {
    /// A value is not finite, or is non-positive where a positive value is required.
    InvalidInput,
    /// The relation is used outside its applicability range (for example the
    /// geostrophic balance at low latitude).
    OutOfRange,
}

impl fmt::Display for CirculationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput => write!(f, "circulation input is not finite or not positive"),
            Self::OutOfRange => write!(f, "value is outside the applicability range"),
        }
    }
}

impl std::error::Error for CirculationError {}

/// Coriolis parameter `f = 2 Omega sin(latitude)`, positive in the northern hemisphere.
///
/// `angular_velocity` is the planet's rotation rate `Omega` (the value is in
/// `params/env/planet.toml` as `env.planet.angular_velocity`). The relation is the
/// standard definition (for example Gill, 1982, *Atmosphere-Ocean Dynamics*, §4.2; the
/// edition is unverified).
///
/// Terms: PH-10-001
pub fn coriolis_parameter(angular_velocity: Frequency<f64>, latitude_rad: f64) -> Frequency<f64> {
    Frequency::new(2.0 * angular_velocity.value() * latitude_rad.sin())
}

/// Returns `Ok(())` when `value` is finite and strictly positive.
pub(crate) fn require_positive(value: f64) -> Result<(), CirculationError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(CirculationError::InvalidInput)
    }
}
