//! Thin liquid films in the lubrication approximation.
//!
//! 担当用語: PH-05-061（マランゴニ対流）、PH-05-063（ワインの涙）、
//! PH-05-085（薄膜流れ）。
//!
//! The film thickness `h(x, t)` on a plane inclined by `theta` from the
//! horizontal obeys
//! `dh/dt + dQ/dx = 0`,
//! `Q = (h^3/(3 mu)) (rho g sin(theta) - rho g cos(theta) h_x + sigma h_xxx)`
//! (card `PH-05-085` T1), plus the Marangoni flux `h^2 tau_s / (2 mu)` for a
//! surface tension gradient `tau_s = d sigma / dx`.
//!
//! Sources: Nusselt (1916) and Oron, Davis & Bankoff (1997) are quoted by the
//! card; those references were not opened on this branch and are marked
//! unverified. The equations are derived from the lubrication approximation in
//! the doc comments.
//!
//! Terms: PH-05-061, PH-05-063, PH-05-085

use std::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, P1, P2, Z0};

pub mod film_solver;
pub mod gravity;
pub mod lubrication;

pub use film_solver::{FilmSolver, periodic_wavenumber};
pub use gravity::{
    GravityCurrent, huppert_current_profile, huppert_front_position, huppert_similarity_constant,
};
pub use lubrication::{
    FilmProperties, leveling_decay_rate, marangoni_closed_layer_surface_velocity,
    marangoni_closed_layer_velocity_profile, marangoni_free_film_flux,
    marangoni_free_film_surface_velocity, marangoni_free_film_velocity_profile,
    max_rayleigh_taylor_growth_rate, most_unstable_wavenumber, nusselt_flux, nusselt_mean_velocity,
    nusselt_surface_velocity, nusselt_velocity, rayleigh_taylor_growth_rate,
    wine_tear_height_scale, wine_tear_thickness_scale,
};

/// Dynamic viscosity, M L^-1 T^-1 (Pa s).
///
/// Terms: PH-05-085
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Surface tension, M T^-2 (N m^-1).
///
/// Terms: PH-05-061, PH-05-085
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Surface tension gradient (tangential stress), M L^-1 T^-2 (Pa = N m^-2).
///
/// Terms: PH-05-061
pub type SurfaceTensionGradient<T = f64> = Quantity<Dim<N1, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Flow rate per unit width, L^2 T^-1 (m^2 s^-1).
///
/// Terms: PH-05-085
pub type FlowRatePerWidth<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Errors from the thin-film models and solvers.
///
/// Terms: PH-05-061, PH-05-063, PH-05-085
#[derive(Debug, Clone, PartialEq)]
pub enum ThinFilmError {
    /// A physical input is non-positive or not finite.
    InvalidInput {
        /// Name of the offending quantity.
        quantity: &'static str,
        /// Why the value is rejected.
        reason: &'static str,
    },
    /// A parameter lies outside the validity range of the model.
    OutOfRange {
        /// Name of the quantity or model.
        quantity: &'static str,
        /// Accepted range.
        range: &'static str,
    },
}

impl fmt::Display for ThinFilmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput { quantity, reason } => {
                write!(f, "invalid {quantity}: {reason}")
            }
            Self::OutOfRange { quantity, range } => {
                write!(f, "{quantity} outside the supported range: {range}")
            }
        }
    }
}

impl std::error::Error for ThinFilmError {}

pub(crate) fn require_finite(value: f64, quantity: &'static str) -> Result<f64, ThinFilmError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(ThinFilmError::InvalidInput {
            quantity,
            reason: "must be finite",
        })
    }
}

pub(crate) fn require_positive(value: f64, quantity: &'static str) -> Result<f64, ThinFilmError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(ThinFilmError::InvalidInput {
            quantity,
            reason: "must be finite and strictly positive",
        })
    }
}

pub(crate) fn require_non_negative(
    value: f64,
    quantity: &'static str,
) -> Result<f64, ThinFilmError> {
    if value.is_finite() && value >= 0.0 {
        Ok(value)
    } else {
        Err(ThinFilmError::InvalidInput {
            quantity,
            reason: "must be finite and non-negative",
        })
    }
}
