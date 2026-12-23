//! Aeolian sand transport: saltation flux, dune and ripple evolution (T-0283).
//!
//! The model is the Bagnold saltation flux with a threshold
//! ([`flux::bagnold_flux`]), a spatial saturation lag of length `L` on the
//! flux, and the bed mass balance `∂h/∂t = −(1/ρ_b) ∂q/∂x` (PH-13-031, PH-13-032).
//!
//! The friction-velocity perturbation over gentle relief is linear:
//!
//! ```text
//! u* = u*_0 [ 1 + α_r · L_lin(h) + α_s · ∂h/∂x ]
//! ```
//!
//! where `L_lin` is the linear-theory relief speed-up (`|k| h` for a mode in
//! one horizontal dimension, from potential flow over a wavy surface decaying
//! upward as `exp(−|k| z)`), `α_r` is its dimensionless response coefficient,
//! and `α_s` is the windward-slope acceleration / lee deceleration
//! coefficient. Both coefficients are empirical or model-dependent and are
//! supplied by the caller; no default is assumed because the card marks them
//! as unverified. The saturation lag turns the relief response into a
//! wavelength-selecting instability: the fastest-growing ripple wavelength is
//! finite and given analytically in [`linear::fastest_growth`].
//!
//! The grid solver ([`field::DuneField`]) is spectral along the wind (`x`,
//! periodic, length a power of two) and finite-volume in the cross-wind
//! direction (`z`); slopes above the angle of repose are relaxed by
//! mass-conserving avalanching ([`field::DuneField::avalanche`]).
//!
//! Terms: PH-13-031, PH-13-032

pub mod field;
pub mod flux;
pub mod linear;
pub mod model;

use std::fmt;

pub use field::DuneField;
pub use flux::{
    BagnoldParams, MassFlux, bagnold_flux, flux_logarithmic_sensitivity,
    threshold_friction_velocity,
};
pub use linear::{
    FastestGrowth, GrowthRate, fastest_growth, linear_growth, marginal_wavenumber, phase_speed,
    wavelength_of,
};
pub use model::AeolianModel;

/// Error of the aeolian model: invalid input, outside the range of the closure,
/// or a non-converged relaxation.
///
/// Terms: PH-13-031, PH-13-032
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AeolianError {
    /// A parameter is non-finite, non-positive or otherwise invalid.
    InvalidParameter(&'static str),
    /// An intermediate physical state left the applicability range.
    OutOfRange(&'static str),
    /// An iterative relaxation did not converge within its sweep budget.
    NotConverged(&'static str),
}

impl fmt::Display for AeolianError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => write!(f, "aeolian: invalid parameter: {msg}"),
            Self::OutOfRange(msg) => write!(f, "aeolian: out of range: {msg}"),
            Self::NotConverged(msg) => write!(f, "aeolian: not converged: {msg}"),
        }
    }
}

impl std::error::Error for AeolianError {}
