//! Ageing of materials: corrosion and rust (PH-27-017, PH-11-028, PH-11-051),
//! oxide growth (PH-11-050; parabolic law PH-11-012) and fading of dyes (PH-27-018).
//!
//! Modules:
//! - [`units`]: typed SI quantities used in the public API.
//! - [`constants`]: fundamental constants and atomic masses, with sources.
//! - [`corrosion`]: Faraday mass loss, oxygen diffusion limit, mixed potential
//!   of two Tafel branches (closed form and bisection).
//! - [`oxide`]: parabolic and logarithmic growth laws, Pilling–Bedworth volume
//!   balance and stoichiometric mass balance of rust formation.
//! - [`rust_layer`]: rust growth with the corrosion current limited by oxygen
//!   transport through the layer (reaction-limited early, √t late).
//! - [`fading`]: photon irradiance, first-order photobleaching from a spectral
//!   integral, the thick-layer closed form, Beer–Lambert absorption, and the
//!   Kubelka–Munk reflectance.
//!
//! Every public function that returns a physical quantity is typed; `f64` is used
//! only inside the function bodies. Inputs outside a model's validity range return
//! [`AgeingError`] instead of a silent value.

pub mod constants;
pub mod corrosion;
pub mod fading;
pub mod oxide;
pub mod rust_layer;
pub mod units;

/// Errors for inputs outside the validity range of a model or for invalid parameters.
///
/// Terms: PH-27-017
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AgeingError {
    /// A parameter is non-finite, non-positive where positive is required, or otherwise invalid.
    InvalidInput(&'static str),
    /// The model is not valid for the given inputs (for example, no root bracket was found).
    OutsideValidity(&'static str),
}

impl core::fmt::Display for AgeingError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::OutsideValidity(msg) => write!(f, "outside validity: {msg}"),
        }
    }
}

impl core::error::Error for AgeingError {}

/// Result type of the ageing models.
///
/// Terms: PH-27-017
pub type AgeingResult<T> = Result<T, AgeingError>;

/// Returns `x` if it is finite and strictly positive, otherwise an [`AgeingError`].
///
/// Terms: PH-27-017
pub(crate) fn positive(x: f64, what: &'static str) -> AgeingResult<f64> {
    if x.is_finite() && x > 0.0 {
        Ok(x)
    } else {
        Err(AgeingError::InvalidInput(what))
    }
}

/// Returns `x` if it is finite and non-negative, otherwise an [`AgeingError`].
///
/// Terms: PH-27-017
pub(crate) fn non_negative(x: f64, what: &'static str) -> AgeingResult<f64> {
    if x.is_finite() && x >= 0.0 {
        Ok(x)
    } else {
        Err(AgeingError::InvalidInput(what))
    }
}
