//! Diffusion flames (PH-12-004): the Burke–Schumann mixing-fraction solution of a
//! circular fuel jet, the stoichiometric mixture fraction and composition, the
//! two-equation soot model (PH-12-008), soot and band emission along a path
//! (PH-12-009, PH-12-010), and the colour of the emitted light.
//!
//! Units: lengths are [`Length`], velocities [`Velocity`], temperatures
//! [`Temperature`]; dimensionless quantities are [`Dimensionless`].
//! Internal arithmetic is `f64`.
//!
//! Terms: PH-12-004, PH-12-008, PH-12-009, PH-12-010

pub mod buoyant;
pub mod emission;
pub mod hankel;
pub mod mixture;
pub mod radiation;
pub mod soot;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, P2, Z0};

/// Mass diffusivity, m² s⁻¹.
///
/// Terms: PH-12-004
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Error for the diffusion-flame models: an input is outside the range where the model applies.
///
/// Terms: PH-12-004
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DiffusionError {
    /// The named quantity has a value that the model does not accept.
    OutOfRange {
        /// Name of the offending quantity.
        quantity: &'static str,
        /// The value that was given.
        value: f64,
    },
}

impl core::fmt::Display for DiffusionError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DiffusionError::OutOfRange { quantity, value } => {
                write!(f, "{quantity} = {value} is outside the range of the model")
            }
        }
    }
}

impl std::error::Error for DiffusionError {}

/// Checks that `value` is finite and strictly positive.
pub(crate) fn positive(quantity: &'static str, value: f64) -> Result<f64, DiffusionError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(DiffusionError::OutOfRange { quantity, value })
    }
}
