//! Scattering, atmospheric attenuation and dispersion models of T-0353.
//!
//! The module supplies the reference models used by the `scattering` labs:
//!
//! - [`phase`]: general scattering, Henyey–Greenstein phase function, forward and backward
//!   scattering (PH-08-012, PH-08-019, PH-08-020);
//! - [`inelastic`]: elastic scattering, Raman and Brillouin scattering (PH-08-015, PH-08-016,
//!   PH-08-017, PH-08-018);
//! - [`atmosphere`]: Rayleigh and aerosol scattering of the atmosphere, air mass and beam
//!   attenuation (PH-08-023, PH-08-025);
//! - [`dispersion`]: phase and group velocity, optical path and two-beam interference
//!   (PH-08-030, PH-08-039, PH-08-040);
//! - [`crate::scattering::attenuation`]: point-source irradiance with distance and extinction
//!   (PH-08-028).
//!
//! All lengths are SI [`Length`] values, frequencies are [`Frequency`], and dimensionless
//! indices and ratios are `f64`.
//!
//! Terms: PH-08-012, PH-08-015, PH-08-016, PH-08-017, PH-08-018, PH-08-019, PH-08-020,
//! PH-08-023, PH-08-025, PH-08-028, PH-08-030, PH-08-039, PH-08-040

pub mod atmosphere;
pub mod attenuation;
pub mod dispersion;
pub mod inelastic;
pub mod phase;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N3, P1, Z0};

/// Irradiance (W m^-2), i.e. M T^-3 in SI base dimensions (the steradian is dimensionless).
///
/// Terms: PH-08-028
pub type Irradiance<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Errors of the scattering and dispersion models.
///
/// Terms: PH-08-012, PH-08-028, PH-08-039
#[derive(Debug, Clone, PartialEq)]
pub enum ScatteringError {
    /// An input is not finite or lies outside its physical domain.
    ///
    /// Terms: PH-08-012
    InvalidInput(String),
    /// A wavelength or frequency left the domain in which the model is defined.
    ///
    /// Terms: PH-08-015, PH-08-016, PH-08-025
    OutOfRange(String),
    /// A dispersion material model rejected the wavelength.
    ///
    /// Terms: PH-08-039, PH-08-040
    Dispersion(String),
}

impl core::fmt::Display for ScatteringError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::InvalidInput(message) | Self::OutOfRange(message) | Self::Dispersion(message) => {
                f.write_str(message)
            }
        }
    }
}

impl std::error::Error for ScatteringError {}

pub(crate) fn invalid(message: impl Into<String>) -> ScatteringError {
    ScatteringError::InvalidInput(message.into())
}

pub(crate) fn out_of_range(message: impl Into<String>) -> ScatteringError {
    ScatteringError::OutOfRange(message.into())
}

pub(crate) fn check_positive(value: f64, name: &str) -> Result<f64, ScatteringError> {
    if value.is_finite() && value > 0.0 {
        Ok(value)
    } else {
        Err(invalid(format!(
            "{name} must be finite and positive, got {value}"
        )))
    }
}
