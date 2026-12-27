//! Sensor: photons to RAW (`docs/02_light_transport_and_observer.md` §4.3).
//!
//! The pipeline per pixel is:
//!
//! 1. expected photoelectrons `μ` (from a spectral irradiance, QE and exposure,
//!    see [`expected::expected_photoelectrons`], or supplied directly);
//! 2. Poisson shot noise on `μ` plus dark current (Poisson, rate per second);
//! 3. saturation at the full-well capacity;
//! 4. Gaussian readout noise (electrons rms);
//! 5. conversion gain (e⁻/DN), rounding, black level and ADC clipping → RAW.
//!
//! All randomness comes from [`echo_core::rng::Rng`] (AGENTS.md §1-6), so the
//! output is a pure function of the seed, the stream and the input.
//!
//! The parameter values used in tests are test values, not measured sensor
//! data. Real sensor profiles with sources are added in a later wave.
//!
//! Terms: PH-28-004, PH-20-002, PH-20-004, PH-20-015, PH-28-008

pub mod cfa;
pub mod expected;
pub mod noise;
pub mod overflow;
pub mod readout;

use core::fmt;

pub use expected::{SpectralIrradiance, expected_photoelectrons};
pub use noise::NoiseSource;
pub use readout::{Sensor, SensorParams, read_frame};

/// Error for invalid sensor parameters or spectra.
///
/// Terms: PH-28-008
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SensorError {
    /// A sensor parameter is out of its valid range.
    InvalidParameter(&'static str),
    /// A spectral table is empty, too short or not strictly increasing in wavelength.
    InvalidSpectrum(&'static str),
}

impl fmt::Display for SensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(what) => write!(f, "invalid sensor parameter: {what}"),
            Self::InvalidSpectrum(what) => write!(f, "invalid spectrum: {what}"),
        }
    }
}

impl std::error::Error for SensorError {}
