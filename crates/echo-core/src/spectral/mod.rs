//! Spectral representation: hero-wavelength sampling, per-wavelength values,
//! piecewise-linear spectra and CIE 1931 colour matching.
//!
//! Wavelengths are passed as [`crate::units::Length`]; the sampled range is
//! 360–830 nm (see [`wavelengths::LAMBDA_MIN_NM`] and [`wavelengths::LAMBDA_MAX_NM`]).
//!
//! Data: `data/color/cie/` (CIE 1931 2° colour-matching functions, CC BY-SA 4.0).
//!
//! Terms: PH-08-038, PH-16-013

pub mod cie;
pub mod sampled;
pub mod spectrum;
pub mod wavelengths;
pub mod xyz;

pub use cie::{Cmf, cie1931_2deg};
pub use sampled::SampledSpectrum;
pub use spectrum::{Spectrum, SpectrumError};
pub use wavelengths::{LAMBDA_MAX_NM, LAMBDA_MIN_NM, LAMBDA_RANGE_NM, SampledWavelengths};
pub use xyz::{spectrum_to_xyz, spectrum_to_xyz_normalized};
