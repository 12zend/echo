//! Scalar diffraction, diffraction gratings, multilayer interference and the
//! coherence effects built on them (Newton rings, moire, speckle).
//!
//! Scope: the scalar theory of diffraction (Fraunhofer and Fresnel), the
//! grating equation with the scalar efficiency of a sawtooth profile, the
//! characteristic-matrix method for multilayers in s and p polarization with
//! absorption and oblique incidence, evanescent fields, and the coherent
//! speckle statistics. Vector effects beyond the scalar approximation are
//! out of scope.
//!
//! Angles are plain radians measured from the surface normal (dimensionless).
//! Lengths and wavelengths use the typed `echo_core::units::Length`.
//!
//! Terms: PH-08-032, PH-08-050, PH-08-077, PH-08-080, PH-08-091, PH-08-092,
//! PH-08-103, PH-08-104, PH-08-105

pub mod aperture;
pub mod bessel;
pub mod fresnel_diffraction;
pub mod grating;
pub mod moire;
pub mod multilayer;
pub mod newton;
pub mod speckle;

/// Errors for invalid inputs to the wave-optics functions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveError {
    /// The wavelength is not a finite positive number.
    InvalidWavelength,
    /// A size (aperture width, pitch, radius, thickness) is not valid for the call.
    InvalidSize,
    /// An angle is not finite.
    InvalidAngle,
    /// The input is outside the validity range of the chosen approximation.
    OutsideValidity,
}
