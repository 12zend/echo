//! Ice-crystal optics: ray tracing in hexagonal prisms and plates, orientation
//! distributions, and angular scattering distributions of ice halos.
//!
//! Terms: PH-08-054, PH-08-113, PH-08-114, PH-08-115
//!
//! # Model and scope
//!
//! The model is geometric optics with Fresnel reflection/transmission in an
//! ideal right regular hexagonal prism (`HexPrism`): two basal faces and six
//! prism faces. Refractive index is supplied by the caller as a function of
//! wavelength (or as a scalar per trace), so this module contains no built-in
//! dispersion table. Polarization is tracked through Stokes `S0` and `S1`
//! (linear polarization); `U` and `V` are dropped. Incident sunlight is
//! unpolarized (`S0 = 1`, `S1 = 0`).
//!
//! Diffraction is *not* included: ice halo features such as the colorless 22°
//! ring broadening, the supernumerary arcs, and the extinction paradox
//! (geometric-optics cross-section `∫ (dC/dΩ) dΩ = A_projected` without the
//! diffraction term) lie outside this model. Surface roughness, crystal
//! imperfections, absorption (complex index), and ray paths with more than a
//! configured number of internal hits are also outside or truncated; truncated
//! energy is reported explicitly.
//!
//! Conventions:
//! - World frame: `+z` is zenith, `+x` is azimuth 0.
//! - Sky direction `u` is a unit vector pointing *from the observer toward the
//!   sky*, opposite to the propagation direction of the outgoing light ray.
//!   The sun direction `s` is defined the same way (toward the sun), so the
//!   scattering angle `Θ` satisfies `cos Θ = s · u`.
//! - Local crystal frame: `+z` is the crystallographic c-axis; basal faces are
//!   at `z = ±height/2`; prism face `k` (`k = 0..5`) has local outward normal
//!   `(cos(k π/3), sin(k π/3), 0)` and plane `n · r = apothem`.
//! - Angles are radians (`f64`); lengths use `echo_core::units`.
//!
//! Sources for the analytic prism relations are documented in [`prism`];
//! ray tracing follows Snell's law and the Fresnel equations implemented in
//! [`crate::fresnel`] (Born & Wolf, *Principles of Optics*, sec. 1.5).

pub mod crystal;
pub mod orientation;
pub mod prism;
pub mod scatter;

pub use crystal::{
    CrystalTrace, FaceId, FaceKind, HexPrism, OutgoingRay, PathKind, TraceConfig, trace_ray,
};
pub use orientation::{Orientation, OrientationDistribution};
pub use scatter::{
    HaloModel, ScatteredEnsemble, SkyDistribution, SkyGrid, WeightedRay, sun_direction,
};

/// Errors returned by the ice-halo model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaloError {
    /// Crystal dimensions must be finite and strictly positive.
    InvalidShape,
    /// A direction vector or its normalization is invalid.
    InvalidDirection,
    /// The ice refractive index must be finite and greater than the air index 1.
    InvalidRefractiveIndex,
    /// Trace configuration is out of range (`max_internal_hits >= 1`,
    /// `0 <= min_power <= 1` and finite).
    InvalidConfig,
    /// An orientation quaternion is not finite or has zero norm.
    InvalidOrientation,
    /// Orientation spread parameter (concentration) is not finite and positive.
    InvalidSpread,
    /// Solar elevation is outside `[-π/2, π/2]` or not finite.
    InvalidSunElevation,
    /// Prism apex angle is outside `(0, π)` or not finite.
    InvalidApexAngle,
    /// No real refracted ray exists for the requested prism geometry.
    TotalInternalReflection,
    /// Number of Monte Carlo samples must be at least one.
    InvalidSampleCount,
    /// Sky grid edges are invalid (need at least two strictly increasing finite
    /// edges per axis; elevation in `[-π/2, π/2]`, azimuth in `[-π, π]`).
    InvalidGrid,
    /// Wavelength must be finite and strictly positive.
    InvalidWavelength,
}

impl core::fmt::Display for HaloError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let msg = match self {
            HaloError::InvalidShape => "invalid crystal dimensions",
            HaloError::InvalidDirection => "invalid direction vector",
            HaloError::InvalidRefractiveIndex => "invalid ice refractive index",
            HaloError::InvalidConfig => "invalid trace configuration",
            HaloError::InvalidOrientation => "invalid orientation quaternion",
            HaloError::InvalidSpread => "invalid orientation spread",
            HaloError::InvalidSunElevation => "invalid solar elevation",
            HaloError::InvalidApexAngle => "invalid prism apex angle",
            HaloError::TotalInternalReflection => "no real refracted ray for this geometry",
            HaloError::InvalidSampleCount => "sample count must be at least one",
            HaloError::InvalidGrid => "invalid sky grid",
            HaloError::InvalidWavelength => "invalid wavelength",
        };
        f.write_str(msg)
    }
}

impl std::error::Error for HaloError {}
