//! Thermal radiation of hot soot and its transfer along a path (PH-12-009).
//!
//! Planck spectral radiance `I_b(λ,T) = c₁ / (π λ⁵ (exp(c₂/(λT)) − 1))` with
//! `c₁ = 2πhc²` and `c₂ = hc/k` (CODATA 2018; exact-decimal values listed below, unverified
//! against the CODATA text in this run). The total exitance is `σT⁴`, with
//! `σ = c₁ π⁴ / (15 c₂⁴)`, which the tests check by quadrature.
//!
//! Transfer along a path with piecewise-constant absorption `κ` and emission `j`
//! (`dI/ds = j − κI`) is advanced exactly within each segment:
//! `I' = I e^{−κΔs} + (j/κ)(1 − e^{−κΔs})`.
//!
//! Terms: PH-12-009

use echo_core::units::{
    Dim, InverseLength, Length, Quantity, Radiance, SpectralRadiance, Temperature,
};
use typenum::consts::{N2, N3, P1, Z0};

use super::{DiffusionError, positive};

/// Stefan–Boltzmann constant σ, W m⁻² K⁻⁴ (CODATA 2018; unverified text).
pub const STEFAN_BOLTZMANN: f64 = 5.670_374_419e-8;
/// First radiation constant `c₁ = 2πhc²`, W m² (CODATA 2018; unverified text).
pub const FIRST_RADIATION_CONSTANT: f64 = 3.741_771_852e-16;
/// Second radiation constant `c₂ = hc/k`, m K (CODATA 2018; unverified text).
pub const SECOND_RADIATION_CONSTANT: f64 = 1.438_776_877e-2;

/// Spectral emission coefficient `j_λ`, W m⁻³ sr⁻¹ m⁻¹ (kg m⁻² s⁻³).
///
/// Terms: PH-12-009
pub type SpectralEmission<T = f64> = Quantity<Dim<N2, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// One segment of a ray: length, absorption coefficient and emission coefficient.
///
/// Terms: PH-12-009
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathSegment {
    /// Length of the segment.
    pub length: Length,
    /// Absorption coefficient `κ_λ` of the segment.
    pub absorption: InverseLength,
    /// Emission coefficient `j_λ` of the segment.
    pub emission: SpectralEmission,
}

/// Planck spectral radiance `I_b(λ, T)`, W m⁻² sr⁻¹ m⁻¹.
///
/// Terms: PH-12-009
pub fn planck_spectral_radiance(
    wavelength: Length,
    temperature: Temperature,
) -> Result<SpectralRadiance, DiffusionError> {
    let lambda = positive("wavelength", wavelength.value())?;
    let t = positive("temperature", temperature.value())?;
    let x = SECOND_RADIATION_CONSTANT / (lambda * t);
    let value = FIRST_RADIATION_CONSTANT / (std::f64::consts::PI * lambda.powi(5) * x.exp_m1());
    Ok(SpectralRadiance::new(value))
}

/// Total blackbody exitance `σT⁴`, W m⁻².
///
/// Terms: PH-12-009
pub fn blackbody_exitance(temperature: Temperature) -> Result<Radiance, DiffusionError> {
    let t = positive("temperature", temperature.value())?;
    Ok(Radiance::new(STEFAN_BOLTZMANN * t.powi(4)))
}

/// Radiance after marching through `segments` from `incoming`.
///
/// Each segment is solved exactly for constant coefficients. Coefficients are taken per
/// segment, so a smooth path is second-order accurate when the segment coefficients are
/// evaluated at the segment midpoints (see the tests).
///
/// Terms: PH-12-009
pub fn march(
    incoming: SpectralRadiance,
    segments: &[PathSegment],
) -> Result<SpectralRadiance, DiffusionError> {
    let mut intensity = incoming.value();
    for seg in segments {
        let ds = seg.length.value();
        let kappa = seg.absorption.value();
        let j = seg.emission.value();
        if !(ds.is_finite() && ds >= 0.0) {
            return Err(DiffusionError::OutOfRange {
                quantity: "segment length",
                value: ds,
            });
        }
        if !(kappa.is_finite() && kappa >= 0.0) {
            return Err(DiffusionError::OutOfRange {
                quantity: "absorption",
                value: kappa,
            });
        }
        let tau = kappa * ds;
        if tau == 0.0 {
            intensity += j * ds;
        } else {
            let attenuation = (-tau).exp();
            let one_minus = -(-tau).exp_m1();
            intensity = intensity * attenuation + (j / kappa) * one_minus;
        }
    }
    Ok(SpectralRadiance::new(intensity))
}
