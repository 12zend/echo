//! Participating media: homogeneous absorption and scattering, and the Henyey–Greenstein
//! phase function. The path tracer samples free flights with these (T-0051).
//!
//! Terms: PH-08-093, PH-08-022, PH-08-029

pub mod heterogeneous;
mod homogeneous;
mod phase;

use core::fmt;

use echo_core::spectral::Spectrum;
use echo_core::units::{InverseLength, Length};

pub use homogeneous::{Collision, CollisionEvent, HomogeneousMedium, attenuation};
pub use phase::HenyeyGreenstein;

/// Scene-side definition of a homogeneous medium: spectral coefficients and the phase function.
///
/// The control values of `sigma_a` and `sigma_s` are absorption and scattering coefficients in
/// m⁻¹ (the unit is the caller's responsibility, as for every [`Spectrum`]). They are evaluated
/// at the sampled wavelengths by [`MediumSpec::at`].
///
/// Terms: PH-08-093, PH-08-022
#[derive(Debug, Clone, PartialEq)]
pub struct MediumSpec {
    sigma_a: Spectrum,
    sigma_s: Spectrum,
    phase: HenyeyGreenstein,
}

impl MediumSpec {
    /// Medium with absorption `sigma_a`, scattering `sigma_s` (m⁻¹ control values, finite and
    /// non-negative) and the Henyey–Greenstein asymmetry `g` in `(−1, 1)`.
    ///
    /// Terms: PH-08-093, PH-08-022
    pub fn new(sigma_a: Spectrum, sigma_s: Spectrum, g: f64) -> Result<Self, MediumError> {
        for spectrum in [&sigma_a, &sigma_s] {
            for (index, (_, value)) in spectrum.points().enumerate() {
                if !(value.is_finite() && value >= 0.0) {
                    return Err(MediumError::InvalidCoefficient { index, value });
                }
            }
        }
        Ok(Self {
            sigma_a,
            sigma_s,
            phase: HenyeyGreenstein::new(g)?,
        })
    }

    /// Whether the medium only absorbs: every control value of `σ_s` is zero (T-0101). Such a
    /// medium has no scattering event, so its effect on a path is the Beer–Lambert factor alone.
    ///
    /// Terms: PH-08-093, PH-08-022
    pub fn is_absorbing_only(&self) -> bool {
        self.sigma_s.points().all(|(_, value)| value == 0.0)
    }

    /// Phase function of the medium.
    ///
    /// Terms: PH-08-022
    pub fn phase(&self) -> HenyeyGreenstein {
        self.phase
    }

    /// Coefficients at the sampled wavelengths `lambdas`.
    ///
    /// Terms: PH-08-093
    pub fn at<const N: usize>(&self, lambdas: &[Length; N]) -> HomogeneousMedium<N> {
        let sigma_a = lambdas.map(|l| InverseLength::new(self.sigma_a.eval(l)));
        let sigma_s = lambdas.map(|l| InverseLength::new(self.sigma_s.eval(l)));
        // Non-negativity was checked in `new` and piecewise-linear interpolation keeps it.
        HomogeneousMedium::new(sigma_a, sigma_s).expect("validated at construction")
    }
}

/// Invalid medium or phase-function parameters.
///
/// Terms: PH-08-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MediumError {
    /// A coefficient at sample index `index` was negative or not finite.
    InvalidCoefficient { index: usize, value: f64 },
    /// The Henyey–Greenstein asymmetry parameter was outside `(−1, 1)`.
    InvalidAsymmetry(f64),
}

impl fmt::Display for MediumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCoefficient { index, value } => {
                write!(
                    f,
                    "coefficient {value} at wavelength index {index} must be finite and >= 0"
                )
            }
            Self::InvalidAsymmetry(g) => write!(f, "asymmetry g = {g} must lie in (-1, 1)"),
        }
    }
}

impl std::error::Error for MediumError {}
