//! Homogeneous participating medium with spectral coefficients.
//!
//! Extinction is `σ_t(λ) = σ_a(λ) + σ_s(λ)` in m⁻¹. Beer–Lambert transmittance over a
//! distance `d` is `T(λ) = exp(−σ_t(λ) d)`.
//!
//! Free-flight sampling for the path tracer uses one-sample spectral MIS (Wilkie et al. 2014):
//! a component `k` is drawn uniformly from the `N` sampled wavelengths, the distance is sampled
//! from that component's exponential density, and every wavelength is weighted with the
//! mixture density `p̄(t) = (1/N) Σ_j σ_t,j exp(−σ_t,j t)`. Conditionally on the sampled set,
//! the mixture is the exact density of the sampling procedure, so each wavelength's estimator is
//! unbiased. The helpers below provide the component and mixture densities and survival
//! probabilities.
//!
//! Coefficients are typed as [`InverseLength`] at the boundary. Internally they are stored as
//! plain `f64` values in m⁻¹, the same convention as the spectral types of `echo-core`.
//!
//! Terms: PH-08-093, PH-08-022, PH-08-029

use echo_core::spectral::SampledSpectrum;
use echo_core::units::{InverseLength, Length};

use super::MediumError;

/// Attenuation factor `exp(−σ d)` of a segment of length `d`, with the limit `1` for `σ = 0`
/// (so that an infinite segment of a transparent wavelength is not `0 · ∞`).
///
/// Terms: PH-08-093
pub fn attenuation(sigma: f64, d: f64) -> f64 {
    if sigma == 0.0 {
        1.0
    } else {
        (-sigma * d).exp()
    }
}

/// Which event ends a collision in a homogeneous medium.
///
/// Terms: PH-08-022
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionEvent {
    /// The photon is scattered; its new direction is drawn from the phase function.
    Scatter,
    /// The photon is absorbed and its path terminates.
    Absorb,
}

/// A sampled collision: distance travelled from the start point and the event.
///
/// Terms: PH-08-022
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Collision {
    /// Distance from the entry point to the collision.
    pub distance: Length,
    /// Scatter or absorb.
    pub event: CollisionEvent,
}

/// Homogeneous medium with `N` wavelength samples.
///
/// Terms: PH-08-093, PH-08-029
#[derive(Debug, Clone, PartialEq)]
pub struct HomogeneousMedium<const N: usize> {
    sigma_a: SampledSpectrum<N>,
    sigma_s: SampledSpectrum<N>,
    sigma_t: SampledSpectrum<N>,
}

impl<const N: usize> HomogeneousMedium<N> {
    /// Creates a medium from absorption and scattering coefficients (m⁻¹ per sampled
    /// wavelength). Every coefficient must be finite and non-negative.
    ///
    /// Terms: PH-08-093
    pub fn new(
        sigma_a: [InverseLength; N],
        sigma_s: [InverseLength; N],
    ) -> Result<Self, MediumError> {
        let a = sigma_a.map(InverseLength::value);
        let s = sigma_s.map(InverseLength::value);
        for index in 0..N {
            for value in [a[index], s[index]] {
                if !(value.is_finite() && value >= 0.0) {
                    return Err(MediumError::InvalidCoefficient { index, value });
                }
            }
        }
        let sigma_a = SampledSpectrum::new(a);
        let sigma_s = SampledSpectrum::new(s);
        let sigma_t = sigma_a + sigma_s;
        Ok(Self {
            sigma_a,
            sigma_s,
            sigma_t,
        })
    }

    /// Absorption coefficient σ_a(λ) per sampled wavelength.
    ///
    /// Terms: PH-08-093
    pub fn sigma_a(&self) -> [InverseLength; N] {
        self.sigma_a.values().map(InverseLength::new)
    }

    /// Scattering coefficient σ_s(λ) per sampled wavelength.
    ///
    /// Terms: PH-08-022
    pub fn sigma_s(&self) -> [InverseLength; N] {
        self.sigma_s.values().map(InverseLength::new)
    }

    /// Extinction coefficient σ_t(λ) = σ_a + σ_s per sampled wavelength.
    ///
    /// Terms: PH-08-029
    pub fn sigma_t(&self) -> [InverseLength; N] {
        self.sigma_t.values().map(InverseLength::new)
    }

    /// Single-scattering albedo ω(λ) = σ_s / σ_t. A wavelength with σ_t = 0 has albedo 0.
    ///
    /// Terms: PH-08-022
    pub fn albedo(&self) -> SampledSpectrum<N> {
        let s = self.sigma_s.values();
        let t = self.sigma_t.values();
        SampledSpectrum::new(std::array::from_fn(|i| {
            if t[i] > 0.0 { s[i] / t[i] } else { 0.0 }
        }))
    }

    /// Beer–Lambert transmittance `exp(−σ_t(λ) d)` for every sampled wavelength. An infinite
    /// distance gives 0 for every wavelength with σ_t > 0 and 1 otherwise.
    ///
    /// Terms: PH-08-093
    pub fn transmittance(&self, distance: Length) -> SampledSpectrum<N> {
        let d = distance.value();
        SampledSpectrum::new(std::array::from_fn(|i| {
            attenuation(self.sigma_t.values()[i], d)
        }))
    }

    /// Samples a free path with the component `k`: `t = −ln(1 − u) / σ_t(k)` for a uniform
    /// `u` in `[0, 1)`. Returns `None` when `σ_t(k) = 0` (no collision).
    ///
    /// Terms: PH-08-029
    pub fn sample_free_path(&self, hero: usize, u: f64) -> Option<Length> {
        let sigma = self.sigma_t.values()[hero];
        if sigma > 0.0 {
            Some(Length::new(-(1.0 - u).ln() / sigma))
        } else {
            None
        }
    }

    /// Density of the component `k`'s exponential free path at `t`, `σ_t(k) exp(−σ_t(k) t)`.
    ///
    /// Terms: PH-08-029
    pub fn component_pdf(&self, k: usize, t: Length) -> f64 {
        let sigma = self.sigma_t.values()[k];
        sigma * (-sigma * t.value()).exp()
    }

    /// Mixture density `p̄(t) = (1/N) Σ_k σ_t(k) exp(−σ_t(k) t)` of the one-sample spectral MIS.
    ///
    /// Terms: PH-08-029
    pub fn mixture_pdf(&self, t: Length) -> f64 {
        let sum: f64 = (0..N).map(|k| self.component_pdf(k, t)).sum();
        sum / N as f64
    }

    /// Probability that a free path of component `k` is longer than `d`, `exp(−σ_t(k) d)`.
    ///
    /// Terms: PH-08-029
    pub fn component_survival(&self, k: usize, d: f64) -> f64 {
        attenuation(self.sigma_t.values()[k], d)
    }

    /// Mixture probability `P̄(t > d) = (1/N) Σ_k exp(−σ_t(k) d)`. Infinite `d` gives the
    /// fraction of wavelengths with σ_t = 0.
    ///
    /// Terms: PH-08-029
    pub fn mixture_survival(&self, d: f64) -> f64 {
        let sum: f64 = (0..N).map(|k| self.component_survival(k, d)).sum();
        sum / N as f64
    }

    /// Samples the first collision along an infinite medium. The distance uses the hero
    /// wavelength; the event (scatter with probability `ω(hero)`, else absorb) uses
    /// `u_event`. Both inputs are uniform in `[0, 1)`. Returns `None` when `σ_t(hero) = 0`.
    ///
    /// Terms: PH-08-022, PH-08-029
    pub fn sample_collision(
        &self,
        hero: usize,
        u_distance: f64,
        u_event: f64,
    ) -> Option<Collision> {
        let distance = self.sample_free_path(hero, u_distance)?;
        let albedo = self.albedo().values()[hero];
        let event = if u_event < albedo {
            CollisionEvent::Scatter
        } else {
            CollisionEvent::Absorb
        };
        Some(Collision { distance, event })
    }

    /// Unbiased single-sample transmittance estimate through a slab of thickness `d`.
    ///
    /// The free path is sampled with the hero wavelength. The estimate for wavelength `i` is
    /// `1{t > d} · exp((σ_t(hero) − σ_t(i)) d)`, whose expectation is `exp(−σ_t(i) d)`. When
    /// `σ_t(hero) = 0` there is no randomness and the analytic value is returned.
    ///
    /// Terms: PH-08-093, PH-08-029
    pub fn transmittance_estimate(&self, hero: usize, d: Length, u: f64) -> SampledSpectrum<N> {
        let d = d.value();
        match self.sample_free_path(hero, u) {
            None => self.transmittance(Length::new(d)),
            Some(t) => {
                if t.value() > d {
                    let sh = self.sigma_t.values()[hero];
                    SampledSpectrum::new(std::array::from_fn(|i| {
                        ((sh - self.sigma_t.values()[i]) * d).exp()
                    }))
                } else {
                    SampledSpectrum::splat(0.0)
                }
            }
        }
    }
}
