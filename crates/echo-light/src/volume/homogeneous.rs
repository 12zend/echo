//! Homogeneous participating medium with spectral coefficients.
//!
//! Extinction is `σ_t(λ) = σ_a(λ) + σ_s(λ)` in m⁻¹. Beer–Lambert transmittance over a
//! distance `d` is `T(λ) = exp(−σ_t(λ) d)`. Free paths are sampled with a single hero
//! wavelength (index `hero`, see `SampledWavelengths`); the other wavelengths are weighted
//! by the ratio of their survival probabilities. Each wavelength's estimator is unbiased on
//! its own. No spectral MIS is applied here.
//!
//! The coefficients are stored as `SampledSpectrum` values in m⁻¹ because the typed unit
//! set in `echo-core` has no inverse-length alias yet (open question for the lead).
//!
//! Terms: PH-08-093, PH-08-022, PH-08-029

use echo_core::spectral::SampledSpectrum;
use echo_core::units::Length;

use super::MediumError;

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
    /// Creates a medium from absorption and scattering coefficients in m⁻¹.
    /// Every coefficient must be finite and non-negative.
    ///
    /// Terms: PH-08-093
    pub fn new(
        sigma_a: SampledSpectrum<N>,
        sigma_s: SampledSpectrum<N>,
    ) -> Result<Self, MediumError> {
        for (index, (&a, &s)) in sigma_a.values().iter().zip(sigma_s.values()).enumerate() {
            for value in [a, s] {
                if !(value.is_finite() && value >= 0.0) {
                    return Err(MediumError::InvalidCoefficient { index, value });
                }
            }
        }
        let sigma_t = sigma_a + sigma_s;
        Ok(Self {
            sigma_a,
            sigma_s,
            sigma_t,
        })
    }

    /// Absorption coefficient σ_a(λ) in m⁻¹.
    ///
    /// Terms: PH-08-093
    pub fn sigma_a(&self) -> &SampledSpectrum<N> {
        &self.sigma_a
    }

    /// Scattering coefficient σ_s(λ) in m⁻¹.
    ///
    /// Terms: PH-08-022
    pub fn sigma_s(&self) -> &SampledSpectrum<N> {
        &self.sigma_s
    }

    /// Extinction coefficient σ_t(λ) = σ_a + σ_s in m⁻¹.
    ///
    /// Terms: PH-08-029
    pub fn sigma_t(&self) -> &SampledSpectrum<N> {
        &self.sigma_t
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

    /// Beer–Lambert transmittance `exp(−σ_t(λ) d)` for every sampled wavelength.
    ///
    /// Terms: PH-08-093
    pub fn transmittance(&self, distance: Length) -> SampledSpectrum<N> {
        let d = distance.value();
        SampledSpectrum::new(std::array::from_fn(|i| {
            (-self.sigma_t.values()[i] * d).exp()
        }))
    }

    /// Samples a free path with the hero wavelength `hero`: `t = −ln(1 − u) / σ_t(hero)`
    /// for a uniform `u` in `[0, 1)`. Returns `None` when `σ_t(hero) = 0` (no collision).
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
