//! Photoisomerisation: wavelength-integrated photon rate constants and the photostationary state.
//!
//! For a light source with spectral photon flux `F(λ)` (photons m⁻² s⁻¹ m⁻¹) and an absorption
//! cross section `σ(λ)` (m²), the photochemical rate constant of an isomer with quantum yield
//! `φ` is `k_ph = φ ∫ σ(λ) F(λ) dλ` (s⁻¹). The integral is evaluated by composite Simpson's
//! rule (fourth-order in the interval width). The photostationary state of `A ⇌ B`, with
//! photochemical and thermal constants, follows from `d[A]/dt = −k_AB[A] + k_BA[B]`:
//! `[B]/[A] = k_AB / k_BA`, where `k_AB` and `k_BA` include both paths.
//!
//! Optically thin sample (no attenuation of `F` along the path). The absorbance correction
//! `dI/dz = −ln(10) ε c I` (PH-11-037 T2) is not included here.
//!
//! Terms: PH-11-037

use echo_core::units::{Frequency, Length};

use super::{KineticsError, KineticsResult};

/// Photochemical rate constant `φ ∫ σ(λ) F(λ) dλ` by composite Simpson's rule.
///
/// `cross_section` returns `σ` in m², `photon_flux` returns the spectral photon flux in
/// photons m⁻² s⁻¹ m⁻¹. `intervals` must be even and at least 2.
///
/// # Errors
///
/// Returns [`KineticsError::InvalidInput`] for a non-increasing wavelength range, an odd or
/// too-small interval count, or a quantum yield outside `[0, 1]`.
///
/// Terms: PH-11-037
pub fn photon_rate_constant(
    quantum_yield: f64,
    lambda_min: Length,
    lambda_max: Length,
    intervals: usize,
    cross_section: impl Fn(Length) -> f64,
    photon_flux: impl Fn(Length) -> f64,
) -> KineticsResult<Frequency> {
    if !(0.0..=1.0).contains(&quantum_yield) {
        return Err(KineticsError::InvalidInput(
            "quantum yield must lie in [0, 1]",
        ));
    }
    let (a, b) = (lambda_min.value(), lambda_max.value());
    if b.is_nan() || a.is_nan() || b <= a {
        return Err(KineticsError::InvalidInput(
            "wavelength range must be increasing",
        ));
    }
    if intervals < 2 || intervals % 2 != 0 {
        return Err(KineticsError::InvalidInput(
            "Simpson needs an even interval count of at least 2",
        ));
    }
    let h = (b - a) / intervals as f64;
    let integrand = |lambda: f64| {
        let l = Length::new(lambda);
        cross_section(l) * photon_flux(l)
    };
    let mut sum = integrand(a) + integrand(b);
    for k in 1..intervals {
        let weight = if k % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * integrand(a + k as f64 * h);
    }
    Ok(Frequency::new(quantum_yield * sum * h / 3.0))
}

/// Photostationary fraction of B in `A ⇌ B` with the total rate constants `k_ab` (A → B) and
/// `k_ba` (B → A), both in s⁻¹: `[B]/([A]+[B]) = k_ab/(k_ab+k_ba)` and `[B]/[A] = k_ab/k_ba`.
///
/// Returns the ratio `[B]/[A]`.
///
/// # Errors
///
/// Returns [`KineticsError::InvalidInput`] unless `k_ba > 0` and `k_ab ≥ 0`.
///
/// Terms: PH-11-037
pub fn photostationary_ratio(k_ab: Frequency, k_ba: Frequency) -> KineticsResult<f64> {
    if k_ba.value().is_nan() || k_ba.value() <= 0.0 || k_ab.value() < 0.0 {
        return Err(KineticsError::InvalidInput(
            "k_ba must be positive and k_ab non-negative",
        ));
    }
    Ok(k_ab.value() / k_ba.value())
}
