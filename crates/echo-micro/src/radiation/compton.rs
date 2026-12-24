//! Compton scattering: shift, Klein–Nishina cross section, Thomson limit (PH-02-049).
//!
//! T0: `λ' - λ = λ_C (1 - cos θ)` and `E' = E / (1 + x (1 - cos θ))`
//! with `x = E / (m_e c²)`.
//! T1: `dσ/dΩ = (r_e² / 2) (E'/E)² (E'/E + E/E' - sin²θ)`.
//!
//! Terms: PH-02-049

use echo_core::units::{Energy, Length};

use crate::radiation::{ELECTRON_MASS, PLANCK, SPEED_OF_LIGHT, classical_electron_radius};

/// Electron rest energy `m_e c²` (J).
///
/// Terms: PH-02-049
pub fn electron_rest_energy() -> f64 {
    ELECTRON_MASS.value() * SPEED_OF_LIGHT.value() * SPEED_OF_LIGHT.value()
}

/// Compton wavelength `λ_C = h / (m_e c)` (m).
///
/// Terms: PH-02-049
pub fn compton_wavelength() -> Length {
    Length::new(PLANCK / (ELECTRON_MASS.value() * SPEED_OF_LIGHT.value()))
}

/// Compton wavelength shift `λ_C (1 - cos θ)` (m).
///
/// Terms: PH-02-049
pub fn wavelength_shift(theta: f64) -> Length {
    Length::new(compton_wavelength().value() * (1.0 - theta.cos()))
}

/// Scattered photon energy from the T0 equation (J).
///
/// Terms: PH-02-049
pub fn scattered_energy(photon: Energy, theta: f64) -> Energy {
    let e = photon.value();
    let x = e / electron_rest_energy();
    Energy::new(e / (1.0 + x * (1.0 - theta.cos())))
}

/// Scattered photon energy via wavelength shift `λ' = h c / E + Δλ` (independent path).
///
/// Terms: PH-02-049
pub fn scattered_energy_from_wavelength(photon: Energy, theta: f64) -> Energy {
    let lambda = PLANCK * SPEED_OF_LIGHT.value() / photon.value();
    let lambda_prime = lambda + wavelength_shift(theta).value();
    Energy::new(PLANCK * SPEED_OF_LIGHT.value() / lambda_prime)
}

/// Recoil electron kinetic energy `E - E'` (J).
///
/// Terms: PH-02-049
pub fn recoil_energy(photon: Energy, theta: f64) -> Energy {
    Energy::new(photon.value() - scattered_energy(photon, theta).value())
}

/// Klein–Nishina differential cross section `dσ/dΩ` in m² sr^-1.
///
/// Terms: PH-02-049
pub fn klein_nishina_differential(photon: Energy, theta: f64) -> f64 {
    let e = photon.value();
    let ratio = scattered_energy(photon, theta).value() / e;
    let re = classical_electron_radius();
    let s = theta.sin();
    0.5 * re * re * ratio * ratio * (ratio + 1.0 / ratio - s * s)
}

/// Total Klein–Nishina cross section by Simpson integration over solid angle (m²).
///
/// Integrates `2π ∫_0^π (dσ/dΩ) sinθ dθ`. `steps` is rounded up to an even
/// number and must be at least 2.
///
/// Terms: PH-02-049
pub fn klein_nishina_total(photon: Energy, steps: usize) -> f64 {
    let n = if steps < 2 { 2 } else { steps + (steps % 2) };
    let h = std::f64::consts::PI / n as f64;
    let f = |theta: f64| klein_nishina_differential(photon, theta) * theta.sin();
    let mut sum = f(0.0) + f(std::f64::consts::PI);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(i as f64 * h);
    }
    std::f64::consts::TAU * sum * h / 3.0
}

/// Thomson total cross section `(8π/3) r_e²` (m²).
///
/// Terms: PH-02-049
pub fn thomson_total() -> f64 {
    let re = classical_electron_radius();
    (8.0 * std::f64::consts::PI / 3.0) * re * re
}
