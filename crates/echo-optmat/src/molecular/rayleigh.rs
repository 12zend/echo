//! Per-molecule Rayleigh scattering cross section and the King factor.
//!
//! Terms: PH-08-013, PH-08-024
//!
//! `σ = 24π³ (n²−1)² / (λ⁴ N² (n²+2)²) · F`, where `n` is the refractive index of the gas, `N`
//! its number density (both at the same temperature and pressure), `λ` the vacuum wavelength,
//! and `F` the King (depolarization) factor.
//!
//! Source: Bodhaine, Wood, Dutton & Slusser (1999), *J. Atmos. Oceanic Technol.* 16, 1854
//! (see the module docs of [`super`]).

use echo_core::units::{Area, Length};

use super::NumberDensity;

/// King factor `F = (6 + 3ρ) / (6 − 7ρ)` from the depolarization ratio `ρ` of the scattered light.
///
/// `ρ = 0` (isotropic molecule) gives `F = 1`.
///
/// # Panics
/// Panics unless `0 ≤ ρ < 6/7`, the range in which the expression is finite and positive.
///
/// Terms: PH-08-024
pub fn king_factor(depolarization: f64) -> f64 {
    assert!(
        (0.0..6.0 / 7.0).contains(&depolarization),
        "depolarization ratio must be in [0, 6/7), got {depolarization}"
    );
    (6.0 + 3.0 * depolarization) / (6.0 - 7.0 * depolarization)
}

/// Rayleigh scattering cross section of one molecule.
///
/// - `wavelength`: vacuum wavelength λ.
/// - `refractive_index`: refractive index `n` of the gas at the same `T` and `p` as `number_density`.
/// - `number_density`: molecular number density `N` (m⁻³).
/// - `king`: King factor `F` (see [`king_factor`]).
///
/// Terms: PH-08-013, PH-08-024
pub fn cross_section(
    wavelength: Length,
    refractive_index: f64,
    number_density: NumberDensity,
    king: f64,
) -> Area {
    let lambda = wavelength.value();
    let n = number_density.value();
    let n2 = refractive_index * refractive_index;
    let clausius = (n2 - 1.0) / (n2 + 2.0);
    let sigma =
        24.0 * std::f64::consts::PI.powi(3) * clausius * clausius * king / (lambda.powi(4) * n * n);
    Area::new(sigma)
}
