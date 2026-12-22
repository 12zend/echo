//! Molecular (Rayleigh) scattering of air: number density and the per-molecule cross section.
//!
//! Terms: PH-08-013, PH-08-024
//!
//! Scope of this module (T-0075, partial): the number density of an ideal gas and the
//! per-molecule Rayleigh scattering cross section with the King (depolarization) factor.
//! The refractive index comes from [`crate::air::refractive_index`]; the number density must be
//! evaluated at the **same** temperature and pressure as that refractive index.
//!
//! Sources:
//! - Boltzmann constant `k_B = 1.380 649 × 10⁻²³ J K⁻¹` is exact by the SI definition
//!   (BIPM, SI Brochure 9th ed., 2019).
//! - Cross-section form `σ = 24π³ (n²−1)² / (λ⁴ N² (n²+2)²) · F` and the King factor
//!   `F = (6+3ρ)/(6−7ρ)`: Bodhaine, Wood, Dutton & Slusser (1999), *J. Atmos. Oceanic Technol.*
//!   16, 1854–1861 (doi:10.1175/1520-0426(1999)016<1854:ORODC>2.0.CO;2). The formula was checked
//!   against secondary implementations and summaries only; the primary PDF text was not readable
//!   when this module was written, so the numerical table comparison is still open (see
//!   `tests/molecular.rs`).

pub mod column;
pub mod depolarization;
pub mod ozone;
pub mod phase;
pub mod rayleigh;

use echo_core::units::{Dim, Pressure, Quantity, Temperature};
use typenum::consts::{N3, Z0};

/// Number density (m⁻³).
///
/// Terms: PH-08-024
pub type NumberDensity<T = f64> = Quantity<Dim<N3, Z0, Z0, Z0, Z0, Z0, Z0>, T>;

/// Boltzmann constant (J K⁻¹), exact in the SI since 2019.
///
/// Source: BIPM, *SI Brochure* 9th ed. (2019), Table 2.
pub const BOLTZMANN: f64 = 1.380_649e-23;

/// Number density of an ideal gas, `N = p / (k_B T)`.
///
/// The compressibility of air is not applied here. Its effect is below 0.1 % at sea level.
/// The standard-atmosphere module (T-0074) provides the full density profile.
///
/// Terms: PH-08-024
pub fn number_density(pressure: Pressure, temperature: Temperature) -> NumberDensity {
    NumberDensity::new(pressure.value() / (BOLTZMANN * temperature.value()))
}
