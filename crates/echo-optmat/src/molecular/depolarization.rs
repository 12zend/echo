//! Depolarization of air and the King factor `F = (6 + 3ρ)/(6 − 7ρ)`.
//!
//! Terms: PH-08-013, PH-08-024
//!
//! Sources:
//! - Bates, D. R. (1984), *Planet. Space Sci.* 32 (depolarization of N₂, O₂, Ar, CO₂ vs
//!   wavelength; the page number is not checked), as used in Bodhaine, Wood, Dutton & Slusser (1999), *J. Atmos. Oceanic Technol.*
//!   16, 1854–1861, Eqs. (5), (6) and (23). Bodhaine gives `F(N₂) = 1.034 + 3.17×10⁻⁴ λ⁻²`,
//!   `F(O₂) = 1.096 + 1.385×10⁻³ λ⁻² + 1.448×10⁻⁴ λ⁻⁴`, `F(Ar) = 1.00`, `F(CO₂) = 1.15`, with λ in µm.
//!   Eq. (23) mixes these with the volume fractions (CO₂ as a percentage, e.g. 0.036 for 360 ppm).
//!   Checked by hand against Bodhaine's Table 3 King-factor column (see `tests/molecular.rs`).
//! - Bodhaine's `ρ` is the natural-light depolarization ratio at 90°: `ρ = I_H / I_V` for
//!   unpolarized incident light. The module `phase` derives `F = 3⟨tr α²⟩/⟨tr α⟩²` from the molecular
//!   polarizability tensor and gets the same `F(ρ)` relation, so the two conventions agree.

use echo_core::units::Length;

/// Volume fraction of CO₂ in standard air used by Bodhaine et al. (1999), 360 ppm.
pub const CO2_STANDARD_FRACTION: f64 = 360e-6;

/// Depolarization factor of N₂ (Bates 1984; Bodhaine Eq. 5).
///
/// `lambda_um` is the vacuum wavelength in micrometres.
///
/// Terms: PH-08-024
pub fn f_n2(lambda_um: f64) -> f64 {
    1.034 + 3.17e-4 / (lambda_um * lambda_um)
}

/// Depolarization factor of O₂ (Bates 1984; Bodhaine Eq. 6).
///
/// `lambda_um` is the vacuum wavelength in micrometres.
///
/// Terms: PH-08-024
pub fn f_o2(lambda_um: f64) -> f64 {
    let s = 1.0 / (lambda_um * lambda_um);
    1.096 + 1.385e-3 * s + 1.448e-4 * s * s
}

/// King factor of dry air with CO₂ volume fraction `co2_fraction` (Bodhaine Eq. 23).
///
/// Argon is taken as `F = 1.00` and CO₂ as `F = 1.15`, following Bates (1984). The other
/// constituents are neglected, as Bodhaine does.
///
/// Terms: PH-08-024
pub fn king_factor_air(wavelength: Length, co2_fraction: f64) -> f64 {
    let lambda_um = wavelength.value() * 1e6;
    let co2_percent = co2_fraction * 100.0;
    let n2 = 78.084;
    let o2 = 20.946;
    let ar = 0.934;
    let numerator = n2 * f_n2(lambda_um) + o2 * f_o2(lambda_um) + ar * 1.00 + co2_percent * 1.15;
    numerator / (n2 + o2 + ar + co2_percent)
}

/// Natural-light depolarization ratio `ρ` for a King factor `F`: inverse of `F = (6+3ρ)/(6−7ρ)`.
///
/// Terms: PH-08-024
pub fn depolarization_from_king(king: f64) -> f64 {
    6.0 * (king - 1.0) / (3.0 + 7.0 * king)
}
