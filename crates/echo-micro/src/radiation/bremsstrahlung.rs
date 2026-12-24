//! Bremsstrahlung radiation length and radiative energy loss (PH-02-050).
//!
//! T0 uses Tsai's approximate radiation length
//! `X_0 = 716.4 A / [Z (Z + 1) ln(287 / sqrt Z)]` (g cm⁻²) and the
//! high-energy exponential loss `E(x) = E_0 exp(-x / X_0)`.
//! Mass thickness and radiation length are SI `f64` values in kg m⁻²
//! (1 g cm⁻² = 10 kg m⁻²).
//!
//! Terms: PH-02-050

use echo_core::units::Energy;

/// Conversion from g cm⁻² to kg m⁻².
///
/// Terms: PH-02-050
pub const G_CM2_TO_KG_M2: f64 = 10.0;

/// Tsai approximate radiation length in kg m⁻² (multiply g cm⁻² by 10).
///
/// Terms: PH-02-050
pub fn radiation_length_tsai(z: f64, a: f64) -> f64 {
    let g_cm2 = 716.4 * a / (z * (z + 1.0) * (287.0 / z.sqrt()).ln());
    g_cm2 * G_CM2_TO_KG_M2
}

/// Electron energy after high-energy radiative loss (T0 exponential law).
///
/// `mass_thickness` and `radiation_length` are both in kg m⁻².
///
/// Terms: PH-02-050
pub fn energy_after_thickness(
    initial: Energy,
    mass_thickness_kg_m2: f64,
    radiation_length_kg_m2: f64,
) -> Energy {
    Energy::new(initial.value() * (-mass_thickness_kg_m2 / radiation_length_kg_m2).exp())
}

/// Approximate electron critical energy `610 MeV / (Z + 1.24)`.
///
/// PDG approximation for solids and liquids (not checked here).
///
/// Terms: PH-02-050
pub fn critical_energy(z: f64) -> Energy {
    let mev = 610.0 / (z + 1.24);
    Energy::new(mev * crate::radiation::MEV_IN_J)
}

/// Kramers thick-target photon number spectrum shape `(E_0 / k) - 1` for `0 < k < E_0`.
///
/// The number spectrum diverges as `1/k`; the energy spectrum is
/// `k * N(k) ∝ (E_0 - k)`. Returns zero outside `(0, E_0)`.
///
/// Terms: PH-02-050
pub fn kramers_number_spectrum(e0: Energy, photon: Energy) -> f64 {
    let k = photon.value();
    let e = e0.value();
    if k > 0.0 && k < e { e / k - 1.0 } else { 0.0 }
}
