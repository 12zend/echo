//! Gamma transitions with nuclear recoil (PH-02-026).
//!
//! T1 recoil-corrected photon energy in the card's approximation
//! `E_γ = ΔE − ΔE² / (2 M c²)`, and wavelength `λ = h c / E_γ`.
//! The ⁶⁰Co level differences are the card values `1.1732` and `1.3325 MeV`
//! (rounded in the card to 1.173 and 1.332 MeV; not yet checked against a table).
//!
//! Terms: PH-02-026

use echo_core::units::{Energy, Length};

use crate::radiation::{ATOMIC_MASS_UNIT, HBAR, MEV_IN_J, PLANCK, SPEED_OF_LIGHT};

/// ⁶⁰Co level energy differences (card values, 1.1732 and 1.3325 MeV).
///
/// Terms: PH-02-026
pub fn co60_level_differences() -> [Energy; 2] {
    [
        Energy::new(1.1732 * MEV_IN_J),
        Energy::new(1.3325 * MEV_IN_J),
    ]
}

/// Photon energy including the nuclear recoil term (T1, card approximation).
///
/// Terms: PH-02-026
pub fn gamma_energy_with_recoil(level_difference: Energy, nucleus_mass_number: f64) -> Energy {
    let mc2 = ATOMIC_MASS_UNIT.value() * nucleus_mass_number * SPEED_OF_LIGHT.value().powi(2);
    let delta = level_difference.value();
    Energy::new(delta - delta * delta / (2.0 * mc2))
}

/// Recoil kinetic energy `ΔE − E_γ` for the card approximation.
///
/// Terms: PH-02-026
pub fn recoil_energy(delta: Energy, nucleus_mass_number: f64) -> Energy {
    Energy::new(delta.value() - gamma_energy_with_recoil(delta, nucleus_mass_number).value())
}

/// Recoil kinetic energy from photon momentum `E_γ² / (2 M c²)` (independent route).
///
/// Terms: PH-02-026
pub fn recoil_energy_from_momentum(photon: Energy, nucleus_mass_number: f64) -> Energy {
    let mc2 = ATOMIC_MASS_UNIT.value() * nucleus_mass_number * SPEED_OF_LIGHT.value().powi(2);
    let e = photon.value();
    Energy::new(e * e / (2.0 * mc2))
}

/// Photon wavelength `λ = h c / E_γ` (m).
///
/// Terms: PH-02-026
pub fn wavelength_of_energy(photon: Energy) -> Length {
    Length::new(PLANCK * SPEED_OF_LIGHT.value() / photon.value())
}

/// Photon wavelength using `λ = 2π ħ c / E_γ` (m), an independent constant path.
///
/// Terms: PH-02-026
pub fn wavelength_via_hbar(photon: Energy) -> Length {
    Length::new(std::f64::consts::TAU * HBAR * SPEED_OF_LIGHT.value() / photon.value())
}
