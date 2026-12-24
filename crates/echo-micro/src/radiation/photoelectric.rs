//! Photoelectric effect threshold law (PH-02-048).
//!
//! T0: `E_k = max(hν - W, 0)` and threshold wavelength `λ_0 = h c / W`.
//! Internal photoelectric effect in a semiconductor cuts off at
//! `λ_g = h c / E_g`.
//!
//! Terms: PH-02-048

use echo_core::units::{Energy, Length};

use crate::radiation::{PLANCK, SPEED_OF_LIGHT};

/// Caesium external photoelectric work function (card value, not checked).
///
/// Terms: PH-02-048
pub fn caesium_work_function() -> Energy {
    Energy::new(2.1 * 1.602_176_634e-19)
}

/// Silicon band gap at 300 K (card value, not checked).
///
/// Terms: PH-02-048
pub fn silicon_band_gap() -> Energy {
    Energy::new(1.12 * 1.602_176_634e-19)
}

/// Photon energy `h c / λ` from wavelength (J).
///
/// Terms: PH-02-048
pub fn photon_energy(wavelength: Length) -> Energy {
    Energy::new(PLANCK * SPEED_OF_LIGHT.value() / wavelength.value())
}

/// Photoelectron kinetic energy `max(E_photon - W, 0)`.
///
/// Returns zero below threshold instead of a negative kinetic energy.
///
/// Terms: PH-02-048
pub fn photoelectron_energy(photon: Energy, work_function: Energy) -> Energy {
    Energy::new((photon.value() - work_function.value()).max(0.0))
}

/// Photoelectron kinetic energy from illumination wavelength.
///
/// Terms: PH-02-048
pub fn photoelectron_energy_from_wavelength(wavelength: Length, work_function: Energy) -> Energy {
    photoelectron_energy(photon_energy(wavelength), work_function)
}

/// Threshold wavelength `λ_0 = h c / W` (m).
///
/// Terms: PH-02-048
pub fn threshold_wavelength(work_function: Energy) -> Length {
    Length::new(PLANCK * SPEED_OF_LIGHT.value() / work_function.value())
}

/// Semiconductor internal photoelectric cutoff `λ_g = h c / E_g` (m).
///
/// Terms: PH-02-048
pub fn semiconductor_cutoff(bandgap: Energy) -> Length {
    Length::new(PLANCK * SPEED_OF_LIGHT.value() / bandgap.value())
}
