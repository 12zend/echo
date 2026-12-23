//! Emitting states of the aurora and their constants.
//!
//! The transition rates and quenching coefficients are from memory and not checked against a source;
//! each value has a `[status]` note in its doc.
//!
//! - O(1D) -> 630.0 nm: `A(630.0) = 5.6e-3 s^-1` (lead). Total radiative rate of O(1D) `7.4e-3 s^-1`
//!   including 636.4 nm (lifetime 135 s; the task says 110-150 s). Quenching coefficients by N2, O2,
//!   O (cm^3 s^-1 values, lead's memory).
//! - O(1S) -> 557.7 nm: `A = 1.22 s^-1` (lead), lifetime 0.74 s. Quenching by O2 and O.
//! - N2+ 427.8 nm: from the ionization of N2, see [`n2_plus_428_rate`].
//!
//! Terms: PH-18-028, PH-21-015

use echo_core::units::{Length, Time};

use super::emission::EmissionLine;
use crate::plasma::ionization::RateCoefficient;

/// Converts a rate coefficient from cm^3 s^-1 to m^3 s^-1.
pub fn cm3_per_s(k_cm3_s: f64) -> RateCoefficient {
    RateCoefficient::new(k_cm3_s * 1.0e-6)
}

/// O(1D) -> 630.0 nm. [status: A = 5.6e-3 s^-1 from the lead; quenching from memory, unverified]
///
/// Terms: PH-18-028
pub fn oi_630(excitation_fraction: f64) -> EmissionLine {
    EmissionLine {
        wavelength: Length::new(630.0e-9),
        lifetime: Time::new(1.0 / 7.4e-3),
        excitation_fraction,
        quench_o2: cm3_per_s(4.0e-11),
        quench_n2: cm3_per_s(2.6e-11),
        branch: 5.6e-3 / 7.4e-3,
    }
}

/// O(1S) -> 557.7 nm. [status: A from the lead; quenching from memory, unverified]
///
/// Terms: PH-18-028
pub fn oi_557(excitation_fraction: f64) -> EmissionLine {
    EmissionLine {
        wavelength: Length::new(557.7e-9),
        lifetime: Time::new(1.0 / 1.22),
        excitation_fraction,
        quench_o2: cm3_per_s(4.7e-12),
        quench_n2: cm3_per_s(0.0),
        branch: 1.0,
    }
}

/// Photons of the N2+ first negative 0-0 band (391.4 nm) per ionization of N2, independent of the
/// electron energy from 30 eV to 3 keV (measurements quoted in Barrett and Hays 1976, section I).
///
/// Terms: PH-18-028
pub const PHOTONS_391_PER_N2_ION: f64 = 0.07;

/// Photon ratio of the 0-1 band (427.8 nm) to the 0-0 band (391.4 nm): both start from the same
/// level, so the ratio is fixed. [status: about 0.3 from memory, not checked against a source]
///
/// Terms: PH-18-028
pub const RATIO_428_TO_391: f64 = 0.30;

/// Relative ionization cross sections of N2, O2 and O for the fast electrons.
/// [status: from memory (Rees), not checked against a source]
///
/// Terms: PH-21-015
pub const IONIZATION_WEIGHTS: [f64; 3] = [0.92, 1.0, 0.56];

/// Volume emission rate of the N2+ 427.8 nm band, photons m^-3 s^-1: ion pairs from the deposition
/// `q / W`, times the share of N2 in the ionization, times the photons per N2 ion. The level lives
/// about 0.06 microseconds, so collisions do not quench it above 86 km.
///
/// Terms: PH-18-028, PH-21-015
pub fn n2_plus_428_rate(
    deposition_w_m3: f64,
    atmosphere: &super::AtmosphereSample,
    energy_per_pair_ev: f64,
) -> f64 {
    let [w_n2, w_o2, w_o] = IONIZATION_WEIGHTS;
    let n2 = w_n2 * atmosphere.n2.value();
    let total = n2 + w_o2 * atmosphere.o2.value() + w_o * atmosphere.o.value();
    super::deposition::ion_pair_rate(deposition_w_m3, energy_per_pair_ev) * n2 / total
        * PHOTONS_391_PER_N2_ION
        * RATIO_428_TO_391
}

/// Share of the deposited energy that ends in O(1S), an empirical efficiency: it is set so that a
/// Maxwellian of `E_c = 1.8 keV` gives the measured 1.73 +- 0.51 kR of 557.7 nm per erg cm^-2 s^-1
/// (Steele and McEwen 1990, J. Geophys. Res. 95, 10321, quoted in later papers). The measurement at
/// 3.1 keV (1.23 +- 0.44 kR) is not used here; it is a test.
///
/// Terms: PH-18-028
pub const O1S_ENERGY_FRACTION: f64 = 0.0072;

/// Share of the deposited energy that ends in O(1D). [status: order of magnitude only, no source]
///
/// Terms: PH-18-028
pub const O1D_ENERGY_FRACTION: f64 = 0.01;
