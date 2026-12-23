//! Emitting states of the aurora and their constants.
//!
//! Status of every value here: the lead's memory, NOT verified against a source in this session
//! (the web search did not reach the primary papers; see the report). The values are the central
//! values to be replaced by checked ones. Each has a `[status]` note in its doc.
//!
//! - O(1D) -> 630.0 nm: `A(630.0) = 5.6e-3 s^-1` (lead). Total radiative rate of O(1D) `7.4e-3 s^-1`
//!   including 636.4 nm (lifetime 135 s; the task says 110-150 s). Quenching coefficients by N2, O2,
//!   O (cm^3 s^-1 values, lead's memory).
//! - O(1S) -> 557.7 nm: `A = 1.22 s^-1` (lead), lifetime 0.74 s. Quenching by O2 and O.
//! - N2+ 427.8 nm (1NG, 0-1 band): the B state decays fast (`A = 1.5e7 s^-1` memory). Production
//!   is proportional to the N2 share of ionization, not to all ionization (lead's instruction).
//!   Branch to 427.8 nm: central value 0.1 (memory).
//!
//! Excitation fractions (the share of the deposited energy that produces each state) are inputs of
//! [`excitation_fractions`]; their central values are unverified and their range is scanned in
//! the tests.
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

/// N2+ 427.8 nm, excitation proportional to the N2 ionization share (see [`n2_plus_volume_rate`]).
/// Only the radiative part of the B state is used; quenching is negligible at this rate.
///
/// Terms: PH-18-028
pub fn n2p_427(_: f64) -> EmissionLine {
    EmissionLine {
        wavelength: Length::new(427.8e-9),
        lifetime: Time::new(1.0 / 1.5e7),
        excitation_fraction: 0.0,
        quench_o2: cm3_per_s(0.0),
        quench_n2: cm3_per_s(0.0),
        branch: 0.1,
    }
}

/// Volume rate of N2+(B) formation for the 427.8 nm line, photons m^-3 s^-1 before the branch:
/// `(q / W) * share_N2 * f_B`, where `share_N2 = n_N2 / (n_O + n_N2 + n_O2)` (equal cross sections per
/// particle assumed), `W` is the energy per ion pair and `f_B` the fraction of N2+ formed in the B state.
///
/// Terms: PH-18-028, PH-21-015
pub fn n2_plus_volume_rate(
    deposition_w_m3: f64,
    atmosphere: &super::AtmosphereSample,
    energy_per_pair_ev: f64,
    fraction_b_state: f64,
) -> f64 {
    let total = atmosphere.o.value() + atmosphere.n2.value() + atmosphere.o2.value();
    let share = atmosphere.n2.value() / total;
    let pairs = deposition_w_m3 / (energy_per_pair_ev * crate::aurora::deposition::KEV_IN_J);
    pairs * share * fraction_b_state
}

/// Central values of the excitation fractions (share of the deposited energy per state), with the
/// low and high values used in the sensitivity scan. Unverified; the lead asked for the range to be reported.
///
/// Returns `(central, low, high)` for O(1D), O(1S).
///
/// Terms: PH-18-028
pub fn excitation_fractions() -> [(f64, f64, f64); 2] {
    [(0.01, 0.005, 0.02), (0.02, 0.01, 0.04)]
}
