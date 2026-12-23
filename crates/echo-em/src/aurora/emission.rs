//! Excitation, radiative decay and quenching of the emitting states, and the light seen along
//! a line of sight.
//!
//! Steady state of one emitting state: `dN/dt = P - N (A + Q)`, with excitation rate
//! `P = q f / E_photon` (energy deposition power `q` times the fraction `f` that goes to the
//! state), radiative rate `A = 1 / tau` and quenching rate `Q = k_O2 n_O2 + k_N2 n_N2`.
//! The photon emission rate is `A N = P A / (A + Q)`. Without quenching it equals the
//! excitation rate, which is tested.
//!
//! Lifetimes, fractions and quenching coefficients are inputs. Their values are not verified
//! data; the tests use test inputs and say so.
//!
//! Terms: PH-18-028, PH-21-015

use echo_core::units::{Length, Time};

use super::AtmosphereSample;
use crate::plasma::ionization::RateCoefficient;

/// Planck constant times speed of light, J m (CODATA 2022 exact SI values: h c).
pub const HC: f64 = 6.626_070_15e-34 * 299_792_458.0;

/// One emission line of an emitting state.
///
/// Terms: PH-18-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EmissionLine {
    /// Vacuum wavelength of the line.
    pub wavelength: Length,
    /// Radiative lifetime of the emitting state (input).
    pub lifetime: Time,
    /// Fraction of the deposited energy that excites this state (input).
    pub excitation_fraction: f64,
    /// Quenching coefficient by O2, m^3 s^-1 (input; zero for no quenching).
    pub quench_o2: RateCoefficient,
    /// Quenching coefficient by N2, m^3 s^-1 (input; zero for no quenching).
    pub quench_n2: RateCoefficient,
    /// Fraction of the decays of the state that emit this line (the branching ratio). The total
    /// radiative rate of the state is `1 / lifetime`.
    pub branch: f64,
}

impl EmissionLine {
    /// Photon energy of the line, J.
    ///
    /// Terms: PH-18-028
    pub fn photon_energy(&self) -> f64 {
        HC / self.wavelength.value()
    }

    /// Volume emission rate, photons m^-3 s^-1, from the deposition power `q` (W m^-3) at a
    /// height with the given atmosphere sample.
    ///
    /// Terms: PH-21-015, PH-18-028
    pub fn volume_emission_rate(&self, deposition: f64, atmosphere: &AtmosphereSample) -> f64 {
        let production = deposition * self.excitation_fraction / self.photon_energy();
        let a = 1.0 / self.lifetime.value();
        let q = self.quench_o2.value() * atmosphere.o2.value()
            + self.quench_n2.value() * atmosphere.n2.value();
        production * self.branch * a / (a + q)
    }
}

/// Radiance along the zenith line of sight, photons m^-2 s^-1 sr^-1, from a volume emission
/// profile `(height, epsilon)` on uniform cells of thickness `dh`: `(1/4pi) int epsilon dh`.
///
/// Terms: PH-18-028
pub fn zenith_radiance_photons(profile: &[(Length, f64)], dh: f64) -> f64 {
    profile.iter().map(|(_, e)| e).sum::<f64>() * dh / (4.0 * std::f64::consts::PI)
}

/// Column emission `int epsilon dh`, photons m^-2 s^-1, from a profile on cells of thickness `dh`.
///
/// Terms: PH-18-028
pub fn column_emission_photons(profile: &[(Length, f64)], dh: f64) -> f64 {
    profile.iter().map(|(_, e)| e).sum::<f64>() * dh
}

/// One Rayleigh (R) in photons m^-2 s^-1 column, the 4 pi definition: 1 R = 10^6 / (4 pi) photons
/// cm^-2 s^-1 sr^-1 per steradian, i.e. `1e10 / (4 pi)` photons m^-2 s^-1 sr^-1, which is `1e10`
/// photons m^-2 s^-1 integrated over 4 pi sr.
///
/// Terms: PH-18-028
pub fn rayleigh_column_to_radiance_r(column_photons: f64) -> f64 {
    // Column (4 pi sr) in photons m^-2 s^-1; 1 R = 1e10 photons m^-2 s^-1 column.
    column_photons / 1.0e10
}

/// Radiance in W m^-2 sr^-1 from a photon radiance (photons m^-2 s^-1 sr^-1) at a wavelength.
///
/// Terms: PH-18-028
pub fn photon_radiance_to_watts(photon_radiance: f64, wavelength: Length) -> f64 {
    photon_radiance * HC / wavelength.value()
}
