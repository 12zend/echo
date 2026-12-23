//! Forward model of the aurora: electron spectrum, energy deposition, emission rates of the three
//! lines, and the zenith brightness seen from the ground.
//!
//! Terms: PH-18-028, PH-21-015

use echo_core::units::Length;

use super::AtmosphereProfile;
use super::deposition::{ElectronBeam, MaxwellianBeam, RangeLaw};
use super::emission::{EmissionLine, column_emission_photons, rayleigh_column_to_radiance_r};
use super::lines::{n2_plus_volume_rate, n2p_427, oi_557, oi_630};

/// Electron spectrum: monoenergetic or Maxwellian in energy.
///
/// Terms: PH-21-015
#[derive(Debug, Clone, Copy)]
pub enum Spectrum {
    /// Monoenergetic beam.
    Mono(ElectronBeam),
    /// Maxwellian in energy.
    Maxwellian(MaxwellianBeam),
}

/// Emission model with its inputs.
///
/// Terms: PH-18-028, PH-21-015
pub struct AuroraModel {
    /// Range law of the electrons.
    pub law: RangeLaw,
    /// Tabulated atmosphere.
    pub profile: AtmosphereProfile,
    /// Electron spectrum.
    pub spectrum: Spectrum,
    /// Mean energy per ion pair, eV.
    pub energy_per_pair_ev: f64,
    /// Excitation fraction of O(1D) (share of deposited energy).
    pub f_o1d: f64,
    /// Excitation fraction of O(1S) (share of deposited energy).
    pub f_o1s: f64,
    /// Fraction of N2+ formed in the B state.
    pub f_n2p_b: f64,
}

/// Volume emission rates (photons m^-3 s^-1) of the three lines at one height.
///
/// Terms: PH-18-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Emission {
    /// O 630.0 nm.
    pub red_630: f64,
    /// O 557.7 nm.
    pub green_557: f64,
    /// N2+ 427.8 nm.
    pub blue_428: f64,
}

impl AuroraModel {
    /// Energy deposition power (W m^-3) averaged over the table cell around a height.
    ///
    /// Terms: PH-21-015
    pub fn deposition(&self, h: Length) -> f64 {
        let half = 0.5 * self.profile.spacing();
        let (lo, hi) = (h.value() - half, h.value() + half);
        match self.spectrum {
            Spectrum::Mono(beam) => beam.cell_power(&self.law, &self.profile, lo, hi),
            Spectrum::Maxwellian(beam) => beam.cell_power(&self.law, &self.profile, lo, hi, 300),
        }
    }

    /// Volume emission rates of the three lines at a height.
    ///
    /// Terms: PH-18-028
    pub fn emission(&self, h: Length) -> Emission {
        let q = self.deposition(h);
        let s = self.profile.sample(h);
        let red: EmissionLine = oi_630(self.f_o1d);
        let green: EmissionLine = oi_557(self.f_o1s);
        Emission {
            red_630: red.volume_emission_rate(q, &s),
            green_557: green.volume_emission_rate(q, &s),
            blue_428: n2_plus_volume_rate(q, &s, self.energy_per_pair_ev, self.f_n2p_b)
                * n2p_427(0.0).branch,
        }
    }

    /// Emission profile on `n` uniform cells of `[bottom, top]`: `(height, Emission)`.
    ///
    /// Terms: PH-18-028
    pub fn emission_profile(&self, bottom: f64, top: f64, n: usize) -> Vec<(f64, Emission)> {
        let dh = (top - bottom) / n as f64;
        (0..n)
            .map(|i| {
                let h = bottom + (i as f64 + 0.5) * dh;
                (h, self.emission(Length::new(h)))
            })
            .collect()
    }

    /// Zenith brightness of the three lines in Rayleighs, from the emission profile on `[bottom, top]`.
    ///
    /// Terms: PH-18-028
    pub fn zenith_brightness_r(&self, bottom: f64, top: f64, n: usize) -> (f64, f64, f64) {
        let prof = self.emission_profile(bottom, top, n);
        let dh = (top - bottom) / n as f64;
        let col = |f: fn(&Emission) -> f64| {
            let v: Vec<(Length, f64)> = prof.iter().map(|(h, e)| (Length::new(*h), f(e))).collect();
            rayleigh_column_to_radiance_r(column_emission_photons(&v, dh))
        };
        (
            col(|e| e.red_630),
            col(|e| e.green_557),
            col(|e| e.blue_428),
        )
    }
}
