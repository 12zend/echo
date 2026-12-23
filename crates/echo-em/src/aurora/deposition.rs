//! Energy deposition of monoenergetic precipitating electrons (continuous slowing down with a
//! power-law range).
//!
//! The column range (kg m^-2) of an electron of energy `E` is `R(E) = c E^p`. The coefficient
//! `c` and the power `p` are inputs: the test values are not data. With `X` the column mass
//! measured from the top, the energy remaining after a column `X` is
//! `E(X) = ((R0 - X) / c)^{1/p}`, so the energy loss per unit column is
//! `dE/dX = (1/p) c^{-1/p} (R0 - X)^{1/p - 1}`, which integrates to `E0` over `[0, R0]`.
//! This is the closed form tested against the height quadrature.
//!
//! Backscattered electrons leave with a fraction `eta` of the energy, which is not deposited
//! (the backscatter is an input; no default is given). Energy conservation is therefore
//! `int dE/dX dX = (1 - eta) E0`.
//!
//! Terms: PH-21-015, PH-18-028

use echo_core::units::{Energy, Length};

use super::{AtmosphereProfile, ColumnMass};

/// Electron range `R(E) = a + b E^p` (column mass, kg m^-2 for E in J).
///
/// `a` is an offset (zero for a pure power law). The remaining range after a column `X` is
/// `R0 - X`, so `E(X) = ((R0 - a - X) / b)^{1/p}`, and the loss per unit column is
/// `dE/dX = (1/p) b^{-1/p} (R0 - a - X)^{1/p - 1}`. The electron stops at `X = R0 - a`.
///
/// Terms: PH-21-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangeLaw {
    /// Offset `a` (kg m^-2).
    pub offset: f64,
    /// Coefficient `b` (kg m^-2 J^-p).
    pub coefficient: f64,
    /// Power `p`.
    pub power: f64,
}

/// Conversion of a column mass from g cm^-2 to kg m^-2 (1 g cm^-2 = 10 kg m^-2).
pub const G_PER_CM2_TO_KG_PER_M2: f64 = 10.0;
/// One keV in J.
pub const KEV_IN_J: f64 = 1.602_176_634e-16;

impl RangeLaw {
    /// Creates a pure power-law range `R = c E^p`. The coefficient and power are inputs.
    ///
    /// Terms: PH-21-015
    pub fn new(coefficient: f64, power: f64) -> Self {
        Self::with_offset(0.0, coefficient, power)
    }

    /// Creates a range `R = a + b E^p` with the offset `a` (kg m^-2).
    ///
    /// Terms: PH-21-015
    pub fn with_offset(offset: f64, coefficient: f64, power: f64) -> Self {
        assert!(
            coefficient > 0.0 && power > 0.0 && offset >= 0.0,
            "range law needs positive coefficient and power, non-negative offset"
        );
        Self {
            offset,
            coefficient,
            power,
        }
    }

    /// Range law of the form `R = a + b E^p` with `a` and `b` in g cm^-2 and `E` in keV.
    /// The coefficients given in the task are `a = 4.3e-7`, `b = 5.36e-6`, `p = 1.67`
    /// (Rees 1989 / Barrett & Hays 1976, as recalled by the lead; NOT verified against the source).
    ///
    /// Terms: PH-21-015
    pub fn from_g_cm2_kev(a_g_cm2: f64, b_g_cm2: f64, p: f64) -> Self {
        let kev_pow = KEV_IN_J.powf(p);
        Self::with_offset(
            a_g_cm2 * G_PER_CM2_TO_KG_PER_M2,
            b_g_cm2 * G_PER_CM2_TO_KG_PER_M2 / kev_pow,
            p,
        )
    }

    /// Column range of an electron of energy `e` (kg m^-2).
    ///
    /// Terms: PH-21-015
    pub fn range(&self, e: Energy) -> ColumnMass {
        ColumnMass::new(self.offset + self.coefficient * e.value().powf(self.power))
    }

    /// Column at which an electron of energy `e0` stops, `R0 - a` (kg m^-2).
    ///
    /// Terms: PH-21-015
    pub fn penetration_column(&self, e0: Energy) -> ColumnMass {
        ColumnMass::new(self.coefficient * e0.value().powf(self.power))
    }

    /// Energy remaining after a column `x` for an electron of initial energy `e0` (J), zero below range.
    ///
    /// Terms: PH-21-015
    pub fn remaining_energy(&self, e0: Energy, x: ColumnMass) -> f64 {
        let rem = self.penetration_column(e0).value() - x.value();
        if rem <= 0.0 {
            0.0
        } else {
            (rem / self.coefficient).powf(1.0 / self.power)
        }
    }

    /// Energy loss per unit column at column depth `x` (measured from the top) for an electron of
    /// initial energy `e0`, in J per (kg m^-2). Zero below the penetration column.
    ///
    /// Terms: PH-21-015
    pub fn loss_per_column(&self, e0: Energy, x: ColumnMass) -> f64 {
        let rem = self.penetration_column(e0).value() - x.value();
        if rem <= 0.0 {
            return 0.0;
        }
        let p = self.power;
        (1.0 / p) * self.coefficient.powf(-1.0 / p) * rem.powf(1.0 / p - 1.0)
    }
}

/// Incident monoenergetic electron beam: energy, number flux at the top, and backscatter fraction.
///
/// Terms: PH-21-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElectronBeam {
    /// Initial energy `E0`.
    pub energy: Energy,
    /// Number flux at the top of the atmosphere, m^-2 s^-1.
    pub flux: f64,
    /// Backscattered energy fraction `eta` (input, not deposited).
    pub backscatter: f64,
}

impl ElectronBeam {
    /// Volumetric power (W m^-3) deposited between two heights `h_lo < h_hi`, averaged over the cell:
    /// `flux (1 - eta) [E_rem(X(h_hi)) - E_rem(X(h_lo))] / (h_hi - h_lo)`. The energy in each
    /// cell is the exact integral of the loss over the column of the cell, so the sum over cells
    /// telescopes to `(1 - eta) E0` and does not depend on the cell size.
    ///
    /// Terms: PH-21-015
    pub fn cell_power(
        &self,
        law: &RangeLaw,
        profile: &AtmosphereProfile,
        h_lo: f64,
        h_hi: f64,
    ) -> f64 {
        let x_hi = profile.column_above(Length::new(h_hi));
        let x_lo = profile.column_above(Length::new(h_lo));
        let deposited =
            law.remaining_energy(self.energy, x_hi) - law.remaining_energy(self.energy, x_lo);
        self.flux * (1.0 - self.backscatter) * deposited / (h_hi - h_lo)
    }
}

/// Deposition profile on the cells of the profile grid between `bottom` and `top`: returns
/// `(cell centre, q)` with `q` in W m^-3 (cell-integrated, see [`ElectronBeam::cell_power`]).
///
/// Terms: PH-21-015
pub fn deposition_profile(
    law: &RangeLaw,
    beam: &ElectronBeam,
    profile: &AtmosphereProfile,
    bottom: f64,
    top: f64,
    n: usize,
) -> Vec<(Length, f64)> {
    let dh = (top - bottom) / n as f64;
    (0..n)
        .map(|i| {
            let lo = bottom + i as f64 * dh;
            let hi = lo + dh;
            (
                Length::new(0.5 * (lo + hi)),
                beam.cell_power(law, profile, lo, hi),
            )
        })
        .collect()
}

/// Energy deposited per incident electron (J) between `bottom` and `top` on `n` cells.
/// Equals `(1 - eta) E0` when the range lies within the interval (exact telescoping).
///
/// Terms: PH-21-015
pub fn deposited_energy_per_electron(
    law: &RangeLaw,
    beam: &ElectronBeam,
    profile: &AtmosphereProfile,
    bottom: f64,
    top: f64,
    n: usize,
) -> f64 {
    let unit = ElectronBeam { flux: 1.0, ..*beam };
    deposition_profile(law, &unit, profile, bottom, top, n)
        .iter()
        .map(|(_, q)| q)
        .sum::<f64>()
        * (top - bottom)
        / n as f64
}

/// Height of the peak of the deposition profile (on the grid of `n` cells).
///
/// Terms: PH-21-015
pub fn peak_height(
    law: &RangeLaw,
    beam: &ElectronBeam,
    profile: &AtmosphereProfile,
    bottom: f64,
    top: f64,
    n: usize,
) -> Length {
    deposition_profile(law, beam, profile, bottom, top, n)
        .iter()
        .copied()
        .fold((Length::new(0.0), f64::NEG_INFINITY), |best, (h, q)| {
            if q > best.1 { (h, q) } else { best }
        })
        .0
}

/// Mean energy per ion pair (eV) in the standard value of 35 eV (Fang et al. 2010 / Rees; the lead's
/// memory, unverified against the source).
///
/// Terms: PH-21-015
pub const ENERGY_PER_ION_PAIR_EV: f64 = 35.0;

/// Maxwellian (in energy) precipitating electron spectrum with characteristic energy `E_c`:
/// `f(E) = (Phi / E_c) exp(-E / E_c)` (number flux per unit energy). The number flux is `Phi`,
/// the mean energy is `E_c`, and the energy flux is `Phi E_c`.
///
/// Terms: PH-21-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MaxwellianBeam {
    /// Characteristic energy `E_c`.
    pub characteristic: Energy,
    /// Number flux `Phi` at the top, m^-2 s^-1.
    pub flux: f64,
    /// Backscattered energy fraction.
    pub backscatter: f64,
}

impl MaxwellianBeam {
    /// Maxwellian beam with a given energy flux (W m^-2) and characteristic energy (J).
    ///
    /// Terms: PH-21-015
    pub fn from_energy_flux(
        characteristic: Energy,
        energy_flux_w_m2: f64,
        backscatter: f64,
    ) -> Self {
        Self {
            characteristic,
            flux: energy_flux_w_m2 / characteristic.value(),
            backscatter,
        }
    }

    /// Cell-averaged deposition (W m^-3) between `h_lo` and `h_hi`, summed over the Maxwellian spectrum
    /// on a log energy grid of `n` cells from `1e-4 E_c` to `60 E_c`.
    ///
    /// Terms: PH-21-015
    pub fn cell_power(
        &self,
        law: &RangeLaw,
        profile: &AtmosphereProfile,
        h_lo: f64,
        h_hi: f64,
        n: usize,
    ) -> f64 {
        let ec = self.characteristic.value();
        let (lo, hi) = ((1.0e-4 * ec).ln(), (60.0 * ec).ln());
        let dy = (hi - lo) / n as f64;
        let mut sum = 0.0;
        for i in 0..n {
            let e = (lo + (i as f64 + 0.5) * dy).exp();
            // f(E) dE with dE = E dy; the flux is taken into account here, so the mono beam has flux 1.
            let weight = (self.flux / ec) * (-e / ec).exp() * e * dy;
            let mono = ElectronBeam {
                energy: Energy::new(e),
                flux: weight,
                backscatter: self.backscatter,
            };
            sum += mono.cell_power(law, profile, h_lo, h_hi);
        }
        sum
    }
}

/// Ion-pair production rate `q / W` (m^-3 s^-1) from a deposition power `q` (W m^-3) and the mean
/// energy per ion pair `W` (eV).
///
/// Terms: PH-21-015
pub fn ion_pair_rate(deposition_w_m3: f64, energy_per_pair_ev: f64) -> f64 {
    deposition_w_m3 / (energy_per_pair_ev * KEV_IN_J)
}
