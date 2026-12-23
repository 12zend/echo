//! Energy deposition of precipitating electrons from the measured range and the measured shape of
//! the energy deposition in nitrogen.
//!
//! Source: J. L. Barrett and P. B. Hays, "Spatial distribution of energy deposited in nitrogen by
//! electrons", J. Chem. Phys. 64, 743 (1976), read from the open copy of the University of Michigan.
//! - Range (section IV B): `R = 4.30e-7 + 5.36e-6 E^1.67 - 0.38e-7 E^-0.7` g cm^-2, `E` in keV, for
//!   0.3 to 5 keV. The exponent of the last coefficient is printed differently in the text (1e-8 and
//!   1e-6); equation (5) in eV gives `48.1e-7 * 1000^-0.7 = 3.82e-8`, which also reproduces
//!   Table I, and is used here. Gruen's range (`4.57e-6 E^1.75`, 5 to 54 keV) differs by 12 % at
//!   5 keV and 2 % at 10 keV.
//! - Shape (figure 11, 1 to 3 keV): the energy deposited per unit of `Z = X / R`, for a beam along
//!   `X`. Read from the figure by eye (about +-0.04) and normalised to one here; the energy that is
//!   scattered back out is the separate input `backscatter`.
//!
//! The electrons of an aurora arrive over the whole downward hemisphere and spiral about the
//! magnetic field, so an electron with pitch angle `theta` passes `X / cos(theta)` of gas on the way
//! to the vertical column `X`. For an isotropic downward flux the fraction deposited above `X` is
//! `F(z) = int_0^1 2 mu Lambda(z / mu) dmu` with `z = X / R` and `Lambda` the cumulative beam curve.
//! Magnetic mirroring in the last hundred kilometres and a dipping field line are not included.
//!
//! Terms: PH-21-015, PH-18-028

use echo_core::units::{Energy, Length};

use super::{AtmosphereProfile, ColumnMass};

/// Energy deposition of a collimated beam per unit of `Z = X / R` at `Z = 0, 0.1, ..., 1.0`
/// (Barrett and Hays 1976, figure 11, read by eye).
pub const BEAM_CURVE: [f64; 11] = [
    1.00, 1.20, 1.35, 1.40, 1.33, 1.17, 0.96, 0.73, 0.49, 0.28, 0.10,
];

/// Conversion of a column mass from g cm^-2 to kg m^-2 (1 g cm^-2 = 10 kg m^-2).
pub const G_PER_CM2_TO_KG_PER_M2: f64 = 10.0;
/// One keV in J.
pub const KEV_IN_J: f64 = 1.602_176_634e-16;
/// One eV in J.
pub const EV_IN_J: f64 = 1.602_176_634e-19;

/// Cells of the tabulated cumulative curve.
const CURVE_CELLS: usize = 1000;

/// Fraction of the energy of a collimated beam deposited before `Z = X / R` (exact integral of the
/// piecewise linear [`BEAM_CURVE`], normalised to one).
///
/// Terms: PH-21-015
pub fn beam_absorbed_fraction(z: f64) -> f64 {
    let step = 0.1;
    let area = |upto: f64| {
        let mut sum = 0.0;
        for w in 0..10 {
            let t = ((upto - w as f64 * step) / step).clamp(0.0, 1.0);
            let (a, b) = (BEAM_CURVE[w], BEAM_CURVE[w + 1]);
            sum += step * (a * t + 0.5 * (b - a) * t * t);
        }
        sum
    };
    area(z.clamp(0.0, 1.0)) / area(1.0)
}

/// Electron range and the depth curve of an isotropic downward flux.
///
/// `R(E) = offset + coefficient E^power - low_energy E^-0.7` (kg m^-2, `E` in J).
///
/// Terms: PH-21-015
#[derive(Debug, Clone, PartialEq)]
pub struct RangeLaw {
    /// Offset (kg m^-2).
    pub offset: f64,
    /// Coefficient (kg m^-2 J^-power).
    pub coefficient: f64,
    /// Power.
    pub power: f64,
    /// Coefficient of the low-energy term (kg m^-2 J^0.7).
    pub low_energy: f64,
    /// Cumulative isotropic curve on `[0, 1]`.
    cumulative: Vec<f64>,
}

impl RangeLaw {
    /// Pure power-law range `R = c E^p` (`c` in kg m^-2 J^-p), with the measured depth curve.
    ///
    /// Terms: PH-21-015
    pub fn new(coefficient: f64, power: f64) -> Self {
        assert!(
            coefficient > 0.0 && power > 0.0,
            "range law needs positive coefficient and power"
        );
        // F(z) = int 2 mu Lambda(z / mu) dmu = z^2 + int_z^1 2 mu Lambda(z / mu) dmu.
        let m = 400;
        let cumulative = (0..=CURVE_CELLS)
            .map(|i| {
                let z = i as f64 / CURVE_CELLS as f64;
                let dmu = (1.0 - z) / m as f64;
                let part: f64 = (0..m)
                    .map(|k| {
                        let mu = z + (k as f64 + 0.5) * dmu;
                        2.0 * mu * beam_absorbed_fraction(z / mu) * dmu
                    })
                    .sum();
                z * z + part
            })
            .collect();
        Self {
            offset: 0.0,
            coefficient,
            power,
            low_energy: 0.0,
            cumulative,
        }
    }

    /// The range of Barrett and Hays (1976), see the module documentation.
    ///
    /// Terms: PH-21-015
    pub fn barrett_hays() -> Self {
        let mut law = Self::new(5.36e-6 * G_PER_CM2_TO_KG_PER_M2 / KEV_IN_J.powf(1.67), 1.67);
        law.offset = 4.30e-7 * G_PER_CM2_TO_KG_PER_M2;
        law.low_energy = 3.82e-8 * G_PER_CM2_TO_KG_PER_M2 * KEV_IN_J.powf(0.7);
        law
    }

    /// Column range of an electron of energy `e` (kg m^-2). The fit of the range vanishes near 30 eV;
    /// below that it is held at zero.
    ///
    /// Terms: PH-21-015
    pub fn range(&self, e: Energy) -> ColumnMass {
        let e = e.value();
        ColumnMass::new(
            (self.offset + self.coefficient * e.powf(self.power) - self.low_energy * e.powf(-0.7))
                .max(0.0),
        )
    }

    /// Fraction of the deposited energy that is deposited above the vertical column `x`, for an
    /// isotropic downward flux of electrons of energy `e`.
    ///
    /// Terms: PH-21-015
    pub fn absorbed_fraction(&self, e: Energy, x: ColumnMass) -> f64 {
        let r = self.range(e).value();
        if x.value() >= r {
            return 1.0;
        }
        let u = (x.value() / r).max(0.0) * CURVE_CELLS as f64;
        let i = (u as usize).min(CURVE_CELLS - 1);
        let t = u - i as f64;
        self.cumulative[i] * (1.0 - t) + self.cumulative[i + 1] * t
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
    /// `flux (1 - eta) E0 [F(X(h_lo)) - F(X(h_hi))] / (h_hi - h_lo)`. The differences telescope, so the
    /// sum over the cells does not depend on the cell size.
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
        let deposited = self.energy.value()
            * (law.absorbed_fraction(self.energy, x_lo) - law.absorbed_fraction(self.energy, x_hi));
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

/// Mean energy per ion pair in air, eV. Quoted as the standard value in arXiv:2103.08254
/// (secondary source).
///
/// Terms: PH-21-015
pub const ENERGY_PER_ION_PAIR_EV: f64 = 35.0;

/// Precipitating electrons with a Maxwellian distribution in velocity of characteristic energy `E_c`.
/// The number flux through a surface is weighted with the speed, so
/// `f(E) = (Phi / E_c^2) E exp(-E / E_c)`: the mean energy is `2 E_c` and the energy flux `2 Phi E_c`.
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
            flux: energy_flux_w_m2 / (2.0 * characteristic.value()),
            backscatter,
        }
    }

    /// Cell-averaged deposition (W m^-3) between `h_lo` and `h_hi`, summed over the Maxwellian spectrum
    /// on a log energy grid of `n` cells from `1e-3 E_c` to `40 E_c`.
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
        let (lo, hi) = ((1.0e-3 * ec).ln(), (40.0 * ec).ln());
        let dy = (hi - lo) / n as f64;
        let mut sum = 0.0;
        for i in 0..n {
            let e = (lo + (i as f64 + 0.5) * dy).exp();
            // f(E) dE with dE = E dy; the flux is taken into account here, so the mono beam has flux 1.
            let weight = self.flux * (e / ec).powi(2) * (-e / ec).exp() * dy;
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
    deposition_w_m3 / (energy_per_pair_ev * EV_IN_J)
}
