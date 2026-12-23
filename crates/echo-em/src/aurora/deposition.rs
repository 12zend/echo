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

use super::{AtmosphereSample, ColumnMass, column_above, mass_density};

/// Power-law electron range `R(E) = c E^p` (column mass, kg m^-2 for E in J).
///
/// Terms: PH-21-015
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RangeLaw {
    /// Coefficient `c` (kg m^-2 J^-p).
    pub coefficient: f64,
    /// Power `p`.
    pub power: f64,
}

impl RangeLaw {
    /// Creates a range law. The coefficient and power are inputs.
    ///
    /// Terms: PH-21-015
    pub fn new(coefficient: f64, power: f64) -> Self {
        assert!(
            coefficient > 0.0 && power > 0.0,
            "range law needs positive coefficient and power"
        );
        Self { coefficient, power }
    }

    /// Column range of an electron of energy `e`.
    ///
    /// Terms: PH-21-015
    pub fn range(&self, e: Energy) -> ColumnMass {
        ColumnMass::new(self.coefficient * e.value().powf(self.power))
    }

    /// Energy loss per unit column at column depth `x` (measured from the top) for an electron of
    /// initial energy `e0`, in J per (kg m^-2). Zero below the range.
    ///
    /// Terms: PH-21-015
    pub fn loss_per_column(&self, e0: Energy, x: ColumnMass) -> f64 {
        let r0 = self.range(e0).value();
        let rem = r0 - x.value();
        if rem <= 0.0 {
            return 0.0;
        }
        let p = self.power;
        (1.0 / p) * self.coefficient.powf(-1.0 / p) * rem.powf(1.0 / p - 1.0)
    }
}

/// Incident electron beam: energy, number flux at the top, and backscatter fraction.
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

/// Volumetric power deposited at a height, W m^-3:
/// `q(h) = flux (1 - eta) (dE/dX)(X(h)) rho(h)`.
///
/// Terms: PH-21-015, PH-18-028
pub fn deposition_power(
    law: &RangeLaw,
    beam: &ElectronBeam,
    atmosphere: &dyn Fn(Length) -> AtmosphereSample,
    height: Length,
    top: Length,
    column_steps: usize,
) -> f64 {
    let x = column_above(atmosphere, height, top, column_steps);
    let rho = mass_density(&atmosphere(height)).value();
    beam.flux * (1.0 - beam.backscatter) * law.loss_per_column(beam.energy, x) * rho
}

/// Deposition profile on uniform heights `[bottom, top]` with `n` midpoint cells:
/// returns `(height, q(h))`.
///
/// Terms: PH-21-015
pub fn deposition_profile(
    law: &RangeLaw,
    beam: &ElectronBeam,
    atmosphere: &dyn Fn(Length) -> AtmosphereSample,
    bottom: Length,
    top: Length,
    n: usize,
) -> Vec<(Length, f64)> {
    let dh = (top.value() - bottom.value()) / n as f64;
    (0..n)
        .map(|i| {
            let h = bottom.value() + (i as f64 + 0.5) * dh;
            let z = Length::new(h);
            (z, deposition_power(law, beam, atmosphere, z, top, 400))
        })
        .collect()
}

/// Energy deposited per incident electron, J, integrated over heights with `n` midpoint cells.
/// Should equal `(1 - eta) E0` when the range fits in the atmosphere.
///
/// Terms: PH-21-015
pub fn deposited_energy_per_electron(
    law: &RangeLaw,
    beam: &ElectronBeam,
    atmosphere: &dyn Fn(Length) -> AtmosphereSample,
    bottom: Length,
    top: Length,
    n: usize,
) -> f64 {
    let unit = ElectronBeam { flux: 1.0, ..*beam };
    deposition_profile(law, &unit, atmosphere, bottom, top, n)
        .iter()
        .map(|(_, q)| q)
        .sum::<f64>()
        * (top.value() - bottom.value())
        / n as f64
}

/// Height of the peak of the deposition profile (on the grid of `n` cells).
///
/// Terms: PH-21-015
pub fn peak_height(
    law: &RangeLaw,
    beam: &ElectronBeam,
    atmosphere: &dyn Fn(Length) -> AtmosphereSample,
    bottom: Length,
    top: Length,
    n: usize,
) -> Length {
    let profile = deposition_profile(law, beam, atmosphere, bottom, top, n);
    profile
        .iter()
        .copied()
        .fold((Length::new(0.0), f64::NEG_INFINITY), |best, (h, q)| {
            if q > best.1 { (h, q) } else { best }
        })
        .0
}
