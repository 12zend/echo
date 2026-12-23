//! Aurora: precipitating electrons in the upper atmosphere, their energy deposition,
//! the excitation of O and N2+ emission lines, and the light seen along a line of sight.
//!
//! The atmosphere is an input: a function from height to the number densities of O, N2 and O2.
//! Range coefficients, backscatter fraction, excitation fractions, lifetimes and quenching
//! coefficients are also inputs. Nothing in this module is a verified constant unless its
//! doc says so.
//!
//! Terms: PH-18-028, PH-21-015

use echo_core::units::{Dim, Length, Quantity};
use typenum::consts::{N2, N3, P1, Z0};

use crate::plasma::NumberDensity;

pub mod atmosphere;
pub mod colour;
pub mod deposition;
pub mod emission;
pub mod forward;
pub mod image;
pub mod lines;

/// Mass density, `M L^-3` (kg m^-3).
///
/// Terms: PH-18-028
pub type MassDensity<T = f64> = Quantity<Dim<N3, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Column mass density, `M L^-2` (kg m^-2).
///
/// Terms: PH-21-015
pub type ColumnMass<T = f64> = Quantity<Dim<N2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Number densities of the three constituents at one height.
///
/// Terms: PH-18-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtmosphereSample {
    /// Atomic oxygen O.
    pub o: NumberDensity,
    /// Molecular nitrogen N2.
    pub n2: NumberDensity,
    /// Molecular oxygen O2.
    pub o2: NumberDensity,
}

/// Atomic mass unit, kg (CODATA 2022 value `1.66053906660e-27`).
pub const ATOMIC_MASS_UNIT: f64 = 1.660_539_066_60e-27;
/// Mass of atomic oxygen in amu (standard atomic weight 15.999; version unverified).
pub const MASS_O_AMU: f64 = 15.999;
/// Mass of N2 in amu (2 x 14.007; standard atomic weight; version unverified).
pub const MASS_N2_AMU: f64 = 28.014;
/// Mass of O2 in amu (2 x 15.999; standard atomic weight; version unverified).
pub const MASS_O2_AMU: f64 = 31.998;

/// Total mass density `rho = sum n_i m_i` at a height.
///
/// Terms: PH-18-028
pub fn mass_density(s: &AtmosphereSample) -> MassDensity {
    let amu = ATOMIC_MASS_UNIT;
    MassDensity::new(
        s.o.value() * MASS_O_AMU * amu
            + s.n2.value() * MASS_N2_AMU * amu
            + s.o2.value() * MASS_O2_AMU * amu,
    )
}

/// Column mass above height `h`, `X(h) = int_h^{top} rho dh`, by the midpoint rule with `steps` cells.
///
/// Terms: PH-21-015
pub fn column_above(
    atmosphere: &dyn Fn(Length) -> AtmosphereSample,
    height: Length,
    top: Length,
    steps: usize,
) -> ColumnMass {
    let (a, b) = (height.value(), top.value());
    let h = (b - a) / steps as f64;
    let mut sum = 0.0;
    for i in 0..steps {
        let z = a + (i as f64 + 0.5) * h;
        sum += mass_density(&atmosphere(Length::new(z))).value() * h;
    }
    ColumnMass::new(sum)
}

/// Tabulated atmosphere: samples on a uniform height grid and the cumulative column mass above each
/// node. Lookups are linear in height. Built once from any height function, so the costly upper-atmosphere
/// integral is not repeated inside the deposition integrals.
///
/// Terms: PH-21-015, PH-18-028
#[derive(Debug, Clone)]
pub struct AtmosphereProfile {
    z: Vec<f64>,
    samples: Vec<AtmosphereSample>,
    /// Column mass above node `i`, `int_{z_i}^{top} rho dz` (kg m^-2).
    column: Vec<f64>,
}

impl AtmosphereProfile {
    /// Tabulates `atmosphere` on `[bottom, top]` with spacing `dz` (m), and the column above each node.
    ///
    /// Terms: PH-18-028
    pub fn from_fn(
        atmosphere: &dyn Fn(Length) -> AtmosphereSample,
        bottom: f64,
        top: f64,
        dz: f64,
    ) -> Self {
        let n = ((top - bottom) / dz).round() as usize;
        let z: Vec<f64> = (0..=n).map(|i| bottom + i as f64 * dz).collect();
        let samples: Vec<AtmosphereSample> =
            z.iter().map(|&h| atmosphere(Length::new(h))).collect();
        let rho: Vec<f64> = samples.iter().map(|s| mass_density(s).value()).collect();
        let mut column = vec![0.0; n + 1];
        for i in (0..n).rev() {
            column[i] = column[i + 1] + 0.5 * (rho[i] + rho[i + 1]) * dz;
        }
        Self { z, samples, column }
    }

    fn index(&self, h: f64) -> (usize, f64) {
        let n = self.z.len() - 1;
        let f = ((h - self.z[0]) / (self.z[1] - self.z[0])).clamp(0.0, n as f64);
        let i = (f.floor() as usize).min(n - 1);
        (i, f - i as f64)
    }

    /// Atmosphere sample at a height (linear interpolation, clamped to the table).
    ///
    /// Terms: PH-18-028
    pub fn sample(&self, h: Length) -> AtmosphereSample {
        let (i, t) = self.index(h.value());
        let (a, b) = (self.samples[i], self.samples[i + 1]);
        let mix = |x: NumberDensity, y: NumberDensity| {
            NumberDensity::new(x.value() + t * (y.value() - x.value()))
        };
        AtmosphereSample {
            o: mix(a.o, b.o),
            n2: mix(a.n2, b.n2),
            o2: mix(a.o2, b.o2),
        }
    }

    /// Grid spacing of the table (m).
    ///
    /// Terms: PH-18-028
    pub fn spacing(&self) -> f64 {
        self.z[1] - self.z[0]
    }

    /// Top height of the table (m).
    ///
    /// Terms: PH-18-028
    pub fn top(&self) -> f64 {
        self.z[self.z.len() - 1]
    }

    /// Column mass above a height (kg m^-2), linear interpolation of the cumulative table.
    ///
    /// Terms: PH-21-015
    pub fn column_above(&self, h: Length) -> ColumnMass {
        let (i, t) = self.index(h.value());
        ColumnMass::new(self.column[i] + t * (self.column[i + 1] - self.column[i]))
    }
}
