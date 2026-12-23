//! Upper atmosphere from 86 to 500 km: number densities of N2, O2 and O of the U.S. Standard
//! Atmosphere 1976, interpolated linearly in the logarithm of the density.
//!
//! The table `data/atmos/us1976/upper_86_500km.csv` was computed with the open-source package
//! `ussa1976` (see the header of the file); it has not been compared with the printed tables. The
//! tests check it against the hydrostatic equation.
//!
//! Terms: PH-21-015, PH-18-028

use echo_core::units::Length;

use super::AtmosphereSample;
use crate::plasma::NumberDensity;

const TABLE: &str = include_str!("../../../../data/atmos/us1976/upper_86_500km.csv");

/// One row of the table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct UpperNode {
    /// Geometric height, m.
    pub height: f64,
    /// Kinetic temperature, K.
    pub temperature: f64,
    /// Pressure, Pa.
    pub pressure: f64,
    /// Number densities of N2, O2, O, m^-3.
    pub density: [f64; 3],
}

/// Upper atmosphere table.
///
/// Terms: PH-18-028
#[derive(Debug, Clone, PartialEq)]
pub struct UpperAtmosphere {
    /// Rows in order of height.
    pub nodes: Vec<UpperNode>,
}

impl UpperAtmosphere {
    /// The U.S. Standard Atmosphere 1976 between 86 and 500 km.
    ///
    /// Terms: PH-18-028
    pub fn standard_1976() -> Self {
        let nodes = TABLE
            .lines()
            .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
            .map(|l| {
                let v: Vec<f64> = l
                    .split(',')
                    .map(|x| x.trim().parse().expect("number in the table"))
                    .collect();
                UpperNode {
                    height: v[0] * 1.0e3,
                    temperature: v[1],
                    pressure: v[2],
                    density: [v[3], v[4], v[5]],
                }
            })
            .collect();
        Self { nodes }
    }

    /// Number density of species `i` (0 N2, 1 O2, 2 O) at height `z` in the range of the table (m^-3).
    ///
    /// Terms: PH-18-028
    pub fn density(&self, i: usize, z: f64) -> f64 {
        let (first, last) = (&self.nodes[0], &self.nodes[self.nodes.len() - 1]);
        assert!(
            z >= first.height && z <= last.height,
            "height {z} m outside the upper atmosphere table"
        );
        let k = self
            .nodes
            .partition_point(|n| n.height <= z)
            .clamp(1, self.nodes.len() - 1);
        let (a, b) = (&self.nodes[k - 1], &self.nodes[k]);
        let t = (z - a.height) / (b.height - a.height);
        (a.density[i].ln() * (1.0 - t) + b.density[i].ln() * t).exp()
    }

    /// Atmosphere sample (O, N2, O2 densities) at a height.
    ///
    /// Terms: PH-18-028
    pub fn sample(&self, h: Length) -> AtmosphereSample {
        let z = h.value();
        AtmosphereSample {
            o: NumberDensity::new(self.density(2, z)),
            n2: NumberDensity::new(self.density(0, z)),
            o2: NumberDensity::new(self.density(1, z)),
        }
    }
}
