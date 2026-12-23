//! Upper atmosphere above 86 km: diffusive equilibrium of O, N2 and O2 with a piecewise-linear
//! temperature profile, from the base values in `data/atmos/us1976/upper.toml`.
//!
//! For a species of mass `m` in an ideal gas with hydrostatic equilibrium,
//! `d n / dz = -n (m g / (k T) + (d ln T)/dz)`, so `n(z) = n(z0) (T0 / T(z)) exp(-int_{z0}^{z} m g / (k T) dz')`.
//! Thermal diffusion and the mixing below the turbopause are neglected; each species is treated
//! separately above the base. Gravity is `g = g0 (r0 / (r0 + z))^2`.
//!
//! Status: the base densities and temperature nodes are from the `ussa1976` reference, not yet
//! checked against the report tables (see the data file). The temperature between nodes is an
//! approximation.
//!
//! Terms: PH-21-015, PH-18-028

use echo_core::units::Length;

use super::AtmosphereSample;
use crate::plasma::NumberDensity;
use crate::plasma::constants::BOLTZMANN;

/// Standard gravity, m s^-2 (US 1976 Table 2).
pub const STANDARD_GRAVITY: f64 = 9.80665;
/// Earth effective radius, m (US 1976 Table 2).
pub const EARTH_RADIUS_M: f64 = 6_356_766.0;
/// Avogadro constant, mol^-1 (exact SI 2019).
const AVOGADRO: f64 = 6.022_140_76e23;

/// Upper atmosphere model, as in the data file `data/atmos/us1976/upper.toml`.
///
/// Terms: PH-18-028
#[derive(Debug, Clone, PartialEq)]
pub struct UpperAtmosphere {
    /// Base height (m).
    pub base_height: f64,
    /// Base number densities of N2, O2, O at the base height (m^-3).
    pub base_density: [f64; 3],
    /// Molar masses of N2, O2, O (g/mol).
    pub molar_mass_g: [f64; 3],
    /// Temperature nodes `(height m, temperature K)`, piecewise linear, constant beyond the last.
    pub temperature_nodes: Vec<(f64, f64)>,
}

impl UpperAtmosphere {
    /// The US 1976 base values recorded in `data/atmos/us1976/upper.toml`.
    ///
    /// Terms: PH-18-028
    pub fn standard_1976() -> Self {
        Self {
            base_height: 86_000.0,
            base_density: [1.129794e20, 3.030898e19, 8.6e16],
            molar_mass_g: [28.0134, 31.9988, 15.9994],
            temperature_nodes: vec![
                (86_000.0, 186.8673),
                (110_000.0, 240.0),
                (120_000.0, 360.0),
                (500_000.0, 999.2356),
            ],
        }
    }

    /// Temperature at a height `z >= base_height` (K).
    ///
    /// Terms: PH-18-028
    pub fn temperature(&self, z: f64) -> f64 {
        let nodes = &self.temperature_nodes;
        if z <= nodes[0].0 {
            return nodes[0].1;
        }
        for w in nodes.windows(2) {
            let (z0, t0) = w[0];
            let (z1, t1) = w[1];
            if z <= z1 {
                return t0 + (t1 - t0) * (z - z0) / (z1 - z0);
            }
        }
        nodes[nodes.len() - 1].1
    }

    /// Gravity at height `z` (m s^-2).
    ///
    /// Terms: PH-18-028
    pub fn gravity(z: f64) -> f64 {
        STANDARD_GRAVITY * (EARTH_RADIUS_M / (EARTH_RADIUS_M + z)).powi(2)
    }

    /// Number density of species `i` (0 N2, 1 O2, 2 O) at height `z >= base_height` (m^-3).
    ///
    /// Terms: PH-18-028
    pub fn density(&self, i: usize, z: f64) -> f64 {
        assert!(
            z >= self.base_height,
            "upper atmosphere model used below its base"
        );
        let m = self.molar_mass_g[i] * 1.0e-3 / AVOGADRO;
        let t_z = self.temperature(z);
        let t0 = self.temperature(self.base_height);
        // Simpson rule for int m g / (k T) dz over [base, z].
        let n = 400usize;
        let dz = (z - self.base_height) / n as f64;
        let f = |zz: f64| m * Self::gravity(zz) / (BOLTZMANN * self.temperature(zz));
        let mut sum = f(self.base_height) + f(z);
        for k in 1..n {
            let zz = self.base_height + k as f64 * dz;
            sum += if k % 2 == 1 { 4.0 * f(zz) } else { 2.0 * f(zz) };
        }
        let integral = sum * dz / 3.0;
        self.base_density[i] * (t0 / t_z) * (-integral).exp()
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
