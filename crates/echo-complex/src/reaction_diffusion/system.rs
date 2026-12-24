//! Two-component reaction–diffusion system: Strang splitting of ADI diffusion and cellwise RK4.
//!
//! Terms: PH-19-006, PH-19-007, PH-19-031, PH-11-030

use echo_core::units::Time;

use super::kinetics::Kinetics;
use super::{Diffusivity, Field, Grid, diffuse};

/// A pair of fields `(u, v)` on a grid, with diffusivities and local kinetics.
///
/// Terms: PH-19-006
#[derive(Debug, Clone)]
pub struct ReactionDiffusion<K: Kinetics> {
    grid: Grid,
    d: [Diffusivity; 2],
    kinetics: K,
    u: Field,
    v: Field,
}

impl<K: Kinetics> ReactionDiffusion<K> {
    /// Creates the system with both fields zero. Set the state with [`Self::set`].
    ///
    /// Terms: PH-19-006
    pub fn new(grid: Grid, d_u: Diffusivity, d_v: Diffusivity, kinetics: K) -> Self {
        Self {
            grid,
            d: [d_u, d_v],
            kinetics,
            u: Field::zeros(grid),
            v: Field::zeros(grid),
        }
    }

    /// The grid.
    ///
    /// Terms: PH-19-006
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Field of species `0` (u) or `1` (v).
    ///
    /// Terms: PH-19-006
    pub fn field(&self, species: usize) -> &Field {
        match species {
            0 => &self.u,
            _ => &self.v,
        }
    }

    /// Sets `(u, v)` at cell `(i, j)`.
    ///
    /// Terms: PH-19-006
    pub fn set(&mut self, i: usize, j: usize, state: [f64; 2]) {
        self.u.set(i, j, state[0]);
        self.v.set(i, j, state[1]);
    }

    /// The local kinetics.
    ///
    /// Terms: PH-19-007
    pub fn kinetics(&self) -> &K {
        &self.kinetics
    }

    /// Advances by `dt` with Strang splitting: half diffusion, full reaction, half diffusion.
    ///
    /// The reaction step is explicit, so `dt` must resolve the fastest local rate (the caller
    /// chooses it; `eps` in Barkley-type kinetics sets the stiffness).
    ///
    /// Terms: PH-19-006
    pub fn step(&mut self, dt: Time) {
        let half = Time::new(0.5 * dt.value());
        diffuse(&mut self.u, self.d[0], half);
        diffuse(&mut self.v, self.d[1], half);
        self.react(dt.value());
        diffuse(&mut self.u, self.d[0], half);
        diffuse(&mut self.v, self.d[1], half);
    }

    fn react(&mut self, dt: f64) {
        let k = &self.kinetics;
        let u = self.u.raw_mut();
        let v = self.v.raw_mut();
        for idx in 0..u.len() {
            let s0 = [u[idx], v[idx]];
            let k1 = k.rate(s0);
            let k2 = k.rate(add(s0, scale(k1, 0.5 * dt)));
            let k3 = k.rate(add(s0, scale(k2, 0.5 * dt)));
            let k4 = k.rate(add(s0, scale(k3, dt)));
            let slope = [
                (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0,
                (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0,
            ];
            let next = add(s0, scale(slope, dt));
            u[idx] = next[0];
            v[idx] = next[1];
        }
    }
}

fn add(a: [f64; 2], b: [f64; 2]) -> [f64; 2] {
    [a[0] + b[0], a[1] + b[1]]
}

fn scale(a: [f64; 2], s: f64) -> [f64; 2] {
    [a[0] * s, a[1] * s]
}
