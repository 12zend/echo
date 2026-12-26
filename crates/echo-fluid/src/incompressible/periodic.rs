//! Fast flow of a gas with a carried scalar in a fully periodic box.
//!
//! Same scheme as [`super::Solver`] with [`crate::convection::Energy`]: staggered grid, Heun steps,
//! incremental projection, limited upwind transport of the scalar. The neighbours are looked up in
//! tables, the slabs run in parallel, and the pressure is solved directly. The test
//! `direct_pressure` compares it with the reference.
//!
//! Terms: PH-05-013, PH-05-025, PH-05-026

use rayon::prelude::*;

use super::grid::Grid;
use super::spectral::Spectral;
use super::{FluidError, KinematicViscosity};

/// Neighbours of the cell at `(i, j, k)`, one step down and up along each axis.
#[derive(Debug, Clone, Copy)]
struct Near {
    here: usize,
    down: [usize; 3],
    up: [usize; 3],
}

/// Velocity, pressure and one scalar on a periodic staggered grid.
///
/// Terms: PH-05-013
#[derive(Debug, Clone)]
pub struct PeriodicFlow {
    n: [usize; 3],
    h: [f64; 3],
    nu: f64,
    mixing: f64,
    pressure: Spectral,
    phi: Vec<f64>,
    /// Velocity on the lower face of each cell, m/s.
    pub velocity: [Vec<f64>; 3],
    /// Carried scalar at the cell centres.
    pub scalar: Vec<f64>,
}

/// Van Leer slope from the two one-sided differences.
fn limited(a: f64, b: f64) -> f64 {
    if a * b > 0.0 {
        2.0 * a * b / (a + b)
    } else {
        0.0
    }
}

impl PeriodicFlow {
    /// Gas at rest. `mixing` is the diffusivity of the scalar.
    ///
    /// # Errors
    /// [`FluidError::InvalidGrid`] unless all axes are periodic with lengths made of the factors
    /// 2, 3 and 5.
    pub fn new(
        grid: &Grid,
        nu: KinematicViscosity,
        mixing: KinematicViscosity,
    ) -> Result<Self, FluidError> {
        let pressure = Spectral::new(grid).ok_or_else(|| {
            FluidError::InvalidGrid("periodic axes with lengths 2^a 3^b 5^c are needed".into())
        })?;
        let zero = vec![0.0; grid.cell_count()];
        Ok(Self {
            n: grid.n,
            h: grid.h,
            nu: nu.value(),
            mixing: mixing.value(),
            pressure,
            phi: zero.clone(),
            velocity: [zero.clone(), zero.clone(), zero.clone()],
            scalar: zero,
        })
    }

    /// Evaluates `f` at every cell, slabs in parallel.
    fn each(&self, f: impl Fn(Near) -> f64 + Sync) -> Vec<f64> {
        let [nx, ny, nz] = self.n;
        let plane = nx * ny;
        let mut out = vec![0.0; plane * nz];
        out.par_chunks_mut(plane).enumerate().for_each(|(k, slab)| {
            let (kd, ku) = ((k + nz - 1) % nz * plane, (k + 1) % nz * plane);
            for (j, row) in slab.chunks_mut(nx).enumerate() {
                let base = nx * j + plane * k;
                let (jd, ju) = ((j + ny - 1) % ny * nx, (j + 1) % ny * nx);
                for (i, v) in row.iter_mut().enumerate() {
                    *v = f(Near {
                        here: base + i,
                        down: [
                            base + if i == 0 { nx - 1 } else { i - 1 },
                            jd + plane * k + i,
                            kd + nx * j + i,
                        ],
                        up: [
                            base + if i + 1 == nx { 0 } else { i + 1 },
                            ju + plane * k + i,
                            ku + nx * j + i,
                        ],
                    });
                }
            }
        });
        out
    }

    /// Index one step up along `a` from `q`, a neighbour of a cell.
    fn raise(&self, q: usize, a: usize) -> usize {
        let [nx, ny, nz] = self.n;
        let plane = nx * ny;
        match a {
            0 if (q + 1) % nx == 0 => q + 1 - nx,
            0 => q + 1,
            1 if q / nx % ny + 1 == ny => q + nx - plane,
            1 => q + nx,
            _ if q / plane + 1 == nz => q + plane - plane * nz,
            _ => q + plane,
        }
    }

    fn rhs(&self, u: &[Vec<f64>; 3], c: usize, force: &[f64]) -> Vec<f64> {
        let w = &u[c];
        self.each(|p| {
            let u0 = w[p.here];
            let (hi, lo) = (0.5 * (u0 + w[p.up[c]]), 0.5 * (w[p.down[c]] + u0));
            let mut s = -(hi * hi - lo * lo) / self.h[c] + force[p.here];
            for a in 0..3 {
                let (d, h) = (&u[a], self.h[a]);
                s += self.nu * (w[p.down[a]] + w[p.up[a]] - 2.0 * u0) / (h * h);
                if a != c {
                    let below = p.down[c];
                    let over = 0.25 * (u0 + w[p.up[a]]) * (d[self.raise(below, a)] + d[p.up[a]]);
                    let under = 0.25 * (w[p.down[a]] + u0) * (d[below] + d[p.here]);
                    s -= (over - under) / h;
                }
            }
            s
        })
    }

    fn slope_of(&self, f: &[f64], a: usize) -> Vec<f64> {
        self.each(|p| limited(f[p.here] - f[p.down[a]], f[p.up[a]] - f[p.here]))
    }

    fn transport(&self, f: &[f64]) -> Vec<f64> {
        let mut total = vec![0.0; f.len()];
        for a in 0..3 {
            let (slope, u, h) = (self.slope_of(f, a), &self.velocity[a], self.h[a]);
            let flux = self.each(|p| {
                let (l, r, u) = (p.down[a], p.here, u[p.here]);
                let carried = if u > 0.0 {
                    f[l] + 0.5 * slope[l]
                } else {
                    f[r] - 0.5 * slope[r]
                };
                u * carried - self.mixing * (f[r] - f[l]) / h
            });
            let part = self.each(|p| (flux[p.here] - flux[p.up[a]]) / h);
            total.iter_mut().zip(part).for_each(|(t, p)| *t += p);
        }
        total
    }

    /// One step of `dt` seconds: the flow under the accelerations `force` (on the lower faces),
    /// then the scalar in the new flow.
    ///
    /// Terms: PH-05-013, PH-05-025
    pub fn step(&mut self, dt: f64, force: &[Vec<f64>; 3]) {
        let gradient =
            |phi: &[f64], c: usize| self.each(|p| (phi[p.here] - phi[p.down[c]]) / self.h[c]);
        let g: [Vec<f64>; 3] = std::array::from_fn(|c| gradient(&self.phi, c));
        let u0 = &self.velocity;
        let k1: [Vec<f64>; 3] = std::array::from_fn(|c| self.rhs(u0, c, &force[c]));
        let u1: [Vec<f64>; 3] = std::array::from_fn(|c| {
            self.each(|p| u0[c][p.here] + dt * (k1[c][p.here] - g[c][p.here]))
        });
        let k2: [Vec<f64>; 3] = std::array::from_fn(|c| self.rhs(&u1, c, &force[c]));
        let us: [Vec<f64>; 3] = std::array::from_fn(|c| {
            self.each(|p| {
                let i = p.here;
                u0[c][i] + dt * (0.5 * (k1[c][i] + k2[c][i]) - g[c][i])
            })
        });
        let source = self.each(|p| {
            let d: f64 = (0..3)
                .map(|a| (us[a][p.up[a]] - us[a][p.here]) / self.h[a])
                .sum();
            -d / dt
        });
        let delta = self.pressure.solve(&source);
        self.velocity = std::array::from_fn(|c| {
            let g = gradient(&delta, c);
            us[c].iter().zip(&g).map(|(u, g)| u - dt * g).collect()
        });
        self.phi.iter_mut().zip(&delta).for_each(|(p, d)| *p += d);
        let k1 = self.transport(&self.scalar);
        let half: Vec<f64> = self
            .scalar
            .iter()
            .zip(&k1)
            .map(|(s, k)| s + dt * k)
            .collect();
        let k2 = self.transport(&half);
        for ((s, a), b) in self.scalar.iter_mut().zip(&k1).zip(&k2) {
            *s += 0.5 * dt * (a + b);
        }
    }
}
