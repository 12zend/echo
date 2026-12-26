//! Fast flow of a gas with carried scalars in a box that is periodic sideways, with a periodic or a
//! closed height.
//!
//! Same scheme as [`super::Solver`] with [`crate::convection::Energy`]: staggered grid, Heun steps,
//! incremental projection, limited upwind transport of the scalar. The neighbours are looked up in
//! tables, the slabs run in parallel, and the pressure is solved directly. The test
//! `direct_pressure` compares it with the reference.
//!
//! A closed height has a floor and a lid without friction: the pressure has no normal
//! gradient at either. Unresolved turbulence can be
//! given as an eddy viscosity after Smagorinsky (1963) with the damping by stratification of Lilly
//! (1962).
//!
//! Terms: PH-05-013, PH-05-025, PH-05-026, PH-30-028

use rayon::prelude::*;

use super::grid::Grid;
use super::spectral::{Layered, Spectral};
use super::{FluidError, KinematicViscosity};

/// Pressure solver for the kind of height.
#[derive(Debug, Clone)]
enum Poisson {
    Periodic(Spectral),
    Closed(Layered),
}

/// Neighbours of the cell at `(i, j, k)`, one step down and up along each axis.
#[derive(Debug, Clone, Copy)]
struct Near {
    here: usize,
    down: [usize; 3],
    up: [usize; 3],
    /// Next to the closed floor or lid.
    floor: bool,
    lid: bool,
}

/// Velocity, pressure and carried scalars on a staggered grid.
///
/// Terms: PH-05-013
#[derive(Debug, Clone)]
pub struct PeriodicFlow {
    n: [usize; 3],
    h: [f64; 3],
    nu: f64,
    mixing: f64,
    pressure: Poisson,
    closed: bool,
    phi: Vec<f64>,
    /// Eddy viscosity at the cell centres, m²/s; empty without a model of turbulence.
    eddy: Vec<f64>,
    /// Velocity on the lower face of each cell, m/s.
    pub velocity: [Vec<f64>; 3],
    /// Carried scalars at the cell centres.
    pub scalars: Vec<Vec<f64>>,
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
    /// Gas at rest with `scalars` carried fields of zeros. `mixing` is their diffusivity. The grid
    /// is periodic along x and z; a height that is not periodic has a floor and a lid.
    ///
    /// # Errors
    /// [`FluidError::InvalidGrid`] for a side that is not periodic, or a length that is not made of
    /// the factors 2, 3 and 5.
    pub fn new(
        grid: &Grid,
        nu: KinematicViscosity,
        mixing: KinematicViscosity,
        scalars: usize,
    ) -> Result<Self, FluidError> {
        let closed = !grid.periodic[1];
        let pressure = if closed {
            Layered::new(grid).map(Poisson::Closed)
        } else {
            Spectral::new(grid).map(Poisson::Periodic)
        };
        let pressure = pressure.ok_or_else(|| {
            FluidError::InvalidGrid("periodic sides with lengths 2^a 3^b 5^c are needed".into())
        })?;
        let zero = vec![0.0; grid.n.iter().product()];
        Ok(Self {
            n: grid.n,
            h: grid.h,
            nu: nu.value(),
            mixing: mixing.value(),
            pressure,
            closed,
            phi: zero.clone(),
            eddy: Vec::new(),
            velocity: [zero.clone(), zero.clone(), zero.clone()],
            scalars: vec![zero; scalars],
        })
    }

    /// Largest eddy viscosity, m²/s.
    pub fn largest_eddy(&self) -> f64 {
        self.eddy.par_iter().copied().reduce(|| 0.0, f64::max)
    }

    /// Sets the eddy viscosity `(C Δ)² √(|S|² − N²/Pr)` of the present flow, `Pr = 1/3`. `n2` is the
    /// squared buoyancy frequency (s⁻²) of a cell from its index and those of the cells above and
    /// below.
    ///
    /// Terms: PH-30-028, PH-05-003
    pub fn update_eddy(&mut self, c: f64, n2: impl Fn(usize, usize, usize) -> f64 + Sync) {
        let [u, v, w] = &self.velocity;
        let [hx, hy, hz] = self.h;
        let l2 = c * c * (hx * hy * hz).powf(2.0 / 3.0);
        let eddy = self.each(|p| {
            let i = p.here;
            let (up, down) = (p.up, p.down);
            // Normal rates at the centre, shears from differences over two cells.
            let d = [
                (u[up[0]] - u[i]) / hx,
                (v[up[1]] - v[i]) / hy,
                (w[up[2]] - w[i]) / hz,
            ];
            let mid = |f: &[f64], a: usize, q: usize| 0.5 * (f[q] + f[self.raise(q, a)]);
            let (above, below) = (
                if p.lid { i } else { up[1] },
                if p.floor { i } else { down[1] },
            );
            let tall = if p.lid || p.floor { hy } else { 2.0 * hy };
            let xy = (mid(u, 0, above) - mid(u, 0, below)) / tall
                + (mid(v, 1, up[0]) - mid(v, 1, down[0])) / (2.0 * hx);
            let zy = (mid(w, 2, above) - mid(w, 2, below)) / tall
                + (mid(v, 1, up[2]) - mid(v, 1, down[2])) / (2.0 * hz);
            let xz = (mid(u, 0, up[2]) - mid(u, 0, down[2])) / (2.0 * hz)
                + (mid(w, 2, up[0]) - mid(w, 2, down[0])) / (2.0 * hx);
            let s2 = 2.0 * d.iter().map(|d| d * d).sum::<f64>() + xy * xy + zy * zy + xz * xz;
            l2 * (s2 - 3.0 * n2(i, above, below)).max(0.0).sqrt()
        });
        self.eddy = eddy;
    }

    /// Eddy viscosity between two cells.
    fn between(&self, a: usize, b: usize) -> f64 {
        if self.eddy.is_empty() {
            0.0
        } else {
            0.5 * (self.eddy[a] + self.eddy[b])
        }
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
                        floor: self.closed && j == 0,
                        lid: self.closed && j + 1 == ny,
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
            if c == 1 && p.floor {
                return 0.0;
            }
            let u0 = w[p.here];
            let (hi, lo) = (0.5 * (u0 + w[p.up[c]]), 0.5 * (w[p.down[c]] + u0));
            let mut s = -(hi * hi - lo * lo) / self.h[c] + force[p.here];
            for a in 0..3 {
                let (d, h) = (&u[a], self.h[a]);
                // Normal stress sits in the cells on both sides of the face, shear between them.
                let (above, below) = if a == c {
                    (p.here, p.down[c])
                } else {
                    (p.up[a], p.down[a])
                };
                if !(a == 1 && a != c && p.lid) {
                    let nu = self.nu + self.between(p.here, above);
                    s += nu * (w[p.up[a]] - u0) / (h * h);
                }
                if !(a == 1 && a != c && p.floor) {
                    let nu = self.nu + self.between(if a == c { below } else { p.here }, below);
                    s += nu * (w[p.down[a]] - u0) / (h * h);
                }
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
        self.each(|p| {
            if a == 1 && (p.floor || p.lid) {
                return 0.0;
            }
            limited(f[p.here] - f[p.down[a]], f[p.up[a]] - f[p.here])
        })
    }

    fn transport(&self, f: &[f64]) -> Vec<f64> {
        let mut total = vec![0.0; f.len()];
        for a in 0..3 {
            let (slope, u, h) = (self.slope_of(f, a), &self.velocity[a], self.h[a]);
            let flux = self.each(|p| {
                if a == 1 && p.floor {
                    return 0.0;
                }
                let (l, r, u) = (p.down[a], p.here, u[p.here]);
                // Turbulence mixes heat and vapour three times as fast as momentum (Pr = 1/3).
                let mixing = self.mixing + 3.0 * self.between(l, r);
                let carried = if u > 0.0 {
                    f[l] + 0.5 * slope[l]
                } else {
                    f[r] - 0.5 * slope[r]
                };
                u * carried - mixing * (f[r] - f[l]) / h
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
        let gradient = |phi: &[f64], c: usize| {
            self.each(|p| {
                if c == 1 && p.floor {
                    0.0
                } else {
                    (phi[p.here] - phi[p.down[c]]) / self.h[c]
                }
            })
        };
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
        let delta = match &self.pressure {
            Poisson::Periodic(p) => p.solve(&source),
            Poisson::Closed(p) => p.solve(&source),
        };
        self.velocity = std::array::from_fn(|c| {
            let g = gradient(&delta, c);
            us[c].iter().zip(&g).map(|(u, g)| u - dt * g).collect()
        });
        self.phi.iter_mut().zip(&delta).for_each(|(p, d)| *p += d);
        for i in 0..self.scalars.len() {
            let f = &self.scalars[i];
            if f.par_iter().all(|v| *v == f[0]) {
                // Even fields stay as they are in a flow without sources.
                continue;
            }
            let k1 = self.transport(f);
            let half: Vec<f64> = f.iter().zip(&k1).map(|(s, k)| s + dt * k).collect();
            let k2 = self.transport(&half);
            for ((s, a), b) in self.scalars[i].iter_mut().zip(&k1).zip(&k2) {
                *s += 0.5 * dt * (a + b);
            }
        }
    }
}
