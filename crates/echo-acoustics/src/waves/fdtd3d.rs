//! Three-dimensional linear acoustics on a staggered grid (rigid outer walls).
//!
//! Same scheme as [`crate::waves::fdtd::Grid2d`], extended to three axes:
//! `u^{n+½} = u^{n−½} − (dt/ρ₀h)∇p^n`, `p^{n+1} = p^n − (ρ₀c²dt/h)∇·u^{n+½}`.
//! Pressure sits at cell centres. The x, y and z velocities sit on the matching
//! faces. Outer faces carry zero normal velocity. Only the rigid box is provided
//! here (no sponge or impedance walls).
//!
//! Stability: `S = c·dt/h ≤ 1/√3` in 3-D.
//!
//! Terms: PH-17-001, PH-17-004

use echo_core::units::{Length, Pressure, Time};

use super::Medium;
use super::fdtd::FdtdError;

/// A 3-D staggered grid of linear acoustic fields with rigid outer walls.
///
/// Terms: PH-17-001, PH-17-004
#[derive(Debug, Clone)]
pub struct Grid3d {
    nx: usize,
    ny: usize,
    nz: usize,
    h: f64,
    dt: f64,
    rho: f64,
    c: f64,
    p: Vec<f64>,
    ux: Vec<f64>,
    uy: Vec<f64>,
    uz: Vec<f64>,
    steps: u64,
}

impl Grid3d {
    /// Creates a rigid box of `nx × ny × nz` cells of size `h`.
    ///
    /// Terms: PH-17-001, PH-17-004
    pub fn new(
        dims: (usize, usize, usize),
        h: Length<f64>,
        medium: Medium,
        courant: f64,
    ) -> Result<Self, FdtdError> {
        let (nx, ny, nz) = dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(FdtdError::EmptyGrid);
        }
        if !(courant > 0.0 && courant <= 1.0 / 3f64.sqrt() + 1e-15) {
            return Err(FdtdError::UnstableCourant(courant));
        }
        let h = h.value();
        let c = medium.c.value();
        Ok(Self {
            nx,
            ny,
            nz,
            h,
            dt: courant * h / c,
            rho: medium.rho0.value(),
            c,
            p: vec![0.0; nx * ny * nz],
            ux: vec![0.0; (nx + 1) * ny * nz],
            uy: vec![0.0; nx * (ny + 1) * nz],
            uz: vec![0.0; nx * ny * (nz + 1)],
            steps: 0,
        })
    }

    /// Sets the initial pressure from `f(x, y, z)` at cell centres, with the
    /// velocity at `t = 0` set to zero to second order (`u^{−1/2} = (dt/2ρ)∇p`).
    ///
    /// Terms: PH-17-001, PH-17-004
    pub fn set_initial_pressure<F>(&mut self, f: F)
    where
        F: Fn(Length<f64>, Length<f64>, Length<f64>) -> Pressure<f64>,
    {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let x = Length::new((i as f64 + 0.5) * self.h);
                    let y = Length::new((j as f64 + 0.5) * self.h);
                    let z = Length::new((k as f64 + 0.5) * self.h);
                    let idx = self.cell(i, j, k);
                    self.p[idx] = f(x, y, z).value();
                }
            }
        }
        let g = self.dt / (2.0 * self.rho * self.h);
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let d = self.p[self.cell(i, j, k)] - self.p[self.cell(i - 1, j, k)];
                    let idx = self.fx(i, j, k);
                    self.ux[idx] = g * d;
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let d = self.p[self.cell(i, j, k)] - self.p[self.cell(i, j - 1, k)];
                    let idx = self.fy(i, j, k);
                    self.uy[idx] = g * d;
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let d = self.p[self.cell(i, j, k)] - self.p[self.cell(i, j, k - 1)];
                    let idx = self.fz(i, j, k);
                    self.uz[idx] = g * d;
                }
            }
        }
    }

    /// Advances the fields by one time step.
    ///
    /// Terms: PH-17-001, PH-17-004
    pub fn step(&mut self) {
        let (nx, ny, nz) = (self.nx, self.ny, self.nz);
        let k_u = self.dt / (self.rho * self.h);
        for k in 0..nz {
            for j in 0..ny {
                for i in 1..nx {
                    let d = self.p[self.cell(i, j, k)] - self.p[self.cell(i - 1, j, k)];
                    let idx = self.fx(i, j, k);
                    self.ux[idx] -= k_u * d;
                }
            }
        }
        for k in 0..nz {
            for j in 1..ny {
                for i in 0..nx {
                    let d = self.p[self.cell(i, j, k)] - self.p[self.cell(i, j - 1, k)];
                    let idx = self.fy(i, j, k);
                    self.uy[idx] -= k_u * d;
                }
            }
        }
        for k in 1..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let d = self.p[self.cell(i, j, k)] - self.p[self.cell(i, j, k - 1)];
                    let idx = self.fz(i, j, k);
                    self.uz[idx] -= k_u * d;
                }
            }
        }
        let k_p = self.rho * self.c * self.c * self.dt / self.h;
        for k in 0..nz {
            for j in 0..ny {
                for i in 0..nx {
                    let div = (self.ux[self.fx(i + 1, j, k)] - self.ux[self.fx(i, j, k)])
                        + (self.uy[self.fy(i, j + 1, k)] - self.uy[self.fy(i, j, k)])
                        + (self.uz[self.fz(i, j, k + 1)] - self.uz[self.fz(i, j, k)]);
                    let idx = self.cell(i, j, k);
                    self.p[idx] -= k_p * div;
                }
            }
        }
        self.steps += 1;
    }

    /// Time at the current pressure field (`steps · dt`).
    ///
    /// Terms: PH-17-004
    pub fn time(&self) -> Time<f64> {
        Time::new(self.steps as f64 * self.dt)
    }

    /// Pressure at cell `(i, j, k)`.
    ///
    /// Terms: PH-17-001
    pub fn pressure(&self, i: usize, j: usize, k: usize) -> Pressure<f64> {
        Pressure::new(self.p[self.cell(i, j, k)])
    }

    fn cell(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.nx * (j + self.ny * k)
    }

    fn fx(&self, i: usize, j: usize, k: usize) -> usize {
        i + (self.nx + 1) * (j + self.ny * k)
    }

    fn fy(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.nx * (j + (self.ny + 1) * k)
    }

    fn fz(&self, i: usize, j: usize, k: usize) -> usize {
        i + self.nx * (j + self.ny * k)
    }
}
