//! Two-dimensional linear acoustics on a staggered grid (leapfrog in time).
//!
//! The equations are `∂u/∂t = −∇p/ρ₀` and `∂p/∂t = −ρ₀c²∇·u` (PH-17-001, T1).
//! Pressure sits at cell centres. The x-velocity lives on x-faces and the
//! y-velocity on y-faces, so both gradients are second order.
//! Velocity is stored at half steps: `u^{n+1/2}` is updated from `p^n`, then
//! `p^{n+1}` from `u^{n+1/2}`.
//!
//! Boundaries: the outer faces carry zero normal velocity (rigid walls). A
//! sponge layer of quadratic profile damps `p` and `u` near the edges, which is
//! a simple absorbing boundary and not a PML. Its reflection is measured in the
//! tests and is not claimed to be zero.
//!
//! Stability: the 2-D Courant number `S = c·dt/h` must satisfy `S ≤ 1/√2`.
//!
//! Terms: PH-17-001, PH-17-002, PH-17-003, PH-17-004, PH-17-005

use echo_core::units::{Dim, Length, Pressure, Quantity, Time};
use typenum::consts::{N2, P1, Z0};

use super::Medium;

/// Energy per unit depth in 2-D (kg s⁻², i.e. J m⁻¹).
///
/// Terms: PH-17-001
pub type EnergyPerDepth<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Error when the grid parameters cannot give a stable scheme.
#[derive(Debug, Clone, PartialEq)]
pub enum FdtdError {
    /// The Courant number exceeds the 2-D stability limit `1/√2`.
    UnstableCourant(f64),
    /// The grid needs at least one cell in each direction.
    EmptyGrid,
}

impl core::fmt::Display for FdtdError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::UnstableCourant(s) => write!(f, "Courant number {s} exceeds 1/sqrt(2)"),
            Self::EmptyGrid => write!(f, "grid must have at least one cell per axis"),
        }
    }
}

impl std::error::Error for FdtdError {}

/// A 2-D staggered grid of linear acoustic fields with rigid outer walls.
///
/// Terms: PH-17-001, PH-17-002, PH-17-004
#[derive(Debug, Clone)]
pub struct Grid2d {
    nx: usize,
    ny: usize,
    h: f64,
    dt: f64,
    rho: f64,
    c: f64,
    p: Vec<f64>,
    ux: Vec<f64>,
    uy: Vec<f64>,
    // Snapshot of (p^n, u^{n-1/2}) taken at the start of the last step, used by
    // the leapfrog energy diagnostic.
    prev_p: Vec<f64>,
    prev_ux: Vec<f64>,
    prev_uy: Vec<f64>,
    damp_p: Vec<f64>,
    damp_x: Vec<f64>,
    damp_y: Vec<f64>,
    steps: u64,
}

impl Grid2d {
    /// Creates a rigid-walled grid of `nx × ny` cells of size `h`.
    ///
    /// The time step is `dt = courant · h / c`. The Courant number must be in
    /// `(0, 1/√2]`.
    ///
    /// Terms: PH-17-001, PH-17-004
    pub fn new(
        nx: usize,
        ny: usize,
        h: Length<f64>,
        medium: Medium,
        courant: f64,
    ) -> Result<Self, FdtdError> {
        if nx == 0 || ny == 0 {
            return Err(FdtdError::EmptyGrid);
        }
        if !(courant > 0.0 && courant <= std::f64::consts::FRAC_1_SQRT_2 + 1e-15) {
            return Err(FdtdError::UnstableCourant(courant));
        }
        let h = h.value();
        let c = medium.c.value();
        let dt = courant * h / c;
        Ok(Self {
            nx,
            ny,
            h,
            dt,
            rho: medium.rho0.value(),
            c,
            p: vec![0.0; nx * ny],
            ux: vec![0.0; (nx + 1) * ny],
            uy: vec![0.0; nx * (ny + 1)],
            prev_p: vec![0.0; nx * ny],
            prev_ux: vec![0.0; (nx + 1) * ny],
            prev_uy: vec![0.0; nx * (ny + 1)],
            damp_p: vec![1.0; nx * ny],
            damp_x: vec![1.0; (nx + 1) * ny],
            damp_y: vec![1.0; nx * (ny + 1)],
            steps: 0,
        })
    }

    /// Adds a sponge layer of `width` cells on all four sides. Inside the layer
    /// the damping rate is `sigma_max · ((width − d)/width)²`, where `d` is the
    /// distance in cells from the edge.
    ///
    /// Terms: PH-17-002
    pub fn with_sponge(mut self, width: usize, sigma_max: f64) -> Self {
        let dt = self.dt;
        let w = width as f64;
        let factor = |d: f64| -> f64 {
            if d >= w {
                1.0
            } else {
                let s = sigma_max * ((w - d) / w).powi(2);
                1.0 - s * dt
            }
        };
        let (nx, ny) = (self.nx, self.ny);
        for j in 0..ny {
            for i in 0..nx {
                let d = (i as f64 + 0.5)
                    .min(nx as f64 - i as f64 - 0.5)
                    .min(j as f64 + 0.5)
                    .min(ny as f64 - j as f64 - 0.5);
                self.damp_p[i + nx * j] = factor(d);
            }
        }
        for j in 0..ny {
            for i in 0..=nx {
                let d = (i as f64)
                    .min(nx as f64 - i as f64)
                    .min(j as f64 + 0.5)
                    .min(ny as f64 - j as f64 - 0.5);
                self.damp_x[i + (nx + 1) * j] = factor(d);
            }
        }
        for j in 0..=ny {
            for i in 0..nx {
                let d = (i as f64 + 0.5)
                    .min(nx as f64 - i as f64 - 0.5)
                    .min(j as f64)
                    .min(ny as f64 - j as f64);
                self.damp_y[i + nx * j] = factor(d);
            }
        }
        self
    }

    /// Sets the initial pressure from `f(x, y)` at cell centres. The velocity is
    /// set so that `u(0) = 0` to second order: `u^{-1/2} = (dt / 2ρ) ∇p`.
    ///
    /// Terms: PH-17-001, PH-17-004
    pub fn set_initial_pressure<F>(&mut self, f: F)
    where
        F: Fn(Length<f64>, Length<f64>) -> Pressure<f64>,
    {
        for j in 0..self.ny {
            for i in 0..self.nx {
                let x = Length::new((i as f64 + 0.5) * self.h);
                let y = Length::new((j as f64 + 0.5) * self.h);
                self.p[i + self.nx * j] = f(x, y).value();
            }
        }
        let g = self.dt / (2.0 * self.rho);
        for j in 0..self.ny {
            for i in 1..self.nx {
                let grad = (self.p[i + self.nx * j] - self.p[i - 1 + self.nx * j]) / self.h;
                self.ux[i + (self.nx + 1) * j] = g * grad;
            }
        }
        for j in 1..self.ny {
            for i in 0..self.nx {
                let grad = (self.p[i + self.nx * j] - self.p[i + self.nx * (j - 1)]) / self.h;
                self.uy[i + self.nx * j] = g * grad;
            }
        }
    }

    /// Advances the fields by one time step.
    ///
    /// Terms: PH-17-001, PH-17-004
    pub fn step(&mut self) {
        let (nx, ny) = (self.nx, self.ny);
        self.prev_p.copy_from_slice(&self.p);
        self.prev_ux.copy_from_slice(&self.ux);
        self.prev_uy.copy_from_slice(&self.uy);
        let k_u = self.dt / (self.rho * self.h);
        for j in 0..ny {
            for i in 1..nx {
                let idx = i + (nx + 1) * j;
                let grad = self.p[i + nx * j] - self.p[i - 1 + nx * j];
                self.ux[idx] = (self.ux[idx] - k_u * grad) * self.damp_x[idx];
            }
        }
        for j in 1..ny {
            for i in 0..nx {
                let idx = i + nx * j;
                let grad = self.p[i + nx * j] - self.p[i + nx * (j - 1)];
                self.uy[idx] = (self.uy[idx] - k_u * grad) * self.damp_y[idx];
            }
        }
        let k_p = self.rho * self.c * self.c * self.dt / self.h;
        for j in 0..ny {
            for i in 0..nx {
                let div = (self.ux[(i + 1) + (nx + 1) * j] - self.ux[i + (nx + 1) * j])
                    + (self.uy[i + nx * (j + 1)] - self.uy[i + nx * j]);
                let idx = i + nx * j;
                self.p[idx] = (self.p[idx] - k_p * div) * self.damp_p[idx];
            }
        }
        self.steps += 1;
    }

    /// Advances by `n` time steps.
    ///
    /// Terms: PH-17-004
    pub fn run(&mut self, n: u64) {
        for _ in 0..n {
            self.step();
        }
    }

    /// Time at the current pressure field (`steps · dt`).
    ///
    /// Terms: PH-17-004
    pub fn time(&self) -> Time<f64> {
        Time::new(self.steps as f64 * self.dt)
    }

    /// Time step `dt`.
    ///
    /// Terms: PH-17-004
    pub fn dt(&self) -> Time<f64> {
        Time::new(self.dt)
    }

    /// Pressure at cell `(i, j)`.
    ///
    /// Terms: PH-17-001
    pub fn pressure(&self, i: usize, j: usize) -> Pressure<f64> {
        Pressure::new(self.p[i + self.nx * j])
    }

    /// Number of cells along x and y.
    pub fn shape(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// Discrete acoustic energy per unit depth, `½ h² [ Σ (p^n)²/(ρc²) +
    /// ρ Σ u^{n+½}·u^{n−½} ]` (cells for pressure, faces for velocity), where
    /// `p^n` and `u^{n±½}` are the states straddling the last step.
    ///
    /// Eliminating the velocity from the staggered update gives
    /// `(p^{n+1})² − (p^n)² = ρ²c² (W_n − W_{n+1})` with `W_n = u^{n+½}·u^{n−½}`.
    /// So this quantity is exactly conserved in the lossless rigid case, up to
    /// round-off. Before the first step, `u^{−1/2}·u^{−1/2}` stands in for `W_0`,
    /// which differs by `O(dt²)`. Measure drift from the value after one step.
    ///
    /// Terms: PH-17-001, PH-17-004, PH-17-005
    pub fn energy(&self) -> EnergyPerDepth<f64> {
        let mut pot = 0.0;
        let mut kin = 0.0;
        if self.steps == 0 {
            for a in &self.p {
                pot += a * a;
            }
            for a in self.ux.iter().chain(self.uy.iter()) {
                kin += a * a;
            }
        } else {
            for a in &self.prev_p {
                pot += a * a;
            }
            for (a, b) in self.ux.iter().zip(self.prev_ux.iter()) {
                kin += a * b;
            }
            for (a, b) in self.uy.iter().zip(self.prev_uy.iter()) {
                kin += a * b;
            }
        }
        let e = 0.5 * (pot / (self.rho * self.c * self.c) + self.rho * kin);
        EnergyPerDepth::new(e * self.h * self.h)
    }
}
