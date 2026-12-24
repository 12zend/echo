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

use super::{Impedance, Medium};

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
    // Outer walls: `None` is rigid, `Some(Z)` is a locally reacting impedance
    // wall, and `drive` is a plane-wave amplitude injected through that wall.
    wall_z: [Option<f64>; 4],
    drive: [f64; 4],
    // Faces forced to zero normal velocity (thin rigid obstacles).
    blocked_x: Vec<bool>,
    blocked_y: Vec<bool>,
    steps: u64,
}

/// One of the four outer sides of a 2-D grid.
///
/// Terms: PH-17-002
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// `x = 0`, outward normal `−x`.
    Left,
    /// `x = L_x`, outward normal `+x`.
    Right,
    /// `y = 0`, outward normal `−y`.
    Bottom,
    /// `y = L_y`, outward normal `+y`.
    Top,
}

impl Side {
    fn index(self) -> usize {
        match self {
            Self::Left => 0,
            Self::Right => 1,
            Self::Bottom => 2,
            Self::Top => 3,
        }
    }
}

impl Grid2d {
    /// Sets the impedance of one outer wall, `Z = p/u_n` with `u_n` the velocity
    /// into the wall. `Z = ρ₀c` is perfectly absorbing at normal incidence. The
    /// normal-incidence reflection coefficient of a plane wave is
    /// `R = (Z − ρ₀c)/(Z + ρ₀c)`.
    ///
    /// Terms: PH-17-007
    pub fn set_wall_impedance(&mut self, side: Side, z: Impedance<f64>) {
        self.wall_z[side.index()] = Some(z.value());
    }

    /// Sets the plane-wave amplitude (pressure) that the wall on `side` injects
    /// into the domain. The wall must have an impedance set, or ρ₀c is used.
    /// The injected wave is added to the absorbing boundary value `2a/Z`.
    ///
    /// Terms: PH-17-001, PH-17-007
    pub fn set_drive(&mut self, side: Side, amplitude: Pressure<f64>) {
        self.drive[side.index()] = amplitude.value();
    }

    /// Forces the x-face `(i, j)` to zero normal velocity (a thin rigid obstacle).
    /// Face index `i` runs from `0` to `nx`.
    ///
    /// Terms: PH-17-007
    pub fn block_x_face(&mut self, i: usize, j: usize) {
        let idx = i + (self.nx + 1) * j;
        self.blocked_x[idx] = true;
        self.ux[idx] = 0.0;
    }

    /// Forces the y-face `(i, j)` to zero normal velocity. Face index `j` runs
    /// from `0` to `ny`.
    ///
    /// Terms: PH-17-007
    pub fn block_y_face(&mut self, i: usize, j: usize) {
        let idx = i + self.nx * j;
        self.blocked_y[idx] = true;
        self.uy[idx] = 0.0;
    }

    /// Adds a pressure increment to cell `(i, j)` (a point source). The caller
    /// supplies `Q · dt / h²` for a source of strength `Q`.
    ///
    /// Terms: PH-17-001
    pub fn inject_pressure(&mut self, i: usize, j: usize, dp: Pressure<f64>) {
        self.p[i + self.nx * j] += dp.value();
    }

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
            wall_z: [None; 4],
            drive: [0.0; 4],
            blocked_x: vec![false; (nx + 1) * ny],
            blocked_y: vec![false; nx * (ny + 1)],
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
        // Thin rigid obstacles keep zero normal velocity.
        for (u, &b) in self.ux.iter_mut().zip(self.blocked_x.iter()) {
            if b {
                *u = 0.0;
            }
        }
        for (u, &b) in self.uy.iter_mut().zip(self.blocked_y.iter()) {
            if b {
                *u = 0.0;
            }
        }
        let k_p = self.rho * self.c * self.c * self.dt / self.h;
        let rho_c = self.rho * self.c;
        let [zl, zr, zb, zt] = [0, 1, 2, 3].map(|k| self.wall_z[k].unwrap_or(rho_c));
        let [al, ar, ab, at] = self.drive;
        let [wl, wr, wb, wt] = [0, 1, 2, 3].map(|k| self.wall_z[k].is_some());
        for j in 0..ny {
            for i in 0..nx {
                let idx = i + nx * j;
                let p_old = self.p[idx];
                // Interior faces give `div_rest`. A wall face with impedance Z gives
                // the implicit term P/(2Z) − 2a/Z, where P = p^n + p^{n+1}, so the
                // update is solved for p^{n+1} in the wall cells.
                let mut div_rest = 0.0;
                let mut q = 0.0; // Σ k_p/(2Z) over the walls touching this cell
                let mut dsum = 0.0; // Σ 2a/Z over the walls touching this cell
                let fx_l = i + (nx + 1) * j;
                let fx_r = i + 1 + (nx + 1) * j;
                if i == 0 && wl {
                    q += k_p / (2.0 * zl);
                    dsum += 2.0 * al / zl;
                } else {
                    div_rest -= self.ux[fx_l];
                }
                if i == nx - 1 && wr {
                    q += k_p / (2.0 * zr);
                    dsum += 2.0 * ar / zr;
                } else {
                    div_rest += self.ux[fx_r];
                }
                let fy_b = idx;
                let fy_t = i + nx * (j + 1);
                if j == 0 && wb {
                    q += k_p / (2.0 * zb);
                    dsum += 2.0 * ab / zb;
                } else {
                    div_rest -= self.uy[fy_b];
                }
                if j == ny - 1 && wt {
                    q += k_p / (2.0 * zt);
                    dsum += 2.0 * at / zt;
                } else {
                    div_rest += self.uy[fy_t];
                }
                let p_new = (p_old * (1.0 - q) - k_p * div_rest + k_p * dsum) / (1.0 + q);
                self.p[idx] = p_new * self.damp_p[idx];
            }
        }
        // Record the wall-face velocities implied by the time-centred condition.
        if wl {
            for j in 0..ny {
                let idx = (nx + 1) * j;
                self.ux[idx] = -0.5 * (self.prev_p[nx * j] + self.p[nx * j]) / zl + 2.0 * al / zl;
            }
        }
        if wr {
            for j in 0..ny {
                let idx = nx + (nx + 1) * j;
                self.ux[idx] = 0.5 * (self.prev_p[(nx - 1) + nx * j] + self.p[(nx - 1) + nx * j])
                    / zr
                    - 2.0 * ar / zr;
            }
        }
        if wb {
            for i in 0..nx {
                self.uy[i] = -0.5 * (self.prev_p[i] + self.p[i]) / zb + 2.0 * ab / zb;
            }
        }
        if wt {
            for i in 0..nx {
                let idx = i + nx * ny;
                self.uy[idx] = 0.5 * (self.prev_p[i + nx * (ny - 1)] + self.p[i + nx * (ny - 1)])
                    / zt
                    - 2.0 * at / zt;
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
