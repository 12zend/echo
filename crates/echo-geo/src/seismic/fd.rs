//! Two-dimensional staggered-grid finite-difference solvers for SH and P-SV elastic waves.
//!
//! Both solvers use the velocity–stress formulation on a staggered grid (Virieux, 1986;
//! *Geophysics* 51, 889–901; source text not opened, `unverified`; the difference operators are
//! written out explicitly below) with second-order central differences in space and leapfrog in
//! time. Velocity is stored at integer times `n dt` and stress at half times `(n + 1/2) dt`:
//! after one [`step`](ShGrid::step),
//! `v^{n+1} = v^n + dt rho^-1 D sigma^{n+1/2}` and
//! `sigma^{n+3/2} = sigma^{n+1/2} + dt C D^T v^{n+1}`.
//!
//! Grid layout (indices `i` along x and `j` along z, z increasing downward):
//!
//! - SH: `v_y` at nodes `(i, j)`, `sigma_xy` at `(i + 1/2, j)`, `sigma_yz` at `(i, j + 1/2)`.
//! - P-SV: `sigma_xx, sigma_zz` at `(i, j)`, `v_x` at `(i + 1/2, j)`, `v_z` at `(i, j + 1/2)`,
//!   `sigma_xz` at `(i + 1/2, j + 1/2)`.
//!
//! Boundaries:
//!
//! - [`ShBoundary::Periodic`] and [`PsvBoundary::Periodic`] wrap both directions (used for
//!   exact plane-wave and energy tests).
//! - [`ShBoundary::Absorbing`] and [`PsvBoundary::FreeSurfaceAbsorbing`] add a quadratic sponge
//!   damping layer `exp(-strength * ((width - d) / width)^2)` per step near the outer edges
//!   (Cerjan et al., 1985, *Geophysics* 50, 705–708; source text not opened, `unverified`),
//!   with zero-valued ghost edges beyond the sponge.
//! - The P-SV free surface at `j = 0` imposes `sigma_zz = 0` and `sigma_xz = 0` using the
//!   stress-image conditions: `sigma_xx = C_f d v_x / dx` with
//!   `C_f = 4 mu (lambda + mu) / (lambda + 2 mu)` on the surface row and
//!   `d sigma_xz / dz = 2 sigma_xz / dz` at the surface in the `v_x` update.
//!
//! Terms: PH-13-005, PH-17-024

use echo_core::units::{Energy, Length, Pressure, Time, Velocity};

use crate::seismic::SeismicError;
use crate::seismic::elastic::ElasticMedium;

/// Boundary condition of the SH solver.
///
/// Terms: PH-13-005
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShBoundary {
    /// Periodic in both directions (no absorbing layer).
    Periodic,
    /// Quadratic sponge of `width` cells on all four sides, with relative strength per step
    /// `strength` (the exponent at the outermost cell is `strength`).
    Absorbing {
        /// Sponge width in cells.
        width: usize,
        /// Dimensionless damping strength per time step at the outer edge.
        strength: f64,
    },
}

/// Boundary condition of the P-SV solver.
///
/// Terms: PH-13-005, PH-17-024
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PsvBoundary {
    /// Periodic in both directions.
    Periodic,
    /// Stress-free surface at `z = 0` (`j = 0`) and a sponge on the left, right and bottom.
    FreeSurfaceAbsorbing {
        /// Sponge width in cells.
        width: usize,
        /// Dimensionless damping strength per time step at the outer edge.
        strength: f64,
    },
}

fn validate_boundary_sh(boundary: ShBoundary, nx: usize, nz: usize) -> Result<(), SeismicError> {
    if nx < 4 || nz < 4 {
        return Err(SeismicError("grid needs at least 4x4 nodes".into()));
    }
    if let ShBoundary::Absorbing { width, strength } = boundary {
        if width == 0 || width * 2 >= nx.min(nz) {
            return Err(SeismicError(
                "sponge width must be positive and less than half the grid".into(),
            ));
        }
        if !(strength.is_finite() && strength > 0.0) {
            return Err(SeismicError("sponge strength must be positive".into()));
        }
    }
    Ok(())
}

fn validate_boundary_psv(boundary: PsvBoundary, nx: usize, nz: usize) -> Result<(), SeismicError> {
    if nx < 4 || nz < 4 {
        return Err(SeismicError("grid needs at least 4x4 nodes".into()));
    }
    if let PsvBoundary::FreeSurfaceAbsorbing { width, strength } = boundary {
        if width == 0 || width * 2 >= nx || width >= nz {
            return Err(SeismicError(
                "sponge width must be positive, less than half of nx and less than nz".into(),
            ));
        }
        if !(strength.is_finite() && strength > 0.0) {
            return Err(SeismicError("sponge strength must be positive".into()));
        }
    }
    Ok(())
}

fn sponge_factors(nx: usize, nz: usize, width: usize, strength: f64, ignore_top: bool) -> Vec<f64> {
    let stride = nz + 2;
    let mut f = vec![1.0; (nx + 2) * (nz + 2)];
    for i in 0..nx {
        for j in 0..nz {
            let mut d = i.min(nx - 1 - i).min(nz - 1 - j);
            if !ignore_top {
                d = d.min(j);
            }
            if d < width {
                let r = (width - d) as f64 / width as f64;
                f[(i + 1) * stride + (j + 1)] = (-strength * r * r).exp();
            }
        }
    }
    f
}

/// Second-order staggered-grid SH (antiplane) solver.
///
/// Terms: PH-13-005
#[derive(Clone, Debug)]
pub struct ShGrid {
    nx: usize,
    nz: usize,
    dx: f64,
    dz: f64,
    dt: f64,
    mu: f64,
    rho: f64,
    periodic: bool,
    sponge: Vec<f64>,
    v: Vec<f64>,
    sxy: Vec<f64>,
    syz: Vec<f64>,
    steps: u64,
}

impl ShGrid {
    /// Creates an SH solver on `nx x nz` nodes with spacings `dx, dz` and time step `dt`.
    /// Checks the two-dimensional stability bound
    /// `dt <= 1 / (V_s sqrt(1/dx^2 + 1/dz^2))`.
    ///
    /// Terms: PH-13-005
    pub fn new(
        nx: usize,
        nz: usize,
        dx: Length,
        dz: Length,
        dt: Time,
        medium: &ElasticMedium,
        boundary: ShBoundary,
    ) -> Result<Self, SeismicError> {
        validate_boundary_sh(boundary, nx, nz)?;
        let (hx, hz, dtt) = (dx.value(), dz.value(), dt.value());
        if !(hx.is_finite() && hx > 0.0 && hz.is_finite() && hz > 0.0) {
            return Err(SeismicError("grid spacing must be positive".into()));
        }
        if !(dtt.is_finite() && dtt > 0.0) {
            return Err(SeismicError("time step must be positive".into()));
        }
        let cs = medium.vs().value();
        let limit = 1.0 / (cs * (1.0 / (hx * hx) + 1.0 / (hz * hz)).sqrt());
        if dtt > limit * (1.0 + 1e-12) {
            return Err(SeismicError(format!(
                "time step {dtt} s exceeds the SH stability limit {limit} s"
            )));
        }
        let (periodic, sponge) = match boundary {
            ShBoundary::Periodic => (true, vec![1.0; (nx + 2) * (nz + 2)]),
            ShBoundary::Absorbing { width, strength } => {
                (false, sponge_factors(nx, nz, width, strength, false))
            }
        };
        let len = (nx + 2) * (nz + 2);
        Ok(Self {
            nx,
            nz,
            dx: hx,
            dz: hz,
            dt: dtt,
            mu: medium.mu.value(),
            rho: medium.rho.value(),
            periodic,
            sponge,
            v: vec![0.0; len],
            sxy: vec![0.0; len],
            syz: vec![0.0; len],
            steps: 0,
        })
    }

    /// Grid size in x.
    /// Terms: PH-13-005, PH-17-024
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Grid size in z.
    /// Terms: PH-13-005, PH-17-024
    pub fn nz(&self) -> usize {
        self.nz
    }

    /// Grid spacing in x.
    /// Terms: PH-13-005, PH-17-024
    pub fn dx(&self) -> Length {
        Length::new(self.dx)
    }

    /// Grid spacing in z.
    /// Terms: PH-13-005, PH-17-024
    pub fn dz(&self) -> Length {
        Length::new(self.dz)
    }

    /// Time step.
    /// Terms: PH-13-005, PH-17-024
    pub fn dt(&self) -> Time {
        Time::new(self.dt)
    }

    /// Number of completed time steps.
    /// Terms: PH-13-005, PH-17-024
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Current time of the velocity field (`steps * dt`).
    /// Terms: PH-13-005, PH-17-024
    pub fn time(&self) -> Time {
        Time::new(self.steps as f64 * self.dt)
    }

    fn idx(&self, i: usize, j: usize) -> usize {
        (i + 1) * (self.nz + 2) + (j + 1)
    }

    fn wrap_i(&self, i: isize) -> usize {
        if self.periodic {
            (((i - 1).rem_euclid(self.nx as isize)) + 1) as usize
        } else {
            i.clamp(0, self.nx as isize + 1) as usize
        }
    }

    fn wrap_j(&self, j: isize) -> usize {
        if self.periodic {
            (((j - 1).rem_euclid(self.nz as isize)) + 1) as usize
        } else {
            j.clamp(0, self.nz as isize + 1) as usize
        }
    }

    /// Out-of-plane velocity `v_y` at node `(i, j)` (0-based).
    /// Terms: PH-13-005, PH-17-024
    pub fn velocity_y(&self, i: usize, j: usize) -> Velocity {
        Velocity::new(self.v[self.idx(i, j)])
    }

    /// Sets `v_y` at node `(i, j)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn set_velocity_y(&mut self, i: usize, j: usize, value: Velocity) {
        let k = self.idx(i, j);
        self.v[k] = value.value();
    }

    /// Adds to `v_y` at node `(i, j)` (for a source).
    /// Terms: PH-13-005, PH-17-024
    pub fn add_velocity_y(&mut self, i: usize, j: usize, value: Velocity) {
        let k = self.idx(i, j);
        self.v[k] += value.value();
    }

    /// Shear stress `sigma_xy` at `(i + 1/2, j)` (0-based `i, j`).
    /// Terms: PH-13-005, PH-17-024
    pub fn stress_xy(&self, i: usize, j: usize) -> Pressure {
        Pressure::new(self.sxy[self.idx(i, j)])
    }

    /// Sets `sigma_xy` at `(i + 1/2, j)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn set_stress_xy(&mut self, i: usize, j: usize, value: Pressure) {
        let k = self.idx(i, j);
        self.sxy[k] = value.value();
    }

    /// Shear stress `sigma_yz` at `(i, j + 1/2)` (0-based `i, j`).
    /// Terms: PH-13-005, PH-17-024
    pub fn stress_yz(&self, i: usize, j: usize) -> Pressure {
        Pressure::new(self.syz[self.idx(i, j)])
    }

    /// Sets `sigma_yz` at `(i, j + 1/2)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn set_stress_yz(&mut self, i: usize, j: usize, value: Pressure) {
        let k = self.idx(i, j);
        self.syz[k] = value.value();
    }

    /// Advances one time step: velocity to `(n+1) dt`, stress to `(n+3/2) dt`.
    ///
    /// Terms: PH-13-005
    pub fn step(&mut self) {
        let stride = self.nz + 2;
        let nx = self.nx;
        let nz = self.nz;
        let dt = self.dt;
        let inv_rho_dt = dt / self.rho;
        let inv_dx = 1.0 / self.dx;
        let inv_dz = 1.0 / self.dz;
        let mu_dt = dt * self.mu;

        // Velocity update using stress at (n + 1/2).
        for i in 1..=nx {
            let im = self.wrap_i(i as isize - 1);
            for j in 1..=nz {
                let jm = self.wrap_j(j as isize - 1);
                let k = i * stride + j;
                let dsxy = (self.sxy[k] - self.sxy[im * stride + j]) * inv_dx;
                let dsyz = (self.syz[k] - self.syz[i * stride + jm]) * inv_dz;
                self.v[k] += inv_rho_dt * (dsxy + dsyz);
            }
        }
        // Stress update using velocity at (n + 1).
        for i in 1..=nx {
            let ip = self.wrap_i(i as isize + 1);
            for j in 1..=nz {
                let jp = self.wrap_j(j as isize + 1);
                let k = i * stride + j;
                self.sxy[k] += mu_dt * (self.v[ip * stride + j] - self.v[k]) * inv_dx;
                self.syz[k] += mu_dt * (self.v[i * stride + jp] - self.v[k]) * inv_dz;
            }
        }
        if !self.periodic {
            for i in 1..=nx {
                for j in 1..=nz {
                    let k = i * stride + j;
                    let f = self.sponge[k];
                    if f != 1.0 {
                        self.v[k] *= f;
                        self.sxy[k] *= f;
                        self.syz[k] *= f;
                    }
                }
            }
        }
        self.steps += 1;
    }

    /// Total mechanical energy (kinetic + elastic) of the grid:
    /// `sum [ 1/2 rho v_y^2 + (sigma_xy^2 + sigma_yz^2)/(2 mu) ] dx dz`.
    ///
    /// Terms: PH-13-005
    pub fn energy(&self) -> Energy {
        let stride = self.nz + 2;
        let mut sum = 0.0;
        let rho = self.rho;
        let inv_2mu = 1.0 / (2.0 * self.mu);
        for i in 1..=self.nx {
            for j in 1..=self.nz {
                let k = i * stride + j;
                let v = self.v[k];
                sum += 0.5 * rho * v * v
                    + inv_2mu * (self.sxy[k] * self.sxy[k] + self.syz[k] * self.syz[k]);
            }
        }
        Energy::new(sum * self.dx * self.dz)
    }
}

/// Second-order staggered-grid P-SV solver.
///
/// Terms: PH-13-005, PH-17-024
#[derive(Clone, Debug)]
pub struct PsvGrid {
    nx: usize,
    nz: usize,
    dx: f64,
    dz: f64,
    dt: f64,
    lambda: f64,
    mu: f64,
    rho: f64,
    boundary: PsvBoundary,
    periodic: bool,
    sponge: Vec<f64>,
    vx: Vec<f64>,
    vz: Vec<f64>,
    sxx: Vec<f64>,
    szz: Vec<f64>,
    sxz: Vec<f64>,
    steps: u64,
}

impl PsvGrid {
    /// Creates a P-SV solver on `nx x nz` nodes. Checks the stability bound
    /// `dt <= 1 / (V_p sqrt(1/dx^2 + 1/dz^2))`.
    ///
    /// Terms: PH-13-005
    pub fn new(
        nx: usize,
        nz: usize,
        dx: Length,
        dz: Length,
        dt: Time,
        medium: &ElasticMedium,
        boundary: PsvBoundary,
    ) -> Result<Self, SeismicError> {
        validate_boundary_psv(boundary, nx, nz)?;
        let (hx, hz, dtt) = (dx.value(), dz.value(), dt.value());
        if !(hx.is_finite() && hx > 0.0 && hz.is_finite() && hz > 0.0) {
            return Err(SeismicError("grid spacing must be positive".into()));
        }
        if !(dtt.is_finite() && dtt > 0.0) {
            return Err(SeismicError("time step must be positive".into()));
        }
        let vp = medium.vp().value();
        let limit = 1.0 / (vp * (1.0 / (hx * hx) + 1.0 / (hz * hz)).sqrt());
        if dtt > limit * (1.0 + 1e-12) {
            return Err(SeismicError(format!(
                "time step {dtt} s exceeds the P-SV stability limit {limit} s"
            )));
        }
        let (periodic, sponge) = match boundary {
            PsvBoundary::Periodic => (true, vec![1.0; (nx + 2) * (nz + 2)]),
            PsvBoundary::FreeSurfaceAbsorbing { width, strength } => {
                (false, sponge_factors(nx, nz, width, strength, true))
            }
        };
        let len = (nx + 2) * (nz + 2);
        Ok(Self {
            nx,
            nz,
            dx: hx,
            dz: hz,
            dt: dtt,
            lambda: medium.lambda.value(),
            mu: medium.mu.value(),
            rho: medium.rho.value(),
            boundary,
            periodic,
            sponge,
            vx: vec![0.0; len],
            vz: vec![0.0; len],
            sxx: vec![0.0; len],
            szz: vec![0.0; len],
            sxz: vec![0.0; len],
            steps: 0,
        })
    }

    /// Grid size in x.
    /// Terms: PH-13-005, PH-17-024
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Grid size in z.
    /// Terms: PH-13-005, PH-17-024
    pub fn nz(&self) -> usize {
        self.nz
    }

    /// Grid spacing in x.
    /// Terms: PH-13-005, PH-17-024
    pub fn dx(&self) -> Length {
        Length::new(self.dx)
    }

    /// Grid spacing in z.
    /// Terms: PH-13-005, PH-17-024
    pub fn dz(&self) -> Length {
        Length::new(self.dz)
    }

    /// Time step.
    /// Terms: PH-13-005, PH-17-024
    pub fn dt(&self) -> Time {
        Time::new(self.dt)
    }

    /// Number of completed time steps.
    /// Terms: PH-13-005, PH-17-024
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// Current time of the velocity field (`steps * dt`).
    /// Terms: PH-13-005, PH-17-024
    pub fn time(&self) -> Time {
        Time::new(self.steps as f64 * self.dt)
    }

    /// Whether the top row is a stress-free surface.
    /// Terms: PH-13-005, PH-17-024
    pub fn has_free_surface(&self) -> bool {
        matches!(self.boundary, PsvBoundary::FreeSurfaceAbsorbing { .. })
    }

    fn idx(&self, i: usize, j: usize) -> usize {
        (i + 1) * (self.nz + 2) + (j + 1)
    }

    fn wrap_i(&self, i: isize) -> usize {
        if self.periodic {
            (((i - 1).rem_euclid(self.nx as isize)) + 1) as usize
        } else {
            i.clamp(0, self.nx as isize + 1) as usize
        }
    }

    fn wrap_j(&self, j: isize) -> usize {
        if self.periodic {
            (((j - 1).rem_euclid(self.nz as isize)) + 1) as usize
        } else {
            j.clamp(0, self.nz as isize + 1) as usize
        }
    }

    /// Horizontal velocity `v_x` at `(i + 1/2, j)` (0-based `i, j`).
    /// Terms: PH-13-005, PH-17-024
    pub fn velocity_x(&self, i: usize, j: usize) -> Velocity {
        Velocity::new(self.vx[self.idx(i, j)])
    }

    /// Sets `v_x` at `(i + 1/2, j)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn set_velocity_x(&mut self, i: usize, j: usize, value: Velocity) {
        let k = self.idx(i, j);
        self.vx[k] = value.value();
    }

    /// Adds to `v_x` at `(i + 1/2, j)` (for a source).
    /// Terms: PH-13-005, PH-17-024
    pub fn add_velocity_x(&mut self, i: usize, j: usize, value: Velocity) {
        let k = self.idx(i, j);
        self.vx[k] += value.value();
    }

    /// Vertical velocity `v_z` at `(i, j + 1/2)` (0-based `i, j`).
    /// Terms: PH-13-005, PH-17-024
    pub fn velocity_z(&self, i: usize, j: usize) -> Velocity {
        Velocity::new(self.vz[self.idx(i, j)])
    }

    /// Sets `v_z` at `(i, j + 1/2)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn set_velocity_z(&mut self, i: usize, j: usize, value: Velocity) {
        let k = self.idx(i, j);
        self.vz[k] = value.value();
    }

    /// Adds to `v_z` at `(i, j + 1/2)` (for a source).
    /// Terms: PH-13-005, PH-17-024
    pub fn add_velocity_z(&mut self, i: usize, j: usize, value: Velocity) {
        let k = self.idx(i, j);
        self.vz[k] += value.value();
    }

    /// Normal stress `sigma_xx` at node `(i, j)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn stress_xx(&self, i: usize, j: usize) -> Pressure {
        Pressure::new(self.sxx[self.idx(i, j)])
    }

    /// Sets `sigma_xx` at node `(i, j)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn set_stress_xx(&mut self, i: usize, j: usize, value: Pressure) {
        let k = self.idx(i, j);
        self.sxx[k] = value.value();
    }

    /// Normal stress `sigma_zz` at node `(i, j)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn stress_zz(&self, i: usize, j: usize) -> Pressure {
        Pressure::new(self.szz[self.idx(i, j)])
    }

    /// Sets `sigma_zz` at node `(i, j)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn set_stress_zz(&mut self, i: usize, j: usize, value: Pressure) {
        let k = self.idx(i, j);
        self.szz[k] = value.value();
    }

    /// Shear stress `sigma_xz` at `(i + 1/2, j + 1/2)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn stress_xz(&self, i: usize, j: usize) -> Pressure {
        Pressure::new(self.sxz[self.idx(i, j)])
    }

    /// Sets `sigma_xz` at `(i + 1/2, j + 1/2)`.
    /// Terms: PH-13-005, PH-17-024
    pub fn set_stress_xz(&mut self, i: usize, j: usize, value: Pressure) {
        let k = self.idx(i, j);
        self.sxz[k] = value.value();
    }

    /// Advances one time step.
    ///
    /// Terms: PH-13-005, PH-17-024
    pub fn step(&mut self) {
        let stride = self.nz + 2;
        let nx = self.nx;
        let nz = self.nz;
        let dt = self.dt;
        let inv_dx = 1.0 / self.dx;
        let inv_dz = 1.0 / self.dz;
        let inv_rho_dt = dt / self.rho;
        let l = self.lambda;
        let m = self.mu;
        let lp2m = l + 2.0 * m;
        let dt_l = dt * l;
        let dt_lp2m = dt * lp2m;
        let dt_m = dt * m;
        let free_surface = self.has_free_surface();
        let c_free = if free_surface {
            4.0 * m * (l + m) / (l + 2.0 * m)
        } else {
            0.0
        };

        // --- Velocity update with stress at (n + 1/2) ---
        for i in 1..=nx {
            let im = self.wrap_i(i as isize - 1);
            let ip = self.wrap_i(i as isize + 1);
            for j in 1..=nz {
                let jm = self.wrap_j(j as isize - 1);
                let k = i * stride + j;
                let dsxx = (self.sxx[ip * stride + j] - self.sxx[k]) * inv_dx;
                let dsxz_dz = if free_surface && j == 1 {
                    2.0 * self.sxz[k] * inv_dz
                } else {
                    (self.sxz[k] - self.sxz[i * stride + jm]) * inv_dz
                };
                self.vx[k] += inv_rho_dt * (dsxx + dsxz_dz);
                if self.periodic || j < nz {
                    let jp = self.wrap_j(j as isize + 1);
                    let dsxz_dx = (self.sxz[k] - self.sxz[im * stride + j]) * inv_dx;
                    let dszz = (self.szz[i * stride + jp] - self.szz[k]) * inv_dz;
                    self.vz[k] += inv_rho_dt * (dsxz_dx + dszz);
                }
            }
        }

        // --- Stress update with velocity at (n + 1) ---
        for i in 1..=nx {
            let im = self.wrap_i(i as isize - 1);
            let ip = self.wrap_i(i as isize + 1);
            for j in 1..=nz {
                let k = i * stride + j;
                let dvx_dx = (self.vx[k] - self.vx[im * stride + j]) * inv_dx;
                if free_surface && j == 1 {
                    self.sxx[k] += dt * c_free * dvx_dx;
                    self.szz[k] = 0.0;
                } else {
                    let jm = self.wrap_j(j as isize - 1);
                    let dvz_dz = (self.vz[k] - self.vz[i * stride + jm]) * inv_dz;
                    self.sxx[k] += dt_lp2m * dvx_dx + dt_l * dvz_dz;
                    self.szz[k] += dt_l * dvx_dx + dt_lp2m * dvz_dz;
                }
                // sigma_xz at (i+1/2, j+1/2): skip the edge below the last interior
                // row when the bottom is not periodic.
                if self.periodic || j < nz {
                    let jp = self.wrap_j(j as isize + 1);
                    let dvx_dz = (self.vx[i * stride + jp] - self.vx[k]) * inv_dz;
                    let dvz_dx = (self.vz[ip * stride + j] - self.vz[k]) * inv_dx;
                    self.sxz[k] += dt_m * (dvx_dz + dvz_dx);
                }
            }
        }

        if !self.periodic {
            for i in 1..=nx {
                for j in 1..=nz {
                    let k = i * stride + j;
                    let f = self.sponge[k];
                    if f != 1.0 {
                        self.vx[k] *= f;
                        self.vz[k] *= f;
                        self.sxx[k] *= f;
                        self.szz[k] *= f;
                        self.sxz[k] *= f;
                    }
                }
            }
            if free_surface {
                // Keep the surface normal traction exactly zero after damping.
                for i in 1..=nx {
                    self.szz[i * stride + 1] = 0.0;
                }
            }
        }
        self.steps += 1;
    }

    /// Total mechanical energy (kinetic + elastic) of the grid. For the periodic grid (the
    /// configuration used for the conservation test) every node and staggered stress point is
    /// counted once with area `dx dz`.
    ///
    /// Terms: PH-13-005
    pub fn energy(&self) -> Energy {
        let stride = self.nz + 2;
        let mut sum = 0.0;
        let rho = self.rho;
        let l = self.lambda;
        let m = self.mu;
        let det = (l + 2.0 * m) * (l + 2.0 * m) - l * l;
        for i in 1..=self.nx {
            for j in 1..=self.nz {
                let k = i * stride + j;
                let vx = self.vx[k];
                let vz = self.vz[k];
                sum += 0.5 * rho * (vx * vx + vz * vz);
                let sxx = self.sxx[k];
                let szz = self.szz[k];
                let sxy = self.sxz[k];
                let exx = ((l + 2.0 * m) * sxx - l * szz) / det;
                let ezz = ((l + 2.0 * m) * szz - l * sxx) / det;
                sum += 0.5 * (sxx * exx + szz * ezz) + sxy * sxy / (2.0 * m);
            }
        }
        Energy::new(sum * self.dx * self.dz)
    }
}
