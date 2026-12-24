//! Two-dimensional Yee FDTD for TM_z and TE_z fields, with a CPML-type absorbing layer
//! and a conduction loss term.
//!
//! Fields are staggered on the Yee grid:
//! - `p` (the primary field, `E_z` for TM and `H_z` for TE) sits at the cell `(i, j)`;
//! - `a` sits at `(i, j + 1/2)`, and `b` sits at `(i + 1/2, j)`.
//!
//! For TM_z the equations are `mu d(H_x)/dt = -d(E_z)/dy`, `mu d(H_y)/dt = d(E_z)/dx`,
//! `eps d(E_z)/dt = dH_y/dx - dH_x/dy`, so `a = H_x`, `b = H_y`, `p = E_z`. TE_z is the
//! same system with the roles of `eps` and `mu` exchanged and the signs of the transverse
//! equations flipped (`a = E_x`, `b = E_y`, `p = H_z`); see [`Grid::step`].
//!
//! The absorbing layer is the stretched-coordinate PML with `kappa = 1` and `alpha = 0`
//! in the convolution form of Roden and Gedney (2000, Microw. Opt. Technol. Lett. 27,
//! 334-339). The conductivity profile is `sigma(d) = sigma_max (d / L)^3` with
//! `sigma_max / eps_0 = (m + 1) c ln(1/R_0) / (2 L)`, `m = 3`, `L` the layer thickness and
//! `R_0` the target normal-incidence reflection amplitude. The same profile is used for the
//! magnetic-type field, which is matched because `sigma* / mu_0 = sigma / eps_0` in vacuum.
//!
//! Values in SI units are used internally. The time step is `dt = S dx / c` with the
//! Courant number `S`, the 2D stability limit being `S <= 1/sqrt(2)`.
//!
//! Terms: PH-07-023, PH-07-032, PH-07-033, PH-07-038, PH-07-067

use echo_core::units::{Energy, Frequency, Length, Time};

use super::WaveError;
use crate::plasma::constants::{EPSILON_0, MU_0, SPEED_OF_LIGHT};

/// Polarization of the 2D problem.
///
/// Terms: PH-07-023
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Polarization {
    /// TM_z: `E_z` (primary), `H_x` and `H_y` (transverse).
    Tm,
    /// TE_z: `H_z` (primary), `E_x` and `E_y` (transverse).
    Te,
}

/// Boundary treatment on one axis.
///
/// Terms: PH-07-067
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// Perfect electric conductor: the primary field is forced to zero on the outer walls.
    Pec,
    /// Periodic in this direction (only for the transverse axis of a 1D-like problem).
    Periodic,
    /// CPML-type absorbing layer of the given number of cells on each side.
    Pml(usize),
}

/// Configuration of a 2D grid.
///
/// Terms: PH-07-023
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GridConfig {
    /// Number of cells along x.
    pub nx: usize,
    /// Number of cells along y.
    pub ny: usize,
    /// Cell size, the same along x and y.
    pub dx: Length,
    /// Courant number `S = c dt / dx`, dimensionless. Must be positive and at most `1/sqrt(2)`.
    pub courant: f64,
    /// Polarization of the problem.
    pub polarization: Polarization,
    /// Boundary on the x edges (`Periodic` is not allowed).
    pub x_edge: Edge,
    /// Boundary on the y edges.
    pub y_edge: Edge,
    /// Target normal-incidence reflection amplitude `R_0` of the absorbing layers, dimensionless.
    pub pml_reflection: f64,
}

/// Per-cell material and loss values.
///
/// Terms: PH-07-033
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellMaterial {
    /// Relative permittivity.
    pub eps_r: f64,
    /// Relative permeability.
    pub mu_r: f64,
    /// Electric conductivity, S m^-1 (added to the primary equation of TM, as `sigma / eps`).
    pub sigma: f64,
}

impl Default for CellMaterial {
    fn default() -> Self {
        Self {
            eps_r: 1.0,
            mu_r: 1.0,
            sigma: 0.0,
        }
    }
}

/// A 2D FDTD grid.
///
/// Terms: PH-07-023, PH-07-032, PH-07-033, PH-07-038, PH-07-067
pub struct Grid {
    nx: usize,
    ny: usize,
    dx: f64,
    dt: f64,
    pol: Polarization,
    x_edge: Edge,
    y_edge: Edge,
    steps: usize,
    /// Primary field (`E_z` for TM, `H_z` for TE).
    p: Vec<f64>,
    /// Transverse field at `(i, j + 1/2)`.
    a: Vec<f64>,
    /// Transverse field at `(i + 1/2, j)`.
    b: Vec<f64>,
    /// Permittivity (TM) or permeability (TE) of each cell, absolute, F m^-1 or H m^-1.
    mat_p: Vec<f64>,
    /// The other constitutive value of each cell, absolute.
    mat_t: Vec<f64>,
    /// Conductivity of the primary equation, S m^-1.
    sigma_p: Vec<f64>,
    psi_ay: Vec<f64>,
    psi_bx: Vec<f64>,
    psi_px: Vec<f64>,
    psi_py: Vec<f64>,
    /// Primary field at the previous integer time, used by the conserved energy.
    p_prev: Vec<f64>,
    /// Drude plasma frequency squared per cell, s^-2 (zero when absent). TM only.
    drude_wp2: Vec<f64>,
    /// Drude collision rate per cell, s^-1.
    drude_gamma: Vec<f64>,
    /// Drude current `J^{n-1/2}` per cell, A m^-2.
    drude_j: Vec<f64>,
    /// Debye susceptibility amplitude `delta_eps` per cell (zero when absent). TM only.
    debye_de: Vec<f64>,
    /// Debye relaxation time per cell, s.
    debye_tau: Vec<f64>,
    /// Debye polarization `P^n` per cell, C m^-2.
    debye_p: Vec<f64>,
    /// Cells forced to a perfect conductor (the primary field is zero there). Staircase object.
    pec_cell: Vec<bool>,
    // Absorbing-layer coefficients: `(b, a)` pairs for each axis, at integer and half positions.
    x_b_e: Vec<f64>,
    x_a_e: Vec<f64>,
    x_b_h: Vec<f64>,
    x_a_h: Vec<f64>,
    y_b_e: Vec<f64>,
    y_a_e: Vec<f64>,
    y_b_h: Vec<f64>,
    y_a_h: Vec<f64>,
}

/// Exponent of the cubic CPML profile.
const PML_ORDER: f64 = 3.0;

impl Grid {
    /// Creates a grid with vacuum everywhere.
    ///
    /// # Errors
    /// Returns [`WaveError::InvalidConfig`] when the sizes are zero, the Courant number is
    /// outside `(0, 1/sqrt(2)]`, the reflection target is outside `(0, 1)`, a layer does not
    /// fit in the grid, or `Periodic` is requested on the x axis.
    ///
    /// Terms: PH-07-023
    pub fn new(config: GridConfig) -> Result<Self, WaveError> {
        let dx = config.dx.value();
        if config.nx < 3 || config.ny < 3 {
            return Err(WaveError::InvalidConfig(
                "grid needs at least 3 cells per axis",
            ));
        }
        if !(dx > 0.0 && dx.is_finite()) {
            return Err(WaveError::InvalidConfig("cell size must be positive"));
        }
        if !(config.courant > 0.0 && config.courant <= std::f64::consts::FRAC_1_SQRT_2) {
            return Err(WaveError::InvalidConfig(
                "Courant number must be in (0, 1/sqrt(2)] for the 2D Yee scheme",
            ));
        }
        if !(config.pml_reflection > 0.0 && config.pml_reflection < 1.0) {
            return Err(WaveError::InvalidConfig("pml_reflection must be in (0, 1)"));
        }
        if config.x_edge == Edge::Periodic {
            return Err(WaveError::InvalidConfig(
                "periodic edges are only allowed on y",
            ));
        }
        for (edge, n) in [(config.x_edge, config.nx), (config.y_edge, config.ny)] {
            if let Edge::Pml(t) = edge {
                if t == 0 || 2 * t + 2 > n {
                    return Err(WaveError::InvalidConfig("absorbing layer does not fit"));
                }
            }
        }
        let c = SPEED_OF_LIGHT;
        let dt = config.courant * dx / c;
        let n = config.nx * config.ny;
        let mut grid = Self {
            nx: config.nx,
            ny: config.ny,
            dx,
            dt,
            pol: config.polarization,
            x_edge: config.x_edge,
            y_edge: config.y_edge,
            steps: 0,
            p: vec![0.0; n],
            a: vec![0.0; n],
            b: vec![0.0; n],
            mat_p: vec![EPSILON_0; n],
            mat_t: vec![MU_0; n],
            sigma_p: vec![0.0; n],
            psi_ay: vec![0.0; n],
            psi_bx: vec![0.0; n],
            psi_px: vec![0.0; n],
            psi_py: vec![0.0; n],
            p_prev: vec![0.0; n],
            drude_wp2: vec![0.0; n],
            drude_gamma: vec![0.0; n],
            drude_j: vec![0.0; n],
            debye_de: vec![0.0; n],
            debye_tau: vec![0.0; n],
            debye_p: vec![0.0; n],
            pec_cell: vec![false; n],
            x_b_e: vec![1.0; config.nx],
            x_a_e: vec![0.0; config.nx],
            x_b_h: vec![1.0; config.nx],
            x_a_h: vec![0.0; config.nx],
            y_b_e: vec![1.0; config.ny],
            y_a_e: vec![0.0; config.ny],
            y_b_h: vec![1.0; config.ny],
            y_a_h: vec![0.0; config.ny],
        };
        if grid.pol == Polarization::Te {
            // The primary equation of TE carries mu, the transverse one carries eps.
            grid.mat_p = vec![MU_0; n];
            grid.mat_t = vec![EPSILON_0; n];
        }
        let rate_x = pml_rate_max(config.x_edge, dx, config.pml_reflection);
        let rate_y = pml_rate_max(config.y_edge, dx, config.pml_reflection);
        let (xb_e, xa_e, xb_h, xa_h) = profile(config.nx, config.x_edge, dx, rate_x, dt);
        let (yb_e, ya_e, yb_h, ya_h) = profile(config.ny, config.y_edge, dx, rate_y, dt);
        grid.x_b_e = xb_e;
        grid.x_a_e = xa_e;
        grid.x_b_h = xb_h;
        grid.x_a_h = xa_h;
        grid.y_b_e = yb_e;
        grid.y_a_e = ya_e;
        grid.y_b_h = yb_h;
        grid.y_a_h = ya_h;
        Ok(grid)
    }

    /// Number of cells along x.
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of cells along y.
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Time step `dt`.
    pub fn time_step(&self) -> Time {
        Time::new(self.dt)
    }

    /// Simulated time after the completed steps.
    pub fn time(&self) -> Time {
        Time::new(self.steps as f64 * self.dt)
    }

    /// Number of completed steps.
    pub fn steps(&self) -> usize {
        self.steps
    }

    /// Cell size.
    pub fn cell_size(&self) -> Length {
        Length::new(self.dx)
    }

    /// Sets the material of one cell from relative values.
    ///
    /// Terms: PH-07-032, PH-07-033, PH-07-038
    pub fn set_cell(&mut self, i: usize, j: usize, m: CellMaterial) {
        let k = self.idx(i, j);
        let eps = EPSILON_0 * m.eps_r;
        let mu = MU_0 * m.mu_r;
        match self.pol {
            Polarization::Tm => {
                self.mat_p[k] = eps;
                self.mat_t[k] = mu;
            }
            Polarization::Te => {
                self.mat_p[k] = mu;
                self.mat_t[k] = eps;
            }
        }
        self.sigma_p[k] = m.sigma;
    }

    /// Sets the material of all cells with `i` in `i_range`, for every `j`.
    /// Makes the cells with `i` in `i_range` a Drude medium: `eps(w) = eps_inf (1 - wp^2 /
    /// (w (w + i gamma)))`. `plasma` is the plasma angular frequency `wp` and `collision` the
    /// rate `gamma`, both in rad s^-1 and carried as [`Frequency`] values (as in
    /// `plasma::waves`). The Drude current is advanced by the auxiliary equation
    /// `dJ/dt + gamma J = eps0 wp^2 E` (Taflove and Hagness, 3rd ed., section 9.4; to be confirmed).
    ///
    /// # Errors
    /// Returns [`WaveError::InvalidConfig`] for TE grids (dispersion is implemented for TM only),
    /// negative parameters, or a range outside the grid.
    ///
    /// Terms: PH-07-065, PH-07-023
    pub fn set_drude(
        &mut self,
        i_range: std::ops::Range<usize>,
        plasma: Frequency,
        collision: Frequency,
    ) -> Result<(), WaveError> {
        self.check_dispersion(&i_range)?;
        if plasma.value() < 0.0 || collision.value() < 0.0 {
            return Err(WaveError::InvalidConfig(
                "plasma and collision rates must be non-negative",
            ));
        }
        for i in i_range {
            for j in 0..self.ny {
                let k = self.idx(i, j);
                self.drude_wp2[k] = plasma.value() * plasma.value();
                self.drude_gamma[k] = collision.value();
            }
        }
        Ok(())
    }

    /// Makes the cells with `i` in `i_range` a Debye medium:
    /// `eps(w) = eps_inf + delta_eps / (1 + i w tau)`, with the polarization advanced by
    /// `tau dP/dt + P = eps0 delta_eps E` (Debye, *Polar Molecules*, 1929; to be confirmed).
    ///
    /// # Errors
    /// Returns [`WaveError::InvalidConfig`] for TE grids, a non-positive `tau`, a negative
    /// `delta_eps`, or a range outside the grid.
    ///
    /// Terms: PH-07-065, PH-07-023
    pub fn set_debye(
        &mut self,
        i_range: std::ops::Range<usize>,
        delta_eps: f64,
        tau: Time,
    ) -> Result<(), WaveError> {
        self.check_dispersion(&i_range)?;
        if tau.value() <= 0.0 || delta_eps < 0.0 {
            return Err(WaveError::InvalidConfig(
                "tau must be positive and delta_eps non-negative",
            ));
        }
        for i in i_range {
            for j in 0..self.ny {
                let k = self.idx(i, j);
                self.debye_de[k] = delta_eps;
                self.debye_tau[k] = tau.value();
            }
        }
        Ok(())
    }

    fn check_dispersion(&self, i_range: &std::ops::Range<usize>) -> Result<(), WaveError> {
        if self.pol != Polarization::Tm {
            return Err(WaveError::InvalidConfig(
                "dispersive media are implemented for TM only",
            ));
        }
        if i_range.end > self.nx || i_range.start >= i_range.end {
            return Err(WaveError::InvalidConfig("cell range outside the grid"));
        }
        Ok(())
    }

    /// Replaces the material of the cells with `i` in `i_range` by `m` (see [`Grid::set_cell`]).
    pub fn set_columns(&mut self, i_range: std::ops::Range<usize>, m: CellMaterial) {
        for i in i_range {
            for j in 0..self.ny {
                self.set_cell(i, j, m);
            }
        }
    }

    /// Adds a value to the primary field at cell `(i, j)`, as a soft source.
    /// The value is in SI units: V m^-1 for TM (`E_z`), A m^-1 for TE (`H_z`).
    pub fn inject(&mut self, i: usize, j: usize, value: f64) {
        let k = self.idx(i, j);
        self.p[k] += value;
    }

    /// Reads the primary field at cell `(i, j)`, in SI units (V m^-1 for TM, A m^-1 for TE).
    pub fn primary(&self, i: usize, j: usize) -> f64 {
        self.p[self.idx(i, j)]
    }

    /// Reads the transverse field `a` at `(i, j + 1/2)`, in SI units.
    pub fn transverse_a(&self, i: usize, j: usize) -> f64 {
        self.a[self.idx(i, j)]
    }

    /// Reads the transverse field `b` at `(i + 1/2, j)`, in SI units.
    pub fn transverse_b(&self, i: usize, j: usize) -> f64 {
        self.b[self.idx(i, j)]
    }

    /// Electromagnetic energy of the grid, J per metre of the third axis.
    ///
    /// The leapfrog scheme conserves `sum (mat_p p^{n+1} p^n + mat_t B^{n+1/2} B^{n+1/2})`
    /// exactly in a lossless region (checked to 1e-15 in one dimension). The product form is
    /// used for the primary field and the square for the transverse field, both averaged to
    /// the same location as the update that produced them. Before the first step the value
    /// is `sum mat_p p^2`.
    ///
    /// Terms: PH-07-023
    pub fn energy(&self) -> Energy {
        let mut w = 0.0;
        let nx = self.nx;
        for j in 0..self.ny {
            for i in 0..nx {
                let k = i + nx * j;
                let ea = self.mat_t_at_a(i, j) * self.a[k] * self.a[k];
                let eb = self.mat_t_at_b(i, j) * self.b[k] * self.b[k];
                let ep = if self.steps == 0 {
                    self.mat_p[k] * self.p[k] * self.p[k]
                } else {
                    self.mat_p[k] * self.p[k] * self.p_prev[k]
                };
                w += ep + ea + eb;
            }
        }
        Energy::new(0.5 * w * self.dx * self.dx)
    }

    /// Joule loss per unit time, W per metre of the third axis, `sum sigma p^2 dx^2`.
    /// Used with [`Grid::energy`] to check the energy balance of a lossy run.
    ///
    /// Terms: PH-07-038
    pub fn loss_power(&self) -> f64 {
        let mut w = 0.0;
        for k in 0..self.p.len() {
            w += self.sigma_p[k] * self.p[k] * self.p[k];
        }
        w * self.dx * self.dx
    }

    /// Advances the fields by one time step.
    ///
    /// The transverse fields are advanced first, using the primary field at the current
    /// step, then the primary field is advanced. The loss term is integrated with the
    /// Crank–Nicolson form, `p' = (p (1 - g dt/2) + dt K curl) / (1 + g dt/2)`.
    ///
    /// Terms: PH-07-023, PH-07-032
    pub fn step(&mut self) {
        let s = match self.pol {
            Polarization::Tm => -1.0,
            Polarization::Te => 1.0,
        };
        let (nx, ny, dx, dt) = (self.nx, self.ny, self.dx, self.dt);
        for j in 0..ny {
            for i in 0..nx {
                let k = i + nx * j;
                // a at (i, j + 1/2): d p / d y at that position, forward difference.
                let raw = (self.p_at(i as isize, j as isize + 1) - self.p[k]) / dx;
                let psi = self.y_b_h[j] * self.psi_ay[k] + self.y_a_h[j] * raw;
                self.psi_ay[k] = psi;
                let coef_a = dt * s / self.mat_t_at_a(i, j);
                self.a[k] += coef_a * (raw + psi);
                // b at (i + 1/2, j): d p / d x at that position, forward difference.
                let raw = (self.p_at(i as isize + 1, j as isize) - self.p[k]) / dx;
                let psi = self.x_b_h[i] * self.psi_bx[k] + self.x_a_h[i] * raw;
                self.psi_bx[k] = psi;
                let coef_b = -dt * s / self.mat_t_at_b(i, j);
                self.b[k] += coef_b * (raw + psi);
            }
        }
        for j in 0..ny {
            for i in 0..nx {
                let k = i + nx * j;
                // Curl terms at the integer position (i, j): backward differences.
                let raw_x = (self.b[k] - self.b_at(i as isize - 1, j as isize)) / dx;
                let psi_x = self.x_b_e[i] * self.psi_px[k] + self.x_a_e[i] * raw_x;
                self.psi_px[k] = psi_x;
                let raw_y = (self.a[k] - self.a_at(i as isize, j as isize - 1)) / dx;
                let psi_y = self.y_b_e[j] * self.psi_py[k] + self.y_a_e[j] * raw_y;
                self.psi_py[k] = psi_y;
                let curl = (raw_x + psi_x) - (raw_y + psi_y);
                let kp = -s / self.mat_p[k];
                let g = self.sigma_p[k] / self.mat_p[k];
                let half = 0.5 * g * dt;
                let old = self.p[k];
                self.p_prev[k] = old;
                if self.drude_wp2[k] != 0.0 || self.debye_de[k] != 0.0 {
                    // Dispersive cell: E^{n+1} = E^n + dt (curl - J^{n+1/2}) / (eps0 eps_inf),
                    // with the polarization current from the auxiliary equations of Drude and Debye.
                    let mut j_now = 0.0;
                    if self.drude_wp2[k] != 0.0 {
                        let gh = 0.5 * self.drude_gamma[k] * dt;
                        let kappa = (1.0 - gh) / (1.0 + gh);
                        let beta = EPSILON_0 * self.drude_wp2[k] * dt / (1.0 + gh);
                        let jn = kappa * self.drude_j[k] + beta * old;
                        self.drude_j[k] = jn;
                        j_now += jn;
                    }
                    if self.debye_de[k] != 0.0 {
                        let a = (-dt / self.debye_tau[k]).exp();
                        let pn =
                            a * self.debye_p[k] + (1.0 - a) * EPSILON_0 * self.debye_de[k] * old;
                        j_now += (pn - self.debye_p[k]) / dt;
                        self.debye_p[k] = pn;
                    }
                    // kp * curl is the curl term of the non-dispersive update.
                    self.p[k] = old + dt * (kp * curl - j_now / self.mat_p[k]);
                } else {
                    self.p[k] = (old * (1.0 - half) + dt * kp * curl) / (1.0 + half);
                }
            }
        }
        self.enforce_walls();
        self.steps += 1;
    }

    /// Advances `n` steps.
    pub fn run(&mut self, n: usize) {
        for _ in 0..n {
            self.step();
        }
    }

    fn idx(&self, i: usize, j: usize) -> usize {
        assert!(i < self.nx && j < self.ny, "cell index out of range");
        i + self.nx * j
    }

    /// Primary field with the edge rule: periodic wraps in y, otherwise zero outside.
    fn p_at(&self, i: isize, j: isize) -> f64 {
        match self.wrap(i, j) {
            Some(k) => self.p[k],
            None => 0.0,
        }
    }

    fn a_at(&self, i: isize, j: isize) -> f64 {
        match self.wrap(i, j) {
            Some(k) => self.a[k],
            None => 0.0,
        }
    }

    fn b_at(&self, i: isize, j: isize) -> f64 {
        match self.wrap(i, j) {
            Some(k) => self.b[k],
            None => 0.0,
        }
    }

    fn wrap(&self, i: isize, j: isize) -> Option<usize> {
        if i < 0 || i >= self.nx as isize {
            return None;
        }
        let j = if self.y_edge == Edge::Periodic {
            j.rem_euclid(self.ny as isize)
        } else if j < 0 || j >= self.ny as isize {
            return None;
        } else {
            j
        };
        Some(i as usize + self.nx * j as usize)
    }

    /// Transverse constitutive value at `(i, j + 1/2)`, the average of the two adjacent cells.
    fn mat_t_at_a(&self, i: usize, j: usize) -> f64 {
        let k0 = i + self.nx * j;
        let jp = if j + 1 < self.ny {
            j + 1
        } else if self.y_edge == Edge::Periodic {
            0
        } else {
            j
        };
        let k1 = i + self.nx * jp;
        0.5 * (self.mat_t[k0] + self.mat_t[k1])
    }

    /// Transverse constitutive value at `(i + 1/2, j)`, the average of the two adjacent cells.
    fn mat_t_at_b(&self, i: usize, j: usize) -> f64 {
        let k0 = i + self.nx * j;
        let ip = if i + 1 < self.nx { i + 1 } else { i };
        let k1 = ip + self.nx * j;
        0.5 * (self.mat_t[k0] + self.mat_t[k1])
    }

    /// Makes the cell `(i, j)` a perfect conductor (the primary field is held at zero there).
    /// Staircase approximation of a curved boundary: first order in the cell size.
    ///
    /// Terms: PH-07-031
    pub fn set_pec_cell(&mut self, i: usize, j: usize) {
        let k = self.idx(i, j);
        self.pec_cell[k] = true;
    }

    fn enforce_walls(&mut self) {
        for k in 0..self.p.len() {
            if self.pec_cell[k] {
                self.p[k] = 0.0;
            }
        }
        if self.y_edge == Edge::Pec {
            for i in 0..self.nx {
                self.p[i] = 0.0;
                let k = i + self.nx * (self.ny - 1);
                self.p[k] = 0.0;
            }
        }
        if self.x_edge == Edge::Pec {
            for j in 0..self.ny {
                self.p[self.nx * j] = 0.0;
                self.p[self.nx - 1 + self.nx * j] = 0.0;
            }
        }
    }
}

/// Maximum PML conductivity over `eps_0`, s^-1. Zero when the axis has no absorbing layer.
fn pml_rate_max(edge: Edge, dx: f64, r0: f64) -> f64 {
    match edge {
        Edge::Pml(t) => {
            let layer = t as f64 * dx;
            (PML_ORDER + 1.0) * SPEED_OF_LIGHT * (1.0 / r0).ln() / (2.0 * layer)
        }
        _ => 0.0,
    }
}

/// CPML coefficients `(b, a)` for the integer and the half positions of one axis.
/// `b = exp(-rate dt)` and `a = b - 1` (kappa = 1, alpha = 0).
fn profile(
    n: usize,
    edge: Edge,
    dx: f64,
    rate_max: f64,
    dt: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut b_e = vec![1.0; n];
    let mut a_e = vec![0.0; n];
    let mut b_h = vec![1.0; n];
    let mut a_h = vec![0.0; n];
    if let Edge::Pml(t) = edge {
        let len = n as f64 * dx;
        let layer = t as f64 * dx;
        for k in 0..n {
            for (half, b, a) in [(false, &mut b_e, &mut a_e), (true, &mut b_h, &mut a_h)] {
                let x = if half {
                    (k as f64 + 0.5) * dx
                } else {
                    k as f64 * dx
                };
                let d = if x < layer {
                    layer - x
                } else if x > len - layer {
                    x - (len - layer)
                } else {
                    0.0
                };
                let rate = rate_max * (d / layer).powf(PML_ORDER);
                let bb = (-rate * dt).exp();
                b[k] = bb;
                a[k] = bb - 1.0;
            }
        }
    }
    (b_e, a_e, b_h, a_h)
}

/// Time-domain Gaussian pulse with peak amplitude `amplitude` at `t0`, width `tau` (the
/// standard deviation of the envelope). Returns the value in the same units as the amplitude.
///
/// Terms: PH-07-023
pub fn gaussian_pulse(t: Time, t0: Time, tau: Time, amplitude: f64) -> f64 {
    let u = (t.value() - t0.value()) / tau.value();
    amplitude * (-0.5 * u * u).exp()
}
