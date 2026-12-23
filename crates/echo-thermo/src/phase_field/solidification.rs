//! Two-dimensional phase-field model of solidification of a pure melt (Karma & Rappel form).
//!
//! Fields on a periodic `nx × ny` grid:
//! - `φ` phase field, `φ = +1` solid, `φ = −1` liquid,
//! - `u = (T − T_M) c / L` dimensionless temperature (latent heat enters through `∂φ/∂t`).
//!
//! Equations (Karma & Rappel 1996, Phys. Rev. E 53, R3017; Karma & Rappel 1998,
//! Phys. Rev. E 57, 4323, Eqs. 6–7 in the 3D paper's notation):
//!
//! `τ ∂φ/∂t = ∇·F(φ) + φ − φ³ − λ u (1 − φ²)²`
//! `∂u/∂t = D ∇²u + (1/2) ∂φ/∂t`
//!
//! with the anisotropic gradient flux obtained from the free-energy density
//! `(1/2) W(θ)² |∇φ|²`, `W(θ) = W₀ a(θ)`, `a(θ) = 1 + ε cos 4θ`, `θ = atan2(∂_yφ, ∂_xφ)`:
//!
//! `F_x = W₀² (a² ∂_xφ − a a′ ∂_yφ)`,  `F_y = W₀² (a² ∂_yφ + a a′ ∂_xφ)`,  `a′ = da/dθ`.
//!
//! For `ε = 0` this reduces to `F = W₀² ∇φ`.
//!
//! Thin-interface relations (Karma & Rappel 1996, 1998; the same analysis is used in
//! Vetsigian & Goldenfeld 2003, Eq. 10 and Eq. 15). With `a₁ = 5√2/8` (exact; derived from the
//! tanh profile in `solvability` below) and `a₂ ≈ 0.6267` (the numerical constant of KR; not
//! reproduced in this module):
//!
//! `d₀ = a₁ W₀ / λ`,  `τ = a₂ λ W₀² / D` (kinetic-free choice; **a₂ unverified** here),
//!
//! and the solvability relation for a front with normal velocity `V_n` and curvature `κ`:
//! `u_i = −d₀ κ − β V_n`, `β = a₁ τ / (λ W₀)`.
//!
//! Limits: no anisotropic grid correction (Karma & Rappel 1998 Sec. III, not implemented),
//! explicit time stepping, fixed square cells, periodic boundaries, and constant `τ`.
//!
//! Terms: PH-06-026, PH-06-048

use typenum::consts::{N1, P1, P2, Z0};

use echo_core::units::{Dim, Dimensionless, Length, Quantity, Time};

/// Thermal diffusivity, m² s⁻¹ (L² T⁻¹).
///
/// Terms: PH-06-048
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Kinetic coefficient `β` with `u_i = −β V_n`, s m⁻¹ (T L⁻¹).
///
/// Terms: PH-06-026
pub type KineticCoefficient<T = f64> = Quantity<Dim<N1, Z0, P1, Z0, Z0, Z0, Z0>, T>;

/// `a₁ = 5√2/8`: solvability constant from the tanh profile, `a₁ = (15/16)(2√2/3)`.
pub const A1: f64 = 5.0 * std::f64::consts::SQRT_2 / 8.0;

/// Parameters of the pure-melt phase-field model.
///
/// Terms: PH-06-026, PH-06-048
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PureMeltParams {
    /// Cell size (square cells).
    pub dx: Length,
    /// Time step.
    pub dt: Time,
    /// Interface width parameter `W₀`.
    pub w0: Length,
    /// Phase-field relaxation time `τ`.
    pub tau: Time,
    /// Thermal diffusivity `D`.
    pub diffusivity: Diffusivity,
    /// Coupling `λ` (dimensionless).
    pub lambda: Dimensionless,
    /// Four-fold anisotropy strength `ε` (dimensionless). Zero gives an isotropic interface.
    pub anisotropy: Dimensionless,
}

/// Errors from the pure-melt model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PureMeltError {
    /// Field length does not match `nx · ny`, or the grid is empty.
    BadShape,
    /// A parameter is not positive (or `|ε| ≥ 1`).
    BadParameter,
    /// `dt` violates the explicit stability bound.
    UnstableTimeStep,
}

/// Explicit time-stepper for the pure-melt phase-field equations.
///
/// Terms: PH-06-026, PH-06-048
#[derive(Debug, Clone)]
pub struct PureMeltSim {
    nx: usize,
    ny: usize,
    p: PureMeltParams,
    phi: Vec<f64>,
    u: Vec<f64>,
    time: f64,
}

impl PureMeltSim {
    /// Stable time step bound: the minimum of the phase-field and the thermal limits,
    /// scaled by `1/4` for safety.
    ///
    /// Terms: PH-06-026
    pub fn stable_time_step(p: &PureMeltParams) -> f64 {
        let dx = p.dx.value();
        let w = p.w0.value();
        let tau = p.tau.value();
        let amp = (1.0 + p.anisotropy.value().abs()).powi(2);
        let phase_limit = tau * dx * dx / (4.0 * w * w * amp);
        let thermal_limit = if p.diffusivity.value() > 0.0 {
            dx * dx / (4.0 * p.diffusivity.value())
        } else {
            f64::INFINITY
        };
        0.25 * phase_limit.min(thermal_limit)
    }

    /// Creates a simulation with given initial fields (row-major, index `i * ny + j`).
    ///
    /// Terms: PH-06-026, PH-06-048
    pub fn new(
        nx: usize,
        ny: usize,
        p: PureMeltParams,
        phi: Vec<f64>,
        u: Vec<f64>,
    ) -> Result<Self, PureMeltError> {
        if nx < 3 || ny < 3 || phi.len() != nx * ny || u.len() != nx * ny {
            return Err(PureMeltError::BadShape);
        }
        if p.dx.value() <= 0.0
            || p.w0.value() <= 0.0
            || p.tau.value() <= 0.0
            || p.lambda.value() <= 0.0
            || p.diffusivity.value() < 0.0
            || p.anisotropy.value().abs() >= 1.0
        {
            return Err(PureMeltError::BadParameter);
        }
        if p.dt.value() <= 0.0 || p.dt.value() > Self::stable_time_step(&p) {
            return Err(PureMeltError::UnstableTimeStep);
        }
        Ok(Self {
            nx,
            ny,
            p,
            phi,
            u,
            time: 0.0,
        })
    }

    /// Phase field, row-major.
    ///
    /// Terms: PH-06-026
    pub fn phi(&self) -> &[f64] {
        &self.phi
    }

    /// Dimensionless temperature field, row-major.
    ///
    /// Terms: PH-06-048
    pub fn u(&self) -> &[f64] {
        &self.u
    }

    /// Elapsed time.
    ///
    /// Terms: PH-06-026
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// Grid dimensions `(nx, ny)`.
    pub fn shape(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// Time step used by [`PureMeltSim::step`].
    ///
    /// Terms: PH-06-026
    pub fn time_step(&self) -> Time {
        self.p.dt
    }

    /// Area of the solid, `Σ (1 + φ)/2 · Δx²`.
    ///
    /// Terms: PH-06-026
    pub fn solid_area(&self) -> f64 {
        let dx = self.p.dx.value();
        0.5 * self.phi.iter().map(|&f| 1.0 + f).sum::<f64>() * dx * dx
    }

    /// Index helper with periodic wrap.
    fn idx(&self, i: isize, j: isize) -> usize {
        let i = i.rem_euclid(self.nx as isize) as usize;
        let j = j.rem_euclid(self.ny as isize) as usize;
        i * self.ny + j
    }

    /// Anisotropy factors `(a, a′)` at a gradient direction `(gx, gy)`.
    fn anisotropy_factors(&self, gx: f64, gy: f64) -> (f64, f64) {
        let eps = self.p.anisotropy.value();
        if eps == 0.0 || (gx == 0.0 && gy == 0.0) {
            return (1.0, 0.0);
        }
        let theta = gy.atan2(gx);
        (
            1.0 + eps * (4.0 * theta).cos(),
            -4.0 * eps * (4.0 * theta).sin(),
        )
    }

    /// Anisotropic flux at a face whose gradient is `(gx, gy)`.
    fn flux(&self, gx: f64, gy: f64) -> (f64, f64) {
        let w0sq = self.p.w0.value() * self.p.w0.value();
        let (a, ap) = self.anisotropy_factors(gx, gy);
        (
            w0sq * (a * a * gx - a * ap * gy),
            w0sq * (a * a * gy + a * ap * gx),
        )
    }

    /// Advances the fields by one explicit step.
    ///
    /// Terms: PH-06-026, PH-06-048
    pub fn step(&mut self) {
        let dx = self.p.dx.value();
        let dt = self.p.dt.value();
        let tau = self.p.tau.value();
        let lambda = self.p.lambda.value();
        let d = self.p.diffusivity.value();
        let (nxi, nyi) = (self.nx as isize, self.ny as isize);

        // Face fluxes. Fx(i,j) sits between (i,j) and (i+1,j); Fy(i,j) between (i,j) and (i,j+1).
        let n = self.nx * self.ny;
        let mut fx = vec![(0.0, 0.0); n];
        let mut fy = vec![(0.0, 0.0); n];
        for i in 0..nxi {
            for j in 0..nyi {
                let p = |di: isize, dj: isize| self.phi[self.idx(i + di, j + dj)];
                // x-face: normal gradient is exact, tangential gradient is the 4-point average.
                let gx = (p(1, 0) - p(0, 0)) / dx;
                let gy = (p(1, 1) + p(0, 1) - p(1, -1) - p(0, -1)) / (4.0 * dx);
                let k = self.idx(i, j);
                fx[k] = self.flux(gx, gy);
                // y-face.
                let gy2 = (p(0, 1) - p(0, 0)) / dx;
                let gx2 = (p(1, 1) + p(1, 0) - p(-1, 1) - p(-1, 0)) / (4.0 * dx);
                fy[k] = self.flux(gx2, gy2);
            }
        }

        let mut phi_new = vec![0.0; n];
        for i in 0..nxi {
            for j in 0..nyi {
                let k = self.idx(i, j);
                let div_x = (fx[k].0 - fx[self.idx(i - 1, j)].0) / dx;
                let div_y = (fy[k].1 - fy[self.idx(i, j - 1)].1) / dx;
                let f = self.phi[k];
                let rhs =
                    div_x + div_y + f - f * f * f - lambda * self.u[k] * (1.0 - f * f).powi(2);
                phi_new[k] = f + dt * rhs / tau;
            }
        }

        let mut u_new = vec![0.0; n];
        let inv = 1.0 / (dx * dx);
        for i in 0..nxi {
            for j in 0..nyi {
                let k = self.idx(i, j);
                let lap = (self.u[self.idx(i + 1, j)]
                    + self.u[self.idx(i - 1, j)]
                    + self.u[self.idx(i, j + 1)]
                    + self.u[self.idx(i, j - 1)]
                    - 4.0 * self.u[k])
                    * inv;
                // Latent heat: (1/2) ∂φ/∂t with the forward difference of this step.
                u_new[k] = self.u[k] + dt * d * lap + 0.5 * (phi_new[k] - self.phi[k]);
            }
        }

        self.phi = phi_new;
        self.u = u_new;
        self.time += dt;
    }
}

/// Interface-temperature relation of the thin-interface limit, `u_i = −d₀ κ − β V_n`.
///
/// Returns `(d₀, β)` for the given parameters. `β` depends on `τ` and `W₀`, and `d₀` on
/// `W₀` and `λ` only.
///
/// Terms: PH-06-048, PH-06-026
pub fn thin_interface_coefficients(
    w0: Length,
    tau: Time,
    lambda: Dimensionless,
) -> (Length, KineticCoefficient) {
    let w = w0.value();
    let l = lambda.value();
    let d0 = A1 * w / l;
    let beta = A1 * tau.value() / (l * w);
    (Length::new(d0), KineticCoefficient::new(beta))
}
