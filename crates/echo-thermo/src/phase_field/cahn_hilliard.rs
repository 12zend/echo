//! Cahn–Hilliard equation on a periodic rectangular grid (spinodal decomposition).
//!
//! Conserved composition `c` (mole or mass fraction, dimensionless) evolves by
//!
//! `∂c/∂t = M ∇²μ`,  `μ = f'(c) − κ ∇²c`,  `f(c) = (h/4)(c² − 1)²`
//!
//! The model is written in dimensionless form. `M` (mobility) and `κ` (gradient
//! coefficient) are passed in and are not material defaults. The double-well `f` has
//! minima at `c = ±1` and `f''(0) = −h`, so `c = 0` is spinodal for `h > 0`.
//!
//! Linear stability about a uniform state `c₀` with `f''(c₀) < 0` gives the growth rate
//! `β(k) = −M k² (f''(c₀) + κ k²)` (Cahn & Hilliard 1958). The fastest mode is
//! `k_max² = −f''(c₀) / (2κ)`, with growth rate `β_max = −M f''(c₀)² / (4κ)`.
//! These are continuum formulas. A discrete grid replaces `k²` by the eigenvalue of the
//! discrete Laplacian, and the difference is of order `(k Δx)²`.
//!
//! Two time steppers are provided:
//! - explicit Euler (stability requires `Δt ≲ Δx⁴ / (Mκ)`),
//! - a linearly stabilized semi-implicit scheme. The stabilization `S ≥ max f''` makes the
//!   implicit operator `A = I + Δt M S L + Δt M κ L²` (with `L = −∇²`) symmetric positive definite,
//!   solved by conjugate gradients (Eyre 1998, convex splitting).
//!
//! Both conserve `Σ c` exactly (flux form on a periodic grid). The free energy
//! `F = Σ [f(c) + (κ/2)|∇c|²] Δx²` is non-increasing for sufficiently small steps.
//!
//! Terms: PH-06-051

use echo_core::units::{Dimensionless, Length, Time};

/// Errors from the Cahn–Hilliard solver.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CahnHilliardError {
    /// Grid dimensions are zero or the initial data has the wrong length.
    BadShape,
    /// A coefficient is not positive, or the grid spacing is not positive.
    NonPositiveParameter,
    /// The conjugate-gradient solve did not reach its tolerance.
    SolverDidNotConverge,
}

/// Parameters of the Cahn–Hilliard model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CahnHilliardParams {
    /// Grid spacing (same in both directions).
    pub dx: Length,
    /// Mobility `M` in the dimensionless model.
    pub mobility: Dimensionless,
    /// Gradient coefficient `κ` in the dimensionless model.
    pub kappa: Dimensionless,
    /// Height `h` of the double well, `f(c) = (h/4)(c² − 1)²`.
    pub barrier_height: Dimensionless,
}

/// Cahn–Hilliard state on an `nx × ny` periodic grid (row-major, index `i * ny + j`).
///
/// Use `ny = 1` for a one-dimensional problem. The periodic neighbour of a cell in a
/// length-1 direction is the cell itself, so that direction contributes zero to `∇²`.
///
/// Terms: PH-06-051
#[derive(Debug, Clone)]
pub struct CahnHilliard {
    nx: usize,
    ny: usize,
    params: CahnHilliardParams,
    c: Vec<f64>,
    time: f64,
}

impl CahnHilliard {
    /// Creates the state from initial composition values (length `nx * ny`).
    ///
    /// Terms: PH-06-051
    pub fn new(
        nx: usize,
        ny: usize,
        params: CahnHilliardParams,
        initial: Vec<f64>,
    ) -> Result<Self, CahnHilliardError> {
        if nx == 0 || ny == 0 || initial.len() != nx * ny {
            return Err(CahnHilliardError::BadShape);
        }
        if params.dx.value() <= 0.0
            || params.mobility.value() <= 0.0
            || params.kappa.value() <= 0.0
            || params.barrier_height.value() <= 0.0
        {
            return Err(CahnHilliardError::NonPositiveParameter);
        }
        Ok(Self {
            nx,
            ny,
            params,
            c: initial,
            time: 0.0,
        })
    }

    /// Composition values, row-major.
    ///
    /// Terms: PH-06-051
    pub fn composition(&self) -> &[f64] {
        &self.c
    }

    /// Elapsed model time.
    ///
    /// Terms: PH-06-051
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// Total composition `Σ c Δx²` (conserved).
    ///
    /// Terms: PH-06-051
    pub fn total_mass(&self) -> f64 {
        self.c.iter().sum::<f64>() * self.cell_area()
    }

    /// Free energy `Σ [f(c) + (κ/2)|∇c|²] Δx²` with periodic central differences.
    ///
    /// Terms: PH-06-051
    pub fn free_energy(&self) -> f64 {
        let h = self.params.barrier_height.value();
        let kappa = self.params.kappa.value();
        let dx = self.params.dx.value();
        let mut bulk = 0.0;
        let mut grad = 0.0;
        for i in 0..self.nx {
            for j in 0..self.ny {
                let c = self.c[self.idx(i, j)];
                bulk += 0.25 * h * (c * c - 1.0).powi(2);
                // Forward differences: Σ|∇₊c|² is the form whose variation is −κ∇²c exactly.
                let dcx = (self.c[self.idx(i + 1, j)] - c) / dx;
                let dcy = (self.c[self.idx(i, j + 1)] - c) / dx;
                grad += 0.5 * kappa * (dcx * dcx + dcy * dcy);
            }
        }
        (bulk + grad) * self.cell_area()
    }

    /// One explicit Euler step of length `dt`.
    ///
    /// Terms: PH-06-051
    pub fn step_explicit(&mut self, dt: Time) -> Result<(), CahnHilliardError> {
        let dt = dt.value();
        if dt <= 0.0 {
            return Err(CahnHilliardError::NonPositiveParameter);
        }
        let mu = self.chemical_potential(&self.c);
        let lap_mu = self.laplacian(&mu);
        let m = self.params.mobility.value();
        for (c, l) in self.c.iter_mut().zip(lap_mu.iter()) {
            *c += dt * m * l;
        }
        self.time += dt;
        Ok(())
    }

    /// One linearly stabilized semi-implicit step of length `dt`.
    ///
    /// `stabilization` is `S`; it must be at least `max f''(c)` on the range of `c`
    /// (for this double well, `2h` is sufficient for `|c| ≤ 1`).
    ///
    /// Terms: PH-06-051
    pub fn step_semi_implicit(
        &mut self,
        dt: Time,
        stabilization: f64,
    ) -> Result<(), CahnHilliardError> {
        let dt = dt.value();
        if dt <= 0.0 || stabilization < 0.0 {
            return Err(CahnHilliardError::NonPositiveParameter);
        }
        let m = self.params.mobility.value();
        let h = self.params.barrier_height.value();
        // rhs = c^n + dt M ∇²(f'(c^n) − S c^n)
        let fprime: Vec<f64> = self.c.iter().map(|&c| h * c * (c * c - 1.0)).collect();
        let g: Vec<f64> = fprime
            .iter()
            .zip(self.c.iter())
            .map(|(&fp, &c)| fp - stabilization * c)
            .collect();
        let lap_g = self.laplacian(&g);
        let rhs: Vec<f64> = self
            .c
            .iter()
            .zip(lap_g.iter())
            .map(|(&c, &l)| c + dt * m * l)
            .collect();
        let sol = self.solve_implicit(&rhs, dt, stabilization)?;
        self.c = sol;
        self.time += dt;
        Ok(())
    }

    fn cell_area(&self) -> f64 {
        let dx = self.params.dx.value();
        dx * dx
    }

    fn idx(&self, i: usize, j: usize) -> usize {
        (i % self.nx) * self.ny + (j % self.ny)
    }

    /// Discrete Laplacian with periodic boundaries (`ny = 1` gives a 1D Laplacian).
    fn laplacian(&self, f: &[f64]) -> Vec<f64> {
        let inv = 1.0 / (self.params.dx.value() * self.params.dx.value());
        let mut out = vec![0.0; f.len()];
        for i in 0..self.nx {
            for j in 0..self.ny {
                let center = f[self.idx(i, j)];
                let sum_x = f[self.idx(i + 1, j)] + f[self.idx(i + self.nx - 1, j)];
                let sum_y = f[self.idx(i, j + 1)] + f[self.idx(i, j + self.ny - 1)];
                out[self.idx(i, j)] = (sum_x + sum_y - 4.0 * center) * inv;
            }
        }
        out
    }

    /// `μ = f'(c) − κ ∇²c`.
    fn chemical_potential(&self, c: &[f64]) -> Vec<f64> {
        let h = self.params.barrier_height.value();
        let kappa = self.params.kappa.value();
        let lap = self.laplacian(c);
        c.iter()
            .zip(lap.iter())
            .map(|(&c, &l)| h * c * (c * c - 1.0) - kappa * l)
            .collect()
    }

    /// Applies `A x = x + Δt M S L x + Δt M κ L² x`, with `L = −∇²`.
    fn apply_implicit(&self, x: &[f64], dt: f64, s: f64) -> Vec<f64> {
        let m = self.params.mobility.value();
        let kappa = self.params.kappa.value();
        let lx: Vec<f64> = self.laplacian(x).iter().map(|v| -v).collect();
        let llx: Vec<f64> = self.laplacian(&lx).iter().map(|v| -v).collect();
        x.iter()
            .zip(lx.iter())
            .zip(llx.iter())
            .map(|((&x, &l), &ll)| x + dt * m * s * l + dt * m * kappa * ll)
            .collect()
    }

    fn solve_implicit(&self, rhs: &[f64], dt: f64, s: f64) -> Result<Vec<f64>, CahnHilliardError> {
        // Conjugate gradients on the symmetric positive definite operator A.
        let n = rhs.len();
        let mut x = rhs.to_vec();
        let ax = self.apply_implicit(&x, dt, s);
        let mut r: Vec<f64> = rhs.iter().zip(ax.iter()).map(|(b, a)| b - a).collect();
        let mut p = r.clone();
        let mut rs_old: f64 = r.iter().map(|v| v * v).sum();
        let b_norm = rhs.iter().map(|v| v * v).sum::<f64>().sqrt().max(1.0e-300);
        for _ in 0..(20 * n).max(200) {
            if rs_old.sqrt() <= 1.0e-14 * b_norm {
                return Ok(x);
            }
            let ap = self.apply_implicit(&p, dt, s);
            let pap: f64 = p.iter().zip(ap.iter()).map(|(a, b)| a * b).sum();
            let alpha = rs_old / pap;
            for k in 0..n {
                x[k] += alpha * p[k];
                r[k] -= alpha * ap[k];
            }
            let rs_new: f64 = r.iter().map(|v| v * v).sum();
            let beta = rs_new / rs_old;
            for k in 0..n {
                p[k] = r[k] + beta * p[k];
            }
            rs_old = rs_new;
        }
        if rs_old.sqrt() <= 1.0e-12 * b_norm {
            Ok(x)
        } else {
            Err(CahnHilliardError::SolverDidNotConverge)
        }
    }
}

/// Continuum linear growth rate `β(k) = −M k² (f''(c₀) + κ k²)` for the double well
/// `f = (h/4)(c² − 1)²`, so that `f''(c₀) = h(3c₀² − 1)`.
///
/// Terms: PH-06-051
pub fn continuum_growth_rate(
    mobility: Dimensionless,
    kappa: Dimensionless,
    barrier_height: Dimensionless,
    c0: f64,
    k: f64,
) -> f64 {
    let (mobility, kappa, barrier_height) =
        (mobility.value(), kappa.value(), barrier_height.value());
    let fpp = barrier_height * (3.0 * c0 * c0 - 1.0);
    -mobility * k * k * (fpp + kappa * k * k)
}
