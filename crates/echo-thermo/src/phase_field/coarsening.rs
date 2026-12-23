//! Mean-field particle model of Ostwald ripening (Lifshitz–Slyozov–Wagner, LSW).
//!
//! Each particle of radius `R_i` grows or dissolves by diffusion-limited exchange with
//! the matrix, with the Gibbs–Thomson shift of the local solubility (Lifshitz & Slyozov
//! 1961, Wagner 1961). In dimensionless form, with `u(t) = 1/R_c(t)`:
//!
//! `dR_i/dt = (1/R_i) (u(t) − 1/R_i)`
//!
//! The total particle volume `Σ R_i³` is conserved (particle volume fraction fixed), and
//! `u` is fixed by `d/dt Σ R_i³ = 0`, which gives `u = N / Σ R_i` (N = current count).
//! Particles that reach `R = 0` are removed.
//!
//! Status (not yet verified): the closure `u = N / Σ R_i` (volume conservation with a fixed
//! particle count `N` in the rate law) drives the ensemble towards a single remaining particle
//! in a finite time. In the tested run (400 particles, uniform in [0.8, 1.2]) the mean radius
//! rose only with an effective exponent near 0.25 before the collapse. The self-similar LSW
//! regime `⟨R⟩ ∝ t^(1/3)` is therefore **not** reproduced. The LSW closure in the literature
//! (`R_c ≈ (3/2)⟨R⟩` in the late-time distribution) differs from `R_c = ⟨R⟩` obtained here,
//! and the source of this difference is left open for the lead to decide.
//!
//! The rate constant is absorbed into the dimensionless time. Explicit Euler with the
//! volume-conserving `u` (bisection on `Σ R³`) is used for time stepping.
//!
//! Terms: PH-06-052

/// Mean-field Ostwald-ripening ensemble.
///
/// Terms: PH-06-052
#[derive(Debug, Clone)]
pub struct RipeningEnsemble {
    radii: Vec<f64>,
    time: f64,
    /// Total particle volume `Σ R³` at the start (conserved).
    volume: f64,
}

/// Errors from the ripening model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RipeningError {
    /// Empty ensemble or a non-positive radius.
    BadInitialState,
}

impl RipeningEnsemble {
    /// Creates the ensemble from initial radii (all positive).
    ///
    /// Terms: PH-06-052
    pub fn new(radii: Vec<f64>) -> Result<Self, RipeningError> {
        if radii.is_empty() || radii.iter().any(|&r| r <= 0.0) {
            return Err(RipeningError::BadInitialState);
        }
        let volume = radii.iter().map(|r| r.powi(3)).sum();
        Ok(Self {
            radii,
            time: 0.0,
            volume,
        })
    }

    /// Radii of the surviving particles.
    ///
    /// Terms: PH-06-052
    pub fn radii(&self) -> &[f64] {
        &self.radii
    }

    /// Elapsed dimensionless time.
    ///
    /// Terms: PH-06-052
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Mean radius `⟨R⟩` of the surviving particles.
    ///
    /// Terms: PH-06-052
    pub fn mean_radius(&self) -> f64 {
        self.radii.iter().sum::<f64>() / self.radii.len() as f64
    }

    /// Total volume `Σ R³` (conserved by the scheme up to round-off).
    ///
    /// Terms: PH-06-052
    pub fn total_volume(&self) -> f64 {
        self.radii.iter().map(|r| r.powi(3)).sum()
    }

    /// Initial total volume.
    ///
    /// Terms: PH-06-052
    pub fn initial_volume(&self) -> f64 {
        self.volume
    }

    /// Advances by an explicit step of size `dt` (must satisfy the stability limit).
    ///
    /// Terms: PH-06-052
    pub fn step(&mut self, dt: f64) {
        // Choose u so that the explicit update keeps Σ R³ exactly at its initial value.
        // A plain Euler step with u = N/ΣR drifts in volume at O(Δt²) per step, which
        // accumulates over the long late-time run.
        let volume = self.volume;
        let grow = |u: f64, r: f64| r + dt * (u - 1.0 / r) / r;
        let vol_at = |u: f64| -> f64 {
            self.radii
                .iter()
                .map(|&r| grow(u, r).max(0.0).powi(3))
                .sum::<f64>()
        };
        // Bracket: the volume is increasing in u. Expand until it encloses the target.
        let mut lo = 0.0_f64;
        let mut hi = 1.0 / self.radii.iter().cloned().fold(f64::INFINITY, f64::min);
        while vol_at(hi) < volume {
            hi *= 2.0;
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if vol_at(mid) < volume {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let u = 0.5 * (lo + hi);
        for r in self.radii.iter_mut() {
            *r = grow(u, *r);
        }
        self.radii.retain(|&r| r > 0.0);
        self.time += dt;
    }

    /// Largest stable explicit step: `Δt ≤ 0.1 R_min²` keeps the relative change per step small.
    ///
    /// Terms: PH-06-052
    pub fn stable_step(&self) -> f64 {
        let r_min = self.radii.iter().cloned().fold(f64::INFINITY, f64::min);
        0.05 * r_min * r_min
    }
}
