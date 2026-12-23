//! Mean-field particle model of Ostwald ripening (Lifshitz–Slyozov–Wagner, LSW).
//!
//! Each particle of radius `R_i` grows or dissolves by diffusion-limited exchange with
//! the matrix, with the Gibbs–Thomson shift of the local solubility (Lifshitz & Slyozov
//! 1961, Wagner 1961):
//!
//! `dR_i/dt = (K / R_i) (1/R_c(t) − 1/R_i) = (K / R_i²) (R_i / R_c − 1)`
//!
//! with the rate constant `K` (dimensionless here; `K = 8γDc∞V_m²/(9RT)` in LSW).
//! The critical radius is closed by the particle-volume balance `d/dt Σ R_i³ = 0`, which
//! gives `1/R_c = N / Σ R_i` (`N` = current count), i.e. `R_c = ⟨R⟩`.
//! Particles that reach `R = 0` are removed.
//!
//! Time stepping: backward Euler per particle (Newton solve), with `u = N/ΣR` frozen at the
//! start of each step. Cost is `O(N)` per step. The volume `Σ R³` drifts at first order in
//! `Δt` over long runs (about 1.5 % by `t = 250` with `Δt = 0.001⟨R⟩²/K`).
//!
//! Status: in the test with 10⁵ particles from a narrow spread, the late-time slope of `⟨R⟩³`
//! measured between N ≈ 4500 and N ≈ 1100 is 0.348, not the expected `(4/9)K = 0.444`. The
//! cause is not resolved (initial transient, or the closure, or the number of particles).
//!
//! Terms: PH-06-052

/// Mean-field Ostwald-ripening ensemble.
///
/// Terms: PH-06-052
#[derive(Debug, Clone)]
pub struct RipeningEnsemble {
    radii: Vec<f64>,
    time: f64,
    rate: f64,
    volume0: f64,
}

/// Solves `x − R − Δt K (u − 1/x)/x = 0` for the positive root `x` by Newton iteration,
/// starting from the explicit guess `R`. Returns `None` if no positive root is found.
fn solve_implicit_radius(r: f64, u: f64, dk: f64) -> Option<f64> {
    let mut x = r;
    for _ in 0..50 {
        if x <= 0.0 || !x.is_finite() {
            return None;
        }
        let g = x - r - dk * (u - 1.0 / x) / x;
        let dg = 1.0 + dk * (u / (x * x) - 2.0 / (x * x * x));
        if dg.abs() < 1e-300 {
            return None;
        }
        let mut step = g / dg;
        // Damp the step so that the iterate stays positive (the residual blows up as x → 0).
        while x - step <= 0.0 {
            step *= 0.5;
        }
        x -= step;
        if step.abs() <= 1e-14 * x.abs() {
            return Some(x);
        }
    }
    None
}

/// Errors from the ripening model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RipeningError {
    /// Empty ensemble, a non-positive radius, or a non-positive rate constant.
    BadInitialState,
}

impl RipeningEnsemble {
    /// Creates the ensemble from initial radii (all positive) and the rate constant `K`.
    ///
    /// Terms: PH-06-052
    pub fn new(radii: Vec<f64>, rate: f64) -> Result<Self, RipeningError> {
        if radii.is_empty() || radii.iter().any(|&r| r <= 0.0) || rate <= 0.0 {
            return Err(RipeningError::BadInitialState);
        }
        let volume0 = radii.iter().map(|r| r * r * r).sum();
        Ok(Self {
            radii,
            time: 0.0,
            rate,
            volume0,
        })
    }

    /// Radii of the surviving particles.
    ///
    /// Terms: PH-06-052
    pub fn radii(&self) -> &[f64] {
        &self.radii
    }

    /// Elapsed time.
    ///
    /// Terms: PH-06-052
    pub fn time(&self) -> f64 {
        self.time
    }

    /// Number of surviving particles.
    ///
    /// Terms: PH-06-052
    pub fn count(&self) -> usize {
        self.radii.len()
    }

    /// Mean radius `⟨R⟩`.
    ///
    /// Terms: PH-06-052
    pub fn mean_radius(&self) -> f64 {
        self.radii.iter().sum::<f64>() / self.radii.len() as f64
    }

    /// Total volume `Σ R³`.
    ///
    /// Terms: PH-06-052
    pub fn total_volume(&self) -> f64 {
        self.radii.iter().map(|r| r * r * r).sum()
    }

    /// Initial total volume.
    ///
    /// Terms: PH-06-052
    pub fn initial_volume(&self) -> f64 {
        self.volume0
    }

    /// Advances by one backward-Euler step of length `dt`, with `u = N/ΣR` frozen at the start.
    ///
    /// Each particle solves `R' = R + Δt K (u − 1/R')/R'` by Newton iteration. A particle
    /// without a positive root is removed (it has dissolved). Backward Euler stays stable for
    /// shrinking particles, unlike explicit Euler with `Δt ∝ R_min²`.
    ///
    /// Terms: PH-06-052
    pub fn step(&mut self, dt: f64) {
        let u = self.count() as f64 / self.radii.iter().sum::<f64>();
        let k = self.rate;
        let dk = dt * k;
        self.radii
            .retain_mut(|r| match solve_implicit_radius(*r, u, dk) {
                Some(x) => {
                    *r = x;
                    true
                }
                None => false,
            });
        self.time += dt;
    }

    /// Time step `Δt = 0.01 ⟨R⟩² / K`, a fixed fraction of the mean relaxation time.
    ///
    /// Terms: PH-06-052
    pub fn stable_step(&self) -> f64 {
        let m = self.mean_radius();
        0.001 * m * m / self.rate
    }
}
