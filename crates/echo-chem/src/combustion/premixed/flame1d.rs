//! Steady one-dimensional planar premixed flame with a one-step reaction (reference solver).
//!
//! Unknowns: the reduced temperature profile `θ(x)` and the flame speed `S` (eigenvalue).
//! Equation: `θ'' − S θ' + ω(θ) = 0` on `[−L, L]`, with `θ(−L) = 0` (unburned),
//! `θ(L) = 1` (burned) and the pin `θ(0) = 1/2` fixing the translation of the flame.
//!
//! Discretization: second-order central differences on `n` uniform cells. The Newton system is
//! tridiagonal in `θ` plus one dense column for `S`, and it is solved by the Thomas algorithm and
//! a Schur complement, so the cost is `O(n)` per iteration.
//!
//! Terms: PH-12-002

use super::PremixedError;
use super::reaction::OneStepReaction;

/// Uniform grid on `[−half_width, half_width]` with `cells` cells.
///
/// Terms: PH-12-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlameGrid {
    /// Half width L of the domain, in units of the reference length.
    pub half_width: f64,
    /// Number of cells n (at least 8).
    pub cells: usize,
}

/// Converged steady flame.
///
/// Terms: PH-12-002
#[derive(Debug, Clone, PartialEq)]
pub struct FlameProfile {
    /// Flame speed S in units of the reference speed.
    pub speed: f64,
    /// Node positions, `n + 1` values.
    pub x: Vec<f64>,
    /// Reduced temperature at the nodes, `n + 1` values.
    pub theta: Vec<f64>,
    /// Number of Newton iterations used.
    pub iterations: usize,
}

const MAX_NEWTON_ITERATIONS: usize = 400;
/// Largest change of any unknown per Newton step before damping (nondimensional).
const MAX_STEP: f64 = 0.2;
const NEWTON_TOLERANCE: f64 = 1e-11;

impl FlameGrid {
    /// Grid spacing h = 2L / n.
    ///
    /// Terms: PH-12-002
    pub fn spacing(&self) -> f64 {
        2.0 * self.half_width / self.cells as f64
    }

    fn validate(&self) -> Result<(), PremixedError> {
        if !(self.half_width.is_finite() && self.half_width > 0.0) {
            return Err(PremixedError::InvalidParameter(
                "half width must be positive",
            ));
        }
        if self.cells < 8 {
            return Err(PremixedError::InvalidParameter(
                "at least 8 cells are needed",
            ));
        }
        Ok(())
    }
}

/// Smooth initial guess `θ = (1 + tanh x) / 2` with `S = 1`, the ZFK scale.
///
/// Terms: PH-12-002
pub fn initial_profile(grid: &FlameGrid) -> Vec<f64> {
    let h = grid.spacing();
    (0..=grid.cells)
        .map(|i| 0.5 * (1.0 + (-grid.half_width + i as f64 * h).tanh()))
        .collect()
}

/// Solves the steady flame by Newton's method from the given temperature guess.
///
/// Returns [`PremixedError::NoConvergence`] when the Newton iteration does not converge.
///
/// Terms: PH-12-002
pub fn solve(
    reaction: &OneStepReaction,
    grid: &FlameGrid,
    guess: &[f64],
) -> Result<FlameProfile, PremixedError> {
    grid.validate()?;
    let n = grid.cells;
    if guess.len() != n + 1 {
        return Err(PremixedError::InvalidParameter(
            "guess must have cells + 1 nodes",
        ));
    }
    let h = grid.spacing();
    let h2 = h * h;
    let pin = n / 2;
    let m = n - 1;
    let mut theta = guess.to_vec();
    let mut speed = 1.0_f64;

    for iteration in 1..=MAX_NEWTON_ITERATIONS {
        let mut sub = vec![0.0; m];
        let mut diag = vec![0.0; m];
        let mut sup = vec![0.0; m];
        let mut rhs = vec![0.0; m];
        let mut border = vec![0.0; m];
        for j in 0..m {
            let i = j + 1;
            let residual = (theta[i + 1] - 2.0 * theta[i] + theta[i - 1]) / h2
                - speed * (theta[i + 1] - theta[i - 1]) / (2.0 * h)
                + reaction.rate(theta[i]);
            rhs[j] = -residual;
            sub[j] = 1.0 / h2 + speed / (2.0 * h);
            diag[j] = -2.0 / h2 + reaction.rate_derivative(theta[i]);
            sup[j] = 1.0 / h2 - speed / (2.0 * h);
            border[j] = -(theta[i + 1] - theta[i - 1]) / (2.0 * h);
        }
        // Schur complement for the bordered system: the pin row is e_pin, the border column is S.
        let y1 = thomas(&sub, &diag, &sup, &rhs)?;
        let y2 = thomas(&sub, &diag, &sup, &border)?;
        let pin_correction = 0.5 - theta[pin];
        let dspeed = (y1[pin - 1] - pin_correction) / y2[pin - 1];
        let dtheta: Vec<f64> = (0..m).map(|j| y1[j] - dspeed * y2[j]).collect();
        let full_step = dtheta.iter().fold(dspeed.abs(), |acc, d| acc.max(d.abs()));
        if !full_step.is_finite() {
            return Err(PremixedError::NoConvergence);
        }
        // Damping keeps the first iterates from overshooting far from the ZFK-scale guess.
        let damping = (MAX_STEP / full_step).min(1.0);
        for (j, d) in dtheta.iter().enumerate() {
            theta[j + 1] += damping * d;
        }
        speed += damping * dspeed;
        if !(speed.is_finite() && theta.iter().all(|t| t.is_finite())) {
            return Err(PremixedError::NoConvergence);
        }
        if full_step < NEWTON_TOLERANCE {
            let x = (0..=n).map(|i| -grid.half_width + i as f64 * h).collect();
            return Ok(FlameProfile {
                speed,
                x,
                theta,
                iterations: iteration,
            });
        }
    }
    Err(PremixedError::NoConvergence)
}

/// Thomas algorithm for a tridiagonal system. `sub[0]` and `sup[m-1]` are not used.
fn thomas(sub: &[f64], diag: &[f64], sup: &[f64], rhs: &[f64]) -> Result<Vec<f64>, PremixedError> {
    let m = diag.len();
    let mut cp = vec![0.0; m];
    let mut dp = vec![0.0; m];
    if diag[0] == 0.0 {
        return Err(PremixedError::NoConvergence);
    }
    cp[0] = sup[0] / diag[0];
    dp[0] = rhs[0] / diag[0];
    for i in 1..m {
        let denom = diag[i] - sub[i] * cp[i - 1];
        if denom == 0.0 {
            return Err(PremixedError::NoConvergence);
        }
        cp[i] = sup[i] / denom;
        dp[i] = (rhs[i] - sub[i] * dp[i - 1]) / denom;
    }
    let mut x = vec![0.0; m];
    x[m - 1] = dp[m - 1];
    for i in (0..m - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    Ok(x)
}

/// Discrete heat-release integral `h Σ ω(θ_i)` over the interior nodes (trapezoidal).
///
/// Terms: PH-12-002
pub fn heat_release_integral(reaction: &OneStepReaction, profile: &FlameProfile) -> f64 {
    let n = profile.theta.len() - 1;
    let h = (profile.x[n] - profile.x[0]) / n as f64;
    let mut total = 0.0;
    #[allow(clippy::needless_range_loop)]
    for i in 0..=n {
        let weight = if i == 0 || i == n { 0.5 } else { 1.0 };
        total += weight * reaction.rate(profile.theta[i]);
    }
    total * h
}
