//! Stochastic processes: Wiener process, Ornstein–Uhlenbeck and SDE solvers.
//!
//! Ornstein–Uhlenbeck process: `dX = −γ X dt + √(2D) dW`, stationary variance
//! `D/γ`. Euler–Maruyama and Milstein integrators for geometric Brownian
//! motion are provided for strong-convergence checks (Kloeden & Platen 1992,
//! *Numerical Solution of Stochastic Differential Equations*; unverified
//! original text). All noise comes from the counter-based RNG, indexed by
//! `(path, step)` so results do not depend on evaluation order.
//!
//! Terms: PH-19-018

use echo_core::rng::Rng;
use echo_core::units::Dimensionless;

use super::StatisticalError;

/// Draws a pair of independent standard normal variates with Box–Muller.
#[inline]
fn gaussian_pair(rng: &Rng, pixel: u32, sample: u32) -> (f64, f64) {
    let u1 = rng.uniform_f64(pixel, sample, 0).max(f64::MIN_POSITIVE);
    let u2 = rng.uniform_f64(pixel, sample, 1);
    let radius = (-2.0 * u1.ln()).sqrt();
    let angle = 2.0 * std::f64::consts::PI * u2;
    (radius * angle.cos(), radius * angle.sin())
}

/// Simulates the variance of a Wiener process at time `t`:
/// `E[W(t)²] = t` with `W(t) = √t ξ`.
///
/// Returns `(sample_mean_square, standard_error)` over `paths` independent
/// draws.
///
/// Terms: PH-19-018
pub fn wiener_variance(
    t: Dimensionless,
    paths: u32,
    seed: u64,
) -> Result<(Dimensionless, Dimensionless), StatisticalError> {
    let time = t.into_scalar();
    if !time.is_finite() || time < 0.0 {
        return Err(StatisticalError::OutOfRange("t must be non-negative"));
    }
    if paths < 2 {
        return Err(StatisticalError::InvalidSize("paths must be at least 2"));
    }
    let rng = Rng::new(seed, 0);
    let sqrt_t = time.sqrt();
    let mut sum = 0.0_f64;
    let mut sum2 = 0.0_f64;
    for path in 0..paths {
        let (xi, _) = gaussian_pair(&rng, path, 0);
        let w = sqrt_t * xi;
        let w2 = w * w;
        sum += w2;
        sum2 += w2 * w2;
    }
    let count = f64::from(paths);
    let mean = sum / count;
    let var = (sum2 / count - mean * mean).max(0.0);
    let stderr = (var / count).sqrt();
    Ok((Dimensionless::new(mean), Dimensionless::new(stderr)))
}

/// Simulates final states of the Ornstein–Uhlenbeck process
/// `dX = −γ X dt + √(2D) dW` with Euler–Maruyama from `x0` at
/// `X_{n+1} = X_n − γ X_n Δt + √(2D Δt) ξ_n`.
///
/// Returns one final state per path. The stationary variance is `D/γ` when
/// `γ Δt ≪ 1`.
///
/// Terms: PH-19-018
pub fn ou_euler_maruyama(
    gamma: Dimensionless,
    d: Dimensionless,
    x0: Dimensionless,
    dt: Dimensionless,
    steps: u32,
    paths: u32,
    seed: u64,
) -> Result<Vec<Dimensionless>, StatisticalError> {
    let g = gamma.into_scalar();
    let diff = d.into_scalar();
    let h = dt.into_scalar();
    if !g.is_finite() || g <= 0.0 {
        return Err(StatisticalError::OutOfRange("gamma must be positive"));
    }
    if !diff.is_finite() || diff < 0.0 {
        return Err(StatisticalError::OutOfRange("D must be non-negative"));
    }
    if !h.is_finite() || h <= 0.0 {
        return Err(StatisticalError::OutOfRange("dt must be positive"));
    }
    if steps == 0 || paths == 0 {
        return Err(StatisticalError::InvalidSize(
            "steps and paths must be positive",
        ));
    }
    let noise = (2.0 * diff * h).sqrt();
    let rng = Rng::new(seed, 0);
    let mut out = Vec::with_capacity(paths as usize);
    let start = x0.into_scalar();
    for path in 0..paths {
        let mut x = start;
        for step in 0..steps {
            let (xi, _) = gaussian_pair(&rng, path, step);
            x += -g * x * h + noise * xi;
        }
        out.push(Dimensionless::new(x));
    }
    Ok(out)
}

/// Strong errors of Euler–Maruyama and Milstein integrators against the exact
/// geometric Brownian motion solution `dX = μ X dt + σ X dW`,
/// `X(T) = x0 exp((μ − σ²/2) T + σ W(T))`, using the same Brownian increments
/// for all three.
///
/// Returns mean absolute errors at time `T = steps · dt` over `paths`
/// independent paths.
///
/// Terms: PH-19-018
#[derive(Debug, Clone)]
pub struct StrongErrors {
    /// Mean absolute error of Euler–Maruyama (expected order 0.5).
    pub euler_maruyama: Dimensionless,
    /// Mean absolute error of Milstein (expected order 1.0).
    pub milstein: Dimensionless,
}

/// Computes coupled strong errors for geometric Brownian motion at a single
/// time step `dt` (run one step with `steps = time / dt`).
///
/// Terms: PH-19-018
pub fn gbm_strong_errors(
    mu: Dimensionless,
    sigma: Dimensionless,
    x0: Dimensionless,
    time: Dimensionless,
    steps: u32,
    paths: u32,
    seed: u64,
) -> Result<StrongErrors, StatisticalError> {
    let m = mu.into_scalar();
    let s = sigma.into_scalar();
    let start = x0.into_scalar();
    let total = time.into_scalar();
    if steps == 0 || paths == 0 {
        return Err(StatisticalError::InvalidSize(
            "steps and paths must be positive",
        ));
    }
    if !total.is_finite() || total <= 0.0 {
        return Err(StatisticalError::OutOfRange("time must be positive"));
    }
    let dt = total / f64::from(steps);
    let sqrt_dt = dt.sqrt();
    let rng = Rng::new(seed, 0);
    let mut em_err_sum = 0.0_f64;
    let mut mi_err_sum = 0.0_f64;
    for path in 0..paths {
        let mut em = start;
        let mut mi = start;
        let mut w = 0.0_f64;
        for step in 0..steps {
            let (xi, _) = gaussian_pair(&rng, path, step);
            let dw = sqrt_dt * xi;
            w += dw;
            let delta_em = m * em * dt + s * em * dw;
            let delta_mi = m * mi * dt + s * mi * dw + 0.5 * s * s * mi * (xi * xi - 1.0) * dt;
            em += delta_em;
            mi += delta_mi;
        }
        let exact = start * ((m - 0.5 * s * s) * total + s * w).exp();
        em_err_sum += (em - exact).abs();
        mi_err_sum += (mi - exact).abs();
    }
    let count = f64::from(paths);
    Ok(StrongErrors {
        euler_maruyama: Dimensionless::new(em_err_sum / count),
        milstein: Dimensionless::new(mi_err_sum / count),
    })
}
