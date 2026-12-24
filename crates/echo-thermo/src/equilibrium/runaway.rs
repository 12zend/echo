//! Frank-Kamenetskii thermal explosion of a one-dimensional slab.
//!
//! Dimensionless steady equation for a slab with half-thickness 1 and fixed boundary
//! temperature:
//!
//! ```text
//! theta'' + delta exp(theta) = 0,   theta(0) = theta_m, theta'(0) = 0, theta(1) = 0
//! ```
//!
//! The first integral gives
//!
//! ```text
//! delta(theta_m) = 1/2 [ integral_0^{sqrt(theta_m)} 2 s exp(-theta_m/2)
//!                        / sqrt(1 - exp(-s^2)) ds ]^2
//! ```
//!
//! after the substitution `theta = theta_m - s^2`. Its maximum is the slab critical value
//! `delta_c = 0.878457...` (Frank-Kamenetskii 1955; the tabulated value is quoted in
//! textbooks, edition unverified). Below `delta_c` two steady solutions exist; above it
//! the transient solution runs away.
//!
//! Terms: PH-06-060

use super::{EquilibriumError, finite, positive};

/// Integrand of the transformed Frank-Kamenetskii integral, smooth at `s = 0`.
fn integrand(theta_m: f64, s: f64) -> f64 {
    if s == 0.0 {
        return 2.0 * (-0.5 * theta_m).exp();
    }
    let denom = (-(-(s * s)).exp_m1()).sqrt();
    2.0 * s * (-0.5 * theta_m).exp() / denom
}

/// Steady Frank-Kamenetskii parameter `delta` for centre temperature `theta_m`.
///
/// The integral is evaluated by composite Simpson's rule with `intervals` subintervals
/// (an odd number is rounded up to the next even one).
///
/// Terms: PH-06-060
pub fn slab_delta_from_center(theta_m: f64, intervals: usize) -> Result<f64, EquilibriumError> {
    let tm = finite(theta_m, "dimensionless centre temperature")?;
    if tm < 0.0 {
        return Err(EquilibriumError::OutOfRange {
            quantity: "centre temperature theta_m",
            bound: ">= 0",
        });
    }
    if tm == 0.0 {
        return Ok(0.0);
    }
    let n = intervals.max(2);
    let n = if n % 2 == 1 { n + 1 } else { n };
    let b = tm.sqrt();
    let h = b / n as f64;
    let mut sum = integrand(tm, 0.0) + integrand(tm, b);
    for i in 1..n {
        let s = i as f64 * h;
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += w * integrand(tm, s);
    }
    let integral = sum * h / 3.0;
    Ok(0.5 * integral * integral)
}

/// Slab critical Frank-Kamenetskii parameter and its centre temperature.
///
/// Returns `(delta_c, theta_m_c)` by golden-section maximisation of
/// [`slab_delta_from_center`] on `[0.3, 2.5]`.
///
/// Terms: PH-06-060
pub fn critical_delta() -> Result<(f64, f64), EquilibriumError> {
    let gr = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut lo = 0.3;
    let mut hi = 2.5;
    let mut c = hi - gr * (hi - lo);
    let mut d = lo + gr * (hi - lo);
    let delta = |x: f64| slab_delta_from_center(x, 400);
    for _ in 0..80 {
        if delta(c)? < delta(d)? {
            lo = c;
            c = d;
            d = lo + gr * (hi - lo);
        } else {
            hi = d;
            d = c;
            c = hi - gr * (hi - lo);
        }
    }
    let tm = 0.5 * (lo + hi);
    Ok((delta(tm)?, tm))
}

/// Lower-branch centre temperature `theta_m` for `0 < delta < delta_c`.
///
/// Terms: PH-06-060
pub fn steady_center_temperature(delta: f64) -> Result<f64, EquilibriumError> {
    let d = positive(delta, "Frank-Kamenetskii delta")?;
    let (dc, tmc) = critical_delta()?;
    if d >= dc {
        return Err(EquilibriumError::OutOfRange {
            quantity: "Frank-Kamenetskii delta",
            bound: "delta < delta_c",
        });
    }
    let mut lo = 0.0;
    let mut hi = tmc;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if slab_delta_from_center(mid, 400)? < d {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Steady temperature profile on `[0, 1]` from the centre to the surface, integrated by
/// RK4 from `theta(0) = theta_m`, `theta'(0) = 0`.
///
/// Terms: PH-06-060
pub fn steady_profile(delta: f64, cells: usize) -> Result<Vec<f64>, EquilibriumError> {
    if cells == 0 {
        return Err(EquilibriumError::Invalid { quantity: "cells" });
    }
    let tm = steady_center_temperature(delta)?;
    let d = delta;
    let h = 1.0 / cells as f64;
    let mut theta = tm;
    let mut slope = 0.0;
    let mut out = Vec::with_capacity(cells + 1);
    out.push(theta);
    for _ in 0..cells {
        let k1t = slope;
        let k1s = -d * theta.exp();
        let k2t = slope + 0.5 * h * k1s;
        let k2s = -d * (theta + 0.5 * h * k1t).exp();
        let k3t = slope + 0.5 * h * k2s;
        let k3s = -d * (theta + 0.5 * h * k2t).exp();
        let k4t = slope + h * k3s;
        let k4s = -d * (theta + h * k3t).exp();
        theta += h * (k1t + 2.0 * k2t + 2.0 * k3t + k4t) / 6.0;
        slope += h * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) / 6.0;
        out.push(theta);
    }
    Ok(out)
}

/// Result of a transient slab integration.
///
/// Terms: PH-06-060
#[derive(Debug, Clone, PartialEq)]
pub struct RunawayRun {
    /// Times in seconds (dimensionless time units).
    pub times: Vec<f64>,
    /// Maximum dimensionless temperature at each sampled time.
    pub max_temperature: Vec<f64>,
    /// Final temperature at the interior grid points.
    pub final_profile: Vec<f64>,
}

/// Explicit Euler integration of `theta_t = theta_xx + delta exp(theta)` on `[-1, 1]`
/// (slab half-thickness 1, matching the critical value `delta_c`) with zero Dirichlet
/// boundaries and initial `theta = 0`. The temperature is capped at 40 so a supercritical
/// run remains finite; the cap is reported by the plateau.
///
/// The time step must satisfy `dt <= 0.5 dx^2`.
///
/// Terms: PH-06-060
pub fn simulate_slab(
    delta: f64,
    cells: usize,
    dt: f64,
    steps: usize,
) -> Result<RunawayRun, EquilibriumError> {
    let d = finite(delta, "Frank-Kamenetskii delta")?;
    if d < 0.0 {
        return Err(EquilibriumError::OutOfRange {
            quantity: "Frank-Kamenetskii delta",
            bound: ">= 0",
        });
    }
    if cells < 2 || steps == 0 {
        return Err(EquilibriumError::Invalid {
            quantity: "cells or steps",
        });
    }
    let h = positive(dt, "time step")?;
    let dx = 2.0 / (cells + 1) as f64;
    if h > 0.5 * dx * dx {
        return Err(EquilibriumError::OutOfRange {
            quantity: "time step",
            bound: "dt <= 0.5 dx^2",
        });
    }
    let mut theta = vec![0.0; cells];
    let mut next = vec![0.0; cells];
    let mut times = Vec::with_capacity(steps + 1);
    let mut max_temperature = Vec::with_capacity(steps + 1);
    let sample_every = (steps / 100).max(1);
    times.push(0.0);
    max_temperature.push(0.0);
    for step in 1..=steps {
        for i in 0..cells {
            let left = if i == 0 { 0.0 } else { theta[i - 1] };
            let right = if i + 1 == cells { 0.0 } else { theta[i + 1] };
            let laplacian = (left - 2.0 * theta[i] + right) / (dx * dx);
            let value = theta[i] + h * (laplacian + d * theta[i].exp());
            next[i] = if value.is_finite() {
                value.min(40.0)
            } else {
                40.0
            };
        }
        std::mem::swap(&mut theta, &mut next);
        if step % sample_every == 0 || step == steps {
            times.push(step as f64 * h);
            max_temperature.push(theta.iter().copied().fold(0.0_f64, f64::max));
        }
    }
    Ok(RunawayRun {
        times,
        max_temperature,
        final_profile: theta,
    })
}
