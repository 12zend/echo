//! Stiff ODE integration for reaction kinetics: the L-stable ROS2 Rosenbrock method.
//!
//! `y' = f(y)` is integrated with the two-stage, second-order, L-stable Rosenbrock
//! method ROS2 of Verwer, Spee, Blom and Hundsdorfer (1999, *Appl. Numer. Math.* 31, 1-2,
//! parameter `γ = 1 + 1/√2`; source text unverified). The Jacobian is supplied by the
//! caller, so the method needs one linear solve per stage and no Newton iteration. The
//! embedded first-order solution `y + k₁` gives the local error estimate `(k₁ + k₂)/2`,
//! and the step size is controlled by a mixed relative/absolute tolerance. Every update is
//! a linear combination of stoichiometric columns, so linear invariants (element totals)
//! are preserved up to round-off.
//!
//! Terms: PH-11-008, PH-11-033

use super::{KineticsError, KineticsResult};

/// Step-size and tolerance options for [`ros2`].
///
/// Terms: PH-11-008
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepOptions {
    /// Relative tolerance of the local error estimate.
    pub rel_tol: f64,
    /// Absolute tolerance of the local error estimate, in the unit of the state.
    pub abs_tol: f64,
    /// First trial step. A value `<= 0` selects `1e-4` of the total interval.
    pub initial_step: f64,
    /// Smallest step before the integration is abandoned.
    pub min_step: f64,
    /// Maximum number of attempted steps (accepted and rejected).
    pub max_steps: usize,
}

impl Default for StepOptions {
    fn default() -> Self {
        Self {
            rel_tol: 1.0e-6,
            abs_tol: 1.0e-10,
            initial_step: 0.0,
            min_step: 1.0e-14,
            max_steps: 2_000_000,
        }
    }
}

/// Result of [`ros2`]: the state at every requested output time.
///
/// Terms: PH-11-008
#[derive(Debug, Clone, PartialEq)]
pub struct Solution {
    /// `states[k]` is the state at `times[k]`.
    pub states: Vec<Vec<f64>>,
    /// Number of accepted steps.
    pub accepted: usize,
    /// Number of rejected steps.
    pub rejected: usize,
}

/// Integrates `y' = f(y)` from `times[0]` and returns the state at each of `times`.
///
/// `jac` writes the row-major Jacobian `∂f_i/∂y_j` into its buffer of length `n²`.
/// Output times must be non-decreasing. Steps are clipped to land on each output time.
///
/// # Errors
///
/// Returns [`KineticsError::InvalidInput`] for empty or non-monotone inputs,
/// [`KineticsError::StepUnderflow`] when the step falls below `min_step`, and
/// [`KineticsError::NotConverged`] when `max_steps` is exhausted or the state becomes non-finite.
///
/// Terms: PH-11-008, PH-11-033
pub fn ros2<F, J>(
    mut f: F,
    mut jac: J,
    y0: &[f64],
    times: &[f64],
    options: &StepOptions,
) -> KineticsResult<Solution>
where
    F: FnMut(&[f64], &mut [f64]),
    J: FnMut(&[f64], &mut [f64]),
{
    let n = y0.len();
    if n == 0 || times.is_empty() {
        return Err(KineticsError::InvalidInput("empty state or time list"));
    }
    if times.windows(2).any(|w| w[1] < w[0]) || !times.iter().all(|t| t.is_finite()) {
        return Err(KineticsError::InvalidInput(
            "output times must be finite and non-decreasing",
        ));
    }
    if !(options.rel_tol > 0.0 && options.abs_tol >= 0.0) {
        return Err(KineticsError::InvalidInput("tolerances must be positive"));
    }
    let gamma = 1.0 + 1.0 / 2.0_f64.sqrt();
    let span = times[times.len() - 1] - times[0];
    let mut h = if options.initial_step > 0.0 {
        options.initial_step
    } else {
        1.0e-4 * span
    };
    let mut y = y0.to_vec();
    let mut t = times[0];
    let mut states = Vec::with_capacity(times.len());
    states.push(y.clone());
    let (mut accepted, mut rejected, mut attempts) = (0_usize, 0_usize, 0_usize);

    let mut jmat = vec![0.0; n * n];
    let mut lu = vec![0.0; n * n];
    let mut piv = vec![0_usize; n];
    let mut f0 = vec![0.0; n];
    let mut f1 = vec![0.0; n];
    let mut k1 = vec![0.0; n];
    let mut k2 = vec![0.0; n];
    let mut ytmp = vec![0.0; n];
    let mut ynew = vec![0.0; n];

    for &t_target in &times[1..] {
        while t_target - t > 1.0e-13 * t_target.abs().max(1.0) {
            attempts += 1;
            if attempts > options.max_steps {
                return Err(KineticsError::NotConverged("step limit reached"));
            }
            let remaining = t_target - t;
            let clipped = h >= remaining;
            let hh = if clipped { remaining } else { h };
            if hh < options.min_step {
                return Err(KineticsError::StepUnderflow);
            }

            jac(&y, &mut jmat);
            for i in 0..n {
                for j in 0..n {
                    let identity = if i == j { 1.0 } else { 0.0 };
                    lu[i * n + j] = identity - gamma * hh * jmat[i * n + j];
                }
            }
            lu_factor(&mut lu, &mut piv, n)?;

            f(&y, &mut f0);
            for i in 0..n {
                k1[i] = hh * f0[i];
            }
            lu_solve(&lu, &piv, &mut k1, n);

            for i in 0..n {
                ytmp[i] = y[i] + k1[i];
            }
            f(&ytmp, &mut f1);
            for i in 0..n {
                k2[i] = hh * f1[i] - 2.0 * k1[i];
            }
            lu_solve(&lu, &piv, &mut k2, n);

            let mut err_sq = 0.0;
            for i in 0..n {
                ynew[i] = y[i] + 1.5 * k1[i] + 0.5 * k2[i];
                let err = 0.5 * (k1[i] + k2[i]);
                let scale = options.abs_tol + options.rel_tol * y[i].abs().max(ynew[i].abs());
                err_sq += (err / scale) * (err / scale);
            }
            if !ynew.iter().all(|v| v.is_finite()) || !err_sq.is_finite() {
                return Err(KineticsError::NotConverged("state became non-finite"));
            }
            let err_norm = (err_sq / n as f64).sqrt();

            let factor = if err_norm == 0.0 {
                4.0
            } else {
                (0.9 * err_norm.powf(-0.5)).clamp(0.2, 4.0)
            };
            if err_norm <= 1.0 {
                accepted += 1;
                t = if clipped { t_target } else { t + hh };
                y.copy_from_slice(&ynew);
                h = if clipped {
                    h.max(hh * factor)
                } else {
                    hh * factor
                };
            } else {
                rejected += 1;
                h = hh * factor;
            }
        }
        t = t_target;
        states.push(y.clone());
    }
    Ok(Solution {
        states,
        accepted,
        rejected,
    })
}

/// LU factorisation with partial pivoting of a row-major `n × n` matrix, in place.
pub(crate) fn lu_factor(a: &mut [f64], piv: &mut [usize], n: usize) -> KineticsResult<()> {
    for (k, pivot) in piv.iter_mut().enumerate().take(n) {
        let mut p = k;
        for i in k + 1..n {
            if a[i * n + k].abs() > a[p * n + k].abs() {
                p = i;
            }
        }
        if a[p * n + k] == 0.0 || !a[p * n + k].is_finite() {
            return Err(KineticsError::NotConverged("singular stage matrix"));
        }
        *pivot = p;
        if p != k {
            for j in 0..n {
                a.swap(k * n + j, p * n + j);
            }
        }
        for i in k + 1..n {
            let m = a[i * n + k] / a[k * n + k];
            a[i * n + k] = m;
            for j in k + 1..n {
                a[i * n + j] -= m * a[k * n + j];
            }
        }
    }
    Ok(())
}

/// Solves `A x = b` in place for a matrix factorised by [`lu_factor`].
pub(crate) fn lu_solve(lu: &[f64], piv: &[usize], b: &mut [f64], n: usize) {
    for (k, &p) in piv.iter().enumerate().take(n) {
        b.swap(k, p);
    }
    for i in 0..n {
        for j in 0..i {
            b[i] -= lu[i * n + j] * b[j];
        }
    }
    for i in (0..n).rev() {
        for j in i + 1..n {
            b[i] -= lu[i * n + j] * b[j];
        }
        b[i] /= lu[i * n + i];
    }
}
