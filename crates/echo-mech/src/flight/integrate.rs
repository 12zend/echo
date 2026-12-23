//! Adaptive fourth-order Runge–Kutta integration (step doubling) with event location.
//!
//! The state is a flat `Vec<f64>` internally; public functions convert from and
//! to typed flight states. A step of size `h` is compared with two steps of
//! size `h/2`. The difference divided by 15 estimates the local truncation error
//! of the two-half-step result (Richardson extrapolation for a fourth-order
//! method), and the step is accepted when the scaled error is at most one.
//!
//! The order of the fixed-step limit is four: the error of two half RK4 steps
//! is `O(h^5)` locally and `O(h^4)` globally.
//!
//! Terms: PH-03-005, PH-03-006, PH-03-044

use crate::flight::FlightError;

/// Relative and absolute error tolerances for adaptive stepping.
///
/// The scaled error for component `i` is
/// `|err_i| / (absolute + relative * max(|y_i|, |y_new_i|))`.
/// Both values are numerical tolerances (dimensionless) and must be positive
/// (relative may be zero when `absolute` is positive).
///
/// Terms: PH-03-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepTolerance {
    /// Relative tolerance.
    pub relative: f64,
    /// Absolute tolerance.
    pub absolute: f64,
}

impl StepTolerance {
    /// Creates a tolerance pair.
    ///
    /// Terms: PH-03-006
    #[inline]
    pub const fn new(relative: f64, absolute: f64) -> Self {
        Self { relative, absolute }
    }
}

impl Default for StepTolerance {
    fn default() -> Self {
        Self {
            relative: 1.0e-9,
            absolute: 1.0e-9,
        }
    }
}

/// Options controlling adaptive integration.
///
/// Terms: PH-03-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntegrationOptions {
    /// Local error tolerances.
    pub tolerance: StepTolerance,
    /// Optional upper bound on the step length (used for fixed-step convergence checks).
    pub max_step: Option<echo_core::units::Time>,
    /// Upper bound on accepted/rejected step attempts.
    pub max_steps: u32,
}

impl Default for IntegrationOptions {
    fn default() -> Self {
        Self {
            tolerance: StepTolerance::default(),
            max_step: None,
            max_steps: 1_000_000,
        }
    }
}

/// Result of integrating until a time or an event is reached.
///
/// Terms: PH-03-006
pub(crate) struct IntegrationOutcome {
    /// Absolute time (s).
    pub time: f64,
    /// Final numeric state.
    pub state: Vec<f64>,
    /// True when the event stopped the integration.
    pub event: bool,
}

type DerivativeFn<'a> = dyn Fn(f64, &[f64]) -> Result<Vec<f64>, FlightError> + 'a;
type EventFn<'a> = dyn Fn(f64, &[f64]) -> Result<f64, FlightError> + 'a;

fn add_scaled(y: &[f64], k: &[f64], scale: f64) -> Vec<f64> {
    y.iter().zip(k.iter()).map(|(a, b)| a + b * scale).collect()
}

fn checked_derivative(f: &DerivativeFn<'_>, t: f64, y: &[f64]) -> Result<Vec<f64>, FlightError> {
    let d = f(t, y)?;
    if d.len() != y.len() || d.iter().any(|v| !v.is_finite()) {
        return Err(FlightError::IntegrationFailed);
    }
    Ok(d)
}

/// One classical RK4 step from `(t, y)` over `h`.
pub(crate) fn rk4_step(
    f: &DerivativeFn<'_>,
    t: f64,
    y: &[f64],
    h: f64,
) -> Result<Vec<f64>, FlightError> {
    let k1 = checked_derivative(f, t, y)?;
    let y2 = add_scaled(y, &k1, 0.5 * h);
    let k2 = checked_derivative(f, t + 0.5 * h, &y2)?;
    let y3 = add_scaled(y, &k2, 0.5 * h);
    let k3 = checked_derivative(f, t + 0.5 * h, &y3)?;
    let y4 = add_scaled(y, &k3, h);
    let k4 = checked_derivative(f, t + h, &y4)?;
    let mut out = Vec::with_capacity(y.len());
    for i in 0..y.len() {
        out.push(y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
    }
    Ok(out)
}

fn rk4_doubled(
    f: &DerivativeFn<'_>,
    t: f64,
    y: &[f64],
    h: f64,
) -> Result<(Vec<f64>, Vec<f64>), FlightError> {
    let full = rk4_step(f, t, y, h)?;
    let half = rk4_step(f, t, y, 0.5 * h)?;
    let two_half = rk4_step(f, t + 0.5 * h, &half, 0.5 * h)?;
    Ok((two_half, full))
}

fn scaled_error(y_new: &[f64], y_old: &[f64], diff: &[f64], tol: StepTolerance) -> f64 {
    let mut worst = 0.0_f64;
    for i in 0..y_new.len() {
        let scale = tol.absolute + tol.relative * y_new[i].abs().max(y_old[i].abs());
        let e = diff[i].abs() / scale;
        if e > worst {
            worst = e;
        }
    }
    worst
}

fn validate_tolerance(tol: StepTolerance) -> Result<(), FlightError> {
    let ok = tol.relative.is_finite()
        && tol.absolute.is_finite()
        && tol.relative >= 0.0
        && tol.absolute > 0.0
        && (tol.relative > 0.0 || tol.absolute > 0.0);
    if !ok {
        return Err(FlightError::InvalidArgument(
            "integration tolerances must be finite and non-negative with positive scale",
        ));
    }
    Ok(())
}

fn fixed_substeps(
    f: &DerivativeFn<'_>,
    t0: f64,
    y0: &[f64],
    dt: f64,
    substeps: u32,
) -> Result<Vec<f64>, FlightError> {
    let mut y = y0.to_vec();
    if substeps == 0 || dt == 0.0 {
        return Ok(y);
    }
    let h = dt / f64::from(substeps);
    let mut t = t0;
    for _ in 0..substeps {
        y = rk4_step(f, t, &y, h)?;
        t += h;
    }
    Ok(y)
}

/// Integrates from `t0` to `t1`, stopping at the first sign change of `event`
/// from positive (or zero) to non-positive. If `event` is already non-positive
/// at `t0`, the event is reported at `t0`.
///
/// `event` returns a signed value; the flight module uses `z - ground_height`.
pub(crate) fn integrate_until(
    f: &DerivativeFn<'_>,
    event: &EventFn<'_>,
    t0: f64,
    t1: f64,
    y0: &[f64],
    opts: &IntegrationOptions,
) -> Result<IntegrationOutcome, FlightError> {
    if !t0.is_finite() || !t1.is_finite() || t1 < t0 {
        return Err(FlightError::InvalidArgument(
            "integration times must be finite with t1 >= t0",
        ));
    }
    validate_tolerance(opts.tolerance)?;
    if opts.max_steps == 0 {
        return Err(FlightError::InvalidArgument("max_steps must be at least 1"));
    }
    if let Some(max_step) = opts.max_step
        && (!max_step.value().is_finite() || max_step.value() <= 0.0)
    {
        return Err(FlightError::InvalidArgument(
            "max_step must be positive and finite",
        ));
    }
    if y0.is_empty() || y0.iter().any(|v| !v.is_finite()) {
        return Err(FlightError::InvalidArgument(
            "initial state must be non-empty and finite",
        ));
    }

    let mut t = t0;
    let mut y = y0.to_vec();
    let mut event_prev = event(t0, y0)?;
    if event_prev == 0.0 && t1 > t0 {
        // The start lies on the event surface, e.g. a launch from the ground. Probe a short step
        // to see whether the trajectory leaves the surface on the positive side.
        let probe = rk4_step(f, t0, y0, 1.0e-6 * (t1 - t0).min(1.0))?;
        event_prev = event(t0, &probe)?;
    }
    if event_prev <= 0.0 {
        return Ok(IntegrationOutcome {
            time: t0,
            state: y0.to_vec(),
            event: true,
        });
    }

    let total_span = t1 - t0;
    if total_span == 0.0 {
        return Ok(IntegrationOutcome {
            time: t1,
            state: y0.to_vec(),
            event: false,
        });
    }

    let max_step = opts.max_step.map(|s| s.value());
    let mut h = total_span.min(0.1);
    if let Some(ms) = max_step {
        h = h.min(ms);
    }
    if h <= 0.0 || !h.is_finite() {
        return Err(FlightError::IntegrationFailed);
    }

    let mut steps = 0_u32;
    while t < t1 {
        if steps >= opts.max_steps {
            return Err(FlightError::StepLimitExceeded);
        }
        steps += 1;

        let remaining = t1 - t;
        let mut step = h.min(remaining);
        if let Some(ms) = max_step {
            step = step.min(ms);
        }
        if step <= 0.0 || !step.is_finite() {
            return Err(FlightError::IntegrationFailed);
        }

        let (two_half, full) = rk4_doubled(f, t, &y, step)?;
        let diff: Vec<f64> = two_half
            .iter()
            .zip(full.iter())
            .map(|(a, b)| (a - b) / 15.0)
            .collect();
        let err = scaled_error(&two_half, &y, &diff, opts.tolerance);

        if !err.is_finite() {
            return Err(FlightError::IntegrationFailed);
        }
        if err > 1.0 {
            let factor = (0.9 * err.powf(-0.2)).clamp(0.2, 0.9);
            h = step * factor;
            let floor = 1.0e-15 * total_span.max(1.0);
            if h < floor {
                return Err(FlightError::StepSizeUnderflow);
            }
            continue;
        }

        let t_new = t + step;
        let event_new = event(t_new, &two_half)?;
        if !event_new.is_finite() {
            return Err(FlightError::IntegrationFailed);
        }

        if event_new <= 0.0 && event_prev > 0.0 {
            let (time, state) = refine_event(f, event, t, &y, step)?;
            return Ok(IntegrationOutcome {
                time,
                state,
                event: true,
            });
        }

        t = t_new;
        y = two_half;
        event_prev = event_new;

        let factor = if err == 0.0 {
            5.0
        } else {
            (0.9 * err.powf(-0.2)).clamp(0.2, 5.0)
        };
        h = step * factor;
        if let Some(ms) = max_step {
            h = h.min(ms);
        }
        if t >= t1 || (t1 - t) <= 1.0e-14 * total_span.max(1.0) {
            // Snap to the endpoint to avoid an extra tiny step from round-off.
            if event_prev > 0.0 && t < t1 {
                let final_step = t1 - t;
                if final_step > 0.0 {
                    let (two_half_final, _) = rk4_doubled(f, t, &y, final_step)?;
                    let event_final = event(t1, &two_half_final)?;
                    if !event_final.is_finite() {
                        return Err(FlightError::IntegrationFailed);
                    }
                    if event_final <= 0.0 {
                        let (time, state) = refine_event(f, event, t, &y, final_step)?;
                        return Ok(IntegrationOutcome {
                            time,
                            state,
                            event: true,
                        });
                    }
                    y = two_half_final;
                }
            }
            return Ok(IntegrationOutcome {
                time: t1,
                state: y,
                event: false,
            });
        }
    }

    Ok(IntegrationOutcome {
        time: t,
        state: y,
        event: false,
    })
}

fn refine_event(
    f: &DerivativeFn<'_>,
    event: &EventFn<'_>,
    t: f64,
    y: &[f64],
    step: f64,
) -> Result<(f64, Vec<f64>), FlightError> {
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let y_mid = fixed_substeps(f, t, y, mid * step, 8)?;
        let e_mid = event(t + mid * step, &y_mid)?;
        if !e_mid.is_finite() {
            return Err(FlightError::IntegrationFailed);
        }
        if e_mid <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let s = 0.5 * (lo + hi);
    let y_event = fixed_substeps(f, t, y, s * step, 8)?;
    Ok((t + s * step, y_event))
}

/// Integrates an ordinary differential equation without event detection.
///
/// `f(t, y)` is the time derivative of the numeric state `y`.
#[allow(dead_code)]
pub(crate) fn integrate_to_time(
    f: &DerivativeFn<'_>,
    t0: f64,
    t1: f64,
    y0: &[f64],
    opts: &IntegrationOptions,
) -> Result<Vec<f64>, FlightError> {
    let never_event = |_t: f64, _y: &[f64]| -> Result<f64, FlightError> { Ok(1.0) };
    let out = integrate_until(f, &never_event, t0, t1, y0, opts)?;
    Ok(out.state)
}
