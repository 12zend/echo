//! One-dimensional maps: the logistic map, its Lyapunov exponent and
//! period-doubling cascade, and Pomeau–Manneville type-I intermittency.
//!
//! Terms: PH-19-002, PH-19-003, PH-19-027, PH-19-028, PH-19-029

use echo_core::units::{Dimensionless, Time};

use super::DynamicsError;

/// Feigenbaum universal spacing ratio `δ` for unimodal maps.
///
/// Value: Feigenbaum, J. Stat. Phys. 19, 25 (1978); standard digits
/// `4.669201609102990...`.
///
/// Terms: PH-19-028
pub const FEIGENBAUM_DELTA: f64 = 4.669_201_609_102_99;

/// Iterates the logistic map once: `x -> r x (1 − x)`.
///
/// The map is bounded on `[0, 1]` for `0 ≤ r ≤ 4`; values outside that range
/// are accepted as raw arithmetic because callers may be tracing a scan.
///
/// Terms: PH-19-002, PH-19-028
pub fn logistic_map(r: Dimensionless, x: Dimensionless) -> Dimensionless {
    let (r, x) = (r.value(), x.value());
    Dimensionless::new(r * x * (1.0 - x))
}

/// Multiplier `f'(x) = r (1 − 2x)` of the logistic map.
///
/// Terms: PH-19-002, PH-19-028
pub fn logistic_multiplier(r: Dimensionless, x: Dimensionless) -> Dimensionless {
    Dimensionless::new(r.value() * (1.0 - 2.0 * x.value()))
}

/// Lyapunov exponent of the logistic map at parameter `r`, starting from `x0`.
///
/// `λ = (1 / steps) Σ ln |r (1 − 2 x_n)|` over `steps` iterates after `transient`
/// discarded steps. At `r = 4` the exact invariant-density result is `ln 2`
/// (Ulam & von Neumann 1947; the card PH-19-002 quotes `ln 2`).
///
/// Returns `OutOfRange` if `steps == 0` or if the orbit lands exactly on the
/// critical point `x = 1/2` (where the derivative vanishes and the log diverges).
///
/// Terms: PH-19-002, PH-19-003
pub fn logistic_lyapunov(
    r: Dimensionless,
    x0: Dimensionless,
    transient: usize,
    steps: usize,
) -> Result<Dimensionless, DynamicsError> {
    if steps == 0
        || r.value().is_nan()
        || r.value() <= 0.0
        || x0.value().is_nan()
        || x0.value() <= 0.0
        || x0.value() >= 1.0
    {
        return Err(DynamicsError::OutOfRange);
    }
    let (rv, mut x) = (r.value(), x0.value());
    for _ in 0..transient {
        x = rv * x * (1.0 - x);
    }
    let mut sum = 0.0_f64;
    for _ in 0..steps {
        let d = (rv * (1.0 - 2.0 * x)).abs();
        if d.is_nan() || d <= 0.0 || !d.is_finite() {
            return Err(DynamicsError::OutOfRange);
        }
        sum += d.ln();
        x = rv * x * (1.0 - x);
        if !x.is_finite() {
            return Err(DynamicsError::OutOfRange);
        }
    }
    Ok(Dimensionless::new(sum / steps as f64))
}

/// A periodic point of the logistic map and the multiplier of `f^period`.
///
/// Terms: PH-19-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeriodicOrbit {
    /// One point of the period-`period` cycle.
    pub point: Dimensionless,
    /// Derivative `(f^period)'(point)`; `|multiplier| < 1` is stable.
    pub multiplier: Dimensionless,
}

/// Solves `f^period(x) = x` by Newton's method starting from `initial_guess`.
///
/// `period` must be at least 1. The returned multiplier is the derivative of
/// the composed map along the orbit. Starting exactly on a fixed point of lower
/// period returns that lower-period root (useful for continuation away from a
/// bifurcation only when the guess is off the old orbit).
///
/// Terms: PH-19-028
pub fn logistic_periodic_orbit(
    r: Dimensionless,
    period: u32,
    initial_guess: Dimensionless,
) -> Result<PeriodicOrbit, DynamicsError> {
    if period == 0 {
        return Err(DynamicsError::OutOfRange);
    }
    let rv = r.value();
    let mut x = initial_guess.value();
    if !x.is_finite() {
        return Err(DynamicsError::OutOfRange);
    }
    for _ in 0..120 {
        let (y, mult) = iterate_with_multiplier(rv, period, x);
        let g = y - x;
        let dg = mult - 1.0;
        if dg.abs() < 1.0e-14 || !dg.is_finite() {
            return Err(DynamicsError::DidNotConverge);
        }
        let dx = g / dg;
        x -= dx;
        if x.abs() > 1.0e6 || !x.is_finite() {
            return Err(DynamicsError::DidNotConverge);
        }
        if dx.abs() < 1.0e-14 && g.abs() < 1.0e-13 {
            let (_, multiplier) = iterate_with_multiplier(rv, period, x);
            return Ok(PeriodicOrbit {
                point: Dimensionless::new(x),
                multiplier: Dimensionless::new(multiplier),
            });
        }
    }
    Err(DynamicsError::DidNotConverge)
}

fn iterate_with_multiplier(r: f64, period: u32, x: f64) -> (f64, f64) {
    let mut y = x;
    let mut mult = 1.0_f64;
    for _ in 0..period {
        mult *= r * (1.0 - 2.0 * y);
        y = r * y * (1.0 - y);
    }
    (y, mult)
}

/// A period-doubling bifurcation of the logistic map.
///
/// Terms: PH-19-028
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogisticBifurcation {
    /// Order `n`: the orbit of period `2^(n−1)` loses stability at `r_n`.
    pub order: u32,
    /// Bifurcation parameter `r_n`.
    pub parameter: Dimensionless,
    /// One point of the orbit of period `2^(n−1)` at `r_n`.
    pub orbit_point: Dimensionless,
    /// Multiplier at the bifurcation (`−1`, up to solver tolerance).
    pub multiplier: Dimensionless,
}

/// Analytic first two period-doubling parameters: `r_1 = 3`, `r_2 = 1 + √6`.
///
/// `r_1` follows from the fixed point `x* = 1 − 1/r` having derivative `2 − r = −1`.
/// `r_2` follows from `f²(x) = x` excluding `x*` and setting `(f²)'(x) = −1`.
///
/// Terms: PH-19-028
pub fn logistic_period_doubling_analytic(order: u32) -> Option<Dimensionless> {
    match order {
        1 => Some(Dimensionless::new(3.0)),
        2 => Some(Dimensionless::new(1.0 + 6.0_f64.sqrt())),
        _ => None,
    }
}

/// Numerical period-doubling parameters `r_1 … r_max_order` of the logistic map.
///
/// Each `r_n` is the parameter where the period-`2^(n−1)` orbit has multiplier
/// `−1`. Orbits are continued by Newton iteration on `f^p(x) = x` as `r` is
/// swept, then the sign change of `multiplier + 1` is bracketed by bisection.
/// The search window uses the previous spacing scaled by the Feigenbaum ratio
/// only to choose a bracket; the returned root is independent of that guess.
///
/// Terms: PH-19-028
pub fn logistic_bifurcation_sequence(
    max_order: u32,
) -> Result<Vec<LogisticBifurcation>, DynamicsError> {
    if max_order == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(max_order as usize);
    for order in 1..=max_order {
        if order == 1 {
            out.push(first_period_doubling()?);
            continue;
        }
        let prev = out[out.len() - 1];
        let d_prev = if order == 2 {
            0.45_f64
        } else {
            let prev_prev = out[out.len() - 2];
            prev.parameter.value() - prev_prev.parameter.value()
        };
        let predicted = if order == 2 {
            d_prev
        } else {
            d_prev / FEIGENBAUM_DELTA
        };
        out.push(next_period_doubling(order, prev, predicted)?);
    }
    Ok(out)
}

fn first_period_doubling() -> Result<LogisticBifurcation, DynamicsError> {
    let period = 1_u32;
    let mut lo_r = 2.5_f64;
    let mut hi_r = 3.1_f64;
    let mut lo =
        logistic_periodic_orbit(Dimensionless::new(lo_r), period, Dimensionless::new(0.5))?;
    let mut hi =
        logistic_periodic_orbit(Dimensionless::new(hi_r), period, Dimensionless::new(0.7))?;
    if lo.multiplier.value() + 1.0 <= 0.0 || hi.multiplier.value() + 1.0 > 0.0 {
        return Err(DynamicsError::OutOfRange);
    }
    for _ in 0..90 {
        let mid_r = 0.5 * (lo_r + hi_r);
        let guess = if mid_r - lo_r < hi_r - mid_r {
            lo.point
        } else {
            hi.point
        };
        let mid = logistic_periodic_orbit(Dimensionless::new(mid_r), period, guess)?;
        if mid.multiplier.value() + 1.0 > 0.0 {
            lo_r = mid_r;
            lo = mid;
        } else {
            hi_r = mid_r;
            hi = mid;
        }
        if hi_r - lo_r < 1.0e-14 {
            break;
        }
    }
    let point = 0.5 * (lo.point.value() + hi.point.value());
    let mult = 0.5 * (lo.multiplier.value() + hi.multiplier.value());
    Ok(LogisticBifurcation {
        order: 1,
        parameter: Dimensionless::new(0.5 * (lo_r + hi_r)),
        orbit_point: Dimensionless::new(point),
        multiplier: Dimensionless::new(mult),
    })
}

fn next_period_doubling(
    order: u32,
    prev: LogisticBifurcation,
    predicted_spacing: f64,
) -> Result<LogisticBifurcation, DynamicsError> {
    let period = 1_u32 << (order - 1);
    let r_prev = prev.parameter.value();
    let spacing = predicted_spacing.max(1.0e-8);
    let r_start = r_prev + 0.2 * spacing;

    // Warm up on the attracting period-p cycle just after its birth.
    let mut x = 0.3_f64;
    let mut iter = 0_usize;
    while iter < 4000 {
        for _ in 0..period {
            x = r_start * x * (1.0 - x);
        }
        iter += 1;
        if iter > 200 {
            // Good enough; Newton below performs the refinement.
            break;
        }
    }
    let start_orbit =
        logistic_periodic_orbit(Dimensionless::new(r_start), period, Dimensionless::new(x))?;
    if start_orbit.multiplier.value() + 1.0 <= 0.0 {
        return Err(DynamicsError::DidNotConverge);
    }

    let step = spacing / 20.0;
    let mut lo_r = r_start;
    let mut lo = start_orbit;
    let max_steps = 128_usize;
    let mut hi: Option<(f64, PeriodicOrbit)> = None;
    for _ in 0..max_steps {
        let r = lo_r + step;
        let orbit = logistic_periodic_orbit(Dimensionless::new(r), period, lo.point)?;
        if orbit.multiplier.value() + 1.0 <= 0.0 {
            hi = Some((r, orbit));
            break;
        }
        lo_r = r;
        lo = orbit;
    }
    let (mut hi_r, mut hi) = hi.ok_or(DynamicsError::DidNotConverge)?;

    for _ in 0..90 {
        let mid_r = 0.5 * (lo_r + hi_r);
        if hi_r - lo_r < 1.0e-14 {
            break;
        }
        let guess = if mid_r - lo_r < hi_r - mid_r {
            lo.point
        } else {
            hi.point
        };
        let mid = logistic_periodic_orbit(Dimensionless::new(mid_r), period, guess)?;
        if mid.multiplier.value() + 1.0 > 0.0 {
            lo_r = mid_r;
            lo = mid;
        } else {
            hi_r = mid_r;
            hi = mid;
        }
    }
    let point = 0.5 * (lo.point.value() + hi.point.value());
    let mult = 0.5 * (lo.multiplier.value() + hi.multiplier.value());
    Ok(LogisticBifurcation {
        order,
        parameter: Dimensionless::new(0.5 * (lo_r + hi_r)),
        orbit_point: Dimensionless::new(point),
        multiplier: Dimensionless::new(mult),
    })
}

/// Ratios `d_n / d_{n+1}` of successive bifurcation intervals from a sequence
/// of bifurcation parameters.
///
/// For the logistic map these converge to [`FEIGENBAUM_DELTA`].
///
/// Terms: PH-19-028
pub fn feigenbaum_ratios(
    parameters: &[Dimensionless],
) -> Result<Vec<Dimensionless>, DynamicsError> {
    if parameters.len() < 3 {
        return Err(DynamicsError::OutOfRange);
    }
    let mut spacings = Vec::with_capacity(parameters.len() - 1);
    for w in parameters.windows(2) {
        spacings.push(w[1].value() - w[0].value());
    }
    let mut ratios = Vec::with_capacity(spacings.len() - 1);
    for w in spacings.windows(2) {
        if w[1] == 0.0 {
            return Err(DynamicsError::OutOfRange);
        }
        ratios.push(Dimensionless::new(w[0] / w[1]));
    }
    Ok(ratios)
}

/// Analytic laminar time of the type-I intermittency normal form
/// `dx/dt = ε + x²` from `x = −L` to `x = +L`:
///
/// `τ = (2 / √ε) arctan(L / √ε)  →  π / √ε` as `L / √ε → ∞`.
///
/// This is the integral `∫_{−L}^{L} dx / (ε + x²)`.
/// Pomeau & Manneville, Commun. Math. Phys. 74, 189 (1980).
///
/// Terms: PH-19-029
pub fn intermittency_normal_form_time(
    epsilon: Dimensionless,
    half_width: Dimensionless,
) -> Result<Time, DynamicsError> {
    let (eps, width) = (epsilon.value(), half_width.value());
    if eps.is_nan() || eps <= 0.0 || width.is_nan() || width <= 0.0 {
        return Err(DynamicsError::NonPositiveParameter);
    }
    let s = eps.sqrt();
    Ok(Time::new(2.0 / s * (width / s).atan()))
}

/// Numerically integrates `dx/dt = ε + x²` from `x = −L` to `x = +L` by RK4,
/// locating the crossing with cubic Hermite interpolation.
///
/// This is an independent check on [`intermittency_normal_form_time`]: the
/// integration error is `O(dt⁴)` and the crossing is located without using the
/// arctangent formula.
///
/// Terms: PH-19-029
pub fn intermittency_normal_form_time_numerical(
    epsilon: Dimensionless,
    half_width: Dimensionless,
    dt: Time,
    max_time: Time,
) -> Result<Time, DynamicsError> {
    let (eps, width) = (epsilon.value(), half_width.value());
    let dtv = dt.value();
    if eps.is_nan() || eps <= 0.0 || width.is_nan() || width <= 0.0 {
        return Err(DynamicsError::NonPositiveParameter);
    }
    if dtv.is_nan() || dtv <= 0.0 || max_time.value().is_nan() || max_time.value() <= 0.0 {
        return Err(DynamicsError::NonPositiveParameter);
    }
    let rhs = |x: f64| eps + x * x;
    let mut x = -width;
    let max_steps = (max_time.value() / dtv).ceil() as usize + 1;
    for step in 0..max_steps {
        let t = step as f64 * dtv;
        let k1 = rhs(x);
        let k2 = rhs(x + 0.5 * dtv * k1);
        let k3 = rhs(x + 0.5 * dtv * k2);
        let k4 = rhs(x + dtv * k3);
        let next = x + dtv / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if next >= width {
            // Refine the crossing time by bisection on a fractional RK4 step.
            let g0 = x - width;
            let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                let h = mid * dtv;
                let trial = rk4_step_scalar(&rhs, x, h);
                let gm = trial - width;
                if (gm < 0.0) == (g0 < 0.0) && gm != 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let s = 0.5 * (lo + hi);
            return Ok(Time::new(t + s * dtv));
        }
        x = next;
    }
    Err(DynamicsError::StepLimitReached)
}

fn rk4_step_scalar(rhs: &impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    let k1 = rhs(x);
    let k2 = rhs(x + 0.5 * h * k1);
    let k3 = rhs(x + 0.5 * h * k2);
    let k4 = rhs(x + h * k3);
    x + h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
}

/// The Pomeau–Manneville type-I intermittency map
/// `x_{n+1} = x_n + x_n² + ε` with reinjection at `±L` (`0 < L ≤ 1`).
///
/// A laminar episode starts when the map wraps from `+L` to `−L + O(ε)` and
/// ends at the next wrap; the laminar length is the number of iterates in the
/// episode. As `ε → 0` the mean length scales as `ε^{-1/2}` with leading
/// coefficient `π` (Pomeau & Manneville 1980).
///
/// Terms: PH-19-029
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IntermittencyMap {
    /// Control parameter `ε > 0` above the saddle-node.
    pub epsilon: Dimensionless,
    /// Half width `L` of the reinjection interval, `0 < L ≤ 1`.
    pub half_width: Dimensionless,
}

impl IntermittencyMap {
    /// Creates the map, validating `ε > 0` and `0 < L ≤ 1`.
    ///
    /// Terms: PH-19-029
    pub fn new(epsilon: Dimensionless, half_width: Dimensionless) -> Result<Self, DynamicsError> {
        let (eps, l) = (epsilon.value(), half_width.value());
        if eps.is_nan() || eps <= 0.0 || l.is_nan() || l <= 0.0 || l > 1.0 {
            return Err(DynamicsError::OutOfRange);
        }
        Ok(Self {
            epsilon,
            half_width,
        })
    }

    /// One iterate with wrapping at `±half_width`.
    ///
    /// Returns the new state; `wrapped` is true when the laminar episode ends.
    ///
    /// Terms: PH-19-029
    pub fn next(&self, x: Dimensionless) -> (Dimensionless, bool) {
        let eps = self.epsilon.value();
        let l = self.half_width.value();
        let mut y = x.value() + x.value() * x.value() + eps;
        let mut wrapped = false;
        while y >= l {
            y -= 2.0 * l;
            wrapped = true;
        }
        while y < -l {
            y += 2.0 * l;
        }
        (Dimensionless::new(y), wrapped)
    }

    /// Mean laminar length over `episodes` wrapped episodes, after discarding
    /// `warmup` episodes. Deterministic for a given `initial_x`.
    ///
    /// Terms: PH-19-029
    pub fn mean_laminar_length(
        &self,
        initial_x: Dimensionless,
        warmup: usize,
        episodes: usize,
    ) -> Result<Dimensionless, DynamicsError> {
        if episodes == 0 {
            return Err(DynamicsError::OutOfRange);
        }
        let mut x = initial_x;
        let mut count = 0_usize;
        let mut length = 0_usize;
        let mut sum = 0.0_f64;
        let mut collected = 0_usize;
        let max_iter = 100_000_000_usize;
        let mut iter = 0_usize;
        while collected < episodes {
            if iter >= max_iter {
                return Err(DynamicsError::StepLimitReached);
            }
            iter += 1;
            let (next, wrapped) = self.next(x);
            x = next;
            length += 1;
            if wrapped {
                if count >= warmup {
                    sum += length as f64;
                    collected += 1;
                }
                count += 1;
                length = 0;
            }
        }
        Ok(Dimensionless::new(sum / episodes as f64))
    }
}
