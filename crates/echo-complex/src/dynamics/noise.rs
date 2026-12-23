//! Noise-driven escape from a double-well potential: Kramers' rate and
//! Euler–Maruyama integration.
//!
//! Potential `V(x) = −a x² / 2 + b x⁴ / 4` with `a, b > 0`, dimensionless state
//! `x` and noise intensity `D` (the stationary density is proportional to
//! `exp(−V / D)`).
//!
//! Terms: PH-19-021, PH-19-023

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Time};

use super::DynamicsError;

/// A standard normal variate derived from `Rng` (Box–Muller).
///
/// Uses the uniform draws at `dimension` and `dimension + 1` for the given
/// `(pixel, sample_index)`. Deterministic for a given seed/stream/work item.
///
/// Terms: PH-19-021
pub fn standard_normal(rng: &Rng, pixel: u32, sample_index: u32, dimension: u32) -> f64 {
    let u1 = 1.0 - rng.uniform_f64(pixel, sample_index, dimension);
    let d2 = dimension.wrapping_add(1);
    let u2 = rng.uniform_f64(pixel, sample_index, d2);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}

/// Symmetric double-well potential `V(x) = −a x²/2 + b x⁴/4`.
///
/// The coefficients are model parameters supplied by the caller; no physical
/// default is baked in. With `a = b = 1` the minima are at `±1` and the barrier
/// height is `1/4`.
///
/// Terms: PH-19-021, PH-19-023
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DoubleWell {
    /// Quadratic coefficient `a > 0`.
    pub a: Dimensionless,
    /// Quartic coefficient `b > 0`.
    pub b: Dimensionless,
}

/// Settings for a Monte Carlo escape-time experiment.
///
/// Terms: PH-19-021
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EscapeSettings {
    /// Starting position in one well (left of `absorbing_x`).
    pub initial_x: Dimensionless,
    /// Absorbing boundary between the wells.
    pub absorbing_x: Dimensionless,
    /// Time step.
    pub dt: Time,
    /// Noise intensity `D`.
    pub noise_intensity: Dimensionless,
    /// Maximum simulated time per trial.
    pub max_time: Time,
    /// Number of independent trials.
    pub trials: u32,
    /// Seed of the counter-based generator.
    pub seed: u64,
}

/// Result of a Monte Carlo first-passage measurement with Euler–Maruyama.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EscapeMeasurement {
    /// Mean first-passage time over trials that crossed before `max_time`.
    pub mean_time: Time,
    /// Number of trials that reached the absorbing boundary.
    pub completed: u32,
    /// Number of trials truncated at `max_time`.
    pub censored: u32,
}

impl DoubleWell {
    /// Creates the potential, rejecting non-positive `a` or `b`.
    ///
    /// Terms: PH-19-021
    pub fn new(a: Dimensionless, b: Dimensionless) -> Result<Self, DynamicsError> {
        if a.value().is_nan() || a.value() <= 0.0 || b.value().is_nan() || b.value() <= 0.0 {
            return Err(DynamicsError::NonPositiveParameter);
        }
        Ok(Self { a, b })
    }

    /// Potential energy `V(x)`.
    ///
    /// Terms: PH-19-021
    pub fn potential(&self, x: Dimensionless) -> Dimensionless {
        let xv = x.value();
        let (a, b) = (self.a.value(), self.b.value());
        Dimensionless::new(-0.5 * a * xv * xv + 0.25 * b * xv * xv * xv * xv)
    }

    /// Deterministic force `−V'(x) = a x − b x³`.
    ///
    /// Terms: PH-19-021
    pub fn force(&self, x: Dimensionless) -> Dimensionless {
        let xv = x.value();
        let (a, b) = (self.a.value(), self.b.value());
        Dimensionless::new(a * xv - b * xv * xv * xv)
    }

    /// Position of the positive minimum `√(a / b)`.
    ///
    /// Terms: PH-19-023
    pub fn minimum_position(&self) -> Dimensionless {
        Dimensionless::new((self.a.value() / self.b.value()).sqrt())
    }

    /// Barrier height `ΔV = V(0) − V(x_min) = a² / (4 b)`.
    ///
    /// Terms: PH-19-021
    pub fn barrier_height(&self) -> Dimensionless {
        let a = self.a.value();
        let b = self.b.value();
        Dimensionless::new(a * a / (4.0 * b))
    }

    /// Overdamped Kramers escape rate for noise intensity `D > 0`:
    ///
    /// `r_K = √(|V''(x_min)| V''(x_max)) / (2π) · exp(−ΔV / D)`
    ///
    /// with `V''(x_min) = 2a` and `|V''(0)| = a`, i.e.
    /// `r_K = a / (√2 π) · exp(−a² / (4 b D))` for mobility one.
    /// Kramers, Physica 7, 284 (1940). Valid for `D ≪ ΔV`.
    ///
    /// Terms: PH-19-021
    pub fn kramers_escape_rate(
        &self,
        noise_intensity: Dimensionless,
    ) -> Result<Dimensionless, DynamicsError> {
        let d = noise_intensity.value();
        if d.is_nan() || d <= 0.0 {
            return Err(DynamicsError::NonPositiveParameter);
        }
        let a = self.a.value();
        let barrier = self.barrier_height().value();
        let prefactor = (2.0 * a * a).sqrt() / (2.0 * std::f64::consts::PI);
        Ok(Dimensionless::new(prefactor * (-barrier / d).exp()))
    }

    /// One Euler–Maruyama step with a caller-supplied standard normal variate:
    ///
    /// `x_{n+1} = x_n + (−V'(x_n)) Δt + √(2 D Δt) ξ`.
    ///
    /// Terms: PH-19-021
    pub fn euler_maruyama_step(
        &self,
        x: Dimensionless,
        dt: Time,
        noise_intensity: Dimensionless,
        standard_normal: f64,
    ) -> Result<Dimensionless, DynamicsError> {
        let dtv = dt.value();
        let d = noise_intensity.value();
        if dtv.is_nan() || dtv <= 0.0 || d.is_nan() || d < 0.0 || !standard_normal.is_finite() {
            return Err(DynamicsError::NonPositiveParameter);
        }
        let drift = self.force(x).value();
        Ok(Dimensionless::new(
            x.value() + drift * dtv + (2.0 * d * dtv).sqrt() * standard_normal,
        ))
    }

    /// Monte Carlo mean first-passage time from the starting point to the
    /// absorbing level given by `settings`.
    ///
    /// Each trial uses the counter-based generator with `settings.seed`, a
    /// distinct pixel per trial and `sample_index` equal to the step, so the
    /// result does not depend on evaluation order or thread count. Trials that
    /// do not reach the boundary within `max_time` are counted as `censored`
    /// and excluded from the mean.
    ///
    /// Terms: PH-19-021
    pub fn measure_escape_time(
        &self,
        settings: &EscapeSettings,
    ) -> Result<EscapeMeasurement, DynamicsError> {
        let EscapeSettings {
            initial_x,
            absorbing_x,
            dt,
            noise_intensity,
            max_time,
            trials,
            seed,
        } = *settings;
        let dtv = dt.value();
        let max_t = max_time.value();
        if trials == 0 {
            return Err(DynamicsError::OutOfRange);
        }
        if dtv.is_nan()
            || dtv <= 0.0
            || max_t.is_nan()
            || max_t <= 0.0
            || noise_intensity.value().is_nan()
            || noise_intensity.value() <= 0.0
        {
            return Err(DynamicsError::NonPositiveParameter);
        }
        if initial_x.value() >= absorbing_x.value() {
            return Err(DynamicsError::OutOfRange);
        }
        let max_steps = (max_t / dtv).floor() as usize;
        if max_steps == 0 || max_steps > u32::MAX as usize {
            return Err(DynamicsError::OutOfRange);
        }
        let rng = Rng::new(seed, 0);
        let mut sum = 0.0_f64;
        let mut completed = 0_u32;
        let mut censored = 0_u32;
        for trial in 0..trials {
            let mut x = initial_x;
            let mut exited = false;
            for step in 0..max_steps {
                let xi = standard_normal(&rng, trial, step as u32, 0);
                x = self.euler_maruyama_step(x, dt, noise_intensity, xi)?;
                if x.value() >= absorbing_x.value() {
                    sum += (step as f64 + 1.0) * dtv;
                    completed += 1;
                    exited = true;
                    break;
                }
            }
            if !exited {
                censored += 1;
            }
        }
        if completed == 0 {
            return Err(DynamicsError::DidNotConverge);
        }
        Ok(EscapeMeasurement {
            mean_time: Time::new(sum / completed as f64),
            completed,
            censored,
        })
    }
}
