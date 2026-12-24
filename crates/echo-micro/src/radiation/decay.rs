//! Radioactive decay and half-life (PH-02-023, PH-02-047).
//!
//! Single-species exponential decay: `dN/dt = -λ N`, `λ = ln 2 / T½`.
//! The T1 model samples one exponential decay time per nucleus from the
//! inverse exponential distribution using the counter-based generator.
//!
//! Terms: PH-02-023, PH-02-047

use echo_core::rng::Rng;
use echo_core::units::Time;

/// Seconds in one Julian year (365.25 days), used to convert the card values.
///
/// Terms: PH-02-023, PH-02-047
pub const SECONDS_PER_YEAR: f64 = 365.25 * 86_400.0;

/// Decay constant `λ = ln 2 / T½` in s^-1.
///
/// Terms: PH-02-023, PH-02-047
pub fn decay_constant(half_life: Time) -> f64 {
    std::f64::consts::LN_2 / half_life.value()
}

/// Half-life `T½ = ln 2 / λ` from a decay constant in s^-1.
///
/// Terms: PH-02-047
pub fn half_life_from_constant(lambda: f64) -> Time {
    Time::new(std::f64::consts::LN_2 / lambda)
}

/// Analytic remaining nuclei `N(t) = N0 exp(-λ t)` (T0).
///
/// Terms: PH-02-023, PH-02-047
pub fn remaining_analytic(initial: f64, lambda: f64, t: Time) -> f64 {
    initial * (-lambda * t.value()).exp()
}

/// Activity `A = λ N` in becquerel (decays per second).
///
/// Terms: PH-02-023, PH-02-047
pub fn activity_bq(nuclei: f64, lambda: f64) -> f64 {
    lambda * nuclei
}

/// Samples one decay time per nucleus from `P(t) = λ exp(-λ t)`.
///
/// The inverse transform is `t = -ln(1 - u) / λ` with `u` uniform in `[0, 1)`.
/// `pixel` indexes the nucleus, so the result is independent of evaluation order.
///
/// Terms: PH-02-023, PH-02-047
pub fn sample_decay_times(initial: u32, lambda: f64, seed: u64) -> Vec<Time> {
    let rng = Rng::new(seed, 0x4445_4341); // "DECA"
    (0..initial)
        .map(|i| {
            let u = rng.uniform_f64(i, 0, 0);
            Time::new(-(1.0 - u).ln() / lambda)
        })
        .collect()
}

/// Number of sampled nuclei still present at time `t` (sample times `>= t` survived).
///
/// Terms: PH-02-023, PH-02-047
pub fn survivors_at(times: &[Time], t: Time) -> u32 {
    let cut = t.value();
    times.iter().filter(|time| time.value() > cut).count() as u32
}

/// Mean of sampled decay times (s).
///
/// Terms: PH-02-047
pub fn mean_time(times: &[Time]) -> Time {
    if times.is_empty() {
        return Time::new(0.0);
    }
    let sum: f64 = times.iter().map(|t| t.value()).sum();
    Time::new(sum / times.len() as f64)
}

/// Integrates `dN/dt = -λ N` with classical RK4 on `steps` equal steps.
///
/// This is a separate numerical method used to check the closed-form solution.
///
/// Terms: PH-02-047
pub fn remaining_rk4(initial: f64, lambda: f64, t: Time, steps: usize) -> f64 {
    let n = steps.max(1);
    let h = t.value() / n as f64;
    let mut y = initial;
    for _ in 0..n {
        let k1 = -lambda * y;
        let k2 = -lambda * (y + 0.5 * h * k1);
        let k3 = -lambda * (y + 0.5 * h * k2);
        let k4 = -lambda * (y + h * k3);
        y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    y
}

/// One-step survival probability `1 - exp(-λ Δt)` for a discrete Bernoulli step.
///
/// Terms: PH-02-023, PH-02-047
pub fn decay_probability(lambda: f64, dt: Time) -> f64 {
    1.0 - (-lambda * dt.value()).exp()
}
