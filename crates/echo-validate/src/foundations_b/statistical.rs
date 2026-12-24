//! Langevin thermostat (BAOAB splitting) for harmonic and free particles.
//!
//! The random force comes only from `echo_core::rng::Rng`, so results depend only
//! on the seed and stream ids, never on thread count or evaluation order.
//!
//! Terms: PH-01-043, PH-01-046

use echo_core::rng::Rng;
use echo_core::units::{Length, Mass, Time, Velocity};

/// Summary of a single Langevin harmonic trajectory.
///
/// Terms: PH-01-043, PH-01-046
#[derive(Debug, Clone, PartialEq)]
pub struct LangevinTrajectory {
    /// Time average of `x^2` after burn-in (m²).
    pub mean_x2: f64,
    /// Time average of `v^2` after burn-in (m²/s²).
    pub mean_v2: f64,
    /// Final position (m).
    pub final_x: Length,
    /// Final velocity (m/s).
    pub final_v: Velocity,
    /// Sampled times for the observable curve.
    pub sample_times: Vec<Time>,
    /// Sampled positions for the observable curve.
    pub sample_x: Vec<Length>,
}

fn normal(rng: &Rng, sample: u32) -> f64 {
    let u1 = rng.uniform_f64(0, sample, 0).max(f64::MIN_POSITIVE);
    let u2 = rng.uniform_f64(0, sample, 1);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

struct Baoab {
    omega2: f64,
    decay: f64,
    sigma: f64,
}

impl Baoab {
    fn new(mass: f64, stiffness: f64, friction: f64, temperature: f64, k_b: f64, h: f64) -> Self {
        let omega2 = stiffness / mass;
        let c = friction / mass;
        let decay = (-c * h).exp();
        let sigma = (k_b * temperature / mass * (1.0 - decay * decay))
            .max(0.0)
            .sqrt();
        Self {
            omega2,
            decay,
            sigma,
        }
    }
}

/// Runs one harmonic Langevin trajectory starting from `(x, v) = (0, 0)`.
///
/// `stiffness` is in N/m, `friction` in kg/s, `temperature` in K and `k_b` in
/// J/K. Averages use the steps after `burn_in`; `stride` controls the curve
/// sampling. The RNG stream is taken from `rng`.
///
/// Terms: PH-01-043, PH-01-046
#[allow(clippy::too_many_arguments)]
pub fn langevin_harmonic(
    mass: Mass,
    stiffness: f64,
    friction: f64,
    temperature: f64,
    k_b: f64,
    dt: Time,
    steps: usize,
    burn_in: usize,
    stride: usize,
    rng: &Rng,
) -> Result<LangevinTrajectory, &'static str> {
    let m = mass.value();
    let h = dt.value();
    if !(m.is_finite()
        && m > 0.0
        && stiffness.is_finite()
        && stiffness >= 0.0
        && friction.is_finite()
        && friction > 0.0
        && temperature.is_finite()
        && temperature >= 0.0
        && k_b.is_finite()
        && k_b > 0.0)
    {
        return Err("invalid Langevin parameters");
    }
    if !(h.is_finite() && h > 0.0) || steps == 0 || burn_in >= steps || stride == 0 {
        return Err("invalid step counts or time step");
    }
    let baoab = Baoab::new(m, stiffness, friction, temperature, k_b, h);
    let mut x = 0.0;
    let mut v = 0.0;
    let mut sum_x2 = 0.0;
    let mut sum_v2 = 0.0;
    let mut count = 0usize;
    let mut sample_times = Vec::new();
    let mut sample_x = Vec::new();
    for step in 0..steps {
        if baoab.omega2 != 0.0 {
            v -= 0.5 * h * baoab.omega2 * x;
        }
        x += 0.5 * h * v;
        v = baoab.decay * v + baoab.sigma * normal(rng, step as u32);
        x += 0.5 * h * v;
        if baoab.omega2 != 0.0 {
            v -= 0.5 * h * baoab.omega2 * x;
        }
        if step >= burn_in {
            sum_x2 += x * x;
            sum_v2 += v * v;
            count += 1;
            if (step - burn_in) % stride == 0 {
                sample_times.push(Time::new((step + 1) as f64 * h));
                sample_x.push(Length::new(x));
            }
        }
    }
    if count == 0 {
        return Err("no steps after burn-in");
    }
    Ok(LangevinTrajectory {
        mean_x2: sum_x2 / count as f64,
        mean_v2: sum_v2 / count as f64,
        final_x: Length::new(x),
        final_v: Velocity::new(v),
        sample_times,
        sample_x,
    })
}

/// Ensemble average of `(x^2, v^2)` at time `steps * dt` over independent
/// harmonic Langevin trajectories, all starting from rest.
///
/// Stream `i` uses `Rng::new(seed, i as u32)`.
///
/// Terms: PH-01-043, PH-01-046
#[allow(clippy::too_many_arguments)]
pub fn langevin_harmonic_ensemble(
    mass: Mass,
    stiffness: f64,
    friction: f64,
    temperature: f64,
    k_b: f64,
    dt: Time,
    steps: usize,
    trajectories: usize,
    seed: u64,
) -> Result<(f64, f64), &'static str> {
    let m = mass.value();
    let h = dt.value();
    if !(m.is_finite()
        && m > 0.0
        && stiffness.is_finite()
        && stiffness >= 0.0
        && friction.is_finite()
        && friction > 0.0
        && temperature.is_finite()
        && temperature >= 0.0
        && k_b.is_finite()
        && k_b > 0.0)
    {
        return Err("invalid Langevin parameters");
    }
    if !(h.is_finite() && h > 0.0) || steps == 0 || trajectories == 0 {
        return Err("invalid step counts or time step");
    }
    let baoab = Baoab::new(m, stiffness, friction, temperature, k_b, h);
    let mut sum_x2 = 0.0;
    let mut sum_v2 = 0.0;
    for traj in 0..trajectories {
        let rng = Rng::new(seed, (traj + 1) as u32);
        let mut x = 0.0;
        let mut v = 0.0;
        for step in 0..steps {
            if baoab.omega2 != 0.0 {
                v -= 0.5 * h * baoab.omega2 * x;
            }
            x += 0.5 * h * v;
            v = baoab.decay * v + baoab.sigma * normal(&rng, step as u32);
            x += 0.5 * h * v;
            if baoab.omega2 != 0.0 {
                v -= 0.5 * h * baoab.omega2 * x;
            }
        }
        sum_x2 += x * x;
        sum_v2 += v * v;
    }
    let n = trajectories as f64;
    Ok((sum_x2 / n, sum_v2 / n))
}

/// Mean squared displacement at time `steps * dt` of free Langevin particles
/// starting from rest, averaged over independent RNG streams.
///
/// Terms: PH-01-046
#[allow(clippy::too_many_arguments)]
pub fn free_langevin_msd(
    mass: Mass,
    friction: f64,
    temperature: f64,
    k_b: f64,
    dt: Time,
    steps: usize,
    trajectories: usize,
    seed: u64,
) -> Result<f64, &'static str> {
    let m = mass.value();
    let h = dt.value();
    if !(m.is_finite()
        && m > 0.0
        && friction.is_finite()
        && friction > 0.0
        && temperature.is_finite()
        && temperature >= 0.0
        && k_b.is_finite()
        && k_b > 0.0)
    {
        return Err("invalid Langevin parameters");
    }
    if !(h.is_finite() && h > 0.0) || steps == 0 || trajectories == 0 {
        return Err("invalid step counts or time step");
    }
    let baoab = Baoab::new(m, 0.0, friction, temperature, k_b, h);
    let mut sum_x2 = 0.0;
    for traj in 0..trajectories {
        let rng = Rng::new(seed, (traj + 1) as u32);
        let mut x = 0.0;
        let mut v = 0.0;
        for step in 0..steps {
            x += 0.5 * h * v;
            v = baoab.decay * v + baoab.sigma * normal(&rng, step as u32);
            x += 0.5 * h * v;
        }
        sum_x2 += x * x;
    }
    Ok(sum_x2 / trajectories as f64)
}
