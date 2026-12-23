//! Random walks and Brownian diffusion.
//!
//! A lattice random walk with step length `a` and `n` steps has mean-squared
//! displacement `⟨r²⟩ = n a²` in any lattice dimension `d` when each step is
//! drawn uniformly from the `2d` axis directions. In continuous time with
//! diffusion coefficient `D`, `⟨r²(t)⟩ = 2 d D t` (Einstein 1905 relation;
//! unverified original paper).
//!
//! Terms: PH-19-019

use echo_core::rng::Rng;
use echo_core::units::{Area, Dim, Length, Quantity, Time};
use typenum::consts::{N1, P2, Z0};

use super::StatisticalError;

/// Diffusion coefficient, dimension `L² T⁻¹`, SI unit m² s⁻¹.
///
/// Terms: PH-19-019
pub type DiffusionCoefficient = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, f64>;

/// Simulates `walkers` independent 2D lattice simple random walks of `steps`
/// steps each and returns the ensemble mean-squared displacement.
///
/// Each step moves one lattice spacing `step` in one of four axis directions
/// (uniformly), so the analytic expectation is `steps · step²`.
///
/// Terms: PH-19-019
pub fn lattice_random_walk_msd_2d(
    walkers: u32,
    steps: u32,
    step: Length,
    seed: u64,
) -> Result<Area, StatisticalError> {
    if walkers == 0 || steps == 0 {
        return Err(StatisticalError::InvalidSize(
            "walkers and steps must be positive",
        ));
    }
    let rng = Rng::new(seed, 0);
    let a = step.value();
    let mut sum_r2 = 0.0_f64;
    for walker in 0..walkers {
        let mut x = 0_i64;
        let mut y = 0_i64;
        for s in 0..steps {
            let u = rng.uniform_f64(walker, s, 0);
            let direction = ((u * 4.0) as u32).min(3);
            match direction {
                0 => x += 1,
                1 => x -= 1,
                2 => y += 1,
                _ => y -= 1,
            }
        }
        let r2 = (x * x + y * y) as f64;
        sum_r2 += r2 * a * a;
    }
    Ok(Area::new(sum_r2 / f64::from(walkers)))
}

/// Analytic mean-squared displacement `2 d D t` of Brownian motion.
///
/// Terms: PH-19-019
pub fn brownian_msd(dim: u32, diffusion: DiffusionCoefficient, time: Time) -> Area {
    Area::new(2.0 * f64::from(dim) * diffusion.value() * time.value())
}

/// Simulates 2D Brownian paths with Gaussian increments over `steps` equal
/// time steps up to `time`, and returns `(mean_msd, standard_error)` of the
/// end-to-end mean-squared displacement over `paths` independent paths.
///
/// The increments are exact for Brownian motion (variance `2 D Δt` per
/// coordinate), so the only statistical error is the finite ensemble.
///
/// Terms: PH-19-019
pub fn brownian_msd_simulated_2d(
    diffusion: DiffusionCoefficient,
    time: Time,
    steps: u32,
    paths: u32,
    seed: u64,
) -> Result<(Area, Area), StatisticalError> {
    if steps == 0 || paths < 2 {
        return Err(StatisticalError::InvalidSize(
            "steps must be positive and paths at least 2",
        ));
    }
    let dt = time.value() / f64::from(steps);
    let sigma = (2.0 * diffusion.value() * dt).sqrt();
    let rng = Rng::new(seed, 0);
    let mut sum = 0.0_f64;
    let mut sum2 = 0.0_f64;
    for path in 0..paths {
        let mut x = 0.0_f64;
        let mut y = 0.0_f64;
        for step in 0..steps {
            let pixel = path * steps + step;
            let u1 = rng.uniform_f64(pixel, 0, 0).max(f64::MIN_POSITIVE);
            let u2 = rng.uniform_f64(pixel, 0, 1);
            let radius = (-2.0 * u1.ln()).sqrt();
            let angle = 2.0 * std::f64::consts::PI * u2;
            x += sigma * radius * angle.cos();
            y += sigma * radius * angle.sin();
        }
        let r2 = x * x + y * y;
        sum += r2;
        sum2 += r2 * r2;
    }
    let count = f64::from(paths);
    let mean = sum / count;
    let var = (sum2 / count - mean * mean).max(0.0);
    let stderr = (var / count).sqrt();
    Ok((Area::new(mean), Area::new(stderr)))
}
