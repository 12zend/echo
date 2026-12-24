//! Photon-number statistics of coherent light (Poisson distribution) and
//! detector quantum efficiency.
//!
//! Terms: PH-08-004

use echo_core::rng::Rng;

use super::{NonlinearError, invalid, positive};

fn log_factorial(n: u32) -> f64 {
    let mut acc = 0.0;
    for k in 2..=n {
        acc += f64::from(k).ln();
    }
    acc
}

/// Poisson probability `P(n; mean) = exp(-mean) mean^n / n!` of detecting `n` photons when
/// the mean number is `mean`.
///
/// Terms: PH-08-004
pub fn poisson_pmf(mean: f64, n: u32) -> Result<f64, NonlinearError> {
    if !(mean.is_finite() && mean >= 0.0) {
        return Err(invalid(format!(
            "mean photon number must be finite and >= 0, got {mean}"
        )));
    }
    if mean == 0.0 {
        return Ok(if n == 0 { 1.0 } else { 0.0 });
    }
    let log_p = -mean + f64::from(n) * mean.ln() - log_factorial(n);
    Ok(log_p.exp())
}

/// Draws one Poisson sample with mean `mean` by Knuth's product method using the
/// counter-based generator at `(pixel, sample, dimension)`.
///
/// The generator is deterministic in `(seed, stream, pixel, sample)` and independent of
/// thread count.
///
/// Terms: PH-08-004
pub fn poisson_sample(
    mean: f64,
    rng: &Rng,
    pixel: u32,
    sample: u32,
) -> Result<u32, NonlinearError> {
    if !(mean.is_finite() && mean >= 0.0) {
        return Err(invalid(format!(
            "mean photon number must be finite and >= 0, got {mean}"
        )));
    }
    if mean == 0.0 {
        return Ok(0);
    }
    let limit = (-mean).exp();
    let mut draws = 0u32;
    let mut product = 1.0_f64;
    loop {
        draws += 1;
        if draws > 1_000_000 {
            return Err(invalid("Poisson sampler exceeded its draw cap"));
        }
        product *= rng.uniform_f64(pixel, sample, draws);
        if product <= limit {
            return Ok(draws - 1);
        }
    }
}

/// Mean and Fano factor `Var(N) / Mean(N)` of photon counts.
///
/// For a Poisson process the Fano factor is 1; sub-Poisson light has Fano < 1.
///
/// Terms: PH-08-004
pub fn fano_factor(counts: &[u32]) -> Result<(f64, f64), NonlinearError> {
    if counts.len() < 2 {
        return Err(invalid("need at least two photon counts for a Fano factor"));
    }
    let n = counts.len() as f64;
    let mean = counts.iter().map(|&c| f64::from(c)).sum::<f64>() / n;
    if !mean.is_finite() || mean <= 0.0 {
        positive(mean, "mean photon count")?;
    }
    let var = counts
        .iter()
        .map(|&c| (f64::from(c) - mean).powi(2))
        .sum::<f64>()
        / n;
    Ok((mean, var / mean))
}
