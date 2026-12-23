//! Power-law exponent estimation by maximum likelihood (continuous Pareto).
//!
//! For a continuous power law `P(x) = ((α − 1)/x_min) (x/x_min)^{−α}` with
//! `x ≥ x_min`, the maximum-likelihood estimate is
//! `α̂ = 1 + n [Σ_i ln(x_i/x_min)]^{−1}` with asymptotic standard error
//! `(α̂ − 1)/√n` (Clauset, Shalizi & Newman 2009, *SIAM Review* 51, 661;
//! unverified: original article not opened here).
//!
//! Terms: PH-19-015

use echo_core::rng::Rng;
use echo_core::units::Dimensionless;

use super::StatisticalError;

/// Result of a power-law maximum-likelihood fit above a lower cutoff.
///
/// Terms: PH-19-015
#[derive(Debug, Clone, PartialEq)]
pub struct PowerLawFit {
    /// Estimated tail exponent `α > 1`.
    pub alpha: Dimensionless,
    /// Asymptotic standard error `(α − 1)/√n`.
    pub standard_error: Dimensionless,
    /// Lower cutoff of the fitted tail (in the units of the samples).
    pub x_min: f64,
    /// Number of samples at or above `x_min`.
    pub n: usize,
    /// Kolmogorov–Smirnov distance between the tail and the fitted model.
    pub ks_distance: f64,
}

/// Fits the continuous power-law exponent to all positive samples `x ≥ x_min`.
///
/// Values below `x_min` (and non-finite or non-positive values) are ignored.
///
/// Terms: PH-19-015
pub fn mle_alpha(samples: &[f64], x_min: f64) -> Result<PowerLawFit, StatisticalError> {
    if !x_min.is_finite() || x_min <= 0.0 {
        return Err(StatisticalError::OutOfRange(
            "x_min must be positive and finite",
        ));
    }
    let mut tail: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|x| x.is_finite() && *x >= x_min)
        .collect();
    if tail.len() < 2 {
        return Err(StatisticalError::InsufficientData(
            "need at least two samples at or above x_min",
        ));
    }
    tail.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = tail.len();
    let mut log_sum = 0.0_f64;
    for &x in &tail {
        log_sum += (x / x_min).ln();
    }
    if !log_sum.is_finite() || log_sum <= 0.0 {
        return Err(StatisticalError::InsufficientData(
            "all samples equal x_min; exponent is not identifiable",
        ));
    }
    let alpha = 1.0 + n as f64 / log_sum;
    let se = (alpha - 1.0) / (n as f64).sqrt();
    // KS distance of the empirical CDF of the tail against the fitted CDF.
    let mut ks = 0.0_f64;
    let exponent = 1.0 - alpha;
    for (i, &x) in tail.iter().enumerate() {
        let cdf = 1.0 - (x / x_min).powf(exponent);
        let lo = i as f64 / n as f64;
        let hi = (i + 1) as f64 / n as f64;
        ks = ks.max((hi - cdf).abs()).max((cdf - lo).abs());
    }
    Ok(PowerLawFit {
        alpha: Dimensionless::new(alpha),
        standard_error: Dimensionless::new(se),
        x_min,
        n,
        ks_distance: ks,
    })
}

/// Draws `n` samples from a continuous Pareto distribution with exponent
/// `alpha > 1` and lower cutoff `x_min > 0` by inverse-CDF sampling, using the
/// counter-based RNG.
///
/// Terms: PH-19-015
pub fn pareto_sample(
    n: usize,
    alpha: Dimensionless,
    x_min: f64,
    seed: u64,
) -> Result<Vec<f64>, StatisticalError> {
    let a = alpha.into_scalar();
    if !a.is_finite() || a <= 1.0 {
        return Err(StatisticalError::OutOfRange("alpha must be greater than 1"));
    }
    if !x_min.is_finite() || x_min <= 0.0 {
        return Err(StatisticalError::OutOfRange(
            "x_min must be positive and finite",
        ));
    }
    if n == 0 {
        return Err(StatisticalError::InvalidSize("n must be positive"));
    }
    let rng = Rng::new(seed, 0);
    let inv = -1.0 / (a - 1.0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let u = rng.uniform_f64(i as u32, 0, 0);
        // 1 − u is in (0, 1], so the sample is finite and ≥ x_min.
        out.push(x_min * (1.0 - u).powf(inv));
    }
    Ok(out)
}

/// Selects `x_min` by minimizing the KS distance over candidate cutoffs
/// (Clauset et al. 2009 procedure; unverified source). Candidates are sampled
/// on a logarithmic grid of at most 512 sorted unique values to keep the cost
/// bounded.
///
/// Terms: PH-19-015
pub fn select_x_min_ks(samples: &[f64], min_tail: usize) -> Result<PowerLawFit, StatisticalError> {
    if min_tail < 2 {
        return Err(StatisticalError::InvalidSize("min_tail must be at least 2"));
    }
    let mut sorted: Vec<f64> = samples
        .iter()
        .copied()
        .filter(|x| x.is_finite() && *x > 0.0)
        .collect();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    if sorted.len() < min_tail + 1 {
        return Err(StatisticalError::InsufficientData(
            "not enough positive samples for min_tail",
        ));
    }
    let max_idx = sorted.len() - min_tail;
    // Deduplicate candidate indices so equal values are tried once.
    let mut candidate_indices = Vec::new();
    let stride = (max_idx / 511).max(1);
    let mut i = 0;
    while i <= max_idx {
        candidate_indices.push(i);
        i += stride;
    }
    if *candidate_indices.last().unwrap_or(&usize::MAX) != max_idx {
        candidate_indices.push(max_idx);
    }
    let mut best: Option<PowerLawFit> = None;
    let mut last_value = f64::NAN;
    for idx in candidate_indices {
        let x_min = sorted[idx];
        if x_min == last_value {
            continue;
        }
        last_value = x_min;
        let fit = match mle_alpha(&sorted[idx..], x_min) {
            Ok(fit) => fit,
            Err(StatisticalError::InsufficientData(_)) => continue,
            Err(e) => return Err(e),
        };
        let better = match &best {
            Some(b) => fit.ks_distance < b.ks_distance,
            None => true,
        };
        if better {
            best = Some(fit);
        }
    }
    best.ok_or(StatisticalError::InsufficientData(
        "no candidate x_min produced a fit",
    ))
}
