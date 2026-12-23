//! Information entropy, mutual information and channel capacity
//! (PH-20-006, PH-20-007).
//!
//! Probabilities are passed as plain dimensionless `f64` arrays (the utilities
//! in cards PH-20-006/007 are data-analysis helpers rather than SI physical
//! quantities). Entropies are returned in **bits** unless a function name says
//! `_nats`.
//!
//! - Discrete Shannon entropy: `H(X) = -sum_i p_i log2 p_i`
//!   (C. E. Shannon, *Bell System Technical Journal* 27, 379-423, 1948;
//!   quoted in card PH-20-006 §2 — original text not opened here: unverified
//!   citation).
//! - Binary symmetric channel capacity:
//!   `C = 1 - H_2(p)` bits per channel use.
//! - Additive white Gaussian noise channel per real sample:
//!   `C = 1/2 log2(1 + S/N)` bits per sample.
//! - Shannon-Hartley band-limited Gaussian channel:
//!   `C = B log2(1 + S/N)` bits per second
//!   (Shannon 1948/1949; card PH-20-007 §2 — original text not opened here:
//!   unverified citation).
//!
//! Inputs are validated: probabilities must be finite, non-negative and sum
//! to 1 within `1e-9`; channel parameters must be finite and in range.
//!
//! Terms: PH-20-006, PH-20-007

use echo_core::units::{Frequency, Power};

use super::{MeasurementError, require_finite};

/// Tolerance for the probability normalization check.
const PROBABILITY_TOLERANCE: f64 = 1e-9;

fn validate_distribution(probs: &[f64], what: &'static str) -> Result<(), MeasurementError> {
    if probs.is_empty() {
        return Err(MeasurementError::InvalidProbability(what));
    }
    let mut sum = 0.0;
    for &p in probs {
        if !p.is_finite() || p < 0.0 {
            return Err(MeasurementError::InvalidProbability(what));
        }
        sum += p;
    }
    if (sum - 1.0).abs() > PROBABILITY_TOLERANCE {
        return Err(MeasurementError::InvalidProbability(what));
    }
    Ok(())
}

fn entropy_bits_unchecked(probs: &[f64]) -> f64 {
    -probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| p * p.log2())
        .sum::<f64>()
}

fn entropy_nats_unchecked(probs: &[f64]) -> f64 {
    -probs
        .iter()
        .filter(|&&p| p > 0.0)
        .map(|&p| p * p.ln())
        .sum::<f64>()
}

/// Shannon entropy of a discrete probability distribution in bits.
///
/// `p = 0` terms contribute zero (`0 log 0 = 0`). Errors if the distribution is
/// empty, contains a negative or non-finite value, or does not sum to 1 within
/// `1e-9`.
///
/// Terms: PH-20-006
pub fn shannon_entropy_bits(probs: &[f64]) -> Result<f64, MeasurementError> {
    validate_distribution(probs, "probabilities must be non-negative and sum to 1")?;
    Ok(entropy_bits_unchecked(probs))
}

/// Shannon entropy of a discrete probability distribution in nats.
///
/// Terms: PH-20-006
pub fn shannon_entropy_nats(probs: &[f64]) -> Result<f64, MeasurementError> {
    validate_distribution(probs, "probabilities must be non-negative and sum to 1")?;
    Ok(entropy_nats_unchecked(probs))
}

fn validate_joint(joint: &[Vec<f64>]) -> Result<(), MeasurementError> {
    if joint.is_empty() || joint[0].is_empty() {
        return Err(MeasurementError::InvalidProbability(
            "joint distribution must be a non-empty matrix",
        ));
    }
    let cols = joint[0].len();
    if joint.iter().any(|row| row.len() != cols) {
        return Err(MeasurementError::InvalidProbability(
            "joint distribution rows must have equal length",
        ));
    }
    validate_distribution(
        &joint.iter().flatten().copied().collect::<Vec<_>>(),
        "joint probabilities must be non-negative and sum to 1",
    )
}

/// Entropy `H(X, Y)` of a joint probability matrix in bits.
///
/// Rows index `X`, columns index `Y`.
///
/// Terms: PH-20-006
pub fn joint_entropy_bits(joint: &[Vec<f64>]) -> Result<f64, MeasurementError> {
    validate_joint(joint)?;
    let flat: Vec<f64> = joint.iter().flatten().copied().collect();
    Ok(entropy_bits_unchecked(&flat))
}

/// Marginal entropy `H(X)` of the rows of a joint probability matrix in bits.
///
/// Terms: PH-20-006
pub fn marginal_x_entropy_bits(joint: &[Vec<f64>]) -> Result<f64, MeasurementError> {
    validate_joint(joint)?;
    let row_sums: Vec<f64> = joint.iter().map(|row| row.iter().sum::<f64>()).collect();
    Ok(entropy_bits_unchecked(&row_sums))
}

/// Marginal entropy `H(Y)` of the columns of a joint probability matrix in bits.
///
/// Terms: PH-20-006
pub fn marginal_y_entropy_bits(joint: &[Vec<f64>]) -> Result<f64, MeasurementError> {
    validate_joint(joint)?;
    let cols = joint[0].len();
    let mut col_sums = vec![0.0; cols];
    for row in joint {
        for (j, &p) in row.iter().enumerate() {
            col_sums[j] += p;
        }
    }
    Ok(entropy_bits_unchecked(&col_sums))
}

/// Conditional entropy `H(Y | X) = H(X, Y) - H(X)` in bits.
///
/// Terms: PH-20-006
pub fn conditional_entropy_bits(joint: &[Vec<f64>]) -> Result<f64, MeasurementError> {
    let hxy = joint_entropy_bits(joint)?;
    let hx = marginal_x_entropy_bits(joint)?;
    Ok((hxy - hx).max(0.0))
}

/// Mutual information `I(X; Y) = H(X) + H(Y) - H(X, Y)` in bits.
///
/// Terms: PH-20-006
pub fn mutual_information_bits(joint: &[Vec<f64>]) -> Result<f64, MeasurementError> {
    let hxy = joint_entropy_bits(joint)?;
    let hx = marginal_x_entropy_bits(joint)?;
    let hy = marginal_y_entropy_bits(joint)?;
    Ok((hx + hy - hxy).max(0.0))
}

/// Capacity of a binary symmetric channel with crossover probability `p`, in
/// bits per channel use: `C = 1 - H_2(p)`.
///
/// Terms: PH-20-007
pub fn binary_symmetric_capacity(crossover_probability: f64) -> Result<f64, MeasurementError> {
    require_finite(crossover_probability, "crossover probability")?;
    if !(0.0..=1.0).contains(&crossover_probability) {
        return Err(MeasurementError::OutOfDomain(
            "crossover probability must be in [0, 1]",
        ));
    }
    let p = crossover_probability;
    let h2 = if p == 0.0 || p == 1.0 {
        0.0
    } else {
        -(p * p.log2() + (1.0 - p) * (1.0 - p).log2())
    };
    Ok(1.0 - h2)
}

/// Capacity of an additive white Gaussian noise channel per real sample,
/// `C = 1/2 log2(1 + S/N)` bits per sample.
///
/// Terms: PH-20-007
pub fn awgn_capacity_per_sample(
    snr: echo_core::units::Dimensionless,
) -> Result<f64, MeasurementError> {
    let s = snr.value();
    require_finite(s, "signal-to-noise ratio")?;
    if s < 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "signal-to-noise ratio must be non-negative",
        ));
    }
    Ok(0.5 * (1.0 + s).log2())
}

/// Shannon-Hartley capacity `C = B log2(1 + S/N)` of a band-limited AWGN
/// channel, in bits per second.
///
/// `signal_power >= 0`, `noise_power > 0`, `bandwidth > 0`, all finite.
///
/// Terms: PH-20-007
pub fn shannon_hartley_capacity(
    bandwidth: Frequency,
    signal_power: Power,
    noise_power: Power,
) -> Result<f64, MeasurementError> {
    let b = bandwidth.value();
    let s = signal_power.value();
    let n = noise_power.value();
    require_finite(b, "bandwidth")?;
    require_finite(s, "signal power")?;
    require_finite(n, "noise power")?;
    if b <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "bandwidth must be positive",
        ));
    }
    if s < 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "signal power must be non-negative",
        ));
    }
    if n <= 0.0 {
        return Err(MeasurementError::InvalidParameter(
            "noise power must be positive",
        ));
    }
    let ratio = s / n;
    let c = b * (1.0 + ratio).log2();
    require_finite(c, "channel capacity")?;
    Ok(c)
}
