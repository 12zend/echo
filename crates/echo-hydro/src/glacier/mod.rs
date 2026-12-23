//! Glaciers and ice sheets: flow, temperature, melt, calving, ice pressure and icebergs.
//!
//! References are marked "unverified" where the cited text has not been opened during
//! implementation. Physical constants and material properties are arguments or struct
//! fields, not hidden defaults.
//!
//! Terms: PH-10-014, PH-10-015, PH-10-016, PH-10-017, PH-10-037, PH-10-038

pub mod calving;
pub mod flow;
pub mod iceberg;
pub mod melt;
pub mod pressure;
pub mod temperature;

use std::fmt;

/// Errors shared by the glacier modules.
///
/// Terms: PH-10-014, PH-10-015, PH-10-016, PH-10-017, PH-10-037, PH-10-038
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlacierError {
    /// A parameter is not finite or is outside its physical range.
    InvalidParameter,
    /// Inputs have incompatible lengths or the grid has too few points.
    InvalidShape,
    /// A density used as a divisor is not strictly positive.
    NonPositiveDensity,
    /// A tensile stress is negative (compression is not allowed here).
    NegativeTensileStress,
    /// An implicit solve did not converge within its iteration budget.
    NonConvergent,
}

impl fmt::Display for GlacierError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter => write!(f, "invalid or non-finite parameter"),
            Self::InvalidShape => write!(f, "invalid input shape or grid size"),
            Self::NonPositiveDensity => write!(f, "density must be finite and positive"),
            Self::NegativeTensileStress => write!(f, "tensile stress must be non-negative"),
            Self::NonConvergent => write!(f, "implicit solve did not converge"),
        }
    }
}

impl std::error::Error for GlacierError {}

/// Solves a tridiagonal system `a_i x_{i-1} + b_i x_i + c_i x_{i+1} = d_i`.
///
/// `a[0]` and `c[n-1]` are unused. Returns `None` if a zero pivot is met.
pub(crate) fn solve_tridiagonal(a: &[f64], b: &[f64], c: &[f64], d: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    if n == 0 || a.len() != n || c.len() != n || d.len() != n {
        return None;
    }
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    let mut denom = b[0];
    if !denom.is_finite() || denom.abs() < f64::MIN_POSITIVE {
        return None;
    }
    cp[0] = c[0] / denom;
    dp[0] = d[0] / denom;
    for i in 1..n {
        denom = b[i] - a[i] * cp[i - 1];
        if !denom.is_finite() || denom.abs() < f64::MIN_POSITIVE {
            return None;
        }
        cp[i] = if i + 1 < n { c[i] / denom } else { 0.0 };
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom;
    }
    let mut x = vec![0.0; n];
    x[n - 1] = dp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    Some(x)
}
