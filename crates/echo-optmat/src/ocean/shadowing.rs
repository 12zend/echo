//! Smith's masking (shadowing) function for Gaussian slopes, with the error function it needs.
//!
//! With `a = cot θ / (√2 σ)`, the masking integral of an isotropic Gaussian slope field is
//! `Λ(a) = ½ [exp(−a²)/(a√π) − erfc(a)]` (Smith 1967; written as in Heitz 2014, Eq. (69), with
//! `α = √2 σ`). The masking function is `G1 = 1/(1 + Λ)`. The derivation from the 1-D slope
//! integral is checked in `crates/echo-optmat/tests/ocean.rs`.
//!
//! Terms: (none in coverage yet)

use core::f64::consts::PI;

/// Error function `erf(x)`, accurate to about 1e-15 absolute.
///
/// Uses the convergent series `erf(x) = 2/√π e^{−x²} Σ 2ⁿ x^{2n+1}/(2n+1)!!` (all terms
/// positive) for `|x| < 3`, and `1 − erfc(x)` otherwise.
pub fn erf(x: f64) -> f64 {
    if x < 0.0 {
        return -erf(-x);
    }
    if x < 3.0 {
        erf_series(x)
    } else {
        1.0 - erfc_continued_fraction(x)
    }
}

/// Complementary error function `erfc(x) = 1 − erf(x)`, with relative accuracy for large `x`.
pub fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 3.0 {
        1.0 - erf_series(x)
    } else {
        erfc_continued_fraction(x)
    }
}

fn erf_series(x: f64) -> f64 {
    let x2 = x * x;
    let mut term = x;
    let mut sum = x;
    let mut n = 0.0;
    loop {
        n += 1.0;
        term *= 2.0 * x2 / (2.0 * n + 1.0);
        sum += term;
        if term < 1e-17 * sum {
            break;
        }
    }
    2.0 / PI.sqrt() * (-x2).exp() * sum
}

/// `erfc(x) = e^{−x²}/√π · 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + …))))`, for `x ≥ 3`.
fn erfc_continued_fraction(x: f64) -> f64 {
    let mut f = x;
    for k in (1..=60).rev() {
        f = x + (k as f64 / 2.0) / f;
    }
    (-x * x).exp() / (PI.sqrt() * f)
}

/// Smith masking integral `Λ` for a Gaussian slope field.
///
/// `cot_theta` is `cot θ` of the direction (`z / √(x²+y²)` for a unit vector with polar angle
/// `θ` from the mean surface normal), and `sigma_towards` is the rms slope along the azimuth of
/// that direction (see [`super::slopes::GaussianSlopes::variance_towards`]).
///
/// Returns `f64::INFINITY` at grazing (`cot θ = 0`) and `0` for `cot θ → ∞`.
///
/// Terms: (none in coverage yet)
pub fn smith_lambda(cot_theta: f64, sigma_towards: f64) -> f64 {
    if cot_theta <= 0.0 {
        return f64::INFINITY;
    }
    let a = cot_theta / (2.0f64.sqrt() * sigma_towards);
    0.5 * ((-a * a).exp() / (a * PI.sqrt()) - erfc(a))
}
