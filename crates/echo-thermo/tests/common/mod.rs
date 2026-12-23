//! Independent reference functions for the enthalpy-method tests.
//!
//! These do not use the solver code. They provide the error functions, Bessel
//! functions, and a bisection root finder used to build the analytic solutions.

#![allow(dead_code)]

use std::f64::consts::PI;

pub mod material;

/// Error function. Power series for |x| < 2.5, and `1 − erfc` otherwise.
pub fn erf(x: f64) -> f64 {
    if x.abs() >= 2.5 {
        return x.signum() * (1.0 - erfc(x.abs()));
    }
    let mut sum = 0.0;
    let mut term = x; // x^(2n+1) / n!, sign applied below
    for n in 0..200 {
        let contrib = term / (2 * n + 1) as f64;
        sum += if n % 2 == 0 { contrib } else { -contrib };
        term *= x * x / (n + 1) as f64;
        if term.abs() < 1e-300 {
            break;
        }
    }
    2.0 / PI.sqrt() * sum
}

/// Complementary error function. Continued fraction for x ≥ 2.5 (accurate for small values).
pub fn erfc(x: f64) -> f64 {
    if x < 2.5 {
        return 1.0 - erf(x);
    }
    // erfc(x) = exp(−x²)/√π · 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + …))))
    let mut f = x;
    for k in (1..=400).rev() {
        f = x + (k as f64 / 2.0) / f;
    }
    (-x * x).exp() / (PI.sqrt() * f)
}

/// Bessel function of the first kind, order 0, by its power series (|x| ≲ 20).
pub fn bessel_j0(x: f64) -> f64 {
    bessel_series(x, 0)
}

/// Bessel function of the first kind, order 1, by its power series (|x| ≲ 20).
pub fn bessel_j1(x: f64) -> f64 {
    bessel_series(x, 1)
}

fn bessel_series(x: f64, order: u32) -> f64 {
    let half = x / 2.0;
    let mut term = half.powi(order as i32) / factorial(order as usize) as f64;
    let mut sum = term;
    for m in 1..200 {
        term *= -half * half / (m as f64 * (m + order as usize) as f64);
        sum += term;
        if term.abs() < 1e-18 * sum.abs().max(1e-300) {
            break;
        }
    }
    sum
}

fn factorial(n: usize) -> u64 {
    (1..=n as u64).product()
}

/// Root of `f` in `[lo, hi]` by bisection. Requires `f(lo)` and `f(hi)` to have opposite signs.
pub fn bisect(f: impl Fn(f64) -> f64, mut lo: f64, mut hi: f64) -> f64 {
    let mut flo = f(lo);
    let fhi = f(hi);
    assert!(
        flo.signum() != fhi.signum(),
        "bisection bracket has no sign change: f({lo}) = {flo}, f({hi}) = {fhi}"
    );
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm == 0.0 || (hi - lo) < 1e-15 * mid.abs().max(1e-300) {
            return mid;
        }
        if fm.signum() == flo.signum() {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// First `count` positive zeros of J0, found by scanning for sign changes and bisecting.
pub fn j0_zeros(count: usize) -> Vec<f64> {
    let mut zeros = Vec::new();
    let mut x = 0.05;
    while zeros.len() < count {
        let x1 = x + 0.05;
        if bessel_j0(x) * bessel_j0(x1) < 0.0 {
            zeros.push(bisect(bessel_j0, x, x1));
        }
        x = x1;
    }
    zeros
}
