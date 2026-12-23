//! Bessel functions of the first kind, orders 0 and 1, for real arguments.
//!
//! Method: Bessel's integral `J_n(x) = (1/2π) ∫_0^{2π} cos(n t − x sin t) dt`.
//! The integrand is periodic in `t`, so the trapezoid rule on a uniform grid
//! converges exponentially once the number of nodes exceeds about `|x| + n`.
//! This does not use any series or polynomial approximation.
//!
//! Reference: Abramowitz & Stegun (1964), eq. 9.1.21 (integral representation);
//! `j_{1,1}` from A&S table 9.5 (checked by the bisection test in `tests/`).
//!
//! Terms: PH-08-050

use std::f64::consts::PI;

/// First positive zero of `J_1`, `j_{1,1} = 3.8317059702...` (Abramowitz & Stegun, table 9.5).
pub const FIRST_ZERO_J1: f64 = 3.831_705_970_207_512;

/// Bessel function `J_n(x)` for `n` in {0, 1}, evaluated by the periodic trapezoid rule.
fn bessel_j(order: u32, x: f64) -> f64 {
    debug_assert!(order <= 1);
    let nodes = 4096 + 4 * x.abs().ceil() as usize;
    let mut sum = 0.0;
    for k in 0..nodes {
        let t = 2.0 * PI * k as f64 / nodes as f64;
        sum += (f64::from(order) * t - x * t.sin()).cos();
    }
    sum / nodes as f64
}

/// `J_0(x)`.
///
/// Terms: PH-08-050
pub fn j0(x: f64) -> f64 {
    bessel_j(0, x)
}

/// `J_1(x)`.
///
/// Terms: PH-08-050
pub fn j1(x: f64) -> f64 {
    bessel_j(1, x)
}
