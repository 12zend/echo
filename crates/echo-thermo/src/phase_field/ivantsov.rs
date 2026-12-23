//! Ivantsov solution for the steady growth of a paraboloidal dendrite tip (2D).
//!
//! For a paraboloid of tip radius `ρ` moving at speed `V` into an undercooled melt,
//! the diffusion field gives the dimensionless undercooling
//!
//! `Ω = (T_M − T_∞) c / L = √(π P) · exp(P) · erfc(√P)`,   with `P = V ρ / (2 D)`
//!
//! (Ivantsov 1947; the two-dimensional paraboloid). `P` is the tip Péclet number. The
//! function `Ω(P)` increases from 0 at `P = 0` to 1 as `P → ∞`. Undercoolings `Ω ≥ 1` have
//! no steady paraboloid solution, so they return an error.
//!
//! Terms: PH-06-048

use echo_core::units::Dimensionless;

/// Errors from the Ivantsov relations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IvantsovError {
    /// `Ω` must lie in `(0, 1)` for a steady paraboloid solution to exist.
    UndercoolingOutOfRange,
    /// Bisection did not converge within the iteration limit.
    NoConvergence,
}

/// Ivantsov function `Ω(P) = √(πP) e^P erfc(√P)` (2D paraboloid).
///
/// Terms: PH-06-048
pub fn undercooling(peclet: Dimensionless) -> Dimensionless {
    let p = peclet.value();
    if p <= 0.0 {
        return Dimensionless::new(0.0);
    }
    let x = p.sqrt();
    if x < 2.0 {
        return Dimensionless::new(std::f64::consts::PI.sqrt() * x * (p.exp() * erfc(x)));
    }
    // Large P: e^{x²} erfc(x) = 1/(√π f) with the continued fraction f, so Ω = x / f.
    // This avoids overflow of e^P and underflow of erfc(x).
    Dimensionless::new(x / erfc_cf(x))
}

/// Tip Péclet number `P(Ω)` by bisection on `(0, P_max)`.
///
/// Terms: PH-06-048
pub fn peclet_from_undercooling(omega: Dimensionless) -> Result<Dimensionless, IvantsovError> {
    let w = omega.value();
    if !(w > 0.0 && w < 1.0) {
        return Err(IvantsovError::UndercoolingOutOfRange);
    }
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    // Ω(P) → 1 only as P → ∞, so grow the bracket until it encloses the target.
    while undercooling(Dimensionless::new(hi)).value() < w {
        hi *= 2.0;
        if hi > 1.0e6 {
            return Err(IvantsovError::NoConvergence);
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if undercooling(Dimensionless::new(mid)).value() < w {
            lo = mid;
        } else {
            hi = mid;
        }
        if hi - lo <= 1.0e-14 * hi.max(1.0) {
            return Ok(Dimensionless::new(0.5 * (lo + hi)));
        }
    }
    Err(IvantsovError::NoConvergence)
}

/// Complementary error function, Taylor series for `|x| < 2` and a continued fraction
/// otherwise. Written here so that the Ivantsov function has no external dependency.
fn erfc(x: f64) -> f64 {
    if x < 2.0 {
        // erf(x) = 2/√π Σ (−1)^n x^(2n+1) / (n! (2n+1))
        let mut sum = 0.0;
        let mut term = x; // (−1)^n x^(2n+1) / n!
        for n in 0..120 {
            sum += term / (2 * n + 1) as f64;
            term *= -x * x / (n + 1) as f64;
            if term.abs() < 1.0e-18 {
                break;
            }
        }
        return 1.0 - 2.0 / std::f64::consts::PI.sqrt() * sum;
    }
    (-x * x).exp() / (std::f64::consts::PI.sqrt() * erfc_cf(x))
}

/// Continued fraction `f(x) = x + (1/2)/(x + 1/(x + (3/2)/(x + …)))` for `x > 0`, so that
/// `e^{x²} erfc(x) = 1 / (√π f(x))`. Fixed depth; accurate for `x ≥ 2`.
fn erfc_cf(x: f64) -> f64 {
    let mut f = x;
    for k in (1..=200).rev() {
        f = x + (k as f64 / 2.0) / f;
    }
    f
}
