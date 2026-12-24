//! Solid-state diffusion: Arrhenius diffusivity, erfc profile and implicit finite
//! differences (PH-22-007).
//!
//! Terms: PH-22-007

use echo_core::units::{Length, Temperature, Time};

use super::{CrystalResult, require_positive};

/// Complementary error function `erfc(x)` to near machine precision.
///
/// Uses the Maclaurin series for `|x| ≤ 2` and a continued fraction for `x > 2`.
///
/// Terms: PH-22-007
pub fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x <= 2.0 {
        // erf(x) = 2/sqrt(pi) Σ (-1)^n x^(2n+1) / (n! (2n+1))
        let mut term = x;
        let mut sum = x;
        let x2 = x * x;
        for n in 1..200 {
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1e-17 * sum.abs() {
                break;
            }
        }
        return 1.0 - 2.0 / core::f64::consts::PI.sqrt() * sum;
    }
    // Continued fraction for erfc(x) = exp(-x²)/sqrt(pi) * 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + ...))))
    let mut b = 0.0;
    for k in (1..=60).rev() {
        b = (0.5 * k as f64) / (x + b);
    }
    (-x * x).exp() / core::f64::consts::PI.sqrt() / (x + b)
}

/// Arrhenius diffusion coefficient `D = D_0 exp(-Q / (R T))`.
///
/// `d0` in m² s⁻¹, `activation_energy` in J mol⁻¹, `gas_constant` in J mol⁻¹ K⁻¹.
///
/// Terms: PH-22-007
pub fn diffusion_coefficient(
    d0: f64,
    activation_energy: f64,
    gas_constant: f64,
    temperature: Temperature,
) -> CrystalResult<f64> {
    let pref = require_positive(d0, "D_0")?;
    let q = require_positive(activation_energy, "activation energy")?;
    let r = require_positive(gas_constant, "gas constant")?;
    let t = require_positive(temperature.value(), "temperature")?;
    Ok(pref * (-q / (r * t)).exp())
}

/// Semi-infinite constant-surface-concentration profile `C(x,t) = C_s erfc(x / (2 sqrt(D t)))`.
///
/// Terms: PH-22-007
pub fn erfc_profile(
    depth: Length,
    time: Time,
    diffusivity: f64,
    surface_concentration: f64,
) -> CrystalResult<f64> {
    let x = super::require_non_negative(depth.value(), "depth")?;
    let t = require_positive(time.value(), "time")?;
    let d = require_positive(diffusivity, "diffusivity")?;
    let cs = super::require_non_negative(surface_concentration, "surface concentration")?;
    Ok(cs * erfc(x / (2.0 * (d * t).sqrt())))
}

/// Solves `∂C/∂t = D ∂²C/∂x²` on `0 ≤ x ≤ length` by the fully implicit (backward Euler)
/// finite-difference scheme with `C(0) = surface_concentration` and `C(length) = 0`.
///
/// Returns the concentration at the `n + 1` grid nodes after `steps` steps of `dt`.
///
/// Terms: PH-22-007
pub fn implicit_diffusion_1d(
    nodes: usize,
    length: Length,
    diffusivity: f64,
    dt: Time,
    steps: usize,
    surface_concentration: f64,
) -> CrystalResult<Vec<f64>> {
    if nodes < 3 {
        return Err(super::CrystalError("nodes must be >= 3".into()));
    }
    let l = require_positive(length.value(), "length")?;
    let d = require_positive(diffusivity, "diffusivity")?;
    let step = require_positive(dt.value(), "time step")?;
    let cs = super::require_non_negative(surface_concentration, "surface concentration")?;
    let dx = l / (nodes - 1) as f64;
    let r = d * step / (dx * dx);
    let mut c = vec![0.0; nodes];
    c[0] = cs;
    // Interior unknowns 1..nodes-1; tridiagonal with (1+2r) on diagonal and -r off-diagonal.
    let m = nodes - 2;
    let a = -r;
    let b = 1.0 + 2.0 * r;
    let cc = -r;
    for _ in 0..steps {
        let mut rhs = c[1..nodes - 1].to_vec();
        rhs[0] += r * cs;
        // Thomas algorithm.
        let mut cp = vec![0.0; m];
        let mut dp = vec![0.0; m];
        cp[0] = cc / b;
        dp[0] = rhs[0] / b;
        for i in 1..m {
            let denom = b - a * cp[i - 1];
            cp[i] = cc / denom;
            dp[i] = (rhs[i] - a * dp[i - 1]) / denom;
        }
        let mut x = vec![0.0; m];
        x[m - 1] = dp[m - 1];
        for i in (0..m - 1).rev() {
            x[i] = dp[i] - cp[i] * x[i + 1];
        }
        c[0] = cs;
        c[1..nodes - 1].copy_from_slice(&x[..m]);
        c[nodes - 1] = 0.0;
    }
    Ok(c)
}
