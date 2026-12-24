//! Rayleigh–Taylor (PH-05-056) and Kelvin–Helmholtz (PH-05-057) instabilities.
//!
//! For two inviscid incompressible fluids the linear dispersion relations in the
//! card (§2, Chandrasekhar 1961, edition to be confirmed) are
//!
//! - Rayleigh–Taylor: `σ² = [(ρ_h − ρ_l) g k − T k³] / (ρ_h + ρ_l)`,
//! - Kelvin–Helmholtz: `σ = k √(ρ₁ ρ₂) |U₁ − U₂| / (ρ₁ + ρ₂)`.
//!
//! The numerical variants solve Laplace's equation for the perturbation potential
//! on a finite-difference grid normal to the interface, use the resulting
//! Dirichlet-to-Neumann coefficients in the linearized interface conditions, and
//! return the growth rate. They do not call the closed-form expressions.
//!
//! Terms: PH-05-056, PH-05-057

use echo_core::math::complex::Complex64;
use echo_core::units::{Acceleration, Density, InverseLength, Velocity};

use super::{InstabilityError, SurfaceTension, cscale, require_positive};

/// Dirichlet-to-Neumann coefficient `dφ/dx(0)` for the decaying solution of
/// `φ'' − k² φ = 0` on `x >= 0` with `φ(0) = 1` and `φ(∞) = 0`, computed with
/// second-order finite differences on a uniform grid of `cells` intervals.
///
/// The exact value is `−k`. The far boundary is placed at `x = 20/k`, where the
/// decaying solution is below `2 × 10^-9`.
///
/// Terms: PH-05-056, PH-05-057, PH-05-059
pub fn harmonic_dtn(k: f64, cells: usize) -> Result<f64, InstabilityError> {
    let k = require_positive(k, "wavenumber")?;
    if cells < 3 {
        return Err(InstabilityError::InvalidInput {
            quantity: "cells",
            reason: "must be at least 3",
        });
    }
    let depth = 20.0 / k;
    let h = depth / cells as f64;
    let kh = k * h;
    let diag = -(2.0 + kh * kh);
    let n = cells - 1;
    let mut cp = vec![0.0; n];
    let mut dp = vec![0.0; n];
    cp[0] = 1.0 / diag;
    dp[0] = -1.0 / diag;
    for i in 1..n {
        let denom = diag - cp[i - 1];
        if denom.abs() < f64::MIN_POSITIVE {
            return Err(InstabilityError::NotConverged {
                procedure: "harmonic Dirichlet-to-Neumann solve",
            });
        }
        cp[i] = 1.0 / denom;
        dp[i] = -dp[i - 1] / denom;
    }
    let last = n - 1;
    let mut x = vec![0.0; n];
    x[last] = dp[last];
    for i in (0..last).rev() {
        x[i] = dp[i] - cp[i] * x[i + 1];
    }
    // u(0) = 1, u(h) = x[0], u(2h) = x[1]; second-order one-sided derivative.
    let d = (-3.0 * 1.0 + 4.0 * x[0] - x[1]) / (2.0 * h);
    Ok(d)
}

/// Squared Rayleigh–Taylor growth rate `σ²` in s^-2 (positive when unstable).
///
/// `σ² = [(ρ_h − ρ_l) g k − T k³] / (ρ_h + ρ_l)`.
///
/// Terms: PH-05-056
pub fn rt_growth_rate_squared(
    rho_h: Density,
    rho_l: Density,
    g: Acceleration,
    k: InverseLength,
    tension: SurfaceTension,
) -> Result<f64, InstabilityError> {
    let rh = require_positive(rho_h.value(), "heavy density")?;
    let rl = require_positive(rho_l.value(), "light density")?;
    let g = require_positive(g.value(), "gravity")?;
    let k = require_positive(k.value(), "wavenumber")?;
    let t = match tension.value() {
        v if v.is_finite() && v >= 0.0 => v,
        _ => {
            return Err(InstabilityError::InvalidInput {
                quantity: "surface tension",
                reason: "must be finite and >= 0",
            });
        }
    };
    let sigma2 = ((rh - rl) * g * k - t * k * k * k) / (rh + rl);
    Ok(sigma2)
}

/// Rayleigh–Taylor growth rate `σ` in s^-1 (0 when the interface is stable).
///
/// Terms: PH-05-056
pub fn rt_growth_rate(
    rho_h: Density,
    rho_l: Density,
    g: Acceleration,
    k: InverseLength,
    tension: SurfaceTension,
) -> Result<f64, InstabilityError> {
    let sigma2 = rt_growth_rate_squared(rho_h, rho_l, g, k, tension)?;
    Ok(if sigma2 > 0.0 { sigma2.sqrt() } else { 0.0 })
}

/// Cutoff wavenumber `k_c = sqrt((ρ_h − ρ_l) g / T)` in m^-1; zero when the
/// heavier fluid is not above the lighter one. All wavenumbers `k > k_c` are stable.
///
/// Terms: PH-05-056
pub fn rt_cutoff_wavenumber(
    rho_h: Density,
    rho_l: Density,
    g: Acceleration,
    tension: SurfaceTension,
) -> Result<InverseLength, InstabilityError> {
    let rh = require_positive(rho_h.value(), "heavy density")?;
    let rl = require_positive(rho_l.value(), "light density")?;
    let g = require_positive(g.value(), "gravity")?;
    let t = require_positive(tension.value(), "surface tension")?;
    let kc = if rh > rl {
        ((rh - rl) * g / t).sqrt()
    } else {
        0.0
    };
    Ok(InverseLength::new(kc))
}

/// Raleigh–Taylor growth rate from a finite-difference harmonic solve.
///
/// Solves the normal-direction Laplace equation in both fluids with
/// [`harmonic_dtn`], then imposes the linearized kinematic and dynamic interface
/// conditions including surface tension. The result is compared against the
/// closed-form dispersion relation independently in the tests and lab.
///
/// Terms: PH-05-056
pub fn rt_growth_rate_numerical(
    rho_h: Density,
    rho_l: Density,
    g: Acceleration,
    k: InverseLength,
    tension: SurfaceTension,
    cells: usize,
) -> Result<f64, InstabilityError> {
    let rh = require_positive(rho_h.value(), "heavy density")?;
    let rl = require_positive(rho_l.value(), "light density")?;
    let g = require_positive(g.value(), "gravity")?;
    let k = require_positive(k.value(), "wavenumber")?;
    let t = match tension.value() {
        v if v.is_finite() && v >= 0.0 => v,
        _ => {
            return Err(InstabilityError::InvalidInput {
                quantity: "surface tension",
                reason: "must be finite and >= 0",
            });
        }
    };
    let dtn = harmonic_dtn(k, cells)?;
    let d_lower = -dtn; // dφ_l/dz at the interface (decaying into z < 0)
    let d_upper = dtn; // dφ_h/dz at the interface (decaying into z > 0)
    let denom = rl / d_lower - rh / d_upper;
    if !denom.is_finite() || denom.abs() < f64::MIN_POSITIVE {
        return Err(InstabilityError::NotConverged {
            procedure: "Rayleigh-Taylor dispersion",
        });
    }
    let numerator = (rh - rl) * g - t * k * k;
    let sigma2 = numerator / denom;
    Ok(if sigma2 > 0.0 { sigma2.sqrt() } else { 0.0 })
}

/// Kelvin–Helmholtz growth rate in s^-1 for two uniform fluids of densities
/// `rho1`, `rho2` with velocity difference `delta_u` and wavenumber `k`.
///
/// `σ = k √(ρ₁ ρ₂) |U₁ − U₂| / (ρ₁ + ρ₂)`.
///
/// Terms: PH-05-057
pub fn kh_growth_rate(
    rho1: Density,
    rho2: Density,
    delta_u: Velocity,
    k: InverseLength,
) -> Result<f64, InstabilityError> {
    let r1 = require_positive(rho1.value(), "density 1")?;
    let r2 = require_positive(rho2.value(), "density 2")?;
    let du = delta_u.value();
    if !du.is_finite() {
        return Err(InstabilityError::InvalidInput {
            quantity: "velocity difference",
            reason: "must be finite",
        });
    }
    let k = require_positive(k.value(), "wavenumber")?;
    Ok(k * (r1 * r2).sqrt() * du.abs() / (r1 + r2))
}

/// Kelvin–Helmholtz growth rate from the finite-difference harmonic solve.
///
/// Solves the linearized two-fluid interface conditions with the two potentials
/// on the finite-difference grid (`D_l`, `D_h` from [`harmonic_dtn`]) and real
/// base velocities `U_l = +ΔU/2`, `U_h = −ΔU/2`, with zero gravity and surface
/// tension (the scope of the card's KH formula). Returns the real part of the
/// unstable root.
///
/// Terms: PH-05-057
pub fn kh_growth_rate_numerical(
    rho1: Density,
    rho2: Density,
    delta_u: Velocity,
    k: InverseLength,
    cells: usize,
) -> Result<f64, InstabilityError> {
    let r1 = require_positive(rho1.value(), "density 1")?;
    let r2 = require_positive(rho2.value(), "density 2")?;
    let du = delta_u.value();
    if !du.is_finite() {
        return Err(InstabilityError::InvalidInput {
            quantity: "velocity difference",
            reason: "must be finite",
        });
    }
    let k = require_positive(k.value(), "wavenumber")?;
    let dtn = harmonic_dtn(k, cells)?;
    // Put fluid 1 in z > 0 (its potential decays upward, derivative at interface
    // is dtn) and fluid 2 in z < 0 (derivative at interface is -dtn).
    let d1 = dtn;
    let d2 = -dtn;
    let il = Complex64::new(0.0, k * 0.5 * du);
    let ih = Complex64::new(0.0, -k * 0.5 * du);
    let a2 = -r1 / d1 + r2 / d2;
    let a1 = cscale(il, -2.0 * r1 / d1) + cscale(ih, 2.0 * r2 / d2);
    let a0 = cscale(il * il, -r1 / d1) + cscale(ih * ih, r2 / d2);
    if !a2.is_finite() || a2.abs() < f64::MIN_POSITIVE {
        return Err(InstabilityError::NotConverged {
            procedure: "Kelvin-Helmholtz dispersion",
        });
    }
    let disc = a1 * a1 - cscale(a0, 4.0 * a2);
    let root = disc.sqrt();
    let two_a2 = Complex64::new(2.0 * a2, 0.0);
    let s1 = (-a1 + root) / two_a2;
    let s2 = (-a1 - root) / two_a2;
    let best = if s1.re >= s2.re { s1 } else { s2 };
    Ok(best.re.max(0.0))
}
