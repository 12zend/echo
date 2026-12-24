//! Saffman–Taylor instability in a Hele-Shaw cell (PH-05-059).
//!
//! For a gap of width `b` and a planar interface moving at speed `U` between a
//! pushing fluid of dynamic viscosity `μ₁` and a displaced fluid `μ₂`, the linear
//! dispersion relation is (Saffman & Taylor 1958; card PH-05-059 §2, edition to
//! be confirmed)
//!
//! `σ = [k U (μ₂ − μ₁) − (b²/12) γ k³] / (μ₁ + μ₂)`.
//!
//! The numerical variant solves the two-dimensional Darcy pressure perturbation
//! on a finite-difference grid normal to the interface, using the Dirichlet-to-
//! Neumann coefficient from [`super::interface::harmonic_dtn`], and applies the
//! pressure-jump condition including surface tension.
//!
//! Terms: PH-05-059

use echo_core::units::{InverseLength, Length, Velocity};

use super::interface::harmonic_dtn;
use super::{DynamicViscosity, InstabilityError, SurfaceTension, require_positive};

/// Analytic Saffman–Taylor growth rate in s^-1.
///
/// `σ = [k U (μ₂ − μ₁) − (b²/12) γ k³] / (μ₁ + μ₂)`. A positive value means the
/// interface is unstable; `μ₂ > μ₁` is required for a destabilizing viscosity
/// difference.
///
/// Terms: PH-05-059
pub fn st_growth_rate(
    mu1: DynamicViscosity,
    mu2: DynamicViscosity,
    u: Velocity,
    gap: Length,
    gamma: SurfaceTension,
    k: InverseLength,
) -> Result<f64, InstabilityError> {
    let m1 = require_positive(mu1.value(), "viscosity of the pushing fluid")?;
    let m2 = require_positive(mu2.value(), "viscosity of the displaced fluid")?;
    let u = require_positive(u.value(), "interface speed")?;
    let b = require_positive(gap.value(), "gap width")?;
    let g = require_positive(gamma.value(), "surface tension")?;
    let k = require_positive(k.value(), "wavenumber")?;
    let sigma = (k * u * (m2 - m1) - (b * b / 12.0) * g * k * k * k) / (m1 + m2);
    Ok(sigma)
}

/// Cutoff wavenumber `k_c = sqrt(12 U (μ₂ − μ₁) / (b² γ))` in m^-1.
///
/// Zero when `μ₂ <= μ₁` (stable at every wavenumber in the Darcian model).
///
/// Terms: PH-05-059
pub fn st_cutoff_wavenumber(
    mu1: DynamicViscosity,
    mu2: DynamicViscosity,
    u: Velocity,
    gap: Length,
    gamma: SurfaceTension,
) -> Result<InverseLength, InstabilityError> {
    let m1 = require_positive(mu1.value(), "viscosity of the pushing fluid")?;
    let m2 = require_positive(mu2.value(), "viscosity of the displaced fluid")?;
    let u = require_positive(u.value(), "interface speed")?;
    let b = require_positive(gap.value(), "gap width")?;
    let g = require_positive(gamma.value(), "surface tension")?;
    if m2 <= m1 {
        return Ok(InverseLength::new(0.0));
    }
    Ok(InverseLength::new(
        (12.0 * u * (m2 - m1) / (b * b * g)).sqrt(),
    ))
}

/// Most unstable wavenumber `k_m = k_c / √3` in m^-1 (zero if stable).
///
/// Terms: PH-05-059
pub fn st_most_unstable_wavenumber(
    mu1: DynamicViscosity,
    mu2: DynamicViscosity,
    u: Velocity,
    gap: Length,
    gamma: SurfaceTension,
) -> Result<InverseLength, InstabilityError> {
    let kc = st_cutoff_wavenumber(mu1, mu2, u, gap, gamma)?.value();
    Ok(InverseLength::new(kc / 3.0_f64.sqrt()))
}

/// Analytic growth rate at the most unstable wavenumber, in s^-1.
///
/// Terms: PH-05-059
pub fn st_max_growth_rate(
    mu1: DynamicViscosity,
    mu2: DynamicViscosity,
    u: Velocity,
    gap: Length,
    gamma: SurfaceTension,
) -> Result<f64, InstabilityError> {
    let km = st_most_unstable_wavenumber(mu1, mu2, u, gap, gamma)?;
    if km.value() == 0.0 {
        return Ok(0.0);
    }
    st_growth_rate(mu1, mu2, u, gap, gamma, km)
}

/// Growth rate from the finite-difference Darcy boundary-value solve, in s^-1.
///
/// The pressure perturbations on the two sides solve `p'' − k² p = 0`; their
/// Dirichlet-to-Neumann coefficients are computed with [`harmonic_dtn`] on
/// `cells` intervals. The kinematic condition at the interface gives `η̇` and
/// the pressure-jump condition gives the growth rate. The result is compared
/// independently with [`st_growth_rate`].
///
/// Terms: PH-05-059
pub fn st_growth_rate_numerical(
    mu1: DynamicViscosity,
    mu2: DynamicViscosity,
    u: Velocity,
    gap: Length,
    gamma: SurfaceTension,
    k: InverseLength,
    cells: usize,
) -> Result<f64, InstabilityError> {
    let m1 = require_positive(mu1.value(), "viscosity of the pushing fluid")?;
    let m2 = require_positive(mu2.value(), "viscosity of the displaced fluid")?;
    let u = require_positive(u.value(), "interface speed")?;
    let b = require_positive(gap.value(), "gap width")?;
    let g = require_positive(gamma.value(), "surface tension")?;
    let k = require_positive(k.value(), "wavenumber")?;
    let perm = b * b / 12.0;
    let dtn = harmonic_dtn(k, cells)?;
    // Fluid 1 (pushing) on x < 0: p ~ exp(k x), derivative at 0 is +k ≈ -dtn.
    // Fluid 2 (displaced) on x > 0: p ~ exp(-k x), derivative at 0 is -k ≈ dtn.
    let l = -dtn;
    let d = dtn;
    let numerator = g * k * k - (m2 - m1) * u / perm;
    let denominator = -m1 / (perm * l) + m2 / (perm * d);
    if !denominator.is_finite() || denominator.abs() < f64::MIN_POSITIVE {
        return Err(InstabilityError::NotConverged {
            procedure: "Saffman-Taylor dispersion",
        });
    }
    Ok(numerator / denominator)
}
