//! Superelasticity of an incompressible Neo-Hookean uniaxial specimen:
//! strain-energy density, nominal/true stress and the small-strain limit.
//!
//! Terms: PH-04-041

use echo_core::units::{Dimensionless, Pressure};

use super::{MetallurgyError, Result, positive};

fn check_stretch(stretch: Dimensionless) -> Result<f64> {
    let l = stretch.value();
    if !positive(l) {
        return Err(MetallurgyError::OutOfRange(
            "stretch λ must be positive and finite",
        ));
    }
    Ok(l)
}

fn check_modulus(mu: Pressure) -> Result<f64> {
    let m = mu.value();
    if !positive(m) {
        return Err(MetallurgyError::InvalidInput(
            "shear modulus μ must be positive",
        ));
    }
    Ok(m)
}

/// Incompressible Neo-Hookean strain-energy density in uniaxial stretch,
/// `W = (μ/2)(λ² + 2/λ − 3)` (J m^-3 = Pa).
///
/// Terms: PH-04-041
pub fn neo_hookean_energy(shear_modulus: Pressure, stretch: Dimensionless) -> Result<Pressure> {
    let mu = check_modulus(shear_modulus)?;
    let l = check_stretch(stretch)?;
    Ok(Pressure::new(0.5 * mu * (l * l + 2.0 / l - 3.0)))
}

/// Nominal (engineering) uniaxial stress `P = ∂W/∂λ = μ(λ − λ^-2)` (Pa).
///
/// Terms: PH-04-041
pub fn neo_hookean_nominal_stress(
    shear_modulus: Pressure,
    stretch: Dimensionless,
) -> Result<Pressure> {
    let mu = check_modulus(shear_modulus)?;
    let l = check_stretch(stretch)?;
    Ok(Pressure::new(mu * (l - 1.0 / (l * l))))
}

/// True (Cauchy) uniaxial stress `σ = λ P = μ(λ² − λ^-1)` (Pa).
///
/// Terms: PH-04-041
pub fn neo_hookean_true_stress(
    shear_modulus: Pressure,
    stretch: Dimensionless,
) -> Result<Pressure> {
    let mu = check_modulus(shear_modulus)?;
    let l = check_stretch(stretch)?;
    Ok(Pressure::new(mu * (l * l - 1.0 / l)))
}

/// Small-strain Young's modulus of the incompressible model,
/// `E = lim_{λ→1} dP/d(λ−1) = 3 μ` (Pa).
///
/// Terms: PH-04-041
pub fn small_strain_modulus(shear_modulus: Pressure) -> Result<Pressure> {
    Ok(Pressure::new(3.0 * check_modulus(shear_modulus)?))
}

/// Solves `P(λ) = target` for the stretch λ under a prescribed nominal stress
/// by bisection (P is strictly increasing for λ > 0).
///
/// Terms: PH-04-041
pub fn solve_uniaxial_stretch(
    shear_modulus: Pressure,
    nominal_stress: Pressure,
    tolerance: f64,
) -> Result<Dimensionless> {
    let mu = check_modulus(shear_modulus)?;
    let target = nominal_stress.value();
    if target < 0.0 {
        return Err(MetallurgyError::OutOfRange(
            "nominal stress target must be non-negative",
        ));
    }
    if target == 0.0 {
        return Ok(Dimensionless::new(1.0));
    }
    if !positive(tolerance) {
        return Err(MetallurgyError::InvalidInput(
            "tolerance must be positive and finite",
        ));
    }
    let mut lo = 1.0;
    let mut hi = 2.0;
    while mu * (hi - 1.0 / (hi * hi)) < target {
        hi *= 2.0;
        if hi > 1e6 {
            return Err(MetallurgyError::NoConvergence(
                "stretch bracket grew without bound",
            ));
        }
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let p = mu * (mid - 1.0 / (mid * mid));
        if p < target {
            lo = mid;
        } else {
            hi = mid;
        }
        if (hi - lo).abs() <= tolerance * mid {
            return Ok(Dimensionless::new(0.5 * (lo + hi)));
        }
    }
    Err(MetallurgyError::NoConvergence(
        "bisection for stretch did not reach tolerance",
    ))
}
