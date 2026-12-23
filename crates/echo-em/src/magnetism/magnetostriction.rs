//! Isotropic polycrystalline saturation magnetostriction.
//!
//! `lambda(theta) = (3/2) lambda_s (cos^2 theta - 1/3)`, where `theta` is the angle
//! between the magnetization and the measurement direction (Cullity & Graham,
//! *Introduction to Magnetic Materials*, 2nd ed., 2009; chapter unverified).
//! The trace `lambda_parallel + 2 lambda_perp = 0` vanishes (no volume change).
//!
//! Terms: PH-07-046

use echo_core::units::Dimensionless;

use super::MagnetismError;

/// Saturation magnetostriction for an isotropic polycrystal.
///
/// `lambda_s` and `theta` (radians) must be finite; the strain is dimensionless
/// (positive is extension, negative is contraction).
///
/// Terms: PH-07-046
pub fn isotropic_magnetostriction(
    lambda_s: f64,
    theta: f64,
) -> Result<Dimensionless, MagnetismError> {
    if !lambda_s.is_finite() || !theta.is_finite() {
        return Err(MagnetismError::InvalidParameter("lambda_s or theta"));
    }
    let c = theta.cos();
    Ok(Dimensionless::new(1.5 * lambda_s * (c * c - 1.0 / 3.0)))
}

/// Longitudinal saturation magnetostriction (`theta = 0`), equals `lambda_s`.
///
/// Terms: PH-07-046
pub fn longitudinal_magnetostriction(lambda_s: f64) -> Result<Dimensionless, MagnetismError> {
    isotropic_magnetostriction(lambda_s, 0.0)
}

/// Transverse saturation magnetostriction (`theta = pi/2`), equals `-lambda_s/2`.
///
/// Terms: PH-07-046
pub fn transverse_magnetostriction(lambda_s: f64) -> Result<Dimensionless, MagnetismError> {
    isotropic_magnetostriction(lambda_s, 0.5 * std::f64::consts::PI)
}
