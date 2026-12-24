//! Photoelasticity (stress-induced birefringence) in a beam under pure bending.
//!
//! Stress-optic law `Delta n = C (sigma_1 - sigma_2)` and retardance
//! `delta = 2 pi t C (sigma_1 - sigma_2) / lambda` (Frocht, *Photoelasticity*;
//! card PH-08-099). For a rectangular beam of width `w` and height `h` under
//! bending moment `M` about the x axis, `I = w h^3 / 12` and `sigma_xx(y) = M y / I`.
//!
//! Terms: PH-08-099

use std::f64::consts::PI;

use echo_core::units::Length;

use super::{CrystalsError, invalid, positive};

/// Stress-optic law `Delta n = C (sigma_1 - sigma_2)` (dimensionless) with
/// stress-optic coefficient `C` in Pa^-1 and principal stresses in Pa.
///
/// Terms: PH-08-099
pub fn stress_optic_delta_n(
    coefficient: f64,
    sigma_1: f64,
    sigma_2: f64,
) -> Result<f64, CrystalsError> {
    if !(coefficient.is_finite() && sigma_1.is_finite() && sigma_2.is_finite()) {
        return Err(invalid("stress-optic inputs must be finite"));
    }
    Ok(coefficient * (sigma_1 - sigma_2))
}

/// Retardance `delta = 2 pi t C (sigma_1 - sigma_2) / lambda` (radians).
///
/// Terms: PH-08-099
pub fn retardance_from_stress(
    coefficient: f64,
    thickness: Length,
    wavelength: Length,
    sigma_1: f64,
    sigma_2: f64,
) -> Result<f64, CrystalsError> {
    let dn = stress_optic_delta_n(coefficient, sigma_1, sigma_2)?;
    let t = positive(thickness.value(), "thickness")?;
    let lambda = positive(wavelength.value(), "wavelength")?;
    Ok(2.0 * PI * t * dn / lambda)
}

/// Second moment of area `I = w h^3 / 12` (m^4) of a rectangular section.
///
/// Terms: PH-08-099
pub fn second_moment(width: Length, height: Length) -> Result<f64, CrystalsError> {
    let w = positive(width.value(), "width")?;
    let h = positive(height.value(), "height")?;
    Ok(w * h * h * h / 12.0)
}

/// Bending moment (N m) that gives the maximum stress `sigma_max` at `y = h/2`:
/// `M = sigma_max I / (h/2)`.
///
/// Terms: PH-08-099
pub fn moment_for_edge_stress(
    sigma_max: f64,
    width: Length,
    height: Length,
) -> Result<f64, CrystalsError> {
    if !sigma_max.is_finite() {
        return Err(invalid("edge stress must be finite"));
    }
    let i = second_moment(width, height)?;
    let h = positive(height.value(), "height")?;
    Ok(sigma_max * i / (0.5 * h))
}

/// Bending stress `sigma_xx(y) = M y / I` (Pa).
///
/// Terms: PH-08-099
pub fn bending_stress(
    moment: f64,
    width: Length,
    height: Length,
    y: Length,
) -> Result<f64, CrystalsError> {
    if !moment.is_finite() {
        return Err(invalid("moment must be finite"));
    }
    let i = second_moment(width, height)?;
    let h = positive(height.value(), "height")?;
    let yy = y.value();
    if !(yy.is_finite() && yy.abs() <= 0.5 * h) {
        return Err(super::out_of_range(
            "y must lie within the rectangular cross-section",
        ));
    }
    Ok(moment * yy / i)
}
