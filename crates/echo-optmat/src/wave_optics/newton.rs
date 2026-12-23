//! Newton's rings: thin-film interference in the air gap between a convex
//! surface of radius `R` and a flat plate.
//!
//! The gap thickness at radius `r` is `d(r) = R − √(R² − r²)`. A dark ring
//! (two-beam, equal amplitudes, one phase reversal at the glass–air reflection)
//! satisfies `2 d = m λ`, so `r_m = √(m λ R − m² λ² / 4)` exactly. The paraxial
//! form `r_m ≈ √(m λ R)` holds when `m λ ≪ R`.
//!
//! Terms: PH-08-105

use echo_core::units::Length;

use super::WaveError;

fn check_radius(radius: Length) -> Result<f64, WaveError> {
    let r = radius.value();
    if r.is_finite() && r > 0.0 {
        Ok(r)
    } else {
        Err(WaveError::InvalidSize)
    }
}

/// Air-gap thickness at radius `r` for a surface of curvature radius `radius`,
/// `d(r) = R − √(R² − r²)`.
///
/// Terms: PH-08-105
pub fn gap_thickness(radius: Length, r: Length) -> Result<Length, WaveError> {
    let big_r = check_radius(radius)?;
    let x = r.value();
    if !(x.is_finite() && x.abs() <= big_r) {
        return Err(WaveError::OutsideValidity);
    }
    Ok(Length::new(big_r - (big_r * big_r - x * x).sqrt()))
}

/// Exact radius of dark ring `m` (m = 0 is the contact point), from `2 d(r) = m λ`.
///
/// Terms: PH-08-105
pub fn dark_ring_radius(radius: Length, lambda: Length, m: u32) -> Result<Length, WaveError> {
    let big_r = check_radius(radius)?;
    let l = lambda.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(WaveError::InvalidWavelength);
    }
    let k = f64::from(m);
    let inside = k * l * big_r - k * k * l * l / 4.0;
    if inside < 0.0 {
        return Err(WaveError::OutsideValidity);
    }
    Ok(Length::new(inside.sqrt()))
}

/// Paraxial radius of dark ring `m`, `√(m λ R)`.
///
/// Terms: PH-08-105
pub fn paraxial_dark_ring_radius(
    radius: Length,
    lambda: Length,
    m: u32,
) -> Result<Length, WaveError> {
    let big_r = check_radius(radius)?;
    let l = lambda.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(WaveError::InvalidWavelength);
    }
    Ok(Length::new((f64::from(m) * l * big_r).sqrt()))
}

/// Two-beam intensity of the gap, normalized to 1, for thickness `d`:
/// `I / I_max = sin²(2π d / λ)` (equal amplitudes, one reversal of phase).
/// Zero at `2 d = m λ`, which gives the dark rings.
///
/// Terms: PH-08-105
pub fn two_beam_intensity(thickness: Length, lambda: Length) -> Result<f64, WaveError> {
    let l = lambda.value();
    if !(l.is_finite() && l > 0.0) {
        return Err(WaveError::InvalidWavelength);
    }
    let s = (2.0 * std::f64::consts::PI * thickness.value() / l).sin();
    Ok(s * s)
}
