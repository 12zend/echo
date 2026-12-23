//! Fresnel (near-field) diffraction by a straight edge, the knife-edge problem.
//!
//! For a half-plane aperture at distance `z`, the normalized intensity at a
//! point at lateral distance `x` from the geometric edge (on the lit side for
//! `x > 0`) is
//! `I / I_u = ½ [(½ + C(v))² + (½ + S(v))²]`, with
//! `v = x √(2 / (λ z))`, `C(v) = ∫_0^v cos(π t²/2) dt`, `S(v) = ∫_0^v sin(π t²/2) dt`
//! (Born & Wolf, *Principles of Optics*, 7th ed., sec. 8.11). `I_u` is the
//! intensity with no obstacle. At the geometric edge `I = I_u / 4`.
//!
//! The Fresnel integrals are evaluated here by composite Simpson quadrature
//! (not by a rational approximation), with a node count that scales with `|v|`.
//!
//! Terms: PH-08-032

use std::f64::consts::PI;

use echo_core::units::Length;

use super::WaveError;

/// Composite Simpson rule on `[0, v]` with an even number of intervals.
fn simpson(f: impl Fn(f64) -> f64, v: f64, intervals: usize) -> f64 {
    let n = intervals + intervals % 2;
    let h = v / n as f64;
    let mut s = f(0.0) + f(v);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        s += w * f(i as f64 * h);
    }
    s * h / 3.0
}

/// Number of Simpson intervals used for the Fresnel integral up to `|v|`.
fn intervals_for(v: f64) -> usize {
    (4000.0 + 2000.0 * v.abs()).ceil() as usize
}

/// Fresnel integral `C(v) = ∫_0^v cos(π t² / 2) dt`.
///
/// Terms: PH-08-032
pub fn fresnel_c(v: f64) -> f64 {
    simpson(|t| (PI * t * t / 2.0).cos(), v, intervals_for(v))
}

/// Fresnel integral `S(v) = ∫_0^v sin(π t² / 2) dt`.
///
/// Terms: PH-08-032
pub fn fresnel_s(v: f64) -> f64 {
    simpson(|t| (PI * t * t / 2.0).sin(), v, intervals_for(v))
}

/// Fresnel number-like scale `v = x √(2 / (λ z))` for a lateral position `x`
/// from the geometric edge, wavelength `λ`, and distance `z`.
///
/// Terms: PH-08-032
pub fn edge_coordinate(x: Length, lambda: Length, distance: Length) -> Result<f64, WaveError> {
    let (l, z) = (lambda.value(), distance.value());
    if !(l.is_finite() && l > 0.0) {
        return Err(WaveError::InvalidWavelength);
    }
    if !(z.is_finite() && z > 0.0) {
        return Err(WaveError::InvalidSize);
    }
    Ok(x.value() * (2.0 / (l * z)).sqrt())
}

/// Normalized knife-edge intensity `I / I_u` at the edge coordinate `v`.
///
/// Terms: PH-08-032
pub fn knife_edge_intensity(v: f64) -> f64 {
    let a = 0.5 + fresnel_c(v);
    let b = 0.5 + fresnel_s(v);
    0.5 * (a * a + b * b)
}
