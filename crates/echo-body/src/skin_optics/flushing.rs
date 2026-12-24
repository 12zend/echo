//! Flushing (PH-15-039): Poiseuille flow from a numerically integrated
//! parabolic velocity profile and the skin blood-volume fraction.
//!
//! Terms: PH-15-039

use echo_core::units::{Length, Pressure};

/// Volumetric flow rate through a vessel, computed by Simpson integration of
/// the parabolic velocity profile `v(r) = dP (R^2 - r^2) / (4 mu L)` over the
/// circular cross-section.
///
/// `viscosity` is in Pa s; returns m^3 s^-1.
///
/// Terms: PH-15-039
pub fn poiseuille_flow(
    pressure_drop: Pressure,
    radius: Length,
    viscosity: f64,
    length: Length,
) -> f64 {
    let dp = pressure_drop.value();
    let r = radius.value();
    let l = length.value();
    if viscosity <= 0.0 || l <= 0.0 || r <= 0.0 {
        return 0.0;
    }
    let n = 200usize;
    let dr = r / n as f64;
    let velocity = |rho: f64| dp * (r * r - rho * rho) / (4.0 * viscosity * l);
    let integrand = |rho: f64| 2.0 * std::f64::consts::PI * rho * velocity(rho);
    let mut sum = integrand(0.0) + integrand(r);
    for i in 1..n {
        let rho = i as f64 * dr;
        let w = if i % 2 == 0 { 2.0 } else { 4.0 };
        sum += w * integrand(rho);
    }
    sum * dr / 3.0
}

/// Skin blood-volume fraction from the baseline fraction and vessel dilation
/// factor `g` (1 = resting).
///
/// Terms: PH-15-039
pub fn blood_fraction(baseline: f64, dilation: f64) -> f64 {
    (baseline * dilation).max(0.0)
}
