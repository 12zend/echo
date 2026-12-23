//! Deep-water Stokes waves to second order, and the third-order phase-speed correction.
//!
//! Profile (deep water, Stokes 1847; standard second-order form, edition not yet verified):
//! `eta(theta) = a cos(theta) + (k a^2 / 2) cos(2 theta)`, `theta = k x - omega t`.
//! Phase speed to third order (Stokes 1847): `c = c0 (1 + (k a)^2 / 2)` with `c0 = sqrt(g / k)`.
//! Both are valid for `k a << 1`, away from the breaking limit (PH-05-038).
//!
//! Terms: PH-05-037

use echo_core::units::{Acceleration, InverseLength, Length, Velocity};

/// Surface elevation of a deep-water wave to second order at phase `theta` (rad).
///
/// Terms: PH-05-037 (T1 correction)
pub fn second_order_elevation(
    amplitude: Length<f64>,
    wavenumber: InverseLength<f64>,
    theta: f64,
) -> Length<f64> {
    let a = amplitude.value();
    let k = wavenumber.value();
    Length::new(a * theta.cos() + 0.5 * k * a * a * (2.0 * theta).cos())
}

/// Phase speed of a deep-water Stokes wave to third order, `c0 (1 + (k a)^2 / 2)`.
///
/// Terms: PH-05-037 (T1 correction)
pub fn third_order_phase_speed(
    gravity: Acceleration<f64>,
    wavenumber: InverseLength<f64>,
    amplitude: Length<f64>,
) -> Velocity<f64> {
    let k = wavenumber.value();
    let c0 = (gravity.value() / k).sqrt();
    let ka = k * amplitude.value();
    Velocity::new(c0 * (1.0 + 0.5 * ka * ka))
}
