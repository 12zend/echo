//! Subduction geometry and half-space cooling of the oceanic lithosphere.
//!
//! Terms: PH-13-002

use echo_core::units::{Length, Temperature, Time};

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.0
}

/// Represents `erf(x)` using the Maclaurin series (exact for the arguments used
/// here, |x| <= 4) and an asymptotic `erfc` beyond that.
///
/// Terms: PH-13-002
pub fn erf(x: f64) -> f64 {
    if x < 0.0 {
        return -erf(-x);
    }
    if x <= 4.0 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        for n in 1..=80 {
            term *= -x2 / n as f64;
            let add = term / (2 * n + 1) as f64;
            sum += add;
            if add.abs() < 1.0e-17 * sum.abs() {
                break;
            }
        }
        return 2.0 / std::f64::consts::PI.sqrt() * sum;
    }
    // Asymptotic erfc for large x (enough for visual temperature fields).
    let inv2 = 1.0 / (2.0 * x * x);
    let series = 1.0 - inv2 + 3.0 * inv2 * inv2 - 15.0 * inv2 * inv2 * inv2;
    let erfc = (-x * x).exp() / (x * std::f64::consts::PI.sqrt()) * series;
    (1.0 - erfc).clamp(-1.0, 1.0)
}

/// Inverse of [`erf`] on `(0, 1)`, found by bisection.
///
/// Terms: PH-13-002
pub fn inverse_erf(target: f64) -> Result<f64, &'static str> {
    if !positive(target) || target >= 1.0 {
        return Err("erf inverse requires 0 < target < 1");
    }
    let (mut lo, mut hi) = (0.0, 4.0);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if erf(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Temperature of a half-space at `depth` and `age`:
/// `T = T_s + (T_m - T_s) erf(z / (2 sqrt(kappa t)))`.
///
/// Terms: PH-13-002
pub fn half_space_temperature(
    depth: Length,
    age: Time,
    kappa: f64,
    surface: Temperature,
    mantle: Temperature,
) -> Result<Temperature, &'static str> {
    if !positive(kappa) || !positive(age.value()) {
        return Err("thermal diffusivity and age must be positive");
    }
    let z = depth.value();
    if z < 0.0 {
        return Err("depth must be non-negative");
    }
    let arg = z / (2.0 * (kappa * age.value()).sqrt());
    Ok(Temperature::new(
        surface.value() + (mantle.value() - surface.value()) * erf(arg),
    ))
}

/// Depth of the isotherm at `ratio = (T_c - T_s)/(T_m - T_s)`:
/// `h = 2 erf^-1(ratio) sqrt(kappa t)`.
///
/// Terms: PH-13-002
pub fn isotherm_depth(age: Time, kappa: f64, ratio: f64) -> Result<Length, &'static str> {
    if !positive(kappa) || !positive(age.value()) {
        return Err("thermal diffusivity and age must be positive");
    }
    let inv = inverse_erf(ratio)?;
    Ok(Length::new(2.0 * inv * (kappa * age.value()).sqrt()))
}

/// Depth of a subduction plane below the trench: `z = (x - x_t) tan(dip)`.
///
/// For `x < x_t` the slab has not started and the depth is zero.
///
/// Terms: PH-13-002
pub fn slab_depth(horizontal_distance: Length, trench_x: Length, dip: f64) -> Length {
    if !positive(dip) || dip >= std::f64::consts::FRAC_PI_2 {
        return Length::new(0.0);
    }
    let dx = (horizontal_distance.value() - trench_x.value()).max(0.0);
    Length::new(dx * dip.tan())
}
