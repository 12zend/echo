//! Piloerection (PH-15-040): follicle cone bumps, surface normals and
//! shading.
//!
//! Terms: PH-15-040

use echo_core::units::Length;

/// Maximum tilt angle of a follicle as a function of muscle activation
/// (`theta = theta_max * a`; linear T1 relation from the card).
///
/// Terms: PH-15-040
pub fn follicle_tilt(activation: f64, theta_max: f64) -> f64 {
    theta_max * activation.clamp(0.0, 1.0)
}

/// Slope angle of a cone bump from its height and radius, using a numerical
/// gradient of the height field rather than the analytic `atan(h/R)`.
///
/// Terms: PH-15-040
pub fn cone_slope_angle_numeric(height: Length, radius: Length) -> f64 {
    let h = height.value();
    let r = radius.value().max(1.0e-12);
    let eps = r * 1.0e-5;
    let x = eps;
    let z_plus = h * (1.0 - (x + eps).abs() / r).max(0.0);
    let z_minus = h * (1.0 - (x - eps).abs() / r).max(0.0);
    let slope = (z_plus - z_minus) / (2.0 * eps);
    slope.abs().atan()
}

/// Height field of a cone bump of radius `radius` and height `height` at
/// offset `distance` from its centre.
///
/// Terms: PH-15-040
pub fn cone_height(height: Length, radius: Length, distance: Length) -> Length {
    let r = radius.value();
    if r <= 0.0 {
        return Length::new(0.0);
    }
    let t = 1.0 - distance.value() / r;
    Length::new(height.value() * t.clamp(0.0, 1.0))
}

/// Numerical average of the full surface tilt angle of a cone bump over the
/// square `[-R, R] x [-R, R]`.
///
/// The analytic average over that square is `(pi/4) atan(h/R)` because the
/// cone side has constant slope and covers pi R^2 of the 4 R^2 area.
///
/// Terms: PH-15-040
pub fn mean_normal_tilt(height: Length, radius: Length) -> f64 {
    let h = height.value();
    let r = radius.value();
    if r <= 0.0 {
        return 0.0;
    }
    let n = 64usize;
    let step = 2.0 * r / n as f64;
    let z = |x: f64, y: f64| {
        let d = (x * x + y * y).sqrt();
        h * (1.0 - d / r).max(0.0)
    };
    let mut sum = 0.0;
    for iy in 0..n {
        for ix in 0..n {
            let x = -r + (ix as f64 + 0.5) * step;
            let y = -r + (iy as f64 + 0.5) * step;
            let eps = step * 0.25;
            let gx = (z(x + eps, y) - z(x - eps, y)) / (2.0 * eps);
            let gy = (z(x, y + eps) - z(x, y - eps)) / (2.0 * eps);
            let angle = (gx * gx + gy * gy).sqrt().atan();
            sum += angle;
        }
    }
    sum / (n * n) as f64
}

/// Shading factor from a height-field gradient and a fixed light direction.
/// The result is bounded to `0.35..=1.0` so shadowed sides stay readable.
///
/// Terms: PH-15-040
pub fn height_field_shade(slope_x: f64, slope_y: f64, light: [f64; 3]) -> f64 {
    let n = [-slope_x, -slope_y, 1.0];
    let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
    let dot = ((n[0] * light[0] + n[1] * light[1] + n[2] * light[2]) / len).clamp(0.0, 1.0);
    0.35 + 0.65 * dot
}
