//! Rip currents and longshore currents (PH-10-020, PH-10-021).
//!
//! Rip current T0 estimate `u = sqrt(2 g Delta eta)`; a linear steady shallow-water
//! solution with bottom drag `r` driven by an alongshore-varying wave set-up
//! `eta(0, y) = Delta eta cos(k y)` at the shore and `eta = 0` offshore:
//! `eta(x, y) = Delta eta cos(k y) sinh(k (L - x)) / sinh(k L)`,
//! `u = -(g/r) d eta/dx`, `v = -(g/r) d eta/dy`. The velocity is divergence-free.
//!
//! Longshore current: Snell refraction `sin(alpha_b) / c_b = sin(alpha_0) / c_0`, the
//! radiation stress `S_xy = (1/8) rho g H^2 sin(alpha) cos(alpha)` and the steady balance
//! `dS_xy/dx = rho C_f |V| V` in the surf zone `H = gamma h`, `h = beta x`.
//!
//! Terms: PH-10-020, PH-10-021

use echo_core::units::{Acceleration, Density, Length, Velocity};

/// Bernoulli-type rip-current estimate `u = sqrt(2 g Delta eta)`.
///
/// Terms: PH-10-020
pub fn rip_current_estimate(delta_eta: Length<f64>, gravity: Acceleration<f64>) -> Velocity<f64> {
    Velocity::new((2.0 * gravity.value() * delta_eta.value().max(0.0)).sqrt())
}

/// Linear steady rip-current velocity field on an `nx` by `ny` grid.
///
/// `x` runs from the shore (`0`) to `length` offshore; `y` is alongshore periodic.
/// Returns `(u, v)` row-major `ny * nx`, with `u > 0` offshore.
///
/// Terms: PH-10-020
#[allow(clippy::too_many_arguments)]
pub fn rip_current_grid(
    nx: usize,
    ny: usize,
    length: Length<f64>,
    width: Length<f64>,
    delta_eta: Length<f64>,
    gravity: Acceleration<f64>,
    drag_rate: f64,
) -> (Vec<Velocity<f64>>, Vec<Velocity<f64>>) {
    let l = length.value();
    let w = width.value();
    let k = 2.0 * std::f64::consts::PI / w;
    let amp = delta_eta.value();
    let g = gravity.value();
    let mut u = Vec::with_capacity(nx * ny);
    let mut v = Vec::with_capacity(nx * ny);
    for j in 0..ny {
        let y = (j as f64 + 0.5) / ny as f64 * w;
        for i in 0..nx {
            let x = (i as f64 + 0.5) / nx as f64 * l;
            let sh = (k * (l - x)).sinh();
            let ch = (k * (l - x)).cosh();
            let denom = (k * l).sinh();
            let uu = g / drag_rate * amp * k * (k * y).cos() * ch / denom;
            let vv = g / drag_rate * amp * k * (k * y).sin() * sh / denom;
            u.push(Velocity::new(uu));
            v.push(Velocity::new(vv));
        }
    }
    (u, v)
}

/// Snell refraction: breaker angle `alpha_b` from offshore angle `alpha_0` and wave
/// speeds `c_0` (offshore) and `c_b` (at breaking depth).
///
/// Returns `None` when the ratio exceeds one (total reflection).
///
/// Terms: PH-10-021
pub fn snell_breaker_angle(alpha0: f64, c0: f64, cb: f64) -> Option<f64> {
    let s = cb / c0 * alpha0.sin();
    if s.abs() > 1.0 { None } else { Some(s.asin()) }
}

/// Longshore radiation stress `S_xy = (1/8) rho g H^2 sin(alpha) cos(alpha)`.
///
/// Terms: PH-10-021
pub fn radiation_stress_xy(
    density: Density<f64>,
    gravity: Acceleration<f64>,
    height: Length<f64>,
    angle: f64,
) -> f64 {
    0.125 * density.value() * gravity.value() * height.value().powi(2) * angle.sin() * angle.cos()
}

/// Longshore current profile across the surf zone.
///
/// `x` runs from the shoreline to the breaker line `x_b = h_b / beta`. `H = gamma h`,
/// `h = beta x`, and the angle follows Snell's law with `c = sqrt(g h)` and offshore
/// `c_0 = g T / (2 pi)`. The steady balance `dS_xy/dx = rho C_f |V| V` gives
/// `V = sign(S_xy) sqrt(|dS_xy/dx| / (rho C_f))`. Returns `(x, V)` samples.
///
/// Terms: PH-10-021
#[allow(clippy::too_many_arguments)]
pub fn longshore_profile(
    samples: usize,
    breaker_depth: Length<f64>,
    beach_slope: f64,
    period: f64,
    offshore_angle: f64,
    breaker_index: f64,
    density: Density<f64>,
    gravity: Acceleration<f64>,
    friction: f64,
) -> Vec<(f64, f64)> {
    let g = gravity.value();
    let rho = density.value();
    let hb = breaker_depth.value();
    let c0 = g * period / (2.0 * std::f64::consts::PI);
    let xb = hb / beach_slope;
    let sxy = |h: f64| -> f64 {
        let cb = (g * h).sqrt();
        let alpha = match snell_breaker_angle(offshore_angle, c0, cb) {
            Some(a) => a,
            None => return 0.0,
        };
        let height = breaker_index * h;
        radiation_stress_xy(density, gravity, Length::new(height), alpha)
    };
    let mut out = Vec::with_capacity(samples);
    let dx = xb / samples as f64;
    for i in 0..samples {
        let x = (i as f64 + 0.5) * dx;
        let h = beach_slope * x;
        let d = 1.0e-4 * hb;
        let h_lo = (h - d).max(1.0e-6);
        let h_hi = h + d;
        let dsdx = (sxy(h_hi) - sxy(h_lo)) / (h_hi - h_lo) * beach_slope;
        let v = (dsdx.abs() / (rho * friction)).sqrt() * dsdx.signum();
        out.push((x, v));
    }
    out
}

/// Integrates a refracted ray across a uniform beach slope by RK4 and returns the angle
/// at depth `breaker_depth`.
///
/// The ray equations in a medium with phase speed `c(h) = sqrt(g h)` and constant
/// alongshore wavenumber are `dx/ds = cos(alpha)`, `dy/ds = sin(alpha)`,
/// `d alpha/ds = -(1/c) dc/dh sin(alpha) dh/ds`, with `dh/ds = beta cos(alpha)`.
/// This is an independent numerical route to Snell's law.
///
/// Terms: PH-10-021
pub fn ray_trace_breaker_angle(
    alpha0: f64,
    offshore_depth: Length<f64>,
    breaker_depth: Length<f64>,
    beach_slope: f64,
    period: f64,
    gravity: Acceleration<f64>,
) -> f64 {
    let g = gravity.value();
    let beta = beach_slope;
    let _ = beta;
    let mut alpha = alpha0;
    let h0 = offshore_depth.value();
    let target = breaker_depth.value();
    let dh = (target - h0) / 1000.0;
    let omega_wave = std::f64::consts::TAU / period;
    let c_at = |hh: f64| -> f64 {
        // Solve omega^2 = g k tanh(k h) for k by bisection, then c = omega / k.
        let target_w2 = omega_wave * omega_wave;
        let mut lo = 1.0e-9_f64;
        let mut hi = 1.0_f64;
        while g * hi * (hi * hh).tanh() < target_w2 {
            hi *= 2.0;
        }
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            if g * mid * (mid * hh).tanh() < target_w2 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let k = 0.5 * (lo + hi);
        omega_wave / k
    };
    let deriv = |a: f64, hh: f64| -> f64 {
        let eps = 1.0e-4 * hh.max(1.0);
        let dcdh = (c_at(hh + eps) - c_at((hh - eps).max(1.0e-3))) / (2.0 * eps);
        a.tan() / c_at(hh) * dcdh
    };
    for i in 0..1000 {
        let h = h0 + dh * i as f64;
        let k1 = deriv(alpha, h);
        let k2 = deriv(alpha + 0.5 * dh * k1, h + 0.5 * dh);
        let k3 = deriv(alpha + 0.5 * dh * k2, h + 0.5 * dh);
        let k4 = deriv(alpha + dh * k3, h + dh);
        alpha += dh / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    alpha
}
