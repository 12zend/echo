//! Ekman layer tests (T-0286, PH-10-002, PH-10-001).
//!
//! The reference for the closed-form Ekman spiral is a numerical shooting integration of
//! the steady ODE `A u_zz = -f v`, `A v_zz = f u` from 15 Ekman depths below the surface,
//! using RK4. Its surface stress is matched to `tau / (rho A)` by a 2 x 2 linear solve.
//! The transport is checked against the depth integral of the numerical profile.
//!
//! Constants: Omega = 7.2921e-5 s^-1 (`env.planet.angular_velocity`), rho_0 = 1025 kg m^-3
//! (representative value, not verified against TEOS-10), A_z = 0.01 m^2 s^-1 (test value).

use echo_core::units::{Density, Frequency, Length, Pressure};
use echo_hydro::circulation::KinematicViscosity;
use echo_hydro::circulation::ekman::{ekman_depth_scale, ekman_transport, ekman_velocity};

const OMEGA: f64 = 7.2921e-5;
const RHO: f64 = 1025.0;
const AZ: f64 = 0.01;

fn coriolis_at(lat_deg: f64) -> f64 {
    2.0 * OMEGA * (lat_deg.to_radians()).sin()
}

/// Right-hand side of the steady ODE in depth `d` (positive downward), state
/// `[u, v, u_d, v_d]`. `A u_dd = -f v` and `A v_dd = f u` (second derivatives are the same
/// in `z` and `d`).
fn rhs(f: f64, s: [f64; 4]) -> [f64; 4] {
    [s[2], s[3], -f * s[1] / AZ, f * s[0] / AZ]
}

/// Integrates from `d_deep` up to the surface with RK4 and `n` steps. Returns the profile
/// as `(d, u, v)` samples from the deep end to the surface.
fn shoot(f: f64, d_deep: f64, n: usize, init: [f64; 4]) -> Vec<(f64, f64, f64)> {
    let h = -d_deep / n as f64;
    let mut s = init;
    let mut d = d_deep;
    let mut out = Vec::with_capacity(n + 1);
    out.push((d, s[0], s[1]));
    for _ in 0..n {
        let k1 = rhs(f, s);
        let s2: [f64; 4] = core::array::from_fn(|i| s[i] + 0.5 * h * k1[i]);
        let k2 = rhs(f, s2);
        let s3: [f64; 4] = core::array::from_fn(|i| s[i] + 0.5 * h * k2[i]);
        let k3 = rhs(f, s3);
        let s4: [f64; 4] = core::array::from_fn(|i| s[i] + h * k3[i]);
        let k4 = rhs(f, s4);
        s = core::array::from_fn(|i| s[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
        d += h;
        out.push((d, s[0], s[1]));
    }
    out
}

/// Numerical Ekman profile `(u, v)` at depth `d` (metres, positive down) for surface stress
/// `(tau_x, tau_y)`, by shooting. Returns the surface-matched profile as a closure-free
/// sample list with the same depth grid.
fn numerical_profile(
    f: f64,
    tau_x: f64,
    tau_y: f64,
    d_deep: f64,
    n: usize,
) -> Vec<(f64, f64, f64)> {
    let s1 = shoot(f, d_deep, n, [0.0, 0.0, 1.0, 0.0]);
    let s2 = shoot(f, d_deep, n, [0.0, 0.0, 0.0, 1.0]);
    // Surface slopes: u_d(0) = -tau_x / (rho A), v_d(0) = -tau_y / (rho A).
    let (u1, v1) = slope_at_surface(f, d_deep, n, [0.0, 0.0, 1.0, 0.0]);
    let (u2, v2) = slope_at_surface(f, d_deep, n, [0.0, 0.0, 0.0, 1.0]);
    let (bu, bv) = (-tau_x / (RHO * AZ), -tau_y / (RHO * AZ));
    // [u1 u2; v1 v2] (a, b) = (bu, bv)
    let det = u1 * v2 - u2 * v1;
    let a = (bu * v2 - u2 * bv) / det;
    let b = (u1 * bv - bu * v1) / det;
    s1.iter()
        .zip(s2.iter())
        .map(|(p, q)| (p.0, a * p.1 + b * q.1, a * p.2 + b * q.2))
        .collect()
}

/// Slope `(u_d, v_d)` at the surface of a shot, by re-integrating the state and reading
/// the last derivative.
fn slope_at_surface(f: f64, d_deep: f64, n: usize, init: [f64; 4]) -> (f64, f64) {
    let h = -d_deep / n as f64;
    let mut s = init;
    for _ in 0..n {
        let k1 = rhs(f, s);
        let s2: [f64; 4] = core::array::from_fn(|i| s[i] + 0.5 * h * k1[i]);
        let k2 = rhs(f, s2);
        let s3: [f64; 4] = core::array::from_fn(|i| s[i] + 0.5 * h * k2[i]);
        let k3 = rhs(f, s3);
        let s4: [f64; 4] = core::array::from_fn(|i| s[i] + h * k3[i]);
        let k4 = rhs(f, s4);
        s = core::array::from_fn(|i| s[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]));
    }
    (s[2], s[3])
}

fn closed_form(depth: f64, tau_x: f64, tau_y: f64, lat_deg: f64) -> (f64, f64) {
    let (u, v) = ekman_velocity(
        Length::new(depth),
        Pressure::new(tau_x),
        Pressure::new(tau_y),
        Density::new(RHO),
        Frequency::new(coriolis_at(lat_deg)),
        KinematicViscosity::new(AZ),
    )
    .expect("valid Ekman inputs");
    (u.value(), v.value())
}

#[test]
fn depth_scale_matches_hand_value() {
    // D = sqrt(2 A / f) with f from 30 degrees (f = Omega): sqrt(0.02 / 7.2921e-5) = 16.5611 m.
    let d = ekman_depth_scale(
        Frequency::new(coriolis_at(30.0)),
        KinematicViscosity::new(AZ),
    )
    .expect("valid")
    .value();
    let expected = (2.0 * AZ / OMEGA).sqrt(); // sin 30 = 1/2 makes f = Omega exactly
    assert!((d - expected).abs() / expected < 1e-12, "D = {d}");
    assert!((d - 16.5611).abs() < 1e-4, "D = {d}");
}

#[test]
fn transport_matches_tau_over_rho_f_at_30_degrees() {
    // |M| = tau / (rho f), with tau = 0.10 Pa, f = Omega at 30 degrees.
    let (mx, my) = ekman_transport(
        Pressure::new(0.10),
        Pressure::new(0.0),
        Density::new(RHO),
        Frequency::new(coriolis_at(30.0)),
    )
    .expect("valid");
    let expected = 0.10 / (RHO * OMEGA);
    assert!(
        (my.value() + expected).abs() / expected < 1e-12,
        "M_y = {}",
        my.value()
    );
    assert!(mx.value().abs() < 1e-15, "M_x = {}", mx.value());
    assert!((expected - 1.3376).abs() < 1e-3, "|M| = {expected}");
}

#[test]
fn closed_form_spiral_matches_numerical_shooting() {
    let (tau_x, tau_y) = (0.10, 0.05);
    let d_e = std::f64::consts::PI * (2.0 * AZ / coriolis_at(30.0)).sqrt();
    let dd = (2.0 * AZ / coriolis_at(30.0)).sqrt();
    let profile = numerical_profile(coriolis_at(30.0), tau_x, tau_y, 15.0 * dd, 60_000);
    let at = |d: f64| {
        profile
            .iter()
            .min_by(|a, b| (a.0 - d).abs().total_cmp(&(b.0 - d).abs()))
            .copied()
            .expect("non-empty")
    };
    for &target in &[0.0, 0.25 * dd, dd, d_e, 3.0 * dd] {
        // Evaluate the closed form at the exact depth of the nearest grid sample.
        let (d, u_n, v_n) = at(target);
        let (u_c, v_c) = closed_form(d, tau_x, tau_y, 30.0);
        let scale = (u_n * u_n + v_n * v_n).sqrt().max(1e-30);
        let err = ((u_c - u_n).powi(2) + (v_c - v_n).powi(2)).sqrt() / scale;
        assert!(
            err < 1e-6,
            "depth {d}: closed ({u_c}, {v_c}) vs numerical ({u_n}, {v_n}), rel {err}"
        );
    }
}

#[test]
fn surface_drift_is_45_degrees_right_of_wind_in_northern_hemisphere() {
    // Wind toward +x: the surface current should point to the south-east (right of wind).
    let (u, v) = closed_form(0.0, 0.1, 0.0, 30.0);
    let angle = v.atan2(u).to_degrees();
    assert!((angle + 45.0).abs() < 1e-9, "surface angle = {angle}");
    // Southern hemisphere mirror: the drift turns to the left (north-east).
    let (u_s, v_s) = closed_form(0.0, 0.1, 0.0, -30.0);
    let angle_s = v_s.atan2(u_s).to_degrees();
    assert!(
        (angle_s - 45.0).abs() < 1e-9,
        "southern surface angle = {angle_s}"
    );
}

#[test]
fn velocity_reverses_at_ekman_depth() {
    // At D_E = pi D the phase has turned by pi, so W(D_E) = -W(0) exp(-pi).
    let dd = (2.0 * AZ / coriolis_at(30.0)).sqrt();
    let d_e = std::f64::consts::PI * dd;
    let (u0, v0) = closed_form(0.0, 0.1, 0.05, 30.0);
    let (ue, ve) = closed_form(d_e, 0.1, 0.05, 30.0);
    let damp = (-std::f64::consts::PI).exp();
    let mag = u0.hypot(v0);
    assert!(
        (ue + damp * u0).hypot(ve + damp * v0) < 1e-12 * mag,
        "W(D_E) = ({ue}, {ve})"
    );
}

#[test]
fn depth_integral_of_profile_equals_transport() {
    let (tau_x, tau_y) = (0.10, 0.05);
    let f = coriolis_at(30.0);
    let dd = (2.0 * AZ / f).sqrt();
    let profile = numerical_profile(f, tau_x, tau_y, 15.0 * dd, 60_000);
    // Integrate from the surface downward: trapezoid over d in [0, 15 D].
    let mut mx = 0.0;
    let mut my = 0.0;
    for w in profile.windows(2) {
        let (a, b) = (w[0], w[1]);
        // The samples run from the deep end to the surface, so the depth step is a.0 - b.0 > 0
        // when a is deeper. Integrate with |dd| to keep the sign positive.
        let h = (a.0 - b.0).abs();
        mx += 0.5 * h * (a.1 + b.1);
        my += 0.5 * h * (a.2 + b.2);
    }
    let (mx_c, my_c) = {
        let (mx_c, my_c) = ekman_transport(
            Pressure::new(tau_x),
            Pressure::new(tau_y),
            Density::new(RHO),
            Frequency::new(f),
        )
        .map(|(a, b)| (a.value(), b.value()))
        .expect("valid");
        (mx_c, my_c)
    };
    assert!(
        (mx - mx_c).abs() / mx_c.abs() < 1e-4,
        "M_x numerical {mx} vs closed {mx_c}"
    );
    assert!(
        (my - my_c).abs() / my_c.abs() < 1e-4,
        "M_y numerical {my} vs closed {my_c}"
    );
}
