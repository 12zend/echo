//! Wind-driven circulation tests (T-0286, PH-10-002, PH-10-001, PH-10-004).
//!
//! Independent checks used here:
//! - The Stommel closed form is tested against the PDE itself, with 4th-order finite
//!   differences of the returned streamfunction (the PDE is `beta psi_x + r nabla^2 psi = F`).
//! - Boundary values, the Sverdrup limit `r -> 0`, the western-layer width, and the zero
//!   net zonal transport (mass conservation) are checked against values computed
//!   independently of the closed form.
//! - The geostrophic and Ekman-pumping relations are checked by sign, by hand values, and
//!   by second-order convergence of finite-difference curls.
//!
//! Constants: Omega = 7.2921e-5 s^-1, R_e = 6.3781366e6 m (JPL phys_par, as in
//! `params/env/planet.toml`), g = 9.798 m s^-2 (`env.planet.surface_gravity`).

use std::f64::consts::PI;

use echo_core::units::{Acceleration, Density, Dimensionless, Frequency, Length};
use echo_hydro::circulation::geostrophic::{
    EQUATORIAL_LIMIT_RAD, geostrophic_velocity, geostrophic_velocity_at_latitude,
};
use echo_hydro::circulation::stommel::StommelGyre;
use echo_hydro::circulation::sverdrup::{beta_parameter, sverdrup_transport};
use echo_hydro::circulation::upwelling::ekman_pumping_velocity;
use echo_hydro::circulation::{Beta, CirculationError, StressCurl};

const OMEGA: f64 = 7.2921e-5;
const RADIUS: f64 = 6.3781366e6;
const G: f64 = 9.798;
const RHO: f64 = 1025.0;

/// Sample a function on the square `[0, L]^2` with 4th-order central differences.
/// `hx` is the step used in `x`; `hy` the step used in `y`.
fn d2x(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 16.0 * f(x + h) - 30.0 * f(x) + 16.0 * f(x - h) - f(x - 2.0 * h))
        / (12.0 * h * h)
}

fn d1x(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (-f(x + 2.0 * h) + 8.0 * f(x + h) - 8.0 * f(x - h) + f(x - 2.0 * h)) / (12.0 * h)
}

/// Stommel gyre on a basin of side `length` with `delta = r / beta = delta_over_l * length`.
///
/// The tests run in nondimensional units with `beta = 1` and `F0 = 1`, so the finite-difference
/// residual is not limited by round-off in a physically tiny `beta`. Every reported
/// residual is relative to `F0`, so the scaling is harmless.
fn gyre(length: f64, delta_over_l: f64) -> (StommelGyre, f64, f64, f64) {
    let beta = 1.0;
    let delta = delta_over_l * length;
    let r = beta * delta;
    let f0 = 1.0;
    let g = StommelGyre::new(
        Length::new(length),
        Beta::new(beta),
        Frequency::new(r),
        Acceleration::new(f0),
    )
    .expect("valid Stommel inputs");
    (g, beta, r, f0)
}

#[test]
fn stommel_solves_the_pde_with_4th_order_residual() {
    // Residual of beta psi_x + r (psi_xx + psi_yy) - F0 sin(pi y / L), relative to F0.
    let length = 1.0;
    for &ratio in &[0.1, 0.05] {
        let (g, beta, r, f0) = gyre(length, ratio);
        let psi = |x: f64, y: f64| g.streamfunction(Length::new(x), Length::new(y)).value();
        let h = 1.0e-3 * length;
        let mut worst = 0.0_f64;
        for ix in 1..20 {
            for iy in 1..20 {
                let x = length * ix as f64 / 20.0;
                let y = length * iy as f64 / 20.0;
                let psi_x = d1x(|s| psi(s, y), x, h);
                let psi_xx = d2x(|s| psi(s, y), x, h);
                let psi_yy = d2x(|s| psi(x, s), y, h);
                let forcing = f0 * (PI * y / length).sin();
                let res = beta * psi_x + r * (psi_xx + psi_yy) - forcing;
                worst = worst.max(res.abs() / f0);
            }
        }
        // The residual is the finite-difference truncation error of the 4th-order stencil,
        // which is about (h / delta)^4 in the layer. It must be far below 1e-5.
        assert!(
            worst < 1e-5,
            "delta/L = {ratio}: worst relative residual {worst}"
        );
    }
}

#[test]
fn streamfunction_vanishes_on_all_walls() {
    let length = 1.0;
    let (g, _, r, f0) = gyre(length, 0.1);
    // Scale of psi: the particular solution amplitude F0 / (r k^2).
    let k = PI / length;
    let scale = f0 / (r * k * k);
    for &t in &[0.0, 0.3, 0.7, 1.0] {
        let s = t * length;
        let west = g
            .streamfunction(Length::new(0.0), Length::new(s))
            .value()
            .abs();
        let east = g
            .streamfunction(Length::new(length), Length::new(s))
            .value()
            .abs();
        let south = g
            .streamfunction(Length::new(s), Length::new(0.0))
            .value()
            .abs();
        let north = g
            .streamfunction(Length::new(s), Length::new(length))
            .value()
            .abs();
        assert!(west / scale < 1e-12, "west wall psi = {west}");
        assert!(east / scale < 1e-12, "east wall psi = {east}");
        assert!(south / scale < 1e-12, "south wall psi = {south}");
        assert!(north / scale < 1e-12, "north wall psi = {north}");
    }
}

#[test]
fn boundary_layer_width_matches_r_over_beta() {
    // The e-folding length of the western layer is 1 / |m_-|. It equals delta / (1 + (k delta)^2)
    // at the analytic root, so the relative difference from delta is (k delta)^2 to leading order.
    let length = 1.0;
    for &ratio in &[0.05, 0.1] {
        let (g, _, _, _) = gyre(length, ratio);
        let delta = g.boundary_layer_width().value();
        assert!((delta - ratio * length).abs() / (ratio * length) < 1e-12);
        let decay = g.boundary_layer_decay_length().value();
        let k = PI / length;
        let rel = (decay / delta - 1.0).abs();
        // rel is -(k delta)^2 to leading order, so allow a 1% margin around that bound.
        assert!(
            rel <= 1.01 * (k * delta).powi(2),
            "delta/L = {ratio}: decay/delta - 1 = {rel}, bound {}",
            (k * delta).powi(2)
        );
    }
}

#[test]
fn sverdrup_interior_is_recovered_as_friction_vanishes() {
    // r -> 0 with delta/L = 1e-4: away from the western layer, V = (F0 / beta) sin(k y).
    let length = 1.0;
    let (g, beta, _, f0) = gyre(length, 1.0e-4);
    let y = 0.3 * length;
    let x = 0.5 * length;
    let v = g
        .meridional_transport(Length::new(x), Length::new(y))
        .value();
    let sverdrup = f0 / beta * (PI * y / length).sin();
    let rel = (v - sverdrup).abs() / sverdrup.abs();
    assert!(
        rel < 1e-3,
        "interior V = {v}, Sverdrup = {sverdrup}, rel {rel}"
    );
}

#[test]
fn zonal_transport_integrates_to_zero_mass_conservation() {
    // Net meridional transport across a zonal section of the closed basin is zero:
    // the Sverdrup interior return is carried by the western layer.
    let length = 1.0;
    let (g, beta, _, f0) = gyre(length, 0.05);
    let y = 0.4 * length;
    let n = 20_000;
    let h = length / n as f64;
    let mut sum = 0.0;
    for i in 0..=n {
        let x = i as f64 * h;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        sum += w * g
            .meridional_transport(Length::new(x), Length::new(y))
            .value();
    }
    let integral = sum * h / 3.0;
    let scale = f0 / beta * length;
    assert!(
        integral.abs() / scale < 1e-5,
        "net zonal transport {integral} vs scale {scale}"
    );
}

#[test]
fn western_boundary_flow_returns_southward_for_cyclonic_forcing() {
    // F0 > 0 (positive curl) drives northward interior transport and a southward western
    // return. The near-wall transport at y = L/2 must be negative.
    let length = 1.0;
    let (g, _, _, _) = gyre(length, 0.05);
    let y = 0.5 * length;
    let at_wall = g
        .meridional_transport(Length::new(0.0), Length::new(y))
        .value();
    let interior = g
        .meridional_transport(Length::new(0.5 * length), Length::new(y))
        .value();
    assert!(at_wall < 0.0, "western layer transport = {at_wall}");
    assert!(interior > 0.0, "interior transport = {interior}");
}

#[test]
fn rejects_non_positive_friction() {
    let length = Length::new(1.0e6);
    let beta = Beta::new(2.0e-11);
    let err = StommelGyre::new(length, beta, Frequency::new(0.0), Acceleration::new(1.0e-7));
    assert_eq!(err.err(), Some(CirculationError::InvalidInput));
}

#[test]
fn beta_parameter_at_30_degrees_matches_hand_value() {
    // beta = 2 Omega cos(30 deg) / R_e = 2 * 7.2921e-5 * 0.866025 / 6.3781366e6.
    let b = beta_parameter(
        Frequency::new(OMEGA),
        Length::new(RADIUS),
        30.0_f64.to_radians(),
    )
    .expect("valid")
    .value();
    let expected = 2.0 * OMEGA * (PI / 6.0).cos() / RADIUS;
    assert!((b - expected).abs() / expected < 1e-12);
    assert!((b - 1.9807e-11).abs() / 1.9807e-11 < 1e-3, "beta = {b}");
}

#[test]
fn sverdrup_transport_hand_value_and_sign() {
    // V = curl / (rho beta): curl = 1e-7 Pa m^-1, rho = 1025, beta = 2e-11 gives 4.878 m^2 s^-1.
    let v = sverdrup_transport(
        StressCurl::new(1.0e-7),
        Density::new(RHO),
        Beta::new(2.0e-11),
    )
    .expect("valid")
    .value();
    assert!((v - 4.8780).abs() < 1e-3, "V = {v}");
    let v_neg = sverdrup_transport(
        StressCurl::new(-1.0e-7),
        Density::new(RHO),
        Beta::new(2.0e-11),
    )
    .expect("valid")
    .value();
    assert!((v_neg + v).abs() < 1e-12 * v.abs());
}

#[test]
fn geostrophic_speed_for_1m_per_100km_slope_at_30_degrees() {
    // |u| = (g / f) * slope, with f = Omega at 30 degrees and slope = 1e-5.
    let f = 2.0 * OMEGA * 0.5;
    let (u, v) = geostrophic_velocity(
        Acceleration::new(G),
        Frequency::new(f),
        Dimensionless::new(0.0),
        Dimensionless::new(1.0e-5),
    )
    .expect("valid");
    assert!((u.value() + G / f * 1.0e-5).abs() < 1e-12);
    assert!(v.value().abs() < 1e-15);
    assert!(
        (u.value().abs() - 1.344).abs() < 2e-3,
        "|u| = {}",
        u.value()
    );
}

#[test]
fn geostrophic_flow_turns_right_of_the_slope_in_northern_hemisphere() {
    // Surface higher to the east (slope_x > 0) gives northward flow (v > 0) for f > 0.
    let (_, v) = geostrophic_velocity_at_latitude(
        Acceleration::new(G),
        Frequency::new(OMEGA),
        30.0_f64.to_radians(),
        Dimensionless::new(1.0e-5),
        Dimensionless::new(0.0),
    )
    .expect("valid");
    assert!(v.value() > 0.0);
    let (_, v_s) = geostrophic_velocity_at_latitude(
        Acceleration::new(G),
        Frequency::new(OMEGA),
        -30.0_f64.to_radians(),
        Dimensionless::new(1.0e-5),
        Dimensionless::new(0.0),
    )
    .expect("valid");
    assert!(
        v_s.value() < 0.0,
        "southern sign flip failed: {}",
        v_s.value()
    );
}

#[test]
fn geostrophic_relation_is_rejected_near_the_equator() {
    let slope = Dimensionless::new(1.0e-5);
    let below = geostrophic_velocity_at_latitude(
        Acceleration::new(G),
        Frequency::new(OMEGA),
        0.5 * EQUATORIAL_LIMIT_RAD,
        slope,
        slope,
    );
    assert_eq!(below.err(), Some(CirculationError::OutOfRange));
    let above = geostrophic_velocity_at_latitude(
        Acceleration::new(G),
        Frequency::new(OMEGA),
        1.5 * EQUATORIAL_LIMIT_RAD,
        slope,
        slope,
    );
    assert!(above.is_ok());
}

#[test]
fn curl_of_a_smooth_wind_converges_at_second_order() {
    // tau_x = tau0 sin(k y), tau_y = tau0 sin(k x): curl = tau0 k (cos(k x) - cos(k y)).
    let (tau0, k) = (0.1_f64, 2.0 * PI / 1.0e6);
    let tau_x = |y: f64| tau0 * (k * y).sin();
    let tau_y = |x: f64| tau0 * (k * x).sin();
    let exact = |x: f64, y: f64| tau0 * k * ((k * x).cos() - (k * y).cos());
    let (x0, y0) = (2.3e5, 1.1e5);
    let fd_curl = |h: f64| {
        (tau_y(x0 + h) - tau_y(x0 - h)) / (2.0 * h) - (tau_x(y0 + h) - tau_x(y0 - h)) / (2.0 * h)
    };
    let e1 = (fd_curl(2.0e3) - exact(x0, y0)).abs();
    let e2 = (fd_curl(1.0e3) - exact(x0, y0)).abs();
    let ratio = e1 / e2;
    assert!(
        ratio > 3.8 && ratio < 4.2,
        "error ratio {ratio} is not second order"
    );
}

#[test]
fn ekman_pumping_sign_and_hand_value() {
    // Cyclonic wind (curl > 0) in the NH gives upward motion. curl = 2e-7 Pa m^-1 at 30 degrees.
    let f = 2.0 * OMEGA * 0.5;
    let w = ekman_pumping_velocity(
        StressCurl::new(2.0e-7),
        Density::new(RHO),
        Frequency::new(f),
    )
    .expect("valid")
    .value();
    // w = 2e-7 / (1025 * 7.2921e-5) = 2.67580e-6 m s^-1 (about 0.23 m per day).
    assert!((w - 2.67580e-6).abs() / 2.67580e-6 < 1e-4, "w = {w}");
    assert!(w > 0.0);
    let w_s = ekman_pumping_velocity(
        StressCurl::new(2.0e-7),
        Density::new(RHO),
        Frequency::new(-f),
    )
    .expect("valid")
    .value();
    assert!(w_s < 0.0, "southern hemisphere sign: {w_s}");
    assert_eq!(
        ekman_pumping_velocity(StressCurl::new(1.0), Density::new(RHO), Frequency::new(0.0)).err(),
        Some(CirculationError::OutOfRange)
    );
}
