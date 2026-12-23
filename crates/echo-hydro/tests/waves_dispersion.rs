//! Dispersion relation of linear surface waves (PH-05-035, PH-05-036, PH-05-037).
//!
//! Reference values are analytic limits, the closed-form minimum phase speed, and numerical
//! derivatives, not the code under test. Constants: g = 9.80665 m s^-2 (standard, exact
//! definition); rho = 998.2 kg m^-3 and sigma = 0.0728 N m^-1 for water near 20 °C (IAPWS-IF97
//! and CRC Handbook; both unverified against the text).

use echo_core::units::{Acceleration, Density, InverseLength, Length};
use echo_hydro::waves::dispersion::{
    FluidProperties, SurfaceTension, WaterDepth, angular_frequency, capillary_length,
    group_velocity, minimum_phase_speed, phase_speed, wavenumber_from_frequency,
};

const G: f64 = 9.80665;
const RHO: f64 = 998.2;
const SIGMA: f64 = 0.0728;

fn water() -> FluidProperties {
    FluidProperties {
        gravity: Acceleration::new(G),
        density: Density::new(RHO),
        surface_tension: SurfaceTension::new(SIGMA),
    }
}

fn gravity_only() -> FluidProperties {
    FluidProperties {
        surface_tension: SurfaceTension::new(0.0),
        ..water()
    }
}

fn capillary_only() -> FluidProperties {
    FluidProperties {
        gravity: Acceleration::new(0.0),
        ..water()
    }
}

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn deep_gravity_wave_satisfies_omega_squared_equals_g_k() {
    let fluid = gravity_only();
    for &k in &[0.1, 0.5, 2.0, 10.0] {
        let w = angular_frequency(InverseLength::new(k), &fluid, WaterDepth::Infinite).value();
        assert!(
            rel(w * w, G * k) < 1e-12,
            "k={k}: omega^2={} vs gk={}",
            w * w,
            G * k
        );
    }
}

#[test]
fn pure_capillary_deep_wave_satisfies_omega_squared_equals_sigma_k3_over_rho() {
    let fluid = capillary_only();
    for &k in &[100.0, 500.0, 2000.0] {
        let w = angular_frequency(InverseLength::new(k), &fluid, WaterDepth::Infinite).value();
        let exact = SIGMA * k * k * k / RHO;
        assert!(rel(w * w, exact) < 1e-12, "k={k}");
    }
}

#[test]
fn shallow_limit_is_nondispersive_with_error_of_second_order_in_kh() {
    // tanh(x)/x = 1 - x^2/3 + ..., so (c / c0)^2 = 1 - (kh)^2/3 + ..., c / c0 = 1 - (kh)^2/6.
    // Check the relative error scales with (kh)^2 by halving kh (ratio near 4).
    let fluid = gravity_only();
    let h = 0.5;
    let c0 = (G * h).sqrt();
    let err_at = |kh: f64| {
        let k = kh / h;
        let c = phase_speed(
            InverseLength::new(k),
            &fluid,
            WaterDepth::Finite(Length::new(h)),
        )
        .value();
        (c0 - c) / c0
    };
    let e1 = err_at(0.02);
    let e2 = err_at(0.01);
    assert!(rel(e1, 0.02 * 0.02 / 6.0) < 1e-3, "leading term e1={e1}");
    let ratio = e1 / e2;
    assert!((ratio - 4.0).abs() < 0.01, "order-2 ratio {ratio}");
}

#[test]
fn finite_depth_matches_tanh_form_and_deep_limit() {
    let fluid = water();
    let k = InverseLength::new(3.0);
    let deep = angular_frequency(k, &fluid, WaterDepth::Infinite).value();
    let very_deep = angular_frequency(k, &fluid, WaterDepth::Finite(Length::new(50.0))).value();
    assert!(rel(very_deep, deep) < 1e-12, "tanh(150) saturates");
    // Direct evaluation at h = 0.2 m, k = 4 m^-1 (kh = 0.8).
    let h = 0.2;
    let kk = 4.0;
    let exact = ((G * kk + SIGMA * kk.powi(3) / RHO) * (kk * h).tanh()).sqrt();
    let w = angular_frequency(
        InverseLength::new(kk),
        &fluid,
        WaterDepth::Finite(Length::new(h)),
    )
    .value();
    assert!(rel(w, exact) < 1e-14);
}

#[test]
fn minimum_phase_speed_matches_analytic_and_numerical_minimum() {
    let fluid = water();
    let (c_min, k_m) = minimum_phase_speed(&fluid);
    // (4 g sigma / rho)^(1/4) = 0.2313 m/s (about 23 cm/s), at lambda_m = 17.1 mm.
    assert!(
        (c_min.value() - 0.2313).abs() < 1e-4,
        "c_min={}",
        c_min.value()
    );
    let lambda_m = 2.0 * std::f64::consts::PI / k_m.value();
    assert!((lambda_m - 0.0171).abs() < 1e-4, "lambda_m={lambda_m}");

    // Golden-section search of c(k) directly, without using the analytic k_m.
    let c = |k: f64| phase_speed(InverseLength::new(k), &fluid, WaterDepth::Infinite).value();
    let (mut a, mut b) = (50.0_f64, 2000.0_f64);
    let phi = (5f64.sqrt() - 1.0) / 2.0;
    for _ in 0..200 {
        let x1 = b - phi * (b - a);
        let x2 = a + phi * (b - a);
        if c(x1) < c(x2) {
            b = x2;
        } else {
            a = x1;
        }
    }
    let k_num = 0.5 * (a + b);
    // c(k) is flat at its minimum, so a value-only search locates k only to about sqrt(eps)
    // ~ 1e-8 relative. The location tolerance reflects that floor; the minimum value itself is
    // checked to 1e-9 below.
    assert!(
        rel(k_num, k_m.value()) < 1e-6,
        "k_num={k_num} k_m={}",
        k_m.value()
    );
    assert!(rel(c(k_num), c_min.value()) < 1e-9);
}

#[test]
fn group_velocity_matches_numerical_derivative_and_deep_half_phase_speed() {
    let fluid = water();
    let depth = WaterDepth::Finite(Length::new(0.7));
    for &k in &[1.0, 20.0, 150.0] {
        let kk = InverseLength::new(k);
        let cg = group_velocity(kk, &fluid, depth).value();
        // Central difference with step d; error is O(d^2), so compare at d = 1e-4 k.
        let d = 1e-4 * k;
        let wp = angular_frequency(InverseLength::new(k + d), &fluid, depth).value();
        let wm = angular_frequency(InverseLength::new(k - d), &fluid, depth).value();
        let num = (wp - wm) / (2.0 * d);
        assert!(rel(cg, num) < 1e-7, "k={k}: analytic {cg} numeric {num}");
    }
    // Pure gravity deep water: c_g = c / 2.
    let g_fluid = gravity_only();
    let k = InverseLength::new(2.0);
    let c = phase_speed(k, &g_fluid, WaterDepth::Infinite).value();
    let cg = group_velocity(k, &g_fluid, WaterDepth::Infinite).value();
    assert!(rel(cg, 0.5 * c) < 1e-12);
}

#[test]
fn inversion_recovers_wavenumber_for_deep_and_finite_depth() {
    let fluid = water();
    for depth in [WaterDepth::Infinite, WaterDepth::Finite(Length::new(0.3))] {
        for &k in &[0.5, 7.0, 300.0] {
            let w = angular_frequency(InverseLength::new(k), &fluid, depth);
            let back = wavenumber_from_frequency(w, &fluid, depth)
                .expect("invertible")
                .value();
            assert!(rel(back, k) < 1e-10, "k={k} back={back}");
        }
    }
}

#[test]
fn capillary_length_matches_definition() {
    let fluid = water();
    let lc = capillary_length(&fluid).value();
    // sqrt(0.0728 / (998.2 * 9.80665)) = 2.71 mm, the usual water capillary length.
    assert!((lc - 2.7e-3).abs() < 1e-4, "capillary length {lc}");
}
