//! Infiltration tests (T-0288): the Green-Ampt implicit solution against its defining
//! relation, its early-time and late-time limits, the infiltration rate as the time
//! derivative of F, and agreement with Philip's form at early times.
//!
//! Test values (not registered parameters): K = 1e-6 m s^-1 (about 3.6 mm/h), suction
//! head psi_f = 0.1 m, moisture deficit dtheta = 0.3, so G = psi_f dtheta = 0.03 m.
//!
//! Terms: PH-10-031

use echo_core::units::{Length, Time, Velocity};
use echo_hydro::river::RiverError;
use echo_hydro::river::infiltration::{GreenAmpt, Sorptivity, philip_cumulative};

const K: f64 = 1.0e-6;
const PSI: f64 = 0.1;
const DTHETA: f64 = 0.3;
const G: f64 = PSI * DTHETA;

fn model() -> GreenAmpt {
    GreenAmpt::new(Velocity::new(K), Length::new(PSI), DTHETA).expect("valid model")
}

#[test]
fn solution_satisfies_the_implicit_relation() {
    let m = model();
    for kt_over_g in [1e-6, 1e-3, 0.1, 1.0, 10.0, 1e4] {
        let t = kt_over_g * G / K;
        let f = m
            .cumulative_infiltration(Time::new(t))
            .expect("solve")
            .value();
        let residual = f - G * (1.0 + f / G).ln() - K * t;
        assert!(
            residual.abs() <= 1e-12 * (K * t).max(f),
            "Kt/G = {kt_over_g}: residual {residual}"
        );
    }
}

#[test]
fn early_time_limit_is_square_root_of_time() {
    // For small F, F - G ln(1 + F/G) ~ F^2 / (2G), so F ~ sqrt(2 G K t).
    let m = model();
    let t = 1e-6 * G / K;
    let f = m
        .cumulative_infiltration(Time::new(t))
        .expect("solve")
        .value();
    let limit = (2.0 * G * K * t).sqrt();
    let rel = (f / limit - 1.0).abs();
    assert!(rel < 1e-3, "F / sqrt(2 G K t) - 1 = {rel}");
}

#[test]
fn early_time_matches_philip_with_green_ampt_sorptivity() {
    // Philip's sorptivity implied by the short-time Green-Ampt limit is S = sqrt(2 G K).
    // Two independent models must agree at early times.
    let m = model();
    let s = Sorptivity::new((2.0 * G * K).sqrt());
    let t = 1e-6 * G / K;
    let f_ga = m
        .cumulative_infiltration(Time::new(t))
        .expect("solve")
        .value();
    let f_ph = philip_cumulative(s, Velocity::new(K), Time::new(t))
        .expect("philip")
        .value();
    // The difference is the K t term and the next correction, both small here.
    let rel = (f_ga - f_ph).abs() / f_ph;
    assert!(rel < 2e-3, "Green-Ampt vs Philip relative difference {rel}");
}

#[test]
fn late_time_rate_tends_to_saturated_conductivity() {
    let m = model();
    let t = 1.0e6 * G / K;
    let f = m.cumulative_infiltration(Time::new(t)).expect("solve");
    let rate = m.infiltration_rate(f).expect("rate").value();
    // f = K (1 + G/F) with G/F about 1e-6, so f/K - 1 is about 1e-6.
    assert!(
        (rate / K - 1.0).abs() < 1e-5,
        "f/K - 1 = {}",
        rate / K - 1.0
    );
}

#[test]
fn rate_equals_time_derivative_of_cumulative() {
    // f(t) = dF/dt. Central difference of the solved F against the closed-form rate.
    let m = model();
    for kt_over_g in [0.01, 0.3, 3.0] {
        let t = kt_over_g * G / K;
        let h = 1e-5 * t;
        let f_plus = m.cumulative_infiltration(Time::new(t + h)).unwrap().value();
        let f_minus = m.cumulative_infiltration(Time::new(t - h)).unwrap().value();
        let dfdt = (f_plus - f_minus) / (2.0 * h);
        let f_now = m.cumulative_infiltration(Time::new(t)).unwrap();
        let rate = m.infiltration_rate(f_now).unwrap().value();
        assert!(
            (dfdt - rate).abs() / rate < 1e-6,
            "Kt/G = {kt_over_g}: dF/dt {dfdt} vs f {rate}"
        );
    }
}

#[test]
fn rate_decreases_monotonically_with_time() {
    let m = model();
    let mut last = f64::INFINITY;
    for k in 1..=50 {
        let t = (k as f64) * 0.2 * G / K;
        let f = m.cumulative_infiltration(Time::new(t)).unwrap();
        let rate = m.infiltration_rate(f).unwrap().value();
        assert!(rate < last, "rate must decrease, at Kt/G = {}", t * K / G);
        last = rate;
    }
}

#[test]
fn philip_rate_matches_its_derivative() {
    // f = S / (2 sqrt t) + K for Philip's form; check against a central difference.
    let s = Sorptivity::new(1.0e-4);
    let t = 900.0;
    let h = 1e-3;
    let hi = philip_cumulative(s, Velocity::new(K), Time::new(t + h))
        .unwrap()
        .value();
    let lo = philip_cumulative(s, Velocity::new(K), Time::new(t - h))
        .unwrap()
        .value();
    let numeric = (hi - lo) / (2.0 * h);
    let closed = s.value() / (2.0 * t.sqrt()) + K;
    assert!(
        (numeric - closed).abs() / closed < 1e-6,
        "{numeric} vs {closed}"
    );
}

#[test]
fn invalid_inputs_are_rejected() {
    assert_eq!(
        GreenAmpt::new(Velocity::new(0.0), Length::new(PSI), DTHETA),
        Err(RiverError::OutOfRange)
    );
    let m = model();
    assert!(m.cumulative_infiltration(Time::new(-1.0)).is_err());
}
