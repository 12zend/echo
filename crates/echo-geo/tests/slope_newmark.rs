//! Tests of the Newmark sliding block (T-0285).
//!
//! Reference values are analytic and do not use the time stepping of the model:
//! - a rigid block of yield acceleration `a_y` under a rectangular ground pulse of acceleration `a`
//!   and duration `t_p` (with `a > a_y`) accelerates at `a − a_y` for `t_p`, then decelerates at
//!   `a_y` until it stops. Its displacement is
//!   `D = (a − a_y) t_p² / 2 · [1 + (a − a_y) / a_y]`;
//! - a pulse with `a ≤ a_y` produces no displacement;
//! - the explicit time stepping of the model must converge to the analytic displacement at first
//!   order in the time step.
//!
//! Terms: PH-13-016

use echo_core::units::{Acceleration, Time};
use echo_geo::slope::STANDARD_GRAVITY;
use echo_geo::slope::newmark::{rectangular_pulse_displacement, sliding_displacement};

fn pulse(a: f64, t_p: f64) -> impl Fn(Time) -> Acceleration {
    move |t: Time| {
        if t.value() < t_p {
            Acceleration::new(a)
        } else {
            Acceleration::new(0.0)
        }
    }
}

#[test]
fn rectangular_pulse_displacement_matches_the_analytic_block_motion() {
    let g = STANDARD_GRAVITY.value();
    let a_y = 0.2 * g;
    let a = 0.5 * g;
    let t_p = 2.0;
    let expected = (a - a_y) * t_p * t_p / 2.0 * (1.0 + (a - a_y) / a_y);
    let d = rectangular_pulse_displacement(
        Acceleration::new(a_y),
        Acceleration::new(a),
        Time::new(t_p),
    )
    .expect("valid input")
    .value();
    assert!(
        (d - expected).abs() <= 1e-12 * expected,
        "d {d} vs {expected}"
    );
    // Numerical value of the same case for the record: about 14.7 m.
    assert!((d - 14.71).abs() < 0.01, "d {d}");
}

#[test]
fn a_pulse_below_the_yield_acceleration_gives_no_displacement() {
    let g = STANDARD_GRAVITY.value();
    let a_y = 0.3 * g;
    let d = rectangular_pulse_displacement(
        Acceleration::new(a_y),
        Acceleration::new(0.25 * g),
        Time::new(5.0),
    )
    .expect("valid input")
    .value();
    assert_eq!(d, 0.0);
    let numeric = sliding_displacement(
        Acceleration::new(a_y),
        pulse(0.25 * g, 5.0),
        Time::new(1.0e-3),
        Time::new(10.0),
    )
    .expect("valid input")
    .value();
    assert_eq!(numeric, 0.0);
}

#[test]
fn explicit_stepping_converges_to_the_analytic_displacement_at_first_order() {
    let g = STANDARD_GRAVITY.value();
    // The pulse ends on the grid of every step, but the stop after the pulse (at about 4.35 s) does
    // not, so the stepping error is visible and first order.
    let a_y = 0.23 * g;
    let a = 0.5 * g;
    let t_p = 2.0;
    let exact = rectangular_pulse_displacement(
        Acceleration::new(a_y),
        Acceleration::new(a),
        Time::new(t_p),
    )
    .unwrap()
    .value();
    let mut errors = Vec::new();
    for &dt in &[4.0e-3, 2.0e-3, 1.0e-3, 5.0e-4] {
        let d = sliding_displacement(
            Acceleration::new(a_y),
            pulse(a, t_p),
            Time::new(dt),
            Time::new(10.0),
        )
        .expect("valid input")
        .value();
        errors.push((d - exact).abs());
    }
    for pair in errors.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(
            ratio > 1.7 && ratio < 2.8,
            "order ratio {ratio}, errors {errors:?}"
        );
    }
    assert!(
        errors[3] < 1e-5 * exact,
        "finest error {} vs exact {exact}",
        errors[3]
    );
    assert!(
        errors[0] > 0.0,
        "the test must see a nonzero stepping error"
    );
    eprintln!("MEASURED newmark pulse errors (dt=4e-3..5e-4): {errors:?}, exact {exact}");
}

#[test]
fn invalid_input_is_rejected() {
    assert!(
        rectangular_pulse_displacement(
            Acceleration::new(0.0),
            Acceleration::new(1.0),
            Time::new(1.0)
        )
        .is_err()
    );
    assert!(
        rectangular_pulse_displacement(
            Acceleration::new(1.0),
            Acceleration::new(1.0),
            Time::new(-1.0)
        )
        .is_err()
    );
    assert!(
        sliding_displacement(
            Acceleration::new(1.0),
            pulse(2.0, 1.0),
            Time::new(0.0),
            Time::new(1.0)
        )
        .is_err()
    );
}
