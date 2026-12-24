//! Tests of rolling resistance (T-0337, PH-03-027).

use echo_core::units::{Acceleration, Length, Mass, Velocity};
use echo_mech::contact_motion::rolling::{
    ROLLING_RESISTANCE_RATIO, SOLID_SPHERE_INERTIA_FACTOR, simulate_rolling,
};

fn run(v0: f64, ratio: f64, g: f64) -> echo_mech::contact_motion::rolling::RollingResult {
    let radius = Length::new(0.05);
    let mass = Mass::new(0.2);
    let delta = Length::new(ratio * radius.value());
    simulate_rolling(
        mass,
        radius,
        SOLID_SPHERE_INERTIA_FACTOR,
        Velocity::new(v0),
        Acceleration::new(g),
        delta,
    )
    .unwrap()
}

#[test]
fn stop_distance_matches_analytic_and_energy() {
    let v0 = 0.2;
    let ratio = ROLLING_RESISTANCE_RATIO;
    let g = 9.8;
    let r = run(v0, ratio, g);
    let expected = (1.0 + SOLID_SPHERE_INERTIA_FACTOR) * v0 * v0 / (2.0 * ratio * g);
    assert!((r.stop_distance.value() - expected).abs() < 1e-8 * expected);
    assert!(
        (r.dissipated_energy.value() - r.initial_energy.value()).abs()
            < 1e-8 * r.initial_energy.value()
    );
    assert!(r.max_slip_residual.value() < 1e-12);
    let expected_decel = ratio * g / (1.0 + SOLID_SPHERE_INERTIA_FACTOR);
    assert!((r.deceleration.value() - expected_decel).abs() < 1e-12);
    let expected_time = v0 / expected_decel;
    assert!((r.stop_time.value() - expected_time).abs() < 1e-7 * expected_time);
    assert_eq!(r, run(v0, ratio, g));
}

#[test]
fn no_slip_constraint_holds_each_step() {
    let r = run(0.3, 0.004, 9.8);
    for p in &r.points {
        let residual = (p.speed.value() - 0.05 * p.omega.value()).abs();
        assert!(residual < 1e-12);
    }
}

#[test]
fn invalid_inputs_are_rejected() {
    assert!(
        simulate_rolling(
            Mass::new(0.0),
            Length::new(0.05),
            0.4,
            Velocity::new(0.2),
            Acceleration::new(9.8),
            Length::new(1e-4),
        )
        .is_err()
    );
    assert!(
        simulate_rolling(
            Mass::new(0.2),
            Length::new(0.05),
            0.0,
            Velocity::new(0.2),
            Acceleration::new(9.8),
            Length::new(1e-4),
        )
        .is_err()
    );
    assert!(
        simulate_rolling(
            Mass::new(0.2),
            Length::new(0.05),
            0.4,
            Velocity::new(0.2),
            Acceleration::new(9.8),
            Length::new(0.0),
        )
        .is_err()
    );
}
