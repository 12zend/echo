//! Tests for the belt-driven stick-slip oscillator:
//!
//! - Quasi-static stick times from rest match `mu_s N / (k v_b)` and, after the
//!   first slip, `2 (mu_s - mu_k) N / (k v_b)`.
//! - Friction work and energy balance are checked with independent composite
//!   Simpson quadrature over the exact piecewise trajectory:
//!   `W_belt - D = Delta E`, where `W_belt = integral f v_b dt`,
//!   `D = integral f (v_b - v) dt`, and `integral f v dt = Delta E`.
//! - Invalid parameters and inputs are rejected.
//!
//! Terms: PH-03-052, PH-03-057

use echo_core::units::{Dimensionless, Force, Length, Mass, Time, Velocity};
use echo_mech::oscillation::stickslip::{ContactMode, StickSlipSystem, simulate_stick_slip};
use echo_mech::oscillator::SpringConstant;

fn system(m: f64, k: f64, normal: f64, mu_s: f64, mu_k: f64, v_belt: f64) -> StickSlipSystem {
    StickSlipSystem::new(
        Mass::new(m),
        SpringConstant::new(k),
        Force::new(normal),
        Dimensionless::new(mu_s),
        Dimensionless::new(mu_k),
        Velocity::new(v_belt),
    )
    .unwrap()
}

#[test]
fn quasi_static_stick_times_match_analytic_formulas() {
    let m = 1.0_f64;
    let k = 4.0_f64;
    // Standard gravity as a unit-conversion convention, supplied at the call site.
    let g = 9.80665_f64;
    let normal = m * g;
    let mu_s = 0.6_f64;
    let mu_k = 0.4_f64;
    let v_belt = 0.001_f64;
    let sys = system(m, k, normal, mu_s, mu_k, v_belt);
    let end_time = 3000.0_f64;
    let trace = simulate_stick_slip(
        &sys,
        Length::new(0.0),
        Velocity::new(v_belt),
        Time::new(end_time),
    )
    .unwrap();

    let xs = mu_s * normal / k;
    let first_stick_expected = xs / v_belt;
    let second_stick_expected = 2.0 * (mu_s - mu_k) * normal / (k * v_belt);
    let omega = (k / m).sqrt();
    let slip_expected = std::f64::consts::PI / omega;

    assert!(
        trace.segments.len() >= 4,
        "segments: {}",
        trace.segments.len()
    );
    let first_stick = &trace.segments[0];
    assert_eq!(first_stick.start.mode, ContactMode::Sticking);
    assert_eq!(first_stick.end.mode, ContactMode::Sticking);
    assert_eq!(first_stick.friction_sign, 0);
    let first_duration = first_stick.end.time.value() - first_stick.start.time.value();
    assert!(
        (first_duration - first_stick_expected).abs() / first_stick_expected < 1e-9,
        "first stick {first_duration} vs {first_stick_expected}"
    );
    assert!((first_stick.end.position.value() - xs).abs() < 1e-9);
    assert_eq!(first_stick.end.friction.value(), k * xs);

    let first_slip = &trace.segments[1];
    assert_eq!(first_slip.start.mode, ContactMode::Slipping);
    assert_eq!(first_slip.friction_sign, 1);
    let slip_duration = first_slip.end.time.value() - first_slip.start.time.value();
    assert!(
        (slip_duration - slip_expected).abs() / slip_expected < 2e-3,
        "slip duration {slip_duration} vs {slip_expected}"
    );
    assert!((first_slip.end.friction.value() - mu_k * normal).abs() < 1e-12);

    let second_stick = &trace.segments[2];
    assert_eq!(second_stick.start.mode, ContactMode::Sticking);
    let second_duration = second_stick.end.time.value() - second_stick.start.time.value();
    assert!(
        (second_duration - second_stick_expected).abs() / second_stick_expected < 1e-4,
        "second stick {second_duration} vs {second_stick_expected}"
    );
    // The second stick is shorter than the first because the slip leaves a
    // residual spring extension of order (mu_s - mu_k) N / k.
    assert!(second_duration < first_duration);
    // Slip end position is close to 2 mu_k N / k - mu_s N / k.
    let analytic_after = (2.0 * mu_k - mu_s) * normal / k;
    assert!(
        (first_slip.end.position.value() - analytic_after).abs() < 1e-3,
        "slip end x {} vs {analytic_after}",
        first_slip.end.position.value()
    );
}

fn simpson_integral(
    sys: &StickSlipSystem,
    segment: &echo_mech::oscillation::stickslip::StickSlipSegment,
    samples: usize,
    integrand: impl Fn(f64, f64) -> f64,
) -> f64 {
    let start = segment.start.time.value();
    let end = segment.end.time.value();
    let duration = end - start;
    let n = samples;
    let h = duration / n as f64;
    let mut sum = 0.0;
    for index in 0..=n {
        let time = start + h * index as f64;
        let state = sys.state_at(segment, Time::new(time));
        let value = integrand(state.friction.value(), state.velocity.value());
        let weight = if index == 0 || index == n {
            1.0
        } else if index % 2 == 0 {
            2.0
        } else {
            4.0
        };
        sum += weight * value;
    }
    sum * h / 3.0
}

#[test]
fn friction_work_and_energy_balance_match_independent_quadrature() {
    let (m, k, normal, mu_s, mu_k, v_belt) = (2.0, 10.0, 5.0, 0.5, 0.35, 0.05);
    let sys = system(m, k, normal, mu_s, mu_k, v_belt);
    let initial_x = Length::new(0.0);
    let initial_v = Velocity::new(v_belt);
    let end_time = 30.0_f64;
    let trace = simulate_stick_slip(&sys, initial_x, initial_v, Time::new(end_time)).unwrap();

    let modes: Vec<ContactMode> = trace.segments.iter().map(|s| s.start.mode).collect();
    assert!(modes.contains(&ContactMode::Sticking));
    assert!(modes.contains(&ContactMode::Slipping));
    assert!(
        trace.segments.len() >= 5,
        "too few segments: {}",
        trace.segments.len()
    );
    assert_eq!(trace.final_state.time.value(), end_time);

    let mut belt_work_quad = 0.0;
    let mut dissipation_quad = 0.0;
    let mut mass_work_quad = 0.0;
    for segment in &trace.segments {
        // The exact segment evaluation must agree with its stored endpoints.
        let start_eval = sys.state_at(segment, segment.start.time);
        let end_eval = sys.state_at(segment, segment.end.time);
        assert!((start_eval.position.value() - segment.start.position.value()).abs() < 1e-10);
        assert!((end_eval.position.value() - segment.end.position.value()).abs() < 1e-10);
        assert!((start_eval.velocity.value() - segment.start.velocity.value()).abs() < 1e-10);
        assert!((end_eval.velocity.value() - segment.end.velocity.value()).abs() < 1e-10);
        if segment.start.mode == ContactMode::Slipping {
            let expected_friction = f64::from(segment.friction_sign) * mu_k * normal;
            assert!((segment.start.friction.value() - expected_friction).abs() < 1e-12);
        }
        belt_work_quad += simpson_integral(&sys, segment, 128, |f, _v| f * v_belt);
        dissipation_quad += simpson_integral(&sys, segment, 128, |f, v| f * (v_belt - v));
        mass_work_quad += simpson_integral(&sys, segment, 128, |f, v| f * v);
    }

    let energy_initial = sys.mechanical_energy(initial_x, initial_v).value();
    let energy_final = sys
        .mechanical_energy(trace.final_state.position, trace.final_state.velocity)
        .value();
    let delta_energy = energy_final - energy_initial;

    assert!(trace.belt_work.value() > 0.0);
    assert!(trace.dissipation.value() > 0.0);
    let scale = trace.belt_work.value().abs().max(1.0);
    assert!(
        (belt_work_quad - trace.belt_work.value()).abs() / scale < 1e-6,
        "belt work quadrature {belt_work_quad} vs stored {}",
        trace.belt_work.value()
    );
    assert!(
        (dissipation_quad - trace.dissipation.value()).abs() / scale < 1e-6,
        "dissipation quadrature {dissipation_quad} vs stored {}",
        trace.dissipation.value()
    );
    assert!(
        ((trace.belt_work.value() - trace.dissipation.value()) - delta_energy).abs() / scale < 1e-6,
        "W_belt - D = {}, Delta E = {delta_energy}",
        trace.belt_work.value() - trace.dissipation.value()
    );
    assert!(
        (mass_work_quad - delta_energy).abs() / scale < 1e-6,
        "integral f v dt = {mass_work_quad}, Delta E = {delta_energy}"
    );
}

#[test]
fn invalid_stick_slip_inputs_are_rejected() {
    assert!(
        StickSlipSystem::new(
            Mass::new(0.0),
            SpringConstant::new(1.0),
            Force::new(1.0),
            Dimensionless::new(0.5),
            Dimensionless::new(0.4),
            Velocity::new(0.1)
        )
        .is_err()
    );
    assert!(
        StickSlipSystem::new(
            Mass::new(1.0),
            SpringConstant::new(1.0),
            Force::new(1.0),
            Dimensionless::new(0.4),
            Dimensionless::new(0.5),
            Velocity::new(0.1)
        )
        .is_err()
    );
    let sys = system(1.0, 1.0, 1.0, 0.5, 0.4, 0.1);
    assert!(
        simulate_stick_slip(&sys, Length::new(0.0), Velocity::new(0.1), Time::new(-1.0)).is_err()
    );
    assert!(
        simulate_stick_slip(
            &sys,
            Length::new(f64::NAN),
            Velocity::new(0.1),
            Time::new(1.0)
        )
        .is_err()
    );
}
