//! Tests of pendulum stability and finite-amplitude period (T-0337, PH-03-036).

use echo_core::units::{Acceleration, Dimensionless, Length, Mass, Time};
use echo_mech::contact_motion::AngularVelocity;
use echo_mech::contact_motion::stability::simulate_pendulum;

fn exact_period(theta0: f64, l: f64, g: f64) -> f64 {
    let mut a = 1.0_f64;
    let mut b = (0.5 * theta0).cos();
    for _ in 0..10 {
        let next_a = 0.5 * (a + b);
        let next_b = (a * b).sqrt();
        a = next_a;
        b = next_b;
    }
    let k = core::f64::consts::PI / (2.0 * a);
    4.0 * (l / g).sqrt() * k
}

#[test]
fn stable_period_matches_elliptic_integral() {
    let l = 1.0;
    let g = 9.8;
    let theta0 = 0.2;
    let t_exact = exact_period(theta0, l, g);
    let duration = 4.0 * t_exact;
    let trail = simulate_pendulum(
        Length::new(l),
        Acceleration::new(g),
        Mass::new(1.0),
        Dimensionless::new(theta0),
        AngularVelocity::new(0.0),
        Time::new(duration),
        40000,
    )
    .unwrap();
    let mut crossings = Vec::new();
    for w in trail.points.windows(2) {
        let (a, b) = (w[0], w[1]);
        if a.theta.value() < 0.0 && b.theta.value() >= 0.0 {
            let frac = -a.theta.value() / (b.theta.value() - a.theta.value());
            crossings.push(a.time.value() + frac * (b.time.value() - a.time.value()));
        }
    }
    assert!(crossings.len() >= 3);
    let period = (crossings[3] - crossings[0]) / 3.0;
    assert!(
        (period - t_exact).abs() < 2e-4 * t_exact,
        "{period} vs {t_exact}"
    );
    assert!(trail.max_energy_drift < 2e-7);
}

#[test]
fn inverted_growth_rate_matches_linearization() {
    let l: f64 = 1.0;
    let g: f64 = 9.8;
    let lambda = (g / l).sqrt();
    let delta0 = 0.01_f64;
    let target = 0.03_f64;
    let duration = 3.0 / lambda;
    let trail = simulate_pendulum(
        Length::new(l),
        Acceleration::new(g),
        Mass::new(1.0),
        Dimensionless::new(core::f64::consts::PI + delta0),
        AngularVelocity::new(0.0),
        Time::new(duration),
        20000,
    )
    .unwrap();
    let mut hit_time = None;
    for w in trail.points.windows(2) {
        let (a, b) = (w[0], w[1]);
        let da = (a.theta.value() - core::f64::consts::PI).abs();
        let db = (b.theta.value() - core::f64::consts::PI).abs();
        if da < target && db >= target {
            let frac = (target - da) / (db - da);
            hit_time = Some(a.time.value() + frac * (b.time.value() - a.time.value()));
            break;
        }
    }
    let t = hit_time.expect("growth target reached");
    let t_expected = (target / delta0).acosh() / lambda;
    assert!(
        (t - t_expected).abs() < 2e-3 * t_expected,
        "{t} vs {t_expected}"
    );
}

#[test]
fn invalid_inputs_are_rejected() {
    assert!(
        simulate_pendulum(
            Length::new(0.0),
            Acceleration::new(9.8),
            Mass::new(1.0),
            Dimensionless::new(0.1),
            AngularVelocity::new(0.0),
            Time::new(1.0),
            100,
        )
        .is_err()
    );
    assert!(
        simulate_pendulum(
            Length::new(1.0),
            Acceleration::new(9.8),
            Mass::new(1.0),
            Dimensionless::new(0.1),
            AngularVelocity::new(0.0),
            Time::new(1.0),
            1,
        )
        .is_err()
    );
}
