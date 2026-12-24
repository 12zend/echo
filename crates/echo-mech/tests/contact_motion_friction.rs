//! Tests of Coulomb friction, incline threshold and sliding stop (T-0337, PH-03-024, PH-03-056).

use echo_core::units::{Acceleration, Dimensionless, Energy, Mass, Time, Velocity};
use echo_mech::contact_motion::friction::{
    incline_acceleration, simulate_incline, simulate_slide, starts_to_slide, static_threshold_angle,
};

#[test]
fn static_threshold_and_bisection_agree() {
    let g = Acceleration::new(9.8);
    let mu_s = 0.6;
    let mu_k = 0.3;
    let analytic = static_threshold_angle(mu_s).unwrap().value();
    assert!((analytic - mu_s.atan()).abs() < 1e-14);
    assert!(!starts_to_slide(Dimensionless::new(analytic - 1e-5), mu_s, mu_k, g).unwrap());
    assert!(starts_to_slide(Dimensionless::new(analytic + 1e-5), mu_s, mu_k, g).unwrap());
    let mut lo = 0.0_f64;
    let mut hi = 1.5_f64;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if starts_to_slide(Dimensionless::new(mid), mu_s, mu_k, g).unwrap() {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let measured = 0.5 * (lo + hi);
    assert!((measured - analytic).abs() < 1e-12);
}

#[test]
fn incline_acceleration_matches_formula() {
    let g = Acceleration::new(9.8);
    let theta = Dimensionless::new(0.7);
    let mu_k = 0.3;
    let a = incline_acceleration(theta, mu_k, g).unwrap().value();
    let expected = 9.8 * (0.7_f64.sin() - 0.3 * 0.7_f64.cos());
    assert!((a - expected).abs() < 1e-13);
    let res = simulate_incline(theta, 0.6, mu_k, g, Time::new(0.25), 2000).unwrap();
    assert!(res.slides);
    let first = res.points[0];
    let last = *res.points.last().unwrap();
    let dt = last.time.value() - first.time.value();
    let measured = (last.speed.value() - first.speed.value()) / dt;
    assert!((measured - expected).abs() < 1e-9 * expected);
    let x_expected = 0.5 * expected * 0.25_f64.powi(2);
    assert!((last.position.value() - x_expected).abs() < 1e-6 * x_expected);
    assert!(
        !simulate_incline(Dimensionless::new(0.3), 0.6, 0.3, g, Time::new(0.1), 10)
            .unwrap()
            .slides
    );
}

#[test]
fn sliding_stop_distance_and_work_energy() {
    let m = Mass::new(1.0);
    let v0 = Velocity::new(2.0);
    let g = Acceleration::new(9.8);
    let mu_k = 0.3;
    let res = simulate_slide(m, v0, mu_k, g).unwrap();
    let expected = v0.value().powi(2) / (2.0 * mu_k * g.value());
    assert!((res.stop_distance.value() - expected).abs() < 1e-8 * expected);
    let ke = Energy::new(0.5 * m.value() * v0.value().powi(2));
    assert!((res.friction_work.value() - ke.value()).abs() < 1e-7 * ke.value());
    let expected_time = v0.value() / (mu_k * g.value());
    assert!((res.stop_time.value() - expected_time).abs() < 1e-7 * expected_time);
    assert!((res.deceleration.value() - mu_k * g.value()).abs() < 1e-12);
    // Determinism and event end state.
    assert_eq!(res, simulate_slide(m, v0, mu_k, g).unwrap());
    let last = res.points.last().unwrap();
    assert_eq!(last.speed.value(), 0.0);
}

#[test]
fn invalid_inputs_are_rejected() {
    let g = Acceleration::new(9.8);
    assert!(simulate_slide(Mass::new(0.0), Velocity::new(1.0), 0.3, g).is_err());
    assert!(simulate_slide(Mass::new(1.0), Velocity::new(1.0), 0.0, g).is_err());
    assert!(incline_acceleration(Dimensionless::new(0.0), 0.3, g).is_err());
    assert!(starts_to_slide(Dimensionless::new(-0.1), 0.3, 0.2, g).is_err());
}
