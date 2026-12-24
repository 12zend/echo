//! Tests of jump projectile and spring-damper landing (T-0337, PH-03-054).

use echo_core::units::{Acceleration, Dimensionless, Length, Mass, Velocity};
use echo_mech::contact_motion::jump::{
    BASE_LEG_DAMPING, BASE_LEG_STIFFNESS, simulate_landing, simulate_projectile,
};
use echo_mech::contact_motion::{DampingCoefficient, SpringStiffness};

#[test]
fn projectile_matches_analytic_limits() {
    let g = Acceleration::new(9.8);
    let v0 = Velocity::new(2.5);
    for theta in [0.3, 0.6, 1.0, 1.4] {
        let th = Dimensionless::new(theta);
        let r = simulate_projectile(v0, th, g).unwrap();
        let t_expected = 2.0 * v0.value() * theta.sin() / g.value();
        let apex_expected = (v0.value() * theta.sin()).powi(2) / (2.0 * g.value());
        let range_expected = v0.value().powi(2) * (2.0 * theta).sin() / g.value();
        assert!((r.flight_time.value() - t_expected).abs() < 1e-6 * t_expected);
        assert!((r.apex.value() - apex_expected).abs() < 2e-5 * apex_expected);
        assert!((r.range.value() - range_expected).abs() < 1e-6 * range_expected);
    }
    assert!(simulate_projectile(v0, Dimensionless::new(0.0), g).is_err());
    assert!(simulate_projectile(v0, Dimensionless::new(core::f64::consts::PI), g).is_err());
}

#[test]
fn landing_peak_matches_damped_linear_solution() {
    let m = 70.0;
    let g = 9.8;
    let l0 = 1.0;
    let k = BASE_LEG_STIFFNESS;
    let c = BASE_LEG_DAMPING;
    let v = 1.0;
    let r = simulate_landing(
        Mass::new(m),
        Acceleration::new(g),
        Length::new(l0),
        SpringStiffness::new(k),
        DampingCoefficient::new(c),
        Velocity::new(v),
    )
    .unwrap();
    let gamma = c / (2.0 * m);
    let w0 = (k / m).sqrt();
    let wd = (w0 * w0 - gamma * gamma).sqrt();
    let u0 = m * g / k;
    let a = u0;
    let b = (-v + gamma * a) / wd;
    let cc = -gamma * a + b * wd;
    let dd = -gamma * b - a * wd;
    let mut theta = (-cc).atan2(dd);
    if theta <= 0.0 {
        theta += core::f64::consts::PI;
    }
    let t_peak = theta / wd;
    let u_peak = (-gamma * t_peak).exp() * (a * theta.cos() + b * theta.sin());
    let comp = u0 - u_peak;
    assert!((r.time_of_max_compression.value() - t_peak).abs() < 1e-5 * t_peak);
    assert!((r.max_compression.value() - comp).abs() < 1e-5 * comp);
    assert_eq!(
        r,
        simulate_landing(
            Mass::new(m),
            Acceleration::new(g),
            Length::new(l0),
            SpringStiffness::new(k),
            DampingCoefficient::new(c),
            Velocity::new(v),
        )
        .unwrap()
    );
    // Heavier damping reduces the leg compression peak.
    let damped = simulate_landing(
        Mass::new(m),
        Acceleration::new(g),
        Length::new(l0),
        SpringStiffness::new(k),
        DampingCoefficient::new(2.0 * c),
        Velocity::new(v),
    )
    .unwrap();
    assert!(damped.max_compression.value() < r.max_compression.value());
}

#[test]
fn invalid_landing_inputs_are_rejected() {
    assert!(
        simulate_landing(
            Mass::new(0.0),
            Acceleration::new(9.8),
            Length::new(1.0),
            SpringStiffness::new(1000.0),
            DampingCoefficient::new(10.0),
            Velocity::new(1.0),
        )
        .is_err()
    );
    assert!(
        simulate_landing(
            Mass::new(1.0),
            Acceleration::new(9.8),
            Length::new(1.0),
            SpringStiffness::new(0.0),
            DampingCoefficient::new(10.0),
            Velocity::new(1.0),
        )
        .is_err()
    );
}
