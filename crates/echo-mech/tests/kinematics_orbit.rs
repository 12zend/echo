//! Model tests of orbital motion (PH-03-007).

use core::f64::consts::TAU;

use echo_core::units::{Length, Time, Velocity};
use echo_mech::kinematics::GravitationalParameter;
use echo_mech::kinematics::orbit::{
    OrbitState, leapfrog_step, orbital_period, solve_kepler, specific_angular_momentum,
    specific_energy, state_from_elements,
};

#[test]
fn leapfrog_matches_analytic_half_period_and_conserves_invariants() {
    let gm = GravitationalParameter::new(1.327_124_4e20);
    let a = Length::new(1.495_978_707e11);
    let e = 0.2_f64;
    let av = a.value();
    let g = gm.value();
    let state = state_from_elements(gm, a, e, 0.0).unwrap();
    let period = orbital_period(a, gm).unwrap();
    let l0 = specific_angular_momentum(state).value();
    let energy0 = specific_energy(state, gm).unwrap().value();
    assert!((l0 - (g * av * (1.0 - e * e)).sqrt()).abs() / l0 < 1e-12);
    assert!((period.value() - TAU * (av * av * av / g).sqrt()).abs() / period.value() < 1e-12);

    let steps = 4000usize;
    let dt = Time::new(period.value() / steps as f64);
    let mut s = state;
    for i in 1..=steps / 2 {
        s = leapfrog_step(s, gm, dt).unwrap();
        let l = specific_angular_momentum(s).value();
        let en = specific_energy(s, gm).unwrap().value();
        assert!((l - l0).abs() / l0 < 1e-10);
        if i % 100 == 0 {
            assert!((en - energy0).abs() / energy0.abs() < 1e-4);
        }
    }
    let expected_x = -av * (1.0 + e);
    let expected_vy = -(g * (1.0 - e) / (av * (1.0 + e))).sqrt();
    let pos_err =
        ((s.position[0].value() - expected_x).powi(2) + s.position[1].value().powi(2)).sqrt() / av;
    let vel_err = (s.velocity[0].value().powi(2) + (s.velocity[1].value() - expected_vy).powi(2))
        .sqrt()
        / expected_vy.abs();
    assert!(pos_err < 1e-4, "pos_err {pos_err}");
    assert!(vel_err < 1e-4, "vel_err {vel_err}");
}

#[test]
fn kepler_solver_and_analytic_circle() {
    let gm = GravitationalParameter::new(3.986_004_355_07e14);
    let a = Length::new(7.0e6);
    let state = state_from_elements(gm, a, 0.0, 0.7).unwrap();
    let r = (state.position[0].value().powi(2) + state.position[1].value().powi(2)).sqrt();
    assert!((r - a.value()).abs() / a.value() < 1e-12);
    let v = (state.velocity[0].value().powi(2) + state.velocity[1].value().powi(2)).sqrt();
    assert!((v - (gm.value() / a.value()).sqrt()).abs() / v < 1e-12);
    let e_anom = solve_kepler(0.7, 0.0).unwrap();
    assert!((e_anom - 0.7).abs() < 1e-13);
    assert!(solve_kepler(0.0, 1.0).is_err());
    assert!(solve_kepler(f64::NAN, 0.1).is_err());
}

#[test]
fn rejects_zero_position() {
    let gm = GravitationalParameter::new(1.0e20);
    let s = OrbitState {
        position: [Length::new(0.0), Length::new(0.0)],
        velocity: [Velocity::new(0.0), Velocity::new(0.0)],
    };
    assert!(specific_energy(s, gm).is_err());
    assert!(leapfrog_step(s, gm, Time::new(1.0)).is_err());
}
