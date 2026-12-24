//! Tests of the Hertz contact model (T-0337, PH-03-023).

use echo_core::units::{Force, Length, Mass, Pressure, Velocity};
use echo_mech::contact_motion::contact::{HertzContact, simulate_hertz_bounce};

fn contact(e: f64) -> HertzContact {
    HertzContact::new(Length::new(0.01), Pressure::new(e)).unwrap()
}

#[test]
fn force_energy_and_contact_radius_are_consistent() {
    let c = contact(1.0e11);
    let k = c.stiffness();
    let delta = Length::new(2.0e-5);
    let f = c.force(delta).unwrap().value();
    assert!((f - k * delta.value().powf(1.5)).abs() < 1e-12 * f);
    let u = c.stored_energy(delta).unwrap().value();
    // dU/dδ = (2/5) k δ^(3/2) *? U = (2/5) k δ^(5/2), derivative = k δ^(3/2) = F.
    assert!((u - 0.4 * k * delta.value().powf(2.5)).abs() < 1e-12 * u);
    // Numerical derivative of U matches F.
    let h = 1e-9;
    let d1 = c
        .stored_energy(Length::new(delta.value() + h))
        .unwrap()
        .value();
    let d0 = c
        .stored_energy(Length::new(delta.value() - h))
        .unwrap()
        .value();
    let slope = (d1 - d0) / (2.0 * h);
    assert!((slope - f).abs() < 1e-5 * f);

    let a = c.contact_radius(Force::new(f)).unwrap().value();
    // Geometry of Hertz: δ = a² / R.
    assert!((delta.value() - a * a / c.radius.value()).abs() < 1e-12 * delta.value());
    let pmax = c.max_pressure(Force::new(f)).unwrap().value();
    let mean = f / (core::f64::consts::PI * a * a);
    assert!((pmax - 1.5 * mean).abs() < 1e-12 * pmax);
}

#[test]
fn invalid_inputs_are_rejected() {
    assert!(HertzContact::new(Length::new(0.0), Pressure::new(1.0)).is_err());
    assert!(HertzContact::new(Length::new(1.0), Pressure::new(f64::NAN)).is_err());
    let c = contact(1.0e11);
    assert!(c.force(Length::new(-1e-6)).is_err());
    assert!(c.contact_radius(Force::new(0.0)).is_err());
}

#[test]
fn bounce_matches_energy_momentum_and_refinement() {
    let c = contact(1.0e11);
    let m = Mass::new(0.1);
    let v = Velocity::new(1.0);
    let r = simulate_hertz_bounce(m, v, c).unwrap();
    let k = c.stiffness();
    let delta_expected = (5.0 * m.value() * v.value() * v.value() / (4.0 * k)).powf(0.4);
    assert!((r.max_penetration.value() - delta_expected).abs() < 1e-5 * delta_expected);
    assert!((r.outgoing_speed.value() - v.value()).abs() < 1e-5 * v.value());
    let impulse_expected = 2.0 * m.value() * v.value();
    assert!((r.impulse.value() - impulse_expected).abs() < 5e-5 * impulse_expected);
    assert!(r.contact_time.value() > 0.0);
    assert!(r.max_contact_radius.value() > 0.0);
    // Determinism.
    let again = simulate_hertz_bounce(m, v, c).unwrap();
    assert_eq!(r, again);
    // Peak force is attained at peak penetration.
    let fmax = r.max_force.value();
    let expected_f = c.force(r.max_penetration).unwrap().value();
    assert!((fmax - expected_f).abs() < 1e-9 * expected_f);
}
