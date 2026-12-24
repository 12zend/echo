//! Hertz dipole: quasi-static limit, far-field amplitude, and the Larmor power, which the
//! time-averaged flux through a sphere must equal at every radius (energy conservation
//! checks the near-field H normalization independently of the far-field formula).
//!
//! Larmor: P = mu_0 omega^4 p^2 / (12 pi c) (Jackson, *Classical Electrodynamics*, 3rd ed.,
//! section 9.2; edition to be confirmed).
//!
//! Terms: PH-07-026, PH-07-025

use echo_core::units::{Frequency, Length};
use echo_em::plasma::constants::{EPSILON_0, SPEED_OF_LIGHT};
use echo_em::waves::DipoleMoment;
use echo_em::waves::dipole::{fields, larmor_power, sphere_power};

fn setup() -> (DipoleMoment, Frequency) {
    // 1 nm amplitude moment, 1 GHz: lambda = 0.3 m.
    (DipoleMoment::new(1.0e-9), Frequency::new(1.0e9))
}

#[test]
fn quasi_static_limit_is_the_electrostatic_dipole() {
    let (p, f) = setup();
    let lambda = SPEED_OF_LIGHT / f.value();
    // kr = 2 pi * 1e-3: the retardation correction is of order (kr)^2 = 4e-5.
    let r = lambda * 1e-3 / (2.0 * std::f64::consts::PI);
    let theta = 0.7;
    let got = fields(p, f, Length::new(r), theta).expect("valid");
    let static_r =
        2.0 * p.value() * theta.cos() / (4.0 * std::f64::consts::PI * EPSILON_0 * r.powi(3));
    let static_t = p.value() * theta.sin() / (4.0 * std::f64::consts::PI * EPSILON_0 * r.powi(3));
    let rel_r = (got.e_r.re.value() - static_r).abs() / static_r.abs();
    let rel_t = (got.e_theta.re.value() - static_t).abs() / static_t.abs();
    assert!(rel_r < 1e-3, "radial relative error {rel_r}");
    assert!(rel_t < 1e-3, "polar relative error {rel_t}");
}

#[test]
fn far_field_amplitude_is_k_squared_p_sin_over_4_pi_eps_r() {
    let (p, f) = setup();
    let k = 2.0 * std::f64::consts::PI * f.value() / SPEED_OF_LIGHT;
    let theta = std::f64::consts::FRAC_PI_2;
    // kr = 1e4: the near-field terms are of relative size 1e-4.
    let r = 1.0e4 / k;
    let got = fields(p, f, Length::new(r), theta).expect("valid");
    let far = k * k * p.value() / (4.0 * std::f64::consts::PI * EPSILON_0 * r);
    let amp = (got.e_theta.re.value().powi(2) + got.e_theta.im.value().powi(2)).sqrt();
    assert!(
        (amp - far).abs() / far < 2e-4,
        "far amplitude {amp} vs {far}"
    );
}

#[test]
fn power_through_any_sphere_equals_the_larmor_power() {
    let (p, f) = setup();
    let lambda = SPEED_OF_LIGHT / f.value();
    let expected = larmor_power(p, f).value();
    for factor in [0.1, 1.0, 5.0] {
        let r = Length::new(factor * lambda);
        let got = sphere_power(p, f, r, 400).expect("valid").value();
        let rel = (got - expected).abs() / expected;
        eprintln!("sphere r = {factor} lambda: P = {got:.6e} W, Larmor {expected:.6e} W");
        assert!(rel < 1e-4, "r = {factor} lambda: relative error {rel}");
    }
}
