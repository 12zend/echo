//! Model tests for T-0397 (compact objects).

use core::f64::consts::PI;

use echo_core::units::{Frequency, Length, Mass};
use echo_cosmos::compact::*;

const G: f64 = 6.674_30e-11;
const C: f64 = 299_792_458.0;
const SOLAR: f64 = 1.988_41e30;

#[test]
fn chirp_and_strain_scales() {
    let mc = chirp_mass(Mass::new(36.0 * SOLAR), Mass::new(29.0 * SOLAR))
        .unwrap()
        .value();
    let expected = (36.0_f64 * 29.0).powf(0.6) / (65.0_f64).powf(0.2) * SOLAR;
    assert!((mc - expected).abs() / expected < 1e-12);
    let dfdt = gw_frequency_derivative(Frequency::new(100.0), Mass::new(mc), G, C).unwrap();
    assert!(dfdt > 0.0);
    assert!(gw_frequency_derivative(Frequency::new(0.0), Mass::new(mc), G, C).is_err());
    let h = gw_strain_amplitude(
        Frequency::new(100.0),
        Mass::new(mc),
        Length::new(410.0 * 3.085_677_581_491_367e22),
        G,
        C,
    )
    .unwrap();
    assert!(h > 1e-22 && h < 1e-20);
}

#[test]
fn disk_isco_and_flux() {
    let m = Mass::new(10.0 * SOLAR);
    let r = isco_radius(m, G, C).unwrap().value();
    let expected = 6.0 * G * 10.0 * SOLAR / (C * C);
    assert!((r - expected).abs() / expected < 1e-12);
    let f_in = disk_flux(Length::new(2.0 * r), Length::new(r), 1.0e16, m, G).unwrap();
    assert!(f_in > 0.0);
    assert_eq!(
        disk_flux(Length::new(r), Length::new(r), 1.0e16, m, G).unwrap(),
        0.0
    );
    let shift = disk_shift_factor(Length::new(1.1 * r), m, G, C, 0.45, 0.5).unwrap();
    assert!(shift > 0.0);
}

#[test]
fn jet_peaks_and_boost() {
    let gamma = 10.0;
    let beta = beta_from_lorentz(gamma).unwrap();
    let theta = beta.acos();
    let max = apparent_speed(gamma, theta).unwrap();
    assert!((max / (gamma * beta) - 1.0).abs() < 1e-12);
    let d = doppler_factor(gamma, 0.0).unwrap();
    assert!((d - 1.0 / (gamma * (1.0 - beta))).abs() < 1e-12);
    assert!(observed_time_factor(gamma, 0.0).unwrap() < 1.0);
    assert_eq!(beaming_factor(1.0, 3.0, 0.7), 1.0);
    assert!(beta_from_lorentz(0.5).is_err());
}

#[test]
fn hawking_formulas() {
    let m = Mass::new(SOLAR);
    let t = hawking_temperature(m, G, C, 1.054_571_817e-34, 1.380_649e-23)
        .unwrap()
        .value();
    assert!((t - 6.17e-8).abs() / 6.17e-8 < 1e-2);
    let p = hawking_power(m, G, C, 1.054_571_817e-34).unwrap().value();
    let te = evaporation_time(m, G, C, 1.054_571_817e-34)
        .unwrap()
        .value();
    // dM/dt = -P/c^2 = -K/M^2 gives t = M^3 c^2 / (3 P M^2) = M c^2 / (3 P).
    assert!((te / (SOLAR * C * C / (3.0 * p)) - 1.0).abs() < 1e-12);
    assert!((harmless_pi() - PI).abs() < 1e-12);
}

fn harmless_pi() -> f64 {
    PI
}
