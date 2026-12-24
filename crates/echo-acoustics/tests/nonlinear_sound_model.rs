//! Model tests for `echo_acoustics::nonlinear_sound` (T-0394).
//!
//! Independent references: implicit Burgers waveform quadrature, linearized
//! Rayleigh-Plesset integration, central difference of the Gor'kov potential,
//! and algebraic interface limits.

use core::f64::consts::TAU;

use echo_acoustics::nonlinear_sound as nl;
use echo_core::units::{Density, Frequency, Length, Pressure, Temperature, Velocity};

#[test]
fn fubini_second_harmonic_matches_implicit_waveform() {
    let sigma = 0.5;
    let n = 8192usize;
    let mut b1 = 0.0;
    let mut b2 = 0.0;
    for k in 0..n {
        let th = TAU * (k as f64 + 0.5) / n as f64;
        let y = nl::implicit_waveform(sigma, th).unwrap();
        b1 += 2.0 * y * th.sin();
        b2 += 2.0 * y * (2.0 * th).sin();
    }
    let ratio = (b2 / n as f64) / (b1 / n as f64);
    let model = nl::fubini_harmonic_ratio(2, sigma).unwrap();
    assert!((model - ratio).abs() < 1e-4, "{model} vs {ratio}");
    assert!((model - 0.237).abs() < 1e-3);
}

#[test]
fn shock_distance_matches_card_example() {
    let xs = nl::shock_formation_distance(
        Pressure::new(141.7),
        Density::new(1.204),
        Velocity::new(343.2),
        1.2,
        Frequency::new(1000.0),
    )
    .unwrap();
    assert!((xs.value() - 45.4).abs() < 0.5, "{}", xs.value());
}

#[test]
fn bubble_minnaert_matches_rp_and_rayleigh_collapse_time() {
    let r0 = 3.0e-4;
    let rho = Density::new(998.2);
    let p0 = Pressure::new(101_325.0);
    let f = nl::minnaert_frequency(Length::new(r0), p0, rho, 1.4)
        .unwrap()
        .value();
    assert!((f - 10946.0).abs() < 60.0, "{f}");
    let t_c = nl::collapse_time_empty(Length::new(50e-6), rho, p0)
        .unwrap()
        .value();
    let t_num = nl::numerical_collapse_time(50e-6, 998.2, 101_325.0).unwrap();
    assert!((t_num - t_c).abs() / t_c < 0.002, "{t_num} vs {t_c}");
}

#[test]
fn gor_kov_force_is_the_negative_potential_gradient() {
    let rho = Density::new(998.2);
    let c = Velocity::new(1482.0);
    let factors = nl::gorkov_factors(Density::new(1050.0), Velocity::new(2350.0), rho, c).unwrap();
    let k = TAU * 1.0e6 / 1482.0;
    let a = 50e-6;
    let p_a = 1.0e5;
    let x = Length::new(0.125 * 1482.0 / 1.0e6);
    let f = nl::standing_wave_force(x, Pressure::new(p_a), k, rho, c, Length::new(a), factors)
        .unwrap()
        .value();
    let h = 1e-8;
    let up = nl::standing_wave_potential(
        Length::new(x.value() + h),
        Pressure::new(p_a),
        k,
        rho,
        c,
        Length::new(a),
        factors,
    )
    .unwrap();
    let um = nl::standing_wave_potential(
        Length::new(x.value() - h),
        Pressure::new(p_a),
        k,
        rho,
        c,
        Length::new(a),
        factors,
    )
    .unwrap();
    let fd = -(up - um) / (2.0 * h);
    assert!((f - fd).abs() / f.abs() < 1e-6, "{f} vs {fd}");
    assert!((f - 1.70e-9).abs() / 1.70e-9 < 0.01);
}

#[test]
fn interface_energy_conserves_and_layer_limit_holds() {
    let za = echo_acoustics::waves::Impedance::new(413.2);
    let zb = echo_acoustics::waves::Impedance::new(1.479e6);
    let c = nl::normal_interface(za, zb).unwrap();
    assert!((c.energy_reflectance + c.energy_transmittance - 1.0).abs() < 1e-12);
    assert!((c.pressure_reflection - 0.999_444).abs() < 1e-4);
    let zl = echo_acoustics::waves::Impedance::new(1.479e6);
    let zback = echo_acoustics::waves::Impedance::new(1.25e7);
    let r0 = nl::single_layer_reflectance(za, zl, zback, 0.0)
        .unwrap()
        .value();
    let bare = ((1.25e7_f64 - 413.2) / (1.25e7 + 413.2)).powi(2);
    assert!((r0 - bare).abs() < 1e-12);
}

#[test]
fn room_modes_streaming_and_temperature() {
    use echo_acoustics::nonlinear_sound::room_mode_frequency;
    let dims = [Length::new(5.0), Length::new(4.0), Length::new(2.5)];
    let f = room_mode_frequency(dims, Velocity::new(343.2), [1, 0, 0])
        .unwrap()
        .value();
    assert!((f - 34.32).abs() < 1e-9);
    let u_s = nl::rayleigh_streaming_velocity(
        Length::new(0.3432 / 8.0),
        Velocity::new(1.0),
        TAU * 1000.0 / 343.2,
        Velocity::new(343.2),
    )
    .unwrap()
    .value();
    assert!(u_s < 0.0);
    assert!((u_s + 3.0 / (8.0 * 343.2)).abs() < 1e-12);
    let t = nl::adiabatic_temperature(
        Temperature::new(293.15),
        Length::new(50e-6),
        Length::new(5e-6),
        1.4,
    )
    .unwrap()
    .value();
    assert!((t - 293.15 * 10.0_f64.powf(1.2)).abs() < 1e-6, "{t}"); // (R0/R)^(3 (gamma - 1))
}
