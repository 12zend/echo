//! Wind-sea spectrum and directional spreading (PH-05-037).
//!
//! Reference: with gamma = 1 the JONSWAP form is Pierson–Moskowitz, whose zeroth moment is
//! derived here in closed form: with u = omega_p / omega, the integral reduces to
//! `omega_p^-4 * int_0^inf u^3 exp(-5 u^4 / 4) du = omega_p^-4 / 5`, so `m0 = alpha g^2 / (5 omega_p^4)`.
//! Spreading normalization is checked against closed forms for s = 1 and s = 2
//! (`int cos^2(t/2) dt = pi` and `int cos^4(t/2) dt = 3 pi / 4` over one turn).

use echo_core::units::{Acceleration, Dimensionless, Frequency};
use echo_hydro::waves::spectrum::{CosPowerSpread, JonswapSpectrum, SpectrumError};

const G: f64 = 9.80665;

fn spectrum(alpha: f64, wp: f64, gamma: f64) -> JonswapSpectrum {
    JonswapSpectrum::new(
        Frequency::new(wp),
        Acceleration::new(G),
        Dimensionless::new(alpha),
        Dimensionless::new(gamma),
        Dimensionless::new(0.07),
        Dimensionless::new(0.09),
    )
    .expect("valid parameters")
}

#[test]
fn pierson_moskowitz_zeroth_moment_matches_closed_form() {
    let alpha = 0.0081;
    for &wp in &[0.5, 0.8, 1.2] {
        let s = spectrum(alpha, wp, 1.0);
        let m0 = s.zeroth_moment().value();
        let exact = alpha * G * G / (5.0 * wp.powi(4));
        let rel = ((m0 - exact) / exact).abs();
        assert!(rel < 1e-6, "omega_p={wp}: m0={m0} exact={exact} rel={rel}");
    }
}

#[test]
fn significant_wave_height_is_four_sqrt_m0() {
    let s = spectrum(0.0081, 0.8, 3.3);
    let hs = s.significant_wave_height().value();
    let m0 = s.zeroth_moment().value();
    assert!((hs - 4.0 * m0.sqrt()).abs() < 1e-12);
    // PM with omega_p = 0.8 rad/s: H_s = 4 sqrt(alpha g^2 / (5 wp^4)) = 4 sqrt(0.3800) = 2.47 m.
    let pm = spectrum(0.0081, 0.8, 1.0).significant_wave_height().value();
    let exact = 4.0 * (0.0081 * G * G / (5.0 * 0.8_f64.powi(4))).sqrt();
    assert!(
        ((pm - exact) / exact).abs() < 1e-6,
        "H_s={pm} exact={exact}"
    );
}

#[test]
fn jonswap_peak_is_near_the_peak_frequency() {
    let wp = 0.9;
    let s = spectrum(0.0081, wp, 3.3);
    let mut best = (0.0, 0.0);
    for i in 1..20_000 {
        let w = 0.05 + 0.0002 * i as f64;
        let d = s.density(Frequency::new(w)).value();
        if d > best.1 {
            best = (w, d);
        }
    }
    assert!((best.0 - wp).abs() < 0.01, "peak at {} vs {wp}", best.0);
}

#[test]
fn peak_enhancement_raises_the_spectrum_at_the_peak() {
    let wp = 0.9;
    let peaked = spectrum(0.0081, wp, 3.3)
        .density(Frequency::new(wp))
        .value();
    let pm = spectrum(0.0081, wp, 1.0)
        .density(Frequency::new(wp))
        .value();
    let ratio = peaked / pm;
    assert!(
        (ratio - 3.3).abs() < 1e-12,
        "gamma^r at the peak with r = 1: {ratio}"
    );
}

#[test]
fn invalid_shape_parameters_are_rejected() {
    let r = JonswapSpectrum::new(
        Frequency::new(0.8),
        Acceleration::new(G),
        Dimensionless::new(-0.1),
        Dimensionless::new(3.3),
        Dimensionless::new(0.07),
        Dimensionless::new(0.09),
    );
    assert_eq!(r.unwrap_err(), SpectrumError::InvalidParameter);
}

fn integrate_over_turn(f: impl Fn(f64) -> f64) -> f64 {
    // Midpoint rule on a different grid from the code under test.
    let n = 200_001usize;
    let h = 2.0 * std::f64::consts::PI / (n as f64 - 1.0);
    (0..n)
        .map(|i| f(-std::f64::consts::PI + i as f64 * h) * h)
        .sum::<f64>()
}

#[test]
fn spreading_normalizes_to_one_and_matches_closed_forms() {
    // s = 1: D(theta0) = 1/pi. s = 2: D(theta0) = 4/(3 pi).
    let s1 = CosPowerSpread::new(1.0, 0.3).expect("valid");
    assert!((s1.density(0.3) - 1.0 / std::f64::consts::PI).abs() < 1e-9);
    let s2 = CosPowerSpread::new(2.0, 0.0).expect("valid");
    assert!((s2.density(0.0) - 4.0 / (3.0 * std::f64::consts::PI)).abs() < 1e-9);
    for spread in [s1, s2] {
        let total = integrate_over_turn(|t| spread.density(t));
        assert!((total - 1.0).abs() < 1e-6, "norm {total}");
    }
}

#[test]
fn spreading_is_centred_on_the_mean_direction() {
    let s = CosPowerSpread::new(4.0, 1.1).expect("valid");
    // Symmetric about the mean, and periodic over one turn.
    for &d in &[0.2, 0.9, 2.5] {
        assert!((s.density(1.1 + d) - s.density(1.1 - d)).abs() < 1e-12);
        assert!(
            (s.density(1.1 + d) - s.density(1.1 + d + 2.0 * std::f64::consts::PI)).abs() < 1e-12
        );
    }
    assert!(s.density(1.1) > s.density(1.1 + 1.0));
}
