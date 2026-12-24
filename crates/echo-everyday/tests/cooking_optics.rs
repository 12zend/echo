//! Tests for the browned-surface colour model (PH-27-004, Kubelka-Munk).
//!
//! Anchors that do not depend on the implementation:
//! - Kubelka-Munk at K/S = 0.25 gives R∞ = 0.5 exactly: a = 0.25, a² + 2a = 0.5625,
//!   so R∞ = 1 + a - sqrt(a² + 2a) = 1.25 - 0.75.
//! - Limits: K/S → 0 gives R∞ → 1, K/S → ∞ gives R∞ → 0.
//! - Monotonicity of reflectance in the browning degree and in the absorption gain.

use echo_core::units::{Dimensionless, InverseLength};
use echo_everyday::cooking::optics::{
    band_reflectance, browning_absorption, k_over_s_from_reflectance, reflectance_infinite,
};

#[test]
fn kubelka_munk_anchor_at_quarter() {
    let r = reflectance_infinite(Dimensionless::new(0.25))
        .unwrap()
        .value();
    assert!((r - 0.5).abs() < 1e-14, "R = {r}");
    // Inverse at R = 0.5 gives K/S = (0.5)^2 / 1 = 0.25.
    let ks = k_over_s_from_reflectance(Dimensionless::new(0.5))
        .unwrap()
        .value();
    assert!((ks - 0.25).abs() < 1e-14);
}

#[test]
fn kubelka_munk_round_trip_and_limits() {
    for ks in [0.01, 0.2, 1.0, 5.0, 40.0] {
        let r = reflectance_infinite(Dimensionless::new(ks)).unwrap();
        let back = k_over_s_from_reflectance(r).unwrap().value();
        assert!(
            (back - ks).abs() / ks < 1e-9,
            "K/S {ks} -> R {} -> {back}",
            r.value()
        );
    }
    assert!(
        (reflectance_infinite(Dimensionless::new(0.0))
            .unwrap()
            .value()
            - 1.0)
            .abs()
            < 1e-15
    );
    assert!(
        reflectance_infinite(Dimensionless::new(1e6))
            .unwrap()
            .value()
            < 1e-5
    );
}

#[test]
fn browning_absorption_is_linear_in_degree() {
    let base = InverseLength::new(10.0);
    let gain = InverseLength::new(50.0);
    for x in [0.0, 0.25, 0.5, 1.0] {
        let k = browning_absorption(base, gain, Dimensionless::new(x))
            .unwrap()
            .value();
        assert!((k - (10.0 + 50.0 * x)).abs() < 1e-12);
    }
}

#[test]
fn reflectance_falls_with_browning_and_blue_falls_most() {
    let scattering = InverseLength::new(100.0);
    // Blue band gains more absorption than red (test values, not a fitted colour).
    let blue = |x: f64| {
        band_reflectance(
            InverseLength::new(5.0),
            InverseLength::new(120.0),
            scattering,
            Dimensionless::new(x),
        )
        .unwrap()
        .value()
    };
    let red = |x: f64| {
        band_reflectance(
            InverseLength::new(5.0),
            InverseLength::new(10.0),
            scattering,
            Dimensionless::new(x),
        )
        .unwrap()
        .value()
    };
    let mut prev_blue = f64::INFINITY;
    let mut prev_red = f64::INFINITY;
    for k in 0..=10 {
        let x = k as f64 / 10.0;
        let (b, r) = (blue(x), red(x));
        assert!(b <= prev_blue + 1e-15 && r <= prev_red + 1e-15);
        prev_blue = b;
        prev_red = r;
    }
    // At full browning the blue reflectance drops by a larger factor than the red one.
    let blue_drop = blue(0.0) / blue(1.0);
    let red_drop = red(0.0) / red(1.0);
    assert!(blue_drop > red_drop, "blue {blue_drop} red {red_drop}");
}

#[test]
fn zero_degree_gives_baseline_reflectance() {
    let scattering = InverseLength::new(100.0);
    let baseline = InverseLength::new(5.0);
    let r0 = band_reflectance(
        baseline,
        InverseLength::new(80.0),
        scattering,
        Dimensionless::new(0.0),
    )
    .unwrap()
    .value();
    let direct = reflectance_infinite(Dimensionless::new(5.0 / 100.0))
        .unwrap()
        .value();
    assert!((r0 - direct).abs() < 1e-15);
}

#[test]
fn invalid_inputs_are_rejected() {
    assert!(reflectance_infinite(Dimensionless::new(-0.1)).is_err());
    assert!(k_over_s_from_reflectance(Dimensionless::new(0.0)).is_err());
    assert!(
        browning_absorption(
            InverseLength::new(1.0),
            InverseLength::new(1.0),
            Dimensionless::new(1.5)
        )
        .is_err()
    );
    assert!(
        band_reflectance(
            InverseLength::new(1.0),
            InverseLength::new(1.0),
            InverseLength::new(0.0),
            Dimensionless::new(0.5),
        )
        .is_err()
    );
}
