//! Vogel–Fulcher–Tammann viscosity: hand-computed value, Arrhenius limit, and range errors.
//!
//! Terms: PH-13-011

use echo_core::units::Temperature;
use echo_geo::volcanic::viscosity::Vft;

#[test]
fn vft_hand_computed_value() {
    // log10 μ = −2 + 1000 / (1000 − 500) = 0, so μ = 1 Pa s exactly.
    let law = Vft::new(-2.0, 1000.0, Temperature::new(500.0)).unwrap();
    let mu = law.viscosity(Temperature::new(1000.0)).unwrap().value();
    assert!((mu - 1.0).abs() < 1e-12, "mu {mu}");
}

#[test]
fn vft_with_zero_vogel_temperature_is_arrhenius() {
    // For C = 0: ln μ(T1) − ln μ(T2) = B ln10 (1/T1 − 1/T2) exactly.
    let (a, b) = (-3.0, 12_000.0);
    let law = Vft::new(a, b, Temperature::new(0.0)).unwrap();
    let (t1, t2) = (1200.0, 1400.0);
    let m1 = law.viscosity(Temperature::new(t1)).unwrap().value();
    let m2 = law.viscosity(Temperature::new(t2)).unwrap().value();
    let lhs = (m1 / m2).ln();
    let rhs = b * std::f64::consts::LN_10 * (1.0 / t1 - 1.0 / t2);
    assert!((lhs - rhs).abs() < 1e-12, "lhs {lhs} rhs {rhs}");
}

#[test]
fn vft_decreases_with_temperature_and_diverges_near_vogel_temperature() {
    let law = Vft::new(-4.0, 5000.0, Temperature::new(600.0)).unwrap();
    let mu = |t: f64| law.viscosity(Temperature::new(t)).unwrap().value();
    assert!(mu(1000.0) > mu(1200.0));
    assert!(mu(601.0) > 1e6 * mu(1200.0));
}

#[test]
fn vft_rejects_temperature_at_or_below_vogel_temperature() {
    let law = Vft::new(-2.0, 1000.0, Temperature::new(500.0)).unwrap();
    assert!(law.viscosity(Temperature::new(500.0)).is_err());
    assert!(law.viscosity(Temperature::new(400.0)).is_err());
}

#[test]
fn vft_rejects_negative_b_and_non_finite_coefficients() {
    assert!(Vft::new(-2.0, -1.0, Temperature::new(500.0)).is_err());
    assert!(Vft::new(f64::NAN, 1.0, Temperature::new(500.0)).is_err());
}
