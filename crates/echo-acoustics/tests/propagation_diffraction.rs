//! Tests for knife-edge diffraction (PH-17-029).

use echo_acoustics::propagation::diffraction::{
    DiffractionError, fresnel_parameter, insertion_loss_db, knife_edge_factor, wavelength,
};
use echo_core::units::{Dimensionless, Frequency, Length, Velocity};

#[test]
fn fresnel_factor_at_zero_is_one_half_and_il_is_6_02_db() {
    let f0 = knife_edge_factor(Dimensionless::new(0.0)).unwrap();
    assert!((f0.re - 0.5).abs() < 1.0e-12, "F(0) = {f0:?}");
    assert!(f0.im.abs() < 1.0e-12, "F(0) imaginary part {}", f0.im);
    let il = insertion_loss_db(Dimensionless::new(0.0)).unwrap();
    assert!((il - 20.0 * 2.0_f64.log10()).abs() < 1.0e-9, "IL(0) = {il}");
    assert!((il - 6.0206).abs() < 1.0e-3);
}

#[test]
fn card_example_v_1_080_gives_14_38_db() {
    let lambda = wavelength(Frequency::new(1000.0), Velocity::new(343.0)).unwrap();
    let v = fresnel_parameter(
        Length::new(1.0),
        Length::new(10.0),
        Length::new(10.0),
        lambda,
    )
    .unwrap();
    // Card: v = 1.080 for d1 = d2 = 10 m, λ = 0.343 m, h = 1 m.
    assert!((v.value() - 1.080).abs() < 0.002, "v = {}", v.value());
    let il = insertion_loss_db(v).unwrap();
    // Card: IL = 14.38 dB (numerical quadrature value).
    assert!((il - 14.38).abs() < 0.02, "IL = {il} dB");
}

#[test]
fn large_v_asymptotic_formula_matches_numerical_integral() {
    // Card: IL ≈ 12.95 + 20 log10 v; at v = 3 asymptotic 22.49 dB vs
    // quadrature 22.52 dB, difference about 0.03 dB (< 0.1 dB).
    for v in [2.5_f64, 3.0, 4.0, 6.0] {
        let numeric = insertion_loss_db(Dimensionless::new(v)).unwrap();
        let asymptotic = 12.95 + 20.0 * v.log10();
        let diff = (numeric - asymptotic).abs();
        assert!(
            diff < 0.1,
            "v={v}: numeric {numeric}, asymptotic {asymptotic}, diff {diff}"
        );
    }
    // At v = 3, the quadrature value is 22.52 dB.
    let at3 = insertion_loss_db(Dimensionless::new(3.0)).unwrap();
    assert!((at3 - 22.52).abs() < 0.05, "IL(3) = {at3}");
}

#[test]
fn negative_v_is_lit_and_has_the_card_enhancement_minimum() {
    // Far on the lit side, F → 1 and IL → 0 dB.
    let il_far = insertion_loss_db(Dimensionless::new(-18.0)).unwrap();
    assert!(il_far.abs() < 0.25, "IL(-18) = {il_far}");
    // Near v ≈ −1.2 the insertion loss dips to about −1.4 dB.
    let mut min_il = f64::INFINITY;
    let mut min_v = 0.0;
    for k in 0..=200 {
        let v = -2.0 + 0.01 * k as f64;
        let il = insertion_loss_db(Dimensionless::new(v)).unwrap();
        if il < min_il {
            min_il = il;
            min_v = v;
        }
    }
    assert!((min_v + 1.2).abs() < 0.1, "minimum at v = {min_v}");
    assert!((min_il + 1.4).abs() < 0.1, "minimum IL = {min_il}");
    // Shadow side (v > 0) is always attenuated: IL > 6 dB.
    for v in [0.5_f64, 1.0, 2.0, 5.0] {
        assert!(insertion_loss_db(Dimensionless::new(v)).unwrap() > 6.0);
    }
}

#[test]
fn invalid_geometry_is_an_error() {
    assert_eq!(
        fresnel_parameter(
            Length::new(1.0),
            Length::new(0.0),
            Length::new(1.0),
            Length::new(0.3)
        ),
        Err(DiffractionError::InvalidGeometry)
    );
    assert_eq!(
        wavelength(Frequency::new(0.0), Velocity::new(343.0)),
        Err(DiffractionError::InvalidGeometry)
    );
    assert_eq!(
        knife_edge_factor(Dimensionless::new(f64::NAN)),
        Err(DiffractionError::InvalidArgument)
    );
}
