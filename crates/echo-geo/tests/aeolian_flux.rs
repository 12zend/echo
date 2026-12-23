//! Tests of the Bagnold saltation flux and threshold (T-0283).
//!
//! Reference values are independent of the implementation:
//! - the card's hand calculation q = 1.8 × (1.2/9.81) × 1 × 0.5³ = 2.7522936e-2;
//! - the Bagnold fluid-threshold formula evaluated independently in Python
//!   (0.23266897 m s⁻¹ for d = 0.25 mm, ρ_s = 2650, ρ_a = 1.2, g = 9.81, A = 0.1)
//!   and its exact scaling with d and density ratio;
//! - a central finite-difference derivative of the public flux for the
//!   logarithmic sensitivity;
//! - exact zero at/below threshold and strict monotonicity above.
//!
//! Terms: PH-13-031, PH-13-032

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Velocity};
use echo_geo::aeolian::{
    BagnoldParams, bagnold_flux, flux_logarithmic_sensitivity, threshold_friction_velocity,
};

fn base_params(threshold: f64) -> BagnoldParams {
    BagnoldParams {
        coefficient: Dimensionless::new(1.8),
        air_density: Density::new(1.2),
        gravity: Acceleration::new(9.81),
        reference_diameter: Length::new(2.5e-4),
        grain_diameter: Length::new(2.5e-4),
        threshold_u_star: Velocity::new(threshold),
    }
}

#[test]
fn bagnold_hand_calculation_matches_the_card_and_threshold_value() {
    let p0 = base_params(0.0);
    let q = bagnold_flux(Velocity::new(0.5), &p0).expect("valid");
    let expected_hand = 2.7522935779816512e-2;
    let rel = (q.value() - expected_hand).abs() / expected_hand;
    assert!(rel < 1e-12, "q = {} rel = {rel}", q.value());
    // The card's rounded value 2.75e-2 is within its L1 tolerance 1e-6? The
    // rounded card value differs by 8.4e-4 relative, so compare to the exact
    // hand expression above and only sanity-check the digit sequence.
    assert!((q.value() - 2.75e-2).abs() / 2.75e-2 < 1e-3);

    let ut = threshold_friction_velocity(
        Length::new(2.5e-4),
        Density::new(2650.0),
        Density::new(1.2),
        Acceleration::new(9.81),
        Dimensionless::new(0.1),
    )
    .expect("valid threshold");
    let expected_ut = 0.2326689708577403;
    assert!(
        (ut.value() - expected_ut).abs() / expected_ut < 1e-12,
        "ut = {} expected = {expected_ut}",
        ut.value()
    );

    let pt = base_params(ut.value());
    let qt = bagnold_flux(Velocity::new(0.5), &pt).expect("valid");
    let expected_qt = 0.024749614714780592;
    assert!(
        (qt.value() - expected_qt).abs() / expected_qt < 1e-12,
        "q_threshold = {} expected = {expected_qt}",
        qt.value()
    );
}

#[test]
fn threshold_scales_with_diameter_and_density_ratio() {
    let g = Acceleration::new(9.81);
    let rho_a = Density::new(1.2);
    let a = Dimensionless::new(0.085);
    let mut prev = 0.0;
    for d_mm in [0.15_f64, 0.2, 0.25, 0.3] {
        let ut = threshold_friction_velocity(
            Length::new(d_mm * 1e-3),
            Density::new(2650.0),
            rho_a,
            g,
            a,
        )
        .expect("valid");
        let expected = 0.085 * ((2650.0 - 1.2) / 1.2 * 9.81 * d_mm * 1e-3).sqrt();
        assert!((ut.value() - expected).abs() / expected < 1e-14);
        assert!(ut.value() > prev);
        prev = ut.value();
    }
    // Moon-like gravity scales u*_t as sqrt(g).
    let ut_earth = threshold_friction_velocity(
        Length::new(2.5e-4),
        Density::new(2650.0),
        rho_a,
        g,
        Dimensionless::new(0.1),
    )
    .unwrap();
    let ut_moon = threshold_friction_velocity(
        Length::new(2.5e-4),
        Density::new(2650.0),
        rho_a,
        Acceleration::new(1.62),
        Dimensionless::new(0.1),
    )
    .unwrap();
    let ratio = ut_moon.value() / ut_earth.value();
    assert!((ratio - (1.62_f64 / 9.81).sqrt()).abs() < 1e-14);
}

#[test]
fn flux_is_zero_at_and_below_threshold_and_strictly_monotone_above() {
    let ut = threshold_friction_velocity(
        Length::new(2.5e-4),
        Density::new(2650.0),
        Density::new(1.2),
        Acceleration::new(9.81),
        Dimensionless::new(0.1),
    )
    .unwrap()
    .value();
    let p = base_params(ut);
    for u in [0.0, 0.25 * ut, 0.9 * ut, ut] {
        let q = bagnold_flux(Velocity::new(u), &p).unwrap();
        assert_eq!(q.value(), 0.0, "u = {u} should give zero flux");
    }
    let mut prev = 0.0;
    for frac in [1.0001_f64, 1.01, 1.1, 1.5, 2.0, 3.0] {
        let u = ut * frac;
        let q = bagnold_flux(Velocity::new(u), &p).unwrap().value();
        let expected = 1.8 * (1.2 / 9.81) * (u * u * u - ut * ut * ut);
        assert!((q - expected).abs() / expected < 1e-14);
        assert!(q > prev, "flux must increase above threshold at {u}");
        assert!(q > 0.0);
        prev = q;
    }
    // Grain diameter enters as sqrt(D/d): doubling d divides the coefficient by sqrt(2).
    let p0 = base_params(0.0);
    let mut p2 = p0;
    p2.grain_diameter = Length::new(5.0e-4);
    let q1 = bagnold_flux(Velocity::new(0.6), &p0).unwrap().value();
    let q2 = bagnold_flux(Velocity::new(0.6), &p2).unwrap().value();
    assert!((q2 / q1 - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-14);
}

#[test]
fn logarithmic_sensitivity_matches_a_finite_difference() {
    let ut = threshold_friction_velocity(
        Length::new(2.5e-4),
        Density::new(2650.0),
        Density::new(1.2),
        Acceleration::new(9.81),
        Dimensionless::new(0.1),
    )
    .unwrap()
    .value();
    for threshold in [0.0, ut] {
        let p = base_params(threshold);
        for u in [0.35_f64, 0.5, 0.8] {
            if u <= threshold {
                continue;
            }
            let h = 1e-6;
            let qp = bagnold_flux(Velocity::new(u + h), &p).unwrap().value();
            let qm = bagnold_flux(Velocity::new(u - h), &p).unwrap().value();
            let q0 = bagnold_flux(Velocity::new(u), &p).unwrap().value();
            let numeric = (u / q0) * (qp - qm) / (2.0 * h);
            let analytic = flux_logarithmic_sensitivity(Velocity::new(u), &p)
                .unwrap()
                .into_scalar();
            assert!(
                (analytic - numeric).abs() / numeric < 1e-7,
                "threshold={threshold} u={u} analytic={analytic} numeric={numeric}"
            );
        }
    }
    let p = base_params(0.5);
    assert!(flux_logarithmic_sensitivity(Velocity::new(0.5), &p).is_err());
    assert!(bagnold_flux(Velocity::new(-0.1), &p).is_err());
}

#[test]
fn invalid_parameters_are_rejected() {
    let good = base_params(0.2);
    assert!(good.validate().is_ok());

    let mut p = good;
    p.coefficient = Dimensionless::new(-1.0);
    assert!(bagnold_flux(Velocity::new(0.5), &p).is_err());

    let mut p = good;
    p.air_density = Density::new(0.0);
    assert!(bagnold_flux(Velocity::new(0.5), &p).is_err());

    let mut p = good;
    p.gravity = Acceleration::new(f64::NAN);
    assert!(bagnold_flux(Velocity::new(0.5), &p).is_err());

    let mut p = good;
    p.grain_diameter = Length::new(0.0);
    assert!(bagnold_flux(Velocity::new(0.5), &p).is_err());

    // Threshold requires denser grains than the fluid.
    assert!(
        threshold_friction_velocity(
            Length::new(2.5e-4),
            Density::new(1.0),
            Density::new(1.2),
            Acceleration::new(9.81),
            Dimensionless::new(0.1),
        )
        .is_err()
    );
    // Non-positive threshold coefficient.
    assert!(
        threshold_friction_velocity(
            Length::new(2.5e-4),
            Density::new(2650.0),
            Density::new(1.2),
            Acceleration::new(9.81),
            Dimensionless::new(0.0),
        )
        .is_err()
    );
}
