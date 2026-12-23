//! Electrophoresis: Henry function limits, Hückel / Smoluchowski mobilities,
//! the card numerical example and the sign convention.
//!
//! Terms: PH-23-014

use echo_core::units::Velocity;
use echo_soft::colloid::electrophoresis::{
    electrophoretic_velocity, henry_function, henry_mobility, huckel_mobility,
    smoluchowski_mobility,
};
use echo_soft::colloid::{DynamicViscosity, ElectricField, Mobility, Voltage};

const EPS_R: f64 = 78.5;
const ZETA: f64 = -50.0e-3;
const ETA: f64 = 0.89e-3;

fn viscosity() -> DynamicViscosity {
    DynamicViscosity::new(ETA)
}

#[test]
fn henry_function_limits_are_one_and_three_halves() {
    let f_small = henry_function(1.0e-6).expect("valid");
    let f_large = henry_function(1.0e6).expect("valid");
    assert!((f_small - 1.0).abs() < 1.0e-9, "f(1e-6) = {f_small}");
    assert!((f_large - 1.5).abs() < 1.0e-9, "f(1e6) = {f_large}");
    assert!(henry_function(0.0).expect("valid") == 1.0);

    // Monotonic increasing from 1 to 1.5 across a logarithmic grid.
    let xs: Vec<f64> = (0..=24)
        .map(|i| 10.0_f64.powf(-3.0 + i as f64 * 0.25))
        .collect();
    let mut previous = 0.0;
    for &x in &xs {
        let f = henry_function(x).expect("valid");
        assert!((1.0..=1.5).contains(&f), "x {x}: f {f}");
        assert!(f >= previous, "not monotonic at x {x}: {f} < {previous}");
        previous = f;
    }
    // Intermediate value is strictly between the two limits.
    let mid = henry_function(1.0).expect("valid");
    assert!(mid > 1.05 && mid < 1.25, "f(1) = {mid}");
    assert!(henry_function(-1.0).is_err());
    assert!(henry_function(f64::NAN).is_err());
}

#[test]
fn mobilities_match_card_example_and_extremes() {
    let mu_smo = smoluchowski_mobility(EPS_R, Voltage::new(ZETA), viscosity())
        .expect("valid")
        .value();
    // Card: eps_r = 78.5, eta = 0.89 mPa s, zeta = -50 mV -> mu ~ -3.9e-8 m^2/V/s.
    let eps = EPS_R * 8.854_187_812_8e-12;
    let expected = eps * ZETA / ETA;
    assert!(((mu_smo - expected) / expected).abs() < 1.0e-12);
    assert!(
        ((mu_smo - (-3.9e-8)) / 3.9e-8).abs() < 1.0e-2,
        "mu = {mu_smo:e}"
    );
    assert!(mu_smo < 0.0);

    let mu_huckel = huckel_mobility(EPS_R, Voltage::new(ZETA), viscosity())
        .expect("valid")
        .value();
    assert!(((mu_huckel - (2.0 / 3.0) * mu_smo) / ((2.0 / 3.0) * mu_smo)).abs() < 1.0e-12);

    // Henry mobility: large kappa*a -> Smoluchowski, small kappa*a -> Huckel.
    let mu_large = henry_mobility(EPS_R, Voltage::new(ZETA), viscosity(), 1.0e6)
        .expect("valid")
        .value();
    let mu_small = henry_mobility(EPS_R, Voltage::new(ZETA), viscosity(), 1.0e-6)
        .expect("valid")
        .value();
    assert!(((mu_large - mu_smo) / mu_smo).abs() < 1.0e-9);
    assert!(((mu_small - mu_huckel) / mu_huckel).abs() < 1.0e-9);
    let mu_mid = henry_mobility(EPS_R, Voltage::new(ZETA), viscosity(), 1.0)
        .expect("valid")
        .value();
    // Negative zeta: more negative means faster in the field-opposing direction.
    assert!(
        mu_mid < mu_small && mu_mid > mu_large,
        "ordering {mu_small:e}, {mu_mid:e}, {mu_large:e}"
    );
    assert!(mu_mid.abs() > mu_huckel.abs() && mu_mid.abs() < mu_smo.abs());

    // Electric field 100 V/m (1 V/cm): speed ~3.9 um/s in the direction opposite to E.
    let v = electrophoretic_velocity(Mobility::new(mu_smo), ElectricField::new(100.0))
        .expect("valid")
        .value();
    assert!(((v - (-3.9e-6)) / 3.9e-6).abs() < 1.0e-2, "v = {v:e}");
    assert!(v < 0.0);
    // 1 um/s per (V/cm) = 1e-4 cm^2/V/s conversion check.
    let mu_from_velocity = v / 100.0;
    let in_cm2_per_vs = mu_from_velocity * 1.0e4;
    assert!(((in_cm2_per_vs - (-3.9e-4)) / 3.9e-4).abs() < 1.0e-2);
    let _ = Velocity::new(0.0);

    // Invalid inputs.
    assert!(smoluchowski_mobility(0.0, Voltage::new(ZETA), viscosity()).is_err());
    assert!(huckel_mobility(EPS_R, Voltage::new(ZETA), DynamicViscosity::new(0.0)).is_err());
    assert!(henry_mobility(EPS_R, Voltage::new(ZETA), viscosity(), -1.0).is_err());
    assert!(electrophoretic_velocity(Mobility::new(f64::NAN), ElectricField::new(1.0)).is_err());
}
