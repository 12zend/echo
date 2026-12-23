//! Tests for `echo_mech::tribology::{wet, hydroplaning}` (card PH-25-011 and PH-25-012).
//!
//! Reference values are hand-evaluated in the test comments, or come from the card's
//! worked examples (computed independently there). The Horne & Dreher formula is tested
//! against the card's SI conversion, not against the NASA report (unverified source).
//!
//! Terms: PH-25-011, PH-25-012

use echo_core::units::{Density, Dimensionless, Length, Pressure, Velocity};

use echo_mech::tribology::hydroplaning::{horne_dreher_speed, hydroplaning_speed};
use echo_mech::tribology::reynolds::DynamicViscosity;
use echo_mech::tribology::wet::{
    Regime, StribeckCurve, capillary_bridge_force, film_thickness_ratio, hersey_number, regime,
};

fn rel_err(actual: f64, expected: f64) -> f64 {
    ((actual - expected) / expected).abs()
}

#[test]
fn hydroplaning_speed_matches_hand_value() {
    // p = 220 kPa, ρ_w = 998 kg/m³, C_L = 0.7: v = √(2·220000/(0.7·998)) = 25.10 m/s = 90.3 km/h.
    let v = hydroplaning_speed(
        Pressure::new(220.0e3),
        Dimensionless::new(0.7),
        Density::new(998.0),
    );
    assert!(rel_err(v.value(), 25.10) < 1e-3, "v = {}", v.value());
    assert!(rel_err(v.value() * 3.6, 90.3) < 1e-3);
    // C_L = 1 gives 21.0 m/s (card value).
    let v1 = hydroplaning_speed(
        Pressure::new(220.0e3),
        Dimensionless::new(1.0),
        Density::new(998.0),
    );
    assert!(rel_err(v1.value(), 21.0) < 2e-3, "v1 = {}", v1.value());
    // Speed scales with √p and with 1/√C_L.
    let v4 = hydroplaning_speed(
        Pressure::new(880.0e3),
        Dimensionless::new(0.7),
        Density::new(998.0),
    );
    assert!(rel_err(v4.value() / v.value(), 2.0) < 1e-12);
    assert!(rel_err(v1.value() / v.value(), (0.7_f64).sqrt()) < 1e-12);
}

#[test]
fn horne_dreher_matches_card_si_conversion() {
    // 9 kn at 1 psi (6.894757 kPa) is 9 × 1.852 = 16.668 km/h = 4.630 m/s.
    let v = horne_dreher_speed(Pressure::new(6894.757));
    assert!(rel_err(v.value(), 4.6300) < 1e-4, "v = {}", v.value());
    // At 220 kPa the card gives 6.348·√220 = 94.1 km/h.
    let v220 = horne_dreher_speed(Pressure::new(220.0e3));
    assert!(
        rel_err(v220.value() * 3.6, 94.1) < 2e-3,
        "{}",
        v220.value() * 3.6
    );
    // Scaling: pressure × 4 gives speed × 2.
    let v880 = horne_dreher_speed(Pressure::new(880.0e3));
    assert!(rel_err(v880.value() / v220.value(), 2.0) < 1e-12);
}

#[test]
fn hersey_number_and_film_ratio() {
    // η = 1e-3 Pa s, v = 0.5 m/s, p = 1 MPa: Hs = 1e-3 · 0.5 / 1e6 = 5e-10 m.
    let hs = hersey_number(
        DynamicViscosity::new(1.0e-3),
        Velocity::new(0.5),
        Pressure::new(1.0e6),
    );
    assert!(rel_err(hs.value(), 5.0e-10) < 1e-12);
    // Equal roughness 0.05 µm each: λ = 0.1/√(2·0.05²) = √2 → mixed regime.
    let lambda = film_thickness_ratio(
        Length::new(0.1e-6),
        Length::new(0.05e-6),
        Length::new(0.05e-6),
    );
    assert!(rel_err(lambda.value(), 2.0_f64.sqrt()) < 1e-12);
    assert_eq!(regime(lambda), Regime::Mixed);
    // Unequal roughness 0.3 and 0.4 µm: √(0.09 + 0.16) = 0.5 µm, so λ = 0.2 → boundary.
    let rough = film_thickness_ratio(
        Length::new(0.1e-6),
        Length::new(0.3e-6),
        Length::new(0.4e-6),
    );
    assert!(rel_err(rough.value(), 0.2) < 1e-12);
    assert_eq!(regime(rough), Regime::Boundary);
    assert_eq!(regime(Dimensionless::new(5.0)), Regime::FullFilm);
}

#[test]
fn capillary_force_formula_and_angle_dependence() {
    // R = 1 mm, γ = 0.072 N/m, θ = 0: F = 4π · 1e-3 · 0.072 = 9.048e-4 N.
    let f0 = capillary_bridge_force(Length::new(1.0e-3), 0.072, 0.0);
    assert!(rel_err(f0.value(), 9.0478e-4) < 1e-4, "F = {}", f0.value());
    // Linear in R.
    let f2 = capillary_bridge_force(Length::new(2.0e-3), 0.072, 0.0);
    assert!(rel_err(f2.value() / f0.value(), 2.0) < 1e-12);
    // cos θ: 60° gives half, 90° gives zero, 120° pulls the other way.
    let f60 = capillary_bridge_force(Length::new(1.0e-3), 0.072, 60.0);
    assert!(rel_err(f60.value() / f0.value(), 0.5) < 1e-12);
    let f90 = capillary_bridge_force(Length::new(1.0e-3), 0.072, 90.0);
    assert!(f90.value().abs() < 1e-15);
    let f120 = capillary_bridge_force(Length::new(1.0e-3), 0.072, 120.0);
    assert!(f120.value() < 0.0);
}

#[test]
fn stribeck_interpolates_in_log_hersey_and_clamps() {
    let curve = StribeckCurve::new(vec![
        (Length::new(1.0e-9), Dimensionless::new(0.6)),
        (Length::new(1.0e-8), Dimensionless::new(0.1)),
        (Length::new(1.0e-7), Dimensionless::new(0.05)),
    ])
    .unwrap();
    // At the nodes the table values are returned.
    assert!(rel_err(curve.friction(Length::new(1.0e-8)).value(), 0.1) < 1e-12);
    // Halfway in log₁₀ Hs between 1e-9 and 1e-8: linear in log gives the mean 0.35.
    let mid = curve.friction(Length::new(10.0_f64.powf(-8.5)));
    assert!(rel_err(mid.value(), 0.35) < 1e-12);
    // Clamped outside the table.
    assert!(rel_err(curve.friction(Length::new(1.0e-12)).value(), 0.6) < 1e-12);
    assert!(rel_err(curve.friction(Length::new(1.0e-3)).value(), 0.05) < 1e-12);
    // Invalid tables are refused.
    assert!(StribeckCurve::new(vec![(Length::new(1.0e-8), Dimensionless::new(0.1))]).is_err());
    assert!(
        StribeckCurve::new(vec![
            (Length::new(1.0e-8), Dimensionless::new(0.1)),
            (Length::new(1.0e-9), Dimensionless::new(0.6)),
        ])
        .is_err()
    );
}
