//! Tests for fretting wear and Mindlin partial slip.
//! Terms: PH-25-007

use echo_core::units::{Dimensionless, Energy, Force, Length, Pressure};
use echo_mech::wear::WearError;
use echo_mech::wear::fretting::{
    EnergyWearCoefficient, archard_wear_volume, energy_wear_volume, fretting_archard_volume,
    full_slip_distance_per_cycle, full_slip_energy, full_slip_hysteresis_loop, full_slip_threshold,
    mindlin_full_slip_displacement, mindlin_initial_stiffness, mindlin_shear_modulus,
    mindlin_tangential_displacement, mindlin_tangential_force,
};

fn rel(actual: f64, expected: f64, tol: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err <= tol,
        "{label}: {actual:e} vs {expected:e} (rel {err:e})"
    );
}

#[test]
fn full_slip_energy_card_example_and_hysteresis_area() {
    let mu = Dimensionless::new(0.5);
    let p = Force::new(100.0);
    let k = echo_mech::oscillator::SpringConstant::new(1.0e6);
    let delta = Length::new(100.0e-6);
    let threshold = full_slip_threshold(mu, p, k).unwrap().value();
    rel(threshold, 50.0e-6, 1e-12, "full slip threshold");
    let energy = full_slip_energy(mu, p, delta, k).unwrap().value();
    rel(energy, 0.01, 1e-12, "card full-slip energy");
    let s = full_slip_distance_per_cycle(mu, p, delta, k)
        .unwrap()
        .value();
    rel(
        s,
        4.0 * (100.0 - 50.0) * 1e-6,
        1e-12,
        "slip distance per cycle",
    );
    let loop_ = full_slip_hysteresis_loop(mu, p, delta, k, 8).unwrap();
    rel(
        loop_.energy.value(),
        energy,
        1e-9,
        "hysteresis polygon area",
    );
    // Below the threshold full-slip formula must refuse.
    assert!(matches!(
        full_slip_energy(mu, p, Length::new(40.0e-6), k),
        Err(WearError::OutOfRange { .. })
    ));
    // Archard wear per cycle: V = K F s / H.
    let v = archard_wear_volume(
        Dimensionless::new(1.0e-3),
        p,
        Length::new(s),
        Pressure::new(2.0e9),
    )
    .unwrap()
    .value();
    rel(v, 1.0e-3 * 100.0 * s / 2.0e9, 1e-12, "Archard volume");
    let vn = fretting_archard_volume(
        Dimensionless::new(1.0e-3),
        p,
        mu,
        delta,
        k,
        Pressure::new(2.0e9),
        100.0,
    )
    .unwrap()
    .value();
    rel(vn, 100.0 * v, 1e-12, "100-cycle volume");
}

#[test]
fn mindlin_partial_slip_matches_card_and_inverse() {
    let g1 = Pressure::new(80.0e9);
    let g2 = Pressure::new(80.0e9);
    let nu = Dimensionless::new(0.3);
    let g_star = mindlin_shear_modulus(g1, nu, g2, nu).unwrap();
    rel(
        g_star.value(),
        1.0 / (2.0 * 1.7 / 80.0e9),
        1e-12,
        "combined shear modulus",
    );
    let a = Length::new(1.0e-4);
    let k_t = mindlin_initial_stiffness(a, g_star).unwrap().value();
    rel(k_t, 8.0 * 1.0e-4 * g_star.value(), 1e-12, "k_t = 8 a G*");
    let mu = Dimensionless::new(0.5);
    let p = Force::new(100.0);
    let delta_t = mindlin_full_slip_displacement(p, mu, a, g_star)
        .unwrap()
        .value();
    rel(
        delta_t,
        1.5 * mu.value() * p.value() / k_t,
        1e-12,
        "delta_t = 1.5 muP/k_t",
    );
    rel(
        delta_t,
        3.0 * mu.value() * p.value() / (16.0 * 1.0e-4 * g_star.value()),
        1e-12,
        "delta_t card formula",
    );
    // Small-load initial stiffness dQ/ddelta at Q = 0 is k_t.
    let small = mindlin_tangential_displacement(p, Force::new(0.05), mu, a, g_star)
        .unwrap()
        .value();
    rel(small * k_t, 0.05, 1e-3, "initial tangential stiffness");
    // Inverse round trip over the partial slip range.
    for frac in [0.0, 0.1, 0.5, 0.9, 1.0] {
        let q = Force::new(frac * mu.value() * p.value());
        let d = mindlin_tangential_displacement(p, q, mu, a, g_star).unwrap();
        let back = mindlin_tangential_force(d, p, mu, a, g_star)
            .unwrap()
            .value();
        if frac == 0.0 {
            assert!(back.abs() < 1e-12);
        } else {
            rel(back, frac * mu.value() * p.value(), 1e-9, "inverse");
        }
    }
    // Above mu P the partial-slip branch is outside its range.
    assert!(mindlin_tangential_displacement(p, Force::new(51.0), mu, a, g_star).is_err());
    // Energy wear V = alpha_E E.
    let alpha = EnergyWearCoefficient::new(1.0e-12);
    let vw = energy_wear_volume(alpha, Energy::new(0.01))
        .unwrap()
        .value();
    rel(vw, 1.0e-14, 1e-12, "energy wear volume");
}
