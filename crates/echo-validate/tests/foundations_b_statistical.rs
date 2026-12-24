//! Model tests for the Langevin thermostat, equipartition, ergodicity and the
//! fluctuation-dissipation (Einstein) relation (T-0331).
//!
//! Terms: PH-01-043, PH-01-046

use echo_core::rng::Rng;
use echo_core::units::{Mass, Time};
use echo_validate::foundations_b::statistical::{
    free_langevin_msd, langevin_harmonic, langevin_harmonic_ensemble,
};

const K_B: f64 = 1.380649e-23;

#[test]
fn harmonic_langevin_equipartition_is_deterministic_per_seed() {
    let mass = Mass::new(1.0);
    let stiffness = 1.0;
    let friction = 1.0;
    let temperature = 300.0;
    let dt = Time::new(0.01);
    let steps = 120_000usize;
    let burn_in = 20_000usize;
    let rng = Rng::new(77, 0);
    let first = langevin_harmonic(
        mass,
        stiffness,
        friction,
        temperature,
        K_B,
        dt,
        steps,
        burn_in,
        1000,
        &rng,
    )
    .unwrap();
    let again = langevin_harmonic(
        mass,
        stiffness,
        friction,
        temperature,
        K_B,
        dt,
        steps,
        burn_in,
        1000,
        &rng,
    )
    .unwrap();
    assert_eq!(first, again, "same seed and stream must be bit-identical");

    let expected_x2 = K_B * temperature / stiffness;
    let expected_v2 = K_B * temperature / mass.value();
    assert!(
        (first.mean_x2 - expected_x2).abs() / expected_x2 < 0.15,
        "x2 {} vs {expected_x2}",
        first.mean_x2
    );
    assert!(
        (first.mean_v2 - expected_v2).abs() / expected_v2 < 0.15,
        "v2 {} vs {expected_v2}",
        first.mean_v2
    );

    // Independent stream must differ but agree statistically.
    let other_rng = Rng::new(77, 9);
    let other = langevin_harmonic(
        mass,
        stiffness,
        friction,
        temperature,
        K_B,
        dt,
        steps,
        burn_in,
        1000,
        &other_rng,
    )
    .unwrap();
    assert_ne!(first.mean_x2, other.mean_x2);
    assert!(
        (other.mean_x2 - expected_x2).abs() / expected_x2 < 0.15,
        "other x2 {} vs {expected_x2}",
        other.mean_x2
    );
}

#[test]
fn langevin_ensemble_and_free_msd_match_canonical_and_einstein_values() {
    let mass = Mass::new(1.0);
    let stiffness = 1.0;
    let friction = 1.0;
    let temperature = 300.0;
    let dt = Time::new(0.01);
    let (ens_x2, ens_v2) = langevin_harmonic_ensemble(
        mass,
        stiffness,
        friction,
        temperature,
        K_B,
        dt,
        2000,
        512,
        2024,
    )
    .unwrap();
    let expected_x2 = K_B * temperature / stiffness;
    let expected_v2 = K_B * temperature / mass.value();
    assert!(
        (ens_x2 - expected_x2).abs() / expected_x2 < 0.15,
        "ensemble x2 {ens_x2} vs {expected_x2}"
    );
    assert!(
        (ens_v2 - expected_v2).abs() / expected_v2 < 0.15,
        "ensemble v2 {ens_v2} vs {expected_v2}"
    );

    let dt_msd = Time::new(0.05);
    let steps_msd = 2000usize;
    let t = steps_msd as f64 * dt_msd.value();
    let msd = free_langevin_msd(
        mass,
        friction,
        temperature,
        K_B,
        dt_msd,
        steps_msd,
        512,
        2025,
    )
    .unwrap();
    let msd_again = free_langevin_msd(
        mass,
        friction,
        temperature,
        K_B,
        dt_msd,
        steps_msd,
        512,
        2025,
    )
    .unwrap();
    assert_eq!(msd, msd_again);
    let d_measured = msd / (2.0 * t);
    let d_expected = K_B * temperature / friction;
    assert!(
        (d_measured - d_expected).abs() / d_expected < 0.15,
        "D measured {d_measured} vs {d_expected}"
    );
    assert!(free_langevin_msd(mass, 0.0, temperature, K_B, dt_msd, 10, 10, 1).is_err());
}
