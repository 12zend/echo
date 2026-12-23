//! Tests for `echo_mech::tribology::ehl` (card PH-25-004).
//!
//! What is tested: the Barus law (exact exponential), the dimensionless groups (hand
//! values), the limit of the ellipticity factor, and a plausibility range for a typical
//! steel roller. The Hamrock–Dowson coefficients are NOT validated here (status: unverified
//! in the module). The card's numerical EHL solution, which would be the real validation,
//! is not implemented.
//!
//! Terms: PH-25-004

use echo_core::units::{Force, Length, Pressure, Velocity};
use echo_mech::tribology::ehl::{
    PressureViscosityCoefficient, barus_viscosity, ehl_groups, hamrock_dowson_min_film,
    plane_strain_modulus,
};
use echo_mech::tribology::reynolds::DynamicViscosity;

fn rel_err(actual: f64, expected: f64) -> f64 {
    ((actual - expected) / expected).abs()
}

#[test]
fn barus_law_is_exact_exponential() {
    // α = 2e-8 Pa⁻¹, p = 1e8 Pa: η = η₀ e² (exp(2) = 7.389056).
    let eta0 = DynamicViscosity::new(0.05);
    let eta = barus_viscosity(
        eta0,
        PressureViscosityCoefficient::new(2.0e-8),
        Pressure::new(1.0e8),
    );
    assert!(rel_err(eta.value(), 0.05 * 7.389_056_098_930_65) < 1e-12);
    // No pressure, or no pressure dependence: η₀ unchanged.
    assert_eq!(
        barus_viscosity(
            eta0,
            PressureViscosityCoefficient::new(2.0e-8),
            Pressure::new(0.0)
        )
        .value(),
        0.05
    );
    assert_eq!(
        barus_viscosity(
            eta0,
            PressureViscosityCoefficient::new(0.0),
            Pressure::new(1.0e9)
        )
        .value(),
        0.05
    );
}

#[test]
fn plane_strain_modulus_is_twice_reduced_modulus() {
    // E* = 2.2e11 Pa, so E′ = 4.4e11 Pa (card: E′ = 2E*, not E*).
    let e_prime = plane_strain_modulus(Pressure::new(2.2e11));
    assert!(rel_err(e_prime.value(), 4.4e11) < 1e-12);
}

#[test]
fn dimensionless_groups_match_hand_values() {
    // η₀ = 0.05 Pa s, u = 2 m/s, α = 2e-8 Pa⁻¹, E* = 2.2e11, R_x = 10 mm, F = 1000 N.
    // E′ = 4.4e11. U = 0.1/(4.4e11·0.01) = 2.2727e-11; G = 8800; W = 1000/(4.4e11·1e-4).
    let g = ehl_groups(
        DynamicViscosity::new(0.05),
        Velocity::new(2.0),
        PressureViscosityCoefficient::new(2.0e-8),
        plane_strain_modulus(Pressure::new(2.2e11)),
        Length::new(0.01),
        Force::new(1000.0),
    );
    assert!(rel_err(g.speed.value(), 0.1 / 4.4e9) < 1e-12);
    assert!(rel_err(g.material.value(), 8800.0) < 1e-12);
    assert!(rel_err(g.load.value(), 1000.0 / 4.4e7) < 1e-12);
}

#[test]
fn ellipticity_factor_tends_to_one_for_large_k() {
    let g = ehl_groups(
        DynamicViscosity::new(0.05),
        Velocity::new(2.0),
        PressureViscosityCoefficient::new(2.0e-8),
        plane_strain_modulus(Pressure::new(2.2e11)),
        Length::new(0.01),
        Force::new(1000.0),
    );
    let r = Length::new(0.01);
    let h10 = hamrock_dowson_min_film(g, r, 10.0).value();
    let h100 = hamrock_dowson_min_film(g, r, 100.0).value();
    // The factor (1 − e^(−0.68k)) is 1 − 1e-3 at k = 10 and 1 to round-off at k = 100.
    assert!(rel_err(h100, h10) < 2e-3);
}

#[test]
fn minimum_film_of_a_steel_roller_is_in_the_sub_micrometre_range() {
    // Plausibility only (not a validation of the regression): a steel roller with the
    // values above gives h_min of a few tenths of a micrometre.
    let g = ehl_groups(
        DynamicViscosity::new(0.05),
        Velocity::new(2.0),
        PressureViscosityCoefficient::new(2.0e-8),
        plane_strain_modulus(Pressure::new(2.2e11)),
        Length::new(0.01),
        Force::new(1000.0),
    );
    let h = hamrock_dowson_min_film(g, Length::new(0.01), 1.0).value();
    assert!(h > 1.0e-7 && h < 1.0e-6, "h_min = {h} m");
}
