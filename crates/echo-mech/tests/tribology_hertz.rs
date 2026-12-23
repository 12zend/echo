//! Tests for `echo_mech::tribology::hertz`.
//!
//! Reference values are independent of the implementation:
//! - the numbers of card PH-25-002 (section 10, computed in double precision there);
//! - the force equilibrium `∫ p dA = F` by numerical quadrature;
//! - the Boussinesq superposition at the centre of the half-space, `u = (1−ν²)/(πE) ∫ p/r dA`,
//!   summed over both bodies, which must equal the approach `a²/R` of the sphere model;
//! - hand-evaluated reduced modulus and reduced radius for mismatched bodies.
//!
//! Terms: PH-25-002

use echo_core::units::{Force, Length, Pressure};
use echo_mech::tribology::hertz::{
    ElasticBody, HertzError, LinearLoad, line_contact, reduced_modulus, reduced_radius,
    sphere_on_plane, sphere_on_sphere,
};
use std::f64::consts::PI;

const STEEL: ElasticBody = ElasticBody {
    youngs_modulus: Pressure::new(200.0e9),
    poisson_ratio: 0.3,
};

/// A second material with different modulus and Poisson ratio, used only as a test case.
const ALUMINIUM_LIKE: ElasticBody = ElasticBody {
    youngs_modulus: Pressure::new(70.0e9),
    poisson_ratio: 0.33,
};

fn rel_err(actual: f64, expected: f64) -> f64 {
    ((actual - expected) / expected).abs()
}

/// Pressure profile of the sphere contact: `p(r) = p₀ sqrt(1 − r²/a²)` for `r ≤ a`.
fn pressure_profile(p0: f64, a: f64, r: f64) -> f64 {
    if r >= a {
        0.0
    } else {
        p0 * (1.0 - (r / a) * (r / a)).sqrt()
    }
}

/// Midpoint quadrature of `∫₀^a p(r) dr` with the substitution `r = a sin θ`, which removes
/// the square-root edge singularity of the profile.
fn integral_radial_pressure(p0: f64, a: f64, n: usize) -> f64 {
    let h = (PI / 2.0) / n as f64;
    (0..n)
        .map(|i| {
            let theta = (i as f64 + 0.5) * h;
            let r = a * theta.sin();
            pressure_profile(p0, a, r) * a * theta.cos() * h
        })
        .sum()
}

#[test]
fn sphere_on_plane_matches_card_numbers() {
    // Card PH-25-002 section 10: F = 100 N, R = 10 mm, E = 200 GPa, ν = 0.3 on both bodies.
    let c = sphere_on_plane(Force::new(100.0), Length::new(10.0e-3), [STEEL, STEEL]).unwrap();
    assert!(rel_err(c.reduced_modulus.value(), 1.0989e11) < 1e-4);
    assert!(rel_err(c.contact_radius.value(), 0.18969e-3) < 1e-4);
    assert!(rel_err(c.max_pressure.value(), 1.3270e9) < 1e-4);
    assert!(rel_err(c.mean_pressure.value(), 0.88467e9) < 1e-4);
    assert!(rel_err(c.approach.value(), 3.598e-6) < 1e-4);
}

#[test]
fn point_contact_exponents_for_force_radius_and_modulus() {
    let base = sphere_on_plane(Force::new(100.0), Length::new(10.0e-3), [STEEL, STEEL]).unwrap();
    // Eight times the force: a doubles, p0 doubles, δ quadruples (a ∝ F^(1/3), δ ∝ F^(2/3)).
    let eight = sphere_on_plane(Force::new(800.0), Length::new(10.0e-3), [STEEL, STEEL]).unwrap();
    assert!(
        rel_err(
            eight.contact_radius.value() / base.contact_radius.value(),
            2.0
        ) < 1e-9
    );
    assert!(rel_err(eight.max_pressure.value() / base.max_pressure.value(), 2.0) < 1e-9);
    assert!(rel_err(eight.approach.value() / base.approach.value(), 4.0) < 1e-9);
    // Eight times the radius: a ∝ R^(1/3), so a(8R)/a(R) = 2.
    let big_r = sphere_on_plane(Force::new(100.0), Length::new(80.0e-3), [STEEL, STEEL]).unwrap();
    assert!(
        rel_err(
            big_r.contact_radius.value() / base.contact_radius.value(),
            2.0
        ) < 1e-9
    );
    // Modulus × 8 on both bodies: E* × 8, a ∝ E*^(−1/3) so a halves.
    let stiff = ElasticBody {
        youngs_modulus: Pressure::new(1600.0e9),
        poisson_ratio: 0.3,
    };
    let stiff_c = sphere_on_plane(Force::new(100.0), Length::new(10.0e-3), [stiff, stiff]).unwrap();
    assert!(
        rel_err(
            stiff_c.contact_radius.value() / base.contact_radius.value(),
            0.5
        ) < 1e-9
    );
}

#[test]
fn force_equilibrium_and_pressure_ratio() {
    let c = sphere_on_plane(Force::new(100.0), Length::new(10.0e-3), [STEEL, STEEL]).unwrap();
    let a = c.contact_radius.value();
    let p0 = c.max_pressure.value();
    // ∫ p dA = 2π ∫ p r dr; with r = a sin θ the integrand is smooth. Numerical check.
    let n = 20_000;
    let h = (PI / 2.0) / n as f64;
    let force: f64 = (0..n)
        .map(|i| {
            let theta = (i as f64 + 0.5) * h;
            let r = a * theta.sin();
            2.0 * PI * pressure_profile(p0, a, r) * r * a * theta.cos() * h
        })
        .sum();
    assert!(rel_err(force, 100.0) < 1e-6, "force = {force}");
    // Mean over the contact is 2/3 of the centre value.
    assert!(rel_err(c.mean_pressure.value(), 2.0 / 3.0 * p0) < 1e-12);
}

#[test]
fn approach_equals_boussinesq_sum_for_mismatched_bodies() {
    // Two different materials and two different radii: the total approach must equal the
    // sum of the centre displacements of the two half-spaces from the Boussinesq integral.
    let f = 250.0;
    let r1 = Length::new(12.0e-3);
    let r2 = Length::new(30.0e-3);
    let c = sphere_on_sphere(Force::new(f), r1, STEEL, r2, ALUMINIUM_LIKE).unwrap();
    let a = c.contact_radius.value();
    let p0 = c.max_pressure.value();

    // Hand-evaluated reduced radius: 1/R = 1/0.012 + 1/0.030 = 83.333 + 33.333 = 116.667.
    assert!(rel_err(c.reduced_radius.value(), 1.0 / (1.0 / 0.012 + 1.0 / 0.030)) < 1e-12);
    // Hand-evaluated reduced modulus.
    let inv_e = (1.0 - 0.09) / 200.0e9 + (1.0 - 0.33 * 0.33) / 70.0e9;
    assert!(rel_err(c.reduced_modulus.value(), 1.0 / inv_e) < 1e-12);

    // Boussinesq centre displacement of each half-space: u_i = (1−ν²)/(π E) · 2π ∫ p dr.
    let integral = integral_radial_pressure(p0, a, 20_000);
    let u_steel = (1.0 - 0.09) / (PI * 200.0e9) * 2.0 * PI * integral;
    let u_alu = (1.0 - 0.33 * 0.33) / (PI * 70.0e9) * 2.0 * PI * integral;
    let total = u_steel + u_alu;
    assert!(
        rel_err(total, c.approach.value()) < 1e-6,
        "total {total}, approach {}",
        c.approach.value()
    );
    // The approach is the same as a²/R with R from the separate radii.
    let r_eff = 1.0 / (1.0 / 0.012 + 1.0 / 0.030);
    assert!(rel_err(c.approach.value(), a * a / r_eff) < 1e-12);
}

#[test]
fn sphere_on_sphere_equal_radii_is_half_radius_on_plane() {
    let f = Force::new(40.0);
    let r = Length::new(5.0e-3);
    let pair = sphere_on_sphere(f, r, STEEL, r, STEEL).unwrap();
    let plane = sphere_on_plane(f, Length::new(2.5e-3), [STEEL, STEEL]).unwrap();
    assert!(rel_err(pair.contact_radius.value(), plane.contact_radius.value()) < 1e-12);
    assert!(rel_err(pair.max_pressure.value(), plane.max_pressure.value()) < 1e-12);
    assert!(rel_err(pair.reduced_radius.value(), 2.5e-3) < 1e-12);
}

#[test]
fn reduced_modulus_has_no_factor_two() {
    // Two identical bodies: 1/E* = 2(1 − ν²)/E, so E* = E / (2(1 − ν²)). A factor of two
    // error (using E′ = 2E*) would be visible here.
    let e = reduced_modulus([STEEL, STEEL]).unwrap().value();
    assert!(rel_err(e, 200.0e9 / (2.0 * (1.0 - 0.09))) < 1e-12);
}

#[test]
fn line_contact_matches_card_numbers_and_force_balance() {
    let w: LinearLoad = LinearLoad::new(10.0e3);
    let c = line_contact(w, Length::new(10.0e-3), [STEEL, STEEL]).unwrap();
    assert!(rel_err(c.half_width.value(), 34.039e-6) < 1e-4);
    assert!(rel_err(c.max_pressure.value(), 187.03e6) < 1e-4);
    // Load per length: ∫ p dx over [−b, b] with p = p₀ sqrt(1 − x²/b²) equals w′.
    let b = c.half_width.value();
    let p0 = c.max_pressure.value();
    let n = 20_000;
    let h = (PI / 2.0) / n as f64;
    let load: f64 = (0..n)
        .map(|i| {
            let theta = (i as f64 + 0.5) * h;
            let x = b * theta.sin();
            2.0 * pressure_profile(p0, b, x) * b * theta.cos() * h
        })
        .sum();
    assert!(rel_err(load, 10.0e3) < 1e-6);
}

#[test]
fn line_contact_exponents_and_mismatched_bodies() {
    let base = line_contact(
        LinearLoad::new(10.0e3),
        Length::new(10.0e-3),
        [STEEL, ALUMINIUM_LIKE],
    )
    .unwrap();
    // w′ × 4: half width doubles, p₀ doubles.
    let four = line_contact(
        LinearLoad::new(40.0e3),
        Length::new(10.0e-3),
        [STEEL, ALUMINIUM_LIKE],
    )
    .unwrap();
    assert!(rel_err(four.half_width.value() / base.half_width.value(), 2.0) < 1e-9);
    assert!(rel_err(four.max_pressure.value() / base.max_pressure.value(), 2.0) < 1e-9);
    // The mismatched pair gives a softer contact than steel on steel (E* is smaller).
    let steel_pair = line_contact(
        LinearLoad::new(10.0e3),
        Length::new(10.0e-3),
        [STEEL, STEEL],
    )
    .unwrap();
    assert!(base.half_width.value() > steel_pair.half_width.value());
}

#[test]
fn invalid_inputs_are_errors() {
    assert_eq!(
        sphere_on_plane(Force::new(-1.0), Length::new(1e-2), [STEEL, STEEL]),
        Err(HertzError::NonPositive("force"))
    );
    assert_eq!(
        reduced_radius(Length::new(0.0), Length::new(1e-2)),
        Err(HertzError::NonPositive("radius_1"))
    );
    let bad = ElasticBody {
        youngs_modulus: Pressure::new(1e9),
        poisson_ratio: 0.5,
    };
    assert_eq!(
        reduced_modulus([bad, STEEL]),
        Err(HertzError::PoissonOutOfRange)
    );
}
