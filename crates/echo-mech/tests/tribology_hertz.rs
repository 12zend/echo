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
    ElasticBody, HertzError, LinearLoad, elliptic_contact, line_contact, reduced_modulus,
    reduced_radius, sphere_on_plane, sphere_on_sphere,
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

/// Surface displacement (times E*) of the pressure `√(1 − x²/ax² − y²/ay²)` at `(x, y)` inside the
/// ellipse, by direct quadrature of the Boussinesq kernel `p/(π r)` in polar coordinates about the
/// point: the kernel's `1/r` cancels, and the substitution `r = c + h sin θ` removes the square
/// root at the edge.
fn boussinesq_displacement(ax: f64, ay: f64, x: f64, y: f64) -> f64 {
    let (n_phi, n_t) = (720, 200);
    let mut sum = 0.0;
    for i in 0..n_phi {
        let phi = (i as f64 + 0.5) / n_phi as f64 * 2.0 * PI;
        let (c, s) = (phi.cos(), phi.sin());
        // 1 − q = −α r² − 2 β r + γ along the ray.
        let alpha = c * c / (ax * ax) + s * s / (ay * ay);
        let beta = x * c / (ax * ax) + y * s / (ay * ay);
        let gamma = 1.0 - x * x / (ax * ax) - y * y / (ay * ay);
        let centre = -beta / alpha;
        let half = (centre * centre + gamma / alpha).sqrt();
        let start = (-centre / half).asin();
        let dt = (PI / 2.0 - start) / n_t as f64;
        // √(1 − q) dr = √α half² cos² t dt.
        let line: f64 = (0..n_t)
            .map(|j| (start + (j as f64 + 0.5) * dt).cos().powi(2) * dt)
            .sum();
        sum += alpha.sqrt() * half * half * line;
    }
    sum * 2.0 * PI / n_phi as f64 / PI
}

/// Elliptical contact of different materials: the displacement of the pressure must follow the
/// undeformed gap, `u = δ − x²/(2 R_x) − y²/(2 R_y)`, at points on and off the axes.
#[test]
fn elliptic_contact_pressure_flattens_the_gap() {
    let bodies = [STEEL, ALUMINIUM_LIKE];
    for (rx, ry) in [(0.012, 0.030), (0.050, 0.004), (0.010, 0.0101)] {
        let c = elliptic_contact(Force::new(75.0), Length::new(rx), Length::new(ry), bodies)
            .expect("contact");
        let (ax, ay) = (c.semi_axis_x.value(), c.semi_axis_y.value());
        assert_eq!(ax > ay, rx > ry, "the long axis follows the larger radius");
        let scale = c.max_pressure.value() / c.reduced_modulus.value();
        let delta = c.approach.value();
        for (fx, fy) in [(0.0, 0.0), (0.7, 0.0), (0.0, 0.6), (0.5, 0.55), (-0.3, 0.8)] {
            let (x, y) = (fx * ax, fy * ay);
            let u = scale * boussinesq_displacement(ax, ay, x, y);
            let gap = delta - x * x / (2.0 * rx) - y * y / (2.0 * ry);
            assert!(
                (u - gap).abs() < 2e-5 * delta,
                "R = ({rx}, {ry}) at ({fx}, {fy}): u {u} vs {gap}"
            );
        }
        let load = 2.0 / 3.0 * PI * ax * ay * c.max_pressure.value();
        assert!(rel_err(load, 75.0) < 1e-12);
    }
}

/// Limits: equal radii give the sphere on a plane, and a very long radius in one direction gives
/// the local line contact (same pressure for the same half-width).
#[test]
fn elliptic_contact_has_the_circular_and_line_limits() {
    let bodies = [STEEL, ALUMINIUM_LIKE];
    let r = Length::new(0.02);
    let c = elliptic_contact(Force::new(40.0), r, r, bodies).expect("contact");
    let sphere = sphere_on_plane(Force::new(40.0), r, bodies).expect("sphere");
    assert!(rel_err(c.semi_axis_x.value(), sphere.contact_radius.value()) < 1e-9);
    assert!(rel_err(c.semi_axis_y.value(), sphere.contact_radius.value()) < 1e-9);
    assert!(rel_err(c.approach.value(), sphere.approach.value()) < 1e-9);

    let mut last = f64::INFINITY;
    for ratio in [1e2, 1e4, 1e6] {
        let c = elliptic_contact(Force::new(40.0), r, Length::new(0.02 * ratio), bodies)
            .expect("contact");
        // Line contact: p0 = E* b / (2 R), with b the half-width across the line.
        let line = c.reduced_modulus.value() * c.semi_axis_x.value() / (2.0 * r.value());
        let error = rel_err(c.max_pressure.value(), line);
        assert!(error < last, "ratio {ratio}: {error}");
        last = error;
    }
    assert!(last < 1e-4, "line limit error {last}");
}
