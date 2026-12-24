//! Tests for rolling contact fatigue and Hertz/subsurface stress.
//! Terms: PH-25-008

use std::f64::consts::PI;

use echo_core::units::{Dimensionless, Force, Length, Pressure};
use echo_mech::tribology::hertz::{ElasticBody, LinearLoad};
use echo_mech::wear::fatigue::{
    l10_life, line_contact_result, miner_damage, point_contact_sphere_on_sphere,
    subsurface_max_shear,
};

fn rel(actual: f64, expected: f64, tol: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err <= tol,
        "{label}: {actual:e} vs {expected:e} (rel {err:e})"
    );
}

fn steel() -> [ElasticBody; 2] {
    let body = ElasticBody {
        youngs_modulus: Pressure::new(210.0e9),
        poisson_ratio: 0.3,
    };
    [body, body]
}

#[test]
fn point_contact_card_example_force_balance_and_shear() {
    let c = point_contact_sphere_on_sphere(
        Force::new(1000.0),
        Length::new(0.01),
        steel()[0],
        Length::new(0.01),
        steel()[1],
    )
    .unwrap();
    let e_star = 210.0e9 / (2.0 * (1.0 - 0.09));
    let r_star = 0.005;
    let a = (3.0_f64 * 1000.0 * r_star / (4.0 * e_star)).cbrt();
    let p0 = 3.0 * 1000.0 / (2.0 * PI * a * a);
    rel(c.reduced_modulus.value(), e_star, 1e-12, "E*");
    rel(c.reduced_radius.value(), r_star, 1e-12, "R*");
    rel(c.contact_radius.value(), a, 1e-12, "a");
    rel(c.max_pressure.value(), p0, 1e-12, "p0");
    rel(c.approach.value(), a * a / r_star, 1e-12, "approach");
    rel(c.max_pressure.value(), 4.69e9, 5e-3, "card p0 4.69 GPa");
    // Independent force balance: substitute r = a sin(theta) so the integrand is
    // smooth: F = 2 pi p0 a^2 integral_0^(pi/2) sin(theta) cos^2(theta) dtheta.
    let n = 4000usize;
    let dtheta = 0.5 * PI / n as f64;
    let mut integral = 0.0;
    for i in 0..=n {
        let th = i as f64 * dtheta;
        let f = th.sin() * th.cos().powi(2);
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        integral += w * f;
    }
    integral *= dtheta / 3.0;
    let force = 2.0 * PI * c.max_pressure.value() * a * a * integral;
    rel(force, 1000.0, 1e-9, "Hertz force balance");
    let shear =
        subsurface_max_shear(c.max_pressure, c.contact_radius, Dimensionless::new(0.3)).unwrap();
    rel(
        shear.tau.value() / c.max_pressure.value(),
        0.31,
        2e-2,
        "tau_max / p0",
    );
    rel(
        shear.depth.value() / c.contact_radius.value(),
        0.48,
        2e-2,
        "depth / a",
    );
    rel(shear.tau.value(), 1.45e9, 3e-2, "card tau_max 1.45 GPa");
}

#[test]
fn line_contact_force_balance_and_l10_life() {
    let load_per_length = LinearLoad::new(2.0e5); // N/m
    let radius = Length::new(0.01);
    let c = line_contact_result(load_per_length, radius, steel()).unwrap();
    let e_star = 210.0e9 / (2.0 * 0.91);
    let b = (4.0 * 2.0e5 * 0.01 / (PI * e_star)).sqrt();
    let p0 = 2.0 * 2.0e5 / (PI * b);
    rel(c.half_width.value(), b, 1e-12, "line half-width");
    rel(c.max_pressure.value(), p0, 1e-12, "line p0");
    // integral of p(x) = p0 sqrt(1 - (x/b)^2); substitute x = b sin(theta):
    // w' = p0 b integral_{-pi/2}^{pi/2} cos^2(theta) dtheta.
    let n = 4000usize;
    let dtheta = PI / n as f64;
    let mut integral = 0.0;
    for i in 0..=n {
        let th = -0.5 * PI + i as f64 * dtheta;
        let f = th.cos().powi(2);
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        integral += w * f;
    }
    integral *= dtheta / 3.0;
    let w_prime = p0 * b * integral;
    rel(w_prime, 2.0e5, 1e-9, "line force balance");
    let life = l10_life(
        Force::new(5000.0),
        Force::new(1000.0),
        Dimensionless::new(3.0),
    )
    .unwrap()
    .value();
    rel(life, 125.0, 1e-12, "L10 ball");
    let life_roller = l10_life(
        Force::new(5000.0),
        Force::new(1000.0),
        Dimensionless::new(10.0 / 3.0),
    )
    .unwrap()
    .value();
    rel(life_roller, 5.0_f64.powf(10.0 / 3.0), 1e-12, "L10 roller");
    let d = miner_damage(Dimensionless::new(life), Dimensionless::new(life))
        .unwrap()
        .value();
    rel(d, 1.0, 1e-12, "Miner damage at life");
    let half = miner_damage(Dimensionless::new(0.5 * life), Dimensionless::new(life))
        .unwrap()
        .value();
    rel(half, 0.5, 1e-12, "Miner damage at half life");
    assert!(l10_life(Force::new(0.0), Force::new(1.0), Dimensionless::new(3.0)).is_err());
}
