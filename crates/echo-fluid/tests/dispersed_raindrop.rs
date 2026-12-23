//! T-0216: raindrop terminal speed, oblateness and breakup threshold.
//! Terms: PH-05-086

use echo_core::units::{Acceleration, Density, Dimensionless, Length, Velocity};
use echo_fluid::dispersed::raindrop::{
    RaindropEnvironment, drizzle_terminal_velocity, raindrop_axis_ratio, raindrop_breaks_up,
    raindrop_terminal_velocity,
};
use echo_fluid::dispersed::{DynamicViscosity, SurfaceTension, bond_number, weber_number};

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1.0e-300);
    assert!(
        err <= rel,
        "{label}: actual={actual:e} expected={expected:e} rel_err={err:e} tol={rel:e}"
    );
}

/// Gunn & Kinzer (1949) terminal speeds at sea level, as reproduced in secondary tables
/// (the original table was not opened on this branch; values are cross-checked across two
/// independent secondary reproductions). `(diameter mm, speed m/s)`.
const GUNN_KINZER: &[(f64, f64)] = &[
    (0.5, 2.06),
    (0.6, 2.47),
    (0.8, 3.27),
    (1.0, 4.03),
    (1.2, 4.64),
    (1.4, 5.17),
    (1.6, 5.65),
    (1.8, 6.09),
    (2.0, 6.49),
    (2.2, 6.90),
    (2.4, 7.27),
    (2.6, 7.57),
    (2.8, 7.82),
    (3.0, 8.06),
    (3.2, 8.26),
    (3.4, 8.44),
    (3.6, 8.60),
    (3.8, 8.72),
    (4.0, 8.83),
    (4.2, 8.92),
    (4.4, 8.98),
    (4.6, 9.03),
    (4.8, 9.07),
    (5.0, 9.09),
    (5.2, 9.12),
    (5.4, 9.14),
    (5.6, 9.16),
    (5.8, 9.17),
];

const GUNN_KINZER_DRIZZLE: &[(f64, f64)] = &[
    (0.1, 0.27),
    (0.2, 0.72),
    (0.3, 1.17),
    (0.4, 1.62),
    (0.5, 2.06),
];

#[test]
fn raindrop_terminal_velocity_matches_gunn_kinzer_table() {
    assert!(GUNN_KINZER.len() >= 5);
    let mut worst_rel = 0.0_f64;
    let mut worst_d = 0.0_f64;
    let mut previous = 0.0_f64;
    for &(d_mm, measured) in GUNN_KINZER {
        let v = raindrop_terminal_velocity(Length::new(d_mm * 1.0e-3))
            .expect("fit inside 0.5-5.8 mm")
            .value();
        let rel = (v - measured).abs() / measured;
        if rel > worst_rel {
            worst_rel = rel;
            worst_d = d_mm;
        }
        assert!(
            rel <= 0.025,
            "D={d_mm} mm: fit {v:.4} m/s vs table {measured} m/s, rel {rel:.4}"
        );
        assert!(
            v > previous,
            "terminal speed must increase with diameter at D={d_mm}"
        );
        previous = v;
    }
    eprintln!(
        "Gunn-Kinzer table: {} points, worst relative error {:.3}% at D={} mm",
        GUNN_KINZER.len(),
        worst_rel * 100.0,
        worst_d
    );

    // Card examples: about 6.5 m/s at 2 mm and about 9 m/s at 5 mm.
    let v2 = raindrop_terminal_velocity(Length::new(2.0e-3))
        .expect("2 mm")
        .value();
    let v5 = raindrop_terminal_velocity(Length::new(5.0e-3))
        .expect("5 mm")
        .value();
    assert_rel(v2, 6.5, 2.0e-2, "2 mm drop near 6.5 m/s");
    assert_rel(v5, 9.1, 2.0e-2, "5 mm drop near 9 m/s");
    assert_rel(v2, 6.49, 2.5e-2, "2 mm Gunn-Kinzer");
    assert_rel(v5, 9.09, 2.5e-2, "5 mm Gunn-Kinzer");

    // Outside the fit range the function rejects the diameter.
    assert!(raindrop_terminal_velocity(Length::new(0.4e-3)).is_err());
    assert!(raindrop_terminal_velocity(Length::new(6.0e-3)).is_err());
    assert!(raindrop_terminal_velocity(Length::new(0.0)).is_err());
}

#[test]
fn drizzle_terminal_velocity_matches_small_table_points() {
    let env = RaindropEnvironment {
        air_density: Density::new(1.2),
        air_dynamic_viscosity: DynamicViscosity::new(1.8e-5),
        water_density: Density::new(998.0),
        gravity: Acceleration::new(9.81),
    };
    assert!(GUNN_KINZER_DRIZZLE.len() >= 5);
    let mut worst_drizzle = 0.0_f64;
    for &(d_mm, measured) in GUNN_KINZER_DRIZZLE {
        let v = drizzle_terminal_velocity(Length::new(d_mm * 1.0e-3), &env)
            .expect("drizzle inside 0-0.5 mm")
            .value();
        let rel = (v - measured).abs() / measured;
        if rel > worst_drizzle {
            worst_drizzle = rel;
        }
        assert!(
            rel <= 0.10,
            "drizzle D={d_mm} mm: {v:.4} m/s vs table {measured} m/s, rel {rel:.4}"
        );
    }
    eprintln!(
        "Gunn-Kinzer drizzle: {} points, worst relative error {:.3}%",
        GUNN_KINZER_DRIZZLE.len(),
        100.0 * worst_drizzle
    );

    // Tiny drops approach Stokes scaling v ~ D^2 (Re ~ 1e-7 or less).
    let v_small = drizzle_terminal_velocity(Length::new(0.5e-6), &env)
        .expect("0.5 um")
        .value();
    let v_double = drizzle_terminal_velocity(Length::new(1.0e-6), &env)
        .expect("1 um")
        .value();
    assert_rel(v_double / v_small, 4.0, 1.0e-4, "Stokes D^2 scaling");

    assert!(drizzle_terminal_velocity(Length::new(0.6e-3), &env).is_err());
    assert!(drizzle_terminal_velocity(Length::new(0.0), &env).is_err());
}

#[test]
fn raindrop_axis_ratio_matches_relation_and_limits() {
    // b/a = 1.03 - 0.062 D (D in mm), capped at 1 for small drops.
    for (d_mm, expected) in [
        (1.0, 0.968),
        (2.0, 0.906),
        (3.0, 0.844),
        (4.0, 0.782),
        (5.0, 0.72),
        (6.0, 0.658),
    ] {
        let ratio = raindrop_axis_ratio(Length::new(d_mm * 1.0e-3)).expect("axis ratio");
        assert_rel(
            ratio.value(),
            expected,
            1.0e-12,
            &format!("axis ratio D={d_mm}"),
        );
    }
    // Small drops are spherical: ratio -> 1 (clamped).
    let tiny = raindrop_axis_ratio(Length::new(1.0e-5)).expect("tiny drop");
    assert_rel(tiny.value(), 1.0, 1.0e-15, "tiny drop spherical");
    let half_mm = raindrop_axis_ratio(Length::new(0.5e-3)).expect("0.5 mm");
    assert_rel(half_mm.value(), 0.999, 1.0e-12, "0.5 mm axis ratio");

    // Monotone flattening with size.
    let mut previous = 1.0_f64;
    for d_mm in [0.1, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
        let ratio = raindrop_axis_ratio(Length::new(d_mm * 1.0e-3)).expect("ratio");
        assert!(
            ratio.value() <= previous + 1.0e-15,
            "ratio must not increase at D={d_mm}"
        );
        assert!(ratio.value() > 0.0 && ratio.value() <= 1.0);
        previous = ratio.value();
    }

    assert!(raindrop_axis_ratio(Length::new(0.0)).is_err());
    assert!(raindrop_axis_ratio(Length::new(7.0e-3)).is_err());
}

#[test]
fn raindrop_dimensionless_numbers_and_breakup_threshold() {
    let g = Acceleration::new(9.81);
    let sigma = SurfaceTension::new(0.072);
    let bo = bond_number(Density::new(998.8), g, Length::new(2.0e-3), sigma).expect("Bo");
    assert_rel(bo.value(), 0.544, 2.0e-3, "card Bo 0.544");

    let we = weber_number(
        Density::new(1.2),
        Velocity::new(6.5),
        Length::new(2.0e-3),
        sigma,
    )
    .expect("We");
    assert_rel(we.value(), 1.41, 2.0e-3, "card We 1.41");
    assert_rel(
        we.value(),
        1.2 * 6.5_f64.powi(2) * 2.0e-3 / 0.072,
        1.0e-12,
        "We formula",
    );

    // Breakup threshold: We = 12 is provisional (caller supplies We_c).
    let we_c = Dimensionless::new(12.0);
    assert!(!raindrop_breaks_up(we, we_c).expect("2 mm drop"));
    assert!(!raindrop_breaks_up(Dimensionless::new(12.0), we_c).expect("at threshold"));
    assert!(raindrop_breaks_up(Dimensionless::new(12.01), we_c).expect("above threshold"));
    // A fast, large drop above the provisional critical Weber number breaks up.
    let we_big = weber_number(
        Density::new(1.2),
        Velocity::new(12.0),
        Length::new(6.0e-3),
        sigma,
    )
    .expect("big drop We");
    assert!(we_big.value() > 12.0);
    assert!(raindrop_breaks_up(we_big, we_c).expect("6 mm drop"));

    assert!(raindrop_breaks_up(Dimensionless::new(-1.0), we_c).is_err());
    assert!(raindrop_breaks_up(we, Dimensionless::new(0.0)).is_err());
}
