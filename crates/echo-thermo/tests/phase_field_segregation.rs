//! Solute partitioning tests (lever rule and Scheil model).
//!
//! The references are the solute mass balances, which are independent of the closed forms:
//! `C₀ = (1 − f) C_l + f C_s` with `C_s = k C_l` (lever rule), and
//! `C₀ = (1 − f) C_l(f) + ∫₀^f C_s(f′) df′` (Scheil).

use echo_core::units::Dimensionless;
use echo_thermo::phase_field::segregation::{
    lever_rule_solid, scheil_solid, scheil_solid_numerical,
};

#[test]
fn lever_rule_satisfies_the_solute_balance() {
    let (k, c0) = (0.35, 0.02);
    for f in [0.0_f64, 0.1, 0.5, 0.9, 1.0] {
        let cs = lever_rule_solid(
            Dimensionless::new(k),
            Dimensionless::new(c0),
            Dimensionless::new(f),
        )
        .unwrap()
        .value();
        let cl = cs / k;
        let total = (1.0 - f) * cl + f * cs;
        assert!(
            (total - c0).abs() < 1.0e-14,
            "f = {f}: balance {total} vs {c0}"
        );
    }
    // At f = 1 the whole melt has solidified and the solid carries C₀.
    let cs1 = lever_rule_solid(
        Dimensionless::new(k),
        Dimensionless::new(c0),
        Dimensionless::new(1.0),
    )
    .unwrap()
    .value();
    assert!((cs1 - c0).abs() < 1.0e-14);
}

/// Simpson integral of `g` over `[0, b]` with `n` (even) intervals.
fn simpson(g: impl Fn(f64) -> f64, b: f64, n: usize) -> f64 {
    let h = b / n as f64;
    let mut s = g(0.0) + g(b);
    for i in 1..n {
        let x = i as f64 * h;
        s += if i % 2 == 1 { 4.0 * g(x) } else { 2.0 * g(x) };
    }
    s * h / 3.0
}

#[test]
fn scheil_closed_form_conserves_solute() {
    let (k, c0) = (0.2, 0.03);
    for fs in [0.1_f64, 0.5, 0.8, 0.95] {
        let cs = |f: f64| {
            scheil_solid(
                Dimensionless::new(k),
                Dimensionless::new(c0),
                Dimensionless::new(f),
            )
            .unwrap()
            .value()
        };
        let solid_solute = simpson(cs, fs, 4000);
        let cl = cs(fs) / k;
        let total = (1.0 - fs) * cl + solid_solute;
        let rel = (total - c0).abs() / c0;
        assert!(rel < 1.0e-6, "f = {fs}: solute balance rel {rel}");
    }
}

#[test]
fn scheil_numerical_matches_closed_form_at_fourth_order() {
    let (k, c0, fs) = (0.35, 0.02, 0.9);
    let exact = scheil_solid(
        Dimensionless::new(k),
        Dimensionless::new(c0),
        Dimensionless::new(fs),
    )
    .unwrap()
    .value();
    let mut errors = Vec::new();
    for steps in [25_usize, 50, 100] {
        let num = scheil_solid_numerical(
            Dimensionless::new(k),
            Dimensionless::new(c0),
            Dimensionless::new(fs),
            steps,
        )
        .unwrap()
        .value();
        errors.push((num - exact).abs() / exact);
    }
    // Fourth-order RK: halving the step divides the error by about 16.
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!(ratio > 10.0 && ratio < 22.0, "ratio {ratio}: {errors:?}");
    }
    assert!(errors[2] < 1.0e-7, "finest error {}", errors[2]);
}

#[test]
fn no_partitioning_and_monotonic_rise_for_low_partition_coefficient() {
    // k = 1: no segregation at all, C_s = C₀ for every f.
    for f in [0.2_f64, 0.7] {
        let cs = scheil_solid(
            Dimensionless::new(1.0),
            Dimensionless::new(0.05),
            Dimensionless::new(f),
        )
        .unwrap()
        .value();
        assert!((cs - 0.05).abs() < 1e-15);
    }
    // k < 1: the solid becomes richer in solute as solidification proceeds.
    let mut last = 0.0;
    for f in [0.1_f64, 0.3, 0.6, 0.9] {
        let cs = scheil_solid(
            Dimensionless::new(0.3),
            Dimensionless::new(0.05),
            Dimensionless::new(f),
        )
        .unwrap()
        .value();
        assert!(cs > last, "C_s must rise with f");
        last = cs;
    }
}

#[test]
fn invalid_inputs_are_errors() {
    use echo_thermo::phase_field::segregation::SegregationError;
    assert_eq!(
        scheil_solid(
            Dimensionless::new(0.0),
            Dimensionless::new(0.1),
            Dimensionless::new(0.5)
        ),
        Err(SegregationError::NonPositivePartition)
    );
    assert_eq!(
        scheil_solid(
            Dimensionless::new(0.5),
            Dimensionless::new(0.1),
            Dimensionless::new(1.0)
        ),
        Err(SegregationError::SolidFractionOutOfRange)
    );
}
