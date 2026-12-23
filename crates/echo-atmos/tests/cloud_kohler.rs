//! Köhler curve checks for `echo_atmos::cloud`.
//!
//! - The Kelvin coefficient is compared with a hand evaluation of 2σM_w/(ρ_w R T).
//! - With κ = 0 the curve must reduce to the pure Kelvin law exp(A/r).
//! - The numerical critical point is compared with the closed form of the expansion
//!   ln S = A/r − B/r³ (B = κ r_d³), and checked against a dense grid maximum.
//! - The closed form is recovered as the Kelvin coefficient shrinks (convergence).
//!
//! Terms: PH-09-014

use echo_atmos::cloud::{CloudConstants, CloudError, KohlerCurve};
use echo_core::units::{Dimensionless, Length, Temperature};

fn curve(constants: &CloudConstants, rd_m: f64, kappa: f64) -> KohlerCurve {
    KohlerCurve::new(
        constants,
        Temperature::new(273.15),
        Length::new(rd_m),
        Dimensionless::new(kappa),
    )
    .expect("valid Köhler inputs")
}

#[test]
fn kelvin_coefficient_matches_hand_evaluation() {
    // A = 2 * 0.0756 * 0.01801528 / (1000 * 8.314462618 * 273.15) = 1.19936e-9 m.
    let c = CloudConstants::reference();
    let k = curve(&c, 5e-8, 0.6).kelvin_length().value();
    assert!((k - 1.19936e-9).abs() / 1.19936e-9 < 1e-4, "A = {k}");
}

#[test]
fn kappa_zero_reduces_to_pure_kelvin_law() {
    let c = CloudConstants::reference();
    let k = curve(&c, 5e-8, 0.0);
    let a = k.kelvin_length().value();
    for r in [3e-7, 1e-6, 5e-6, 1e-5] {
        let s = k.saturation_ratio(Length::new(r)).value();
        let expected = (a / r).exp();
        assert!(
            (s - expected).abs() / expected < 1e-12,
            "r = {r}: S = {s}, exp(A/r) = {expected}"
        );
    }
    assert_eq!(k.critical_point(), Err(CloudError::NoCriticalPoint));
    assert_eq!(
        k.closed_form_critical_point(),
        Err(CloudError::NoCriticalPoint)
    );
}

#[test]
fn large_radius_limit_is_kelvin_to_first_order() {
    // For r ≫ r_d, S ≈ 1 + A/r − κ r_d³/r³ (first order in A/r). Checked at r = 1 mm,
    // where A/r ≈ 1.2e-6 and the solute term is negligible.
    let c = CloudConstants::reference();
    let k = curve(&c, 5e-8, 0.6);
    let r = 1e-3;
    let s = k.saturation_ratio(Length::new(r)).value();
    let a = k.kelvin_length().value();
    assert!(((s - 1.0) - a / r).abs() < 1e-9, "S − 1 = {}", s - 1.0);
}

#[test]
fn numerical_critical_point_is_a_grid_maximum() {
    let c = CloudConstants::reference();
    let k = curve(&c, 5e-8, 0.61);
    let cp = k.critical_point().expect("κ > 0 has a maximum");
    let rc = cp.radius.value();
    let sc = cp.saturation_ratio.value();
    // Dense log grid from 0.5 r_c to 2 r_c: no point may exceed S_c.
    let mut max_grid = 0.0_f64;
    for i in 0..=20_000 {
        let x = (rc * 0.5).ln() + (i as f64) * (4.0_f64.ln() / 20_000.0);
        max_grid = max_grid.max(k.saturation_ratio(Length::new(x.exp())).value());
    }
    assert!(
        max_grid <= sc * (1.0 + 1e-12),
        "grid max {max_grid} exceeds S_c {sc}"
    );
    assert!(
        (max_grid - sc).abs() / sc < 1e-8,
        "grid max {max_grid} vs S_c {sc}"
    );
}

#[test]
fn critical_point_agrees_with_closed_form_as_kelvin_term_shrinks() {
    // The closed form is the large-r expansion. Its error must shrink as A shrinks,
    // which is checked by scaling the surface tension down (A → A·s).
    let mut errors = Vec::new();
    for scale in [1.0_f64, 0.1, 0.01] {
        let mut c = CloudConstants::reference();
        c.surface_tension = echo_atmos::cloud::constants::SurfaceTension::new(0.0756 * scale);
        let k = curve(&c, 5e-8, 0.61);
        let num = k.critical_point().expect("maximum");
        let cf = k.closed_form_critical_point().expect("closed form");
        let rel_r = (num.radius.value() - cf.radius.value()).abs() / cf.radius.value();
        let sc_num = num.saturation_ratio.value() - 1.0;
        let sc_cf = cf.saturation_ratio.value() - 1.0;
        let rel_s = (sc_num - sc_cf).abs() / sc_cf;
        errors.push((scale, rel_r, rel_s));
    }
    for w in errors.windows(2) {
        assert!(w[1].1 < w[0].1, "radius error must shrink: {errors:?}");
        assert!(
            w[1].2 < w[0].2,
            "supersaturation error must shrink: {errors:?}"
        );
    }
    // At the smallest A the expansion is good to a few per cent or better.
    let last = errors.last().expect("three cases");
    assert!(last.1 < 0.02 && last.2 < 0.05, "small-A errors: {last:?}");
}

#[test]
fn critical_supersaturation_is_below_the_card_scale() {
    // A 25 nm dry radius (50 nm diameter) with κ = 0.61 at 0 °C activates near 0.5 %
    // supersaturation by the closed form √(4A³/(27 κ r_d³)) (a hand estimate).
    // The card PH-09-014 gives an activation diameter of 0.05 to 0.2 µm.
    let c = CloudConstants::reference();
    let k = curve(&c, 2.5e-8, 0.61);
    let cp = k.critical_point().expect("maximum");
    let s_pct = (cp.saturation_ratio.value() - 1.0) * 100.0;
    assert!(s_pct > 0.05 && s_pct < 1.0, "S_c − 1 = {s_pct} %");
}

#[test]
fn invalid_inputs_are_errors() {
    let c = CloudConstants::reference();
    let bad_rd = KohlerCurve::new(
        &c,
        Temperature::new(273.15),
        Length::new(0.0),
        Dimensionless::new(0.6),
    );
    assert!(matches!(bad_rd, Err(CloudError::NonPositive { .. })));
    let bad_kappa = KohlerCurve::new(
        &c,
        Temperature::new(273.15),
        Length::new(5e-8),
        Dimensionless::new(-0.1),
    );
    assert!(matches!(bad_kappa, Err(CloudError::OutOfRange { .. })));
}
