//! Plastic crease and springback tests (PH-04-064).
//!
//! Terms: PH-04-064

use echo_continuum::cloth::{
    PlasticHinge, elastic_springback_curvature, full_plastic_moment, moment_curvature,
    residual_crease_angle, residual_curvature, yield_moment,
};
use echo_core::units::{Dimensionless, Energy, InverseLength, Length, Pressure};

const E: f64 = 2.0e11; // steel-like modulus, test input
const SY: f64 = 3.0e8;
const T: f64 = 2.0e-3;

fn independent_section_moment(kappa: f64) -> f64 {
    // Numerically integrate the stress distribution over the thickness for a
    // rectangular linear-elastic / perfectly plastic cross-section.
    let n = 20000usize;
    let half = 0.5 * T;
    let dy = T / n as f64;
    let mut moment = 0.0;
    for i in 0..n {
        let y = -half + (i as f64 + 0.5) * dy;
        let strain = kappa * y;
        let stress = (E * strain).clamp(-SY, SY);
        moment += stress * y * dy;
    }
    moment.abs() * kappa.signum()
}

#[test]
fn plastic_moment_and_yield_moment_match_card_formulas() {
    let mp = full_plastic_moment(Pressure::new(SY), Length::new(T)).value();
    let my = yield_moment(Pressure::new(SY), Length::new(T)).value();
    let expected_mp = SY * T * T / 4.0;
    let expected_my = SY * T * T / 6.0;
    assert!((mp - expected_mp).abs() / expected_mp < 1.0e-14);
    assert!((my - expected_my).abs() / expected_my < 1.0e-14);
    assert!(((mp / my) - 1.5).abs() < 1.0e-14);
    let k_spring =
        elastic_springback_curvature(Pressure::new(SY), Pressure::new(E), Length::new(T)).value();
    let expected_spring = 3.0 * SY / (E * T);
    assert!((k_spring - expected_spring).abs() / expected_spring < 1.0e-14);
}

#[test]
fn moment_curvature_matches_numerical_section_integration() {
    let d = E * T * T * T / 12.0;
    let ky = 2.0 * SY / (E * T);
    // Elastic branch.
    let m_el = moment_curvature(
        InverseLength::new(0.5 * ky),
        Pressure::new(E),
        Pressure::new(SY),
        Length::new(T),
    )
    .value();
    assert!((m_el - d * 0.5 * ky).abs() / (d * 0.5 * ky) < 1.0e-12);
    // Non-linear branch and saturation.
    for &factor in &[1.0_f64, 1.5, 3.0, 10.0, 100.0] {
        let kappa = factor * ky;
        let m = moment_curvature(
            InverseLength::new(kappa),
            Pressure::new(E),
            Pressure::new(SY),
            Length::new(T),
        )
        .value();
        let m_num = independent_section_moment(kappa);
        let rel = (m - m_num).abs() / m_num.abs();
        println!("plastic section factor={factor} moment rel={rel:e}");
        assert!(
            rel < 2.0e-4,
            "kappa={kappa}: section moment {m:e} vs numerical {m_num:e} (rel {rel:e})"
        );
        // Odd symmetry.
        let m_neg = moment_curvature(
            InverseLength::new(-kappa),
            Pressure::new(E),
            Pressure::new(SY),
            Length::new(T),
        )
        .value();
        assert!((m + m_neg).abs() <= m.abs() * 1.0e-12);
    }
    let mp = SY * T * T / 4.0;
    let m_large = moment_curvature(
        InverseLength::new(1.0e6 * ky),
        Pressure::new(E),
        Pressure::new(SY),
        Length::new(T),
    )
    .value();
    assert!((mp - m_large).abs() / mp < 1.0e-4);
}

#[test]
fn residual_curvature_and_crease_angle_are_zero_elastic_and_grow_inelastic() {
    let ky = 2.0 * SY / (E * T);
    let k_el = residual_curvature(
        InverseLength::new(0.8 * ky),
        Pressure::new(E),
        Pressure::new(SY),
        Length::new(T),
    )
    .value();
    assert!(
        k_el.abs() < 1.0e-15,
        "elastic bend left residual curvature {k_el:e}"
    );
    let hinge_length = 4.0 * T; // explicit T1(c) scale assumption
    let angle_elastic = residual_crease_angle(
        Dimensionless::new(0.01),
        Length::new(hinge_length),
        Pressure::new(E),
        Pressure::new(SY),
        Length::new(T),
    )
    .expect("angle");
    assert!(angle_elastic.value().abs() < 1.0e-12);
    // Large applied curvature approaches kappa - k_springback.
    let k_large = 500.0 * ky;
    let k_res = residual_curvature(
        InverseLength::new(k_large),
        Pressure::new(E),
        Pressure::new(SY),
        Length::new(T),
    )
    .value();
    let k_spring = 3.0 * SY / (E * T);
    let expected = k_large - k_spring;
    let rel = (k_res - expected).abs() / expected.abs();
    println!("plastic large bend residual curvature rel={rel:e}");
    assert!(
        rel < 2.0e-3,
        "large-bend residual curvature {k_res:e} vs {expected:e} (rel {rel:e})"
    );
    // Residual crease angle equals curvature times hinge length and is
    // monotonic in the applied fold angle beyond yield.
    let applied_angle = 2.0_f64;
    let angle = residual_crease_angle(
        Dimensionless::new(applied_angle),
        Length::new(hinge_length),
        Pressure::new(E),
        Pressure::new(SY),
        Length::new(T),
    )
    .expect("angle")
    .value();
    let kappa_app = applied_angle / hinge_length;
    let kappa_res = residual_curvature(
        InverseLength::new(kappa_app),
        Pressure::new(E),
        Pressure::new(SY),
        Length::new(T),
    )
    .value();
    assert!((angle - kappa_res * hinge_length).abs() < 1.0e-14);
    let mut previous = -1.0;
    for &angle_app in &[0.2_f64, 0.5, 1.0, 2.0, 4.0] {
        let r = residual_crease_angle(
            Dimensionless::new(angle_app),
            Length::new(hinge_length),
            Pressure::new(E),
            Pressure::new(SY),
            Length::new(T),
        )
        .expect("angle")
        .value();
        assert!(r > previous);
        previous = r;
    }
}

#[test]
fn ideal_plastic_hinge_returns_plastic_curvature_and_zero_moment() {
    let d_strip = E * T * T * T / 12.0;
    let mp = full_plastic_moment(Pressure::new(SY), Length::new(T));
    let spring =
        elastic_springback_curvature(Pressure::new(SY), Pressure::new(E), Length::new(T)).value();
    let mut hinge = PlasticHinge::new();
    // Elastic loading below M_p.
    let k_el = 0.5 * mp.value() / d_strip;
    let m_el = hinge
        .apply_curvature(InverseLength::new(k_el), Energy::new(d_strip), mp)
        .expect("hinge");
    assert!((m_el.value() - 0.5 * mp.value()).abs() / mp.value() < 1.0e-13);
    assert!(hinge.plastic_curvature().value().abs() < 1.0e-15);
    // Loading well beyond full plasticity.
    let k_app = 30.0 * spring;
    let m = hinge
        .apply_curvature(InverseLength::new(k_app), Energy::new(d_strip), mp)
        .expect("hinge");
    assert!((m.value() - mp.value()).abs() / mp.value() < 1.0e-13);
    let expected_plastic = k_app - mp.value() / d_strip;
    assert!(
        (hinge.plastic_curvature().value() - expected_plastic).abs() / expected_plastic < 1.0e-12
    );
    let residual = hinge.plastic_curvature().value();
    // Returning to zero moment leaves this curvature.
    let m_zero = hinge
        .apply_curvature(InverseLength::new(residual), Energy::new(d_strip), mp)
        .expect("unload");
    assert!(m_zero.value().abs() < 1.0e-12);
    let hinge_length = 5.0 * T;
    let residual_angle = hinge.residual_angle(Length::new(hinge_length)).value();
    assert!((residual_angle - residual * hinge_length).abs() < 1.0e-14);
}
