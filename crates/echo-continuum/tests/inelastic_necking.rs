//! くびれの試験：コンシデールの条件と引張の最大荷重。
//!
//! 期待値は解析解（べき乗則 σ = K ε^n で ε_c = n、F_max = A_0 K n^n e^{−n}、
//! 工学ひずみ e^n − 1）と、別の方法（真応力の密な格子での荷重の最大値）による。
//! 材料値はすべて「試験用（現実値ではない）」。
//!
//! Terms: PH-04-030 PH-04-002

use echo_continuum::inelastic::necking::{PowerLawHardening, considere_strain_by_bisection};
use echo_core::units::{Area, Dimensionless, Pressure};

// 試験用の値（現実値ではない）。
const K: f64 = 500.0e6; // Pa
const A0: f64 = 1.0e-4; // m²

fn law(n: f64) -> PowerLawHardening {
    PowerLawHardening::new(Pressure::new(K), Dimensionless::new(n)).expect("valid")
}

/// Considère's condition for a power law is solved by bisection and gives ε_c = n.
#[test]
fn considere_condition_gives_necking_at_exponent() {
    for &n in &[0.1, 0.2, 0.35, 0.5] {
        let h = law(n);
        let root = considere_strain_by_bisection(
            |e| h.true_stress(e),
            |e| h.hardening_slope(e),
            (Dimensionless::new(1e-6), Dimensionless::new(2.0)),
        )
        .expect("root");
        assert!(
            (root.value() - n).abs() < 1e-10,
            "n = {n}: root {} vs {n}",
            root.value()
        );
        assert_eq!(h.necking_strain().value(), n);
    }
}

/// The load F(ε) = σ(ε) A_0 e^{−ε} reaches its maximum at ε = n. A dense grid over the
/// true strain (a method independent of Considère's condition) confirms the location and value.
#[test]
fn maximum_load_on_dense_grid_matches_analytic() {
    for &n in &[0.2, 0.35] {
        let h = law(n);
        let area = Area::new(A0);
        let m = 200_000usize;
        let mut best = (0.0_f64, f64::NEG_INFINITY);
        for k in 1..=m {
            let e = 2.0 * k as f64 / m as f64;
            let f = h.load_at(area, Dimensionless::new(e)).value();
            if f > best.1 {
                best = (e, f);
            }
        }
        let grid = 2.0 / m as f64;
        assert!(
            (best.0 - n).abs() <= 1.5 * grid,
            "n = {n}: argmax {} vs {n}",
            best.0
        );
        let f_analytic = h.maximum_load(area).value();
        assert!(
            (best.1 - f_analytic).abs() / f_analytic < 1e-9,
            "F_max grid {} vs analytic {f_analytic}",
            best.1
        );
    }
}

/// At necking the engineering strain is e^n − 1. The load is scanned over the engineering
/// strain e (true strain ε = ln(1 + e), area A = A_0 / (1 + e)), independently of ε.
#[test]
fn engineering_strain_at_maximum_load_is_exp_n_minus_one() {
    let n = 0.25_f64;
    let h = law(n);
    let m = 200_000usize;
    let mut best = (0.0_f64, f64::NEG_INFINITY);
    for k in 1..=m {
        let e_eng = 2.0 * k as f64 / m as f64;
        let e_true = (1.0 + e_eng).ln();
        let load = h.true_stress(Dimensionless::new(e_true)).value() * A0 / (1.0 + e_eng);
        if load > best.1 {
            best = (e_eng, load);
        }
    }
    let expected = n.exp() - 1.0;
    let grid = 2.0 / m as f64;
    assert!(
        (best.0 - expected).abs() <= 2.0 * grid * (1.0 + expected),
        "engineering strain at maximum load {} vs e^n − 1 = {expected}",
        best.0
    );
}

/// Rejects parameters outside the physical domain.
#[test]
fn rejects_invalid_hardening_parameters() {
    assert!(PowerLawHardening::new(Pressure::new(-1.0), Dimensionless::new(0.2)).is_err());
    assert!(PowerLawHardening::new(Pressure::new(K), Dimensionless::new(0.0)).is_err());
    assert!(PowerLawHardening::new(Pressure::new(K), Dimensionless::new(1.5)).is_err());
}

/// Bisection reports a missing sign change instead of returning a wrong root.
#[test]
fn bisection_reports_missing_bracket() {
    let h = law(0.2);
    let r = considere_strain_by_bisection(
        |e| h.true_stress(e),
        |e| h.hardening_slope(e),
        (Dimensionless::new(0.5), Dimensionless::new(2.0)),
    );
    assert!(r.is_err());
}
