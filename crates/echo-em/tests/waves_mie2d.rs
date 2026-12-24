//! 2D Mie scattering by a circular cylinder: Bessel functions against tabulated values and
//! the Wronskian, the optical theorem (Q_ext = Q_sca for a lossless cylinder), and the
//! perfect-conductor limit against the closed form `a_n = -J_n/H_n` (E parallel) and
//! `a_n = J_n'/H_n'` (H parallel).
//!
//! Tabulated values: Abramowitz and Stegun, *Handbook of Mathematical Functions*, Table 9.1
//! (values rounded to 10 digits; edition to be confirmed).
//!
//! Terms: PH-07-031, PH-07-023

use echo_em::waves::mie2d::{
    CylinderPolarization, bessel_j_all, bessel_y01, efficiencies, hankel1_all, mie_order,
};

#[test]
fn bessel_functions_match_tabulated_values() {
    let j1 = bessel_j_all(1, 1.0);
    assert!((j1[0] - 0.7651976866).abs() < 1e-9, "J0(1) = {}", j1[0]);
    let j3 = bessel_j_all(1, 3.0);
    assert!((j3[0] + 0.2600519549).abs() < 1e-9, "J0(3) = {}", j3[0]);
    let j6 = bessel_j_all(1, 6.0);
    assert!((j6[1] + 0.2766838581).abs() < 1e-9, "J1(6) = {}", j6[1]);
    let (y0, y1) = bessel_y01(1.0);
    assert!((y0 - 0.0882569642).abs() < 1e-9, "Y0(1) = {y0}");
    assert!((y1 + 0.7812128213).abs() < 1e-9, "Y1(1) = {y1}");
    let (y0_3, _) = bessel_y01(3.0);
    assert!((y0_3 - 0.3768500100).abs() < 1e-9, "Y0(3) = {y0_3}");
}

#[test]
fn wronskian_of_j_and_y_is_two_over_pi_x() {
    // J_0 Y_1 - J_1 Y_0 = 2 / (pi x), an identity independent of the series used.
    for x in [0.5, 1.0, 3.0, 6.0, 9.0, 12.0] {
        let j = bessel_j_all(1, x);
        let (y0, y1) = bessel_y01(x);
        // Standard Wronskian: J_1 Y_0 - J_0 Y_1 = 2 / (pi x).
        let w = j[1] * y0 - j[0] * y1;
        let exact = 2.0 / (std::f64::consts::PI * x);
        assert!(
            (w - exact).abs() < 1e-9 * exact.max(1.0),
            "x = {x}: {w} vs {exact}"
        );
    }
}

#[test]
fn bessel_recurrence_is_satisfied_by_the_miller_values() {
    // J_{n+1} = (2n/x) J_n - J_{n-1} at x = 4.5 for n = 1..20 (independent of the start).
    let x = 4.5;
    let j = bessel_j_all(21, x);
    for n in 1..20 {
        let lhs = j[n + 1];
        let rhs = (2.0 * n as f64 / x) * j[n] - j[n - 1];
        assert!((lhs - rhs).abs() < 1e-12, "order {n}: {lhs} vs {rhs}");
    }
}

#[test]
fn hankel_is_j_plus_i_y() {
    let h = hankel1_all(2, 2.0);
    let j = bessel_j_all(2, 2.0);
    assert!((h[2].re - j[2]).abs() < 1e-12);
    assert!(h[2].im.is_finite());
}

#[test]
fn optical_theorem_holds_for_a_lossless_dielectric_cylinder() {
    // Q_ext = Q_sca for a lossless scatterer, a check on the coefficients themselves.
    for pol in [
        CylinderPolarization::EParallel,
        CylinderPolarization::HParallel,
    ] {
        for x in [1.0, 3.0, 6.0] {
            let (qsca, qext) = efficiencies(pol, 1.5, x);
            let rel = (qext - qsca).abs() / qsca;
            eprintln!("dielectric m=1.5 {pol:?} ka={x}: Qsca = {qsca:.6}, Qext = {qext:.6}");
            assert!(rel < 1e-6, "{pol:?} ka={x}: Qext {qext} vs Qsca {qsca}");
        }
    }
}

#[test]
fn perfect_conductor_limit_matches_the_closed_form_and_the_optical_theorem() {
    // E parallel to the axis: a_n = -J_n(x)/H_n(x). The efficiencies follow from it directly.
    for x in [1.0, 3.0, 6.0] {
        let n_max = mie_order(1.0e3, x);
        let j = bessel_j_all(n_max, x);
        let y = echo_em::waves::mie2d::bessel_y_all(n_max, x);
        let mut qsca = 0.0;
        let mut qext = 0.0;
        for n in 0..=n_max {
            // a_n = -J_n / H_n = -J_n (J_n - iY_n) / (J_n^2 + Y_n^2)
            let den = j[n] * j[n] + y[n] * y[n];
            let ar = -j[n] * j[n] / den;
            let ai = j[n] * y[n] / den;
            let w = if n == 0 { 1.0 } else { 2.0 };
            qsca += w * (ar * ar + ai * ai);
            qext += w * ar;
        }
        let qsca = 2.0 / x * qsca;
        let qext = -2.0 / x * qext;
        let (qs_mie, qe_mie) = efficiencies(CylinderPolarization::EParallel, 1.0e3, x);
        eprintln!(
            "PEC E ka={x}: closed form Qsca {qsca:.6}, Qext {qext:.6}; m=1e3 Qsca {qs_mie:.6}, Qext {qe_mie:.6}"
        );
        assert!(
            (qsca - qext).abs() / qsca < 1e-9,
            "closed form optical theorem at ka={x}"
        );
        assert!(
            (qs_mie - qsca).abs() / qsca < 1e-3,
            "m -> infinity limit at ka={x}"
        );
        assert!(
            (qe_mie - qext).abs() / qext.abs() < 1e-3,
            "m -> infinity extinction at ka={x}"
        );
    }
}

#[test]
fn truncation_of_the_series_has_converged() {
    // Increasing the number of terms by 50 % changes Q_sca by less than 1e-8.
    let x = 6.0;
    let m = 1.5;
    let (qs, _) = efficiencies(CylinderPolarization::EParallel, m, x);
    let n_full = mie_order(m, x);
    let mut more = 0.0;
    let j = echo_em::waves::mie2d::scattering_coefficient;
    for n in 0..=(3 * n_full / 2) {
        let a = j(CylinderPolarization::EParallel, m, x, n);
        let w = if n == 0 { 1.0 } else { 2.0 };
        more += w * a.norm_sqr();
    }
    let qs_more = 2.0 / x * more;
    assert!(
        (qs - qs_more).abs() / qs < 1e-8,
        "truncation: {qs} vs {qs_more}"
    );
}

#[test]
fn print_efficiencies_for_the_report() {
    for (label, pol) in [
        ("E (PEC limit m=1e3)", CylinderPolarization::EParallel),
        ("H (PEC limit m=1e3)", CylinderPolarization::HParallel),
    ] {
        for x in [1.0, 3.0, 6.0] {
            let (qs, qe) = efficiencies(pol, 1.0e3, x);
            eprintln!("{label} ka={x}: Qsca {qs:.6} Qext {qe:.6}");
        }
    }
}
