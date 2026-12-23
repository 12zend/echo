//! 破壊の試験：応力拡大係数の極限、グリフィスの関係、K_Ic 判定、パリス則、S-N と Miner 則。
//!
//! 期待値は無限板の解析解（K = σ√(πa)）、幾何補正の Taylor 展開の係数、閉じた形のパリス積分、
//! 対数軸の傾き（Basquin の指数）と、Simpson 則の収束の次数。
//! 材料値はすべて「試験用（現実値ではない）」。幾何補正の式の出典は本文未確認（unverified）。
//!
//! Terms: PH-04-008 PH-04-010 PH-04-011

use echo_continuum::inelastic::fracture::{
    ParisCoefficient, SnCurve, StressIntensity, center_crack_k, critical_stress, edge_crack_k,
    energy_release_rate, is_brittle_fracture, miner_damage, paris_cycles, paris_cycles_closed_form,
};
use echo_core::units::{Dimensionless, Length, Pressure};

// 試験用の値（現実値ではない）。
const E_YOUNG: f64 = 70.0e9; // Pa
const NU: f64 = 0.3;

/// Center crack: for a/W → 0 the factor F = sqrt(sec(πx)) with x = a/W has the expansion
/// F − 1 = (π x)² / 4 + O(x⁴). The ratio must approach 1 with that coefficient.
#[test]
fn center_crack_factor_has_taylor_coefficient_and_infinite_plate_limit() {
    let sigma = Pressure::new(100.0e6);
    let w = Length::new(1.0);
    for &x in &[1e-2, 1e-3, 1e-4] {
        let a = Length::new(x);
        let k = center_crack_k(sigma, a, w).expect("valid").value();
        let k_inf = sigma.value() * (std::f64::consts::PI * x).sqrt();
        let f = k / k_inf;
        let taylor = 1.0 + (std::f64::consts::PI * x).powi(2) / 4.0;
        let rel = (f - taylor).abs();
        assert!(
            rel < 10.0 * (std::f64::consts::PI * x).powi(4),
            "x = {x}: F {f} vs {taylor}"
        );
    }
    let k_small = center_crack_k(sigma, Length::new(1e-7), w)
        .expect("valid")
        .value();
    let k_small_inf = sigma.value() * (std::f64::consts::PI * 1e-7).sqrt();
    assert!((k_small / k_small_inf - 1.0).abs() < 1e-12);
}

/// Edge crack: F(0) = 1.12, so K → 1.12 σ √(π a) for a small crack.
#[test]
fn edge_crack_factor_tends_to_1_12_and_rejects_out_of_range() {
    let sigma = Pressure::new(100.0e6);
    let w = Length::new(1.0);
    let a = Length::new(1e-7);
    let k = edge_crack_k(sigma, a, w).expect("valid").value();
    let k_inf = 1.12 * sigma.value() * (std::f64::consts::PI * 1e-7).sqrt();
    assert!((k / k_inf - 1.0).abs() < 1e-5, "ratio {}", k / k_inf);
    assert!(edge_crack_k(sigma, Length::new(0.7), w).is_err());
    assert!(center_crack_k(sigma, Length::new(0.6), w).is_err());
}

/// Griffith–Irwin: G = K²/E′ for an infinite plate, G = π σ² a / E (plane stress, crack length 2a),
/// and G(plane strain) = (1 − ν²) G(plane stress).
#[test]
fn griffith_energy_release_rate_matches_closed_form() {
    let sigma = Pressure::new(80.0e6);
    let a = 2.5e-3;
    let k = center_crack_k(sigma, Length::new(a), Length::new(1.0e6)).expect("valid");
    let g = energy_release_rate(k, Pressure::new(E_YOUNG), Dimensionless::new(NU), false)
        .expect("valid")
        .value();
    let g_analytic = std::f64::consts::PI * sigma.value().powi(2) * a / E_YOUNG;
    assert!((g / g_analytic - 1.0).abs() < 1e-6, "G {g} vs {g_analytic}");

    let g_pe = energy_release_rate(k, Pressure::new(E_YOUNG), Dimensionless::new(NU), true)
        .expect("valid")
        .value();
    assert!((g_pe / g - (1.0 - NU * NU)).abs() < 1e-12);
}

/// K_Ic judgement: the critical stress for a crack of half-length a is σ_c = K_Ic / √(π a),
/// at which K equals K_Ic. The criterion is K ≥ K_Ic, so it switches at σ_c.
#[test]
fn brittle_criterion_switches_at_critical_stress() {
    let k_ic = StressIntensity::new(30.0e6).expect("valid");
    let a = Length::new(1.0e-3);
    let w = Length::new(1.0e6);
    let sc = critical_stress(k_ic, a).value();
    let k_at = |s: f64| center_crack_k(Pressure::new(s), a, w).expect("valid");
    assert!((k_at(sc).value() / k_ic.value() - 1.0).abs() < 1e-8);
    assert!(!is_brittle_fracture(k_at(sc * (1.0 - 1e-9)), k_ic));
    assert!(is_brittle_fracture(k_at(sc * (1.0 + 1e-9)), k_ic));
}

/// Paris law with a constant geometry factor: the Simpson integral agrees with the closed form
/// for m = 3 and for m = 2 (logarithmic case).
#[test]
fn paris_integral_matches_closed_form() {
    let a0 = Length::new(1.0e-3);
    let ac = Length::new(1.0e-2);
    let c = ParisCoefficient::new(2.0e-28).expect("valid");
    let dsig = Pressure::new(100.0e6);
    let y = 1.12;
    for &m in &[3.0, 2.0] {
        let closed = paris_cycles_closed_form(a0, ac, c, m, dsig, y)
            .expect("closed")
            .value();
        let num = paris_cycles(a0, ac, c, m, dsig, |_| y, 400)
            .expect("numeric")
            .value();
        assert!(
            (num / closed - 1.0).abs() < 1e-9,
            "m = {m}: {num} vs {closed}"
        );
    }
}

/// Simpson convergence for a non-constant geometry factor (center crack, Y(a) = sqrt(sec(π a/W))):
/// the error must fall as h⁴ (order 4). Measured by comparing with a much finer rule.
#[test]
fn paris_simpson_converges_with_fourth_order() {
    let a0 = Length::new(1.0e-3);
    let ac = Length::new(1.0e-2);
    let c = ParisCoefficient::new(2.0e-28).expect("valid");
    let dsig = Pressure::new(100.0e6);
    let w = 0.05;
    let geom = |a: f64| (std::f64::consts::PI * a / w).cos().recip().sqrt();
    let reference = paris_cycles(a0, ac, c, 3.0, dsig, geom, 1 << 14)
        .expect("ref")
        .value();
    let e = |n: usize| {
        (paris_cycles(a0, ac, c, 3.0, dsig, geom, n)
            .expect("n")
            .value()
            - reference)
            .abs()
            / reference
    };
    let (e1, e2, e3) = (e(16), e(32), e(64));
    let order = (e1 / e2).log2();
    println!("Simpson errors n=16,32,64: {e1:.3e} {e2:.3e} {e3:.3e}, order {order:.3}");
    assert!((order - 4.0).abs() < 0.3, "order {order}");
    assert!(e3 < 1e-6, "error {e3}");
}

/// Basquin S-N: the round trip N → σ → N is exact, and the log-log slope equals b.
#[test]
fn sn_curve_round_trip_and_log_slope() {
    let b = -0.085;
    let sn = SnCurve::new(Pressure::new(900.0e6), Dimensionless::new(b)).expect("valid");
    let s1 = Pressure::new(300.0e6);
    let s2 = Pressure::new(400.0e6);
    let n1 = sn.cycles_to_failure(s1).expect("n1").value();
    let n2 = sn.cycles_to_failure(s2).expect("n2").value();
    // Analytic: σ_a = σ_f′ (2N)^b ⇒ N = ½ (σ_a/σ_f′)^{1/b}.
    let n1_analytic = 0.5 * (s1.value() / 900.0e6).powf(1.0 / b);
    assert!((n1 / n1_analytic - 1.0).abs() < 1e-12);
    let slope = (s2.value().ln() - s1.value().ln()) / (n2.ln() - n1.ln());
    assert!((slope - b).abs() < 1e-12, "log slope {slope} vs b {b}");
    assert!(SnCurve::new(Pressure::new(900.0e6), Dimensionless::new(0.1)).is_err());
}

/// Miner's rule: two blocks with n_1 = 0.3 N_1 and n_2 = 0.7 N_2 give D = 1 (failure).
#[test]
fn miner_damage_reaches_unity_at_failure() {
    let blocks = [
        (Dimensionless::new(0.3 * 4.0e5), Dimensionless::new(4.0e5)),
        (Dimensionless::new(0.7 * 1.0e6), Dimensionless::new(1.0e6)),
    ];
    let d = miner_damage(&blocks).expect("damage").value();
    assert!((d - 1.0).abs() < 1e-12);
    assert!(miner_damage(&[(Dimensionless::new(1.0), Dimensionless::new(0.0))]).is_err());
}
