//! Tests for aqueous equilibria: weak and polyprotic acids, buffers, and titration.
//!
//! Expected values are independent of the solver: the acetic-acid pH is the root of the
//! cubic `h³ + K_a h² − (K_w + K_a C) h − K_a K_w = 0` found by a separate bisection, the
//! buffer capacity is checked against the numerical derivative of the pH curve and the
//! Van Slyke form at pH = pKₐ, and the titration points against the closed forms of strong
//! acid–strong base mixing. Values are at 25 °C with pKw = 14.00 (CRC Handbook; unverified text).
//!
//! Terms: PH-11-014, PH-11-015, PH-11-041

use echo_chem::electrochemistry::units::Concentration;
use echo_chem::kinetics::equilibrium::{
    ProtolyteSystem, buffer_capacity, equivalence_volume, solve_ph, titrate,
};
use echo_core::units::{Dimensionless, Volume};

/// 試験用: 酢酸の pKa（25 °C）= 4.76（CRC Handbook、unverified）。
const PKA_ACETIC: f64 = 4.76;
/// 試験用: pKw（25 °C）= 14.00。
const PKW: f64 = 14.0;

/// Root of the cubic for a monoprotic weak acid by bisection, written independently of the solver.
fn cubic_root_h(ka: f64, kw: f64, c: f64) -> f64 {
    let f = |h: f64| h * h * h + ka * h * h - (kw + ka * c) * h - ka * kw;
    let (mut lo, mut hi) = (1.0e-12_f64, 1.0e-1_f64);
    assert!(f(lo) < 0.0 && f(hi) > 0.0);
    for _ in 0..400 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn acetic_acid_0_1_molar_has_the_cubic_root_ph() {
    let ka = 10.0_f64.powf(-PKA_ACETIC);
    let c = 100.0; // 0.1 M in mol m⁻³
    let acid = ProtolyteSystem::new(&[Dimensionless::new(PKA_ACETIC)], Concentration::new(c))
        .expect("入力が正しい");
    let state = solve_ph(&acid, Concentration::new(0.0), Dimensionless::new(PKW)).expect("解ける");
    let h_cubic = cubic_root_h(ka, 1.0e-14, c * 1.0e-3);
    let ph_cubic = -h_cubic.log10();
    assert!(
        (state.ph.value() - ph_cubic).abs() < 1.0e-9,
        "pH {} vs {}",
        state.ph.value(),
        ph_cubic
    );
    // Card PH-11-014 example: pH 2.88 for 0.1 mol L⁻¹ acetic acid.
    assert_eq!(format!("{:.2}", state.ph.value()), "2.88");
}

#[test]
fn half_equivalence_point_is_the_pka() {
    // 0.1 M acetic acid, 50 mL, titrated with 0.1 M NaOH: half-equivalence at 25 mL.
    let pka = [Dimensionless::new(PKA_ACETIC)];
    let titration = titrate(
        &pka,
        Concentration::new(100.0),
        Volume::new(50.0e-6),
        Concentration::new(100.0),
        &[Volume::new(25.0e-6)],
        Dimensionless::new(PKW),
    )
    .expect("滴定が解ける");
    let ph = titration[0].ph.value();
    assert!(
        (ph - PKA_ACETIC).abs() < 1.0e-3,
        "pH at half-equivalence {ph}"
    );
    // Henderson form with the solver's own [H⁺] (the mass-action check):
    // pKa = pH − log10([A⁻]/[HA]), [A⁻] = Na + h − Kw/h, [HA] = C' − [A⁻].
    // Test-only units: mol L⁻¹ throughout.
    let h = 10.0_f64.powf(-ph);
    let c_diluted = 0.1 * 50.0 / 75.0;
    let na = 0.1 * 25.0 / 75.0;
    let a_minus = na + h - 1.0e-14 / h;
    let ha = c_diluted - a_minus;
    let ka_check = h * a_minus / ha;
    let ka_expected = 10.0_f64.powf(-PKA_ACETIC);
    assert!(
        (ka_check - ka_expected).abs() / ka_expected < 1.0e-9,
        "Ka check {ka_check:e}"
    );
}

#[test]
fn buffer_capacity_matches_the_numerical_slope_of_the_titration_curve() {
    let pka = [Dimensionless::new(PKA_ACETIC)];
    let acid = ProtolyteSystem::new(&pka, Concentration::new(100.0)).expect("入力が正しい");
    // Half-neutralisation (C/2 = 50 mol m⁻³ of base) puts the solution at pH ≈ pKa.
    let base_mid = 50.0;
    let base = Concentration::new(base_mid);
    // A central difference of pH against added base, with δB = 1e-3 mol m⁻³.
    let delta = 1.0e-3;
    let ph_at = |b: f64| {
        solve_ph(&acid, Concentration::new(b), Dimensionless::new(PKW))
            .expect("解ける")
            .ph
            .value()
    };
    assert!((ph_at(base_mid) - PKA_ACETIC).abs() < 1.0e-3);
    let slope_numeric = 2.0 * delta / (ph_at(base_mid + delta) - ph_at(base_mid - delta));
    let beta = buffer_capacity(&acid, base, Dimensionless::new(PKW)).expect("解ける");
    assert!(
        (beta.value() - slope_numeric).abs() / slope_numeric < 1.0e-4,
        "β = {} vs numeric {slope_numeric}",
        beta.value()
    );
    // Near pH = pKa the Van Slyke form gives β ≈ 2.303 C K_a h/(K_a+h)² ≈ 2.303 C/4 (0.0576 M per
    // pH unit for C = 0.1 M, card PH-11-041 example). Water terms add ~4e-5 M.
    let beta_molar = beta.value() / 1000.0;
    assert!(
        (beta_molar - 0.0576).abs() < 1.0e-4,
        "β = {beta_molar} M per pH"
    );
}

#[test]
fn strong_acid_titration_hits_ph_seven_at_the_equivalence_point() {
    // 0.1 M HCl (pKa = −10 stands for a strong acid), 50 mL, with 0.1 M NaOH.
    let pka = [Dimensionless::new(-10.0)];
    let total = Concentration::new(100.0);
    let v_eq = Volume::new(50.0e-6);
    let system = ProtolyteSystem::new(&pka, total).expect("入力が正しい");
    let v_equiv = equivalence_volume(&system, v_eq, Concentration::new(100.0)).expect("正の濃度");
    assert!((v_equiv.value() - 50.0e-6).abs() < 1.0e-15);
    let points = titrate(
        &pka,
        total,
        v_eq,
        Concentration::new(100.0),
        &[v_equiv],
        Dimensionless::new(PKW),
    )
    .expect("滴定が解ける");
    assert!(
        (points[0].ph.value() - 7.0).abs() < 1.0e-9,
        "pH {}",
        points[0].ph.value()
    );
}

#[test]
fn strong_acid_titration_before_equivalence_matches_the_mixing_formula() {
    // 25 mL of 0.1 M NaOH into 50 mL of 0.1 M HCl: excess H⁺ = (0.1·50 − 0.1·25)/75 = 0.0333 M.
    let pka = [Dimensionless::new(-10.0)];
    let points = titrate(
        &pka,
        Concentration::new(100.0),
        Volume::new(50.0e-6),
        Concentration::new(100.0),
        &[Volume::new(25.0e-6)],
        Dimensionless::new(PKW),
    )
    .expect("滴定が解ける");
    // Excess acid (mol L⁻¹): (0.1 · 0.050 − 0.1 · 0.025) / 0.075 = 0.0333…; pH = −log10 of it.
    let excess: f64 = (0.1 * 0.050 - 0.1 * 0.025) / 0.075;
    let expected_ph = -excess.log10();
    assert!(
        (points[0].ph.value() - expected_ph).abs() < 1.0e-6,
        "pH {}",
        points[0].ph.value()
    );
}

#[test]
fn diprotic_acid_satisfies_the_charge_balance_and_reduces_to_monoprotic() {
    // Charge balance with explicit fractions: h − Kw/h = [HA⁻] + 2[A²⁻], with
    // [HA⁻] = C K1 h / D and [A²⁻] = C K1 K2 / D, D = h² + K1 h + K1 K2 (test-only expressions).
    let (pka1, pka2) = (2.0_f64, 6.0_f64);
    let c = 100.0;
    let system = ProtolyteSystem::new(
        &[Dimensionless::new(pka1), Dimensionless::new(pka2)],
        Concentration::new(c),
    )
    .expect("入力が正しい");
    let state =
        solve_ph(&system, Concentration::new(0.0), Dimensionless::new(PKW)).expect("解ける");
    // Test-only units: mol L⁻¹ (state.h_plus is in mol m⁻³).
    let h = state.h_plus.value() / 1000.0;
    let c = c / 1000.0;
    let (k1, k2) = (10.0_f64.powf(-pka1), 10.0_f64.powf(-pka2));
    let d = h * h + k1 * h + k1 * k2;
    let ha_minus = c * k1 * h / d;
    let a_2minus = c * k1 * k2 / d;
    let residual = (h - 1.0e-14 / h) - (ha_minus + 2.0 * a_2minus);
    assert!(
        residual.abs() / h < 1.0e-9,
        "charge balance residual {residual:e}"
    );

    // Limit pKa2 → large: the diprotic solution equals the monoprotic one.
    let mono = ProtolyteSystem::new(&[Dimensionless::new(pka1)], Concentration::new(c))
        .expect("入力が正しい");
    let di_limit = ProtolyteSystem::new(
        &[Dimensionless::new(pka1), Dimensionless::new(60.0)],
        Concentration::new(c),
    )
    .expect("入力が正しい");
    let ph_mono = solve_ph(&mono, Concentration::new(0.0), Dimensionless::new(PKW))
        .expect("解ける")
        .ph
        .value();
    let ph_limit = solve_ph(&di_limit, Concentration::new(0.0), Dimensionless::new(PKW))
        .expect("解ける")
        .ph
        .value();
    assert!(
        (ph_mono - ph_limit).abs() < 1.0e-9,
        "{ph_mono} vs {ph_limit}"
    );
}
