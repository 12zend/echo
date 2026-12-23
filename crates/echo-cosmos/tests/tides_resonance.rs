//! 平均運動共鳴（PH-18-035）の検査。
//!
//! 比較対象：整数比の判定、共鳴角の微分が 0 になること、カークウッドの空隙の
//! 解析位置（3:1 ≈ 2.50 AU、2:1 ≈ 3.28 AU、a_J = 5.2 AU）、ケプラー第三法則、
//! 木星の衛星イオ・エウロパ・ガニメデの周期（カードの 1.769、3.551、7.155 日）。

use echo_core::units::Length;
use echo_cosmos::GravitationalParameter;
use echo_cosmos::tides::TideError;
use echo_cosmos::tides::resonance::{
    MeanMotionResonance, detect_mean_motion_resonance, inner_semimajor_axis_for_resonance,
    laplace_resonant_angle, mean_motion_from_semimajor_axis, orbital_period, resonant_angle,
};

const GM_SUN: f64 = 1.327_124_4e20;
const AU: f64 = 149_597_870_700.0;

fn gm_sun() -> GravitationalParameter {
    GravitationalParameter::from_m3_per_s2(GM_SUN)
}

fn assert_resonance(found: Option<MeanMotionResonance>, p: u32, q: u32) {
    let found = found.expect("resonance should be detected");
    assert_eq!((found.p, found.q), (p, q));
    assert!((found.exact_ratio - p as f64 / q as f64).abs() < 1e-15);
    assert!(
        (found.ratio - found.exact_ratio - found.relative_detuning * found.exact_ratio).abs()
            < 1e-12
    );
}

#[test]
fn detects_integer_mean_motion_resonances() {
    assert_resonance(
        detect_mean_motion_resonance(3.01, 1.0, 6, 0.01).expect("3:1"),
        3,
        1,
    );
    assert_resonance(
        detect_mean_motion_resonance(2.0, 1.0, 6, 0.001).expect("2:1"),
        2,
        1,
    );
    assert_resonance(
        detect_mean_motion_resonance(1.5, 1.0, 6, 1e-6).expect("3:2"),
        3,
        2,
    );
    assert_resonance(
        detect_mean_motion_resonance(2.0, 3.0, 6, 1e-6).expect("2:3"),
        2,
        3,
    );
    assert_resonance(
        detect_mean_motion_resonance(7.04, 2.0, 8, 0.01).expect("7:2"),
        7,
        2,
    );
    let near_three = detect_mean_motion_resonance(3.01, 1.0, 6, 0.01)
        .expect("ok")
        .expect("found");
    assert!((near_three.relative_detuning - 0.01 / 3.0).abs() < 1e-12);

    // 近くに整数比がない（√2）場合は None。
    let none = detect_mean_motion_resonance(2.0_f64.sqrt(), 1.0, 5, 1e-3).expect("ok");
    assert!(none.is_none());
    // 許容度を厳しくすると 3.01 は 3:1 とみなさない。
    let none = detect_mean_motion_resonance(3.01, 1.0, 6, 1e-4).expect("ok");
    assert!(none.is_none());
}

#[test]
fn invalid_resonance_inputs_are_rejected() {
    assert!(matches!(
        detect_mean_motion_resonance(0.0, 1.0, 4, 0.01),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        detect_mean_motion_resonance(1.0, -1.0, 4, 0.01),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        detect_mean_motion_resonance(1.0, 2.0, 0, 0.01),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        detect_mean_motion_resonance(1.0, 2.0, 4, -0.1),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        detect_mean_motion_resonance(f64::NAN, 2.0, 4, 0.1),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        resonant_angle(0, 1, 0.0, 0.0, 0.0),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        resonant_angle(1, 2, 0.0, f64::NAN, 0.0),
        Err(TideError::InvalidParameter(_))
    ));
}

#[test]
fn resonant_angle_is_stationary_for_exact_mean_motion_ratio() {
    // p:q = 3:1、n₁ = 3 n₂。φ = p λ₂ − q λ₁ − (p − q) ϖ。
    let p = 3;
    let q = 1;
    let n2 = 2.0e-6;
    let n1 = (p as f64 / q as f64) * n2;
    let lambda1_0 = 0.3;
    let lambda2_0 = 1.1;
    let varpi = -0.4;
    let angle_at = |t: f64| {
        resonant_angle(p, q, lambda1_0 + n1 * t, lambda2_0 + n2 * t, varpi).expect("angle")
    };
    let a0 = angle_at(0.0);
    assert!((-std::f64::consts::PI..=std::f64::consts::PI).contains(&a0));
    for &t in &[1.0, 100.0, 5.0e5] {
        let a = angle_at(t);
        let diff = (a - a0)
            .abs()
            .min((a - a0 - std::f64::consts::TAU).abs())
            .min((a - a0 + std::f64::consts::TAU).abs());
        assert!(diff < 1e-12, "t={t}: angle drifted by {diff}");
    }
    // 一般の値でカードの式と一致。
    let raw = 3.0 * 2.0 - 2.0 * 0.4 - 1.0 * 0.7;
    let got = resonant_angle(3, 2, 0.4, 2.0, 0.7).expect("angle");
    let wrapped = {
        let mut x = raw % std::f64::consts::TAU;
        if x > std::f64::consts::PI {
            x -= std::f64::consts::TAU;
        }
        if x <= -std::f64::consts::PI {
            x += std::f64::consts::TAU;
        }
        x
    };
    assert!(
        (got - wrapped).abs() < 1e-12,
        "got {got}, expected {wrapped}"
    );

    // 比が共鳴からずれると時間とともに進む。
    let drifting =
        |t: f64| resonant_angle(3, 1, 0.3 + 3.03 * t, 1.1 + 1.0 * t, varpi).expect("angle");
    let d0 = drifting(0.0);
    let d1 = drifting(1.0);
    let mut delta = d1 - d0;
    if delta > std::f64::consts::PI {
        delta -= std::f64::consts::TAU;
    }
    if delta <= -std::f64::consts::PI {
        delta += std::f64::consts::TAU;
    }
    // dφ/dt = 3 n₂ − 1 n₁ = 3 − 3.03 = −0.03。
    assert!((delta + 0.03).abs() < 1e-12, "drift {delta}");
}

#[test]
fn kirkwood_gap_positions_and_kepler_third_law_are_consistent() {
    let a_jupiter = Length::new(5.2 * AU);
    let gap_3_1 = inner_semimajor_axis_for_resonance(a_jupiter, 3, 1).expect("3:1");
    let gap_2_1 = inner_semimajor_axis_for_resonance(a_jupiter, 2, 1).expect("2:1");
    let expected_3_1 = 5.2 * 3.0_f64.powf(-2.0 / 3.0) * AU;
    let expected_2_1 = 5.2 * 2.0_f64.powf(-2.0 / 3.0) * AU;
    assert!((gap_3_1.value() - expected_3_1).abs() < 1e-6 * AU);
    assert!((gap_2_1.value() - expected_2_1).abs() < 1e-6 * AU);
    let au3_1 = gap_3_1.value() / AU;
    let au2_1 = gap_2_1.value() / AU;
    assert!((au3_1 - 2.50).abs() < 0.01, "3:1 gap at {au3_1} AU");
    assert!((au2_1 - 3.28).abs() < 0.01, "2:1 gap at {au2_1} AU");
    // カードの観測値（2.50 AU、3.27 AU）と 1% 以内。
    assert!((au3_1 / 2.50 - 1.0).abs() < 0.01);
    assert!((au2_1 / 3.27 - 1.0).abs() < 0.01);

    // ケプラー第三法則：得られた長半径の平均運動の比が p/q に一致する。
    let n_outer = mean_motion_from_semimajor_axis(a_jupiter, gm_sun()).expect("n outer");
    for (gap, p, q) in [(gap_3_1, 3u32, 1u32), (gap_2_1, 2, 1)] {
        let n_inner = mean_motion_from_semimajor_axis(gap, gm_sun()).expect("n inner");
        let ratio = n_inner / n_outer;
        assert!(
            (ratio - p as f64 / q as f64).abs() < 1e-12,
            "resonance ratio {ratio} vs {p}/{q}"
        );
    }

    // 周期：地球（a = 1 AU、太陽のみ）で約 365.26 日。
    let year = orbital_period(Length::new(AU), gm_sun())
        .expect("year")
        .value()
        / 86_400.0;
    assert!((year - 365.256).abs() < 0.01, "year {year} days");
    // n = 2π/T の整合。
    let n = mean_motion_from_semimajor_axis(Length::new(AU), gm_sun()).expect("n");
    let t = orbital_period(Length::new(AU), gm_sun()).expect("T");
    assert!((n * t.value() - std::f64::consts::TAU).abs() < 1e-12);

    // 不正な引数。
    assert!(matches!(
        inner_semimajor_axis_for_resonance(a_jupiter, 1, 1),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        inner_semimajor_axis_for_resonance(a_jupiter, 1, 2),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        inner_semimajor_axis_for_resonance(Length::new(0.0), 2, 1),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        orbital_period(Length::new(-1.0), gm_sun()),
        Err(TideError::InvalidParameter(_))
    ));
    assert!(matches!(
        mean_motion_from_semimajor_axis(
            Length::new(AU),
            GravitationalParameter::from_m3_per_s2(0.0)
        ),
        Err(TideError::InvalidParameter(_))
    ));
}

#[test]
fn laplace_resonance_of_galilean_moons() {
    // カード PH-18-035 §4 の公転周期（日）を入力として使う。
    let periods_days = [1.769_f64, 3.551, 7.155];
    let mean_motions: Vec<f64> = periods_days
        .iter()
        .map(|p| std::f64::consts::TAU / p)
        .collect();
    let (n_i, n_e, n_g) = (mean_motions[0], mean_motions[1], mean_motions[2]);
    // ラプラス関係：n_I − 3 n_E + 2 n_G ≈ 0（丸めた周期でも相対 10⁻⁴）。
    let residual = n_i - 3.0 * n_e + 2.0 * n_g;
    assert!(
        (residual / n_i).abs() < 1e-4,
        "Laplace residual relative {}",
        residual / n_i
    );
    // 隣り合う衛星の平均運動比は 2:1 付近（丸めた周期により数 % のずれ）。
    let pair_ie = detect_mean_motion_resonance(n_i, n_e, 4, 0.02)
        .expect("ok")
        .expect("Io/Europa 2:1");
    assert_eq!((pair_ie.p, pair_ie.q), (2, 1));
    let pair_eg = detect_mean_motion_resonance(n_e, n_g, 4, 0.02)
        .expect("ok")
        .expect("Europa/Ganymede 2:1");
    assert_eq!((pair_eg.p, pair_eg.q), (2, 1));

    // 正確な 4:2:1 の平均運動ではラプラス角が一定。
    let omega = 1.0e-5;
    let n1 = 4.0 * omega;
    let n2 = 2.0 * omega;
    let n3 = omega;
    let angle =
        |t: f64| laplace_resonant_angle(0.1 + n1 * t, 0.2 + n2 * t, 0.3 + n3 * t).expect("angle");
    let a0 = angle(0.0);
    for &t in &[1.0, 100.0, 1.0e4] {
        let a = angle(t);
        let diff = (a - a0)
            .abs()
            .min((a - a0 - std::f64::consts::TAU).abs())
            .min((a - a0 + std::f64::consts::TAU).abs());
        assert!(diff < 1e-9, "t={t}: Laplace angle drift {diff}");
    }
    // 一般の角度で式 λ₁ − 3λ₂ + 2λ₃ と一致。
    let got = laplace_resonant_angle(0.5, -0.2, 1.0).expect("angle");
    let expected = 0.5 - 3.0 * (-0.2) + 2.0 * 1.0;
    let wrapped_diff = (got - expected + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
        - std::f64::consts::PI;
    assert!(wrapped_diff.abs() < 1e-12, "got {got}, expected {expected}");
    assert!(matches!(
        laplace_resonant_angle(0.0, f64::INFINITY, 0.0),
        Err(TideError::InvalidParameter(_))
    ));
}
