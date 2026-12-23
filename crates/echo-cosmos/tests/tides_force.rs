//! 潮汐力（PH-03-033）の検査。
//!
//! 比較対象：点質量の重力場の直接計算（試験内の独立な式）、一次近似の解析式
//! （軸方向 2GMr/d³、横方向 −GMr/d³）、次の項の係数 (3/2)(r/d)（PH-18-004 §10）。

use echo_core::units::{Acceleration, Length};
use echo_cosmos::GravitationalParameter;
use echo_cosmos::tides::TideError;
use echo_cosmos::tides::force::{
    acceleration_norm, tidal_acceleration_exact, tidal_acceleration_linear,
};

const GM: f64 = 3.986_004_418e14;
const EARTH_RADIUS: f64 = 6.371e6;
const MOON_DISTANCE: f64 = 3.844e8;

fn gm() -> GravitationalParameter {
    GravitationalParameter::from_m3_per_s2(GM)
}

fn pos(x: f64, y: f64, z: f64) -> [Length; 3] {
    [Length::new(x), Length::new(y), Length::new(z)]
}

fn vec_len(v: [f64; 3]) -> f64 {
    (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
}

/// 試験内の独立な点質量の重力加速度（m s⁻²）。
fn point_mass_accel(source: [f64; 3], at: [f64; 3]) -> [f64; 3] {
    let d = [source[0] - at[0], source[1] - at[1], source[2] - at[2]];
    let r3 = vec_len(d).powi(3);
    [GM * d[0] / r3, GM * d[1] / r3, GM * d[2] / r3]
}

#[test]
fn exact_equals_difference_of_two_point_mass_fields() {
    let source = [1.3e8, -2.1e8, 3.4e8];
    let center = [-4.0e6, 2.0e6, 1.5e6];
    let point = [3.0e6, 5.0e6, -2.0e6];
    let at_point = point_mass_accel(source, point);
    let at_center = point_mass_accel(source, center);
    let expected = [
        at_point[0] - at_center[0],
        at_point[1] - at_center[1],
        at_point[2] - at_center[2],
    ];
    let got = tidal_acceleration_exact(
        gm(),
        pos(source[0], source[1], source[2]),
        pos(center[0], center[1], center[2]),
        pos(point[0], point[1], point[2]),
    )
    .expect("exact tidal acceleration");
    for k in 0..3 {
        assert!(
            (got[k].value() - expected[k]).abs() <= 1e-12 * vec_len(expected),
            "component {k}: got {} expected {}",
            got[k].value(),
            expected[k]
        );
    }
}

#[test]
fn linear_tidal_field_has_axis_to_transverse_ratio_minus_two() {
    let d = 3.0e8;
    let r = 1.0e5;
    let center = pos(0.0, 0.0, 0.0);
    let source = pos(0.0, 0.0, d);
    let axis = tidal_acceleration_linear(gm(), source, center, pos(0.0, 0.0, r)).expect("axis");
    let transverse =
        tidal_acceleration_linear(gm(), source, center, pos(r, 0.0, 0.0)).expect("transverse");
    let expected_axis = 2.0 * GM * r / d.powi(3);
    let expected_transverse = -GM * r / d.powi(3);
    assert!((axis[2].value() / expected_axis - 1.0).abs() < 1e-13);
    assert!(axis[0].value().abs() < 1e-20);
    assert!(axis[1].value().abs() < 1e-20);
    assert!((transverse[0].value() / expected_transverse - 1.0).abs() < 1e-13);
    assert!(transverse[2].value().abs() < 1e-20);
    assert!(
        (transverse[0].value() / axis[2].value() + 0.5).abs() < 1e-13,
        "ratio must be -1/2 (axis : transverse = 2 : -1)"
    );
}

#[test]
fn linear_tidal_field_is_rotation_invariant_with_arbitrary_direction() {
    // 天体方向 n を斜めにし、変位 r に平行・垂直成分の両方を持たせる。
    let n_raw = [0.37, -0.52, 0.77];
    let d = 2.5e8;
    let n_len = vec_len(n_raw);
    let n = [
        n_raw[0] / n_len * d,
        n_raw[1] / n_len * d,
        n_raw[2] / n_len * d,
    ];
    let r = [2.0e6, 1.5e6, -3.0e6];
    let central = pos(1.0e6, -2.0e6, 4.0e5);
    let source = pos(
        central[0].value() + n[0],
        central[1].value() + n[1],
        central[2].value() + n[2],
    );
    let point = pos(
        central[0].value() + r[0],
        central[1].value() + r[1],
        central[2].value() + r[2],
    );
    let got = tidal_acceleration_linear(gm(), source, central, point).expect("linear");
    let unit = [n[0] / d, n[1] / d, n[2] / d];
    let along = r[0] * unit[0] + r[1] * unit[1] + r[2] * unit[2];
    let r_parallel = [along * unit[0], along * unit[1], along * unit[2]];
    let r_perp = [
        r[0] - r_parallel[0],
        r[1] - r_parallel[1],
        r[2] - r_parallel[2],
    ];
    let scale = GM / d.powi(3);
    let expected = [
        scale * (2.0 * r_parallel[0] - r_perp[0]),
        scale * (2.0 * r_parallel[1] - r_perp[1]),
        scale * (2.0 * r_parallel[2] - r_perp[2]),
    ];
    for k in 0..3 {
        assert!((got[k].value() - expected[k]).abs() <= 1e-12 * vec_len(expected));
    }
    // 平行方向は伸び（正）、垂直方向は縮み（負）。
    let dot_parallel = got[0].value() * r_parallel[0]
        + got[1].value() * r_parallel[1]
        + got[2].value() * r_parallel[2];
    let dot_perp =
        got[0].value() * r_perp[0] + got[1].value() * r_perp[1] + got[2].value() * r_perp[2];
    assert!(dot_parallel > 0.0);
    assert!(dot_perp < 0.0);
}

#[test]
fn axis_relative_error_matches_three_halves_r_over_d() {
    let d = 1.0e9;
    let source = pos(0.0, 0.0, d);
    let center = pos(0.0, 0.0, 0.0);
    let mut previous = 0.0_f64;
    for &s in &[1.0e-4_f64, 1.0e-3, 1.0e-2] {
        let r = s * d;
        let exact = tidal_acceleration_exact(gm(), source, center, pos(0.0, 0.0, r))
            .expect("exact")[2]
            .value();
        let linear = tidal_acceleration_linear(gm(), source, center, pos(0.0, 0.0, r))
            .expect("linear")[2]
            .value();
        let rel = exact / linear - 1.0;
        // 級数：rel = (3/2)s + 2s² + (5/2)s³ + …
        let leading = 1.5 * s;
        let next_two = leading + 2.0 * s * s;
        assert!(
            (rel - next_two).abs() < 5.0 * s.powi(3),
            "s={s}: rel={rel}, expected≈{next_two}"
        );
        assert!(
            (rel / leading - 1.0).abs() < 2.0 * s,
            "s={s}: rel/leading={}",
            rel / leading
        );
        if previous > 0.0 {
            // 10 倍にすると相対誤差もほぼ 10 倍（r/d に比例、O(r/d) の補正つき）。
            assert!((rel / previous - 10.0).abs() < 0.25);
        }
        previous = rel;
    }
    // 地球–月の表面（R/d ≈ 0.0166）で約 2.5%（PH-18-004 §10 の検算）。
    let r = EARTH_RADIUS;
    let exact =
        tidal_acceleration_exact(gm(), pos(0.0, 0.0, MOON_DISTANCE), center, pos(0.0, 0.0, r))
            .expect("exact")[2]
            .value();
    let linear =
        tidal_acceleration_linear(gm(), pos(0.0, 0.0, MOON_DISTANCE), center, pos(0.0, 0.0, r))
            .expect("linear")[2]
            .value();
    let rel = exact / linear - 1.0;
    assert!((rel - 0.0255).abs() < 0.001, "Earth-Moon axis error {rel}");
    assert!((rel - 1.5 * EARTH_RADIUS / MOON_DISTANCE).abs() < 0.001);
}

#[test]
fn transverse_component_error_is_quadratic_in_r_over_d() {
    let d = 1.0e9;
    let source = pos(0.0, 0.0, d);
    let center = pos(0.0, 0.0, 0.0);
    let mut previous = 0.0_f64;
    for &s in &[1.0e-4_f64, 1.0e-3, 1.0e-2] {
        let r = s * d;
        let exact =
            tidal_acceleration_exact(gm(), source, center, pos(r, 0.0, 0.0)).expect("exact");
        let linear =
            tidal_acceleration_linear(gm(), source, center, pos(r, 0.0, 0.0)).expect("linear");
        // 横方向の主成分 x の相対誤差は -(3/2)(r/d)² + (15/8)(r/d)⁴ + …
        let rel_x = exact[0].value() / linear[0].value() - 1.0;
        let expected = -1.5 * s * s + 1.875 * s.powi(4);
        assert!(
            (rel_x - expected).abs() < 10.0 * s.powi(4),
            "s={s}: rel_x={rel_x}, expected≈{expected}"
        );
        // 動径（天体方向）の漏れ成分は z に現れ、線形の大きさに対して O(r/d)。
        let radial_leak = exact[2].value() / acceleration_norm(linear).value();
        let expected_leak = -1.5 * s * s / s;
        assert!(
            (radial_leak - expected_leak).abs() < 2.0 * s * s,
            "s={s}: radial leak {radial_leak}, expected≈{expected_leak}"
        );
        let magnitude = rel_x.abs().sqrt();
        if previous > 0.0 {
            assert!(
                (magnitude / previous - 10.0).abs() < 0.1,
                "s={s}: sqrt ratio {}",
                magnitude / previous
            );
        }
        previous = magnitude;
    }
}

#[test]
fn zero_distance_is_reported_as_error() {
    let center = pos(1.0, 2.0, 3.0);
    assert_eq!(
        tidal_acceleration_exact(gm(), center, center, pos(2.0, 2.0, 3.0)),
        Err(TideError::ZeroDistance)
    );
    assert_eq!(
        tidal_acceleration_linear(gm(), center, center, pos(2.0, 2.0, 3.0)),
        Err(TideError::ZeroDistance)
    );
    let source = pos(5.0, 0.0, 0.0);
    assert_eq!(
        tidal_acceleration_exact(gm(), source, center, source),
        Err(TideError::ZeroDistance)
    );
    // 戻り値の型が型付き単位（m s⁻²）であることの確認。
    let ok: [Acceleration; 3] =
        tidal_acceleration_linear(gm(), source, center, pos(6.0, 0.0, 0.0)).expect("valid");
    assert!(ok.iter().all(|a| a.value().is_finite()));
}
