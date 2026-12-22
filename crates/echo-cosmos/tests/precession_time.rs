//! 歳差と地球回転角の検証（PH-18-054）。
//!
//! 比較対象：
//! - 4 角表現（式 (5.7)）と 3 角表現（式 (5.11)）の歳差行列。別の式どうし。
//! - Meeus（Astronomical Algorithms, 2nd ed., 式 12.4）の GMST（2000-01-01 12h UT1 で 280.46061837°）。
//! - 恒星日の回転速度 360.98564736629°/太陽日（Meeus の式 12.4 の係数）。

use echo_core::units::Time;
use echo_cosmos::precession::{
    mat_mul, mat_vec, precession_angles, precession_matrix, precession_matrix_three_angle,
    transpose,
};
use echo_cosmos::time::{gmst_rad, solar_day_only_rotation_rad};

const DEG: f64 = std::f64::consts::PI / 180.0;

fn max_abs_diff(a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]) -> f64 {
    let mut m: f64 = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            m = m.max((a[i][j] - b[i][j]).abs());
        }
    }
    m
}

fn tt_seconds_at_centuries(t_cy: f64) -> Time {
    Time::new(t_cy * 36_525.0 * 86_400.0)
}

#[test]
fn precession_matrix_is_orthogonal_and_identity_at_j2000() {
    for &t in &[-1.0, -0.2, 0.0, 0.26, 1.0] {
        let p = precession_matrix(tt_seconds_at_centuries(t));
        let pt = transpose(&p);
        let ident = mat_mul(&p, &pt);
        let mut id = [[0.0; 3]; 3];
        for (i, row) in id.iter_mut().enumerate() {
            row[i] = 1.0;
        }
        assert!(max_abs_diff(&ident, &id) < 1e-14, "orthogonality at T={t}");
    }
    let p0 = precession_matrix(Time::new(0.0));
    let mut id = [[0.0; 3]; 3];
    for (i, row) in id.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    // 元期では歳差は無い。ただし ψA、χA は 0、ωA = ε0 なので、R1(−ε0)R1(ε0) = I。
    assert!(max_abs_diff(&p0, &id) < 1e-15, "P(0) should be identity");
}

#[test]
fn four_angle_and_three_angle_precession_agree() {
    // 式 (5.7) の 4 角と式 (5.11) の 3 角は同じ P(t) を与える。符号や順序を誤ると大きく外れる。
    for &t in &[-1.5, -0.3, 0.0, 0.2, 0.26, 0.5, 1.0] {
        let tt = tt_seconds_at_centuries(t);
        let p4 = precession_matrix(tt);
        let p3 = precession_matrix_three_angle(tt);
        let d = max_abs_diff(&p4, &p3);
        assert!(d < 1e-8, "4-angle vs 3-angle at T={t}: {d}");
    }
}

#[test]
fn precession_of_the_equinox_over_a_quarter_century() {
    // 2026 年（T ≈ 0.26）で、春分点は J2000 から約 0.36° 動いている（一般歳差 約 50″/年）。
    // 春分方向 x 軸の J2000 赤道座標 (1,0,0) が P(T) で移る先の赤経を、独立に見積もる。
    let t = 0.2600;
    let p = precession_matrix(tt_seconds_at_centuries(t));
    // 行 P の 1 列目は、J2000 の春分方向が時刻 t の赤道座標でどこにあるか。
    let v = mat_vec(&transpose(&p), [1.0, 0.0, 0.0]);
    // 時刻 t の赤道座標で、春分点は J2000 の春分点から 赤経 −ζ ≈ 赤経方向にずれる。
    let ra_shift_deg = (v[1].atan2(v[0])).to_degrees();
    // ζA ≈ 2306″ T + 0.3 T² ≈ 0.1667°（T=0.26）。θA と合わせた春分点の移動は約 0.36°（ψA cos ε の形）。
    // ここでは大きさが 0.3〜0.4° の範囲にあることと、符号（西向き、負）を確かめる。
    assert!(
        ra_shift_deg < -0.3 && ra_shift_deg > -0.4,
        "shift {ra_shift_deg}"
    );
    // 角度 ψA（黄道に沿った歳差）は T = 0.26 で約 1310″。
    let (psi, _, _) = precession_angles(t);
    assert!((psi / (DEG / 3600.0) - 1310.0).abs() < 2.0, "psi {psi}");
}

#[test]
fn gmst_at_j2000_matches_meeus() {
    // Meeus 式 (12.4)：2000-01-01 12h UT1 の GMST = 280.46061837°。
    let g = gmst_rad(Time::new(0.0), Time::new(0.0)).to_degrees();
    assert!((g - 280.460_618_37).abs() < 1e-4, "GMST {g}");
}

#[test]
fn sidereal_rate_and_solar_day_rate() {
    // 1 太陽日の後の GMST の増分（恒星時の 360.98564736629° に、歳差の 0.1 秒程度を足す）。
    let t0 = Time::new(3.0 * 86_400.0);
    let t1 = Time::new(3.0 * 86_400.0 + 86_400.0);
    let dt = Time::new(69.184);
    let g0 = gmst_rad(t0, dt).to_degrees();
    let g1 = gmst_rad(t1, dt).to_degrees();
    let d = (g1 - g0).rem_euclid(360.0);
    // 恒星日の余り 0.98564736629° に、GMST の歳差項の 1 日分（約 0.0000351°）を足す。
    assert!((d - 0.985_68).abs() < 2e-4, "daily advance {d}");
    // 太陽日だけの回転角は、1 太陽日で 360° 進む（余りは 0）。
    let s0 = solar_day_only_rotation_rad(t0, dt).to_degrees();
    let s1 = solar_day_only_rotation_rad(t1, dt).to_degrees();
    let ds = (s1 - s0).rem_euclid(360.0);
    assert!(ds.min(360.0 - ds) < 1e-8, "solar day advance {ds}");
}
