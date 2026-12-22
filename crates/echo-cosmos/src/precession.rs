//! 歳差（IAU 2000 の P03 解）と座標回転。
//!
//! 出典：USNO Circular No. 179（Kaplan 2005, arXiv:astro-ph/0602086）
//! - 式 (5.7)・(5.8)：歳差の 4 つの角 ψA、ωA、χA と平均黄道傾斜 ε0 = 84381.406″。
//!   P(t) = R3(χA) R1(−ωA) R3(−ψA) R1(ε0)。P(t) は J2000.0 の平均赤道座標から
//!   時刻 t の平均赤道・平均春分点の座標への変換（式 (5.5) の記法）。
//! - 式 (5.11)：3 角（ζA、zA、θA）の別表現。P(t) = R3(−zA) R2(θA) R3(−ζA)。
//!   本モジュールのテストで、この 2 つの表現が一致することを確認する。
//!
//! 座標回転の記号は IERS の慣例（受動的な座標系の回転）：
//! R1(θ) = [[1,0,0],[0,c,s],[0,−s,c]]、R2(θ) = [[c,0,−s],[0,1,0],[s,0,c]]、
//! R3(θ) = [[c,s,0],[−s,c,0],[0,0,1]]。
//!
//! 章動は含まない（平均春分点・平均赤道）。Terms: PH-18-054

use crate::time::julian_centuries_tt;
use echo_core::units::Time;

/// 3×3 行列（行優先）。
pub type Matrix3 = [[f64; 3]; 3];

/// J2000.0 の平均黄道傾斜 ε0（角秒）。IAU 2006、式 (5.7)。
pub const EPSILON0_ARCSEC: f64 = 84381.406;

const ARCSEC_TO_RAD: f64 = std::f64::consts::PI / (180.0 * 3600.0);

/// 座標系の回転 R1(θ)（x 軸まわり、IERS の慣例）。
pub fn rot1(theta: f64) -> Matrix3 {
    let (s, c) = theta.sin_cos();
    [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]
}

/// 座標系の回転 R2(θ)（y 軸まわり、IERS の慣例）。
pub fn rot2(theta: f64) -> Matrix3 {
    let (s, c) = theta.sin_cos();
    [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]
}

/// 座標系の回転 R3(θ)（z 軸まわり、IERS の慣例）。
pub fn rot3(theta: f64) -> Matrix3 {
    let (s, c) = theta.sin_cos();
    [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]
}

/// 行列の積 `a * b`。
pub fn mat_mul(a: &Matrix3, b: &Matrix3) -> Matrix3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    out
}

/// 行列とベクトルの積。
pub fn mat_vec(a: &Matrix3, v: [f64; 3]) -> [f64; 3] {
    [
        a[0][0] * v[0] + a[0][1] * v[1] + a[0][2] * v[2],
        a[1][0] * v[0] + a[1][1] * v[1] + a[1][2] * v[2],
        a[2][0] * v[0] + a[2][1] * v[1] + a[2][2] * v[2],
    ]
}

/// 転置。
pub fn transpose(a: &Matrix3) -> Matrix3 {
    let mut out = [[0.0; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = a[j][i];
        }
    }
    out
}

/// 4 角 (ψA, ωA, χA)（ラジアン）。式 (5.7)。`t` は J2000.0 からのユリウス世紀（TT）。
///
/// Terms: PH-18-054
pub fn precession_angles(t: f64) -> (f64, f64, f64) {
    let psi = 5038.481507 * t - 1.0790069 * t.powi(2) - 0.00114045 * t.powi(3)
        + 0.000132851 * t.powi(4)
        - 0.0000000951 * t.powi(5);
    let omega = EPSILON0_ARCSEC - 0.025754 * t + 0.0512623 * t.powi(2)
        - 0.00772503 * t.powi(3)
        - 0.000000467 * t.powi(4)
        + 0.0000003337 * t.powi(5);
    let chi = 10.556403 * t - 2.3814292 * t.powi(2) - 0.00121197 * t.powi(3)
        + 0.000170663 * t.powi(4)
        - 0.0000000560 * t.powi(5);
    (
        psi * ARCSEC_TO_RAD,
        omega * ARCSEC_TO_RAD,
        chi * ARCSEC_TO_RAD,
    )
}

/// 3 角 (ζA, zA, θA)（ラジアン）。式 (5.11)。
pub fn precession_angles_three(t: f64) -> (f64, f64, f64) {
    let zeta = 2.650545 + 2306.083227 * t + 0.2988499 * t.powi(2) + 0.01801828 * t.powi(3)
        - 0.000005971 * t.powi(4)
        - 0.0000003173 * t.powi(5);
    let z = -2.650545 + 2306.077181 * t + 1.0927348 * t.powi(2) + 0.01826837 * t.powi(3)
        - 0.000028596 * t.powi(4)
        - 0.0000002904 * t.powi(5);
    let theta = 2004.191903 * t
        - 0.4294934 * t.powi(2)
        - 0.04182264 * t.powi(3)
        - 0.000007089 * t.powi(4)
        - 0.0000001274 * t.powi(5);
    (
        zeta * ARCSEC_TO_RAD,
        z * ARCSEC_TO_RAD,
        theta * ARCSEC_TO_RAD,
    )
}

/// 歳差行列 P(t)：J2000.0 の平均赤道座標を、時刻 `t` の平均赤道・平均春分点の座標に変換する。
///
/// `t_tt` は TT の J2000.0 からの秒。式 (5.7) の P(t) = R3(χA) R1(−ωA) R3(−ψA) R1(ε0)。
///
/// Terms: PH-18-054
pub fn precession_matrix(t_tt: Time) -> Matrix3 {
    let t = julian_centuries_tt(t_tt);
    let (psi, omega, chi) = precession_angles(t);
    let eps0 = EPSILON0_ARCSEC * ARCSEC_TO_RAD;
    let p = mat_mul(&rot3(chi), &rot1(-omega));
    let p = mat_mul(&p, &rot3(-psi));
    mat_mul(&p, &rot1(eps0))
}

/// 3 角表現による歳差行列 P = R3(−zA) R2(θA) R3(−ζA)（式 (5.11)）。検証用。
///
/// Terms: PH-18-054
pub fn precession_matrix_three_angle(t_tt: Time) -> Matrix3 {
    let t = julian_centuries_tt(t_tt);
    let (zeta, z, theta) = precession_angles_three(t);
    let p = mat_mul(&rot3(-z), &rot2(theta));
    mat_mul(&p, &rot3(-zeta))
}

/// 黄道座標（J2000.0 の平均黄道）から J2000.0 の平均赤道座標への変換行列 R1(−ε0)。
pub fn ecliptic_to_equatorial_j2000() -> Matrix3 {
    rot1(-EPSILON0_ARCSEC * ARCSEC_TO_RAD)
}
