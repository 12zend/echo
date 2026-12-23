//! 潮汐力（PH-03-033）。
//!
//! 点質量の天体による重力場の、物体中心と点の差を返す。
//!
//! 一次近似（潮汐ポテンシャル W₂ の勾配）：
//! `a_lin = GM/d³ (3 (n·r) n − r) = 2 GM r∥ / d³ − GM r⊥ / d³`
//! （n は物体中心から天体への単位ベクトル、r∥ は n 方向、r⊥ は垂直方向の成分）。
//! カード PH-03-033 §2 T0 の「軸方向 2GMr/d³、横方向 −GMr/d³」と同じ式。
//!
//! 厳密な差（カード PH-03-033 §2 T1）：
//! `a_exact = GM [ (d − r_loc)/|d − r_loc|³ − d/|d|³ ]`
//! ここで d は中心から天体の位置、r_loc は中心から点への変位。
//!
//! 適用範囲：d ≫ r。軸方向の相対誤差は (3/2)(r/d) + O((r/d)²) で、
//! 地球–月（R/d ≈ 0.0166）では約 2.5% になる（PH-18-004 §10 の検算値）。
//!
//! Terms: PH-03-033

use echo_core::units::{Acceleration, Length};

use super::TideError;
use crate::GravitationalParameter;

/// 3 次元ベクトルの和。
fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// 3 次元ベクトルの差。
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// 3 次元ベクトルのスカラー倍。
fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

/// 内積。
fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// 長さの 3 乗。
fn norm_cubed(a: [f64; 3]) -> f64 {
    let r2 = dot(a, a);
    r2 * r2.sqrt()
}

/// 中心から `center`、天体位置 `source_position`、物体内の点 `point` をすべて
/// 同一の原点基準の位置（m）で受ける。
///
/// 天体の質量パラメータは `gm`（m³ s⁻²）。
///
/// # Errors
/// 天体が中心または点と一致する（距離 0）とき。
///
/// Terms: PH-03-033
pub fn tidal_acceleration_exact(
    gm: GravitationalParameter,
    source_position: [Length; 3],
    center: [Length; 3],
    point: [Length; 3],
) -> Result<[Acceleration; 3], TideError> {
    let d_vec = sub(
        source_position.map(Length::value),
        center.map(Length::value),
    );
    let rel = sub(point.map(Length::value), center.map(Length::value));
    let d2 = dot(d_vec, d_vec);
    if d2 == 0.0 || !d2.is_finite() {
        return Err(TideError::ZeroDistance);
    }
    let point_to_source = sub(d_vec, rel);
    let p2 = dot(point_to_source, point_to_source);
    if p2 == 0.0 || !p2.is_finite() {
        return Err(TideError::ZeroDistance);
    }
    let gm_v = gm.m3_per_s2();
    let at_point = scale(point_to_source, gm_v / norm_cubed(point_to_source));
    let at_center = scale(d_vec, gm_v / norm_cubed(d_vec));
    let diff = sub(at_point, at_center);
    Ok(diff.map(Acceleration::new))
}

/// 一次近似の潮汐加速度（m s⁻²）。
///
/// 物体中心 `center` から点 `point` への変位 `r` に対して
/// `a = GM/d³ [3 (n·r) n − r]`。`source_position` は天体の位置（m）。
///
/// # Errors
/// 天体が中心と一致する（d = 0）とき。
///
/// Terms: PH-03-033
pub fn tidal_acceleration_linear(
    gm: GravitationalParameter,
    source_position: [Length; 3],
    center: [Length; 3],
    point: [Length; 3],
) -> Result<[Acceleration; 3], TideError> {
    let d_vec = sub(
        source_position.map(Length::value),
        center.map(Length::value),
    );
    let r = sub(point.map(Length::value), center.map(Length::value));
    let d2 = dot(d_vec, d_vec);
    if d2 == 0.0 || !d2.is_finite() {
        return Err(TideError::ZeroDistance);
    }
    let d = d2.sqrt();
    let n = scale(d_vec, 1.0 / d);
    let along = dot(n, r);
    let coefficient = gm.m3_per_s2() / (d2 * d);
    let vector = add(scale(n, 3.0 * along), scale(r, -1.0));
    Ok(scale(vector, coefficient).map(Acceleration::new))
}

/// 3 次元ベクトルの大きさ（テスト・利用者向けの補助）。
///
/// Terms: PH-03-033
pub fn acceleration_norm(a: [Acceleration; 3]) -> Acceleration {
    let v = a.map(Acceleration::value);
    Acceleration::new(dot(v, v).sqrt())
}
