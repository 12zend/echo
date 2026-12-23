//! 潮汐変形（平衡潮汐、Love 数の変位）と潮汐ロック（定 Q の潮汐散逸による自転の減速）。
//!
//! 潮汐変形（PH-18-004、T0 と T1）：
//! - 天体の中心から距離 `R` の点の潮汐加速度は、軸方向で `2 G M_p R / d³`、横方向で `G M_p R / d³`
//!   （`d` は潮汐を起こす天体までの距離、`M_p` はその質量）。
//! - 二次の潮汐ポテンシャル `W₂ = (G M_p R² / d³) P₂(cos ψ)` は、ニュートンの万有引力の
//!   Legendre 展開の `l = 2` 項そのもの（`ψ` は天体の中心から見た、潮汐天体の方向との角度）。
//! - 平衡潮汐の鉛直変位 `u_r = h₂ W₂ / g`（`g` は表面重力、`h₂` は変位の Love 数）。
//!   Love 数 `h₂` は天体の内部構造に依る値で、本関数は引数で受け取る。値は各試験で「試験用」と書く。
//!   出典：Love (1911)、Some Problems of Geodynamics（書誌は要確認）。
//!
//! 潮汐ロック（PH-18-034、T0 と T1）：
//! - 同期自転の角速度は平均運動 `n = √(GM / a³)`。
//! - 定 Q（振動数に依らない散逸）で、潮汐トルクの大きさを `3 k₂ G M_p² R⁵ / (Q a⁶)` とする
//!   （Peale 1977、Gladman et al. 1996 の形。出典の版は要確認）。
//!   慣性モーメント `I` で割ると角減速度の大きさ `K = 3 k₂ G M_p² R⁵ / (Q I a⁶)`。
//! - `ω ≫ n` のとき、同期化の時間は `τ = ω / K = ω a⁶ I Q / (3 k₂ G M_p² R⁵)`（T1 の式）。
//!   厳密には `ω > n` の間は `dω/dt = −K` なので、同期までの時間は `(ω − n)/K = τ (1 − n/ω)`。
//!
//! Terms: PH-18-004, PH-18-034

use echo_core::units::{Acceleration, Frequency, Length, Mass, Time};

use super::CelestialError;
use crate::GravitationalParameter;
use crate::nbody::NEWTON_G;

/// 表面重力 `g = GM / R²`。
///
/// Terms: PH-18-004
pub fn surface_gravity(gm: GravitationalParameter, radius: Length) -> Acceleration {
    Acceleration::new(gm.m3_per_s2() / (radius.value() * radius.value()))
}

/// 軸方向の潮汐加速度の差 `2 G M_p R / d³`（T0）。
///
/// 中心からの軸方向（潮汐天体の方向）の差分で、ケプラーの式の主項。
///
/// # Errors
/// 距離が半径より大きくないとき（潮汐の展開が成り立たない）。
///
/// Terms: PH-18-004
pub fn tidal_acceleration_difference(
    perturber: GravitationalParameter,
    radius: Length,
    distance: Length,
) -> Result<Acceleration, CelestialError> {
    let r = radius.value();
    let d = distance.value();
    if !(d > r && r > 0.0) {
        return Err(CelestialError::InvalidParameter(
            "need 0 < radius < distance",
        ));
    }
    Ok(Acceleration::new(
        2.0 * perturber.m3_per_s2() * r / (d * d * d),
    ))
}

/// 平衡潮汐の鉛直変位 `u_r = h₂ W₂ / g`。`cos ψ` は潮汐天体の方向からの角度の余弦。
///
/// `W₂ = (G M_p R² / d³) P₂(cos ψ)`。`P₂(x) = (3x² − 1)/2`。
///
/// # Errors
/// 距離が半径より大きくないとき。
///
/// Terms: PH-18-004
pub fn love_radial_displacement(
    love_h2: f64,
    perturber: GravitationalParameter,
    radius: Length,
    distance: Length,
    surface_gravity: Acceleration,
    cos_psi: f64,
) -> Result<Length, CelestialError> {
    let r = radius.value();
    let d = distance.value();
    if !(d > r && r > 0.0) {
        return Err(CelestialError::InvalidParameter(
            "need 0 < radius < distance",
        ));
    }
    let p2 = 0.5 * (3.0 * cos_psi * cos_psi - 1.0);
    let w2 = perturber.m3_per_s2() * r * r / (d * d * d) * p2;
    Ok(Length::new(love_h2 * w2 / surface_gravity.value()))
}

/// 同期自転の角速度 `n = √(GM / a³)`（平均運動）。
///
/// Terms: PH-18-034
pub fn synchronous_rate(host: GravitationalParameter, semi_major_axis: Length) -> Frequency {
    let a = semi_major_axis.value();
    Frequency::new((host.m3_per_s2() / (a * a * a)).sqrt())
}

/// 定 Q の潮汐による同期化の時間 `τ = ω a⁶ I Q / (3 k₂ G M_p² R⁵)`（T1）。
///
/// `I = inertia_factor × m R²`（`inertia_factor` は無次元の `C / (m R²)`）。
/// `G M_p²` は `(GM_p)² / G` で計算する（`G` は `crate::nbody::NEWTON_G`）。
///
/// # Errors
/// `Q`、`k₂`、`ω`、`a`、`R` のいずれかが正でないとき。
///
/// Terms: PH-18-034
#[allow(clippy::too_many_arguments)]
pub fn lock_timescale(
    omega: Frequency,
    semi_major_axis: Length,
    host: GravitationalParameter,
    body_mass: Mass,
    body_radius: Length,
    inertia_factor: f64,
    love_k2: f64,
    dissipation_q: f64,
) -> Result<Time, CelestialError> {
    let w = omega.value();
    let a = semi_major_axis.value();
    let r = body_radius.value();
    if !(w > 0.0 && a > 0.0 && r > 0.0 && love_k2 > 0.0 && dissipation_q > 0.0) {
        return Err(CelestialError::InvalidParameter(
            "omega, a, R, k2 and Q must be positive",
        ));
    }
    let gm = host.m3_per_s2();
    let g_mp2 = gm * gm / NEWTON_G;
    let inertia = inertia_factor * body_mass.value() * r * r;
    let tau = w * a.powi(6) * inertia * dissipation_q / (3.0 * love_k2 * g_mp2 * r.powi(5));
    Ok(Time::new(tau))
}

/// 初期角速度 `ω > n` から同期（ω = n）までの時間 `(ω − n)/K = τ (1 − n/ω)`。
///
/// `lock_time` は `lock_timescale` の値 `τ = ω/K`。`ω ≤ n` のときは 0 を返す。
///
/// Terms: PH-18-034
pub fn time_to_synchronous(omega: Frequency, n: Frequency, lock_time: Time) -> Time {
    let w = omega.value();
    let nv = n.value();
    if w <= nv {
        return Time::new(0.0);
    }
    Time::new(lock_time.value() * (1.0 - nv / w))
}
