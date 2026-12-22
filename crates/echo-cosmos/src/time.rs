//! 時刻の表現と地球回転角。
//!
//! 時刻は「J2000.0（TT）からの秒」で受け、UT1 は TT から ΔT = TT − UT1 を引いて得る。
//! ΔT は呼び出し側が渡す。
//!
//! 式の出典：USNO Circular No. 179（Kaplan 2005, arXiv:astro-ph/0602086）
//! - 式 (2.9)：UT1 = TT − ΔT、ΔT = 32.184 s + ΔAT − (UT1 − UTC)。
//! - 式 (2.11)：地球回転角 θ = 0.7790572732640 + 0.00273781191135448 DU + frac(JD(UT1))（回転数）。
//!   DU は 2000 年 1 月 1 日 12h UT1 からの UT1 日数。
//! - 式 (2.12)：GMST（秒）= 86400 θ + (0.014506 + 4612.156534 T + 1.3915817 T² − 0.00000044 T³
//!   − 0.000029956 T⁴ − 0.0000000368 T⁵) / 15。T は TT の J2000.0 からのユリウス世紀。
//!
//! Terms: PH-18-054

use echo_core::units::Time;

/// 1 日の秒数。
pub const SECONDS_PER_DAY: f64 = 86_400.0;
/// 1 ユリウス世紀（36525 日）の秒数。
pub const SECONDS_PER_JULIAN_CENTURY: f64 = 36_525.0 * SECONDS_PER_DAY;

/// TT の J2000.0 からのユリウス世紀 T。
pub fn julian_centuries_tt(t_tt: Time) -> f64 {
    t_tt.value() / SECONDS_PER_JULIAN_CENTURY
}

/// UT1 の J2000.0 からの日数 DU（2000-01-01 12h UT1 基準）。
pub fn ut1_days_from_tt(t_tt: Time, delta_t: Time) -> f64 {
    (t_tt.value() - delta_t.value()) / SECONDS_PER_DAY
}

/// 地球回転角 θ を回転数（2π ラジアン）で、0 以上 1 未満に正規化して返す。
///
/// 式 (2.11) の形を使う（整数部を捨てて精度を保つ）。
/// Terms: PH-18-054
pub fn earth_rotation_turns(du: f64) -> f64 {
    let fast = 0.7790572732640 + 0.00273781191135448 * du + du.rem_euclid(1.0);
    fast.rem_euclid(1.0)
}

/// グリニッジ平均恒星時 GMST（ラジアン、0 以上 2π 未満）。平均春分点を基準にする。
///
/// `t_tt` は TT の J2000.0 からの秒、`delta_t` は TT − UT1 の秒。
/// 式 (2.12) の多項式の項は TT の T で評価する。
///
/// Terms: PH-18-054
pub fn gmst_rad(t_tt: Time, delta_t: Time) -> f64 {
    let du = ut1_days_from_tt(t_tt, delta_t);
    let t = julian_centuries_tt(t_tt);
    let poly_arcsec_in_time_seconds = 0.014506 + 4612.156534 * t + 1.3915817 * t * t
        - 0.00000044 * t.powi(3)
        - 0.000029956 * t.powi(4)
        - 0.0000000368 * t.powi(5);
    let gmst_seconds =
        SECONDS_PER_DAY * earth_rotation_turns(du) + poly_arcsec_in_time_seconds / 15.0;
    let turns = gmst_seconds / SECONDS_PER_DAY;
    (turns.rem_euclid(1.0)) * std::f64::consts::TAU
}

/// 恒星日の補正（式 (2.11) の 0.00273781… DU の項）を外した、太陽日だけの回転角（ラジアン）。
///
/// 反事実の検査（恒星日と太陽日の違いを外す）に使う。本体の計算では使わない。
/// Terms: PH-18-054
pub fn solar_day_only_rotation_rad(t_tt: Time, delta_t: Time) -> f64 {
    let du = ut1_days_from_tt(t_tt, delta_t);
    let turns = (0.7790572732640 + du.rem_euclid(1.0)).rem_euclid(1.0);
    turns * std::f64::consts::TAU
}

/// 地球回転角（式 (2.11)）を、回転率の倍率 `ratio` で一般化した値（回転数、0 以上 1 未満）。
///
/// `ratio = 1` が本来の式。倍率は地球回転角の進み方だけに掛け、元期（`du = 0`）の位相は変えない。
/// `sidereal` が `false` のときは恒星日の項（0.00273781… DU）を外す（太陽日だけの回転）。
///
/// 整数日の部分は `ratio·D` の小数部だけを使うので、`ratio = 1` の値は整数部の丸めを受けない。
/// Terms: PH-18-054
pub fn earth_rotation_turns_scaled(du: f64, ratio: f64, sidereal: bool) -> f64 {
    let whole_days = du.floor();
    let fraction = du - whole_days;
    let excess = if sidereal {
        0.00273781191135448 * du
    } else {
        0.0
    };
    let turns =
        0.7790572732640 + ratio * (fraction + excess) + (ratio * whole_days).rem_euclid(1.0);
    turns.rem_euclid(1.0)
}

/// GMST（ラジアン、0 以上 2π 未満）を、地球回転率の倍率 `ratio` で一般化した値。
///
/// 地球回転角だけを `ratio` 倍し、式 (2.12) の歳差の多項式の項は変えない。
/// `ratio = 1` では [`gmst_rad`] と一致する（丸めの範囲で）。
///
/// Terms: PH-18-054
pub fn gmst_rad_scaled(t_tt: Time, delta_t: Time, ratio: f64) -> f64 {
    let du = ut1_days_from_tt(t_tt, delta_t);
    let t = julian_centuries_tt(t_tt);
    let poly_arcsec_in_time_seconds = 0.014506 + 4612.156534 * t + 1.3915817 * t * t
        - 0.00000044 * t.powi(3)
        - 0.000029956 * t.powi(4)
        - 0.0000000368 * t.powi(5);
    let turns = earth_rotation_turns_scaled(du, ratio, true)
        + poly_arcsec_in_time_seconds / (15.0 * SECONDS_PER_DAY);
    turns.rem_euclid(1.0) * std::f64::consts::TAU
}

/// 太陽日だけの回転角（ラジアン）を、回転率の倍率 `ratio` で一般化した値。
///
/// Terms: PH-18-054
pub fn solar_day_rotation_rad_scaled(t_tt: Time, delta_t: Time, ratio: f64) -> f64 {
    earth_rotation_turns_scaled(ut1_days_from_tt(t_tt, delta_t), ratio, false)
        * std::f64::consts::TAU
}
