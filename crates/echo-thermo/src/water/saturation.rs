//! 飽和線（水の蒸気と液体の境界）：IAPWS-IF97 領域 4（R7-97(2012) §8）。
//!
//! 飽和圧は式 (30)、飽和温度は式 (29) を圧力について解いた式 (31) で与えられる。
//! ここでは飽和温度を、式 (30) の単調な関数に対する二分法で求める（同じ方程式の逆写像）。
//! 係数 `n_1..n_10` は Table 34、検査値は Table 35（3 点）。
//!
//! 適用範囲：273.15 K ≤ T ≤ 647.096 K（式 (30) は三重点の付近まで外挿して使う）。
//!
//! Terms: PH-06-018, PH-06-019

use echo_core::units::{Pressure, Temperature};

use super::WaterError;

/// Coefficients `n_1..n_10` of Eqs. (29) to (31), R7-97(2012) Table 34.
const N: [f64; 10] = [
    0.116_705_214_527_67e4,
    -0.724_213_167_032_06e6,
    -0.170_738_469_400_92e2,
    0.120_208_247_024_70e5,
    -0.323_255_503_223_33e7,
    0.149_151_086_135_30e2,
    -0.482_326_573_615_91e4,
    0.405_113_405_420_57e6,
    -0.238_555_575_678_49,
    0.650_175_348_447_98e3,
];

/// Reference pressure of Eq. (30), Pa.
const P_STAR: f64 = 1.0e6;
/// Lower temperature bound of the saturation line, K.
const T_MIN_K: f64 = 273.15;
/// Critical temperature, K (R7-97(2012) §2).
const T_CRIT_K: f64 = 647.096;

/// Saturation pressure at temperature `t`, from R7-97(2012) Eq. (30).
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] outside 273.15 K to 647.096 K.
///
/// Terms: PH-06-018
pub fn saturation_pressure(t: Temperature) -> Result<Pressure, WaterError> {
    let t_k = t.value();
    if !(T_MIN_K..=T_CRIT_K).contains(&t_k) {
        return Err(WaterError::OutOfRange {
            quantity: "saturation pressure",
            bound: "273.15 K <= T <= 647.096 K",
        });
    }
    // Eq. (29b) with T* = 1 K.
    let theta = t_k + N[8] / (t_k - N[9]);
    let a = theta * theta + N[0] * theta + N[1];
    let b = N[2] * theta * theta + N[3] * theta + N[4];
    let c = N[5] * theta * theta + N[6] * theta + N[7];
    let root = (2.0 * c) / (-b + (b * b - 4.0 * a * c).sqrt());
    Ok(Pressure::new(P_STAR * root.powi(4)))
}

/// Saturation temperature at pressure `p`, the inverse of [`saturation_pressure`].
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] when `p` is outside the saturation pressures of
/// 273.15 K to 647.096 K.
///
/// Terms: PH-06-018
pub fn saturation_temperature(p: Pressure) -> Result<Temperature, WaterError> {
    let p_pa = p.value();
    let lo = saturation_pressure(Temperature::new(T_MIN_K))?.value();
    let hi = saturation_pressure(Temperature::new(T_CRIT_K))?.value();
    if !(lo..=hi).contains(&p_pa) {
        return Err(WaterError::OutOfRange {
            quantity: "saturation temperature",
            bound: "p_s(273.15 K) <= p <= p_c",
        });
    }
    // ln p_s is increasing in T; bisect on the difference of logarithms.
    let target = p_pa.ln();
    let (mut a, mut b) = (T_MIN_K, T_CRIT_K);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        let fm = saturation_pressure(Temperature::new(m))?.value().ln() - target;
        if fm < 0.0 {
            a = m;
        } else {
            b = m;
        }
        if b - a < 1e-13 {
            break;
        }
    }
    Ok(Temperature::new(0.5 * (a + b)))
}
