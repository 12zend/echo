//! 垂直な平板の自然対流の相関式（Churchill & Chu 1975）。
//!
//! 等温の垂直平板について、平均ヌッセルト数は次式（Churchill & Chu, Int. J. Heat Mass
//! Transfer 18 (1975) 1323–1329。式は arXiv 2201.02612 の本文（§3.3）で確認した）:
//!
//! Nu^{1/2} = 0.825 + 0.387 Ra^{1/6} / [1 + (0.492/Pr)^{9/16}]^{8/27}
//!
//! 源の適用範囲は 1 ≤ Ra ≤ 10^12。下限 1 未満は式の外挿であり、Ra = 0 では Nu = 0.825^2。
//! 物質伝達は熱との相似（Pr を Sc に、Ra を Ra_m = Gr Sc に置き換える）で求める。
//! この相似の適用は要確認（Lewis 数 1 の仮定を含まない一般化）。
//!
//! Terms: PH-06-045

use crate::water::WaterError;

/// Upper Rayleigh bound of the source equation.
const RA_MAX: f64 = 1.0e12;

/// Mean Nusselt number of an isothermal vertical plate, Churchill & Chu (1975).
///
/// # Errors
///
/// Returns [`WaterError::OutOfRange`] for `ra` outside `[0, 1e12]` or `pr <= 0`.
///
/// Terms: PH-06-045
pub fn churchill_chu_nusselt(ra: f64, pr: f64) -> Result<f64, WaterError> {
    if !(0.0..=RA_MAX).contains(&ra) {
        return Err(WaterError::OutOfRange {
            quantity: "Churchill-Chu Rayleigh number",
            bound: "0 <= Ra <= 1e12",
        });
    }
    if pr.is_nan() || pr <= 0.0 {
        return Err(WaterError::OutOfRange {
            quantity: "Churchill-Chu Prandtl number",
            bound: "Pr > 0",
        });
    }
    let denom = (1.0 + (0.492 / pr).powf(9.0 / 16.0)).powf(8.0 / 27.0);
    let root = 0.825 + 0.387 * ra.powf(1.0 / 6.0) / denom;
    Ok(root * root)
}
