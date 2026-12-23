//! 相対論と重力：ローレンツ変換、ドップラー、重力による時間の遅れと赤方偏移、
//! Schwarzschild・Kerr 測地線、薄い重力レンズ、平坦宇宙の距離。
//!
//! 角度はラジアンの `f64`、無次元量（密度パラメータ、スピン `a*`、方向ベクトル、倍率）は
//! `f64` で表す。長さ・時間・速度・角運動量などの物理量は `echo-core::units` の型付き単位で
//! 受け渡す。重力レンズと測地線の内部計算は f64（基準実装）。
//!
//! Terms: PH-18-005, PH-18-006, PH-18-008, PH-18-009, PH-18-010, PH-18-011, PH-18-012,
//! PH-18-021, PH-18-047

pub mod cosmology;
pub mod gravity;
pub mod kerr;
pub mod lensing;
pub mod lorentz;
pub mod schwarzschild;

use std::fmt;

/// 相対論モジュールのエラー。
///
/// Terms: PH-18-005, PH-18-008, PH-18-012, PH-18-021
#[derive(Clone, Debug, PartialEq)]
pub enum RelativityError {
    /// 光速が正でない。
    NonPositiveSpeedOfLight(f64),
    /// 速度が `0 <= v < c` の外にある。
    VelocityOutOfRange {
        /// 指定された速さ（m s⁻¹）。
        speed: f64,
        /// 指定された光速（m s⁻¹）。
        c: f64,
    },
    /// 光線・観測点の半径が事象の地平面の外にない。
    RadiusNotOutsideHorizon {
        /// 指定された半径（m）。
        radius: f64,
        /// 地平面の半径（m）。
        horizon: f64,
    },
    /// 半径が計算の定義域の外にある。
    RadiusOutOfRange {
        /// 指定された半径（m）。
        radius: f64,
        /// 下限（m）。
        minimum: f64,
    },
    /// 長さ・距離が正の範囲の外にある。
    LengthOutOfRange {
        /// 量の名前。
        quantity: &'static str,
        /// 指定された値（m）。
        value: f64,
    },
    /// 無次元のパラメータが定義域の外にある。
    ParameterOutOfRange {
        /// パラメータの名前。
        quantity: &'static str,
        /// 指定された値。
        value: f64,
    },
    /// 無次元スピン `a*` が `0 <= a* < 1` の外にある。
    SpinOutOfRange(f64),
    /// 平坦宇宙の密度パラメータの和が 1 でない。
    NotFlatCosmology {
        /// `Ω_m + Ω_Λ`。
        sum: f64,
    },
    /// 数値計算が収束・完了しなかった。
    NumericalFailure(&'static str),
}

impl fmt::Display for RelativityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositiveSpeedOfLight(c) => {
                write!(f, "speed of light must be positive, got {c}")
            }
            Self::VelocityOutOfRange { speed, c } => {
                write!(f, "speed {speed} is outside 0 <= v < c ({c})")
            }
            Self::RadiusNotOutsideHorizon { radius, horizon } => {
                write!(f, "radius {radius} is not outside the horizon {horizon}")
            }
            Self::RadiusOutOfRange { radius, minimum } => {
                write!(f, "radius {radius} is outside r > {minimum}")
            }
            Self::LengthOutOfRange { quantity, value } => {
                write!(f, "{quantity} must be positive, got {value}")
            }
            Self::ParameterOutOfRange { quantity, value } => {
                write!(f, "{quantity} is outside its domain: {value}")
            }
            Self::SpinOutOfRange(spin) => {
                write!(f, "dimensionless spin {spin} is outside 0 <= a* < 1")
            }
            Self::NotFlatCosmology { sum } => {
                write!(f, "Omega_m + Omega_Lambda = {sum}, expected 1")
            }
            Self::NumericalFailure(msg) => write!(f, "numerical failure: {msg}"),
        }
    }
}

impl std::error::Error for RelativityError {}
