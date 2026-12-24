//! `echo-cosmos` — Astronomy, celestial bodies and relativity.
//!
//! 担当分野: §18 宇宙・相対論（`docs/01_architecture.md` §11）。
//!
//! 本クレートは次の層からなる（T-0073）。
//!
//! - [`kepler`]：二体問題のケプラー運動（解析解）。Terms: PH-18-003
//! - [`nbody`]：N 体の数値積分（2 次のシンプレクティック法）。Terms: PH-18-002
//! - [`precession`]、[`time`]：歳差（IAU 2000 P03）、地球回転角と GMST。Terms: PH-18-054
//! - [`planet`]：汎用の惑星モデルと、観測地から見た太陽の地平座標。Terms: PH-18-002、PH-18-054
//! - [`earth`]：地球の天体量（JPL の平均要素と IAU の地球回転）による太陽の位置。Terms: PH-18-002、PH-18-054
//!
//! 角度はラジアンの `f64`、無次元量は `f64` で受ける（`echo-core` に角度型がないため）。
//! 距離・時間・速度は `echo-core::units` の型で受ける。

pub mod compact;
pub mod cosmology;
pub mod labs;
pub mod solar_system;
pub mod stellar;

pub mod celestial;
pub mod earth;
pub mod eclipse;
pub mod ephemeris;
pub mod kepler;
pub mod nbody;
pub mod planet;
pub mod precession;
pub mod relativity;
pub mod stars;
pub mod tides;
pub mod time;

use std::fmt;

/// 質量パラメータ GM（単位 m³ s⁻²）。
///
/// `echo-core::units` に質量パラメータの型がないため、ここで定義する。
/// Terms: PH-18-002
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GravitationalParameter(f64);

impl GravitationalParameter {
    /// SI 単位（m³ s⁻²）の値から作る。
    pub const fn from_m3_per_s2(value: f64) -> Self {
        Self(value)
    }

    /// SI 単位（m³ s⁻²）の値を返す。
    pub const fn m3_per_s2(self) -> f64 {
        self.0
    }
}

/// 本クレートのエラー。
#[derive(Clone, Debug, PartialEq)]
pub enum CosmosError {
    /// 離心率が範囲 `0 <= e < 1`（楕円）の外にある。
    EccentricityOutOfRange(f64),
    /// ケプラー方程式の反復が収束しなかった。
    KeplerNoConvergence,
    /// データファイルの読み込みに失敗した。
    Data(String),
}

impl fmt::Display for CosmosError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EccentricityOutOfRange(e) => {
                write!(
                    f,
                    "eccentricity {e} is outside the elliptic range 0 <= e < 1"
                )
            }
            Self::KeplerNoConvergence => write!(f, "Kepler equation did not converge"),
            Self::Data(msg) => write!(f, "data error: {msg}"),
        }
    }
}

impl std::error::Error for CosmosError {}
