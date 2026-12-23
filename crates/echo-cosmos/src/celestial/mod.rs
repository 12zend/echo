//! 天体の力学と見える現象（§18、T-0225）。
//!
//! 本モジュールの層：
//!
//! 担当の範囲（T-0219 の `tides` と重ならない部分だけ）：
//!
//! - [`integrator`]：固定刻みの 4 次 Runge–Kutta（一般の常微分方程式、共有ヘルパ）。
//! - [`nbody`]：N 体の適応刻み leapfrog と八の字解。Terms: PH-18-037
//! - [`resonance`]：共鳴角の数値積分（秤動と循環）。Terms: PH-18-035
//! - [`rings`]：ロッシュ限界、環の透過、衛星による隙間。Terms: PH-18-039
//! - [`dust`]：彗星の塵の尾（輻射圧と重力の比 β）、イオンの尾の向き。Terms: PH-18-040
//!
//! 円制限三体問題、潮汐変形・潮汐進化、共鳴の位置と比の判定は `tides` モジュール（T-0219）に任せる。
//!
//! 無次元量は `f64` で受ける（`lib.rs` の方針と同じ）。物理量（距離・時間・速度・質量など）は
//! `echo-core::units` の型で受ける。天体の定数（GM、半径、密度など）は関数の引数で受け、
//! 試験では「試験用」と書いた値を使う。

pub mod dust;
pub mod integrator;
pub mod nbody;
pub mod resonance;
pub mod ring_gap;
pub mod rings;
pub mod roche_ellipsoid;
pub mod tail;
pub mod zvc;

use std::fmt;

/// 本モジュールのエラー。
#[derive(Clone, Debug, PartialEq)]
pub enum CelestialError {
    /// 入力パラメータが適用範囲の外にある。
    InvalidParameter(&'static str),
    /// 根を挟む区間の端で符号が変わらない。
    NoBracket(&'static str),
    /// 反復が収束しなかった。
    NoConvergence(&'static str),
}

impl fmt::Display for CelestialError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(msg) => write!(f, "invalid parameter: {msg}"),
            Self::NoBracket(msg) => write!(f, "no sign change for root bracket: {msg}"),
            Self::NoConvergence(msg) => write!(f, "did not converge: {msg}"),
        }
    }
}

impl std::error::Error for CelestialError {}
