//! 潮汐、潮汐進化、円制限三体問題、平均運動共鳴。
//!
//! - [`force`]：潮汐力の厳密な重力差と一次近似（PH-03-033）
//! - [`equilibrium`]：平衡潮汐のポテンシャル・潮位・調和成分・大潮小潮（PH-18-004）
//! - [`evolution`]：一定の時間の遅れモデルによる自転と軌道の潮汐進化（PH-18-034）
//! - [`cr3bp`]：円制限三体問題のラグランジュ点・ヤコビ定数・安定性・軌道（PH-18-036, PH-18-037）
//! - [`resonance`]：平均運動共鳴の判定と共鳴角（PH-18-035）
//!
//! 角度はラジアン。距離・加速度・時間などは可能な範囲で `echo-core::units` の
//! 型付き単位を使う。円制限三体問題は、二天体の距離・全質量・角速度で
//! 正規化した無次元単位（G = M = d = n = 1）で扱う（カード PH-18-036 §3）。
//!
//! Terms: PH-18-004, PH-18-034, PH-18-035, PH-18-036, PH-18-037, PH-03-033

pub mod cr3bp;
pub mod equilibrium;
pub mod evolution;
pub mod force;
pub mod resonance;

use std::fmt;

/// 潮汐モジュールのエラー。
#[derive(Clone, Debug, PartialEq)]
pub enum TideError {
    /// 零距離（重力差の分母が 0 になる）または特異点。
    ZeroDistance,
    /// 引数が定義域の外にある。
    InvalidParameter(&'static str),
    /// 数値解が収束しなかった。
    NoConvergence,
}

impl fmt::Display for TideError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroDistance => write!(f, "zero distance or singular point"),
            Self::InvalidParameter(what) => write!(f, "invalid parameter: {what}"),
            Self::NoConvergence => write!(f, "numerical iteration did not converge"),
        }
    }
}

impl std::error::Error for TideError {}
