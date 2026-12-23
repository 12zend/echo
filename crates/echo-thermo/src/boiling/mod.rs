//! 沸騰と蒸発（PH-06-020・024・039・043）。
//!
//! - 核生成と臨界気泡：[`bubble`]（古典核生成の臨界半径と障壁、マイキッチほかの気泡成長）。
//! - 沸騰曲線と様式の遷移：[`correlations`] と [`curve`]（自然対流、ローゼナウの核沸騰、
//!   ズーバーの限界熱流束と最小熱流束、ブロムリーの膜沸騰、遷移沸騰の補間）。
//! - 蒸発：[`evaporation`]（静止空気中の液滴の d² 則、蒸発冷却、湿球温度）。
//!
//! 沸騰曲線の経験相関式の係数（1.25、0.95、0.62、0.4、0.09 など）は、リードのカードが
//! 「要確認」としているため、本文で確認していない（unverified）。呼び出し側が
//! [`correlations::BoilingConstants`] と [`correlations::HeatedSurface`] に値を渡す。
//! 既定の物理値はここに埋め込まない。
//!
//! Terms: PH-06-020, PH-06-024, PH-06-039, PH-06-043

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N3, P1, Z0};

pub mod bubble;
pub mod correlations;
pub mod curve;
pub mod evaporation;

use crate::water::WaterError;

/// Heat flux, W/m².
///
/// Terms: PH-06-043
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Heat transfer coefficient, W/(m² K).
///
/// Terms: PH-06-043
pub type HeatTransferCoefficient<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Volumetric thermal expansion coefficient, 1/K.
///
/// Terms: PH-06-043
pub type ExpansionCoefficient<T = f64> = Quantity<Dim<Z0, Z0, Z0, Z0, N1, Z0, Z0>, T>;

/// Errors returned by the boiling and evaporation functions.
///
/// Terms: PH-06-020, PH-06-024, PH-06-039, PH-06-043
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoilingError {
    /// A state or property lies outside the range of the equation.
    ///
    /// Terms: PH-06-020
    OutOfRange {
        /// Name of the quantity that was requested.
        quantity: &'static str,
        /// Short description of the violated bound.
        bound: &'static str,
    },
    /// A root search did not bracket a solution.
    ///
    /// Terms: PH-06-020
    NoBracket {
        /// Name of the quantity being solved for.
        quantity: &'static str,
    },
}

impl From<WaterError> for BoilingError {
    fn from(err: WaterError) -> Self {
        match err {
            WaterError::OutOfRange { quantity, bound } => {
                BoilingError::OutOfRange { quantity, bound }
            }
            WaterError::NoBracket { quantity } => BoilingError::NoBracket { quantity },
        }
    }
}

impl fmt::Display for BoilingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BoilingError::OutOfRange { quantity, bound } => {
                write!(f, "{quantity} is outside its validity range ({bound})")
            }
            BoilingError::NoBracket { quantity } => write!(f, "no bracket found for {quantity}"),
        }
    }
}

impl std::error::Error for BoilingError {}
