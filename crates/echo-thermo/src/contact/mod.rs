//! 接触熱抵抗（PH-06-038）。
//!
//! - 真実接触面と接触熱コンダクタンス：[`resistance`]。
//!   カードの T1（Cooper–Mikic–Yovanovich 1969 型）
//!   `h_c = C k_s (m/σ) (P/H_c)^n`。本実装では `C`、`n`、`m`、`σ`、`H_c` を
//!   呼び出し側が渡す（カードが係数・版を要確認としているため、数値は
//!   unverified として扱う）。また真実接触面積率 `P/H_c`（塑性接触の近似）と
//!   接触点の半径を与える。
//! - 1 次元の接触界面を含む 2 物体の伝熱：[`transient`]。定常の複合壁の解析解と、
//!   接触コンダクタンスを界面の面抵抗として入れた Crank–Nicolson の有限体積。
//!
//! Terms: PH-06-038

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

pub mod resistance;
pub mod transient;

/// Thermal conductivity, W/(m K).
///
/// Terms: PH-06-038
pub type Conductivity<T = f64> = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Specific heat capacity, J/(kg K).
///
/// Terms: PH-06-038
pub type SpecificHeat<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, T>;

/// Contact heat-transfer coefficient, W/(m² K).
///
/// Terms: PH-06-038
pub type HeatTransferCoefficient<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Heat flux, W/m².
///
/// Terms: PH-06-038
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Errors returned by the contact-resistance functions.
///
/// Terms: PH-06-038
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactError {
    /// A state or material property lies outside its validity range.
    ///
    /// Terms: PH-06-038
    OutOfRange {
        /// Name of the quantity.
        quantity: &'static str,
        /// Short description of the violated bound.
        bound: &'static str,
    },
    /// A linear system or root search was singular or unbracketed.
    ///
    /// Terms: PH-06-038
    NoSolution {
        /// Name of the quantity or system.
        quantity: &'static str,
    },
}

impl fmt::Display for ContactError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ContactError::OutOfRange { quantity, bound } => {
                write!(f, "{quantity} is outside its validity range ({bound})")
            }
            ContactError::NoSolution { quantity } => write!(f, "no solution for {quantity}"),
        }
    }
}

impl std::error::Error for ContactError {}

pub(crate) fn require_positive(value: f64, quantity: &'static str) -> Result<(), ContactError> {
    if value.is_nan() || value <= 0.0 {
        return Err(ContactError::OutOfRange {
            quantity,
            bound: "value > 0",
        });
    }
    Ok(())
}
