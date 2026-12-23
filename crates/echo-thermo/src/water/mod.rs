//! 水と氷の熱物性（IAPWS の基準式）。
//!
//! - 液体の水：IAPWS-IF97 の領域 1（R7-97(2012)）。密度、定圧比熱、エンタルピー、
//!   エントロピー、内部エネルギー、ギブズ自由エネルギー（[`liquid`]）。
//! - 氷 Ih：IAPWS R10-06(2009)。同じ量（[`ice`]）。
//! - 融解：両者のギブズ自由エネルギーが等しい温度として解く。融解の潜熱は同じ温度・
//!   圧力での 2 つのエンタルピーの差（[`phase`]）。
//! - 輸送：表面張力（R1-76(2014)）、粘度（R12-08(2008)）、熱伝導率（R15-11(2011)）。
//!   粘度と熱伝導率の臨界増大項は実装していない。範囲外はエラーを返す（[`transport`]）。
//!
//! 基準状態：三重点で飽和液体の u = s = 0（IF97 の約束）。氷は IAPWS-95 の基準状態を
//! 使う。両者の三重点での g の差は、[`phase`] が定数として差し引いて揃える。
//!
//! 係数と出典は `coefficients` モジュール（生成物）と `data/thermo/water/` にある。
//!
//! Terms: PH-06-008, PH-06-009, PH-06-019, PH-06-054

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, Z0};

pub mod ice;
pub mod liquid;
pub mod meltsub;
pub mod phase;
pub mod saturation;
pub mod transport;
pub mod vapor;

mod coefficients;

/// Triple-point temperature of water, K (IAPWS, ITS-90).
///
/// Terms: PH-06-019
pub const TRIPLE_POINT_T_K: f64 = 273.16;

/// Triple-point pressure of water, Pa (IAPWS R10-06(2009), Table 1).
///
/// Terms: PH-06-019
pub const TRIPLE_POINT_P_PA: f64 = 611.657;

/// Normal pressure p0 = 101 325 Pa (IAPWS R10-06(2009), Table 1).
///
/// Terms: PH-06-019
pub const NORMAL_PRESSURE_PA: f64 = 101_325.0;

/// Specific energy, J/kg.
///
/// Terms: PH-06-008
pub type SpecificEnergy<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Specific heat capacity and specific entropy, J/(kg K).
///
/// Terms: PH-06-008
pub type SpecificHeat<T = f64> = Quantity<Dim<P2, Z0, N2, Z0, N1, Z0, Z0>, T>;

/// Thermal conductivity, W/(m K).
///
/// Terms: PH-06-002
pub type Conductivity<T = f64> = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Dynamic viscosity, Pa s.
///
/// Terms: PH-05-001
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Surface tension, N/m.
///
/// Terms: PH-06-054
pub type SurfaceTension<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Errors returned by the water property functions.
///
/// Terms: PH-06-019
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaterError {
    /// The state lies outside the validity range of the requested equation.
    ///
    /// Terms: PH-06-019
    OutOfRange {
        /// Name of the property that was requested.
        quantity: &'static str,
        /// Short description of the violated bound.
        bound: &'static str,
    },
    /// A root search did not bracket a solution.
    ///
    /// Terms: PH-06-019
    NoBracket {
        /// Name of the quantity being solved for.
        quantity: &'static str,
    },
}

impl core::fmt::Display for WaterError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            WaterError::OutOfRange { quantity, bound } => {
                write!(f, "{quantity} is outside its validity range ({bound})")
            }
            WaterError::NoBracket { quantity } => write!(f, "no bracket found for {quantity}"),
        }
    }
}

impl std::error::Error for WaterError {}
