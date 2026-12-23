//! 熱電効果（PH-06-033・034・035）。
//!
//! - 線形の Onsager 輸送：[`transport`]。`J = σ(E − S ∇T)`、
//!   `q = Π J − κ ∇T`、Kelvin 関係 `Π = S T`、Thomson 係数 `τ = T dS/dT`。
//! - ゼーベック効果（PH-06-034）：開回路の起電力 `ΔV = ∫ (S_A − S_B) dT`。
//! - ペルチェ効果（PH-06-035）：接合部の熱流 `Q̇ = Π I`。
//! - 1 次元の熱電素子：[`element`]。定物性の定常温度分布（ジュール熱と熱伝導）、
//!   冷却性能と最大温度差 `½ Z T_c²`、冷却側が断熱の温度分布（`q = 0` の極限）。
//!
//! 材料係数（S、σ、κ）は呼び出し側が渡す。市販材料の既定値は持たない。
//!
//! Terms: PH-06-033, PH-06-034, PH-06-035

use core::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, Z0};

pub mod element;
pub mod transport;

/// Electric potential, V.
///
/// Terms: PH-06-033
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Seebeck coefficient, V/K.
///
/// Terms: PH-06-034
pub type SeebeckCoefficient<T = f64> = Quantity<Dim<P2, P1, N3, N1, N1, Z0, Z0>, T>;

/// Temperature derivative of the Seebeck coefficient, V/K².
///
/// Terms: PH-06-035
pub type SeebeckDerivative<T = f64> = Quantity<Dim<P2, P1, N3, N1, N2, Z0, Z0>, T>;

/// Electrical conductivity, S/m.
///
/// Terms: PH-06-033
pub type ElectricalConductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;

/// Thermal conductivity, W/(m K).
///
/// Terms: PH-06-033
pub type ThermalConductivity<T = f64> = Quantity<Dim<P1, P1, N3, Z0, N1, Z0, Z0>, T>;

/// Current density, A/m².
///
/// Terms: PH-06-033
pub type CurrentDensity<T = f64> = Quantity<Dim<N2, Z0, Z0, P1, Z0, Z0, Z0>, T>;

/// Electric field, V/m.
///
/// Terms: PH-06-033
pub type ElectricField<T = f64> = Quantity<Dim<P1, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Temperature gradient, K/m.
///
/// Terms: PH-06-033
pub type TemperatureGradient<T = f64> = Quantity<Dim<N1, Z0, Z0, Z0, P1, Z0, Z0>, T>;

/// Heat flux (magnitude in the +x direction), W/m².
///
/// Terms: PH-06-033
pub type HeatFlux<T = f64> = Quantity<Dim<Z0, P1, N3, Z0, Z0, Z0, Z0>, T>;

/// Errors returned by the thermoelectric functions.
///
/// Terms: PH-06-033
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThermoelectricError {
    /// A state or coefficient lies outside its validity range.
    ///
    /// Terms: PH-06-033
    OutOfRange {
        /// Name of the quantity.
        quantity: &'static str,
        /// Short description of the violated bound.
        bound: &'static str,
    },
}

impl fmt::Display for ThermoelectricError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ThermoelectricError::OutOfRange { quantity, bound } => {
                write!(f, "{quantity} is outside its validity range ({bound})")
            }
        }
    }
}

impl std::error::Error for ThermoelectricError {}

pub(crate) fn require_positive(
    value: f64,
    quantity: &'static str,
) -> Result<(), ThermoelectricError> {
    if value.is_nan() || value <= 0.0 {
        return Err(ThermoelectricError::OutOfRange {
            quantity,
            bound: "value > 0",
        });
    }
    Ok(())
}
