//! Strings, membranes, plates, tubes, resonators and the sound of instruments.
//!
//! 担当カード：PH-17-011（定在波）、PH-17-012（共鳴）、PH-17-025（うなり）、
//! PH-17-033（ヘルムホルツ共鳴）、PH-17-035（弦振動）、PH-17-036（膜振動）、
//! PH-17-037（クラドニ図形）、PH-17-038（倍音）、PH-17-039（音色）。
//!
//! 依存は `echo-core` の型付き単位だけ。材料値（張力、密度、弾性係数）は
//! 関数の引数で受け取り、この crate は既定値を持たない。

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, N2, P1, P4, Z0};

pub mod membrane;
pub mod plate;
pub mod string;
pub mod tone;
pub mod tube;

mod linalg;

/// Linear density (kg m⁻¹). Terms: PH-17-035
pub type LinearDensity<T = f64> = Quantity<Dim<N1, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Areal density (kg m⁻²). Terms: PH-17-036
pub type AreaDensity<T = f64> = Quantity<Dim<N2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// Tension per unit length (N m⁻¹ = kg s⁻²). Terms: PH-17-036
pub type TensionPerLength<T = f64> = Quantity<Dim<Z0, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Bending rate κ = EI / μ (m⁴ s⁻²), the coefficient of y'''' in the stiff string. Terms: PH-17-035
pub type BendingRate<T = f64> = Quantity<Dim<P4, Z0, N2, Z0, Z0, Z0, Z0>, T>;

/// Errors from the instrument models.
///
/// Terms: PH-17-035
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InstrumentError {
    /// A mode index was zero; modes are numbered from 1.
    ModeZero,
    /// An input was outside the range where the model applies. The message names it.
    OutOfRange(&'static str),
}
