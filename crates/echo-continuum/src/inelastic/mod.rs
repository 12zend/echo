//! 非弾性の材料：粘弾性・塑性・くびれ・破壊（材料点と 1 次元）。
//!
//! - `viscoelasticity`: 一般化マクスウェル模型（プロニー級数）の 3 次元の材料点。
//! - `beam`: 繊維モデルによる弾塑性の梁の曲げと残留応力。
//! - `fracture`: 応力拡大係数、エネルギー解放率、K_Ic 判定、パリス則と S-N（Miner 則）。
//! - `necking`: コンシデールの条件と引張の最大荷重。
//! - `plasticity`: J2（フォン・ミーゼス）の弾塑性、等方硬化と移動硬化、戻し写像と整合接線。
//!
//! 物性値（弾性率、降伏応力、硬化則、緩和時間など）はすべて引数か構造体のフィールドで受け取る。
//! 数値は材料データ（`data/materials/`、未作成）から与える。
//!
//! Terms: PH-04-002 PH-04-003 PH-04-004 PH-04-005 PH-04-006 PH-04-007 PH-04-008
//! Terms: PH-04-010 PH-04-011 PH-04-029 PH-04-030

pub mod beam;
pub mod fracture;
pub mod necking;
pub mod plasticity;
pub mod viscoelasticity;

use std::fmt;

use echo_core::units::{Dimensionless, Pressure};

/// Errors returned by the inelastic material models.
///
/// Terms: PH-04-002
#[derive(Debug, Clone, PartialEq)]
pub enum InelasticError {
    /// A parameter is outside its physical domain (for example a negative modulus).
    InvalidParameter(&'static str),
    /// The input lies outside the validity range of the model.
    OutOfRange(&'static str),
    /// An iterative solver did not reach its tolerance.
    NoConvergence(&'static str),
}

impl fmt::Display for InelasticError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(what) => write!(f, "invalid parameter: {what}"),
            Self::OutOfRange(what) => write!(f, "outside the validity range: {what}"),
            Self::NoConvergence(what) => write!(f, "no convergence: {what}"),
        }
    }
}

impl std::error::Error for InelasticError {}

/// Result type of this module.
pub type Result<T> = std::result::Result<T, InelasticError>;

/// A symmetric 3×3 tensor with typed components (row-major, `[i][j]`).
///
/// Terms: PH-04-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SymTensor<Q>(pub [[Q; 3]; 3]);

/// Raw SI tensor used inside the models (strain dimensionless, stress in Pa).
pub(crate) type Raw3 = [[f64; 3]; 3];

pub(crate) const RAW_ZERO: Raw3 = [[0.0; 3]; 3];

/// Converts a typed strain tensor to raw values.
pub(crate) fn raw_strain(t: &SymTensor<Dimensionless>) -> Raw3 {
    std::array::from_fn(|i| std::array::from_fn(|j| t.0[i][j].value()))
}

/// Wraps raw dimensionless values as a typed strain tensor.
pub(crate) fn typed_strain(r: &Raw3) -> SymTensor<Dimensionless> {
    SymTensor(std::array::from_fn(|i| {
        std::array::from_fn(|j| Dimensionless::new(r[i][j]))
    }))
}

/// Wraps raw Pa values as a typed stress tensor.
pub(crate) fn typed_stress(r: &Raw3) -> SymTensor<Pressure> {
    SymTensor(std::array::from_fn(|i| {
        std::array::from_fn(|j| Pressure::new(r[i][j]))
    }))
}

pub(crate) fn zip_map(a: &Raw3, b: &Raw3, f: impl Fn(f64, f64) -> f64) -> Raw3 {
    std::array::from_fn(|i| std::array::from_fn(|j| f(a[i][j], b[i][j])))
}

pub(crate) fn scale(a: &Raw3, s: f64) -> Raw3 {
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] * s))
}

pub(crate) fn add(a: &Raw3, b: &Raw3) -> Raw3 {
    zip_map(a, b, |x, y| x + y)
}

pub(crate) fn sub(a: &Raw3, b: &Raw3) -> Raw3 {
    zip_map(a, b, |x, y| x - y)
}

pub(crate) fn trace(a: &Raw3) -> f64 {
    a[0][0] + a[1][1] + a[2][2]
}

/// Deviatoric part `a - tr(a)/3 I`.
pub(crate) fn dev(a: &Raw3) -> Raw3 {
    let m = trace(a) / 3.0;
    std::array::from_fn(|i| std::array::from_fn(|j| a[i][j] - if i == j { m } else { 0.0 }))
}

/// Double contraction `a : b`.
/// Double contraction `a : b`.
pub(crate) fn dot(a: &Raw3, b: &Raw3) -> f64 {
    a.iter()
        .flatten()
        .zip(b.iter().flatten())
        .map(|(x, y)| x * y)
        .sum()
}

pub(crate) fn norm(a: &Raw3) -> f64 {
    dot(a, a).sqrt()
}

pub(crate) fn identity() -> Raw3 {
    std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deviatoric_part_is_traceless_and_idempotent() {
        let a: Raw3 = [[1.0, 2.0, 0.5], [2.0, -3.0, 0.1], [0.5, 0.1, 4.0]];
        let d = dev(&a);
        assert!(trace(&d).abs() < 1e-14);
        let diff = sub(&dev(&d), &d);
        assert!(diff.iter().flatten().all(|x| x.abs() < 1e-14));
    }

    #[test]
    fn typed_roundtrip_keeps_values() {
        let r: Raw3 = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]];
        assert_eq!(raw_strain(&typed_strain(&r)), r);
    }
}
