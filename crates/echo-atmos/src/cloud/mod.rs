//! Cloud droplets: Köhler activation, diffusional growth, collision-coalescence and
//! a parcel model that couples adiabatic ascent with condensation.
//!
//! 担当: PH-09-013（対流雲形成、パーセル）、PH-09-014（雲凝結核、Köhler）、
//! PH-09-015（雲粒成長）、PH-09-018（雨滴合体、確率的併合）。
//!
//! 公開 API は `echo-core::units` の型付き単位を使う。内部の積分は `f64`（SI）で行い、
//! 境界で型に戻す。物性値は [`CloudConstants`] の構造体で受け取り、出典は各フィールドに書く。
//!
//! Terms: PH-09-013, PH-09-014, PH-09-015, PH-09-018

use std::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N3, Z0};

pub mod coalescence;
pub mod constants;
pub mod growth;
pub mod kohler;
pub mod parcel;
pub mod summary;

pub use constants::CloudConstants;
pub use kohler::{CriticalPoint, KohlerCurve};

/// Number density (m⁻³).
pub type NumberDensity = Quantity<Dim<N3, Z0, Z0, Z0, Z0, Z0, Z0>>;

/// True when `x` is NaN or not strictly positive. NaN is rejected, as `!(x > 0.0)` would
/// reject it.
pub(crate) fn not_positive(x: f64) -> bool {
    x.is_nan() || x <= 0.0
}

/// True when `x` is NaN or negative.
pub(crate) fn negative(x: f64) -> bool {
    x.is_nan() || x < 0.0
}

/// True when `x` is NaN or `x <= bound` (the value does not lie strictly above `bound`).
pub(crate) fn not_above(x: f64, bound: f64) -> bool {
    x.is_nan() || x <= bound
}

/// Errors for the cloud models. Outside their range of validity the models return these
/// instead of a silent value.
#[derive(Debug, Clone, PartialEq)]
pub enum CloudError {
    /// A quantity that must be strictly positive was not.
    NonPositive {
        /// Name of the quantity.
        quantity: &'static str,
    },
    /// A quantity is outside the range where the model applies.
    OutOfRange {
        /// Name of the quantity.
        quantity: &'static str,
        /// Why the value is rejected.
        detail: &'static str,
    },
    /// The Köhler curve has no interior maximum (for example κ = 0).
    NoCriticalPoint,
}

impl fmt::Display for CloudError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonPositive { quantity } => write!(f, "{quantity} must be strictly positive"),
            Self::OutOfRange { quantity, detail } => {
                write!(f, "{quantity} is out of range: {detail}")
            }
            Self::NoCriticalPoint => write!(f, "the Köhler curve has no critical point"),
        }
    }
}

impl std::error::Error for CloudError {}
