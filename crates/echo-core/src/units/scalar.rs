//! Numeric scalar abstraction backing [`Quantity`](super::Quantity).

use core::fmt::Debug;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

/// Floating-point scalar type that stores the numeric value of a quantity.
///
/// Implemented for `f64` (reference precision, the default) and `f32` (fast path).
///
/// Terms: PH-01-040
pub trait Scalar:
    Copy
    + Debug
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + Neg<Output = Self>
    + AddAssign
    + SubAssign
    + Send
    + Sync
    + 'static
{
    /// Converts an `f64` constant into this scalar type (rounded when the type is `f32`).
    fn from_f64(v: f64) -> Self;

    /// Widens this scalar to `f64`.
    fn to_f64(self) -> f64;
}

macro_rules! impl_scalar {
    ($($t:ty),* $(,)?) => {
        $(
            impl Scalar for $t {
                #[inline]
                fn from_f64(v: f64) -> Self {
                    v as $t
                }

                #[inline]
                fn to_f64(self) -> f64 {
                    self as f64
                }
            }
        )*
    };
}

impl_scalar!(f32, f64);
