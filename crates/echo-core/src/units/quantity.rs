//! `Quantity`: a numeric value tagged with a compile-time SI dimension.

use core::cmp::Ordering;
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use typenum::{Diff, Sum};

use super::{Dim, Scalar};

/// A physical quantity: a value in SI base units tagged with dimension `D`.
///
/// `D` is normally a [`Dim`] and `T` a [`Scalar`] (`f64` by default).
/// The stored value is always expressed in SI units. Use `Quantity::new` to
/// create one from an SI value and `Quantity::value` to read it back.
///
/// Operations follow dimensional analysis:
/// - `+`, `-`, `+=`, `-=`, `==`, `<` etc. require both operands to have the same `D`.
/// - `*` and `/` between quantities combine the exponents with `typenum::Sum` and `typenum::Diff`.
/// - `*` and `/` with a bare scalar `T` keep the dimension.
///
/// ```
/// use echo_core::units::{Length, Time, Velocity};
///
/// let v: Velocity = Length::new(10.0) / Time::new(2.0);
/// assert_eq!(v.value(), 5.0);
/// ```
///
/// Terms: PH-01-040, PH-01-047
#[repr(transparent)]
pub struct Quantity<D, T = f64> {
    value: T,
    _dim: PhantomData<D>,
}

impl<D, T> Quantity<D, T> {
    /// Creates a quantity from a value expressed in SI units.
    ///
    /// Terms: PH-01-040
    #[inline]
    pub const fn new(value: T) -> Self {
        Self {
            value,
            _dim: PhantomData,
        }
    }

    /// Returns the value expressed in SI units.
    ///
    /// Terms: PH-01-040
    #[inline]
    pub fn value(self) -> T {
        self.value
    }
}

// Manual impls avoid requiring `D: Clone` / `D: Copy` / `D: Debug` on the dimension marker.

impl<D, T: Copy> Clone for Quantity<D, T> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<D, T: Copy> Copy for Quantity<D, T> {}

impl<D, T: PartialEq> PartialEq for Quantity<D, T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.value == other.value
    }
}

impl<D, T: PartialOrd> PartialOrd for Quantity<D, T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        self.value.partial_cmp(&other.value)
    }
}

impl<D, T: fmt::Debug> fmt::Debug for Quantity<D, T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        // The dimension is a type-level marker and is not printed; the SI value is.
        fmt::Debug::fmt(&self.value, f)
    }
}

// Same-dimension additive operations.

impl<D, T: Scalar> Add for Quantity<D, T> {
    type Output = Self;

    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.value + rhs.value)
    }
}

impl<D, T: Scalar> Sub for Quantity<D, T> {
    type Output = Self;

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.value - rhs.value)
    }
}

impl<D, T: Scalar> Neg for Quantity<D, T> {
    type Output = Self;

    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.value)
    }
}

impl<D, T: Scalar> AddAssign for Quantity<D, T> {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.value += rhs.value;
    }
}

impl<D, T: Scalar> SubAssign for Quantity<D, T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.value -= rhs.value;
    }
}

// Scalar multiplication and division keep the dimension.

impl<D, T: Scalar> Mul<T> for Quantity<D, T> {
    type Output = Self;

    #[inline]
    fn mul(self, k: T) -> Self {
        Self::new(self.value * k)
    }
}

impl<D, T: Scalar> Div<T> for Quantity<D, T> {
    type Output = Self;

    #[inline]
    fn div(self, k: T) -> Self {
        Self::new(self.value / k)
    }
}

// Dimensional products and quotients.

impl<L1, M1, Ti1, I1, Th1, N1, J1, L2, M2, Ti2, I2, Th2, N2, J2, T>
    Mul<Quantity<Dim<L2, M2, Ti2, I2, Th2, N2, J2>, T>>
    for Quantity<Dim<L1, M1, Ti1, I1, Th1, N1, J1>, T>
where
    L1: Add<L2>,
    M1: Add<M2>,
    Ti1: Add<Ti2>,
    I1: Add<I2>,
    Th1: Add<Th2>,
    N1: Add<N2>,
    J1: Add<J2>,
    T: Scalar,
{
    type Output = Quantity<
        Dim<
            Sum<L1, L2>,
            Sum<M1, M2>,
            Sum<Ti1, Ti2>,
            Sum<I1, I2>,
            Sum<Th1, Th2>,
            Sum<N1, N2>,
            Sum<J1, J2>,
        >,
        T,
    >;

    #[inline]
    fn mul(self, rhs: Quantity<Dim<L2, M2, Ti2, I2, Th2, N2, J2>, T>) -> Self::Output {
        Quantity::new(self.value * rhs.value)
    }
}

impl<L1, M1, Ti1, I1, Th1, N1, J1, L2, M2, Ti2, I2, Th2, N2, J2, T>
    Div<Quantity<Dim<L2, M2, Ti2, I2, Th2, N2, J2>, T>>
    for Quantity<Dim<L1, M1, Ti1, I1, Th1, N1, J1>, T>
where
    L1: Sub<L2>,
    M1: Sub<M2>,
    Ti1: Sub<Ti2>,
    I1: Sub<I2>,
    Th1: Sub<Th2>,
    N1: Sub<N2>,
    J1: Sub<J2>,
    T: Scalar,
{
    type Output = Quantity<
        Dim<
            Diff<L1, L2>,
            Diff<M1, M2>,
            Diff<Ti1, Ti2>,
            Diff<I1, I2>,
            Diff<Th1, Th2>,
            Diff<N1, N2>,
            Diff<J1, J2>,
        >,
        T,
    >;

    #[inline]
    fn div(self, rhs: Quantity<Dim<L2, M2, Ti2, I2, Th2, N2, J2>, T>) -> Self::Output {
        Quantity::new(self.value / rhs.value)
    }
}
