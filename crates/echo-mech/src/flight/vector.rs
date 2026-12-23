//! Small dimensioned 3-vector used by the flight module.
//!
//! The vector is generic over the component quantity, so `Vector3<Length>`,
//! `Vector3<Velocity>` and `Vector3<Force>` keep their SI dimensions at compile time.
//! Products and cross products rely on `echo_core::units::Quantity`'s dimension algebra.
//!
//! Terms: PH-03-006, PH-03-029, PH-03-031, PH-03-032

use core::ops::{Add, AddAssign, Div, Mul, Neg, Sub, SubAssign};

use echo_core::units::Quantity;

/// A three-component vector whose components carry a typed SI quantity.
///
/// Terms: PH-03-006, PH-03-029, PH-03-031, PH-03-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Vector3<Q> {
    /// x component.
    ///
    /// Terms: PH-03-006
    pub x: Q,
    /// y component.
    ///
    /// Terms: PH-03-006
    pub y: Q,
    /// z component.
    ///
    /// Terms: PH-03-006
    pub z: Q,
}

impl<Q> Vector3<Q> {
    /// Creates a vector from its three components.
    ///
    /// Terms: PH-03-006
    #[inline]
    pub const fn new(x: Q, y: Q, z: Q) -> Self {
        Self { x, y, z }
    }

    /// Applies `f` to each component, possibly changing its quantity type.
    ///
    /// Terms: PH-03-006
    pub fn map<U>(self, mut f: impl FnMut(Q) -> U) -> Vector3<U> {
        Vector3::new(f(self.x), f(self.y), f(self.z))
    }
}

impl<D> Vector3<Quantity<D>> {
    /// The zero vector for any dimensioned quantity with `f64` storage.
    ///
    /// Terms: PH-03-005
    #[inline]
    pub fn zero() -> Self {
        Self::new(Quantity::new(0.0), Quantity::new(0.0), Quantity::new(0.0))
    }
}

impl<Q: Copy> Vector3<Q> {
    /// Dot product; the output quantity is the product of the component quantities.
    ///
    /// Terms: PH-03-029
    pub fn dot<Q2, R>(self, other: Vector3<Q2>) -> R
    where
        Q: Mul<Q2, Output = R>,
        Q2: Copy,
        R: Add<R, Output = R>,
    {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Right-handed cross product; the output quantity is the product of the component quantities.
    ///
    /// Terms: PH-03-029, PH-03-031, PH-03-032
    pub fn cross<Q2, R>(self, other: Vector3<Q2>) -> Vector3<R>
    where
        Q: Mul<Q2, Output = R>,
        Q2: Copy,
        R: Sub<R, Output = R>,
    {
        Vector3::new(
            self.y * other.z - self.z * other.y,
            self.z * other.x - self.x * other.z,
            self.x * other.y - self.y * other.x,
        )
    }
}

impl<Q: Add<Output = Q>> Add for Vector3<Q> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self {
        Self::new(self.x + rhs.x, self.y + rhs.y, self.z + rhs.z)
    }
}

impl<Q: AddAssign> AddAssign for Vector3<Q> {
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
        self.z += rhs.z;
    }
}

impl<Q: Sub<Output = Q>> Sub for Vector3<Q> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self {
        Self::new(self.x - rhs.x, self.y - rhs.y, self.z - rhs.z)
    }
}

impl<Q: SubAssign> SubAssign for Vector3<Q> {
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
        self.z -= rhs.z;
    }
}

impl<Q: Neg<Output = Q>> Neg for Vector3<Q> {
    type Output = Self;

    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl<Q: Mul<f64, Output = Q>> Mul<f64> for Vector3<Q> {
    type Output = Self;

    fn mul(self, rhs: f64) -> Self {
        Self::new(self.x * rhs, self.y * rhs, self.z * rhs)
    }
}

impl<Q: Div<f64, Output = Q>> Div<f64> for Vector3<Q> {
    type Output = Self;

    fn div(self, rhs: f64) -> Self {
        Self::new(self.x / rhs, self.y / rhs, self.z / rhs)
    }
}
