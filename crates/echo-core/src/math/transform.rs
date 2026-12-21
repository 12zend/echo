use super::{Quat, Real, Vec3};
use core::ops::Mul;

/// Rigid transform `x ↦ R x + t` (rotation, then translation).
///
/// `a * b` is the composition that applies `b` first, then `a`.
///
/// Terms: PH-01-002
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigidTransform<T> {
    /// Unit rotation.
    pub rotation: Quat<T>,
    /// Translation (metres, SI).
    pub translation: Vec3<T>,
}

impl<T: Real> RigidTransform<T> {
    /// Creates a transform from a rotation and a translation.
    pub fn new(rotation: Quat<T>, translation: Vec3<T>) -> Self {
        Self {
            rotation,
            translation,
        }
    }

    /// The identity transform.
    pub fn identity() -> Self {
        Self::new(Quat::identity(), Vec3::zero())
    }

    /// Pure translation.
    pub fn from_translation(translation: Vec3<T>) -> Self {
        Self::new(Quat::identity(), translation)
    }

    /// Pure rotation.
    pub fn from_rotation(rotation: Quat<T>) -> Self {
        Self::new(rotation, Vec3::zero())
    }

    /// Transforms a point (rotation and translation).
    pub fn apply_point(self, p: Vec3<T>) -> Vec3<T> {
        self.rotation.rotate(p) + self.translation
    }

    /// Transforms a direction (rotation only).
    pub fn apply_vector(self, v: Vec3<T>) -> Vec3<T> {
        self.rotation.rotate(v)
    }

    /// Inverse transform: `x ↦ R⁻¹ (x − t)`.
    pub fn inverse(self) -> Self {
        let r_inv = self.rotation.inverse();
        Self::new(r_inv, -r_inv.rotate(self.translation))
    }

    /// Converts the components to another precision via `f64`.
    pub fn cast<U: Real>(self) -> RigidTransform<U> {
        RigidTransform::new(self.rotation.cast(), self.translation.cast())
    }
}

impl<T: Real> Mul for RigidTransform<T> {
    type Output = Self;
    /// Composition: `(a * b).apply_point(p) == a.apply_point(b.apply_point(p))`.
    fn mul(self, b: Self) -> Self {
        let a = self;
        Self::new(
            a.rotation * b.rotation,
            a.rotation.rotate(b.translation) + a.translation,
        )
    }
}
