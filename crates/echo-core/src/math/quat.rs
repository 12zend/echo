use super::{Mat3, Real, Vec3};
use core::ops::{Add, Mul, Neg};

/// Quaternion `w + xi + yj + zk`, scalar-first, Hamilton convention.
///
/// Rotation quaternions are unit length. `q1 * q2` applies `q2` first, then `q1`,
/// so that `Mat3::from_quat(q1 * q2) == Mat3::from_quat(q1) * Mat3::from_quat(q2)`.
///
/// Terms: PH-01-002
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Quat<T> {
    /// Scalar part.
    pub w: T,
    /// i component.
    pub x: T,
    /// j component.
    pub y: T,
    /// k component.
    pub z: T,
}

impl<T: Real> Quat<T> {
    /// Creates a quaternion from components (not normalized).
    pub fn new(w: T, x: T, y: T, z: T) -> Self {
        Self { w, x, y, z }
    }

    /// The identity rotation.
    pub fn identity() -> Self {
        Self::new(T::ONE, T::ZERO, T::ZERO, T::ZERO)
    }

    /// Rotation by `angle_rad` (radians, right-hand rule) about `axis`.
    /// The axis is normalized internally and must be non-zero.
    pub fn from_axis_angle(axis: Vec3<T>, angle_rad: T) -> Self {
        let a = axis.normalized();
        let half = angle_rad * T::from_f64(0.5);
        let s = half.sin();
        Self::new(half.cos(), a.x * s, a.y * s, a.z * s)
    }

    /// Four-dimensional dot product.
    pub fn dot(self, o: Self) -> T {
        self.w * o.w + self.x * o.x + self.y * o.y + self.z * o.z
    }

    /// Euclidean norm.
    pub fn norm(self) -> T {
        self.dot(self).sqrt()
    }

    /// Scales to unit length.
    pub fn normalized(self) -> Self {
        self * (T::ONE / self.norm())
    }

    /// Conjugate `w - xi - yj - zk`. For unit quaternions this is the inverse rotation.
    pub fn conjugate(self) -> Self {
        Self::new(self.w, -self.x, -self.y, -self.z)
    }

    /// Multiplicative inverse (`conjugate / norm²`); equals `conjugate` for unit quaternions.
    pub fn inverse(self) -> Self {
        self.conjugate() * (T::ONE / self.dot(self))
    }

    /// Rotates a vector by this unit quaternion, without building a matrix.
    pub fn rotate(self, v: Vec3<T>) -> Vec3<T> {
        let u = Vec3::new(self.x, self.y, self.z);
        let t = u.cross(v) * T::from_f64(2.0);
        v + t * self.w + u.cross(t)
    }

    /// Extracts a unit quaternion from a rotation matrix (Shepperd's method).
    /// The result is canonicalised to `w >= 0`; `q` and `-q` represent the same rotation.
    pub fn from_mat3(m: Mat3<T>) -> Self {
        let r = m.rows;
        let one = T::ONE;
        let two = T::from_f64(2.0);
        let quarter = T::from_f64(0.25);
        let trace = r[0][0] + r[1][1] + r[2][2];
        let q = if trace > T::ZERO {
            let s = (trace + one).sqrt() * two;
            Self::new(
                quarter * s,
                (r[2][1] - r[1][2]) / s,
                (r[0][2] - r[2][0]) / s,
                (r[1][0] - r[0][1]) / s,
            )
        } else if r[0][0] > r[1][1] && r[0][0] > r[2][2] {
            let s = (one + r[0][0] - r[1][1] - r[2][2]).sqrt() * two;
            Self::new(
                (r[2][1] - r[1][2]) / s,
                quarter * s,
                (r[0][1] + r[1][0]) / s,
                (r[0][2] + r[2][0]) / s,
            )
        } else if r[1][1] > r[2][2] {
            let s = (one + r[1][1] - r[0][0] - r[2][2]).sqrt() * two;
            Self::new(
                (r[0][2] - r[2][0]) / s,
                (r[0][1] + r[1][0]) / s,
                quarter * s,
                (r[1][2] + r[2][1]) / s,
            )
        } else {
            let s = (one + r[2][2] - r[0][0] - r[1][1]).sqrt() * two;
            Self::new(
                (r[1][0] - r[0][1]) / s,
                (r[0][2] + r[2][0]) / s,
                (r[1][2] + r[2][1]) / s,
                quarter * s,
            )
        };
        let q = q.normalized();
        if q.w < T::ZERO { -q } else { q }
    }

    /// Spherical linear interpolation between unit quaternions `a` and `b`, `t` in `[0, 1]`.
    /// Takes the shorter arc. Falls back to normalized lerp when the two are nearly parallel.
    pub fn slerp(a: Self, b: Self, t: T) -> Self {
        let d0 = a.dot(b);
        let (d, b) = if d0 < T::ZERO { (-d0, -b) } else { (d0, b) };
        if d > T::from_f64(0.9995) {
            return (a * (T::ONE - t) + b * t).normalized();
        }
        let theta = d.acos();
        let s = theta.sin();
        let wa = ((T::ONE - t) * theta).sin() / s;
        let wb = (t * theta).sin() / s;
        (a * wa + b * wb).normalized()
    }

    /// Converts the components to another precision via `f64`.
    pub fn cast<U: Real>(self) -> Quat<U> {
        Quat::new(
            U::from_f64(self.w.to_f64()),
            U::from_f64(self.x.to_f64()),
            U::from_f64(self.y.to_f64()),
            U::from_f64(self.z.to_f64()),
        )
    }
}

impl<T: Real> Mul for Quat<T> {
    type Output = Self;
    /// Hamilton product.
    fn mul(self, b: Self) -> Self {
        let a = self;
        Self::new(
            a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        )
    }
}

impl<T: Real> Mul<T> for Quat<T> {
    type Output = Self;
    fn mul(self, s: T) -> Self {
        Self::new(self.w * s, self.x * s, self.y * s, self.z * s)
    }
}

impl<T: Real> Add for Quat<T> {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.w + o.w, self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl<T: Real> Neg for Quat<T> {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.w, -self.x, -self.y, -self.z)
    }
}
