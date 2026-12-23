//! Unit quaternions for rigid-body orientation.
//!
//! A unit quaternion `q = w + x i + y j + z k` rotates a body-frame vector `v` into the
//! world frame as `R(q) v`. The body's angular velocity `ω_b` (body frame) changes the
//! orientation by `q̇ = ½ q ⊗ (0, ω_b)`.
//!
//! Terms: PH-03-002, PH-03-008

use super::vec3::{Mat3, V3, norm};

/// Quaternion `w + x i + y j + z k`. Used as a rotation when its norm is one.
///
/// Terms: PH-03-002
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Quat {
    /// Scalar part.
    pub w: f64,
    /// `i` component.
    pub x: f64,
    /// `j` component.
    pub y: f64,
    /// `k` component.
    pub z: f64,
}

impl Quat {
    /// The identity rotation.
    ///
    /// Terms: PH-03-002
    pub const IDENTITY: Quat = Quat {
        w: 1.0,
        x: 0.0,
        y: 0.0,
        z: 0.0,
    };

    /// Rotation by `angle` (radians) about `axis` (need not be normalized).
    ///
    /// Terms: PH-03-002
    pub fn from_axis_angle(axis: V3, angle: f64) -> Quat {
        let n = norm(axis);
        let s = (0.5 * angle).sin() / n;
        Quat {
            w: (0.5 * angle).cos(),
            x: axis[0] * s,
            y: axis[1] * s,
            z: axis[2] * s,
        }
    }

    /// Hamilton product `self ⊗ o`.
    ///
    /// Terms: PH-03-002
    pub fn hamilton(self, o: Quat) -> Quat {
        Quat {
            w: self.w * o.w - self.x * o.x - self.y * o.y - self.z * o.z,
            x: self.w * o.x + self.x * o.w + self.y * o.z - self.z * o.y,
            y: self.w * o.y - self.x * o.z + self.y * o.w + self.z * o.x,
            z: self.w * o.z + self.x * o.y - self.y * o.x + self.z * o.w,
        }
    }

    /// Renormalizes to unit norm.
    ///
    /// Terms: PH-03-002
    pub fn normalized(self) -> Quat {
        let n = (self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z).sqrt();
        Quat {
            w: self.w / n,
            x: self.x / n,
            y: self.y / n,
            z: self.z / n,
        }
    }

    /// Rotation matrix `R(q)` mapping body-frame vectors to the world frame.
    ///
    /// Terms: PH-03-002
    pub fn to_matrix(self) -> Mat3 {
        let Quat { w, x, y, z } = self;
        [
            [
                1.0 - 2.0 * (y * y + z * z),
                2.0 * (x * y - w * z),
                2.0 * (x * z + w * y),
            ],
            [
                2.0 * (x * y + w * z),
                1.0 - 2.0 * (x * x + z * z),
                2.0 * (y * z - w * x),
            ],
            [
                2.0 * (x * z - w * y),
                2.0 * (y * z + w * x),
                1.0 - 2.0 * (x * x + y * y),
            ],
        ]
    }

    /// Rotates a vector: `R(q) v`.
    ///
    /// Terms: PH-03-002
    pub fn rotate(self, v: V3) -> V3 {
        super::vec3::mat_vec(&self.to_matrix(), v)
    }

    /// Time derivative `½ q ⊗ (0, ω_b)` for a body-frame angular velocity.
    ///
    /// Terms: PH-03-002, PH-03-010
    pub fn derivative(self, omega_body: V3) -> Quat {
        let p = Quat {
            w: 0.0,
            x: omega_body[0],
            y: omega_body[1],
            z: omega_body[2],
        };
        let h = self.hamilton(p);
        Quat {
            w: 0.5 * h.w,
            x: 0.5 * h.x,
            y: 0.5 * h.y,
            z: 0.5 * h.z,
        }
    }
}
