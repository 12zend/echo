//! Pinhole camera.
//!
//! Terms: PH-08-001

use echo_core::math::Vec3;

use crate::geometry::Ray;

/// Pinhole camera with a vertical field of view.
///
/// Terms: PH-08-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    eye: Vec3<f64>,
    forward: Vec3<f64>,
    right: Vec3<f64>,
    up: Vec3<f64>,
    tan_half_vfov: f64,
}

impl Camera {
    /// Camera at `eye` looking at `target`, with vertical field of view `vfov_rad` (radians).
    ///
    /// `up_hint` only fixes the roll; it must not be parallel to the view direction.
    ///
    /// Terms: PH-08-001
    pub fn look_at(eye: Vec3<f64>, target: Vec3<f64>, up_hint: Vec3<f64>, vfov_rad: f64) -> Self {
        let forward = (target - eye).normalized();
        let right = forward.cross(up_hint).normalized();
        let up = right.cross(forward);
        Self {
            eye,
            forward,
            right,
            up,
            tan_half_vfov: (0.5 * vfov_rad).tan(),
        }
    }

    /// Primary ray through the point `(x, y)` of a `width x height` image, where `(x, y)` is in
    /// pixel units with `(0, 0)` at the top-left corner.
    ///
    /// Terms: PH-08-001
    pub fn primary_ray(&self, x: f64, y: f64, width: usize, height: usize) -> Ray {
        let aspect = width as f64 / height as f64;
        let s = (2.0 * x / width as f64 - 1.0) * self.tan_half_vfov * aspect;
        let t = (1.0 - 2.0 * y / height as f64) * self.tan_half_vfov;
        let dir = self.forward + self.right * s + self.up * t;
        Ray::new(self.eye, dir)
    }
}
