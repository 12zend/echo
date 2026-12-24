//! Rigid plate motion on a sphere: Euler poles, `v = omega x r`, and boundary types.
//!
//! Terms: PH-13-001

use echo_core::units::{Length, Velocity};

/// Unit vector on the unit sphere from longitude and latitude in radians.
///
/// Terms: PH-13-001
pub fn unit_vector(lon: f64, lat: f64) -> [f64; 3] {
    let (sl, cl) = lat.sin_cos();
    let (so, co) = lon.sin_cos();
    [sl * co, sl * so, cl]
}

/// An Euler pole: position on the sphere and angular speed.
///
/// Terms: PH-13-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EulerPole {
    /// Longitude of the pole (rad).
    pub lon: f64,
    /// Latitude of the pole (rad).
    pub lat: f64,
    /// Angular speed (rad s^-1).
    pub omega: f64,
}

impl EulerPole {
    /// Angular velocity vector `omega` (rad s^-1) from the pole position and speed.
    ///
    /// Terms: PH-13-001
    pub fn omega_vector(&self) -> [f64; 3] {
        let axis = unit_vector(self.lon, self.lat);
        [
            axis[0] * self.omega,
            axis[1] * self.omega,
            axis[2] * self.omega,
        ]
    }
}

/// Cross product of two 3-vectors.
///
/// Terms: PH-13-001
pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Surface velocity vector `omega x r` at (lon, lat); components in m s^-1.
///
/// Terms: PH-13-001
pub fn surface_velocity(
    omega_rad_s: [f64; 3],
    radius: Length,
    lon: f64,
    lat: f64,
) -> [Velocity; 3] {
    let axis = unit_vector(lon, lat);
    let r = [
        axis[0] * radius.value(),
        axis[1] * radius.value(),
        axis[2] * radius.value(),
    ];
    let v = cross(omega_rad_s, r);
    [
        Velocity::new(v[0]),
        Velocity::new(v[1]),
        Velocity::new(v[2]),
    ]
}

/// Surface speed at (lon, lat) for one Euler pole, `|omega x r|`.
///
/// Terms: PH-13-001
pub fn surface_speed(pole: EulerPole, radius: Length, lon: f64, lat: f64) -> Velocity {
    let omega = pole.omega_vector();
    let v = surface_velocity(omega, radius, lon, lat);
    let speed = (v[0].value().powi(2) + v[1].value().powi(2) + v[2].value().powi(2)).sqrt();
    Velocity::new(speed)
}

/// Relative surface velocity vector of plate B with respect to plate A.
///
/// Terms: PH-13-001
pub fn relative_velocity(
    omega_a_rad_s: [f64; 3],
    omega_b_rad_s: [f64; 3],
    radius: Length,
    lon: f64,
    lat: f64,
) -> [Velocity; 3] {
    let va = surface_velocity(omega_a_rad_s, radius, lon, lat);
    let vb = surface_velocity(omega_b_rad_s, radius, lon, lat);
    [
        Velocity::new(vb[0].value() - va[0].value()),
        Velocity::new(vb[1].value() - va[1].value()),
        Velocity::new(vb[2].value() - va[2].value()),
    ]
}

/// Kind of plate boundary from the relative velocity across it.
///
/// Terms: PH-13-001
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BoundaryKind {
    /// Plates move apart across the boundary (ridge).
    Divergent,
    /// Plates move together across the boundary (subduction or collision).
    Convergent,
    /// Relative motion is predominantly along the boundary (transform fault).
    Transform,
}

/// Classifies a boundary from the relative velocity and the boundary normal.
///
/// `boundary_normal` is a unit vector tangent to the sphere pointing from the first
/// plate to the second; positive normal speed is divergence. When the normal
/// component is at most `transform_fraction` of the tangential component the
/// boundary is classified as transform. That threshold only avoids sign flips
/// exactly at a transform boundary and has no other physical effect.
///
/// Terms: PH-13-001
pub fn boundary_kind(
    relative: [Velocity; 3],
    boundary_normal: [f64; 3],
    transform_fraction: f64,
) -> BoundaryKind {
    let v = [
        relative[0].value(),
        relative[1].value(),
        relative[2].value(),
    ];
    let normal_speed =
        v[0] * boundary_normal[0] + v[1] * boundary_normal[1] + v[2] * boundary_normal[2];
    let tangent = [
        v[0] - normal_speed * boundary_normal[0],
        v[1] - normal_speed * boundary_normal[1],
        v[2] - normal_speed * boundary_normal[2],
    ];
    let tangent_speed = (tangent[0].powi(2) + tangent[1].powi(2) + tangent[2].powi(2)).sqrt();
    if normal_speed.abs() <= transform_fraction * tangent_speed {
        BoundaryKind::Transform
    } else if normal_speed > 0.0 {
        BoundaryKind::Divergent
    } else {
        BoundaryKind::Convergent
    }
}
