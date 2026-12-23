//! Inertial forces in a uniformly rotating frame (centrifugal and Coriolis).
//!
//! In a frame rotating with constant angular velocity `Ω`, a particle with
//! position `r` and velocity `v` (both measured in the rotating frame) obeys
//!
//! ```text
//! r'' = F_ext / m - 2 Ω × v - Ω × (Ω × r)
//! ```
//!
//! The last two terms are the Coriolis and centrifugal accelerations. They are
//! not physical forces in the inertial frame; they are kinematic terms of the
//! rotating coordinates. For a planet, `Ω` is directed along the spin axis and
//! the frame rotates with the planet.
//!
//! Local Earth frame convention used by [`rotation_vector_local`]:
//! x = east, y = north, z = up, latitude `φ` in radians. The spin axis has
//! components `(0, Ω cos φ, Ω sin φ)` in that frame.
//!
//! Terms: PH-03-031 (centrifugal), PH-03-032 (Coriolis), PH-03-005 (falling)

use crate::flight::vector::Vector3;
use echo_core::units::{Dim, Quantity, Velocity};
use typenum::consts::{N1, Z0};

/// Angular velocity, `T^-1` (rad s^-1; the radian is dimensionless).
///
/// Terms: PH-03-031, PH-03-032
pub type AngularVelocity = Quantity<Dim<Z0, Z0, N1, Z0, Z0, Z0, Z0>, f64>;

/// A frame rotating with constant angular velocity expressed in its own axes.
///
/// Terms: PH-03-031, PH-03-032
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotatingFrame {
    /// Angular velocity vector `Ω` in the rotating frame coordinates (rad s^-1).
    pub angular_velocity: Vector3<AngularVelocity>,
}

impl RotatingFrame {
    /// Creates a rotating frame with the given angular velocity vector.
    ///
    /// Terms: PH-03-031, PH-03-032
    #[inline]
    pub const fn new(angular_velocity: Vector3<AngularVelocity>) -> Self {
        Self { angular_velocity }
    }
}

/// Coriolis acceleration `-2 Ω × v` in the rotating frame.
///
/// Terms: PH-03-032
pub fn coriolis_acceleration(
    angular_velocity: Vector3<AngularVelocity>,
    velocity_rot: Vector3<Velocity>,
) -> Vector3<echo_core::units::Acceleration> {
    let cross: Vector3<echo_core::units::Acceleration> = angular_velocity.cross(velocity_rot);
    cross * -2.0
}

/// Centrifugal acceleration `-Ω × (Ω × r)` in the rotating frame.
///
/// `position_rot` is measured from the rotation axis (or from an origin where a
/// constant centrifugal offset has been absorbed into the gravity field).
///
/// Terms: PH-03-031
pub fn centrifugal_acceleration(
    angular_velocity: Vector3<AngularVelocity>,
    position_rot: Vector3<echo_core::units::Length>,
) -> Vector3<echo_core::units::Acceleration> {
    let omega_cross_r: Vector3<Velocity> = angular_velocity.cross(position_rot);
    let omega_cross_omega_cross_r: Vector3<echo_core::units::Acceleration> =
        angular_velocity.cross(omega_cross_r);
    omega_cross_omega_cross_r * -1.0
}

/// Sum of the Coriolis and centrifugal accelerations `-2 Ω × v - Ω × (Ω × r)`.
///
/// Terms: PH-03-031, PH-03-032
pub fn rotating_frame_acceleration(
    angular_velocity: Vector3<AngularVelocity>,
    position_rot: Vector3<echo_core::units::Length>,
    velocity_rot: Vector3<Velocity>,
) -> Vector3<echo_core::units::Acceleration> {
    coriolis_acceleration(angular_velocity, velocity_rot)
        + centrifugal_acceleration(angular_velocity, position_rot)
}

/// Spin vector `(0, Ω cos φ, Ω sin φ)` in the local east-north-up frame.
///
/// `latitude` is the geodetic/geocentric latitude in radians (dimensionless
/// signed value; positive north). The radial direction is `+z` (up).
///
/// Terms: PH-03-031, PH-03-032
pub fn rotation_vector_local(
    latitude: echo_core::units::Dimensionless,
    omega: AngularVelocity,
) -> Vector3<AngularVelocity> {
    let phi = latitude.value();
    Vector3::new(
        AngularVelocity::new(0.0),
        omega * phi.cos(),
        omega * phi.sin(),
    )
}

/// Inertial velocity from rotating-frame quantities: `v_in = v_rot + Ω × r`.
///
/// The transformation assumes the rotating and inertial origins coincide at
/// the instant of transformation (or that `r` is measured from the rotation
/// axis).
///
/// Terms: PH-03-031, PH-03-032
pub fn inertial_velocity_from_rotating(
    angular_velocity: Vector3<AngularVelocity>,
    position_rot: Vector3<echo_core::units::Length>,
    velocity_rot: Vector3<Velocity>,
) -> Vector3<Velocity> {
    let frame_velocity: Vector3<Velocity> = angular_velocity.cross(position_rot);
    velocity_rot + frame_velocity
}

/// Rotating-frame velocity from inertial quantities: `v_rot = v_in - Ω × r`.
///
/// Terms: PH-03-031, PH-03-032
pub fn rotating_velocity_from_inertial(
    angular_velocity: Vector3<AngularVelocity>,
    position_rot: Vector3<echo_core::units::Length>,
    velocity_inertial: Vector3<Velocity>,
) -> Vector3<Velocity> {
    let frame_velocity: Vector3<Velocity> = angular_velocity.cross(position_rot);
    velocity_inertial - frame_velocity
}
