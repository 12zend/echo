//! Spherical DEM particles and their mechanical state.
//!
//! Terms: PH-04-023, PH-04-057

use echo_core::units::{
    AngularMomentum, Dim, Energy, Frequency, Length, Mass, Momentum, Quantity, Velocity,
};
use typenum::consts::{P1, P2, Z0};

use super::math::Vec3;

/// Moment of inertia, M^1 L^2 (kg m^2).
///
/// Terms: PH-04-057
pub type MomentOfInertia<T = f64> = Quantity<Dim<P2, P1, Z0, Z0, Z0, Z0, Z0>, T>;

/// A homogeneous rigid sphere tracked by the discrete-element model.
///
/// Positions are Cartesian, in metres, in the world frame. The particle has a
/// scalar moment of inertia `2/5 m R^2` about any diameter (solid sphere).
///
/// Terms: PH-04-023, PH-04-057
#[derive(Clone, Debug)]
pub struct Particle {
    pub(crate) radius: f64,
    pub(crate) mass: f64,
    pub(crate) inertia: f64,
    pub(crate) position: Vec3,
    pub(crate) velocity: Vec3,
    pub(crate) angular_velocity: Vec3,
    pub(crate) acceleration: Vec3,
    pub(crate) angular_acceleration: Vec3,
}

impl Particle {
    /// Creates a non-spinning solid sphere.
    ///
    /// # Panics
    ///
    /// Panics unless `radius` and `mass` are positive and finite, and all
    /// position and velocity components are finite.
    ///
    /// Terms: PH-04-023, PH-04-057
    pub fn new(radius: Length, mass: Mass, position: [Length; 3], velocity: [Velocity; 3]) -> Self {
        let r = radius.value();
        let m = mass.value();
        let p = Vec3::from_array(position.map(Quantity::value));
        let v = Vec3::from_array(velocity.map(Quantity::value));
        assert!(
            r.is_finite() && r > 0.0,
            "particle radius must be positive and finite"
        );
        assert!(
            m.is_finite() && m > 0.0,
            "particle mass must be positive and finite"
        );
        assert!(
            p.to_array().iter().all(|x| x.is_finite())
                && v.to_array().iter().all(|x| x.is_finite()),
            "particle position and velocity must be finite"
        );
        let inertia = 0.4 * m * r * r;
        Self {
            radius: r,
            mass: m,
            inertia,
            position: p,
            velocity: v,
            angular_velocity: Vec3::zero(),
            acceleration: Vec3::zero(),
            angular_acceleration: Vec3::zero(),
        }
    }

    /// Sets the initial angular velocity (rad s^-1), returned for chaining.
    ///
    /// # Panics
    ///
    /// Panics unless all components are finite.
    ///
    /// Terms: PH-04-023
    pub fn with_angular_velocity(mut self, omega: [Frequency; 3]) -> Self {
        let w = Vec3::from_array(omega.map(Quantity::value));
        assert!(
            w.to_array().iter().all(|x| x.is_finite()),
            "angular velocity must be finite"
        );
        self.angular_velocity = w;
        self
    }

    /// Sphere radius.
    ///
    /// Terms: PH-04-023
    pub fn radius(&self) -> Length {
        Length::new(self.radius)
    }

    /// Particle mass.
    ///
    /// Terms: PH-04-023
    pub fn mass(&self) -> Mass {
        Mass::new(self.mass)
    }

    /// Solid-sphere moment of inertia, `2/5 m R^2`.
    ///
    /// Terms: PH-04-057
    pub fn moment_of_inertia(&self) -> MomentOfInertia {
        MomentOfInertia::new(self.inertia)
    }

    /// Centre position in the world frame.
    ///
    /// Terms: PH-04-023
    pub fn position(&self) -> [Length; 3] {
        self.position.to_array().map(Length::new)
    }

    /// Linear velocity.
    ///
    /// Terms: PH-04-023
    pub fn velocity(&self) -> [Velocity; 3] {
        self.velocity.to_array().map(Velocity::new)
    }

    /// Angular velocity in rad s^-1 (stored as frequency, s^-1).
    ///
    /// Terms: PH-04-023
    pub fn angular_velocity(&self) -> [Frequency; 3] {
        self.angular_velocity.to_array().map(Frequency::new)
    }

    /// Sets the centre position.
    ///
    /// Terms: PH-04-023
    pub fn set_position(&mut self, position: [Length; 3]) {
        self.position = Vec3::from_array(position.map(Quantity::value));
    }

    /// Sets the linear velocity.
    ///
    /// Terms: PH-04-023
    pub fn set_velocity(&mut self, velocity: [Velocity; 3]) {
        self.velocity = Vec3::from_array(velocity.map(Quantity::value));
    }

    /// Sets the angular velocity.
    ///
    /// Terms: PH-04-023
    pub fn set_angular_velocity(&mut self, omega: [Frequency; 3]) {
        self.angular_velocity = Vec3::from_array(omega.map(Quantity::value));
    }

    /// Kinetic energy: translational `1/2 m v^2` plus rotational
    /// `1/2 I omega^2`.
    ///
    /// Terms: PH-04-023
    pub fn kinetic_energy(&self) -> Energy {
        let translational = 0.5 * self.mass * self.velocity.norm_squared();
        let rotational = 0.5 * self.inertia * self.angular_velocity.norm_squared();
        Energy::new(translational + rotational)
    }

    /// Linear momentum `m v`.
    ///
    /// Terms: PH-04-023
    pub fn linear_momentum(&self) -> [Momentum; 3] {
        let p = self.velocity * self.mass;
        p.to_array().map(Momentum::new)
    }

    /// Total angular momentum about `origin`: orbital `(r - r0) x m v` plus
    /// spin `I omega`.
    ///
    /// Terms: PH-04-023
    pub fn angular_momentum_about(&self, origin: [Length; 3]) -> [AngularMomentum; 3] {
        let o = Vec3::from_array(origin.map(Quantity::value));
        let orbital = (self.position - o).cross(self.velocity * self.mass);
        let spin = self.angular_velocity * self.inertia;
        (orbital + spin).to_array().map(AngularMomentum::new)
    }
}
