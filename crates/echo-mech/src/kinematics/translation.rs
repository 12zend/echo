//! Translational motion of a point mass: uniform motion, constant acceleration and
//! velocity Verlet integration of a general acceleration.
//!
//! The state is one-dimensional; each Cartesian component of a three-dimensional
//! translation obeys the same equations with its own initial conditions.
//!
//! Terms: PH-03-001, PH-03-003, PH-03-004, PH-03-011

use echo_core::units::{Acceleration, Energy, Force, Length, Mass, Momentum, Time, Velocity};

use super::{KinematicsError, ensure_positive};

/// Momentum `p = m v`.
///
/// Terms: PH-03-001, PH-03-011
pub fn momentum(mass: Mass, velocity: Velocity) -> Momentum {
    mass * velocity
}

/// Kinetic energy `K = ½ m v²`.
///
/// Terms: PH-03-003, PH-03-011, PH-03-035
pub fn kinetic_energy(mass: Mass, velocity: Velocity) -> Energy {
    mass * velocity * velocity * 0.5
}

/// Acceleration from a net force `a = F / m`.
///
/// # Errors
///
/// Returns [`KinematicsError::NotPositive`] when `mass <= 0` or
/// [`KinematicsError::NonFinite`] when either input is not finite.
///
/// Terms: PH-03-001, PH-03-003, PH-03-011
pub fn force_to_acceleration(force: Force, mass: Mass) -> Result<Acceleration, KinematicsError> {
    ensure_positive(mass.value(), "mass")?;
    super::ensure_finite(force.value(), "force")?;
    Ok(Acceleration::new(force.value() / mass.value()))
}

/// Position at time `t` under constant acceleration:
/// `x(t) = x₀ + v₀ t + ½ a t²`.
///
/// Terms: PH-03-001, PH-03-003
pub fn constant_acceleration_position(
    position: Length,
    velocity: Velocity,
    acceleration: Acceleration,
    elapsed: Time,
) -> Length {
    let t = elapsed.value();
    Length::new(position.value() + velocity.value() * t + 0.5 * acceleration.value() * t * t)
}

/// Velocity at time `t` under constant acceleration: `v(t) = v₀ + a t`.
///
/// Terms: PH-03-001, PH-03-003
pub fn constant_acceleration_velocity(
    velocity: Velocity,
    acceleration: Acceleration,
    elapsed: Time,
) -> Velocity {
    Velocity::new(velocity.value() + acceleration.value() * elapsed.value())
}

/// One velocity-Verlet step from `(position, velocity)` at `time` with step `dt`.
///
/// The acceleration is a function of position, velocity and time. For a constant
/// acceleration the step is exact; for a smooth acceleration it is second order.
/// The velocity predictor is used when evaluating the new acceleration, which keeps
/// velocity-dependent forces such as linear drag second order as well.
///
/// Terms: PH-03-001, PH-03-003, PH-03-004, PH-03-011
pub fn velocity_verlet_step(
    position: Length,
    velocity: Velocity,
    time: Time,
    dt: Time,
    acceleration: impl Fn(Length, Velocity, Time) -> Acceleration,
) -> (Length, Velocity) {
    let h = dt.value();
    let a0 = acceleration(position, velocity, time);
    let position_next =
        Length::new(position.value() + velocity.value() * h + 0.5 * a0.value() * h * h);
    let velocity_predictor = Velocity::new(velocity.value() + a0.value() * h);
    let time_next = Time::new(time.value() + h);
    let a1 = acceleration(position_next, velocity_predictor, time_next);
    let velocity_next = Velocity::new(velocity.value() + 0.5 * (a0.value() + a1.value()) * h);
    (position_next, velocity_next)
}
