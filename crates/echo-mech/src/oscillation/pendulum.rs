//! Finite-amplitude simple pendulum and complete elliptic integral of the first kind.
//!
//! The pendulum is a point mass on a rigid massless rod of length `L` in uniform
//! gravity `g`. With the angle `theta` measured from the downward vertical:
//!
//! ```text
//! theta'' = -(g / L) sin(theta)
//! E = 1/2 m L^2 omega^2 + m g L (1 - cos theta)
//! ```
//!
//! The exact period from rest at amplitude `theta0` (0 <= theta0 < pi) is
//!
//! ```text
//! T = 4 sqrt(L / g) K(k),   k = sin(theta0 / 2),
//! K(k) = integral_0^(pi/2) d(phi) / sqrt(1 - k^2 sin^2(phi)).
//! ```
//!
//! `K(k)` is evaluated by the arithmetic-geometric mean identity
//! `K(k) = pi / (2 AGM(1, sqrt(1 - k^2)))`. The identity and the large-amplitude
//! period formula are classical (complete elliptic integral of the first kind);
//! the sources were not re-opened during this task, so the bibliographic details
//! remain unverified. The integrator is velocity Verlet (second order, symplectic).
//!
//! Terms: PH-03-015, PH-03-048

use core::f64::consts::{FRAC_PI_2, PI};

use echo_core::units::{Acceleration, Dimensionless, Energy, Length, Mass, Time, Velocity};

use super::{
    AngularAcceleration, AngularFrequency, AngularVelocity, OscillationError, ensure_finite,
    ensure_positive,
};

/// Complete elliptic integral of the first kind `K(k)` for `|k| < 1`.
///
/// # Errors
///
/// Returns [`OscillationError::NonFinite`] for a non-finite `k` and
/// [`OscillationError::OutOfRange`] for `|k| >= 1`, where `K` diverges.
///
/// Terms: PH-03-015, PH-03-048
pub fn complete_elliptic_k(k: Dimensionless) -> Result<Dimensionless, OscillationError> {
    let kv = k.value();
    ensure_finite(kv, "k")?;
    if kv.abs() >= 1.0 {
        return Err(OscillationError::OutOfRange { name: "k" });
    }
    let mut a = 1.0;
    let mut b = (1.0 - kv * kv).sqrt();
    let mut converged = false;
    for _ in 0..64 {
        let a_next = 0.5 * (a + b);
        let b_next = (a * b).sqrt();
        if (a_next - b_next).abs() <= 8.0 * f64::EPSILON * a_next {
            a = a_next;
            converged = true;
            break;
        }
        a = a_next;
        b = b_next;
    }
    if !converged {
        return Err(OscillationError::NotConverged { name: "elliptic_k" });
    }
    Ok(Dimensionless::new(FRAC_PI_2 / a))
}

/// A simple pendulum with a fixed support.
///
/// Terms: PH-03-015, PH-03-048
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pendulum {
    /// Rod length `L` (m).
    pub length: Length,
    /// Gravitational acceleration `g` (m s^-2).
    pub gravity: Acceleration,
}

impl Pendulum {
    /// Creates a pendulum, requiring finite positive length and gravity.
    ///
    /// # Errors
    ///
    /// Returns an [`OscillationError`] when `length <= 0`, `gravity <= 0`, or
    /// either is not finite.
    ///
    /// Terms: PH-03-015
    pub fn new(length: Length, gravity: Acceleration) -> Result<Self, OscillationError> {
        ensure_positive(length.value(), "length")?;
        ensure_positive(gravity.value(), "gravity")?;
        Ok(Self { length, gravity })
    }

    /// Small-amplitude angular frequency `sqrt(g / L)`.
    ///
    /// Terms: PH-03-015
    pub fn small_amplitude_frequency(&self) -> AngularFrequency {
        AngularFrequency::new((self.gravity.value() / self.length.value()).sqrt())
    }

    /// Small-amplitude period `2 pi sqrt(L / g)`.
    ///
    /// Terms: PH-03-015
    pub fn small_amplitude_period(&self) -> Time {
        Time::new(core::f64::consts::TAU / self.small_amplitude_frequency().value())
    }

    /// Exact period from rest at angular amplitude `theta0` (rad), requiring
    /// `|theta0| < pi` (the separatrix amplitude `pi` has infinite period).
    ///
    /// The sign of `theta0` does not change the period.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::NonFinite`] for a non-finite angle and
    /// [`OscillationError::OutOfRange`] when `|theta0| >= pi`.
    ///
    /// Terms: PH-03-015, PH-03-048
    pub fn exact_period(&self, theta0: Dimensionless) -> Result<Time, OscillationError> {
        let angle = theta0.value();
        ensure_finite(angle, "theta0")?;
        if angle.abs() >= PI {
            return Err(OscillationError::OutOfRange { name: "theta0" });
        }
        let k = (0.5 * angle.abs()).sin();
        let kk = complete_elliptic_k(Dimensionless::new(k))?;
        let scale = (self.length.value() / self.gravity.value()).sqrt();
        Ok(Time::new(4.0 * scale * kk.value()))
    }

    /// Angular acceleration `theta'' = -(g / L) sin(theta)`.
    ///
    /// Terms: PH-03-015, PH-03-048
    pub fn angular_acceleration(&self, theta: Dimensionless) -> AngularAcceleration {
        let factor = self.gravity.value() / self.length.value();
        AngularAcceleration::new(-factor * theta.value().sin())
    }

    /// One velocity-Verlet step of size `dt` from `(theta, omega)`.
    ///
    /// Terms: PH-03-015, PH-03-048
    pub fn verlet_step(
        &self,
        theta: Dimensionless,
        omega: AngularVelocity,
        dt: Time,
    ) -> (Dimensionless, AngularVelocity) {
        let a0 = self.angular_acceleration(theta);
        let half_h2 = 0.5 * dt.value() * dt.value();
        let theta1 =
            Dimensionless::new(theta.value() + omega.value() * dt.value() + a0.value() * half_h2);
        let a1 = self.angular_acceleration(theta1);
        let half_h = 0.5 * dt.value();
        let omega1 = AngularVelocity::new(omega.value() + (a0.value() + a1.value()) * half_h);
        (theta1, omega1)
    }

    /// Total mechanical energy `1/2 m L^2 omega^2 + m g L (1 - cos theta)`.
    ///
    /// Terms: PH-03-015
    pub fn energy(&self, theta: Dimensionless, omega: AngularVelocity, mass: Mass) -> Energy {
        let tip_speed = Velocity::new(self.length.value() * omega.value());
        let kinetic = mass * tip_speed * tip_speed * 0.5;
        let height_factor = Dimensionless::new(1.0 - theta.value().cos());
        let potential = mass * self.gravity * self.length * height_factor;
        kinetic + potential
    }
}
