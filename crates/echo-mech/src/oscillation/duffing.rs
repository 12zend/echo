//! Duffing oscillator with a cubic restoring force.
//!
//! ```text
//! m x'' + k x + b x^3 = 0,   b > 0 hardening, b < 0 softening.
//! ```
//!
//! The equation is integrated with velocity Verlet, which is second order and
//! conserves the energy `E = 1/2 m v^2 + 1/2 k x^2 + 1/4 b x^4` up to the
//! bounded Verlet oscillation. For a small amplitude `A` the Lindstedt-Poincare
//! harmonic-balance result for the fundamental frequency is
//!
//! ```text
//! Omega(A) = omega0 + 3 beta A^2 / (8 omega0) + O(A^4),
//! beta = b / m,   omega0 = sqrt(k / m),
//! ```
//!
//! and the fundamental harmonic balance keeps the next term,
//! `Omega_hb^2 = omega0^2 + 3 beta A^2 / 4`. These are classical perturbation
//! results for the cubic oscillator; the source text was not re-opened during
//! this task and remains unverified. For `b < 0` the potential is unbounded
//! above `|x| = sqrt(k / (3 |b|))`, so only amplitudes whose motion stays
//! inside the well are meaningful.
//!
//! Terms: PH-03-048

use echo_core::units::{Dim, Energy, Length, Mass, Quantity, Time, Velocity};
use typenum::consts::{N2, P1, Z0};

use crate::oscillator::SpringConstant;

use super::{AngularFrequency, OscillationError, ensure_finite, ensure_positive};

/// Cubic spring constant `b` in N m^-3 (M L^-2 T^-2).
///
/// Terms: PH-03-048
pub type CubicSpringConstant = Quantity<Dim<N2, P1, N2, Z0, Z0, Z0, Z0>>;

/// A one-dimensional Duffing oscillator.
///
/// Terms: PH-03-048
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuffingOscillator {
    /// Mass `m` (kg).
    pub mass: Mass,
    /// Linear spring constant `k` (N m^-1).
    pub linear_stiffness: SpringConstant,
    /// Cubic stiffness `b` (N m^-3); positive hardens, negative softens.
    pub cubic_stiffness: CubicSpringConstant,
}

impl DuffingOscillator {
    /// Creates a Duffing oscillator with `m > 0`, `k > 0` and finite `b`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError`] for non-positive mass or linear stiffness or
    /// non-finite parameters.
    ///
    /// Terms: PH-03-048
    pub fn new(
        mass: Mass,
        linear_stiffness: SpringConstant,
        cubic_stiffness: CubicSpringConstant,
    ) -> Result<Self, OscillationError> {
        ensure_positive(mass.value(), "mass")?;
        ensure_positive(linear_stiffness.value(), "linear_stiffness")?;
        ensure_finite(cubic_stiffness.value(), "cubic_stiffness")?;
        Ok(Self {
            mass,
            linear_stiffness,
            cubic_stiffness,
        })
    }

    /// Small-amplitude angular frequency `omega0 = sqrt(k / m)`.
    ///
    /// Terms: PH-03-048
    pub fn omega0(&self) -> AngularFrequency {
        AngularFrequency::new((self.linear_stiffness.value() / self.mass.value()).sqrt())
    }

    /// Acceleration `x'' = -(k x + b x^3) / m`.
    ///
    /// Terms: PH-03-048
    pub fn acceleration(&self, x: Length) -> echo_core::units::Acceleration {
        let linear = self.linear_stiffness * x;
        let cubic = self.cubic_stiffness * x * x * x;
        -(linear + cubic) / self.mass
    }

    /// One velocity-Verlet step from `(x, v)` with time step `dt`.
    ///
    /// Terms: PH-03-048
    pub fn verlet_step(&self, x: Length, v: Velocity, dt: Time) -> (Length, Velocity) {
        let a0 = self.acceleration(x);
        let x1 = x + v * dt + a0 * (dt * dt * 0.5);
        let a1 = self.acceleration(x1);
        let v1 = v + (a0 + a1) * (dt * 0.5);
        (x1, v1)
    }

    /// Total energy `1/2 m v^2 + 1/2 k x^2 + 1/4 b x^4`.
    ///
    /// Terms: PH-03-048
    pub fn energy(&self, x: Length, v: Velocity) -> Energy {
        let kinetic = self.mass * v * v * 0.5;
        let quadratic = (self.linear_stiffness * x * x) * 0.5;
        let quartic = (self.cubic_stiffness * x * x * x * x) * 0.25;
        kinetic + quadratic + quartic
    }

    /// First-order Lindstedt-Poincare frequency `omega0 + 3 beta A^2 / (8 omega0)`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::NonFinite`] for a non-finite amplitude.
    ///
    /// Terms: PH-03-048
    pub fn frequency_perturbation(
        &self,
        amplitude: Length,
    ) -> Result<AngularFrequency, OscillationError> {
        let a = amplitude.value();
        ensure_finite(a, "amplitude")?;
        let omega0 = self.omega0().value();
        let beta = self.cubic_stiffness.value() / self.mass.value();
        let shift = 3.0 * beta * a * a / (8.0 * omega0);
        Ok(AngularFrequency::new(omega0 + shift))
    }

    /// Fundamental harmonic-balance frequency
    /// `sqrt(omega0^2 + 3 beta A^2 / 4)`.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError::NonFinite`] for a non-finite amplitude and
    /// [`OscillationError::OutOfRange`] when a softening spring makes the
    /// radicand negative.
    ///
    /// Terms: PH-03-048
    pub fn harmonic_balance_frequency(
        &self,
        amplitude: Length,
    ) -> Result<AngularFrequency, OscillationError> {
        let a = amplitude.value();
        ensure_finite(a, "amplitude")?;
        let omega0 = self.omega0().value();
        let beta = self.cubic_stiffness.value() / self.mass.value();
        let square = omega0 * omega0 + 0.75 * beta * a * a;
        if square < 0.0 {
            return Err(OscillationError::OutOfRange { name: "amplitude" });
        }
        Ok(AngularFrequency::new(square.sqrt()))
    }
}
