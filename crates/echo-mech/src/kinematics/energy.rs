//! Work and conversion between kinetic, potential and dissipated energy.
//!
//! Terms: PH-03-034, PH-03-035

use echo_core::units::{
    Acceleration, Dimensionless, Energy, Force, Frequency, Length, Mass, Power, Time, Velocity,
};

use super::{DampingCoefficient, KinematicsError, Stiffness, ensure_finite, ensure_positive};

/// Constant-force work `W = F d cos θ`.
///
/// Terms: PH-03-034
pub fn constant_force_work(force: Force, distance: Length, angle: Dimensionless) -> Energy {
    Energy::new(force.value() * distance.value() * angle.value().cos())
}

/// Spring force `F = −k x` (restoring force along the displacement `x`).
///
/// Terms: PH-03-034, PH-03-035
pub fn spring_force(stiffness: Stiffness, extension: Length) -> Force {
    Force::new(-stiffness.value() * extension.value())
}

/// Elastic potential energy `U = ½ k x²`.
///
/// Terms: PH-03-034, PH-03-035
pub fn spring_energy(stiffness: Stiffness, extension: Length) -> Energy {
    let x = extension.value();
    Energy::new(0.5 * stiffness.value() * x * x)
}

/// Weight `F = m g` (downward magnitude).
///
/// Terms: PH-03-034
pub fn weight(mass: Mass, gravity: Acceleration) -> Force {
    Force::new(mass.value() * gravity.value())
}

/// Trapezoid integral `∫ F(x) dx` from `from` to `to` with `segments` equal panels.
///
/// # Errors
///
/// Rejects zero segments and non-finite bounds.
///
/// Terms: PH-03-034
pub fn work_trapezoid(
    force: impl Fn(Length) -> Force,
    from: Length,
    to: Length,
    segments: usize,
) -> Result<Energy, KinematicsError> {
    ensure_finite(from.value(), "from")?;
    ensure_finite(to.value(), "to")?;
    if segments == 0 {
        return Err(KinematicsError::OutOfRange { name: "segments" });
    }
    let a = from.value();
    let b = to.value();
    let h = (b - a) / segments as f64;
    let mut sum = 0.0;
    for i in 0..segments {
        let x0 = a + h * i as f64;
        let x1 = a + h * (i + 1) as f64;
        let f0 = force(Length::new(x0)).value();
        let f1 = force(Length::new(x1)).value();
        if !(f0.is_finite() && f1.is_finite()) {
            return Err(KinematicsError::NonFinite { name: "force" });
        }
        sum += 0.5 * (f0 + f1) * h;
    }
    Ok(Energy::new(sum))
}

/// Undamped mass-spring oscillator integrated by velocity Verlet.
///
/// Terms: PH-03-035
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpringMass {
    /// Mass in kg.
    pub mass: Mass,
    /// Spring constant in N m⁻¹.
    pub stiffness: Stiffness,
}

impl SpringMass {
    /// Angular frequency `ω = √(k/m)` in rad s⁻¹.
    ///
    /// # Errors
    ///
    /// Rejects non-positive mass or stiffness.
    ///
    /// Terms: PH-03-035
    pub fn angular_frequency(&self) -> Result<Frequency, KinematicsError> {
        ensure_positive(self.mass.value(), "mass")?;
        ensure_positive(self.stiffness.value(), "stiffness")?;
        Ok(Frequency::new(
            (self.stiffness.value() / self.mass.value()).sqrt(),
        ))
    }

    /// Total energy `½ m v² + ½ k x²`.
    ///
    /// Terms: PH-03-035
    pub fn energy(&self, position: Length, velocity: Velocity) -> Energy {
        let v = velocity.value();
        let kinetic = 0.5 * self.mass.value() * v * v;
        spring_energy(self.stiffness, position) + Energy::new(kinetic)
    }

    /// One velocity-Verlet step of `x'' = −(k/m) x`.
    ///
    /// Terms: PH-03-035
    pub fn verlet_step(
        &self,
        position: Length,
        velocity: Velocity,
        dt: Time,
    ) -> (Length, Velocity) {
        let k_over_m = self.stiffness.value() / self.mass.value();
        let a0 = -k_over_m * position.value();
        let h = dt.value();
        let x1 = position.value() + velocity.value() * h + 0.5 * a0 * h * h;
        let a1 = -k_over_m * x1;
        let v1 = velocity.value() + 0.5 * (a0 + a1) * h;
        (Length::new(x1), Velocity::new(v1))
    }
}

/// Damped mass-spring oscillator with viscous drag `F = −c v`.
///
/// Terms: PH-03-035
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DampedSpring {
    /// Mass in kg.
    pub mass: Mass,
    /// Spring constant in N m⁻¹.
    pub stiffness: Stiffness,
    /// Viscous damping coefficient in kg s⁻¹.
    pub damping: DampingCoefficient,
}

impl DampedSpring {
    /// Total mechanical energy `½ m v² + ½ k x²`.
    ///
    /// Terms: PH-03-035
    pub fn energy(&self, position: Length, velocity: Velocity) -> Energy {
        let v = velocity.value();
        Energy::new(0.5 * self.mass.value() * v * v) + spring_energy(self.stiffness, position)
    }

    /// Instantaneous dissipation rate `P = c v²` (positive, removed from mechanical
    /// energy and turned into heat).
    ///
    /// Terms: PH-03-035
    pub fn dissipated_power(&self, velocity: Velocity) -> Power {
        let v = velocity.value();
        Power::new(self.damping.value() * v * v)
    }

    /// One velocity-Verlet step with the velocity predictor for the drag force.
    ///
    /// Terms: PH-03-035
    pub fn step(&self, position: Length, velocity: Velocity, dt: Time) -> (Length, Velocity) {
        let m = self.mass.value();
        let k = self.stiffness.value();
        let c = self.damping.value();
        let h = dt.value();
        let a0 = -(k * position.value() + c * velocity.value()) / m;
        let x1 = position.value() + velocity.value() * h + 0.5 * a0 * h * h;
        let v_pred = velocity.value() + a0 * h;
        let a1 = -(k * x1 + c * v_pred) / m;
        let v1 = velocity.value() + 0.5 * (a0 + a1) * h;
        (Length::new(x1), Velocity::new(v1))
    }
}
