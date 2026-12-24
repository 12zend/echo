//! Tension in an ideal string: the Atwood machine and a projected two-mass
//! constraint integrator.
//!
//! Terms: PH-03-042

use echo_core::units::{Acceleration, Force, Length, Mass, Time, Velocity};

use super::{KinematicsError, ensure_finite, ensure_positive};

/// Analytic acceleration of the heavier mass in an ideal Atwood machine:
/// `a = (m₁ − m₂) g / (m₁ + m₂)`. Positive `a` moves mass 1 downward.
///
/// # Errors
///
/// Rejects non-positive or non-finite masses and non-finite gravity.
///
/// Terms: PH-03-042
pub fn atwood_acceleration(
    mass_a: Mass,
    mass_b: Mass,
    gravity: Acceleration,
) -> Result<Acceleration, KinematicsError> {
    ensure_positive(mass_a.value(), "mass_a")?;
    ensure_positive(mass_b.value(), "mass_b")?;
    ensure_finite(gravity.value(), "gravity")?;
    let ma = mass_a.value();
    let mb = mass_b.value();
    Ok(Acceleration::new((ma - mb) * gravity.value() / (ma + mb)))
}

/// Analytic tension in an ideal Atwood machine: `T = 2 m₁ m₂ g / (m₁ + m₂)`.
///
/// # Errors
///
/// Rejects non-positive or non-finite masses and non-finite gravity.
///
/// Terms: PH-03-042
pub fn atwood_tension(
    mass_a: Mass,
    mass_b: Mass,
    gravity: Acceleration,
) -> Result<Force, KinematicsError> {
    ensure_positive(mass_a.value(), "mass_a")?;
    ensure_positive(mass_b.value(), "mass_b")?;
    ensure_finite(gravity.value(), "gravity")?;
    let ma = mass_a.value();
    let mb = mass_b.value();
    Ok(Force::new(2.0 * ma * mb * gravity.value() / (ma + mb)))
}

/// State of an Atwood machine with two masses on an ideal string of fixed length.
///
/// `position_a` and `position_b` are measured downward on the two sides of the
/// pulley, so the constraint is `position_a + position_b = length`.
///
/// Terms: PH-03-042
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtwoodState {
    /// Mass 1 in kg.
    pub mass_a: Mass,
    /// Mass 2 in kg.
    pub mass_b: Mass,
    /// String length in m.
    pub length: Length,
    /// Downward position of mass 1 in m.
    pub position_a: Length,
    /// Downward position of mass 2 in m.
    pub position_b: Length,
    /// Downward velocity of mass 1 in m s⁻¹.
    pub velocity_a: Velocity,
    /// Downward velocity of mass 2 in m s⁻¹.
    pub velocity_b: Velocity,
}

/// Result of one projected Atwood step.
///
/// Terms: PH-03-042
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AtwoodStep {
    /// Updated state.
    pub state: AtwoodState,
    /// String tension `T` in N obtained from the constraint impulse over the step.
    pub tension: Force,
}

/// One step of the Atwood machine with the string constraint imposed by an impulse
/// projection and the tension read from the constraint impulse.
///
/// Gravity accelerates both masses downward; the string impulse removes the relative
/// acceleration component so that `v_a + v_b = 0` and `x_a + x_b = L` hold after each
/// step.
///
/// # Errors
///
/// Rejects non-positive masses, non-positive length or step, non-finite inputs and
/// an initial constraint violation.
///
/// Terms: PH-03-042
pub fn atwood_step(
    state: AtwoodState,
    gravity: Acceleration,
    dt: Time,
) -> Result<AtwoodStep, KinematicsError> {
    ensure_positive(state.mass_a.value(), "mass_a")?;
    ensure_positive(state.mass_b.value(), "mass_b")?;
    ensure_positive(state.length.value(), "length")?;
    ensure_positive(dt.value(), "dt")?;
    ensure_finite(gravity.value(), "gravity")?;
    ensure_finite(state.position_a.value(), "position_a")?;
    ensure_finite(state.position_b.value(), "position_b")?;
    ensure_finite(state.velocity_a.value(), "velocity_a")?;
    ensure_finite(state.velocity_b.value(), "velocity_b")?;
    let constraint_error =
        state.position_a.value() + state.position_b.value() - state.length.value();
    if constraint_error.abs() > 1e-12 * state.length.value() {
        return Err(KinematicsError::OutOfRange { name: "constraint" });
    }
    let h = dt.value();
    let ma = state.mass_a.value();
    let mb = state.mass_b.value();
    let g = gravity.value();

    let va_free = state.velocity_a.value() + g * h;
    let vb_free = state.velocity_b.value() + g * h;
    let inv_sum = 1.0 / ma + 1.0 / mb;
    let lambda = (va_free + vb_free) / inv_sum;
    let va = va_free - lambda / ma;
    let vb = vb_free - lambda / mb;
    let xa = state.position_a.value() + va * h;
    let xb = state.position_b.value() + vb * h;

    Ok(AtwoodStep {
        state: AtwoodState {
            position_a: Length::new(xa),
            position_b: Length::new(xb),
            velocity_a: Velocity::new(va),
            velocity_b: Velocity::new(vb),
            ..state
        },
        tension: Force::new(lambda / h),
    })
}
