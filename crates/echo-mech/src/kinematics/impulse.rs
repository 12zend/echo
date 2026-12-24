//! Linear impulse and the one-dimensional two-body impact.
//!
//! Terms: PH-03-040, PH-03-041

use echo_core::units::{Energy, Force, Mass, Time, Velocity};

use super::{Impulse, KinematicsError, ensure_finite, ensure_positive};

/// Result of a one-dimensional central impact with restitution `e`.
///
/// Terms: PH-03-040, PH-03-041
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Collision1D {
    /// Post-impact velocity of body A (m s⁻¹).
    pub velocity_a: Velocity,
    /// Post-impact velocity of body B (m s⁻¹).
    pub velocity_b: Velocity,
    /// Impulse magnitude `J` applied to B (and `−J` to A), N s.
    pub impulse: Impulse,
    /// Kinetic energy before the impact, J.
    pub energy_before: Energy,
    /// Kinetic energy after the impact, J.
    pub energy_after: Energy,
}

/// Reduced mass `μ = m₁ m₂ / (m₁ + m₂)`.
///
/// # Errors
///
/// Rejects non-positive or non-finite masses.
///
/// Terms: PH-03-040, PH-03-041
pub fn reduced_mass(mass_a: Mass, mass_b: Mass) -> Result<Mass, KinematicsError> {
    ensure_positive(mass_a.value(), "mass_a")?;
    ensure_positive(mass_b.value(), "mass_b")?;
    let ma = mass_a.value();
    let mb = mass_b.value();
    Ok(Mass::new(ma * mb / (ma + mb)))
}

fn kinetic(mass: f64, velocity: f64) -> Energy {
    Energy::new(0.5 * mass * velocity * velocity)
}

/// One-dimensional central impact of two point masses with restitution `e` in
/// `[0, 1]`.
///
/// Momentum is conserved and the relative velocity reverses with factor `e`:
/// `v_a' = u_a − J/m_a`, `v_b' = u_b + J/m_b` with
/// `J = m_a m_b (1 + e) (u_a − u_b) / (m_a + m_b)`.
///
/// # Errors
///
/// Rejects non-positive masses, non-finite velocities and `e` outside `[0, 1]`.
///
/// Terms: PH-03-040, PH-03-041
pub fn collide_1d(
    mass_a: Mass,
    mass_b: Mass,
    velocity_a: Velocity,
    velocity_b: Velocity,
    restitution: f64,
) -> Result<Collision1D, KinematicsError> {
    ensure_positive(mass_a.value(), "mass_a")?;
    ensure_positive(mass_b.value(), "mass_b")?;
    ensure_finite(velocity_a.value(), "velocity_a")?;
    ensure_finite(velocity_b.value(), "velocity_b")?;
    ensure_finite(restitution, "restitution")?;
    if !(0.0..=1.0).contains(&restitution) {
        return Err(KinematicsError::OutOfRange {
            name: "restitution",
        });
    }
    let ma = mass_a.value();
    let mb = mass_b.value();
    let ua = velocity_a.value();
    let ub = velocity_b.value();
    let j = ma * mb * (1.0 + restitution) * (ua - ub) / (ma + mb);
    let va = ua - j / ma;
    let vb = ub + j / mb;
    let energy_before = kinetic(ma, ua) + kinetic(mb, ub);
    let energy_after = kinetic(ma, va) + kinetic(mb, vb);
    Ok(Collision1D {
        velocity_a: Velocity::new(va),
        velocity_b: Velocity::new(vb),
        impulse: Impulse::new(j),
        energy_before,
        energy_after,
    })
}

/// Trapezoid integral `J = ∫ F(t) dt` from `from` to `to` with `segments` panels.
///
/// # Errors
///
/// Rejects zero segments, non-finite bounds and non-finite force samples.
///
/// Terms: PH-03-040
pub fn force_impulse_trapezoid(
    force: impl Fn(Time) -> Force,
    from: Time,
    to: Time,
    segments: usize,
) -> Result<Impulse, KinematicsError> {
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
        let t0 = a + h * i as f64;
        let t1 = a + h * (i + 1) as f64;
        let f0 = force(Time::new(t0)).value();
        let f1 = force(Time::new(t1)).value();
        if !(f0.is_finite() && f1.is_finite()) {
            return Err(KinematicsError::NonFinite { name: "force" });
        }
        sum += 0.5 * (f0 + f1) * h;
    }
    Ok(Impulse::new(sum))
}
