//! Hertz elastic contact between a sphere and a rigid plane (PH-03-023).
//!
//! A sphere of radius `R` pressed into a plane with a reduced elastic modulus
//! `E*` has the normal force
//!
//! ```text
//! F(δ) = (4/3) E* sqrt(R) δ^(3/2),        F ≥ 0 for δ ≥ 0,
//! a    = (3 F R / (4 E*))^(1/3),
//! U(δ) = (8/15) E* sqrt(R) δ^(5/2).
//! ```
//!
//! The dynamic bounce solves `m δ'' = -F(δ)` with velocity Verlet from the
//! incoming speed to separation. The energy and momentum identities used by the
//! checks are properties of the equation, not formulas used by the integrator.
//!
//! The Hertz law is the classical frictionless elastic half-space result
//! (Hertz 1882; Johnson, *Contact Mechanics*, 1985; bibliographic details not
//! re-opened in this task — 未照合).
//!
//! Terms: PH-03-023

use echo_core::units::{Energy, Force, Length, Mass, Momentum, Pressure, Time, Velocity};

use super::{ContactMotionError, ensure_non_negative, ensure_positive};

/// Error type of this module (alias of [`ContactMotionError`]).
///
/// Terms: PH-03-023
pub type HertzError = ContactMotionError;

/// Hertz elastic contact of a sphere and a plane.
///
/// Terms: PH-03-023
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HertzContact {
    /// Sphere radius `R` (m).
    pub radius: Length,
    /// Effective elastic modulus `E*` (Pa): `1/E* = (1-ν1²)/E1 + (1-ν2²)/E2`.
    pub effective_modulus: Pressure,
}

impl HertzContact {
    /// Creates a Hertz contact, requiring finite positive radius and modulus.
    ///
    /// # Errors
    ///
    /// Returns [`HertzError::NotPositive`] or [`HertzError::NonFinite`] for invalid inputs.
    ///
    /// Terms: PH-03-023
    pub fn new(radius: Length, effective_modulus: Pressure) -> Result<Self, HertzError> {
        ensure_positive(radius.value(), "radius")?;
        ensure_positive(effective_modulus.value(), "effective_modulus")?;
        Ok(Self {
            radius,
            effective_modulus,
        })
    }

    /// Hertz stiffness coefficient `k = (4/3) E* sqrt(R)` (N m^-3/2 = kg m^-1/2 s^-2).
    ///
    /// Terms: PH-03-023
    pub fn stiffness(&self) -> f64 {
        4.0 / 3.0 * self.effective_modulus.value() * self.radius.value().sqrt()
    }

    /// Normal contact force `F = k δ^(3/2)` for a non-negative penetration `δ` (m).
    ///
    /// # Errors
    ///
    /// Returns [`HertzError::OutOfRange`] for negative penetration or `NonFinite`.
    ///
    /// Terms: PH-03-023
    pub fn force(&self, penetration: Length) -> Result<Force, HertzError> {
        let delta = penetration.value();
        ensure_non_negative(delta, "penetration")?;
        Ok(Force::new(self.stiffness() * delta.max(0.0).powf(1.5)))
    }

    /// Contact radius `a = (3 F R / (4 E*))^(1/3)` for a positive force `F` (N).
    ///
    /// # Errors
    ///
    /// Returns [`HertzError::NotPositive`] for `F <= 0` or `NonFinite`.
    ///
    /// Terms: PH-03-023
    pub fn contact_radius(&self, force: Force) -> Result<Length, HertzError> {
        let f = force.value();
        ensure_positive(f, "force")?;
        let r = self.radius.value();
        let e = self.effective_modulus.value();
        Ok(Length::new((3.0 * f * r / (4.0 * e)).cbrt()))
    }

    /// Maximum Hertz pressure `p0 = 3 F / (2 π a²)` for a positive force `F` (N).
    ///
    /// # Errors
    ///
    /// Returns [`HertzError::NotPositive`] for `F <= 0` or `NonFinite`.
    ///
    /// Terms: PH-03-023
    pub fn max_pressure(&self, force: Force) -> Result<Pressure, HertzError> {
        let a = self.contact_radius(force)?.value();
        Ok(Pressure::new(
            3.0 * force.value() / (2.0 * core::f64::consts::PI * a * a),
        ))
    }

    /// Elastic energy stored at penetration `δ`: `U = (8/15) E* sqrt(R) δ^(5/2)` (J).
    ///
    /// # Errors
    ///
    /// Returns [`HertzError::OutOfRange`] for negative penetration or `NonFinite`.
    ///
    /// Terms: PH-03-023
    pub fn stored_energy(&self, penetration: Length) -> Result<Energy, HertzError> {
        let delta = penetration.value();
        ensure_non_negative(delta, "penetration")?;
        let coeff = 8.0 / 15.0 * self.effective_modulus.value() * self.radius.value().sqrt();
        Ok(Energy::new(coeff * delta.max(0.0).powf(2.5)))
    }
}

/// One sample of a Hertz bounce; `delta_dot > 0` approaches the plane and `< 0` separates.
///
/// Terms: PH-03-023
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HertzPoint {
    /// Time (s).
    pub time: Time,
    /// Penetration `δ` (m, non-negative).
    pub penetration: Length,
    /// Normal contact force on the sphere (N, non-negative).
    pub force: Force,
    /// Rate of penetration `dδ/dt` (m s^-1, signed).
    pub delta_dot: Velocity,
}

/// Result of a frictionless elastic Hertz bounce of a sphere on a plane.
///
/// Terms: PH-03-023
#[derive(Debug, Clone, PartialEq)]
pub struct HertzTrajectory {
    /// Time history from first touch to separation.
    pub points: Vec<HertzPoint>,
    /// Maximum penetration (m).
    pub max_penetration: Length,
    /// Maximum normal force (N).
    pub max_force: Force,
    /// Total normal impulse `∫ F dt` (N s).
    pub impulse: Momentum,
    /// Speed after separation (m s^-1, positive away from the plane).
    pub outgoing_speed: Velocity,
    /// Contact duration (s).
    pub contact_time: Time,
    /// Contact radius at the maximum force (m).
    pub max_contact_radius: Length,
}

/// Simulates a frictionless Hertz bounce with velocity Verlet.
///
/// Starts at first touch with `incoming_speed > 0` into the plane and stops at
/// separation. The step size is chosen from the energy-derived compression scale
/// (it is a numerical parameter, not an output formula).
///
/// # Errors
///
/// Returns [`HertzError::NotPositive`] for non-positive inputs, `NonFinite` for
/// non-finite inputs, or [`HertzError::StepLimit`] if integration does not separate.
///
/// Terms: PH-03-023
pub fn simulate_hertz_bounce(
    mass: Mass,
    incoming_speed: Velocity,
    contact: HertzContact,
) -> Result<HertzTrajectory, HertzError> {
    let m = mass.value();
    let v_in = incoming_speed.value();
    ensure_positive(m, "mass")?;
    ensure_positive(v_in, "incoming_speed")?;
    let k = contact.stiffness();
    // Compression scale from energy balance (only sets the time step).
    let delta_scale = (5.0 * m * v_in * v_in / (4.0 * k)).powf(0.4);
    let dt = (delta_scale / v_in) / 4000.0;
    const MAX_STEPS: usize = 200_000;

    let force_of = |d: f64| if d > 0.0 { k * d.powf(1.5) } else { 0.0 };

    let mut t = 0.0;
    let mut d = 0.0;
    let mut v = v_in;
    let mut f = 0.0;
    let mut a = 0.0;
    let mut impulse = 0.0;
    let mut max_d: f64 = 0.0;
    let mut max_f: f64 = 0.0;
    let mut points = vec![HertzPoint {
        time: Time::new(0.0),
        penetration: Length::new(0.0),
        force: Force::new(0.0),
        delta_dot: Velocity::new(v_in),
    }];

    let mut began = false;
    let mut steps = 0;
    let (t_exit, v_exit) = loop {
        steps += 1;
        if steps > MAX_STEPS {
            return Err(HertzError::StepLimit);
        }
        let d_new = d + v * dt + 0.5 * a * dt * dt;
        let f_new = force_of(d_new);
        let a_new = -f_new / m;
        let v_new = v + 0.5 * (a + a_new) * dt;
        let t_new = t + dt;

        if d_new <= 0.0 {
            if began {
                let denom = d - d_new;
                let frac = if denom > 0.0 {
                    (d / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let tau = t + frac * dt;
                let v_hit = v + (v_new - v) * frac;
                impulse += 0.5 * f * (frac * dt);
                points.push(HertzPoint {
                    time: Time::new(tau),
                    penetration: Length::new(0.0),
                    force: Force::new(0.0),
                    delta_dot: Velocity::new(v_hit),
                });
                break (tau, v_hit);
            }
            // A step from zero penetration with outward velocity would mean
            // no contact; report it rather than looping forever.
            return Err(HertzError::OutOfRange {
                name: "incoming_speed",
            });
        }
        impulse += 0.5 * (f + f_new) * dt;
        began = true;
        t = t_new;
        d = d_new;
        v = v_new;
        f = f_new;
        a = a_new;
        if d > max_d {
            max_d = d;
        }
        if f > max_f {
            max_f = f;
        }
        points.push(HertzPoint {
            time: Time::new(t),
            penetration: Length::new(d),
            force: Force::new(f),
            delta_dot: Velocity::new(v),
        });
    };

    let max_contact_radius = contact.contact_radius(Force::new(max_f))?;
    Ok(HertzTrajectory {
        points,
        max_penetration: Length::new(max_d),
        max_force: Force::new(max_f),
        impulse: Momentum::new(impulse),
        outgoing_speed: Velocity::new(-v_exit),
        contact_time: Time::new(t_exit),
        max_contact_radius,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn force_and_radius_follow_hertz_relations() {
        let c = HertzContact::new(Length::new(0.01), Pressure::new(1.0e11)).unwrap();
        let d = Length::new(1.0e-5);
        let f = c.force(d).unwrap().value();
        let a = c.contact_radius(Force::new(f)).unwrap().value();
        assert!((a - (d.value() * c.radius.value()).sqrt()).abs() < 1e-12 * a);
        let p = c.max_pressure(Force::new(f)).unwrap().value();
        assert!((p * core::f64::consts::PI * a * a - 1.5 * f).abs() < 1e-9 * f);
        assert!(c.force(Length::new(-1.0)).is_err());
    }

    #[test]
    fn bounce_conserves_energy_and_impulse() {
        let contact = HertzContact::new(Length::new(0.01), Pressure::new(1.0e11)).unwrap();
        let m = Mass::new(0.1);
        let v = Velocity::new(1.0);
        let tr = simulate_hertz_bounce(m, v, contact).unwrap();
        let k = contact.stiffness();
        let expected_delta = (5.0 * m.value() * v.value() * v.value() / (4.0 * k)).powf(0.4);
        assert!((tr.max_penetration.value() - expected_delta).abs() < 1e-5 * expected_delta);
        assert!((tr.outgoing_speed.value() - v.value()).abs() < 1e-5 * v.value());
        let expected_impulse = 2.0 * m.value() * v.value();
        assert!((tr.impulse.value() - expected_impulse).abs() < 1e-4 * expected_impulse);
    }
}
