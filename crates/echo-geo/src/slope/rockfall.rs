//! Rockfall: free flight, impact on a plane with restitution, Coulomb friction and spin
//! (card PH-13-029, tier T1).
//!
//! The motion is described in the frame of the slope. `n` is the normal height above the plane
//! (positive away from it) and `s` is the distance downslope. For a slope of angle `θ` the free
//! flight of the contact point under gravity `g` is
//!
//! - `n(t) = n_0 + v_n t − ½ g cos θ t²`,
//! - `s(t) = s_0 + v_s t + ½ g sin θ t²`.
//!
//! The impact time is the positive root of `n(t) = 0`. At the impact the normal speed is reversed
//! and reduced by the restitution `e`. The solid sphere (`I = 2 m r² / 5`) has the contact speed
//! `u = v_s − r ω`. The Coulomb friction impulse per unit mass `j` gives `Δv_s = j`,
//! `Δω = −j / (k r)` with `k = 2/5`, and `Δu = (1 + 1/k) j = 7 j / 2`. If the impulse needed to stop
//! the slip (`2u / 7`) is within the friction limit `μ (1 + e) |v_n|`, the contact sticks. Otherwise
//! it slides with `j = −μ (1 + e) |v_n| sgn(u)`.
//!
//! Source: textbook rigid-body impact with Coulomb friction (Routh's model, for the solid sphere).
//! Unverified: the restitution and friction of real rock are not given here. They are input values
//! and their defaults are the card's (not checked against a source).
//!
//! Terms: PH-13-029

use echo_core::units::{Acceleration, Frequency, Length, Time, Velocity};

use super::{SlopeError, check_non_negative, check_positive};

/// Dimensionless moment-of-inertia factor `k = I / (m r²)` of a solid sphere.
const SPHERE_INERTIA_FACTOR: f64 = 2.0 / 5.0;

/// Kinematic state of a rock: the speeds of its centre, and its spin.
///
/// Terms: PH-13-029
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RockState {
    /// Normal velocity `v_n` (m s⁻¹), positive away from the slope.
    pub normal_velocity: Velocity,
    /// Downslope velocity `v_s` (m s⁻¹).
    pub slope_velocity: Velocity,
    /// Spin `ω` (rad s⁻¹). The contact speed is `v_s − r ω`.
    pub spin: Frequency,
}

/// Rock properties and the impact law.
///
/// Terms: PH-13-029
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rockfall {
    /// Gravitational acceleration `g`.
    pub gravity: Acceleration,
    /// Radius `r` of the rock, taken as a solid sphere.
    pub radius: Length,
    /// Normal restitution `e` in `[0, 1]`.
    pub restitution: f64,
    /// Coulomb friction coefficient `μ` at the contact, not negative.
    pub friction: f64,
}

/// Speed of a body dropped from height `height` with no initial speed: `√(2 g h)`.
///
/// # Errors
///
/// Returns [`SlopeError`] when the height is negative or the gravity is not positive.
///
/// Terms: PH-13-029
pub fn free_fall_speed(gravity: Acceleration, height: Length) -> Result<Velocity, SlopeError> {
    check_positive("gravity", gravity.value())?;
    check_non_negative("height", height.value())?;
    Ok(Velocity::new(
        (2.0 * gravity.value() * height.value()).sqrt(),
    ))
}

impl Rockfall {
    /// Creates the rock after checking the parameters.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the gravity or radius is not positive, the restitution is outside
    /// `[0, 1]`, or the friction is negative.
    ///
    /// Terms: PH-13-029
    pub fn new(
        gravity: Acceleration,
        radius: Length,
        restitution: f64,
        friction: f64,
    ) -> Result<Self, SlopeError> {
        check_positive("gravity", gravity.value())?;
        check_positive("radius", radius.value())?;
        if !(0.0..=1.0).contains(&restitution) {
            return Err(SlopeError("restitution must be in [0, 1]".into()));
        }
        check_non_negative("friction", friction)?;
        Ok(Self {
            gravity,
            radius,
            restitution,
            friction,
        })
    }

    /// Time until the contact point, at normal height `clearance` above the plane, reaches it.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the clearance is negative or the slope angle is outside
    /// `[0, π/2)`.
    ///
    /// Terms: PH-13-029
    pub fn impact_time(
        &self,
        state: &RockState,
        clearance: Length,
        slope_angle: f64,
    ) -> Result<Time, SlopeError> {
        check_non_negative("clearance", clearance.value())?;
        check_slope_angle(slope_angle)?;
        let g_n = self.gravity.value() * slope_angle.cos();
        let vn = state.normal_velocity.value();
        let h = clearance.value();
        let t = (vn + (vn * vn + 2.0 * g_n * h).sqrt()) / g_n;
        Ok(Time::new(t))
    }

    /// Normal height and downslope position of the contact point at time `t` after the start.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the clearance is negative, the slope angle is invalid, or the
    /// time is negative.
    ///
    /// Terms: PH-13-029
    pub fn position_at(
        &self,
        state: &RockState,
        clearance: Length,
        slope_angle: f64,
        t: Time,
    ) -> Result<(Length, Length), SlopeError> {
        check_non_negative("clearance", clearance.value())?;
        check_slope_angle(slope_angle)?;
        check_non_negative("time", t.value())?;
        let (sin_t, cos_t) = slope_angle.sin_cos();
        let g = self.gravity.value();
        let time = t.value();
        let vn = state.normal_velocity.value();
        let vs = state.slope_velocity.value();
        let n = clearance.value() + vn * time - 0.5 * g * cos_t * time * time;
        let s = vs * time + 0.5 * g * sin_t * time * time;
        Ok((Length::new(n), Length::new(s)))
    }

    /// Velocity of the contact point at time `t` after the start, in free flight.
    ///
    /// Terms: PH-13-029
    pub fn velocity_at(&self, state: &RockState, slope_angle: f64, t: Time) -> RockState {
        let (sin_t, cos_t) = slope_angle.sin_cos();
        let g = self.gravity.value();
        RockState {
            normal_velocity: Velocity::new(state.normal_velocity.value() - g * cos_t * t.value()),
            slope_velocity: Velocity::new(state.slope_velocity.value() + g * sin_t * t.value()),
            spin: state.spin,
        }
    }

    /// State just after an impact on the plane, from the state just before it.
    ///
    /// # Errors
    ///
    /// Returns [`SlopeError`] when the rock is moving away from the plane (`v_n > 0`).
    ///
    /// Terms: PH-13-029
    pub fn impact(&self, pre: &RockState) -> Result<RockState, SlopeError> {
        let vn = pre.normal_velocity.value();
        if vn > 0.0 {
            return Err(SlopeError("the rock is moving away from the slope".into()));
        }
        let r = self.radius.value();
        let e = self.restitution;
        let vs = pre.slope_velocity.value();
        let omega = pre.spin.value();
        // Impulse per unit mass along the normal: Δv_n = (1 + e) |v_n|.
        let normal_impulse = (1.0 + e) * vn.abs();
        let limit = self.friction * normal_impulse;
        let u = vs - r * omega;
        let j_stick = -2.0 * u / 7.0;
        let j = if j_stick.abs() <= limit {
            j_stick
        } else {
            -limit * u.signum()
        };
        let omega_next = omega - j / (SPHERE_INERTIA_FACTOR * r);
        Ok(RockState {
            normal_velocity: Velocity::new(-e * vn),
            slope_velocity: Velocity::new(vs + j),
            spin: Frequency::new(omega_next),
        })
    }
}

fn check_slope_angle(slope_angle: f64) -> Result<(), SlopeError> {
    if !(0.0..std::f64::consts::FRAC_PI_2).contains(&slope_angle) {
        return Err(SlopeError("slope angle must be in [0, pi/2)".into()));
    }
    Ok(())
}
