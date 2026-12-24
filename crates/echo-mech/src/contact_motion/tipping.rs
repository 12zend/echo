//! Tipping of a rectangular box on an incline and its fall about a lower edge (PH-03-053).
//!
//! Static tipping condition on an incline of angle `θ` (no sliding, card PH-03-053):
//! with base width `b` and centre-of-mass height `h_c` above the base, the
//! gravity line crosses the lower edge at
//!
//! ```text
//! tan θ_tip = b / (2 h_c).
//! ```
//!
//! The dynamic fall on a horizontal floor pivots about the lower edge. With
//! rotation `φ` from upright (clockwise positive) and
//!
//! ```text
//! x_c(φ) = −(b/2) cos φ + h_c sin φ,   z_c(φ) = (b/2) sin φ + h_c cos φ,
//! I_p = m (b² + 4 h_c²) / 3,
//! φ'' = m g x_c(φ) / I_p,
//! E = ½ I_p φ'² + m g z_c(φ),
//! ```
//!
//! the fall is integrated with classical RK4 after the centre of mass passes
//! the critical angle `φ_tip = atan(b/(2 h_c))`. For the uniform box used by the
//! lab `h_c = h/2`; the `com_height` field allows a counterfactual change of
//! the centre-of-mass height, modelled as a uniform equivalent box of the same
//! base width and height `2 h_c` for the inertia.
//!
//! References: textbook rigid-body statics (Goldstein, *Classical Mechanics*;
//! bibliographic details not re-opened — 未照合).
//!
//! Terms: PH-03-053

use echo_core::units::{Acceleration, Dimensionless, Energy, Length, Mass, Time};

use super::{AngularVelocity, ContactMotionError, Torque, ensure_positive};

/// Error type of this module.
///
/// Terms: PH-03-053
pub type TippingError = ContactMotionError;

/// A rectangular box with a specified centre-of-mass height.
///
/// Terms: PH-03-053
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TippingBox {
    /// Base width `b` along the slope (m).
    pub width: Length,
    /// Full box height `h` (m, geometry only).
    pub height: Length,
    /// Total mass `m` (kg).
    pub mass: Mass,
    /// Centre-of-mass height `h_c` above the base (m).
    pub com_height: Length,
}

impl TippingBox {
    /// Creates a box, requiring all lengths and the mass to be positive.
    ///
    /// # Errors
    ///
    /// Returns an error for invalid inputs.
    ///
    /// Terms: PH-03-053
    pub fn new(
        width: Length,
        height: Length,
        mass: Mass,
        com_height: Length,
    ) -> Result<Self, TippingError> {
        ensure_positive(width.value(), "width")?;
        ensure_positive(height.value(), "height")?;
        ensure_positive(mass.value(), "mass")?;
        ensure_positive(com_height.value(), "com_height")?;
        Ok(Self {
            width,
            height,
            mass,
            com_height,
        })
    }

    /// Moment of inertia about the lower edge in the equivalent uniform-box model
    /// `I_p = m (b² + 4 h_c²)/3` (kg m²).
    ///
    /// Terms: PH-03-053
    pub fn pivot_inertia(&self) -> f64 {
        let b = self.width.value();
        let hc = self.com_height.value();
        self.mass.value() * (b * b + 4.0 * hc * hc) / 3.0
    }

    /// Gravity torque about the lower downhill edge on an incline of angle `θ` (N m).
    ///
    /// Positive torque tends to tip the box over the lower edge:
    /// `τ(θ) = m g [(b/2) cos θ − h_c sin θ]`.
    ///
    /// # Errors
    ///
    /// Returns an error for non-finite angle or non-positive gravity.
    ///
    /// Terms: PH-03-053
    pub fn incline_torque(
        &self,
        theta: Dimensionless,
        gravity: Acceleration,
    ) -> Result<Torque, TippingError> {
        let th = theta.value();
        if !th.is_finite() {
            return Err(TippingError::NonFinite { name: "theta" });
        }
        ensure_positive(gravity.value(), "gravity")?;
        let b = self.width.value();
        let hc = self.com_height.value();
        Ok(Torque::new(
            self.mass.value() * gravity.value() * (0.5 * b * th.cos() - hc * th.sin()),
        ))
    }

    /// Critical incline angle `θ_tip = atan(b / (2 h_c))` found by bisection on
    /// the gravity torque about the lower edge.
    ///
    /// # Errors
    ///
    /// Returns an error if gravity is not positive or the bracket fails.
    ///
    /// Terms: PH-03-053
    pub fn critical_incline_angle(
        &self,
        gravity: Acceleration,
    ) -> Result<Dimensionless, TippingError> {
        let mut lo = 0.0_f64;
        let mut hi = core::f64::consts::FRAC_PI_2;
        let f_lo = self
            .incline_torque(Dimensionless::new(lo), gravity)?
            .value();
        let f_hi = self
            .incline_torque(Dimensionless::new(hi), gravity)?
            .value();
        if !(f_lo > 0.0 && f_hi < 0.0) {
            return Err(TippingError::OutOfRange {
                name: "torque_bracket",
            });
        }
        for _ in 0..80 {
            let mid = 0.5 * (lo + hi);
            let f_mid = self
                .incline_torque(Dimensionless::new(mid), gravity)?
                .value();
            if f_mid > 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        Ok(Dimensionless::new(0.5 * (lo + hi)))
    }

    /// Horizontal COM offset from the lower pivot at clockwise angle `φ` (m),
    /// `x_c = −(b/2) cos φ + h_c sin φ`.
    ///
    /// Terms: PH-03-053
    pub fn com_horizontal(&self, phi: Dimensionless) -> f64 {
        let p = phi.value();
        -0.5 * self.width.value() * p.cos() + self.com_height.value() * p.sin()
    }

    /// Height of the COM above the floor at clockwise angle `φ` (m),
    /// `z_c = (b/2) sin φ + h_c cos φ`.
    ///
    /// Terms: PH-03-053
    pub fn com_height_at(&self, phi: Dimensionless) -> f64 {
        let p = phi.value();
        0.5 * self.width.value() * p.sin() + self.com_height.value() * p.cos()
    }

    /// Mechanical energy `½ I_p φ'² + m g z_c(φ)` (J).
    ///
    /// Terms: PH-03-053
    pub fn energy(
        &self,
        phi: Dimensionless,
        phi_dot: AngularVelocity,
        gravity: Acceleration,
    ) -> Energy {
        let w = phi_dot.value();
        Energy::new(
            0.5 * self.pivot_inertia() * w * w
                + self.mass.value() * gravity.value() * self.com_height_at(phi),
        )
    }

    /// Angular acceleration `φ'' = m g x_c(φ) / I_p` (rad s^-2).
    ///
    /// Terms: PH-03-053
    pub fn angular_acceleration(&self, phi: Dimensionless, gravity: Acceleration) -> f64 {
        self.mass.value() * gravity.value() * self.com_horizontal(phi) / self.pivot_inertia()
    }
}

/// One sample of a tipping fall.
///
/// Terms: PH-03-053
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TippingPoint {
    /// Time (s).
    pub time: Time,
    /// Clockwise angle from upright (rad).
    pub phi: Dimensionless,
    /// Angular velocity (rad s^-1, clockwise positive).
    pub phi_dot: AngularVelocity,
    /// Mechanical energy (J).
    pub energy: Energy,
}

/// Result of a dynamic tipping fall about the lower edge.
///
/// Terms: PH-03-053
#[derive(Debug, Clone, PartialEq)]
pub struct TippingTrail {
    /// Time history until the final angle is reached.
    pub points: Vec<TippingPoint>,
    /// Time when the final angle is reached (s).
    pub fall_time: Time,
    /// Initial mechanical energy (J).
    pub initial_energy: Energy,
    /// Largest relative energy drift during the fall.
    pub max_energy_drift: f64,
}

/// Integrates the fall of a box about its lower edge from `initial_angle`
/// (which must be beyond the critical angle) to `final_angle` (rad).
///
/// # Errors
///
/// Returns an error for invalid inputs, an initial angle at or below the
/// tipping threshold, a final angle not above the initial one, or a step limit.
///
/// Terms: PH-03-053
pub fn simulate_tip(
    body: &TippingBox,
    gravity: Acceleration,
    initial_angle: Dimensionless,
    initial_angular_velocity: AngularVelocity,
    final_angle: Dimensionless,
) -> Result<TippingTrail, TippingError> {
    ensure_positive(gravity.value(), "gravity")?;
    let a0 = initial_angle.value();
    let w0 = initial_angular_velocity.value();
    let af = final_angle.value();
    if !(a0.is_finite() && w0.is_finite() && af.is_finite()) {
        return Err(TippingError::NonFinite { name: "angle" });
    }
    let critical = body.critical_incline_angle(gravity)?.value();
    if a0 <= critical || a0 <= 0.0 {
        return Err(TippingError::OutOfRange {
            name: "initial_angle",
        });
    }
    if af <= a0 || af > core::f64::consts::PI {
        return Err(TippingError::OutOfRange {
            name: "final_angle",
        });
    }
    let ip = body.pivot_inertia();
    let m = body.mass.value();
    let g = gravity.value();
    let b = body.width.value();
    let hc = body.com_height.value();
    let accel = |phi: f64| m * g * (-0.5 * b * phi.cos() + hc * phi.sin()) / ip;
    let energy =
        |phi: f64, w: f64| 0.5 * ip * w * w + m * g * body.com_height_at(Dimensionless::new(phi));

    let base_dt = (hc / g).sqrt() / 8000.0;
    let dt = base_dt;
    let mut phi = a0;
    let mut w = w0;
    let mut t = 0.0;
    let e0 = energy(phi, w);
    let mut max_drift = 0.0_f64;
    let mut points = vec![TippingPoint {
        time: Time::new(0.0),
        phi: Dimensionless::new(phi),
        phi_dot: AngularVelocity::new(w),
        energy: Energy::new(e0),
    }];
    const MAX_STEPS: usize = 400_000;
    let mut steps = 0;
    let fall_time = loop {
        steps += 1;
        if steps > MAX_STEPS {
            return Err(TippingError::StepLimit);
        }
        let k1p = w;
        let k1w = accel(phi);
        let k2p = w + 0.5 * dt * k1w;
        let k2w = accel(phi + 0.5 * dt * k1p);
        let k3p = w + 0.5 * dt * k2w;
        let k3w = accel(phi + 0.5 * dt * k2p);
        let k4p = w + dt * k3w;
        let k4w = accel(phi + dt * k3p);
        let phi_new = phi + dt / 6.0 * (k1p + 2.0 * k2p + 2.0 * k3p + k4p);
        let w_new = w + dt / 6.0 * (k1w + 2.0 * k2w + 2.0 * k3w + k4w);
        let t_new = t + dt;
        let e = energy(phi_new, w_new);
        let drift = (e - e0).abs() / e0.abs().max(1.0e-12);
        max_drift = max_drift.max(drift);
        points.push(TippingPoint {
            time: Time::new(t_new),
            phi: Dimensionless::new(phi_new),
            phi_dot: AngularVelocity::new(w_new),
            energy: Energy::new(e),
        });
        if phi_new >= af {
            let denom = phi_new - phi;
            let frac = if denom > 0.0 { (af - phi) / denom } else { 1.0 };
            break t + frac * dt;
        }
        phi = phi_new;
        w = w_new;
        t = t_new;
    };
    Ok(TippingTrail {
        points,
        fall_time: Time::new(fall_time),
        initial_energy: Energy::new(e0),
        max_energy_drift: max_drift,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn critical_angle_is_atan_b_over_2hc() {
        let b = TippingBox::new(
            Length::new(0.3),
            Length::new(0.4),
            Mass::new(2.0),
            Length::new(0.2),
        )
        .unwrap();
        let g = Acceleration::new(9.8);
        let theta = b.critical_incline_angle(g).unwrap().value();
        let expected = (0.3_f64 / (2.0 * 0.2)).atan();
        assert!((theta - expected).abs() < 1e-12);
    }

    #[test]
    fn fall_conserves_energy() {
        let b = TippingBox::new(
            Length::new(0.3),
            Length::new(0.4),
            Mass::new(2.0),
            Length::new(0.2),
        )
        .unwrap();
        let g = Acceleration::new(9.8);
        let theta_c = b.critical_incline_angle(g).unwrap().value();
        let tr = simulate_tip(
            &b,
            g,
            Dimensionless::new(theta_c + 0.02),
            AngularVelocity::new(0.0),
            Dimensionless::new(core::f64::consts::FRAC_PI_2),
        )
        .unwrap();
        assert!(tr.max_energy_drift < 1e-8);
        assert!(tr.fall_time.value() > 0.0);
    }
}
