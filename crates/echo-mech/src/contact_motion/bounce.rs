//! Oblique impact of a solid sphere on a rigid plane with Coulomb friction (PH-03-058).
//!
//! Sign conventions: `x` is horizontal to the right, `z` upward, `ω` is the
//! angular velocity about `+y` such that the contact-point tangential velocity is
//! `u = v_x − R ω`. The incoming normal velocity satisfies `v_z < 0`.
//!
//! Normal impulse from Newton's restitution law:
//! `J_n = m (1 + e) |v_z|`, `v_z' = −e v_z`.
//!
//! Tangential impulse to stop slip is `J_t,stick = −m u / (1 + 1/κ)` where
//! `κ = I/(m R²)` (for a solid sphere `κ = 2/5`, giving `J_t,stick = −(2/7) m u`).
//! If `|J_t,stick| ≤ μ J_n` the contact sticks (`J_t = J_t,stick`, `u' = 0`);
//! otherwise it slides with `J_t = −μ J_n sign(u)`. The impulses update
//! `v_x' = v_x + J_t/m`, `ω' = ω − J_t/(κ m R)`, and conserve the angular
//! momentum about the contact point, `L_c = m R v_x + I ω`.
//!
//! References: Routh (1905), Brach (1991) impact analysis; these bibliographic
//! details were not re-opened in this task (未照合). The lab's base restitution
//! and friction coefficient are representative values (未照合).
//!
//! Terms: PH-03-058

use echo_core::units::{
    Acceleration, AngularMomentum, Energy, Length, Mass, Momentum, Time, Velocity,
};

use super::{AngularVelocity, ContactMotionError, ensure_positive};

/// Error type of this module.
///
/// Terms: PH-03-058
pub type BounceError = ContactMotionError;

/// Base normal restitution coefficient of the lab scene (representative, 未照合).
///
/// Terms: PH-03-058
pub const BASE_RESTITUTION: f64 = 0.50;

/// Inertia factor `κ = I/(m R²)` of a uniform solid sphere.
///
/// Terms: PH-03-058
pub const SOLID_SPHERE_KAPPA: f64 = 0.4;

/// Pre-impact (or post-impact) state of the sphere at the contact instant.
///
/// Terms: PH-03-058
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactState {
    /// Tangential velocity `v_x` (m s^-1).
    pub tangential_velocity: Velocity,
    /// Normal velocity `v_z` (m s^-1, upward positive; incoming is negative).
    pub normal_velocity: Velocity,
    /// Angular velocity about `+y` (rad s^-1; rolling right has positive `ω`).
    pub angular_velocity: AngularVelocity,
}

/// Result of one oblique impact.
///
/// Terms: PH-03-058
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactResult {
    /// State just after the impact.
    pub post: ImpactState,
    /// Normal impulse magnitude (N s).
    pub normal_impulse: Momentum,
    /// Signed tangential impulse (N s).
    pub tangential_impulse: Momentum,
    /// Whether the contact slid during the impact.
    pub sliding: bool,
    /// Angular momentum about the contact point before the impact (kg m^2 s^-1).
    pub angular_momentum_before: AngularMomentum,
    /// Angular momentum about the contact point after the impact (kg m^2 s^-1).
    pub angular_momentum_after: AngularMomentum,
    /// Kinetic energy before the impact (J).
    pub energy_before: Energy,
    /// Kinetic energy after the impact (J).
    pub energy_after: Energy,
}

/// Properties of the impacting sphere and the contact pair.
///
/// Terms: PH-03-058
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImpactBody {
    /// Mass `m` (kg).
    pub mass: Mass,
    /// Radius `R` (m).
    pub radius: Length,
    /// Inertia factor `κ = I/(m R²)` (2/5 for a solid sphere).
    pub inertia_factor: f64,
    /// Normal restitution coefficient `e ∈ [0, 1]`.
    pub restitution: f64,
    /// Kinetic friction coefficient `μ ≥ 0`.
    pub friction: f64,
}

/// Applies the impulse model to one oblique impact of a solid sphere on a plane.
///
/// # Errors
///
/// Returns an error for invalid mass, radius, inertia factor, restitution,
/// friction or non-finite impact state, or when the normal velocity is not
/// approaching (`v_z >= 0`).
///
/// Terms: PH-03-058
pub fn impact_solid_sphere(
    body: &ImpactBody,
    state: ImpactState,
) -> Result<ImpactResult, BounceError> {
    let m = body.mass.value();
    let r = body.radius.value();
    let kappa = body.inertia_factor;
    let e = body.restitution;
    let mu = body.friction;
    ensure_positive(m, "mass")?;
    ensure_positive(r, "radius")?;
    ensure_positive(kappa, "inertia_factor")?;
    if !e.is_finite() || !(0.0..=1.0).contains(&e) {
        return Err(BounceError::OutOfRange {
            name: "restitution",
        });
    }
    if !mu.is_finite() || mu < 0.0 {
        return Err(BounceError::OutOfRange { name: "friction" });
    }
    let vx = state.tangential_velocity.value();
    let vz = state.normal_velocity.value();
    let omega = state.angular_velocity.value();
    if !(vx.is_finite() && vz.is_finite() && omega.is_finite()) {
        return Err(BounceError::NonFinite {
            name: "impact_state",
        });
    }
    if vz >= 0.0 {
        return Err(BounceError::OutOfRange {
            name: "normal_velocity",
        });
    }
    let inertia = kappa * m * r * r;
    let u = vx - r * omega;
    let jn = m * (1.0 + e) * (-vz);
    let j_stick = -m * u / (1.0 + 1.0 / kappa);
    let (jt, sliding) = if j_stick.abs() <= mu * jn {
        (j_stick, false)
    } else {
        (-mu * jn * u.signum(), true)
    };
    let vx_post = vx + jt / m;
    let vz_post = vz + jn / m;
    let omega_post = omega - jt / (kappa * m * r);
    let post = ImpactState {
        tangential_velocity: Velocity::new(vx_post),
        normal_velocity: Velocity::new(vz_post),
        angular_velocity: AngularVelocity::new(omega_post),
    };
    let l_before = m * r * vx + inertia * omega;
    let l_after = m * r * vx_post + inertia * omega_post;
    let energy_before = 0.5 * m * (vx * vx + vz * vz) + 0.5 * inertia * omega * omega;
    let energy_after =
        0.5 * m * (vx_post * vx_post + vz_post * vz_post) + 0.5 * inertia * omega_post * omega_post;
    Ok(ImpactResult {
        post,
        normal_impulse: Momentum::new(jn),
        tangential_impulse: Momentum::new(jt),
        sliding,
        angular_momentum_before: AngularMomentum::new(l_before),
        angular_momentum_after: AngularMomentum::new(l_after),
        energy_before: Energy::new(energy_before),
        energy_after: Energy::new(energy_after),
    })
}

/// One point of a bouncing-sphere trajectory.
///
/// Terms: PH-03-058
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BouncePoint {
    /// Time (s).
    pub time: Time,
    /// Horizontal position (m).
    pub x: Length,
    /// Height above the plane (m, non-negative).
    pub z: Length,
}

/// Result of a sequence of bounces in uniform gravity.
///
/// Terms: PH-03-058
#[derive(Debug, Clone, PartialEq)]
pub struct BounceSequence {
    /// The impact results in order.
    pub impacts: Vec<ImpactResult>,
    /// Free-flight points between impacts.
    pub points: Vec<BouncePoint>,
    /// Total simulated time (s).
    pub total_time: Time,
}

/// Simulates `bounces` successive impacts with free flight in uniform gravity
/// between them. Flight points are sampled at 32 points per arc.
///
/// # Errors
///
/// Returns an error for invalid inputs or a zero bounce count.
///
/// Terms: PH-03-058
pub fn simulate_bounce_sequence(
    initial: ImpactState,
    body: &ImpactBody,
    gravity: Acceleration,
    bounces: usize,
) -> Result<BounceSequence, BounceError> {
    ensure_positive(gravity.value(), "gravity")?;
    if bounces == 0 {
        return Err(BounceError::OutOfRange { name: "bounces" });
    }
    let mut state = initial;
    let mut impacts = Vec::with_capacity(bounces);
    let mut points = Vec::new();
    let mut t = 0.0;
    let mut x = 0.0;
    for _ in 0..bounces {
        let res = impact_solid_sphere(body, state)?;
        impacts.push(res);
        let vz_up = res.post.normal_velocity.value();
        let vx = res.post.tangential_velocity.value();
        if vz_up <= 0.0 || !vz_up.is_finite() {
            break;
        }
        let t_flight = 2.0 * vz_up / gravity.value();
        let n = 32usize;
        for k in 1..=n {
            let s = k as f64 / n as f64;
            let tau = s * t_flight;
            let z = (vz_up * tau - 0.5 * gravity.value() * tau * tau).max(0.0);
            points.push(BouncePoint {
                time: Time::new(t + tau),
                x: Length::new(x + vx * tau),
                z: Length::new(z),
            });
        }
        x += vx * t_flight;
        t += t_flight;
        state = ImpactState {
            tangential_velocity: res.post.tangential_velocity,
            normal_velocity: Velocity::new(-vz_up),
            angular_velocity: res.post.angular_velocity,
        };
    }
    Ok(BounceSequence {
        impacts,
        points,
        total_time: Time::new(t),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn state(vx: f64, vz: f64, omega: f64) -> ImpactState {
        ImpactState {
            tangential_velocity: Velocity::new(vx),
            normal_velocity: Velocity::new(vz),
            angular_velocity: AngularVelocity::new(omega),
        }
    }

    #[test]
    fn sliding_and_sticking_cases() {
        let body = ImpactBody {
            mass: Mass::new(1.0),
            radius: Length::new(0.05),
            inertia_factor: SOLID_SPHERE_KAPPA,
            restitution: 0.5,
            friction: 0.3,
        };
        let sliding = impact_solid_sphere(&body, state(2.0, -1.0, 0.0)).unwrap();
        assert!(sliding.sliding);
        let l_rel = (sliding.angular_momentum_after.value()
            - sliding.angular_momentum_before.value())
        .abs()
            / sliding.angular_momentum_before.value().abs();
        assert!(l_rel < 1e-12);
        assert!((sliding.post.normal_velocity.value() - 0.5).abs() < 1e-12);

        let sticking = impact_solid_sphere(&body, state(1.0, -1.0, 0.0)).unwrap();
        assert!(!sticking.sliding);
        let u_after = sticking.post.tangential_velocity.value()
            - body.radius.value() * sticking.post.angular_velocity.value();
        assert!(u_after.abs() < 1e-12);
    }
}
