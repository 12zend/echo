//! Jumping projectile motion and spring-damper landing (PH-03-054).
//!
//! Two models:
//!
//! 1. Projectile launched from the ground at speed `v0` and angle `θ` in
//!    uniform gravity `g`: `z'' = −g`, `x' = v0 cos θ`. The exact flight time
//!    `2 v0 sin θ / g`, apex `v0² sin² θ / (2 g)` and range
//!    `v0² sin(2θ) / g` are derived from the same equation.
//! 2. Vertical landing on a massless spring-damper leg with rest length `l0`,
//!    stiffness `k` and damping `c`. With `z` measured upward and the foot on
//!    the floor, the leg force is `F_leg = max(0, k(l0 − z) − c z')` while
//!    compressed and zero otherwise. Thus for contact
//!
//!    ```text
//!    m z'' = −m g + k(l0 − z) − c z'.
//!    ```
//!
//!    For an underdamped leg (`c < 2 sqrt(k m)`) this is a damped harmonic
//!    oscillator about `z_eq = l0 − m g/k` with closed-form solution. The
//!    integrator is velocity Verlet.
//!
//! Leg stiffness and damping are scene values based on a spring-like human leg
//! order of magnitude; they were not verified against a biomechanics source in
//! this task (未照合). Blickhan (1989) is the spring-loaded inverted pendulum
//! reference named in card PH-03-054 (bibliographic details not re-opened).
//!
//! Terms: PH-03-054

use echo_core::units::{Acceleration, Dimensionless, Force, Length, Mass, Time, Velocity};

use super::{ContactMotionError, DampingCoefficient, SpringStiffness, ensure_positive};

/// Error type of this module.
///
/// Terms: PH-03-054
pub type JumpError = ContactMotionError;

/// Base leg spring stiffness of the lab scene (N m^-1, representative order of magnitude, 未照合).
///
/// Terms: PH-03-054
pub const BASE_LEG_STIFFNESS: f64 = 15_000.0;

/// Base leg damping coefficient of the lab scene (N s m^-1, representative, 未照合).
///
/// Terms: PH-03-054
pub const BASE_LEG_DAMPING: f64 = 300.0;

/// One point of the projectile trajectory.
///
/// Terms: PH-03-054
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ProjectilePoint {
    /// Time (s).
    pub time: Time,
    /// Horizontal position (m).
    pub x: Length,
    /// Height above the launch plane (m).
    pub z: Length,
}

/// Result of a projectile jump.
///
/// Terms: PH-03-054
#[derive(Debug, Clone, PartialEq)]
pub struct ProjectileResult {
    /// Time history from launch to landing.
    pub points: Vec<ProjectilePoint>,
    /// Flight time (s).
    pub flight_time: Time,
    /// Maximum height (m).
    pub apex: Length,
    /// Horizontal range (m), signed along the launch direction.
    pub range: Length,
}

/// Simulates a projectile launched from the origin over a horizontal plane.
///
/// # Errors
///
/// Returns an error for non-positive speed or gravity, an angle outside
/// `(0, π)`, or non-finite input.
///
/// Terms: PH-03-054
pub fn simulate_projectile(
    speed: Velocity,
    angle: Dimensionless,
    gravity: Acceleration,
) -> Result<ProjectileResult, JumpError> {
    let v0 = speed.value();
    let th = angle.value();
    let g = gravity.value();
    ensure_positive(v0, "speed")?;
    ensure_positive(g, "gravity")?;
    if !th.is_finite() || th <= 0.0 || th >= core::f64::consts::PI {
        return Err(JumpError::OutOfRange { name: "angle" });
    }
    let vx = v0 * th.cos();
    let vz0 = v0 * th.sin();
    if vz0 <= 0.0 {
        return Err(JumpError::OutOfRange { name: "angle" });
    }
    let t_est = 2.0 * vz0 / g;
    let steps = 4000usize;
    let dt = t_est / steps as f64;
    let mut x = 0.0;
    let mut z = 0.0;
    let mut vz = vz0;
    let mut t = 0.0;
    let mut apex: f64 = 0.0;
    let mut points = vec![ProjectilePoint {
        time: Time::new(0.0),
        x: Length::new(0.0),
        z: Length::new(0.0),
    }];
    let (t_flight, x_range) = loop {
        let z_new = z + vz * dt - 0.5 * g * dt * dt;
        let vz_new = vz - g * dt;
        if z_new <= 0.0 {
            // Solve z + vz τ - ½ g τ² = 0 within the step.
            let disc = (vz * vz + 2.0 * g * z).max(0.0);
            let tau = (vz + disc.sqrt()) / g;
            let tau = tau.clamp(0.0, dt);
            let x_cross = x + vx * tau;
            // Update apex using the exact vertex in this final step if needed.
            if vz > 0.0 && vz_new < 0.0 {
                let tv = vz / g;
                if tv <= tau {
                    let zv = z + vz * tv - 0.5 * g * tv * tv;
                    apex = apex.max(zv);
                }
            }
            points.push(ProjectilePoint {
                time: Time::new(t + tau),
                x: Length::new(x_cross),
                z: Length::new(0.0),
            });
            break (t + tau, x_cross);
        }
        if vz > 0.0 && vz_new <= 0.0 {
            let tv = vz / g;
            let zv = z + vz * tv - 0.5 * g * tv * tv;
            apex = apex.max(zv);
        }
        apex = apex.max(z_new);
        x += vx * dt;
        z = z_new;
        vz = vz_new;
        t += dt;
        points.push(ProjectilePoint {
            time: Time::new(t),
            x: Length::new(x),
            z: Length::new(z),
        });
    };
    Ok(ProjectileResult {
        points,
        flight_time: Time::new(t_flight),
        apex: Length::new(apex),
        range: Length::new(x_range),
    })
}

/// One point of the spring-damper landing.
///
/// Terms: PH-03-054
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandingPoint {
    /// Time (s).
    pub time: Time,
    /// Body height `z` above the floor (m).
    pub height: Length,
    /// Vertical velocity (m s^-1, up positive).
    pub velocity: Velocity,
    /// Upward leg force (N, non-negative).
    pub leg_force: Force,
}

/// Result of a vertical landing on a spring-damper leg.
///
/// Terms: PH-03-054
#[derive(Debug, Clone, PartialEq)]
pub struct LandingResult {
    /// Time history of the stance.
    pub points: Vec<LandingPoint>,
    /// Maximum leg compression `l0 − min z` (m).
    pub max_compression: Length,
    /// Time of maximum compression (s).
    pub time_of_max_compression: Time,
    /// Whether the body lifted off again during the simulation.
    pub lifted_off: bool,
    /// Upward speed at lift-off (m s^-1, zero if it did not lift off).
    pub rebound_speed: Velocity,
}

/// Simulates a body touching down at height `leg_rest_length` with downward
/// speed `impact_speed` on a spring-damper leg.
///
/// # Errors
///
/// Returns an error for non-positive mass, gravity, rest length, stiffness,
/// damping or impact speed, or non-finite input.
///
/// Terms: PH-03-054
pub fn simulate_landing(
    mass: Mass,
    gravity: Acceleration,
    leg_rest_length: Length,
    stiffness: SpringStiffness,
    damping: DampingCoefficient,
    impact_speed: Velocity,
) -> Result<LandingResult, JumpError> {
    let m = mass.value();
    let g = gravity.value();
    let l0 = leg_rest_length.value();
    let k = stiffness.value();
    let c = damping.value();
    let v_in = impact_speed.value();
    ensure_positive(m, "mass")?;
    ensure_positive(g, "gravity")?;
    ensure_positive(l0, "leg_rest_length")?;
    ensure_positive(k, "stiffness")?;
    ensure_positive(c, "damping")?;
    ensure_positive(v_in, "impact_speed")?;

    let omega0 = (k / m).sqrt();
    let gamma = c / (2.0 * m);
    let omega_eff = if gamma >= omega0 {
        omega0
    } else {
        (omega0 * omega0 - gamma * gamma).sqrt()
    };
    let dt = (2.0 * core::f64::consts::PI / omega_eff) / 50_000.0;
    let max_steps = (4.0 * 2.0 * core::f64::consts::PI / omega_eff / dt).ceil() as usize;
    let force = |z: f64, v: f64| -> f64 {
        if z < l0 {
            (k * (l0 - z) - c * v).max(0.0)
        } else {
            0.0
        }
    };
    let accel = |z: f64, v: f64| -> f64 { -g + force(z, v) / m };

    let mut z = l0;
    let mut v = -v_in;
    let mut t = 0.0;
    let mut min_z = z;
    let mut peak_time = 0.0_f64;
    let mut points = vec![LandingPoint {
        time: Time::new(0.0),
        height: Length::new(z),
        velocity: Velocity::new(v),
        leg_force: Force::new(force(z, v)),
    }];
    let mut lifted_off = false;
    let mut rebound = 0.0_f64;
    let mut min_idx = 0usize;
    for _ in 1..=max_steps {
        // Classical RK4 for the damped, velocity-dependent leg force.
        let k1z = v;
        let k1v = accel(z, v);
        let k2z = v + 0.5 * dt * k1v;
        let k2v = accel(z + 0.5 * dt * k1z, v + 0.5 * dt * k1v);
        let k3z = v + 0.5 * dt * k2v;
        let k3v = accel(z + 0.5 * dt * k2z, v + 0.5 * dt * k2v);
        let k4z = v + dt * k3v;
        let k4v = accel(z + dt * k3z, v + dt * k3v);
        let z_new = z + dt / 6.0 * (k1z + 2.0 * k2z + 2.0 * k3z + k4z);
        let v_new = v + dt / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        let t_new = t + dt;
        if z_new < min_z {
            min_z = z_new;
            peak_time = t_new;
            min_idx = points.len();
        }
        let f_leg = force(z_new, v_new);
        points.push(LandingPoint {
            time: Time::new(t_new),
            height: Length::new(z_new),
            velocity: Velocity::new(v_new),
            leg_force: Force::new(f_leg),
        });
        if z_new >= l0 && v_new > 0.0 {
            lifted_off = true;
            rebound = v_new;
            break;
        }
        z = z_new;
        v = v_new;
        t = t_new;
    }
    // Refine the sampled minimum by a local parabola through its neighbours.
    if min_idx > 0 && min_idx + 1 < points.len() {
        let p0 = points[min_idx - 1];
        let p1 = points[min_idx];
        let p2 = points[min_idx + 1];
        let h = 0.5 * ((p1.time.value() - p0.time.value()) + (p2.time.value() - p1.time.value()));
        let (z0, z1, z2) = (p0.height.value(), p1.height.value(), p2.height.value());
        let denom = z0 - 2.0 * z1 + z2;
        if h > 0.0 && denom > 0.0 {
            let shift = 0.5 * h * (z0 - z2) / denom;
            let z_vertex = z1 - (z2 - z0) * (z2 - z0) / (8.0 * denom);
            let t_vertex = p1.time.value() + shift;
            if shift.abs() <= h && z_vertex.is_finite() && t_vertex.is_finite() {
                min_z = z_vertex;
                peak_time = t_vertex;
            }
        }
    }
    Ok(LandingResult {
        points,
        max_compression: Length::new(l0 - min_z),
        time_of_max_compression: Time::new(peak_time),
        lifted_off,
        rebound_speed: Velocity::new(rebound),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn projectile_matches_closed_form() {
        let v0 = Velocity::new(3.0);
        let th = Dimensionless::new(0.8);
        let g = Acceleration::new(9.8);
        let r = simulate_projectile(v0, th, g).unwrap();
        let t_expected = 2.0 * v0.value() * th.value().sin() / g.value();
        let apex_expected = (v0.value() * th.value().sin()).powi(2) / (2.0 * g.value());
        let range_expected = v0.value().powi(2) * (2.0 * th.value()).sin() / g.value();
        assert!((r.flight_time.value() - t_expected).abs() < 1e-6 * t_expected);
        assert!((r.apex.value() - apex_expected).abs() < 1e-5 * apex_expected);
        assert!((r.range.value() - range_expected).abs() < 1e-6 * range_expected);
    }

    #[test]
    fn landing_peak_matches_damped_oscillator() {
        let m = 70.0;
        let g = 9.8;
        let l0 = 1.0;
        let k = BASE_LEG_STIFFNESS;
        let c = BASE_LEG_DAMPING;
        let v_in = 1.0;
        let r = simulate_landing(
            Mass::new(m),
            Acceleration::new(g),
            Length::new(l0),
            SpringStiffness::new(k),
            DampingCoefficient::new(c),
            Velocity::new(v_in),
        )
        .unwrap();
        assert!(r.max_compression.value() > 0.05);
        assert!(r.max_compression.value() < 0.3);
        let gamma = c / (2.0 * m);
        let w0 = (k / m).sqrt();
        let wd = (w0 * w0 - gamma * gamma).sqrt();
        let u0 = m * g / k;
        let udot0 = -v_in;
        let a = u0;
        let b = (udot0 + gamma * a) / wd;
        let cc = -gamma * a + b * wd;
        let dd = -gamma * b - a * wd;
        let mut theta = (-cc).atan2(dd);
        if theta <= 0.0 {
            theta += core::f64::consts::PI;
        }
        let t_peak = theta / wd;
        let u_peak = (-gamma * t_peak).exp() * (a * theta.cos() + b * theta.sin());
        let comp_expected = u0 - u_peak;
        assert!((r.time_of_max_compression.value() - t_peak).abs() < 1e-4 * t_peak);
        assert!((r.max_compression.value() - comp_expected).abs() < 1e-4 * comp_expected);
    }
}
