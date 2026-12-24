//! Centre-of-mass motion and constrained motion (a two-mass spring pair and a
//! particle constrained to a frictionless incline by projection).
//!
//! Terms: PH-03-012, PH-03-014

use echo_core::units::{
    Acceleration, Dimensionless, Energy, Force, Length, Mass, Momentum, Time, Velocity,
};

use super::{KinematicsError, Stiffness, ensure_finite, ensure_positive};

/// A point mass in the plane with `[x, y]` position and velocity.
///
/// Terms: PH-03-012, PH-03-014
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PointMass2 {
    /// Mass in kg.
    pub mass: Mass,
    /// Position `[x, y]` in m.
    pub position: [Length; 2],
    /// Velocity `[vx, vy]` in m s⁻¹.
    pub velocity: [Velocity; 2],
}

/// Centre of mass position and velocity of a non-empty set of point masses.
///
/// Terms: PH-03-012
pub fn center_of_mass(
    points: &[PointMass2],
) -> Result<([Length; 2], [Velocity; 2]), KinematicsError> {
    if points.is_empty() {
        return Err(KinematicsError::EmptySystem);
    }
    let mut total_mass = 0.0;
    let mut rx = 0.0;
    let mut ry = 0.0;
    let mut vx = 0.0;
    let mut vy = 0.0;
    for p in points {
        ensure_positive(p.mass.value(), "mass")?;
        for v in [
            p.position[0].value(),
            p.position[1].value(),
            p.velocity[0].value(),
            p.velocity[1].value(),
        ] {
            ensure_finite(v, "state")?;
        }
        let m = p.mass.value();
        total_mass += m;
        rx += m * p.position[0].value();
        ry += m * p.position[1].value();
        vx += m * p.velocity[0].value();
        vy += m * p.velocity[1].value();
    }
    if total_mass <= 0.0 {
        return Err(KinematicsError::NotPositive { name: "mass" });
    }
    Ok((
        [Length::new(rx / total_mass), Length::new(ry / total_mass)],
        [
            Velocity::new(vx / total_mass),
            Velocity::new(vy / total_mass),
        ],
    ))
}

/// Total linear momentum of a non-empty set of point masses.
///
/// Terms: PH-03-012
pub fn total_momentum(points: &[PointMass2]) -> Result<[Momentum; 2], KinematicsError> {
    if points.is_empty() {
        return Err(KinematicsError::EmptySystem);
    }
    let mut px = 0.0;
    let mut py = 0.0;
    for p in points {
        ensure_positive(p.mass.value(), "mass")?;
        ensure_finite(p.velocity[0].value(), "velocity_x")?;
        ensure_finite(p.velocity[1].value(), "velocity_y")?;
        let m = p.mass.value();
        px += m * p.velocity[0].value();
        py += m * p.velocity[1].value();
    }
    Ok([Momentum::new(px), Momentum::new(py)])
}

fn pair_accelerations(
    a: &PointMass2,
    b: &PointMass2,
    stiffness: Stiffness,
    rest_length: Length,
    gravity: [Acceleration; 2],
) -> Result<[[Acceleration; 2]; 2], KinematicsError> {
    let dx = a.position[0].value() - b.position[0].value();
    let dy = a.position[1].value() - b.position[1].value();
    let distance = (dx * dx + dy * dy).sqrt();
    if distance == 0.0 {
        return Err(KinematicsError::OutOfRange { name: "separation" });
    }
    let extension = distance - rest_length.value();
    let magnitude = stiffness.value() * extension / distance;
    let fx = -magnitude * dx;
    let fy = -magnitude * dy;
    let ma = a.mass.value();
    let mb = b.mass.value();
    let gx = gravity[0].value();
    let gy = gravity[1].value();
    Ok([
        [
            Acceleration::new(gx + fx / ma),
            Acceleration::new(gy + fy / ma),
        ],
        [
            Acceleration::new(gx - fx / mb),
            Acceleration::new(gy - fy / mb),
        ],
    ])
}

/// One velocity-Verlet step of two point masses joined by a spring under a uniform
/// external acceleration (for example uniform gravity).
///
/// The spring forces are equal and opposite, so their contribution to the total
/// momentum and to the centre-of-mass acceleration cancels exactly.
///
/// Terms: PH-03-012
pub fn pair_spring_step(
    a: PointMass2,
    b: PointMass2,
    stiffness: Stiffness,
    rest_length: Length,
    gravity: [Acceleration; 2],
    dt: Time,
) -> Result<(PointMass2, PointMass2), KinematicsError> {
    ensure_positive(a.mass.value(), "mass_a")?;
    ensure_positive(b.mass.value(), "mass_b")?;
    ensure_positive(stiffness.value(), "stiffness")?;
    ensure_finite(rest_length.value(), "rest_length")?;
    ensure_finite(gravity[0].value(), "gravity_x")?;
    ensure_finite(gravity[1].value(), "gravity_y")?;
    ensure_finite(dt.value(), "dt")?;
    let h = dt.value();
    let acc0 = pair_accelerations(&a, &b, stiffness, rest_length, gravity)?;

    let next_position = |p: &PointMass2, acc: [Acceleration; 2]| {
        [
            Length::new(
                p.position[0].value() + p.velocity[0].value() * h + 0.5 * acc[0].value() * h * h,
            ),
            Length::new(
                p.position[1].value() + p.velocity[1].value() * h + 0.5 * acc[1].value() * h * h,
            ),
        ]
    };
    let a_next = PointMass2 {
        position: next_position(&a, acc0[0]),
        ..a
    };
    let b_next = PointMass2 {
        position: next_position(&b, acc0[1]),
        ..b
    };
    let acc1 = pair_accelerations(&a_next, &b_next, stiffness, rest_length, gravity)?;

    let next_velocity = |p: &PointMass2, acc0: [Acceleration; 2], acc1: [Acceleration; 2]| {
        [
            Velocity::new(p.velocity[0].value() + 0.5 * (acc0[0].value() + acc1[0].value()) * h),
            Velocity::new(p.velocity[1].value() + 0.5 * (acc0[1].value() + acc1[1].value()) * h),
        ]
    };
    Ok((
        PointMass2 {
            velocity: next_velocity(&a, acc0[0], acc1[0]),
            ..a_next
        },
        PointMass2 {
            velocity: next_velocity(&b, acc0[1], acc1[1]),
            ..b_next
        },
    ))
}

/// State of a particle constrained to a line through the origin inclined at
/// `angle` below the horizontal (`x` right, `y` up).
///
/// Terms: PH-03-014
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InclineState {
    /// Mass in kg.
    pub mass: Mass,
    /// Position `[x, y]` in m (must satisfy the constraint).
    pub position: [Length; 2],
    /// Velocity `[vx, vy]` in m s⁻¹ (tangent to the incline).
    pub velocity: [Velocity; 2],
}

/// Result of one projected step on the frictionless incline.
///
/// Terms: PH-03-014
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InclineStep {
    /// Updated state on the constraint.
    pub state: InclineState,
    /// Impulse of the constraint force over the step, `[Jx, Jy]` in N s.
    pub constraint_impulse: [Momentum; 2],
    /// Work done by the constraint force over the step in J.
    pub constraint_work: Energy,
}

/// One step on a frictionless incline with constraint projection.
///
/// The unconstrained gravity step is followed by a projection of the position and
/// velocity onto the incline. The projection impulse is mass times the velocity
/// correction; it is normal to the incline, so its work against the tangential
/// velocity is zero up to rounding.
///
/// # Errors
///
/// Rejects non-positive mass, non-finite inputs and angles outside `0..π/2`.
///
/// Terms: PH-03-014
pub fn incline_project_step(
    state: InclineState,
    gravity: Acceleration,
    angle: Dimensionless,
    dt: Time,
) -> Result<InclineStep, KinematicsError> {
    ensure_positive(state.mass.value(), "mass")?;
    ensure_finite(gravity.value(), "gravity")?;
    ensure_finite(angle.value(), "angle")?;
    ensure_finite(dt.value(), "dt")?;
    let theta = angle.value();
    if !(theta > 0.0 && theta < core::f64::consts::FRAC_PI_2) {
        return Err(KinematicsError::OutOfRange { name: "angle" });
    }
    let h = dt.value();
    let u = [theta.cos(), -theta.sin()];
    let gravity_vec = [0.0, -gravity.value()];

    let pos_old = [state.position[0].value(), state.position[1].value()];
    let vel_old = [state.velocity[0].value(), state.velocity[1].value()];

    let pos_free = [
        pos_old[0] + vel_old[0] * h + 0.5 * gravity_vec[0] * h * h,
        pos_old[1] + vel_old[1] * h + 0.5 * gravity_vec[1] * h * h,
    ];
    let vel_free = [
        vel_old[0] + gravity_vec[0] * h,
        vel_old[1] + gravity_vec[1] * h,
    ];

    let pos_dot = pos_free[0] * u[0] + pos_free[1] * u[1];
    let vel_dot = vel_free[0] * u[0] + vel_free[1] * u[1];
    let pos_new = [pos_dot * u[0], pos_dot * u[1]];
    let vel_new = [vel_dot * u[0], vel_dot * u[1]];

    let m = state.mass.value();
    let jx = m * (vel_new[0] - vel_free[0]);
    let jy = m * (vel_new[1] - vel_free[1]);
    let avg_vel = [
        0.5 * (vel_old[0] + vel_new[0]),
        0.5 * (vel_old[1] + vel_new[1]),
    ];
    let work = jx * avg_vel[0] + jy * avg_vel[1];

    Ok(InclineStep {
        state: InclineState {
            mass: state.mass,
            position: [Length::new(pos_new[0]), Length::new(pos_new[1])],
            velocity: [Velocity::new(vel_new[0]), Velocity::new(vel_new[1])],
        },
        constraint_impulse: [Momentum::new(jx), Momentum::new(jy)],
        constraint_work: Energy::new(work),
    })
}

/// Constraint force from a constraint impulse and step `dt`.
///
/// # Errors
///
/// Rejects a non-positive step.
///
/// Terms: PH-03-014
pub fn force_from_impulse(impulse: [Momentum; 2], dt: Time) -> Result<[Force; 2], KinematicsError> {
    ensure_positive(dt.value(), "dt")?;
    let h = dt.value();
    Ok([
        Force::new(impulse[0].value() / h),
        Force::new(impulse[1].value() / h),
    ])
}
