//! Action, phase space, Noether charges, time reversal, inertial frames and
//! similarity for simple mechanical systems.
//!
//! All internal arithmetic is `f64` in SI units. Public entry points take and
//! return typed quantities from `echo_core::units`; auxiliary values whose SI
//! dimension has no alias are documented with their unit.
//!
//! Terms: PH-01-030, PH-01-031, PH-01-032, PH-01-034, PH-01-036, PH-01-037,
//! PH-01-041

use echo_core::units::{
    Acceleration, AngularMomentum, Energy, Length, Mass, Momentum, Time, Velocity,
};

/// Path of a one-dimensional oscillator sampled at integer steps.
///
/// Terms: PH-01-030, PH-01-032, PH-01-036
#[derive(Debug, Clone, PartialEq)]
pub struct OscillatorPath {
    /// Sample times.
    pub times: Vec<Time>,
    /// Positions.
    pub positions: Vec<Length>,
    /// Velocities.
    pub velocities: Vec<Velocity>,
}

/// Result of a forward-and-back time-reversal test.
///
/// Terms: PH-01-036
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RoundTripError {
    /// Final position error after reversing velocity and returning.
    pub position: Length,
    /// Final velocity error after the second velocity reversal.
    pub velocity: Velocity,
}

/// Two equal masses in two dimensions with a central spring interaction.
///
/// Terms: PH-01-034
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TwoBodyState {
    /// Positions of bodies 1 and 2 in metres.
    pub positions: [[Length; 2]; 2],
    /// Velocities of bodies 1 and 2 in m/s.
    pub velocities: [[Velocity; 2]; 2],
}

/// Sampled path of a two-body central system.
///
/// Terms: PH-01-034
#[derive(Debug, Clone, PartialEq)]
pub struct TwoBodyPath {
    /// Sample times.
    pub times: Vec<Time>,
    /// Positions of bodies 1 and 2.
    pub positions: Vec<[[Length; 2]; 2]>,
    /// Velocities of bodies 1 and 2.
    pub velocities: Vec<[[Velocity; 2]; 2]>,
}

/// A two-dimensional pose in a frame.
///
/// Terms: PH-01-037
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameState2 {
    /// Position in the frame (m).
    pub position: [Length; 2],
    /// Coordinate velocity in the frame (m/s).
    pub velocity: [Velocity; 2],
}

/// A point in a frame with its velocity, both in SI units.
///
/// Terms: PH-01-037
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FramePoint2 {
    /// Position vector components (m).
    pub position: [f64; 2],
    /// Velocity vector components (m/s).
    pub velocity: [f64; 2],
}

/// Discrete Lagrangian of the harmonic oscillator with left-endpoint potential.
///
/// `L_d(q0, q1) = m (q1-q0)^2/(2 h) - h k q0^2/2`, in J s.
///
/// Terms: PH-01-030, PH-01-031
pub fn discrete_lagrangian(mass: Mass, stiffness: f64, h: Time, q0: Length, q1: Length) -> f64 {
    let m = mass.value();
    let h = h.value();
    let dq = q1.value() - q0.value();
    0.5 * m * dq * dq / h - 0.5 * stiffness * h * q0.value() * q0.value()
}

/// Integrates the harmonic oscillator with the variational (Störmer–Verlet) map
/// obtained from the discrete action.
///
/// The equation of motion is `m q'' = -k q`, with `k` in N/m.
///
/// Terms: PH-01-030, PH-01-031, PH-01-032, PH-01-036
pub fn variational_integrator(
    mass: Mass,
    stiffness: f64,
    dt: Time,
    steps: usize,
    q0: Length,
    v0: Velocity,
) -> OscillatorPath {
    let m = mass.value();
    let k = stiffness;
    let h = dt.value();
    let mut q = q0.value();
    let mut v = v0.value();
    let mut times = Vec::with_capacity(steps + 1);
    let mut positions = Vec::with_capacity(steps + 1);
    let mut velocities = Vec::with_capacity(steps + 1);
    times.push(Time::new(0.0));
    positions.push(Length::new(q));
    velocities.push(Velocity::new(v));
    for step in 1..=steps {
        let half = v - 0.5 * h * (k / m) * q;
        q += h * half;
        v = half - 0.5 * h * (k / m) * q;
        times.push(Time::new(step as f64 * h));
        positions.push(Length::new(q));
        velocities.push(Velocity::new(v));
    }
    OscillatorPath {
        times,
        positions,
        velocities,
    }
}

/// Discrete action sum of `discrete_lagrangian` along a path, in J s.
///
/// Terms: PH-01-030, PH-01-031
pub fn discrete_action(mass: Mass, stiffness: f64, path: &OscillatorPath) -> f64 {
    path.positions
        .windows(2)
        .zip(path.times.windows(2))
        .map(|(q, t)| discrete_lagrangian(mass, stiffness, t[1] - t[0], q[0], q[1]))
        .sum()
}

/// Continuum action `∫ (T - V) dt` evaluated with the trapezoidal rule, in J s.
///
/// Terms: PH-01-030
pub fn continuum_action(mass: Mass, stiffness: f64, path: &OscillatorPath) -> f64 {
    let m = mass.value();
    let lagrangian = |q: Length, v: Velocity| -> f64 {
        let q = q.value();
        let v = v.value();
        0.5 * m * v * v - 0.5 * stiffness * q * q
    };
    let mut sum = 0.0;
    for i in 1..path.positions.len() {
        let lag_prev = lagrangian(path.positions[i - 1], path.velocities[i - 1]);
        let lag = lagrangian(path.positions[i], path.velocities[i]);
        let h = (path.times[i] - path.times[i - 1]).value();
        sum += 0.5 * (lag + lag_prev) * h;
    }
    sum
}

/// Discrete Euler–Lagrange residual at an interior point, in kg m/s.
///
/// Terms: PH-01-031
pub fn discrete_euler_lagrange_residual(
    mass: Mass,
    stiffness: f64,
    h: Time,
    q_prev: Length,
    q_cur: Length,
    q_next: Length,
) -> f64 {
    let m = mass.value();
    let h = h.value();
    let qp = q_prev.value();
    let q0 = q_cur.value();
    let qn = q_next.value();
    m / h * (2.0 * q0 - qp - qn) - h * stiffness * q0
}

/// Phase-space area `∮ p dq` enclosed by the sampled path, in J s.
///
/// The path is closed by the segment from the last to the first point.
///
/// Terms: PH-01-030, PH-01-032
pub fn phase_space_area(path: &OscillatorPath) -> AngularMomentum {
    let mut area = 0.0;
    let n = path.positions.len();
    for i in 0..n {
        let j = (i + 1) % n;
        let q0 = path.positions[i].value();
        let q1 = path.positions[j].value();
        let p0 = path.velocities[i].value();
        let p1 = path.velocities[j].value();
        area += 0.5 * (p0 + p1) * (q1 - q0);
    }
    AngularMomentum::new(area)
}

/// Integrates a two-body system with the central force `F_1 = -k (r_1 - r_2)`
/// using velocity Verlet. `stiffness` is in N/m.
///
/// Terms: PH-01-034
pub fn integrate_central_pair(
    mass1: Mass,
    mass2: Mass,
    stiffness: f64,
    dt: Time,
    steps: usize,
    initial: &TwoBodyState,
) -> TwoBodyPath {
    let m1 = mass1.value();
    let m2 = mass2.value();
    let h = dt.value();
    let mut x1 = [
        initial.positions[0][0].value(),
        initial.positions[0][1].value(),
    ];
    let mut x2 = [
        initial.positions[1][0].value(),
        initial.positions[1][1].value(),
    ];
    let mut v1 = [
        initial.velocities[0][0].value(),
        initial.velocities[0][1].value(),
    ];
    let mut v2 = [
        initial.velocities[1][0].value(),
        initial.velocities[1][1].value(),
    ];
    let accel = |x1: [f64; 2], x2: [f64; 2]| -> ([f64; 2], [f64; 2]) {
        let rx = x1[0] - x2[0];
        let ry = x1[1] - x2[1];
        // Force on body 1 is -k (r1 - r2).
        let a1 = [-stiffness * rx / m1, -stiffness * ry / m1];
        let a2 = [stiffness * rx / m2, stiffness * ry / m2];
        (a1, a2)
    };
    let (mut a1, mut a2) = accel(x1, x2);
    let mut times = Vec::with_capacity(steps + 1);
    let mut positions = Vec::with_capacity(steps + 1);
    let mut velocities = Vec::with_capacity(steps + 1);
    let push = |times: &mut Vec<Time>,
                positions: &mut Vec<[[Length; 2]; 2]>,
                velocities: &mut Vec<[[Velocity; 2]; 2]>,
                t: f64,
                x1: [f64; 2],
                x2: [f64; 2],
                v1: [f64; 2],
                v2: [f64; 2]| {
        times.push(Time::new(t));
        positions.push([
            [Length::new(x1[0]), Length::new(x1[1])],
            [Length::new(x2[0]), Length::new(x2[1])],
        ]);
        velocities.push([
            [Velocity::new(v1[0]), Velocity::new(v1[1])],
            [Velocity::new(v2[0]), Velocity::new(v2[1])],
        ]);
    };
    push(
        &mut times,
        &mut positions,
        &mut velocities,
        0.0,
        x1,
        x2,
        v1,
        v2,
    );
    for step in 1..=steps {
        for d in 0..2 {
            x1[d] += h * v1[d] + 0.5 * h * h * a1[d];
            x2[d] += h * v2[d] + 0.5 * h * h * a2[d];
        }
        let (na1, na2) = accel(x1, x2);
        for d in 0..2 {
            v1[d] += 0.5 * h * (a1[d] + na1[d]);
            v2[d] += 0.5 * h * (a2[d] + na2[d]);
        }
        a1 = na1;
        a2 = na2;
        push(
            &mut times,
            &mut positions,
            &mut velocities,
            step as f64 * h,
            x1,
            x2,
            v1,
            v2,
        );
    }
    TwoBodyPath {
        times,
        positions,
        velocities,
    }
}

/// Total momentum of the two-body state.
///
/// Terms: PH-01-034
pub fn total_momentum(mass1: Mass, mass2: Mass, state: &TwoBodyState) -> [Momentum; 2] {
    let m1 = mass1.value();
    let m2 = mass2.value();
    [
        Momentum::new(m1 * state.velocities[0][0].value() + m2 * state.velocities[1][0].value()),
        Momentum::new(m1 * state.velocities[0][1].value() + m2 * state.velocities[1][1].value()),
    ]
}

/// Total angular momentum about the origin in the z direction.
///
/// Terms: PH-01-034
pub fn angular_momentum_z(mass1: Mass, mass2: Mass, state: &TwoBodyState) -> AngularMomentum {
    let m1 = mass1.value();
    let m2 = mass2.value();
    let mut total = 0.0;
    for (m, i) in [(m1, 0usize), (m2, 1)] {
        let x = state.positions[i][0].value();
        let y = state.positions[i][1].value();
        let vx = state.velocities[i][0].value();
        let vy = state.velocities[i][1].value();
        total += m * (x * vy - y * vx);
    }
    AngularMomentum::new(total)
}

/// Total energy (kinetic plus central spring potential) of the two-body state.
///
/// Terms: PH-01-034
pub fn total_energy(mass1: Mass, mass2: Mass, stiffness: f64, state: &TwoBodyState) -> Energy {
    let m1 = mass1.value();
    let m2 = mass2.value();
    let mut kinetic = 0.0;
    for (m, i) in [(m1, 0usize), (m2, 1)] {
        let vx = state.velocities[i][0].value();
        let vy = state.velocities[i][1].value();
        kinetic += 0.5 * m * (vx * vx + vy * vy);
    }
    let dx = state.positions[0][0].value() - state.positions[1][0].value();
    let dy = state.positions[0][1].value() - state.positions[1][1].value();
    Energy::new(kinetic + 0.5 * stiffness * (dx * dx + dy * dy))
}

/// Forward and back integration of the harmonic oscillator with velocity reversal
/// at the midpoint (time-reversal test).
///
/// Terms: PH-01-036
pub fn round_trip_error(
    mass: Mass,
    stiffness: f64,
    dt: Time,
    steps: usize,
    q0: Length,
    v0: Velocity,
) -> RoundTripError {
    let forward = variational_integrator(mass, stiffness, dt, steps, q0, v0);
    let q_mid = *forward.positions.last().unwrap_or(&q0);
    let v_mid = *forward.velocities.last().unwrap_or(&v0);
    let back = variational_integrator(mass, stiffness, dt, steps, q_mid, -v_mid);
    let q_end = *back.positions.last().unwrap_or(&q_mid);
    let v_end = *back.velocities.last().unwrap_or(&(-v_mid));
    RoundTripError {
        position: q_end - q0,
        velocity: -v_end - v0,
    }
}

/// Forward explicit-Euler path of the harmonic oscillator (not time reversible).
///
/// Terms: PH-01-036
pub fn euler_oscillator_path(
    mass: Mass,
    stiffness: f64,
    dt: Time,
    steps: usize,
    q0: Length,
    v0: Velocity,
) -> OscillatorPath {
    let m = mass.value();
    let h = dt.value();
    let mut q = q0.value();
    let mut v = v0.value();
    let mut times = Vec::with_capacity(steps + 1);
    let mut positions = Vec::with_capacity(steps + 1);
    let mut velocities = Vec::with_capacity(steps + 1);
    times.push(Time::new(0.0));
    positions.push(Length::new(q));
    velocities.push(Velocity::new(v));
    for step in 1..=steps {
        let q_new = q + h * v;
        let v_new = v - h * (stiffness / m) * q;
        q = q_new;
        v = v_new;
        times.push(Time::new(step as f64 * h));
        positions.push(Length::new(q));
        velocities.push(Velocity::new(v));
    }
    OscillatorPath {
        times,
        positions,
        velocities,
    }
}

/// Same round-trip test with explicit Euler, which is not time reversible.
///
/// Terms: PH-01-036
pub fn euler_round_trip_error(
    mass: Mass,
    stiffness: f64,
    dt: Time,
    steps: usize,
    q0: Length,
    v0: Velocity,
) -> RoundTripError {
    let m = mass.value();
    let k = stiffness;
    let h = dt.value();
    let mut q = q0.value();
    let mut v = v0.value();
    for _ in 0..steps {
        let q_new = q + h * v;
        let v_new = v - h * (k / m) * q;
        q = q_new;
        v = v_new;
    }
    v = -v;
    for _ in 0..steps {
        let q_new = q + h * v;
        let v_new = v - h * (k / m) * q;
        q = q_new;
        v = v_new;
    }
    v = -v;
    RoundTripError {
        position: Length::new(q - q0.value()),
        velocity: Velocity::new(v - v0.value()),
    }
}

/// Free-particle straight-line motion in an inertial frame at time `t` (m).
///
/// Terms: PH-01-037
pub fn inertial_free(position: [Length; 2], velocity: [Velocity; 2], t: Time) -> [Length; 2] {
    let dt = t.value();
    [
        Length::new(position[0].value() + velocity[0].value() * dt),
        Length::new(position[1].value() + velocity[1].value() * dt),
    ]
}

/// Integrates a free particle in an inertial frame by constant-velocity stepping.
///
/// Terms: PH-01-037
pub fn integrate_inertial_free(initial: FrameState2, dt: Time, steps: usize) -> FrameState2 {
    let h = dt.value();
    let mut x = [initial.position[0].value(), initial.position[1].value()];
    let v = [initial.velocity[0].value(), initial.velocity[1].value()];
    for _ in 0..steps {
        for d in 0..2 {
            x[d] += h * v[d];
        }
    }
    FrameState2 {
        position: [Length::new(x[0]), Length::new(x[1])],
        velocity: [Velocity::new(v[0]), Velocity::new(v[1])],
    }
}

/// Initial state in a frame rotating at `omega` (rad/s) for a particle at rest in
/// the inertial frame's coordinate representation.
///
/// Terms: PH-01-037
pub fn rotating_frame_initial(
    position: [Length; 2],
    velocity: [Velocity; 2],
    omega: f64,
) -> FrameState2 {
    let x = position[0].value();
    let y = position[1].value();
    let vx = velocity[0].value();
    let vy = velocity[1].value();
    // v' = v - Omega x r with Omega = (0, 0, omega)
    FrameState2 {
        position,
        velocity: [Velocity::new(vx + omega * y), Velocity::new(vy - omega * x)],
    }
}

/// Right-hand side of the rotating-frame free particle:
/// `r'' = -2 Omega x v' - Omega x (Omega x r')`.
///
/// `omega` is in rad/s; state values are SI.
///
/// Terms: PH-01-037
fn rotating_free_derivative(state: [f64; 4], omega: f64) -> [f64; 4] {
    let [x, y, vx, vy] = state;
    let ax = 2.0 * omega * vy + omega * omega * x;
    let ay = -2.0 * omega * vx + omega * omega * y;
    [vx, vy, ax, ay]
}

fn rk4_rotating_free_step(state: [f64; 4], omega: f64, h: f64) -> [f64; 4] {
    let k1 = rotating_free_derivative(state, omega);
    let mut mid = [0.0; 4];
    for i in 0..4 {
        mid[i] = state[i] + 0.5 * h * k1[i];
    }
    let k2 = rotating_free_derivative(mid, omega);
    for i in 0..4 {
        mid[i] = state[i] + 0.5 * h * k2[i];
    }
    let k3 = rotating_free_derivative(mid, omega);
    for i in 0..4 {
        mid[i] = state[i] + h * k3[i];
    }
    let k4 = rotating_free_derivative(mid, omega);
    let mut out = state;
    for i in 0..4 {
        out[i] = state[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    out
}

/// Integrates a free particle in a rotating frame using the apparent Coriolis
/// and centrifugal accelerations with RK4, keeping samples every `stride` steps.
///
/// Terms: PH-01-037
pub fn integrate_rotating_free_path(
    initial: FrameState2,
    omega: f64,
    dt: Time,
    steps: usize,
    stride: usize,
) -> Vec<(Time, FrameState2)> {
    let h = dt.value();
    let mut s = [
        initial.position[0].value(),
        initial.position[1].value(),
        initial.velocity[0].value(),
        initial.velocity[1].value(),
    ];
    let sample_stride = stride.max(1);
    let mut path = Vec::new();
    for step in 0..=steps {
        if step % sample_stride == 0 || step == steps {
            path.push((
                Time::new(step as f64 * h),
                FrameState2 {
                    position: [Length::new(s[0]), Length::new(s[1])],
                    velocity: [Velocity::new(s[2]), Velocity::new(s[3])],
                },
            ));
        }
        if step < steps {
            s = rk4_rotating_free_step(s, omega, h);
        }
    }
    path
}

/// Integrates a free particle in a rotating frame using the apparent Coriolis
/// and centrifugal accelerations with RK4.
///
/// Terms: PH-01-037
pub fn integrate_rotating_free(
    initial: FrameState2,
    omega: f64,
    dt: Time,
    steps: usize,
) -> FrameState2 {
    let path = integrate_rotating_free_path(initial, omega, dt, steps, steps.max(1));
    match path.last() {
        Some((_, state)) => *state,
        None => initial,
    }
}

/// Analytic free-particle motion in the rotating frame.
///
/// Terms: PH-01-037
pub fn analytic_rotating_free(
    position: [Length; 2],
    velocity: [Velocity; 2],
    omega: f64,
    t: Time,
) -> FrameState2 {
    let dt = t.value();
    let (x0, y0) = (position[0].value(), position[1].value());
    let (vx0, vy0) = (velocity[0].value(), velocity[1].value());
    let x_in = x0 + vx0 * dt;
    let y_in = y0 + vy0 * dt;
    let vx_in = vx0;
    let vy_in = vy0;
    // rotating velocity components before rotating the vector: v - Omega x r
    let vpx_in = vx_in + omega * y_in;
    let vpy_in = vy_in - omega * x_in;
    let theta = omega * dt;
    let (s, c) = theta.sin_cos();
    // R(-theta)
    let x_rot = c * x_in + s * y_in;
    let y_rot = -s * x_in + c * y_in;
    let vx_rot = c * vpx_in + s * vpy_in;
    let vy_rot = -s * vpx_in + c * vpy_in;
    FrameState2 {
        position: [Length::new(x_rot), Length::new(y_rot)],
        velocity: [Velocity::new(vx_rot), Velocity::new(vy_rot)],
    }
}

/// Small-angle pendulum period from `T = 2π sqrt(L/g)`.
///
/// Terms: PH-01-041
pub fn pendulum_period_analytic(length: Length, gravity: Acceleration) -> Time {
    let l = length.value();
    let g = gravity.value();
    Time::new(std::f64::consts::TAU * (l / g).sqrt())
}

/// Analytic and numerical period together with the sampled angle trajectory.
///
/// Terms: PH-01-041
pub type PendulumTrace = (Time, Time, Vec<(Time, f64)>);

/// One small-angle pendulum trajectory `θ(t)` integrated by velocity Verlet.
///
/// Returns the analytic period, the numerical period (four times the first
/// zero crossing) and the sampled trajectory `(time, angle)`.
///
/// Terms: PH-01-041
pub fn pendulum_period_numeric(
    length: Length,
    gravity: Acceleration,
    amplitude: f64,
    dt: Time,
    max_steps: usize,
) -> Result<PendulumTrace, &'static str> {
    let l = length.value();
    let g = gravity.value();
    if !(l.is_finite() && l > 0.0 && g.is_finite() && g > 0.0 && amplitude.is_finite()) {
        return Err("pendulum length and gravity must be positive");
    }
    let h = dt.value();
    if !(h.is_finite() && h > 0.0) {
        return Err("time step must be positive");
    }
    let omega2 = g / l;
    let mut theta = amplitude;
    let mut rate = 0.0;
    let mut samples = Vec::new();
    samples.push((Time::new(0.0), theta));
    let mut prev_t = 0.0;
    let mut period_num = None;
    for step in 1..=max_steps {
        let half = rate - 0.5 * h * omega2 * theta;
        theta += h * half;
        rate = half - 0.5 * h * omega2 * theta;
        let t = step as f64 * h;
        samples.push((Time::new(t), theta));
        if theta <= 0.0 && prev_t >= 0.0 && period_num.is_none() {
            // Linear interpolation between previous and current point.
            let prev_theta = samples[samples.len() - 2].1;
            let frac = if (prev_theta - theta).abs() > 0.0 {
                prev_theta / (prev_theta - theta)
            } else {
                0.0
            };
            let t_cross = prev_t + frac * h;
            period_num = Some(Time::new(4.0 * t_cross));
            break;
        }
        prev_t = t;
    }
    let period_num = period_num.ok_or("pendulum did not complete a quarter period")?;
    Ok((
        pendulum_period_analytic(length, gravity),
        period_num,
        samples,
    ))
}

/// Dimensionless period `T sqrt(g/L)` of the small-angle pendulum.
///
/// Terms: PH-01-041
pub fn dimensionless_period(period: Time, length: Length, gravity: Acceleration) -> f64 {
    let l = length.value();
    let g = gravity.value();
    period.value() * (g / l).sqrt()
}

// keep the raw frame helper used by tests/labs without exposing unused fields
impl FrameState2 {
    /// Converts to plain SI components.
    pub fn to_point(self) -> FramePoint2 {
        FramePoint2 {
            position: [self.position[0].value(), self.position[1].value()],
            velocity: [self.velocity[0].value(), self.velocity[1].value()],
        }
    }
}
