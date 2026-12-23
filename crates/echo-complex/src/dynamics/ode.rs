//! ODE trajectories and diagnostic tools: RK4 integration, Poincaré sections,
//! the simple pendulum, the van der Pol oscillator and the Lorenz system.
//!
//! State vectors in the generic utilities are dimensionless normalised
//! coordinates. The typed wrappers ([`Pendulum`], [`VanDerPol`], [`Lorenz`])
//! document the physical or normalised units of their state components.
//!
//! Terms: PH-19-001, PH-19-002, PH-19-003, PH-19-025, PH-19-027

use echo_core::units::{
    Acceleration, Dimensionless, Energy, Frequency, Length, Mass, Time, Velocity,
};

use super::DynamicsError;

/// Direction in which a trajectory crosses a Poincaré section.
///
/// Terms: PH-19-027
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CrossingDirection {
    /// From below to above the section value.
    Increasing,
    /// From above to below the section value.
    Decreasing,
}

/// A codimension-one section `state[coordinate] = value` with a crossing direction.
///
/// Terms: PH-19-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoincareSection {
    /// Index of the state component defining the plane.
    pub coordinate: usize,
    /// Section value in the same normalised coordinate.
    pub value: f64,
    /// Crossing direction that counts.
    pub direction: CrossingDirection,
}

/// A point where a trajectory crosses a Poincaré section.
///
/// Terms: PH-19-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoincarePoint<const N: usize> {
    /// Crossing time.
    pub time: Time,
    /// Interpolated state at the crossing.
    pub state: [f64; N],
}

/// One classical RK4 step of `dy/dt = rhs(y)`.
///
/// Terms: PH-19-001
pub fn rk4_step<const N: usize, F>(rhs: &F, state: &[f64; N], dt: f64) -> [f64; N]
where
    F: Fn(&[f64; N]) -> [f64; N],
{
    let k1 = rhs(state);
    let mut s2 = [0.0_f64; N];
    for i in 0..N {
        s2[i] = state[i] + 0.5 * dt * k1[i];
    }
    let k2 = rhs(&s2);
    let mut s3 = [0.0_f64; N];
    for i in 0..N {
        s3[i] = state[i] + 0.5 * dt * k2[i];
    }
    let k3 = rhs(&s3);
    let mut s4 = [0.0_f64; N];
    for i in 0..N {
        s4[i] = state[i] + dt * k3[i];
    }
    let k4 = rhs(&s4);
    let mut out = [0.0_f64; N];
    for i in 0..N {
        out[i] = state[i] + dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    out
}

/// Integrates `rhs` on `[0, duration]` with step `dt`, returning states including
/// the initial one.
///
/// Terms: PH-19-001
pub fn integrate_rk4<const N: usize, F>(
    rhs: F,
    initial: [f64; N],
    dt: Time,
    duration: Time,
) -> Result<Vec<[f64; N]>, DynamicsError>
where
    F: Fn(&[f64; N]) -> [f64; N],
{
    let dtv = dt.value();
    let dur = duration.value();
    if dtv.is_nan() || dtv <= 0.0 || dur.is_nan() || dur < 0.0 {
        return Err(DynamicsError::NonPositiveParameter);
    }
    let steps = (dur / dtv).floor() as usize;
    let mut out = Vec::with_capacity(steps + 1);
    let mut state = initial;
    out.push(state);
    for _ in 0..steps {
        state = rk4_step(&rhs, &state, dtv);
        out.push(state);
    }
    Ok(out)
}

/// Finds all crossings of a Poincaré section along an RK4 trajectory.
///
/// Crossings are detected on each RK4 step and the crossing time is refined by
/// bisection, re-integrating a fractional RK4 step from the start of the
/// interval; the crossing state is the RK4 state at that fractional time. This
/// keeps the crossing time at the fourth-order accuracy of the trajectory.
///
/// Terms: PH-19-027
pub fn poincare_section<const N: usize, F>(
    rhs: F,
    initial: [f64; N],
    dt: Time,
    duration: Time,
    section: &PoincareSection,
) -> Result<Vec<PoincarePoint<N>>, DynamicsError>
where
    F: Fn(&[f64; N]) -> [f64; N],
{
    let dtv = dt.value();
    let dur = duration.value();
    if dtv.is_nan() || dtv <= 0.0 || dur.is_nan() || dur <= 0.0 {
        return Err(DynamicsError::NonPositiveParameter);
    }
    if section.coordinate >= N {
        return Err(DynamicsError::OutOfRange);
    }
    let steps = (dur / dtv).ceil() as usize;
    let c = section.coordinate;
    let mut points = Vec::new();
    let mut state = initial;
    for step in 0..steps {
        let t0 = step as f64 * dtv;
        let next = rk4_step(&rhs, &state, dtv);
        let y0 = state[c] - section.value;
        let y1 = next[c] - section.value;
        let crossed = match section.direction {
            CrossingDirection::Increasing => y0 < 0.0 && y1 >= 0.0,
            CrossingDirection::Decreasing => y0 > 0.0 && y1 <= 0.0,
        };
        if crossed {
            let g0 = state[c] - section.value;
            let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
            for _ in 0..60 {
                let mid = 0.5 * (lo + hi);
                let trial = rk4_step(&rhs, &state, mid * dtv);
                let gm = trial[c] - section.value;
                let same_sign = (gm < 0.0) == (g0 < 0.0);
                if same_sign && gm != 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let s = 0.5 * (lo + hi);
            let state_at = rk4_step(&rhs, &state, s * dtv);
            points.push(PoincarePoint {
                time: Time::new(t0 + s * dtv),
                state: state_at,
            });
        }
        state = next;
        if t0 + dtv > dur {
            break;
        }
    }
    Ok(points)
}

/// Mean spacing of successive Poincaré crossings.
///
/// Terms: PH-19-027
pub fn mean_section_period<const N: usize>(
    points: &[PoincarePoint<N>],
) -> Result<Time, DynamicsError> {
    if points.len() < 2 {
        return Err(DynamicsError::OutOfRange);
    }
    let first = points[0].time.value();
    let last = points[points.len() - 1].time.value();
    Ok(Time::new((last - first) / (points.len() - 1) as f64))
}

/// Complete elliptic integral of the first kind `K(k)` by the arithmetic–geometric mean.
///
/// `K(k) = π / (2 AGM(1, √(1 − k²)))`, valid for `0 ≤ k < 1`
/// (Abramowitz & Stegun 17.6).
///
/// Terms: PH-19-001
pub fn elliptic_k(k: f64) -> Result<f64, DynamicsError> {
    if !k.is_finite() || k.abs() >= 1.0 || k < 0.0 {
        return Err(DynamicsError::OutOfRange);
    }
    let mut a = 1.0_f64;
    let mut b = (1.0 - k * k).sqrt();
    for _ in 0..80 {
        let a_next = 0.5 * (a + b);
        let b_next = (a * b).sqrt();
        a = a_next;
        b = b_next;
        if (a - b).abs() <= 1.0e-15 * a {
            break;
        }
    }
    Ok(std::f64::consts::PI / (2.0 * a))
}

/// A simple pendulum `θ'' + (g / L) sin θ = 0` without damping.
///
/// State: angle `θ` in radians (dimensionless) and angular rate `ω` in rad s⁻¹.
///
/// Terms: PH-19-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Pendulum {
    /// Pendulum length `L`.
    pub length: Length,
    /// Gravitational acceleration `g`.
    pub gravity: Acceleration,
}

/// One sample of a pendulum trajectory.
///
/// Terms: PH-19-001
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PendulumSample {
    /// Time.
    pub time: Time,
    /// Angle in radians.
    pub angle: Dimensionless,
    /// Angular rate in rad s⁻¹.
    pub angular_rate: Frequency,
}

impl Pendulum {
    /// Creates a pendulum, rejecting non-positive length or gravity.
    ///
    /// Terms: PH-19-001
    pub fn new(length: Length, gravity: Acceleration) -> Result<Self, DynamicsError> {
        if length.value().is_nan()
            || length.value() <= 0.0
            || gravity.value().is_nan()
            || gravity.value() <= 0.0
        {
            return Err(DynamicsError::NonPositiveParameter);
        }
        Ok(Self { length, gravity })
    }

    fn ratio(&self) -> f64 {
        self.gravity.value() / self.length.value()
    }

    fn rhs(&self) -> impl Fn(&[f64; 2]) -> [f64; 2] {
        let w2 = self.ratio();
        move |s: &[f64; 2]| [s[1], -w2 * s[0].sin()]
    }

    /// Small-amplitude period `T₀ = 2π √(L / g)`.
    ///
    /// Terms: PH-19-001
    pub fn small_amplitude_period(&self) -> Time {
        Time::new(2.0 * std::f64::consts::PI / self.ratio().sqrt())
    }

    /// Large-amplitude period `T = 4 √(L / g) K(k)`, `k = sin(θ₀ / 2)`.
    ///
    /// Valid for `|θ₀| < π` (the librating branch; the separatrix at `π` has
    /// infinite period). The formula is the standard pendulum period in terms of
    /// the complete elliptic integral of the first kind.
    ///
    /// Terms: PH-19-001
    pub fn period_elliptic(&self, initial_angle: Dimensionless) -> Result<Time, DynamicsError> {
        let theta = initial_angle.value();
        if !theta.is_finite() || theta.abs() >= std::f64::consts::PI {
            return Err(DynamicsError::OutOfRange);
        }
        let k = (0.5 * theta).sin().abs();
        let k_val = elliptic_k(k)?;
        Ok(Time::new(4.0 / self.ratio().sqrt() * k_val))
    }

    /// Magnitude of the period measured from an RK4 trajectory released from
    /// rest at `initial_angle`.
    ///
    /// The period is the spacing of upward crossings of `θ = 0`. The integration
    /// window is chosen from the elliptic period only to guarantee that at least
    /// two crossings are inside it; the measured crossing times do not use the
    /// elliptic formula.
    ///
    /// Terms: PH-19-001
    pub fn period_numerical(
        &self,
        initial_angle: Dimensionless,
        dt: Time,
    ) -> Result<Time, DynamicsError> {
        let theta = initial_angle.value();
        if !theta.is_finite() || theta.abs() >= std::f64::consts::PI {
            return Err(DynamicsError::OutOfRange);
        }
        if dt.value().is_nan() || dt.value() <= 0.0 {
            return Err(DynamicsError::NonPositiveParameter);
        }
        if theta == 0.0 {
            return Ok(self.small_amplitude_period());
        }
        let estimate = self.period_elliptic(initial_angle)?;
        let section = PoincareSection {
            coordinate: 0,
            value: 0.0,
            direction: CrossingDirection::Increasing,
        };
        let duration = Time::new(3.0 * estimate.value());
        let points = poincare_section(self.rhs(), [theta, 0.0], dt, duration, &section)?;
        mean_section_period(&points)
    }

    /// Integrates the pendulum, returning samples at `dt` up to `duration`.
    ///
    /// Terms: PH-19-001
    pub fn integrate(
        &self,
        initial_angle: Dimensionless,
        dt: Time,
        duration: Time,
    ) -> Result<Vec<PendulumSample>, DynamicsError> {
        let theta = initial_angle.value();
        if !theta.is_finite() {
            return Err(DynamicsError::OutOfRange);
        }
        let dtv = dt.value();
        if dtv.is_nan() || dtv <= 0.0 || duration.value().is_nan() || duration.value() < 0.0 {
            return Err(DynamicsError::NonPositiveParameter);
        }
        let steps = (duration.value() / dtv).floor() as usize;
        let rhs = self.rhs();
        let mut state = [theta, 0.0];
        let mut out = Vec::with_capacity(steps + 1);
        out.push(PendulumSample {
            time: Time::new(0.0),
            angle: Dimensionless::new(state[0]),
            angular_rate: Frequency::new(state[1]),
        });
        for k in 1..=steps {
            state = rk4_step(&rhs, &state, dtv);
            out.push(PendulumSample {
                time: Time::new(k as f64 * dtv),
                angle: Dimensionless::new(state[0]),
                angular_rate: Frequency::new(state[1]),
            });
        }
        Ok(out)
    }

    /// Mechanical energy of the pendulum, `½ m L² ω² + m g L (1 − cos θ)`.
    ///
    /// Terms: PH-19-001
    pub fn energy(&self, mass: Mass, angle: Dimensionless, angular_rate: Frequency) -> Energy {
        let v: Velocity = self.length * angular_rate;
        let kinetic: Energy = mass * v * v * 0.5;
        let potential: Energy = mass * self.gravity * self.length * (1.0 - angle.value().cos());
        kinetic + potential
    }
}

/// The van der Pol oscillator `x'' − μ (1 − x²) x' + x = 0`, written as
/// `x' = y`, `y' = μ (1 − x²) y − x` in dimensionless time and state.
///
/// For small `μ` the limit cycle has amplitude `2` and angular frequency `1`
/// (the first Lindstedt approximation); for large `μ` it is a relaxation
/// oscillation with period `(3 − 2 ln 2) μ ≈ 1.6137 μ`
/// (Strogatz, Nonlinear Dynamics and Chaos, 2nd ed., §7.4–7.5).
///
/// Terms: PH-19-025
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VanDerPol {
    /// Damping coefficient `μ > 0`.
    pub mu: Dimensionless,
}

impl VanDerPol {
    /// Creates the oscillator, rejecting `μ ≤ 0`.
    ///
    /// Terms: PH-19-025
    pub fn new(mu: Dimensionless) -> Result<Self, DynamicsError> {
        if mu.value().is_nan() || mu.value() <= 0.0 {
            return Err(DynamicsError::NonPositiveParameter);
        }
        Ok(Self { mu })
    }

    /// RHS of `x' = y`, `y' = μ (1 − x²) y − x`.
    ///
    /// Terms: PH-19-025
    pub fn derivative(&self, state: [f64; 2]) -> [f64; 2] {
        let mu = self.mu.value();
        [
            state[1],
            mu * (1.0 - state[0] * state[0]) * state[1] - state[0],
        ]
    }

    /// Asymptotic relaxation period coefficient `(3 − 2 ln 2) μ` as a
    /// dimensionless period. This is the leading-order large-`μ` result.
    ///
    /// Terms: PH-19-025
    pub fn relaxation_period_asymptotic(&self) -> Dimensionless {
        let coefficient = 3.0 - 2.0 * 2.0_f64.ln();
        Dimensionless::new(coefficient * self.mu.value())
    }

    /// Integrates from `initial_state` and returns samples including `t = 0`.
    ///
    /// Terms: PH-19-025
    pub fn integrate(
        &self,
        initial_state: [Dimensionless; 2],
        dt: Time,
        duration: Time,
    ) -> Result<Vec<[Dimensionless; 2]>, DynamicsError> {
        let dtv = dt.value();
        if dtv.is_nan() || dtv <= 0.0 || duration.value().is_nan() || duration.value() < 0.0 {
            return Err(DynamicsError::NonPositiveParameter);
        }
        let rhs = |s: &[f64; 2]| self.derivative(*s);
        let states = integrate_rk4(
            rhs,
            [initial_state[0].value(), initial_state[1].value()],
            dt,
            duration,
        )?;
        Ok(states
            .into_iter()
            .map(|s| [Dimensionless::new(s[0]), Dimensionless::new(s[1])])
            .collect())
    }

    /// Measures the limit-cycle period as the mean spacing of upward crossings
    /// of `x = 0` after the first transient crossing.
    ///
    /// The caller bounds the integration window with `max_time`; at least three
    /// crossings are required.
    ///
    /// Terms: PH-19-025
    pub fn period_numerical(
        &self,
        initial_state: [Dimensionless; 2],
        dt: Time,
        max_time: Time,
    ) -> Result<Time, DynamicsError> {
        let section = PoincareSection {
            coordinate: 0,
            value: 0.0,
            direction: CrossingDirection::Increasing,
        };
        let rhs = |s: &[f64; 2]| self.derivative(*s);
        let points = poincare_section(
            rhs,
            [initial_state[0].value(), initial_state[1].value()],
            dt,
            max_time,
            &section,
        )?;
        if points.len() < 3 {
            return Err(DynamicsError::StepLimitReached);
        }
        mean_section_period(&points[1..])
    }

    /// Measures the peak `|x|` over the second half of an integration window,
    /// which is a limit-cycle amplitude once the transient has decayed.
    ///
    /// Terms: PH-19-025
    pub fn amplitude_numerical(
        &self,
        initial_state: [Dimensionless; 2],
        dt: Time,
        duration: Time,
    ) -> Result<Dimensionless, DynamicsError> {
        let states = self.integrate(initial_state, dt, duration)?;
        if states.len() < 2 {
            return Ok(Dimensionless::new(initial_state[0].value().abs()));
        }
        let start = states.len() / 2;
        let mut max_abs = 0.0_f64;
        for s in &states[start..] {
            max_abs = max_abs.max(s[0].value().abs());
        }
        Ok(Dimensionless::new(max_abs))
    }
}

/// The Lorenz system
/// `x' = σ (y − x)`, `y' = x (ρ − z) − y`, `z' = x y − β z`
/// in dimensionless variables and time.
///
/// Standard parameters: `σ = 10`, `ρ = 28`, `β = 8/3`
/// (Lorenz, J. Atmos. Sci. 20, 130 (1963)).
///
/// Terms: PH-19-002, PH-19-003, PH-19-027
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Lorenz {
    /// Prandtl-number-like parameter `σ`.
    pub sigma: Dimensionless,
    /// Rayleigh-number-like parameter `ρ`.
    pub rho: Dimensionless,
    /// Geometric parameter `β`.
    pub beta: Dimensionless,
}

impl Lorenz {
    /// Standard Lorenz parameters `σ = 10`, `ρ = 28`, `β = 8/3`.
    ///
    /// Terms: PH-19-002, PH-19-027
    pub fn standard() -> Self {
        Self {
            sigma: Dimensionless::new(10.0),
            rho: Dimensionless::new(28.0),
            beta: Dimensionless::new(8.0 / 3.0),
        }
    }

    /// RHS of the Lorenz equations.
    ///
    /// Terms: PH-19-002
    pub fn derivative(&self, state: [f64; 3]) -> [f64; 3] {
        let (sigma, rho, beta) = (self.sigma.value(), self.rho.value(), self.beta.value());
        [
            sigma * (state[1] - state[0]),
            state[0] * (rho - state[2]) - state[1],
            state[0] * state[1] - beta * state[2],
        ]
    }

    fn jacobian(&self, state: [f64; 3]) -> [[f64; 3]; 3] {
        let (sigma, rho, beta) = (self.sigma.value(), self.rho.value(), self.beta.value());
        [
            [-sigma, sigma, 0.0],
            [rho - state[2], -1.0, -state[0]],
            [state[1], state[0], -beta],
        ]
    }

    /// Equilibrium points: the origin and, for `ρ > 1`, the two nonzero points
    /// `(±√(β(ρ − 1)), ±√(β(ρ − 1)), ρ − 1)`.
    ///
    /// Terms: PH-19-023, PH-19-027
    pub fn equilibrium_points(&self) -> Result<Vec<[Dimensionless; 3]>, DynamicsError> {
        let rho = self.rho.value();
        let beta = self.beta.value();
        if rho.is_nan() || rho <= 1.0 {
            return Ok(vec![[
                Dimensionless::new(0.0),
                Dimensionless::new(0.0),
                Dimensionless::new(0.0),
            ]]);
        }
        let c = (beta * (rho - 1.0)).sqrt();
        let z = rho - 1.0;
        Ok(vec![
            [
                Dimensionless::new(0.0),
                Dimensionless::new(0.0),
                Dimensionless::new(0.0),
            ],
            [
                Dimensionless::new(c),
                Dimensionless::new(c),
                Dimensionless::new(z),
            ],
            [
                Dimensionless::new(-c),
                Dimensionless::new(-c),
                Dimensionless::new(z),
            ],
        ])
    }

    /// Benettin-style Lyapunov spectrum: evolves the state and three tangent
    /// vectors with RK4, re-orthonormalising them by modified Gram–Schmidt after
    /// each step and averaging the log norms over time.
    ///
    /// The sum of the exponents equals the average divergence
    /// `−(σ + 1 + β)` for this system. Standard parameters give
    /// `λ₁ ≈ 0.906` (Wolf et al., Physica D 16, 285 (1985); the card quotes the
    /// same value as "to be confirmed").
    ///
    /// Terms: PH-19-003, PH-19-027
    pub fn lyapunov_spectrum(
        &self,
        initial: [Dimensionless; 3],
        dt: Time,
        transient: Time,
        total: Time,
    ) -> Result<[Dimensionless; 3], DynamicsError> {
        let dtv = dt.value();
        let transient_t = transient.value();
        let total_t = total.value();
        if dtv.is_nan()
            || dtv <= 0.0
            || transient_t.is_nan()
            || transient_t < 0.0
            || total_t.is_nan()
            || total_t <= 0.0
        {
            return Err(DynamicsError::NonPositiveParameter);
        }
        let mut state = [initial[0].value(), initial[1].value(), initial[2].value()];
        let n_transient = (transient_t / dtv).round() as usize;
        for _ in 0..n_transient {
            state = rk4_step(&|s: &[f64; 3]| self.derivative(*s), &state, dtv);
        }

        let mut q: [[f64; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let mut sums = [0.0_f64; 3];
        let n_total = (total_t / dtv).round().max(1.0) as usize;
        for _ in 0..n_total {
            // RK4 for the state and all three tangent vectors simultaneously.
            let k1 = self.derivative(state);
            let j1 = self.jacobian(state);
            let kq1 = evolve_tangents(&j1, &q);

            let s2 = add_scaled(&state, &k1, 0.5 * dtv);
            let mut q2 = q;
            for col in 0..3 {
                q2[col] = add_scaled(&q[col], &kq1[col], 0.5 * dtv);
            }
            let k2 = self.derivative(s2);
            let j2 = self.jacobian(s2);
            let kq2 = evolve_tangents(&j2, &q2);

            let s3 = add_scaled(&state, &k2, 0.5 * dtv);
            let mut q3 = q;
            for col in 0..3 {
                q3[col] = add_scaled(&q[col], &kq2[col], 0.5 * dtv);
            }
            let k3 = self.derivative(s3);
            let j3 = self.jacobian(s3);
            let kq3 = evolve_tangents(&j3, &q3);

            let s4 = add_scaled(&state, &k3, dtv);
            let mut q4 = q;
            for col in 0..3 {
                q4[col] = add_scaled(&q[col], &kq3[col], dtv);
            }
            let k4 = self.derivative(s4);
            let j4 = self.jacobian(s4);
            let kq4 = evolve_tangents(&j4, &q4);

            for i in 0..3 {
                state[i] += dtv / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
            }
            for col in 0..3 {
                let mut v = q[col];
                for (i, vi) in v.iter_mut().enumerate() {
                    *vi += dtv / 6.0
                        * (kq1[col][i] + 2.0 * kq2[col][i] + 2.0 * kq3[col][i] + kq4[col][i]);
                }
                q[col] = v;
            }
            // Modified Gram-Schmidt.
            for col in 0..3 {
                for prev in 0..col {
                    let dot = dot3(q[col], q[prev]);
                    let qp = q[prev];
                    for (i, v) in q[col].iter_mut().enumerate() {
                        *v -= dot * qp[i];
                    }
                }
                let norm = dot3(q[col], q[col]).sqrt();
                if norm.is_nan() || norm <= 0.0 || !norm.is_finite() {
                    return Err(DynamicsError::DidNotConverge);
                }
                sums[col] += norm.ln();
                for v in &mut q[col] {
                    *v /= norm;
                }
            }
        }
        let span = n_total as f64 * dtv;
        Ok([
            Dimensionless::new(sums[0] / span),
            Dimensionless::new(sums[1] / span),
            Dimensionless::new(sums[2] / span),
        ])
    }
}

fn evolve_tangents(jac: &[[f64; 3]; 3], q: &[[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0_f64; 3]; 3];
    for col in 0..3 {
        out[col] = mat_vec(jac, q[col]);
    }
    out
}

fn add_scaled(v: &[f64; 3], k: &[f64; 3], h: f64) -> [f64; 3] {
    [v[0] + h * k[0], v[1] + h * k[1], v[2] + h * k[2]]
}

fn mat_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
