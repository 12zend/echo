//! Stick-slip motion of a mass on a uniformly moving belt.
//!
//! A mass `m` is attached to a fixed wall by a spring `k` and rests on a belt
//! moving at constant velocity `v_b >= 0` with normal force `N`. Coulomb friction
//! has static coefficient `mu_s` and kinetic coefficient `mu_k` (`mu_k <= mu_s`).
//!
//! - While sticking, `v = v_b`, `x(t) = x_0 + v_b t`, and the required friction
//!   force is `f = k x`; sticking persists while `|k x| <= mu_s N`.
//! - At the static limit the mass starts sliding with friction
//!   `f = +/- mu_k N` opposing the relative velocity. During a slip phase the
//!   equation is `m x'' + k x = f` with constant `f`, so it is solved exactly:
//!   a harmonic oscillation about `x_eq = f / k`.
//! - Sliding ends when the mass catches the belt velocity (`v = v_b`). If
//!   `|k x| <= mu_s N` there, the mass sticks; otherwise sliding continues with
//!   the friction direction appropriate to the new relative velocity.
//!
//! The quasi-static limit (`v_b -> 0`) gives the familiar first stick time
//! `t_stick,1 = mu_s m g / (k v_b)` from rest at zero spring extension and,
//! for `mu_s > mu_k`, subsequent stick time
//! `t_stick = 2 (mu_s - mu_k) m g / (k v_b)` because the slip reverses the
//! spring extension about `mu_k m g / k`. This follows directly from the exact
//! piecewise solution above (the classical Coulomb stick-slip model; source not
//! re-opened in this task, so bibliographic detail is unverified).
//!
//! Energy accounting: the work done by the belt on the mass through friction is
//! `W_belt = integral f v_b dt`; the frictional heat is
//! `D = integral f (v_b - v) dt >= 0`; and
//! `W_belt = Delta E + D`, where `E = 1/2 m v^2 + 1/2 k x^2`.
//!
//! Terms: PH-03-052, PH-03-057

use core::f64::consts::TAU;

use echo_core::units::{Dimensionless, Energy, Force, Length, Mass, Time, Velocity};

use crate::oscillator::SpringConstant;

use super::OscillationError;

/// Maximum number of stick/slip events before giving up.
const MAX_EVENTS: usize = 100_000;

/// Contact mode of the mass relative to the belt.
///
/// Terms: PH-03-052
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContactMode {
    /// No relative motion (`v = v_b`), static friction within its limit.
    Sticking,
    /// Sliding relative to the belt, constant kinetic friction.
    Slipping,
}

/// Instantaneous state of the stick-slip oscillator.
///
/// Terms: PH-03-052, PH-03-057
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StickSlipState {
    /// Time (s).
    pub time: Time,
    /// Spring extension / mass position from the zero-spring-force point (m).
    pub position: Length,
    /// Mass velocity in the fixed frame (m s^-1).
    pub velocity: Velocity,
    /// Contact mode.
    pub mode: ContactMode,
    /// Friction force on the mass in the +x direction (N).
    pub friction: Force,
}

/// One constant-mode interval of the stick-slip trajectory.
///
/// `friction_sign` is `0` while sticking and `+1`/`-1` while sliding (`+1`
/// means friction pushes the mass in `+x`, i.e. the belt moves faster than the
/// mass).
///
/// Terms: PH-03-052, PH-03-057
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StickSlipSegment {
    /// State at the beginning of the interval.
    pub start: StickSlipState,
    /// State at the end of the interval.
    pub end: StickSlipState,
    /// `0` for sticking, `+1`/`-1` for sliding direction of friction on mass.
    pub friction_sign: i8,
}

/// Result of a complete stick-slip simulation.
///
/// Terms: PH-03-052, PH-03-057
#[derive(Debug, Clone, PartialEq)]
pub struct StickSlipTrace {
    /// Piecewise exact intervals in chronological order.
    pub segments: Vec<StickSlipSegment>,
    /// State at the requested end time.
    pub final_state: StickSlipState,
    /// Work delivered by the belt through friction, `integral f v_b dt` (J).
    pub belt_work: Energy,
    /// Frictional dissipation, `integral f (v_b - v) dt` (J).
    pub dissipation: Energy,
}

/// Parameters of the mass-spring-belt stick-slip system.
///
/// Terms: PH-03-052, PH-03-057
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StickSlipSystem {
    /// Mass `m` (kg).
    pub mass: Mass,
    /// Spring constant `k` (N m^-1).
    pub stiffness: SpringConstant,
    /// Normal force `N` between mass and belt (N).
    pub normal_force: Force,
    /// Static friction coefficient `mu_s` (dimensionless, > 0).
    pub static_friction: Dimensionless,
    /// Kinetic friction coefficient `mu_k` (dimensionless, `0 <= mu_k <= mu_s`).
    pub kinetic_friction: Dimensionless,
    /// Belt velocity `v_b` (m s^-1); the belt moves in `+x` for positive values.
    pub belt_speed: Velocity,
}

impl StickSlipSystem {
    /// Validates and constructs the system.
    ///
    /// # Errors
    ///
    /// Returns [`OscillationError`] for non-positive mass, stiffness or normal
    /// force, non-finite values, non-positive static friction, negative kinetic
    /// friction, or `mu_k > mu_s`.
    ///
    /// Terms: PH-03-052
    pub fn new(
        mass: Mass,
        stiffness: SpringConstant,
        normal_force: Force,
        static_friction: Dimensionless,
        kinetic_friction: Dimensionless,
        belt_speed: Velocity,
    ) -> Result<Self, OscillationError> {
        let (m, k, n) = (mass.value(), stiffness.value(), normal_force.value());
        let (mus, muk, vb) = (
            static_friction.value(),
            kinetic_friction.value(),
            belt_speed.value(),
        );
        for (value, name) in [
            (m, "mass"),
            (k, "stiffness"),
            (n, "normal_force"),
            (mus, "static_friction"),
            (muk, "kinetic_friction"),
            (vb, "belt_speed"),
        ] {
            if !value.is_finite() {
                return Err(OscillationError::NonFinite { name });
            }
        }
        if m <= 0.0 {
            return Err(OscillationError::NotPositive { name: "mass" });
        }
        if k <= 0.0 {
            return Err(OscillationError::NotPositive { name: "stiffness" });
        }
        if n <= 0.0 {
            return Err(OscillationError::NotPositive {
                name: "normal_force",
            });
        }
        if mus <= 0.0 {
            return Err(OscillationError::NotPositive {
                name: "static_friction",
            });
        }
        if muk < 0.0 || muk > mus {
            return Err(OscillationError::OutOfRange {
                name: "kinetic_friction",
            });
        }
        Ok(Self {
            mass,
            stiffness,
            normal_force,
            static_friction,
            kinetic_friction,
            belt_speed,
        })
    }

    /// Mechanical energy `1/2 m v^2 + 1/2 k x^2`.
    ///
    /// Terms: PH-03-052, PH-03-057
    pub fn mechanical_energy(&self, x: Length, v: Velocity) -> Energy {
        self.mass * v * v * 0.5 + self.stiffness * x * x * 0.5
    }

    /// Evaluates the exact state inside `segment` at `time` (clamped to the
    /// segment endpoints).
    ///
    /// This is useful for independent numerical quadrature of friction work and
    /// energy balance in tests and diagnostics.
    ///
    /// Terms: PH-03-052, PH-03-057
    pub fn state_at(&self, segment: &StickSlipSegment, time: Time) -> StickSlipState {
        let start_t = segment.start.time.value();
        let end_t = segment.end.time.value();
        let t = time.value().clamp(start_t, end_t);
        let dt = t - start_t;
        match segment.start.mode {
            ContactMode::Sticking => {
                let x = segment.start.position.value() + segment.start.velocity.value() * dt;
                StickSlipState {
                    time: Time::new(t),
                    position: Length::new(x),
                    velocity: segment.start.velocity,
                    mode: ContactMode::Sticking,
                    friction: Force::new(self.stiffness.value() * x),
                }
            }
            ContactMode::Slipping => {
                let (m, k) = (self.mass.value(), self.stiffness.value());
                let omega = (k / m).sqrt();
                let friction = segment.start.friction.value();
                let x_eq = friction / k;
                let x0 = segment.start.position.value();
                let v0 = segment.start.velocity.value();
                let a = x0 - x_eq;
                let b = v0 / omega;
                let angle = omega * dt;
                let x = x_eq + a * angle.cos() + b * angle.sin();
                let v = -a * omega * angle.sin() + b * omega * angle.cos();
                StickSlipState {
                    time: Time::new(t),
                    position: Length::new(x),
                    velocity: Velocity::new(v),
                    mode: ContactMode::Slipping,
                    friction: segment.start.friction,
                }
            }
        }
    }
}

/// Simulates the stick-slip oscillator from `initial_x`, `initial_v` to `end_time`
/// using exact piecewise integration with event detection.
///
/// The initial contact mode is inferred from the initial state: sticking if
/// `v == v_b` (within tolerance) and `|k x| <= mu_s N`, otherwise sliding with
/// kinetic friction opposing the relative velocity (or the impending relative
/// motion when `v == v_b` beyond the static limit).
///
/// # Errors
///
/// Returns [`OscillationError`] for non-finite state/time, a negative end time,
/// or [`OscillationError::EventLimit`] if too many events occur.
///
/// Terms: PH-03-052, PH-03-057
#[allow(clippy::too_many_lines)]
pub fn simulate_stick_slip(
    system: &StickSlipSystem,
    initial_x: Length,
    initial_v: Velocity,
    end_time: Time,
) -> Result<StickSlipTrace, OscillationError> {
    let x_init = initial_x.value();
    let v_init = initial_v.value();
    let end = end_time.value();
    for (value, name) in [
        (x_init, "initial_x"),
        (v_init, "initial_v"),
        (end, "end_time"),
    ] {
        if !value.is_finite() {
            return Err(OscillationError::NonFinite { name });
        }
    }
    if end < 0.0 {
        return Err(OscillationError::OutOfRange { name: "end_time" });
    }

    let m = system.mass.value();
    let k = system.stiffness.value();
    let n = system.normal_force.value();
    let mus = system.static_friction.value();
    let muk = system.kinetic_friction.value();
    let vb = system.belt_speed.value();
    let omega = (k / m).sqrt();
    let static_limit = mus * n;
    let kinetic_force = muk * n;
    let v_tolerance = 1e-12 * vb.abs().max(1.0);
    let x_tolerance = 1e-12 * (static_limit / k).max(1.0);
    let t_tolerance = 1e-14 * end.max(1.0);

    let initial_matches_belt = (v_init - vb).abs() <= v_tolerance;
    let mut friction_sign: i8 = 0;
    let mode;
    let mut velocity0 = v_init;
    if initial_matches_belt {
        if (k * x_init).abs() <= static_limit + k * x_tolerance {
            mode = ContactMode::Sticking;
            velocity0 = vb;
        } else {
            mode = ContactMode::Slipping;
            friction_sign = if x_init >= 0.0 { 1 } else { -1 };
        }
    } else {
        mode = ContactMode::Slipping;
        friction_sign = if vb - v_init > 0.0 { 1 } else { -1 };
    }
    let mut state = StickSlipState {
        time: Time::new(0.0),
        position: Length::new(x_init),
        velocity: Velocity::new(velocity0),
        mode,
        friction: if mode == ContactMode::Sticking {
            Force::new(k * x_init)
        } else {
            Force::new(f64::from(friction_sign) * kinetic_force)
        },
    };

    let mut segments: Vec<StickSlipSegment> = Vec::new();
    let mut belt_work = 0.0_f64;
    let mut dissipation = 0.0_f64;
    let mut events = 0usize;

    while end - state.time.value() > t_tolerance {
        events += 1;
        if events > MAX_EVENTS {
            return Err(OscillationError::EventLimit);
        }
        let remaining = end - state.time.value();
        match state.mode {
            ContactMode::Sticking => {
                let x0 = state.position.value();
                let v0 = state.velocity.value();
                let boundary = if v0 > 0.0 {
                    static_limit / k
                } else if v0 < 0.0 {
                    -static_limit / k
                } else {
                    0.0
                };
                let time_to_boundary = if v0 != 0.0 {
                    (boundary - x0) / v0
                } else {
                    f64::INFINITY
                };
                if time_to_boundary.is_finite() && time_to_boundary <= t_tolerance {
                    // Already at the static boundary: slip starts immediately.
                    friction_sign = if boundary > 0.0 { 1 } else { -1 };
                    state.mode = ContactMode::Slipping;
                    state.friction = Force::new(f64::from(friction_sign) * kinetic_force);
                    continue;
                }
                if !time_to_boundary.is_finite() || time_to_boundary >= remaining {
                    let x1 = x0 + v0 * remaining;
                    let end_state = StickSlipState {
                        time: Time::new(end),
                        position: Length::new(x1),
                        velocity: Velocity::new(v0),
                        mode: ContactMode::Sticking,
                        friction: Force::new(k * x1),
                    };
                    segments.push(StickSlipSegment {
                        start: state,
                        end: end_state,
                        friction_sign: 0,
                    });
                    belt_work += 0.5 * k * (x1 * x1 - x0 * x0);
                    state = end_state;
                    break;
                }
                let t1 = state.time.value() + time_to_boundary;
                let x1 = boundary;
                let end_state = StickSlipState {
                    time: Time::new(t1),
                    position: Length::new(x1),
                    velocity: Velocity::new(v0),
                    mode: ContactMode::Sticking,
                    friction: Force::new(k * x1),
                };
                segments.push(StickSlipSegment {
                    start: state,
                    end: end_state,
                    friction_sign: 0,
                });
                belt_work += 0.5 * k * (x1 * x1 - x0 * x0);
                state = end_state;
                friction_sign = if boundary > 0.0 { 1 } else { -1 };
                state.mode = ContactMode::Slipping;
                state.friction = Force::new(f64::from(friction_sign) * kinetic_force);
            }
            ContactMode::Slipping => {
                let x0 = state.position.value();
                let v0 = state.velocity.value();
                let friction = f64::from(friction_sign) * kinetic_force;
                let x_eq = friction / k;
                let a = x0 - x_eq;
                let b = v0 / omega;
                let speed_radius = (v0 * v0 + (omega * a) * (omega * a)).sqrt();
                let time_to_belt = if speed_radius > 0.0 && vb.abs() <= speed_radius * (1.0 + 1e-13)
                {
                    let ratio = (vb / speed_radius).clamp(-1.0, 1.0);
                    let alpha = ratio.acos();
                    let phi = (-omega * a).atan2(v0);
                    let mut best = f64::INFINITY;
                    for base in [phi + alpha, phi - alpha] {
                        let mut angle = base.rem_euclid(TAU);
                        if angle <= 1e-13 {
                            angle += TAU;
                        }
                        if angle < best {
                            best = angle;
                        }
                    }
                    best / omega
                } else {
                    f64::INFINITY
                };
                if !time_to_belt.is_finite() || time_to_belt >= remaining {
                    let angle = omega * remaining;
                    let x1 = x_eq + a * angle.cos() + b * angle.sin();
                    let v1 = -a * omega * angle.sin() + b * omega * angle.cos();
                    let end_state = StickSlipState {
                        time: Time::new(end),
                        position: Length::new(x1),
                        velocity: Velocity::new(v1),
                        mode: ContactMode::Slipping,
                        friction: Force::new(friction),
                    };
                    segments.push(StickSlipSegment {
                        start: state,
                        end: end_state,
                        friction_sign,
                    });
                    let dx = x1 - x0;
                    belt_work += friction * vb * remaining;
                    let heat = friction * (vb * remaining - dx);
                    dissipation += if heat < 0.0 && heat > -1e-12 {
                        0.0
                    } else {
                        heat
                    };
                    state = end_state;
                    break;
                }
                let angle = omega * time_to_belt;
                let x1 = x_eq + a * angle.cos() + b * angle.sin();
                let v1 = -a * omega * angle.sin() + b * omega * angle.cos();
                let end_state = StickSlipState {
                    time: Time::new(state.time.value() + time_to_belt),
                    position: Length::new(x1),
                    velocity: Velocity::new(v1),
                    mode: ContactMode::Slipping,
                    friction: Force::new(friction),
                };
                segments.push(StickSlipSegment {
                    start: state,
                    end: end_state,
                    friction_sign,
                });
                let dx = x1 - x0;
                belt_work += friction * vb * time_to_belt;
                let heat = friction * (vb * time_to_belt - dx);
                dissipation += if heat < 0.0 && heat > -1e-12 {
                    0.0
                } else {
                    heat
                };
                state = end_state;
                if (k * x1).abs() <= static_limit + k * x_tolerance {
                    state.mode = ContactMode::Sticking;
                    state.velocity = Velocity::new(vb);
                    state.friction = Force::new(k * x1);
                    friction_sign = 0;
                } else {
                    let new_sign = if x1 > 0.0 { 1 } else { -1 };
                    friction_sign = new_sign;
                    state.friction = Force::new(f64::from(new_sign) * kinetic_force);
                    state.mode = ContactMode::Slipping;
                }
            }
        }
    }

    if state.time.value() < end {
        state.time = Time::new(end);
    }
    Ok(StickSlipTrace {
        segments,
        final_state: state,
        belt_work: Energy::new(belt_work),
        dissipation: Energy::new(dissipation),
    })
}
