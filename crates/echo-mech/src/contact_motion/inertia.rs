//! Angular momentum with time-varying inertia and the free Euler top (PH-03-051).
//!
//! Two reference models are provided:
//!
//! 1. A body spinning about a fixed principal axis while its moment of inertia
//!    `I(t)` changes smoothly from `I1` to `I2`. With zero external torque the
//!    angular momentum `L = I ω` is conserved and
//!    `ω(T) = ω(0) I1 / I2`. The equation integrated is
//!
//!    ```text
//!    I(t) ω' + I'(t) ω = τ_ext.
//!    ```
//!
//!    The reported angular momentum is computed as `I(t) ω(t)` from the
//!    integrated state; the conservation is not imposed by storing `L`.
//!
//! 2. A torque-free rigid body with principal moments `(I1, I2, I3)` and the
//!    Euler equations
//!
//!    ```text
//!    dω/dt = −I^{-1}(ω × (I ω)),    I_k > 0.
//!    ```
//!
//!    The equations are integrated by the implicit midpoint rule (a symplectic
//!    one-step method that preserves quadratic invariants); the fixed-point
//!    iteration is solved to `1e-14`.
//!
//! Classical reference: Goldstein, *Classical Mechanics*, rigid-body chapter;
//! Landau & Lifshitz, *Mechanics* §36 (bibliographic details not re-opened —
//! 未照合).
//!
//! Terms: PH-03-051

use echo_core::units::{AngularMomentum, Dimensionless, Energy, Time};

use super::{AngularVelocity, ContactMotionError, MomentOfInertia, Torque, ensure_positive};

/// Error type of this module.
///
/// Terms: PH-03-051
pub type InertiaError = ContactMotionError;

/// One sample of the variable-inertia spin.
///
/// Terms: PH-03-051
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct InertiaPoint {
    /// Time (s).
    pub time: Time,
    /// Moment of inertia at this time (kg m^2).
    pub inertia: MomentOfInertia,
    /// Angular velocity (rad s^-1).
    pub omega: AngularVelocity,
    /// Angular momentum `I ω` (kg m^2 s^-1).
    pub angular_momentum: AngularMomentum,
    /// Rotational kinetic energy `½ I ω²` (J).
    pub kinetic_energy: Energy,
}

/// Result of the variable-inertia spin.
///
/// Terms: PH-03-051
#[derive(Debug, Clone, PartialEq)]
pub struct VariableInertiaTrail {
    /// Time history over the transition.
    pub points: Vec<InertiaPoint>,
    /// Final angular velocity (rad s^-1).
    pub final_omega: AngularVelocity,
    /// Total angle turned during the transition (rad).
    pub total_angle: Dimensionless,
    /// Largest relative deviation `|L(t) − L(0)| / |L(0)|`.
    pub max_angular_momentum_drift: f64,
}

/// Simulates the spin of a body whose principal inertia changes from `i_initial`
/// to `i_final` over `transition_time` under a constant `external_torque`.
///
/// The inertia profile is `I(s) = I1 + (I2 − I1)(1 − cos(π s))/2` with
/// `s = t/T`, smoothly varying with zero derivative at both ends. The ODE is
/// integrated with classical fourth-order Runge-Kutta.
///
/// # Errors
///
/// Returns an error for non-positive inertia, time or step count, or non-finite
/// input.
///
/// Terms: PH-03-051
pub fn simulate_variable_inertia(
    i_initial: MomentOfInertia,
    i_final: MomentOfInertia,
    omega_initial: AngularVelocity,
    transition_time: Time,
    external_torque: Torque,
    steps: usize,
) -> Result<VariableInertiaTrail, InertiaError> {
    let i1 = i_initial.value();
    let i2 = i_final.value();
    let w0 = omega_initial.value();
    let dur = transition_time.value();
    let tau = external_torque.value();
    ensure_positive(i1, "i_initial")?;
    ensure_positive(i2, "i_final")?;
    ensure_positive(dur, "transition_time")?;
    if !omega_initial.value().is_finite() || !tau.is_finite() {
        return Err(InertiaError::NonFinite {
            name: "omega_or_torque",
        });
    }
    if steps < 2 {
        return Err(InertiaError::OutOfRange { name: "steps" });
    }
    let pi = core::f64::consts::PI;
    let inertia_at = |s: f64| i1 + 0.5 * (i2 - i1) * (1.0 - (pi * s).cos());
    let idot_at = |s: f64| 0.5 * (i2 - i1) * pi * (pi * s).sin() / dur;
    let rhs = |s: f64, w: f64| (tau - idot_at(s) * w) / inertia_at(s);

    let dt = dur / steps as f64;
    let mut w = w0;
    let mut points = Vec::with_capacity(steps + 1);
    let l0 = i1 * w0;
    let mut max_drift = 0.0_f64;
    let mut total_angle = 0.0;
    let mut prev_time = 0.0;
    let mut prev_w = w0;
    points.push(InertiaPoint {
        time: Time::new(0.0),
        inertia: MomentOfInertia::new(i1),
        omega: AngularVelocity::new(w0),
        angular_momentum: AngularMomentum::new(i1 * w0),
        kinetic_energy: Energy::new(0.5 * i1 * w0 * w0),
    });
    for n in 1..=steps {
        let s = (n - 1) as f64 / steps as f64;
        let h = dt;
        let k1 = rhs(s, w);
        let k2 = rhs(s + 0.5 * h / dur, w + 0.5 * h * k1);
        let k3 = rhs(s + 0.5 * h / dur, w + 0.5 * h * k2);
        let k4 = rhs(s + h / dur, w + h * k3);
        w += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        let t = n as f64 * dt;
        let s_now = t / dur;
        let i_now = inertia_at(s_now);
        let l = i_now * w;
        let drift = if l0 != 0.0 {
            (l - l0).abs() / l0.abs()
        } else {
            l.abs()
        };
        max_drift = max_drift.max(drift);
        total_angle += 0.5 * (prev_w + w) * (t - prev_time);
        prev_time = t;
        prev_w = w;
        points.push(InertiaPoint {
            time: Time::new(t),
            inertia: MomentOfInertia::new(i_now),
            omega: AngularVelocity::new(w),
            angular_momentum: AngularMomentum::new(l),
            kinetic_energy: Energy::new(0.5 * i_now * w * w),
        });
    }
    Ok(VariableInertiaTrail {
        points,
        final_omega: AngularVelocity::new(w),
        total_angle: Dimensionless::new(total_angle),
        max_angular_momentum_drift: max_drift,
    })
}

/// One sample of the free Euler top.
///
/// Terms: PH-03-051
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EulerTopPoint {
    /// Time (s).
    pub time: Time,
    /// Angular velocity in body axes (rad s^-1).
    pub omega: [AngularVelocity; 3],
    /// Angular momentum in body axes (kg m^2 s^-1).
    pub angular_momentum: [AngularMomentum; 3],
    /// Rotational kinetic energy (J).
    pub kinetic_energy: Energy,
}

/// Result of a free Euler-top integration.
///
/// Terms: PH-03-051
#[derive(Debug, Clone, PartialEq)]
pub struct EulerTopTrail {
    /// Time history.
    pub points: Vec<EulerTopPoint>,
    /// Largest relative drift of `|L|`.
    pub max_angular_momentum_drift: f64,
    /// Largest relative drift of the kinetic energy.
    pub max_energy_drift: f64,
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Integrates a torque-free rigid body with diagonal principal inertia.
///
/// # Errors
///
/// Returns an error for non-positive inertia, duration or steps, non-finite
/// initial angular velocity, or if the implicit midpoint iteration does not
/// converge.
///
/// Terms: PH-03-051
pub fn simulate_euler_top(
    inertia: [MomentOfInertia; 3],
    omega0: [AngularVelocity; 3],
    duration: Time,
    steps: usize,
) -> Result<EulerTopTrail, InertiaError> {
    let i = inertia.map(|x| x.value());
    let w0 = omega0.map(|x| x.value());
    for (k, val) in i.iter().enumerate() {
        ensure_positive(
            *val,
            match k {
                0 => "i1",
                1 => "i2",
                _ => "i3",
            },
        )?;
    }
    ensure_positive(duration.value(), "duration")?;
    if steps < 2 {
        return Err(InertiaError::OutOfRange { name: "steps" });
    }
    if w0.iter().any(|v| !v.is_finite()) {
        return Err(InertiaError::NonFinite { name: "omega0" });
    }
    let dt = duration.value() / steps as f64;
    let rhs = |w: [f64; 3]| -> [f64; 3] {
        let l = [i[0] * w[0], i[1] * w[1], i[2] * w[2]];
        let c = cross(w, l);
        [-c[0] / i[0], -c[1] / i[1], -c[2] / i[2]]
    };
    let energy_of =
        |w: [f64; 3]| 0.5 * (i[0] * w[0] * w[0] + i[1] * w[1] * w[1] + i[2] * w[2] * w[2]);
    let l_norm = |w: [f64; 3]| -> f64 {
        let l = [i[0] * w[0], i[1] * w[1], i[2] * w[2]];
        (l[0] * l[0] + l[1] * l[1] + l[2] * l[2]).sqrt()
    };
    let e0 = energy_of(w0);
    let l0 = l_norm(w0);
    let mut w = w0;
    let mut max_l = 0.0_f64;
    let mut max_e = 0.0_f64;
    let mut points = Vec::with_capacity(steps + 1);
    let make_point = |t: f64, w: [f64; 3]| -> EulerTopPoint {
        let l = [i[0] * w[0], i[1] * w[1], i[2] * w[2]];
        EulerTopPoint {
            time: Time::new(t),
            omega: w.map(AngularVelocity::new),
            angular_momentum: l.map(AngularMomentum::new),
            kinetic_energy: Energy::new(energy_of(w)),
        }
    };
    points.push(make_point(0.0, w));
    for n in 1..=steps {
        let mut w_new = w;
        let mut converged = false;
        for _ in 0..100 {
            let mid = [
                0.5 * (w[0] + w_new[0]),
                0.5 * (w[1] + w_new[1]),
                0.5 * (w[2] + w_new[2]),
            ];
            let f = rhs(mid);
            let next = [w[0] + dt * f[0], w[1] + dt * f[1], w[2] + dt * f[2]];
            let diff = (0..3)
                .map(|k| (next[k] - w_new[k]).abs())
                .fold(0.0_f64, f64::max);
            let scale = (0..3).map(|k| next[k].abs()).fold(1.0_f64, f64::max);
            w_new = next;
            if diff <= 1e-14 * scale {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(InertiaError::NotConverged {
                name: "euler_top_midpoint",
            });
        }
        w = w_new;
        let lp = l_norm(w);
        if l0 > 0.0 {
            max_l = max_l.max((lp - l0).abs() / l0);
        }
        if e0 != 0.0 {
            max_e = max_e.max((energy_of(w) - e0).abs() / e0.abs());
        }
        points.push(make_point(n as f64 * dt, w));
    }
    Ok(EulerTopTrail {
        points,
        max_angular_momentum_drift: max_l,
        max_energy_drift: max_e,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variable_inertia_follows_i1_over_i2() {
        let i1 = MomentOfInertia::new(4.0);
        let i2 = MomentOfInertia::new(1.0);
        let w0 = AngularVelocity::new(2.0);
        let tr =
            simulate_variable_inertia(i1, i2, w0, Time::new(0.5), Torque::new(0.0), 4000).unwrap();
        assert!((tr.final_omega.value() - 8.0).abs() < 1e-8 * 8.0);
        assert!(tr.max_angular_momentum_drift < 1e-9);
    }

    #[test]
    fn euler_top_conserves_l_and_energy() {
        let inertia = [
            MomentOfInertia::new(1.0),
            MomentOfInertia::new(2.0),
            MomentOfInertia::new(3.0),
        ];
        let w0 = [
            AngularVelocity::new(1.0),
            AngularVelocity::new(0.5),
            AngularVelocity::new(0.2),
        ];
        let tr = simulate_euler_top(inertia, w0, Time::new(2.0), 1000).unwrap();
        assert!(tr.max_angular_momentum_drift < 1e-9);
        assert!(tr.max_energy_drift < 1e-9);
    }
}
