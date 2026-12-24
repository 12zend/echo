//! Free drift of a sea-ice floe under wind stress, linear water drag and Coriolis
//! (PH-10-013 T1).
//!
//! `dU/dt = F - r U - f z_hat x U`, with `F = tau_a / m` the wind forcing per unit mass.
//! In components `du/dt = F_x - r u + f v`, `dv/dt = F_y - r v - f u`. The steady solution
//! is `u = (r F_x + f F_y)/(r^2 + f^2)`, `v = (r F_y - f F_x)/(r^2 + f^2)` (card PH-10-013).
//!
//! Terms: PH-10-013

use echo_core::units::{Acceleration, Frequency, Velocity};

/// Steady free-drift velocity `(u, v)` for constant forcing `(fx, fy)` (m s^-2).
///
/// Terms: PH-10-013
pub fn steady_drift(
    forcing_x: Acceleration<f64>,
    forcing_y: Acceleration<f64>,
    drag_rate: Frequency<f64>,
    coriolis: Frequency<f64>,
) -> (Velocity<f64>, Velocity<f64>) {
    let (fx, fy) = (forcing_x.value(), forcing_y.value());
    let (r, f) = (drag_rate.value(), coriolis.value());
    let den = r * r + f * f;
    (
        Velocity::new((r * fx + f * fy) / den),
        Velocity::new((r * fy - f * fx) / den),
    )
}

/// One RK4 step of the free-drift ODE.
///
/// Terms: PH-10-013
pub fn rk4_step(state: (f64, f64), forcing: (f64, f64), r: f64, f: f64, dt: f64) -> (f64, f64) {
    let deriv = |s: (f64, f64)| (forcing.0 - r * s.0 + f * s.1, forcing.1 - r * s.1 - f * s.0);
    let (u, v) = state;
    let k1 = deriv((u, v));
    let k2 = deriv((u + 0.5 * dt * k1.0, v + 0.5 * dt * k1.1));
    let k3 = deriv((u + 0.5 * dt * k2.0, v + 0.5 * dt * k2.1));
    let k4 = deriv((u + dt * k3.0, v + dt * k3.1));
    (
        u + dt / 6.0 * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0),
        v + dt / 6.0 * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1),
    )
}

/// Integrates the free-drift ODE for `steps` steps of `dt` and returns `(t, u, v)`.
///
/// Terms: PH-10-013
pub fn integrate_drift(
    forcing: (f64, f64),
    r: f64,
    f: f64,
    dt: f64,
    steps: usize,
) -> Vec<(f64, f64, f64)> {
    let mut s = (0.0, 0.0);
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, 0.0, 0.0));
    for i in 1..=steps {
        s = rk4_step(s, forcing, r, f, dt);
        out.push((i as f64 * dt, s.0, s.1));
    }
    out
}
