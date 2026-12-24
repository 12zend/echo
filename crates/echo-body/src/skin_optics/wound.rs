//! Wound closure (PH-15-033): linear area model T0 and the Fisher-KPP
//! reaction-diffusion model T1.
//!
//! Card references: dA/dt = -v (T0); du/dt = D u_xx + r u (1 - u) with the
//! pulled front speed c = 2 sqrt(D r) (Fisher 1937; derivation not re-read
//! from the original paper: 未照合).
//!
//! Terms: PH-15-033

use echo_core::units::{Area, Length, Time, Velocity};

/// Integrates the linear wound-area closure dA/dt = -v with classical RK4.
///
/// `closure_rate` is in m^2 s^-1. The area is clamped at zero once closed.
///
/// Terms: PH-15-033
pub fn closed_area(initial: Area, closure_rate: f64, time: Time) -> Area {
    let (a0, rate, t) = (initial.value(), closure_rate, time.value());
    let steps = 200usize;
    let dt = t / steps as f64;
    let mut a = a0;
    for _ in 0..steps {
        // The right-hand side is constant, so RK4 reduces to the exact
        // quadrature of the linear rate; it is still a numerical update.
        let k1 = -rate;
        let k2 = -rate;
        let k3 = -rate;
        let k4 = -rate;
        a += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    Area::new(a.max(0.0))
}

/// Measured pulled-front speed of the 1D Fisher-KPP equation from an explicit
/// RK4 integration of `u_t = D u_xx + r u (1 - u)` with a step initial state.
///
/// The grid is scaled to the characteristic length `sqrt(D / r)`: 880 cells
/// over 220 characteristic lengths and 8000 steps to `100 / r`. The speed is
/// fitted from the `u = 0.5` crossing between `80 / r` and `100 / r`.
///
/// Fails when `diffusion` or `growth` is not positive.
///
/// Terms: PH-15-033
pub fn fisher_kpp_front_speed(diffusion: f64, growth: f64) -> Result<Velocity, &'static str> {
    if !(diffusion.is_finite() && diffusion > 0.0) {
        return Err("diffusion must be positive and finite");
    }
    if !(growth.is_finite() && growth > 0.0) {
        return Err("growth must be positive and finite");
    }
    let chi = (diffusion / growth).sqrt();
    let dx = chi / 4.0;
    let dt = 0.2 * dx * dx / diffusion;
    let nx = 880usize;
    let x0 = 40usize; // 10 characteristic lengths
    let mut rho = vec![0.0_f64; nx];
    for v in rho.iter_mut().take(x0 + 1) {
        *v = 1.0;
    }
    let inv_dx2 = 1.0 / (dx * dx);
    let rhs = |u: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0_f64; nx];
        for i in 1..nx - 1 {
            let lap = (u[i + 1] - 2.0 * u[i] + u[i - 1]) * inv_dx2;
            out[i] = diffusion * lap + growth * u[i] * (1.0 - u[i]);
        }
        // Zero-flux boundaries.
        let lap0 = (u[1] - u[0]) * inv_dx2;
        out[0] = diffusion * lap0 + growth * u[0] * (1.0 - u[0]);
        let lapn = (u[nx - 2] - u[nx - 1]) * inv_dx2;
        out[nx - 1] = diffusion * lapn + growth * u[nx - 1] * (1.0 - u[nx - 1]);
        out
    };
    let steps = 8000usize;
    let mut t = 0.0;
    let mut t_a = 0.0;
    let mut x_a = 0.0;
    let mut x_b = 0.0;
    let mut found_a = false;
    for _ in 1..=steps {
        let k1 = rhs(&rho);
        let u2: Vec<f64> = rho.iter().zip(&k1).map(|(v, k)| v + 0.5 * dt * k).collect();
        let k2 = rhs(&u2);
        let u3: Vec<f64> = rho.iter().zip(&k2).map(|(v, k)| v + 0.5 * dt * k).collect();
        let k3 = rhs(&u3);
        let u4: Vec<f64> = rho.iter().zip(&k3).map(|(v, k)| v + dt * k).collect();
        let k4 = rhs(&u4);
        for i in 0..nx {
            rho[i] += dt / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
        }
        t += dt;
        let target_a = 80.0 / growth;
        let target_b = 100.0 / growth;
        if !found_a && t >= target_a {
            x_a = crossing(&rho, dx).ok_or("front left the grid before 80/r")?;
            t_a = t;
            found_a = true;
        }
        if t >= target_b {
            x_b = crossing(&rho, dx).ok_or("front left the grid before 100/r")?;
            break;
        }
    }
    Ok(Velocity::new((x_b - x_a) / (100.0 / growth - t_a)))
}

fn crossing(u: &[f64], dx: f64) -> Option<f64> {
    for i in 0..u.len() - 1 {
        if u[i] >= 0.5 && u[i + 1] < 0.5 {
            return Some(i as f64 * dx + dx * (u[i] - 0.5) / (u[i] - u[i + 1]));
        }
    }
    None
}

/// Evaluates the wound area at fixed age for the lab (helper used only for
/// diagnostics; the area model itself is [`closed_area`]).
///
/// Terms: PH-15-033
pub fn wound_fraction(initial: Area, remaining: Area) -> f64 {
    if initial.value() <= 0.0 {
        0.0
    } else {
        (remaining.value() / initial.value()).clamp(0.0, 1.0)
    }
}

/// Characteristic wound diameter from an area (circular wound assumption).
///
/// Terms: PH-15-033
pub fn wound_diameter(area: Area) -> Length {
    Length::new((4.0 * area.value() / std::f64::consts::PI).max(0.0).sqrt())
}

/// Consistency helper for the 1D grid spacing used by
/// [`fisher_kpp_front_speed`].
///
/// Terms: PH-15-033
pub fn front_grid_spacing(characteristic_length: Length) -> Length {
    Length::new(characteristic_length.value() / 4.0)
}
