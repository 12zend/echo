//! One-dimensional undercooled planar front: `β = (Ω − 1)/V` gives `a₂` (long run, `--release`).
//!
//! Setup: solid on the left (`u = 1 − Ω`), liquid on the right (`u = −Ω + exp(−(x−x₀)V₀/D)`),
//! far field `u = −Ω` fixed, `φ = −1` there. The left end is no-flux. A moving window keeps the
//! front near the left part, and the liquid side is at least `14 D / V₀`.
//!
//! The steady front with `Ω > 1` has the interface temperature `1 − Ω`, so the kinetic coefficient
//! is `β = (Ω − 1)/V` with no extrapolation. Its dependence on `τ` gives `a₂` through
//! `β = a₁(τ/(λW) − a₂ W/D)`: `a₂ = (τ/(λW) − β/a₁) D / W`.
//!
//! Discrete equations (one dimension): `τ φ_t = W² φ_xx + φ − φ³ − λu(1−φ²)²`,
//! `u_t = D u_xx + (1/2) φ_t`.
//!
//! Terms: PH-06-026, PH-06-048

const A1: f64 = 0.883_883_476_483_184_4; // 5√2/8

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
struct Front1d {
    phi: Vec<f64>,
    u: Vec<f64>,
    dx: f64,
    dt: f64,
    tau: f64,
    w: f64,
    d: f64,
    lambda: f64,
    omega: f64,
    shifted: usize,
    threshold: usize,
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
impl Front1d {
    /// `v0` sets the initial liquid profile `u = −Ω + exp(−(x − x₀) V₀ / D)`.
    fn new(
        n: usize,
        dx: f64,
        tau: f64,
        w: f64,
        d: f64,
        lambda: f64,
        omega: f64,
        v0: f64,
        x0: f64,
    ) -> Self {
        let s2w = 2f64.sqrt() * w;
        let mut phi = vec![0.0; n];
        let mut u = vec![0.0; n];
        for i in 0..n {
            let x = i as f64 * dx;
            phi[i] = -((x - x0) / s2w).tanh();
            u[i] = if x < x0 {
                1.0 - omega
            } else {
                -omega + (-(x - x0) * v0 / d).exp()
            };
        }
        let dt = 0.25 * (tau * dx * dx / (4.0 * w * w)).min(dx * dx / (4.0 * d));
        Self {
            phi,
            u,
            dx,
            dt,
            tau,
            w,
            d,
            lambda,
            omega,
            shifted: 0,
            threshold: (x0 / dx).round() as usize,
        }
    }

    fn step(&mut self) {
        let n = self.phi.len();
        let (dx, dt) = (self.dx, self.dt);
        let mut phi_new = self.phi.clone();
        let mut u_new = self.u.clone();
        for i in 1..n - 1 {
            let lap_phi = (self.phi[i + 1] - 2.0 * self.phi[i] + self.phi[i - 1]) / (dx * dx);
            let f = self.phi[i];
            let rhs = self.w * self.w * lap_phi + f
                - f * f * f
                - self.lambda * self.u[i] * (1.0 - f * f).powi(2);
            phi_new[i] = f + dt * rhs / self.tau;
        }
        phi_new[0] = phi_new[1];
        phi_new[n - 1] = -1.0;
        for i in 1..n - 1 {
            let lap_u = (self.u[i + 1] - 2.0 * self.u[i] + self.u[i - 1]) / (dx * dx);
            u_new[i] = self.u[i] + dt * self.d * lap_u + 0.5 * (phi_new[i] - self.phi[i]);
        }
        u_new[0] = u_new[1];
        u_new[n - 1] = -self.omega;
        self.phi = phi_new;
        self.u = u_new;
    }

    fn front_index(&self) -> Option<f64> {
        for i in 0..self.phi.len() - 1 {
            let (a, b) = (self.phi[i], self.phi[i + 1]);
            if a >= 0.0 && b < 0.0 {
                return Some(i as f64 + a / (a - b));
            }
        }
        None
    }

    /// Shifts the window (drops the leftmost cell, adds liquid on the right) when the front
    /// passes the threshold index.
    fn recentre(&mut self) {
        let Some(xf) = self.front_index() else { return };
        if xf < self.threshold as f64 {
            return;
        }
        self.phi.remove(0);
        self.u.remove(0);
        self.phi.push(-1.0);
        self.u.push(-self.omega);
        self.shifted += 1;
    }

    fn position(&self) -> f64 {
        (self.shifted as f64 + self.front_index().expect("front")) * self.dx
    }

    fn interface_u(&self) -> f64 {
        let xf = self.front_index().expect("front");
        let i = xf.floor() as usize;
        let t = xf - i as f64;
        self.u[i] * (1.0 - t) + self.u[i + 1] * t
    }

    /// Solid value a distance `10 W` behind the front (inside the solid).
    fn solid_u(&self, w: f64) -> f64 {
        let xf = self.front_index().expect("front");
        let i = (xf - 10.0 * w / self.dx).max(1.0) as usize;
        self.u[i]
    }
}

#[test]
#[ignore = "long run (minutes in release); the 1D check of β = (Ω−1)/V"]
fn stefan_front_beta_gives_a2_within_three_percent() {
    let (w, d, lambda, omega, dx, tau) = (1.0, 2.0, 1.0, 1.1, 0.25, 2.0);
    let a2_theory = 0.626_666_667; // (K + J F)/(2 I), see phase_field_a2_integrals.rs
    // Predicted front speed from the theory β_th = a₁(τ/(λW) − a₂ W/D), used only for the start.
    let beta_th = A1 * (tau / (lambda * w) - a2_theory * w / d);
    let v0 = (omega - 1.0) / beta_th;
    let liquid_len = 14.0 * d / v0;
    let length = liquid_len + 20.0;
    let n = (length / dx).round() as usize;
    let x0 = 0.1 * length;
    let mut f = Front1d::new(n, dx, tau, w, d, lambda, omega, v0, x0);
    let t_total = 25.0 * d / (v0 * v0);
    // Front positions at 70 %, 85 % and 100 % of the run; V over each half of the last 30 %.
    let (t_a, t_b, t_c) = (0.7 * t_total, 0.85 * t_total, t_total);
    let mut t = 0.0;
    let (mut x_a, mut x_b) = (f64::NAN, f64::NAN);
    while t < t_c {
        f.step();
        t += f.dt;
        f.recentre();
        if x_a.is_nan() && t >= t_a {
            x_a = f.position();
        }
        if x_b.is_nan() && t >= t_b {
            x_b = f.position();
        }
    }
    let x_c = f.position();
    let v_first = (x_b - x_a) / (t_b - t_a);
    let v_second = (x_c - x_b) / (t_c - t_b);
    let v_last = v_second;
    let drift = (v_second - v_first).abs() / v_last.abs();
    let beta = (omega - 1.0) / v_last;
    let a2 = (tau / (lambda * w) - beta / A1) * d / w;
    let ui = f.interface_u();
    let solid = f.solid_u(w);
    println!(
        "Ω = {omega}, τ = {tau}, D = {d}, W = {w}: V = {v_last:.6}, last-window drift = {drift:.2e}, β = (Ω−1)/V = {beta:.5}, a₂ = {a2:.4} (thin-interface value {a2_theory:.4}), u_i = {ui:.5}, solid u = {solid:.5} (1−Ω = {:.5})",
        1.0 - omega
    );
    assert!(drift < 1e-3, "V not steady: drift {drift:.2e}");
    assert!(
        (solid - (1.0 - omega)).abs() < 1e-3,
        "solid u {solid} vs 1−Ω"
    );
    assert!(
        (a2 - a2_theory).abs() / a2_theory < 0.03,
        "a2 = {a2} vs {a2_theory}"
    );
}
