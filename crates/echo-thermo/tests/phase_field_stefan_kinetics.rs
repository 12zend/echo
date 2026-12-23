//! One-dimensional steady planar front with undercooling Ω > 1 (long run, `--release`).
//!
//! Setup: solid on the left with a no-flux end, liquid on the right with `u = −Ω` fixed far away,
//! `φ = −1` there. The front moves at `V` into the liquid. A moving window keeps the front near the
//! centre, and the liquid side is longer than `10 D / V`.
//!
//! For Ω > 1 the steady solution has the solid at the uniform temperature `1 − Ω`, and the
//! interface value is `u_i = −β V` with `β = (Ω − 1) / V`, so no extrapolation is needed:
//! `β_meas = −u_i / V` is compared with `(Ω − 1)/V` (the steady check), and with
//! `a₁(τ/(λW) − a₂ W/D)` for the `τ` and `W/D` dependence.
//!
//! Discrete equations (same as `PureMeltSim` in one dimension):
//! `τ φ_t = W² φ_xx + φ − φ³ − λ u (1 − φ²)²`,  `u_t = D u_xx + (1/2) φ_t`.
//!
//! Terms: PH-06-026, PH-06-048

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
    /// Number of cells removed from the left (moving window).
    shifted: usize,
    /// Front index the window keeps (solid length = threshold · dx, kept short so it equilibrates).
    threshold: f64,
}

#[allow(clippy::too_many_arguments, clippy::needless_range_loop)]
impl Front1d {
    fn new(
        n: usize,
        dx: f64,
        tau: f64,
        w: f64,
        d: f64,
        lambda: f64,
        omega: f64,
        x_front: f64,
    ) -> Self {
        let s2w = 2f64.sqrt() * w;
        let mut phi = vec![0.0; n];
        let mut u = vec![0.0; n];
        for i in 0..n {
            let x = i as f64 * dx;
            // Solid (φ = +1) on the left of x_front, liquid (φ = −1) on the right.
            phi[i] = -((x - x_front) / s2w).tanh();
            u[i] = if x < x_front { 1.0 - omega } else { -omega };
        }
        // Stability: explicit limits of the phase and thermal parts, with a safety factor.
        let dt_phase = tau * dx * dx / (4.0 * w * w);
        let dt_therm = dx * dx / (4.0 * d);
        let dt = 0.25 * dt_phase.min(dt_therm);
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
            threshold: 0.0,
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
        // Left: no flux (ghost cell equals the first interior cell).
        phi_new[0] = phi_new[1];
        // Right: far liquid, fixed.
        phi_new[n - 1] = -1.0;
        for i in 1..n - 1 {
            let lap_u = (self.u[i + 1] - 2.0 * self.u[i] + self.u[i - 1]) / (dx * dx);
            // u_t = D u_xx + (1/2) φ_t, with Δφ = φ_new − φ = dt φ_t.
            u_new[i] = self.u[i] + dt * self.d * lap_u + 0.5 * (phi_new[i] - self.phi[i]);
        }
        u_new[0] = u_new[1];
        u_new[n - 1] = -self.omega;
        self.phi = phi_new;
        self.u = u_new;
    }

    /// Zero crossing of φ (solid → liquid), in cells, with linear interpolation.
    fn front_index(&self) -> Option<f64> {
        for i in 0..self.phi.len() - 1 {
            let (a, b) = (self.phi[i], self.phi[i + 1]);
            if a >= 0.0 && b < 0.0 {
                return Some(i as f64 + a / (a - b));
            }
        }
        None
    }

    /// Shifts the window so that the front stays near the middle. Returns `true` if it shifted.
    fn recentre(&mut self) -> bool {
        let Some(xf) = self.front_index() else {
            return false;
        };
        if xf < self.threshold {
            return false;
        }
        self.phi.remove(0);
        self.u.remove(0);
        self.phi.push(-1.0);
        self.u.push(-self.omega);
        self.shifted += 1;
        true
    }

    /// Interface temperature `u` at φ = 0, linear interpolation.
    fn interface_u(&self) -> f64 {
        let xf = self.front_index().expect("front");
        let i = xf.floor() as usize;
        let t = xf - i as f64;
        self.u[i] * (1.0 - t) + self.u[i + 1] * t
    }

    /// Absolute front position in length units.
    fn position(&self) -> f64 {
        (self.shifted as f64 + self.front_index().expect("front")) * self.dx
    }
}

/// Runs to a steady front (|ΔV/V| < 1e-3 between windows) and returns `(V, u_i)`.
fn steady_front(
    w: f64,
    d: f64,
    tau: f64,
    lambda: f64,
    omega: f64,
    dx: f64,
    length: f64,
) -> (f64, f64, f64) {
    // Steady when both V and u_i change by less than 1e-4 (relative) between windows.
    let n = (length / dx).round() as usize;
    let thr = 0.02 * n as f64;
    let mut f = Front1d::new(n, dx, tau, w, d, lambda, omega, thr * dx);
    f.threshold = thr;
    let window_time = 20.0;
    let mut last_v = f64::NAN;
    let mut last_ui = f64::NAN;
    let mut t = 0.0;
    let mut max_time = 20_000.0;
    loop {
        let start_pos = f.position();
        let start_t = t;
        while t - start_t < window_time {
            f.step();
            t += f.dt;
            f.recentre();
        }
        let v = (f.position() - start_pos) / (t - start_t);
        if std::env::var("STEFAN_TRACE").is_ok() {
            println!(
                "  trace t = {t:.0}: V = {v:.6}, u_i = {:.6}",
                f.interface_u()
            );
        }
        let ui_now = f.interface_u();
        if last_v.is_finite()
            && (v - last_v).abs() <= 1e-4 * v.abs()
            && (ui_now - last_ui).abs() <= 1e-4 * ui_now.abs()
        {
            // Solid bulk value, 10 W behind the front (inside the solid).
            let xf = f.front_index().expect("front");
            let i_s = (xf - 10.0 * w / dx).max(0.0) as usize;
            return (v, f.interface_u(), f.u[i_s]);
        }
        last_v = v;
        last_ui = ui_now;
        max_time -= window_time;
        if max_time <= 0.0 {
            // Not steady within the budget: report the last state and let the caller flag it.
            println!("  NOT STEADY within budget (last V = {v:.6}, u_i = {ui_now:.6})");
            let xf = f.front_index().expect("front");
            let i_s = (xf - 10.0 * w / dx).max(0.0) as usize;
            return (v, ui_now, f.u[i_s]);
        }
    }
}

#[test]
#[ignore = "long run (about 2–5 min in release for both W/D points)"]
fn stefan_front_beta_intercept_gives_a2() {
    let (lambda, omega, dx, w) = (1.0, 1.2, 0.25, 1.0);
    let a1 = 5.0 * std::f64::consts::SQRT_2 / 8.0;
    for d in [2.0, 4.0] {
        let mut pts = Vec::new();
        for tau in [2.0, 4.0, 8.0] {
            // Liquid length ≥ 10 D / V with V ≈ (Ω−1)/β, β ≈ a₁τ/(λW); plus a short solid.
            let beta_est = a1 * tau / (lambda * w);
            let v_est = (omega - 1.0) / beta_est;
            let length = 10.0 * d / v_est + 60.0;
            let (v, ui, u_solid) = steady_front(w, d, tau, lambda, omega, dx, length);
            let beta_meas = -ui / v;
            let pe = v * w / d;
            println!(
                "D = {d}, tau = {tau}: V = {v:.6}, Pe = {pe:.4}, u_i = {ui:.6}, u_solid = {u_solid:.6}, β_meas = {beta_meas:.5}, (Ω−1)/V = {:.5}",
                (omega - 1.0) / v
            );
            pts.push((tau, beta_meas));
        }
        let m = pts.len() as f64;
        let st: f64 = pts.iter().map(|p| p.0).sum();
        let sb: f64 = pts.iter().map(|p| p.1).sum();
        let stt: f64 = pts.iter().map(|p| p.0 * p.0).sum();
        let stb: f64 = pts.iter().map(|p| p.0 * p.1).sum();
        let slope = (m * stb - st * sb) / (m * stt - st * st);
        let intercept = (sb - slope * st) / m;
        let a2 = -intercept * d / (a1 * w);
        println!(
            "fit D = {d}: slope = {slope:.5} (a1 = {a1:.5}), intercept = {intercept:.5}, a2 = {a2:.4} (0.6267 expected)"
        );
    }
}
