//! Wall-bounded laminar flows: plane Poiseuille, Stokes' first problem (impulsively started
//! plate) and the staircase circular pipe (Poiseuille flow in a cylinder).
//!
//! Analytic references (independent of the solver):
//! - Plane Poiseuille, walls at y = 0 and y = H, body acceleration G:
//!   u(y) = G / (2ν) · y (H − y)  (steady state).
//! - Stokes' first problem: plate at y = 0 moves with U from t = 0, fluid initially at rest,
//!   u(y, t) = U erfc(y / (2 sqrt(ν t)))  (Stokes 1851; Schlichting, Boundary-Layer Theory).
//! - Circular pipe, radius R, body acceleration G along the axis:
//!   u(r) = G / (4ν) (R² − r²),  volume flow Q = π G R⁴ / (8ν).
//!
//! Terms: PH-05-002, PH-05-027, PH-05-028

use echo_core::units::{Acceleration, Density, Length, Time, Velocity};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Side, Solver, Walls};

fn solver_2d(nx: usize, ny: usize, h: f64, nu: f64) -> Solver {
    let grid = Grid::new(
        [nx, ny, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [true, false, true],
    )
    .expect("valid grid");
    Solver::new(grid, Density::new(1.0), KinematicViscosity::new(nu))
}

/// Steady plane Poiseuille flow at resolution `ny`: (profile error, max divergence, max |p|, wall-force ratio).
fn plane_poiseuille(ny: usize) -> (f64, f64, f64, f64) {
    let nu = 0.1;
    let g_acc = 0.1;
    let h = 1.0 / ny as f64;
    let nx = 4;
    let mut s = solver_2d(nx, ny, h, nu);
    s.set_body_acceleration([
        Acceleration::new(g_acc),
        Acceleration::new(0.0),
        Acceleration::new(0.0),
    ]);
    let dt = Time::new(0.002);
    let steps = 10000; // t = 20 s; the slowest mode decays as e^{-π² ν t} ≈ 2e-9
    let mut worst_div = 0.0_f64;
    for _ in 0..steps {
        let rep = s.step(dt).expect("converges");
        worst_div = worst_div.max(rep.max_divergence.value());
    }
    let mut err = 0.0_f64;
    for j in 0..ny {
        let y = (j as f64 + 0.5) * h;
        let exact = g_acc / (2.0 * nu) * y * (1.0 - y);
        let num = s.face_velocity(0, [0, j, 0]).value();
        err = err.max((num - exact).abs());
    }
    // Pressure: nothing drives a pressure difference in this flow.
    let pmax = (0..nx)
        .flat_map(|i| (0..ny).map(move |j| [i, j, 0]))
        .map(|c| s.pressure(c).value().abs())
        .fold(0.0, f64::max);
    // Force balance: wall friction on the fluid equals minus the body force ρ G V.
    let volume = nx as f64 * h * 1.0 * (ny as f64 * h); // Lx · H · Lz with Lz = h_z = 1
    let body = g_acc * volume;
    let wall_x: f64 = [Side::Low, Side::High]
        .iter()
        .map(|&side| s.domain_wall_force(1, side)[0].value())
        .sum();
    (err, worst_div, pmax, wall_x / -body)
}

#[test]
fn plane_poiseuille_profile_is_second_order_and_balances_force() {
    let umax = 0.1 / (2.0 * 0.1) * 0.25;
    let (e16, d16, p16, f16) = plane_poiseuille(16);
    let (e32, d32, p32, f32_) = plane_poiseuille(32);
    let order = (e16 / e32).log2();
    eprintln!(
        "Poiseuille ny=16: err {e16:.3e}, div {d16:.1e}, |p| {p16:.1e}, F/(-body) {f16:.8}; \
         ny=32: err {e32:.3e} (umax {umax:.4}), div {d32:.1e}, |p| {p32:.1e}, F/(-body) {f32_:.8}; order {order:.3}"
    );
    // The ghost-point wall gives a second-order steady error a·h²/2 with a = G/(2ν).
    assert!(order > 1.9, "profile order {order}");
    assert!(e32 / umax < 2e-3, "profile error {e32}");
    assert!(d16 < 1e-10 && d32 < 1e-10, "divergence");
    assert!(p16 < 1e-10 && p32 < 1e-10, "spurious pressure");
    assert!(
        (f32_ - 1.0).abs() < 1e-6 && (f16 - 1.0).abs() < 1e-6,
        "force balance"
    );
}

/// erf by its Maclaurin series; accurate for |x| ≲ 4 in double precision.
fn erf_series(x: f64) -> f64 {
    let mut term = x;
    let mut sum = x;
    let x2 = x * x;
    for n in 1..200 {
        term *= -x2 / n as f64;
        let add = term / (2 * n + 1) as f64;
        sum += add;
        if add.abs() < 1e-17 * sum.abs() {
            break;
        }
    }
    2.0 / std::f64::consts::PI.sqrt() * sum
}

#[test]
fn stokes_first_problem_matches_erfc_profile() {
    let nu = 0.01;
    let u_plate = 1.0;
    let ny = 200;
    let h = 1.0 / ny as f64;
    let mut s = solver_2d(4, ny, h, nu);
    let mut walls = Walls::stationary();
    walls.set(
        1,
        Side::Low,
        [
            Velocity::new(u_plate),
            Velocity::new(0.0),
            Velocity::new(0.0),
        ],
    );
    s.set_walls(walls);
    let dt: f64 = 2e-4;
    let t_end = 0.5;
    let steps = (t_end / dt).round() as usize;
    for _ in 0..steps {
        s.step(Time::new(dt)).expect("converges");
    }
    let t = steps as f64 * dt;
    let mut err = 0.0_f64;
    let mut checked = 0;
    for j in 0..ny {
        let y = (j as f64 + 0.5) * h;
        if y > 0.5 {
            // The far wall at y = 1 changes the profile by erfc(3.5) ≈ 7e-7 at most here.
            break;
        }
        let exact = u_plate * (1.0 - erf_series(y / (2.0 * (nu * t).sqrt())));
        let num = s.face_velocity(0, [0, j, 0]).value();
        err = err.max((num - exact).abs());
        checked += 1;
    }
    eprintln!("Stokes first problem: max error {err:.3e} over {checked} cells (t = {t})");
    // Discretization error of the impulsively started wall, measured in the test: report, not hide.
    assert!(err < 5e-4, "Stokes profile error {err}");
}

#[test]
fn staircase_pipe_poiseuille_converges_to_circular_profile() {
    let nu = 0.1;
    let g_acc = 0.1;
    let radius = 0.4;
    let mut results = Vec::new();
    for n in [16usize, 32] {
        let h = 1.0 / n as f64;
        let grid = Grid::new(
            [n, n, 2],
            [Length::new(h), Length::new(h), Length::new(h)],
            [true, true, true],
        )
        .expect("valid grid");
        let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(nu));
        let mut mask = Vec::with_capacity(n * n * 2);
        for _k in 0..2 {
            for j in 0..n {
                for i in 0..n {
                    let x = (i as f64 + 0.5) * h - 0.5;
                    let y = (j as f64 + 0.5) * h - 0.5;
                    mask.push(x * x + y * y > radius * radius);
                }
            }
        }
        s.set_solid(mask).expect("mask length");
        s.set_body_acceleration([
            Acceleration::new(0.0),
            Acceleration::new(0.0),
            Acceleration::new(g_acc),
        ]);
        // Explicit diffusion in 3-D: ν dt (6 / h²) ≤ 1; use half of that limit.
        let dt = 0.5 * h * h / (6.0 * nu);
        let steps = (6.0 / dt).ceil() as usize;
        let dt = Time::new(6.0 / steps as f64);
        for _ in 0..steps {
            s.step(dt).expect("converges");
        }
        // Compare the axial velocity of fluid cells with the analytic profile in terms of the cell radius.
        let mut err = 0.0_f64;
        let mut flow = 0.0_f64;
        let mut volume = 0.0_f64;
        for j in 0..n {
            for i in 0..n {
                let cell = [i, j, 0];
                if !s.is_fluid(cell) {
                    continue;
                }
                let x = (i as f64 + 0.5) * h - 0.5;
                let y = (j as f64 + 0.5) * h - 0.5;
                let r2 = x * x + y * y;
                let exact = g_acc / (4.0 * nu) * (radius * radius - r2);
                let num = 0.5
                    * (s.face_velocity(2, [i, j, 0]).value()
                        + s.face_velocity(2, [i, j, 1]).value());
                err = err.max((num - exact).abs());
                flow += num * h * h;
                volume += h * h;
            }
        }
        let q_exact = std::f64::consts::PI * g_acc * radius.powi(4) / (8.0 * nu);
        let umax = g_acc / (4.0 * nu) * radius * radius;
        // Force balance: staircase wall friction on the fluid equals minus the body force ρ G V.
        // `volume` counts fluid cells in the xy-plane; the depth of the periodic box is 2h.
        let body = 1.0 * g_acc * volume * 2.0 * h;
        let wall_z = s.solid_wall_force()[2].value();
        let q_ratio = flow / q_exact;
        eprintln!(
            "pipe N={n}: max|u-exact|/umax={:.4e}, Q/Q_exact={q_ratio:.5}, wall Fz/(-body)={:.5}",
            err / umax,
            wall_z / -body
        );
        results.push((n, err / umax, q_ratio, wall_z / -body));
    }
    // The staircase error is first order in h; report the measured values, and require the
    // errors to shrink with resolution.
    assert!(
        results[1].1 < results[0].1,
        "pipe error does not decrease with resolution"
    );
}
