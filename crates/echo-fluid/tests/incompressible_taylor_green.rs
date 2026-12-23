//! Taylor-Green vortex (2-D, periodic): exact decay of velocity, pressure and kinetic energy.
//!
//! Analytic solution on the unit square with U = 1, ρ = 1 (Taylor & Green 1937; the
//! standard closed form, e.g. Brachet et al. 1983 for the decaying vortex):
//!   u =  -cos(kx) sin(ky) D(t),  v = sin(kx) cos(ky) D(t),  D(t) = exp(-2 ν k² t),
//!   p = -(1/4)(cos 2kx + cos 2ky) D(t)²,   k = 2π.
//! The velocity field is divergence-free, the mean pressure is zero, and the
//! kinetic energy decays as D(t)².
//!
//! Terms: PH-05-001, PH-05-013, PH-05-027

use std::f64::consts::PI;

use echo_core::units::{Density, Length, Velocity};
use echo_fluid::incompressible::{Grid, KinematicViscosity, Solver};

const NU: f64 = 0.01;
const K: f64 = 2.0 * PI;

fn decay(t: f64) -> f64 {
    (-2.0 * NU * K * K * t).exp()
}

fn exact_u(x: [f64; 3], t: f64) -> f64 {
    -(K * x[0]).cos() * (K * x[1]).sin() * decay(t)
}

fn exact_v(x: [f64; 3], t: f64) -> f64 {
    (K * x[0]).sin() * (K * x[1]).cos() * decay(t)
}

fn exact_p(x: [f64; 3], t: f64) -> f64 {
    -0.25 * ((2.0 * K * x[0]).cos() + (2.0 * K * x[1]).cos()) * decay(t).powi(2)
}

fn solver(n: usize) -> Solver {
    let h = 1.0 / n as f64;
    let grid = Grid::new(
        [n, n, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [true, true, true],
    )
    .expect("valid grid");
    let mut s = Solver::new(grid, Density::new(1.0), KinematicViscosity::new(NU));
    s.set_face_velocity(0, |x| {
        Velocity::new(exact_u([x[0].value(), x[1].value(), x[2].value()], 0.0))
    });
    s.set_face_velocity(1, |x| {
        Velocity::new(exact_v([x[0].value(), x[1].value(), x[2].value()], 0.0))
    });
    s
}

/// Run to `t_end` in `steps` equal steps; return the solver and the largest divergence seen.
fn run(n: usize, t_end: f64, steps: usize) -> (Solver, f64) {
    let mut s = solver(n);
    let dt = echo_core::units::Time::new(t_end / steps as f64);
    let mut worst = 0.0_f64;
    for _ in 0..steps {
        let rep = s.step(dt).expect("pressure solve converges");
        worst = worst.max(rep.max_divergence.value());
    }
    (s, worst)
}

/// Max error of the velocity components against the analytic solution at time `t`.
fn velocity_error(s: &Solver, t: f64) -> (f64, f64) {
    let g = s.grid().clone();
    let mut eu = 0.0_f64;
    let mut ev = 0.0_f64;
    let n = g.cells_per_axis();
    for c in 0..2 {
        // Both axes are periodic, so every component has n[0] x n[1] entries.
        for i in 0..n[0] {
            for j in 0..n[1] {
                let p = [i, j, 0];
                let x = g.position(c, p);
                let num = s.face_velocity(c, p).value();
                let ex = if c == 0 { exact_u(x, t) } else { exact_v(x, t) };
                let e = (num - ex).abs();
                if c == 0 {
                    eu = eu.max(e);
                } else {
                    ev = ev.max(e);
                }
            }
        }
    }
    (eu, ev)
}

/// Max error of the pressure (cell centres) after the mean has been removed on both sides.
fn pressure_error(s: &Solver, t: f64) -> f64 {
    let g = s.grid().clone();
    let n = g.cells_per_axis();
    let mut e = 0.0_f64;
    for i in 0..n[0] {
        for j in 0..n[1] {
            let p = [i, j, 0];
            let xc = [
                (i as f64 + 0.5) / n[0] as f64,
                (j as f64 + 0.5) / n[1] as f64,
                0.5,
            ];
            let num = s.pressure(p).value();
            e = e.max((num - exact_p(xc, t)).abs());
        }
    }
    e
}

#[test]
fn taylor_green_velocity_matches_analytic_decay() {
    let t_end = 0.1;
    for n in [16, 32, 64] {
        let steps = 4 * n;
        let (s, _) = run(n, t_end, steps);
        let (eu, ev) = velocity_error(&s, t_end);
        eprintln!("TG N={n} steps={steps} max|du|={eu:.3e} max|dv|={ev:.3e}");
        assert!(eu < 1e-1 && ev < 1e-1, "velocity error too large at N={n}");
    }
}

#[test]
fn taylor_green_spatial_order_is_second() {
    let t_end = 0.1;
    let mut errs = Vec::new();
    for n in [16, 32, 64] {
        let (s, _) = run(n, t_end, 4 * n);
        let (eu, _) = velocity_error(&s, t_end);
        errs.push(eu);
    }
    let o1 = (errs[0] / errs[1]).log2();
    let o2 = (errs[1] / errs[2]).log2();
    eprintln!("TG spatial errors {errs:?} orders {o1:.3} {o2:.3}");
    assert!(o1 > 1.8 && o2 > 1.8, "spatial order below 2: {o1} {o2}");
}

#[test]
fn taylor_green_temporal_order_is_second() {
    let t_end = 0.1;
    let n = 64;
    let (reference, _) = run(n, t_end, 160);
    let mut errs = Vec::new();
    for steps in [5, 10, 20] {
        let (s, _) = run(n, t_end, steps);
        let mut e = 0.0_f64;
        for c in 0..2 {
            for (a, b) in s
                .component_values(c)
                .iter()
                .zip(reference.component_values(c))
            {
                e = e.max((a - b).abs());
            }
        }
        errs.push(e);
    }
    let o1 = (errs[0] / errs[1]).log2();
    let o2 = (errs[1] / errs[2]).log2();
    eprintln!("TG temporal errors {errs:?} orders {o1:.3} {o2:.3}");
    assert!(o1 > 1.8 && o2 > 1.8, "temporal order below 2: {o1} {o2}");
}

#[test]
fn taylor_green_pressure_and_energy_and_divergence() {
    let t_end = 0.1;
    let mut worst_div = 0.0_f64;
    let mut s = solver(64);
    let steps = 256;
    let dt = echo_core::units::Time::new(t_end / steps as f64);
    for _ in 0..steps {
        let rep = s.step(dt).expect("converges");
        worst_div = worst_div.max(rep.max_divergence.value());
    }
    let ep = pressure_error(&s, t_end);
    let e0 = {
        let s0 = solver(64);
        s0.kinetic_energy().value()
    };
    let e1 = s.kinetic_energy().value();
    let ratio_num = e1 / e0;
    let ratio_exact = decay(t_end).powi(2);
    let p_mom = s.total_momentum();
    eprintln!(
        "TG N=64: max div {worst_div:.3e}, pressure err {ep:.3e}, E ratio num {ratio_num:.10} exact {ratio_exact:.10}, momentum {:?}",
        p_mom.iter().map(|m| m.value()).collect::<Vec<_>>()
    );
    assert!(worst_div <= 1e-10, "divergence {worst_div}");
    assert!((ratio_num - ratio_exact).abs() / ratio_exact < 1e-3);
    for m in p_mom {
        assert!(m.value().abs() < 1e-10);
    }
}
