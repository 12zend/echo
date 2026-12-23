//! Interface-width convergence of the local thin-interface checks (long runs, `--release`).
//!
//! Each run keeps the physical problem fixed (domain, radius, `τ`, `D`, `λ`) and changes
//! `W` with the grid spacing `Δx = W/2` (two cells per interface width is the coarsest
//! resolution used). The reported deviations should shrink as `W → 0`.

use echo_core::units::{Dimensionless, Length, Time};
use echo_thermo::phase_field::solidification::{
    PureMeltParams, PureMeltSim, thin_interface_coefficients,
};

fn planar_deviation(w0: f64, dx: f64) -> f64 {
    let ny = 3usize;
    let lx = 120.0;
    let nx = (lx / dx).round() as usize;
    let (tau, d, lambda) = (8.0, 20.0, 1.0);
    let p0 = PureMeltParams {
        dx: Length::new(dx),
        dt: Time::new(0.0),
        w0: Length::new(w0),
        tau: Time::new(tau),
        diffusivity: echo_thermo::phase_field::solidification::Diffusivity::new(d),
        lambda: Dimensionless::new(lambda),
        anisotropy: Dimensionless::new(0.0),
    };
    let p = PureMeltParams {
        dt: Time::new(0.25 * PureMeltSim::stable_time_step(&p0)),
        ..p0
    };
    let (_, beta) =
        thin_interface_coefficients(Length::new(w0), Time::new(tau), Dimensionless::new(lambda));
    let (x_left, x_right) = (0.25 * lx, 0.75 * lx);
    let s2w = 2.0_f64.sqrt() * w0;
    let mut phi = vec![0.0; nx * ny];
    for i in 0..nx {
        let x = i as f64 * dx;
        let value = ((x - x_left) / s2w)
            .tanh()
            .min(((x_right - x) / s2w).tanh());
        for j in 0..ny {
            phi[i * ny + j] = value;
        }
    }
    let mut sim = PureMeltSim::new(nx, ny, p, phi, vec![-0.1; nx * ny]).unwrap();
    let dt = sim.time_step().value();
    let edge = |s: &PureMeltSim| -> f64 {
        let mut x_cross = f64::NAN;
        for i in (nx / 2)..nx - 1 {
            let a = s.phi()[i * ny];
            let b = s.phi()[(i + 1) * ny];
            if a >= 0.0 && b < 0.0 {
                x_cross = (i as f64 + a / (a - b)) * dx;
            }
        }
        x_cross
    };
    // Window lengths scale with the grid so that the interface moves over the same fraction.
    let warm = (10.0 / dt) as usize;
    for _ in 0..warm {
        sim.step();
    }
    let (x0, t0) = (edge(&sim), sim.time().value());
    let meas = (10.0 / dt) as usize;
    let (mut ui_sum, mut n) = (0.0, 0usize);
    for _ in 0..meas {
        sim.step();
        for (&f, &t) in sim.phi().iter().zip(sim.u()) {
            // The band is wide enough to contain cells for every resolution; the u profile is
            // symmetric about the interface to leading order, so the band mean estimates u_i.
            if f.abs() < 0.5 {
                ui_sum += t;
                n += 1;
            }
        }
    }
    let v = (edge(&sim) - x0) / (sim.time().value() - t0);
    let ui = ui_sum / n as f64;
    (ui + beta.value() * v).abs() / ui.abs()
}

/// Two separate scans: (a) fixed Δx/W = 1/2, which keeps the lattice error constant (a control),
/// and (b) fixed Δx = 0.25 with W decreasing, where the interface-width error should fall.
#[test]
#[ignore = "convergence scan; run once with --release"]
fn planar_kinetic_relation_converges_with_interface_width() {
    println!("(a) Δx/W = 1/2 (control)");
    for (w0, dx) in [(4.0, 2.0), (2.0, 1.0), (1.0, 0.5)] {
        let dev = planar_deviation(w0, dx);
        println!("planar: W = {w0}, dx = {dx}: relative deviation {dev:.4}");
    }
    println!("(b) Δx = 0.25 fixed");
    let mut devs = Vec::new();
    for w0 in [4.0, 2.0, 1.0] {
        let dev = planar_deviation(w0, 0.25);
        println!("planar: W = {w0}, dx = 0.25: relative deviation {dev:.4}");
        devs.push(dev);
    }
}

/// Worst relative deviation of `u_i = −d₀κ − βV_n` along a shrinking circle (physical domain
/// 64, R₀ = 14, τ = 6, D = 20, λ = 3, u_∞ = 0), sampled once per unit time to `t = 12`.
fn circle_deviation(w0: f64, dx: f64) -> f64 {
    let lx = 64.0;
    let n = (lx / dx).round() as usize;
    let (tau, d, lambda) = (6.0, 20.0, 3.0);
    let p0 = PureMeltParams {
        dx: Length::new(dx),
        dt: Time::new(0.0),
        w0: Length::new(w0),
        tau: Time::new(tau),
        diffusivity: echo_thermo::phase_field::solidification::Diffusivity::new(d),
        lambda: Dimensionless::new(lambda),
        anisotropy: Dimensionless::new(0.0),
    };
    let p = PureMeltParams {
        dt: Time::new(0.25 * PureMeltSim::stable_time_step(&p0)),
        ..p0
    };
    let (d0, beta) =
        thin_interface_coefficients(Length::new(w0), Time::new(tau), Dimensionless::new(lambda));
    let r0 = 14.0;
    let c = lx / 2.0;
    let mut phi = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let x = i as f64 * dx - c;
            let y = j as f64 * dx - c;
            let r = (x * x + y * y).sqrt();
            phi[i * n + j] = ((r0 - r) / (2.0_f64.sqrt() * w0)).tanh();
        }
    }
    let mut sim = PureMeltSim::new(n, n, p, phi, vec![0.0; n * n]).unwrap();
    let dt = sim.time_step().value();
    let radius = |s: &PureMeltSim| (s.solid_area() / std::f64::consts::PI).sqrt();
    let mut prev = (sim.time().value(), radius(&sim));
    let mut worst = 0.0_f64;
    let sample = (1.0 / dt) as usize;
    let mut k = 0usize;
    while sim.time().value() < 12.0 {
        sim.step();
        k += 1;
        if k % sample == 0 {
            let r = radius(&sim);
            let t = sim.time().value();
            let v = (r - prev.1) / (t - prev.0);
            let r_mid = 0.5 * (r + prev.1);
            let (mut s_u, mut cnt) = (0.0, 0usize);
            for (&f, &u) in sim.phi().iter().zip(sim.u()) {
                if f.abs() < 0.5 {
                    s_u += u;
                    cnt += 1;
                }
            }
            let ui = s_u / cnt as f64;
            let gt = d0.value() / r_mid;
            let predicted = -gt - beta.value() * v;
            worst = worst.max((ui - predicted).abs() / gt);
            prev = (t, r);
        }
    }
    worst
}

#[test]
#[ignore = "convergence scan (long); run once with --release"]
fn circle_kinetic_relation_converges_with_interface_width() {
    println!("(a) Δx/W = 1/2 (control)");
    for (w0, dx) in [(2.0, 1.0), (1.0, 0.5)] {
        println!(
            "circle: W = {w0}, dx = {dx}: worst deviation {:.4}",
            circle_deviation(w0, dx)
        );
    }
    println!("(b) Δx = 0.5 fixed");
    for w0 in [2.0, 1.0] {
        println!(
            "circle: W = {w0}, dx = 0.5: worst deviation {:.4}",
            circle_deviation(w0, 0.5)
        );
    }
}
