//! Numerical determination of the kinetic-cancellation coefficient `a₂` (long runs, `--release`).
//!
//! For a steadily moving planar front, the local interface temperature `u_i` (band mean of `u`
//! over `|φ| < 0.5`) and the front speed `V` are measured for several relaxation times `τ`.
//! The slope `s(τ) = u_i / V` is linear in `τ` with slope `−a₁/(λW)` (solvability, derived in
//! the solver module). Its intercept `s₀` is the non-`τ` kinetic term of the discrete model.
//! The kinetic coefficient vanishes at `τ*` where `s(τ*) = 0`, and the Karma–Rappel relation
//! `τ* = a₂ λ W² / D` then gives
//!
//! `a₂ = τ* D / (λ W²)`,   with `τ* = −s₀ λ W / a₁`.
//!
//! This is a measurement of the model, not a transcription of the literature value.

use echo_core::units::{Dimensionless, Length, Time};
use echo_thermo::phase_field::solidification::{A1, Diffusivity, PureMeltParams, PureMeltSim};

/// Returns `(u_i, V)` for a planar front with relaxation time `tau`.
fn front_state(w0: f64, dx: f64, tau: f64, d: f64, lambda: f64, u_inf: f64) -> (f64, f64) {
    let ny = 3usize;
    let lx = 120.0;
    let nx = (lx / dx).round() as usize;
    let p0 = PureMeltParams {
        dx: Length::new(dx),
        dt: Time::new(0.0),
        w0: Length::new(w0),
        tau: Time::new(tau),
        diffusivity: Diffusivity::new(d),
        lambda: Dimensionless::new(lambda),
        anisotropy: Dimensionless::new(0.0),
    };
    let p = PureMeltParams {
        dt: Time::new(0.25 * PureMeltSim::stable_time_step(&p0)),
        ..p0
    };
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
    let mut sim = PureMeltSim::new(nx, ny, p, phi, vec![u_inf; nx * ny]).unwrap();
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
    // Warm up for several relaxation times, then measure.
    for _ in 0..((10.0 * tau.max(10.0) / dt) as usize) {
        sim.step();
    }
    let (x0, t0) = (edge(&sim), sim.time().value());
    let meas = (10.0 / dt) as usize;
    let (mut ui_sum, mut n) = (0.0, 0usize);
    for _ in 0..meas {
        sim.step();
        for (&f, &t) in sim.phi().iter().zip(sim.u()) {
            if f.abs() < 0.5 {
                ui_sum += t;
                n += 1;
            }
        }
    }
    let v = (edge(&sim) - x0) / (sim.time().value() - t0);
    (ui_sum / n as f64, v)
}

#[test]
#[ignore = "long measurement; run once with --release"]
fn kinetic_cancellation_coefficient_a2_measured_from_planar_fronts() {
    let (w0, d, lambda, dx) = (4.0, 20.0, 1.0, 0.25);
    let u_inf = -0.1;
    let mut points = Vec::new();
    for tau in [2.0, 4.0, 8.0] {
        let (ui, v) = front_state(w0, dx, tau, d, lambda, u_inf);
        let s = ui / v;
        println!("tau = {tau}: u_i = {ui:.6}, V = {v:.6}, s = u_i/V = {s:.5}");
        points.push((tau, s));
    }
    // Least-squares line s = slope·τ + intercept.
    let m = points.len() as f64;
    let st: f64 = points.iter().map(|p| p.0).sum();
    let ss: f64 = points.iter().map(|p| p.1).sum();
    let stt: f64 = points.iter().map(|p| p.0 * p.0).sum();
    let sts: f64 = points.iter().map(|p| p.0 * p.1).sum();
    let slope = (m * sts - st * ss) / (m * stt - st * st);
    let intercept = (ss - slope * st) / m;
    let a1_measured = -slope * w0 * lambda;
    println!(
        "fit: slope = {slope:.5} (expected −a1/(λW) = {:.5}), a1 measured = {a1_measured:.5} (a1 = {A1:.5})",
        -A1 / (lambda * w0)
    );
    let tau_star = -intercept / slope;
    let a2 = tau_star * d / (lambda * w0 * w0);
    println!("intercept = {intercept:.5}, tau* = {tau_star:.5}, a2 (measured) = {a2:.5}");
}
