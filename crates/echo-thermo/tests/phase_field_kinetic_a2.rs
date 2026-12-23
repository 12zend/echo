//! Numerical determination of the thin-interface kinetic coefficient and `a₂` (long runs, `--release`).
//!
//! The sharp-interface temperature `θ = u − φ/2` is continuous across the interface to leading
//! order. The outer (liquid) solution of the steady planar front satisfies
//! `D θ' = −V (θ − θ_∞)` for `x` beyond the interface, with `x` measured into the liquid.
//! From a measured `θ₁` and its gradient `θ₁'` at `x₁ = 6W` (outside the interface), the far
//! field is `θ_∞ = θ₁ + D θ₁' / V`, and the extrapolated interface temperature is
//! `θ_i = θ_∞ + (θ₁ − θ_∞) exp(V x₁ / D)`. The solid-side value is recorded as a cross-check.
//!
//! Sharp-limit relation: `β_eff = −θ_i / V = a₁(τ/(λW) − a₂ W/D)`. The intercept in `τ` gives
//! `a₂ = −c D / (a₁ W)` with `c` the intercept of `β_eff` in `τ`.
//!
//! STATUS (not valid, kept for the record): the extrapolation gives negative `β_eff` and an
//! inconsistent `a₁`. In this periodic box the planar front is not steady: latent heat warms the
//! box, and in an unbounded liquid a steady planar front with latent heat needs the undercooling
//! fixed at the full latent heat (the Stefan balance), so there is no steady outer solution to
//! extrapolate. The printed numbers must not be used.

use echo_core::units::{Dimensionless, Length, Time};
use echo_thermo::phase_field::solidification::{A1, Diffusivity, PureMeltParams, PureMeltSim};

/// Returns `(θ_i extrapolated from the liquid, θ at the solid side, V)`.
fn planar_outer_state(
    w0: f64,
    dx: f64,
    tau: f64,
    d: f64,
    lambda: f64,
    u_inf: f64,
) -> (f64, f64, f64) {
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
    // Right-front position by linear interpolation of the zero crossing.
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
    // Warm up to a steady front, then measure the front speed over a window.
    let warm = (10.0 / dt) as usize;
    for _ in 0..warm {
        sim.step();
    }
    let (x0a, t0) = (edge(&sim), sim.time().value());
    let meas = (5.0 / dt) as usize;
    for _ in 0..meas {
        sim.step();
    }
    let x0 = edge(&sim);
    let v = (x0 - x0a) / (sim.time().value() - t0);
    // θ = u − φ/2 at a fixed snapshot; interface at the current zero crossing.
    let theta = |s: &PureMeltSim, i: usize| s.u()[i * ny] - 0.5 * s.phi()[i * ny];
    let idx = |x: f64| (x / dx).round() as usize;
    let xi = x0;
    let x1 = xi + 6.0 * w0;
    let i1 = idx(x1);
    let theta1 = theta(&sim, i1);
    let dtheta1 = (theta(&sim, i1 + 1) - theta(&sim, i1 - 1)) / (2.0 * dx);
    let kappa = v / d;
    let theta_inf = theta1 + dtheta1 / kappa;
    let theta_i = theta_inf + (theta1 - theta_inf) * (kappa * (x1 - xi)).exp();
    let theta_solid = theta(&sim, idx(xi - 6.0 * w0));
    (theta_i, theta_solid, v)
}

#[test]
#[ignore = "long measurement; run once with --release"]
fn kinetic_cancellation_a2_from_outer_extrapolation() {
    let u_inf = -0.1;
    let lambda = 1.0;
    let dx = 0.25;
    // (W, D) pairs and τ values; the intercept in τ at fixed (W, D) gives a₂.
    // Small D keeps the decay length D/V comparable to 6W (well-conditioned extrapolation)
    // and makes W/D large, which sharpens the a₂ term.
    for (w0, d, taus) in [(2.0, 2.0, [2.0, 4.0, 8.0]), (1.0, 2.0, [1.0, 2.0, 4.0])] {
        let mut pts = Vec::new();
        for tau in taus {
            let (theta_i, theta_s, v) = planar_outer_state(w0, dx, tau, d, lambda, u_inf);
            let beta_liq = -theta_i / v;
            let beta_sol = -theta_s / v;
            println!(
                "W = {w0}, D = {d}, tau = {tau}: V = {v:.6}, β_liq = {beta_liq:.5}, β_sol = {beta_sol:.5}, β_liq/a1τ/(λW) = {:.5}",
                beta_liq / (A1 * tau / (lambda * w0))
            );
            pts.push((tau, beta_liq));
        }
        let m = pts.len() as f64;
        let st: f64 = pts.iter().map(|p| p.0).sum();
        let sb: f64 = pts.iter().map(|p| p.1).sum();
        let stt: f64 = pts.iter().map(|p| p.0 * p.0).sum();
        let stb: f64 = pts.iter().map(|p| p.0 * p.1).sum();
        let slope = (m * stb - st * sb) / (m * stt - st * st);
        let intercept = (sb - slope * st) / m;
        let a1_fit = slope * lambda * w0;
        let a2_fit = -intercept * d / (A1 * w0);
        println!(
            "fit (W = {w0}, D = {d}): slope → a1 = {a1_fit:.4} (0.8839), intercept = {intercept:.5} → a2 = {a2_fit:.4} (KR 0.6267)"
        );
    }
}
