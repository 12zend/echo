//! Two-dimensional pure-melt phase-field tests.
//!
//! Analytic references:
//! - the tanh profile of a stationary front, `φ = tanh(z / (√2 W))`,
//! - the solvability relation of the thin-interface limit, `u_i = −d₀κ − β V_n`,
//!   with `d₀ = a₁W/λ`, `β = a₁τ/(λW)`, and `a₁ = (∫φ′²dz)/(∫(1−φ²)²dφ) = 5√2/8`,
//!   where both integrals are evaluated here by quadrature.
//!
//! The kinetic relation is tested locally: the interface temperature (averaged over the
//! interface cells) against the front speed. Using the far-field `u_∞` instead would be
//! wrong, because latent heat warms the periodic box (the mean `u` shifts by `Δf`, the
//! solid fraction change, which is the same order as `u_∞` in these small boxes).
//!
//! Tests that need many steps are `#[ignore]` and are run once in release mode.

use echo_core::units::{Dimensionless, Length, Time};
use echo_thermo::phase_field::solidification::{
    A1, Diffusivity, PureMeltError, PureMeltParams, PureMeltSim, thin_interface_coefficients,
};

fn params(dx: f64, w0: f64, tau: f64, d: f64, lambda: f64, eps: f64) -> PureMeltParams {
    PureMeltParams {
        dx: Length::new(dx),
        dt: Time::new(0.0),
        w0: Length::new(w0),
        tau: Time::new(tau),
        diffusivity: Diffusivity::new(d),
        lambda: Dimensionless::new(lambda),
        anisotropy: Dimensionless::new(eps),
    }
}

/// Same parameters with the time step set to `fraction` of the stable bound.
fn with_stable_dt(p: PureMeltParams, fraction: f64) -> PureMeltParams {
    let dt = fraction * PureMeltSim::stable_time_step(&p);
    PureMeltParams {
        dt: Time::new(dt),
        ..p
    }
}

#[test]
fn solvability_constant_a1_matches_quadrature() {
    // Simpson rule on φ ∈ [−1, 1] for the two integrals of the tanh profile (W = 1):
    //   ∫(1−φ²)² dφ = 16/15, and ∫φ′² dz = ∫(1−φ²)/√2 dφ = 2√2/3.
    let n = 20_000;
    let h = 2.0 / n as f64;
    let (mut int_sq, mut int_dphi2) = (0.0, 0.0);
    for i in 0..=n {
        let phi = -1.0 + i as f64 * h;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        int_sq += w * (1.0 - phi * phi).powi(2);
        int_dphi2 += w * (1.0 - phi * phi) / 2.0_f64.sqrt();
    }
    int_sq *= h / 3.0;
    int_dphi2 *= h / 3.0;
    assert!((int_sq - 16.0 / 15.0).abs() < 1e-9, "∫(1−φ²)² = {int_sq}");
    assert!((int_dphi2 - 2.0 * 2.0_f64.sqrt() / 3.0).abs() < 1e-9);
    let a1 = int_dphi2 / int_sq;
    assert!((a1 - A1).abs() < 1e-9, "a1 = {a1} vs 5√2/8 = {A1}");
}

/// Mean of `u` over cells within `band` of the interface (`|φ| < band`).
fn interface_temperature(phi: &[f64], u: &[f64], band: f64) -> f64 {
    let (mut s, mut n) = (0.0, 0usize);
    for (&f, &t) in phi.iter().zip(u) {
        if f.abs() < band {
            s += t;
            n += 1;
        }
    }
    s / n as f64
}

/// Two solid bands in a periodic box. The right front moves at `V` and the interface
/// temperature must satisfy the kinetic relation `u_i = −βV`.
#[test]
fn planar_front_obeys_kinetic_relation_locally() {
    let (nx, ny) = (120_usize, 3_usize);
    let dx = 1.0;
    let (w0, tau, lambda, d) = (4.0, 8.0, 1.0, 20.0);
    let u_inf = -0.1;
    let (_, beta) =
        thin_interface_coefficients(Length::new(w0), Time::new(tau), Dimensionless::new(lambda));
    let p = with_stable_dt(params(dx, w0, tau, d, lambda, 0.0), 0.25);
    let (x_left, x_right) = (30.0, 90.0);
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
    // Right-edge position by linear interpolation of the zero crossing.
    let right_edge = |s: &PureMeltSim| -> f64 {
        let mut x_cross = f64::NAN;
        for i in 60..nx - 1 {
            let a = s.phi()[i * ny];
            let b = s.phi()[(i + 1) * ny];
            if a >= 0.0 && b < 0.0 {
                x_cross = (i as f64 + a / (a - b)) * dx;
            }
        }
        x_cross
    };
    let warm = (10.0 / dt) as usize;
    for _ in 0..warm {
        sim.step();
    }
    let (x0, t0) = (right_edge(&sim), sim.time().value());
    let meas = (10.0 / dt) as usize;
    let mut ui_sum = 0.0;
    let mut ui_count = 0usize;
    for _ in 0..meas {
        sim.step();
        ui_sum += interface_temperature(sim.phi(), sim.u(), 0.1);
        ui_count += 1;
    }
    let v = (right_edge(&sim) - x0) / (sim.time().value() - t0);
    let ui = ui_sum / ui_count as f64;
    let predicted_ui = -beta.value() * v;
    let rel = (ui - predicted_ui).abs() / ui.abs();
    // Finite-D and lattice corrections were about 6 % at D = 20, W = 4 (measured).
    assert!(
        rel < 0.10,
        "u_i = {ui} vs −βV = {predicted_ui} (V = {v}, rel {rel})"
    );
}

/// Solid disk: the curvature and kinetic terms of the solvability relation together,
/// `u_i = −d₀ κ − β V_n` with `κ = 1/R` and `V_n = dR/dt`. Long run, release only.
#[test]
#[ignore = "long run; run once with --release"]
fn circle_obeys_gibbs_thomson_with_kinetics_locally() {
    let n = 64_usize;
    let dx = 1.0;
    let (w0, tau, lambda, d) = (2.0, 6.0, 3.0, 20.0);
    let p = with_stable_dt(params(dx, w0, tau, d, lambda, 0.0), 0.25);
    let (d0, beta) =
        thin_interface_coefficients(Length::new(w0), Time::new(tau), Dimensionless::new(lambda));
    let r0 = 14.0;
    let c = n as f64 / 2.0;
    let mut phi = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let r = ((i as f64 - c).powi(2) + (j as f64 - c).powi(2)).sqrt();
            phi[i * n + j] = ((r0 - r) / (2.0_f64.sqrt() * w0)).tanh();
        }
    }
    let mut sim = PureMeltSim::new(n, n, p, phi, vec![0.0; n * n]).unwrap();
    let dt = sim.time_step().value();
    let radius = |s: &PureMeltSim| (s.solid_area() / std::f64::consts::PI).sqrt();
    let mut prev = (sim.time().value(), radius(&sim));
    let mut worst = 0.0_f64;
    let t_end = 12.0;
    let sample = (1.0 / dt) as usize;
    let mut k = 0usize;
    while sim.time().value() < t_end {
        sim.step();
        k += 1;
        if k % sample == 0 {
            let r = radius(&sim);
            let t = sim.time().value();
            let v = (r - prev.1) / (t - prev.0);
            let r_mid = 0.5 * (r + prev.1);
            let ui = interface_temperature(sim.phi(), sim.u(), 0.1);
            let predicted = -d0.value() / r_mid - beta.value() * v;
            // Relative to the Gibbs–Thomson term, which is the largest.
            let err = (ui - predicted).abs() / (d0.value() / r_mid);
            worst = worst.max(err);
            prev = (t, r);
        }
    }
    assert!(
        worst < 0.25,
        "worst relative deviation from u_i = −d₀κ − βV: {worst}"
    );
}

/// Four-fold anisotropy is invariant under a 90° rotation of the grid: after one step from
/// a rotated state, the result is the rotated result, to round-off.
#[test]
fn four_fold_anisotropy_is_invariant_under_quarter_turn() {
    let n = 32_usize;
    let p = with_stable_dt(params(1.0, 3.0, 2.0, 1.0, 2.0, 0.05), 0.2);
    let mut phi = vec![0.0; n * n];
    let mut u = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            let (x, y) = (i as f64, j as f64);
            phi[i * n + j] = 0.8 * (0.3 * x + 0.1 * y * y / n as f64).sin() * (0.2 * y).cos();
            u[i * n + j] = 0.1 * (0.25 * x * y / n as f64).cos();
        }
    }
    // Quarter turn: (i, j) → (j, n − 1 − i).
    let rot = |f: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                out[j * n + (n - 1 - i)] = f[i * n + j];
            }
        }
        out
    };
    let mut a = PureMeltSim::new(n, n, p, phi.clone(), u.clone()).unwrap();
    let mut b = PureMeltSim::new(n, n, p, rot(&phi), rot(&u)).unwrap();
    a.step();
    b.step();
    let err_phi = rot(a.phi())
        .iter()
        .zip(b.phi())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    let err_u = rot(a.u())
        .iter()
        .zip(b.u())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    assert!(err_phi < 1e-12, "90° symmetry (φ) broken: {err_phi}");
    assert!(err_u < 1e-12, "90° symmetry (u) broken: {err_u}");
}

/// With `ε = 0` the operator is isotropic: it commutes with the transpose `(i, j) → (j, i)`.
#[test]
fn zero_anisotropy_commutes_with_transpose() {
    let n = 24_usize;
    let p = with_stable_dt(params(1.0, 3.0, 2.0, 1.0, 2.0, 0.0), 0.2);
    let mut phi = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            phi[i * n + j] = 0.5 * ((0.4 * i as f64).sin() + (0.7 * j as f64).cos());
        }
    }
    let transpose = |f: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                out[j * n + i] = f[i * n + j];
            }
        }
        out
    };
    let u = vec![0.0; n * n];
    let mut a = PureMeltSim::new(n, n, p, phi.clone(), u.clone()).unwrap();
    let mut b = PureMeltSim::new(n, n, p, transpose(&phi), u).unwrap();
    a.step();
    b.step();
    let err = transpose(a.phi())
        .iter()
        .zip(b.phi())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0_f64, f64::max);
    assert!(err < 1e-12, "isotropy broken: {err}");
}

#[test]
fn unstable_time_step_is_rejected() {
    let p = params(1.0, 3.0, 2.0, 1.0, 2.0, 0.0);
    let too_big = PureMeltParams {
        dt: Time::new(10.0 * PureMeltSim::stable_time_step(&p)),
        ..p
    };
    let err = PureMeltSim::new(8, 8, too_big, vec![0.0; 64], vec![0.0; 64]).unwrap_err();
    assert_eq!(err, PureMeltError::UnstableTimeStep);
}
