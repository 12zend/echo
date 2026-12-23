//! Cavitation (Swift–Stieber complementarity), the optimum of a tilted pad, and flux
//! conservation for the 1D Reynolds solver (card PH-25-003).
//!
//! References:
//! - the semi-analytic pressure of the linear taper (see `tribology_reynolds.rs`), with the
//!   load `W(H)` integrated from it, independently of the finite-volume scheme;
//! - the optimum of an infinitely wide linear (inclined) pad at fixed outlet film: the maximum
//!   over `H = h_in/h_out` of the closed-form load, near `H = 2.19` (computed in the test);
//! - the constant volume flux `G = h³p′/(12η) − U_m h`.
//!
//! Terms: PH-25-003

use echo_core::units::{Length, Velocity};
use echo_mech::tribology::reynolds::{Cavitation, DynamicViscosity, solve_reynolds_1d_model};

const L: f64 = 0.01;
const ETA: f64 = 0.05;

/// Semi-analytic load per unit width of the linear taper `h(x) = h_out + (h_in − h_out)(1 − x/L)`
/// with the mean wall speed `u_mean`, from `G = −U_m ∫h⁻²/∫h⁻³` and
/// `p(x) = 12η ∫₀ˣ (G + U_m h)/h³ ds`, with trapezoid quadrature on `m` panels.
fn reference_load(h_in: f64, h_out: f64, u_mean: f64, m: usize) -> f64 {
    let dx = L / m as f64;
    let film = |x: f64| h_out + (h_in - h_out) * (1.0 - x / L);
    let h: Vec<f64> = (0..=m).map(|k| film(k as f64 * dx)).collect();
    let trap =
        |f: &dyn Fn(usize) -> f64| -> f64 { (0..m).map(|k| 0.5 * (f(k) + f(k + 1)) * dx).sum() };
    let i2 = trap(&|k| h[k].powi(-2));
    let i3 = trap(&|k| h[k].powi(-3));
    let g = -u_mean * i2 / i3;
    let mut p = vec![0.0; m + 1];
    for k in 0..m {
        let f0 = 12.0 * ETA * (g + u_mean * h[k]) / h[k].powi(3);
        let f1 = 12.0 * ETA * (g + u_mean * h[k + 1]) / h[k + 1].powi(3);
        p[k + 1] = p[k] + 0.5 * (f0 + f1) * dx;
    }
    (0..m).map(|k| 0.5 * (p[k] + p[k + 1]) * dx).sum()
}

fn fd_solve(h_in: f64, h_out: f64, u1: f64, nodes: usize, cav: Cavitation) -> (Vec<f64>, f64) {
    let film = move |x: Length| Length::new(h_out + (h_in - h_out) * (1.0 - x.value() / L));
    let r = solve_reynolds_1d_model(
        film,
        Length::new(L),
        DynamicViscosity::new(ETA),
        (Velocity::new(u1), Velocity::new(0.0)),
        nodes,
        cav,
    )
    .unwrap();
    (
        r.pressure.iter().map(|p| p.value()).collect(),
        r.load_per_width.value(),
    )
}

#[test]
fn swift_stieber_equals_full_solution_when_no_cavitation_occurs() {
    // Converging wedge with U1 > 0: the full-film pressure is positive, so the complementarity
    // solution must coincide with it.
    let (p_full, _) = fd_solve(2.0e-5, 1.0e-5, 10.0, 97, Cavitation::Full);
    let (p_ss, _) = fd_solve(2.0e-5, 1.0e-5, 10.0, 97, Cavitation::SwiftStieber);
    let peak = p_full.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    for (a, b) in p_full.iter().zip(&p_ss) {
        assert!((a - b).abs() / peak < 1e-6, "{a} vs {b}");
    }
}

#[test]
fn swift_stieber_removes_negative_pressure_of_a_diverging_film() {
    // Diverging gap with U1 > 0: the full-film pressure is negative. Cavitation sets it to zero
    // (the film is fully cavitated), so p ≥ 0 and the load is zero.
    let (p_full, load_full) = fd_solve(1.0e-5, 2.0e-5, 10.0, 97, Cavitation::Full);
    assert!(p_full.iter().skip(1).take(95).all(|v| *v < 0.0));
    assert!(load_full < 0.0);
    let (p_ss, load_ss) = fd_solve(1.0e-5, 2.0e-5, 10.0, 97, Cavitation::SwiftStieber);
    assert!(p_ss.iter().all(|v| *v >= 0.0));
    assert!(load_ss.abs() < 1e-6, "cavitated load {load_ss}");
    assert!(load_ss >= load_full);
}

/// Closed form of the infinitely wide linear (inclined) pad with the moving wall speed `U`,
/// outlet film `h2` and inlet film `H h2`: `W = 6ηUL²/h2² · [ln H − 2(H−1)/(H+1)]/(H−1)²`.
/// Standard textbook result (Hamrock, Fundamentals of Fluid Film Lubrication; the exact page is
/// unverified here). Used as the independent analytic reference for the finite-volume load.
fn closed_form_linear_pad_load(h2: f64, big_h: f64, speed: f64) -> f64 {
    6.0 * ETA * speed * L * L / (h2 * h2) * ((big_h.ln()) - 2.0 * (big_h - 1.0) / (big_h + 1.0))
        / ((big_h - 1.0) * (big_h - 1.0))
}

#[test]
fn finite_volume_load_matches_closed_form_linear_pad() {
    let h2 = 1.0e-5;
    let u1 = 10.0;
    for &big_h in &[1.5, 2.0, 3.0] {
        let (_, load_fd) = fd_solve(big_h * h2, h2, u1, 385, Cavitation::Full);
        let load_closed = closed_form_linear_pad_load(h2, big_h, u1);
        assert!(
            (load_fd - load_closed).abs() / load_closed < 2e-3,
            "H = {big_h}: fd {load_fd} closed form {load_closed}"
        );
    }
}

#[test]
fn finite_volume_load_tracks_reference_load_across_ratios() {
    // The finite-volume load agrees with the reference load (both positive) at small film ratios.
    let u_mean = 5.0;
    for &hr in &[1.1, 11.0 / 9.0, 1.4] {
        let h_out = 1.0e-5;
        let (_, load_fd) = fd_solve(hr * h_out, h_out, 2.0 * u_mean, 385, Cavitation::Full);
        let load_ref = reference_load(hr * h_out, h_out, u_mean, 4800);
        assert!(
            (load_fd - load_ref).abs() / load_ref < 2e-3,
            "H = {hr}: fd {load_fd} reference {load_ref}"
        );
    }
}

#[test]
fn volume_flux_is_constant_across_the_film() {
    // G = h³ p′/(12η) − U_m h is the same at every face (the discrete flux of the scheme).
    let h_in = 2.0e-5;
    let h_out = 1.0e-5;
    let u1 = 10.0;
    let nodes = 201;
    let (p, _) = fd_solve(h_in, h_out, u1, nodes, Cavitation::Full);
    let dx = L / (nodes - 1) as f64;
    let u_mean = 0.5 * u1;
    let film = |x: f64| h_out + (h_in - h_out) * (1.0 - x / L);
    let fluxes: Vec<f64> = (0..nodes - 1)
        .map(|i| {
            let xf = (i as f64 + 0.5) * dx;
            let h = film(xf);
            let dpdx = (p[i + 1] - p[i]) / dx;
            h.powi(3) * dpdx / (12.0 * ETA) - u_mean * h
        })
        .collect();
    let mean = fluxes.iter().sum::<f64>() / fluxes.len() as f64;
    let spread = fluxes.iter().fold(0.0_f64, |a, f| a.max((f - mean).abs()));
    // The scheme balances exactly this face flux, so it is constant to rounding.
    assert!(
        spread / (u_mean * h_out) < 1e-10,
        "relative spread {}",
        spread / (u_mean * h_out)
    );
}

/// At a fixed outlet film and speed the load is not monotonic in the inlet film: a flat pad and a
/// very steep one both carry nothing. The maximum follows from `d/dH` of the closed form.
#[test]
fn inclined_pad_has_an_optimum_film_ratio() {
    let (h2, u1) = (1.0e-5, 10.0);
    let golden = |f: &dyn Fn(f64) -> f64| {
        let (mut lo, mut hi) = (1.2_f64, 5.0_f64);
        let g = 0.5 * (5.0_f64.sqrt() - 1.0);
        for _ in 0..40 {
            let (a, b) = (hi - g * (hi - lo), lo + g * (hi - lo));
            if f(a) < f(b) {
                lo = a;
            } else {
                hi = b;
            }
        }
        0.5 * (lo + hi)
    };
    let analytic = golden(&|h| closed_form_linear_pad_load(h2, h, u1));
    let numeric = golden(&|h| fd_solve(h * h2, h2, u1, 385, Cavitation::Full).1);
    println!("optimum film ratio: closed form {analytic:.5}, finite volume {numeric:.5}");
    assert!((analytic - 2.1887).abs() < 1e-3, "closed form {analytic}");
    assert!((numeric - analytic).abs() < 2e-3, "finite volume {numeric}");
}
