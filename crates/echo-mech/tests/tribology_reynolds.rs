//! Tests for `echo_mech::tribology::reynolds` (1D steady Reynolds equation).
//!
//! The reference for a linear taper is semi-analytic and independent of the finite-volume
//! scheme. With `U_m` the mean wall speed, the flux `G = h³p′/(12η) − U_m h` is constant,
//! and `∫₀ᴸ p′ dx = 0` (zero pressure at both ends) gives
//! `G = −U_m ∫h⁻² dx / ∫h⁻³ dx`. Then `p(x) = 12η ∫₀ˣ (G + U_m h)/h³ ds` is integrated
//! with a fine trapezoid rule.
//!
//! Terms: PH-25-003

use echo_core::units::{Length, Velocity};
use echo_mech::tribology::reynolds::{DynamicViscosity, solve_reynolds_1d};

const L: f64 = 0.01; // 10 mm
const ETA: f64 = 0.05; // Pa s, test value only
const H_IN: f64 = 2.0e-5; // 20 µm at x = 0
const H_OUT: f64 = 1.0e-5; // 10 µm at x = L
const U1: f64 = 10.0; // m/s, upper wall
const U2: f64 = 0.0; // lower wall at rest

fn linear_film(x: f64) -> f64 {
    H_IN + (H_OUT - H_IN) * x / L
}

/// Semi-analytic pressure at the fine-grid nodes `x_k = k L / M`, `k = 0..=M`.
fn reference_pressure(film: impl Fn(f64) -> f64, u_mean: f64, m: usize) -> Vec<f64> {
    let dx = L / m as f64;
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
    p
}

fn solve(film: impl Fn(f64) -> f64, u1: f64, u2: f64, nodes: usize) -> (Vec<f64>, f64) {
    let r = solve_reynolds_1d(
        |x: Length| Length::new(film(x.value())),
        Length::new(L),
        DynamicViscosity::new(ETA),
        (Velocity::new(u1), Velocity::new(u2)),
        nodes,
    )
    .unwrap();
    (
        r.pressure.iter().map(|p| p.value()).collect(),
        r.load_per_width.value(),
    )
}

#[test]
fn parallel_film_has_no_pressure() {
    let (p, load) = solve(|_| 1.5e-5, U1, U2, 101);
    assert!(
        p.iter().all(|v| v.abs() < 1e-6),
        "max {}",
        p.iter().fold(0.0_f64, |a, b| a.max(b.abs()))
    );
    assert!(load.abs() < 1e-6);
}

#[test]
fn linear_taper_matches_semi_analytic_reference() {
    let u_mean = 0.5 * (U1 + U2);
    let reference = reference_pressure(linear_film, u_mean, 4800);
    // Pressure is positive (converging wedge with U1 > 0) and vanishes at both ends.
    let (p, _) = solve(linear_film, U1, U2, 193);
    assert!(p[0].abs() < 1e-9 && p[192].abs() < 1e-9);
    assert!(p.iter().skip(1).take(191).all(|v| *v > 0.0));
    // Compare at matching nodes: node k of the 193-node grid is node 25·k of the reference.
    let mut max_rel = 0.0_f64;
    let peak = reference.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    for (k, pk) in p.iter().enumerate() {
        let r = reference[25 * k];
        max_rel = max_rel.max((pk - r).abs() / peak);
    }
    assert!(max_rel < 2e-3, "max error relative to the peak: {max_rel}");
}

#[test]
fn convergence_is_second_order() {
    let u_mean = 0.5 * (U1 + U2);
    let reference = reference_pressure(linear_film, u_mean, 4800);
    let peak = reference.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    let err = |nodes: usize| {
        let (p, _) = solve(linear_film, U1, U2, nodes);
        let step = 4800 / (nodes - 1);
        p.iter()
            .enumerate()
            .map(|(k, pk)| (pk - reference[step * k]).abs())
            .fold(0.0_f64, f64::max)
            / peak
    };
    let e1 = err(49);
    let e2 = err(97);
    let e3 = err(193);
    let order_a = (e1 / e2).log2();
    let order_b = (e2 / e3).log2();
    assert!(order_a > 1.8 && order_a < 2.2, "order {order_a}");
    assert!(order_b > 1.8 && order_b < 2.2, "order {order_b}");
}

#[test]
fn load_matches_integral_of_reference_pressure() {
    let u_mean = 0.5 * (U1 + U2);
    let reference = reference_pressure(linear_film, u_mean, 4800);
    let dx = L / 4800.0;
    let load_ref: f64 = (0..4800)
        .map(|k| 0.5 * (reference[k] + reference[k + 1]) * dx)
        .sum();
    let (_, load) = solve(linear_film, U1, U2, 385);
    assert!(
        (load - load_ref).abs() / load_ref < 1e-3,
        "load {load} vs reference {load_ref}"
    );
}

#[test]
fn mirror_and_reversal_symmetry() {
    // If p(x) solves (h(x), U), then p(L − x) solves (h(L − x), −U).
    let (p, _) = solve(linear_film, U1, U2, 129);
    let mirrored_film = |x: f64| linear_film(L - x);
    let (q, _) = solve(mirrored_film, -U1, -U2, 129);
    let peak = p.iter().fold(0.0_f64, |a, b| a.max(b.abs()));
    let n = p.len();
    for k in 0..n {
        assert!((q[k] - p[n - 1 - k]).abs() / peak < 1e-9, "node {k}");
    }
}

#[test]
fn diverging_film_gives_negative_pressure_and_load() {
    // Film thickness increases with x while the surface moves in +x: a diverging gap
    // sucks the fluid, so the pressure is negative.
    let diverging = |x: f64| H_OUT + (H_IN - H_OUT) * x / L;
    let (_, load) = solve(diverging, U1, U2, 129);
    assert!(load < 0.0, "load {load}");
    // Reversing the motion of the converging film also changes the sign of the load.
    let (_, load_rev) = solve(linear_film, -U1, -U2, 129);
    assert!(load_rev < 0.0);
}
