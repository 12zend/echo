//! Analytic thin-interface constants `a₁` and `a₂` from quadrature of the tanh profile.
//!
//! Profile: `φ₀(η) = −tanh(η / √2)`, `η` the interface coordinate in units of `W`.
//! With `I = ∫ φ₀'² dη`, `J = ∫ −φ₀' (1 − φ₀²)² dη`, `F = ∫₀^∞ (1 + φ₀) dη`, and
//! `K = ∫ φ₀' (1 − φ₀²)² (∫₀^η φ₀ ds) dη` (the double integral; the sign is the one that makes the
//! integrand positive), the constants are
//!
//! `a₁ = I / J = 5√2/8`,   `a₂ = (K + J F) / (2 I)`.
//!
//! The inner integral of `K` is evaluated by nested quadrature (no closed form), so the test does
//! not use the identity `∫₀^η φ₀ = −√2 ln cosh(η/√2)`.

use std::f64::consts::SQRT_2;

fn phi0(eta: f64) -> f64 {
    -(eta / SQRT_2).tanh()
}

fn dphi0(eta: f64) -> f64 {
    let t = (eta / SQRT_2).tanh();
    -(1.0 - t * t) / SQRT_2
}

/// Composite Simpson rule on `[a, b]` with `n` (even) intervals.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for i in 1..n {
        let x = a + i as f64 * h;
        s += if i % 2 == 1 { 4.0 * f(x) } else { 2.0 * f(x) };
    }
    s * h / 3.0
}

const L: f64 = 40.0;

#[test]
fn constants_i_j_f_k_give_a1_and_a2() {
    let i_const = simpson(|e| dphi0(e).powi(2), -L, L, 40_000);
    let j_const = simpson(
        |e| -dphi0(e) * (1.0 - phi0(e).powi(2)).powi(2),
        -L,
        L,
        40_000,
    );
    let f_const = simpson(|e| 1.0 + phi0(e), 0.0, L, 40_000);
    // K by nested quadrature: inner ∫₀^η φ₀ ds with 2000 intervals per evaluation.
    let k_const = simpson(
        |e| {
            let inner = simpson(phi0, 0.0, e, 2000);
            dphi0(e) * (1.0 - phi0(e).powi(2)).powi(2) * inner
        },
        -L,
        L,
        4_000,
    );
    let a1 = i_const / j_const;
    let a2 = (k_const + j_const * f_const) / (2.0 * i_const);
    let a1_exact = 5.0 * SQRT_2 / 8.0;
    println!("I = {i_const:.8} (2√2/3 = {:.8})", 2.0 * SQRT_2 / 3.0);
    println!("J = {j_const:.8} (16/15 = {:.8})", 16.0 / 15.0);
    println!("F = {f_const:.8} (√2 ln 2 = {:.8})", SQRT_2 * 2f64.ln());
    println!("K = {k_const:.8}");
    println!(
        "a1 = {a1:.8} (5√2/8 = {a1_exact:.8}),  a2 = {a2:.8} (√(π/8) = {:.8})",
        (std::f64::consts::PI / 8.0).sqrt()
    );
    assert!((a1 - a1_exact).abs() < 1e-3, "a1 = {a1}");
    assert!((a2 - 0.6267).abs() < 1e-3, "a2 = {a2} vs 0.6267");
}
