//! Convergence order check on the harmonic oscillator (L1 analytic + L3 convergence).
//!
//! The integrator (`x'' = -omega^2 x`, unit mass, spring constant `omega^2`) is written
//! in this test on purpose: T-0012 (the real oscillator process) is not on main yet.
//! Lead decision (wave 00 close): these inline integrators stay as a self-test of
//! `estimate_order` (Verlet -> 2, Euler -> 1). The real `echo-mech` oscillator is
//! checked in `oscillator_convergence.rs` (T-0012).
//!
//! Terms: PH-30-023, PH-30-014, PH-30-015

use echo_validate::estimate_order;

const OMEGA: f64 = 1.0;
const T_END: f64 = 10.0;
const STEPS: [f64; 4] = [0.1, 0.05, 0.025, 0.0125];

/// Störmer–Verlet (velocity form), second order and symplectic.
/// Terms: PH-30-023
fn integrate_verlet(h: f64) -> f64 {
    let w2 = OMEGA * OMEGA;
    let n = (T_END / h).round() as usize;
    let (mut x, mut v) = (1.0f64, 0.0f64);
    let mut a = -w2 * x;
    for _ in 0..n {
        x += h * v + 0.5 * h * h * a;
        let a_new = -w2 * x;
        v += 0.5 * h * (a + a_new);
        a = a_new;
    }
    x
}

/// Explicit (forward) Euler, first order and not symplectic.
fn integrate_euler(h: f64) -> f64 {
    let w2 = OMEGA * OMEGA;
    let n = (T_END / h).round() as usize;
    let (mut x, mut v) = (1.0f64, 0.0f64);
    for _ in 0..n {
        let a = -w2 * x;
        x += h * v;
        v += h * a;
    }
    x
}

fn errors(integrate: fn(f64) -> f64) -> Vec<f64> {
    let exact = (OMEGA * T_END).cos();
    STEPS
        .iter()
        .map(|&h| (integrate(h) - exact).abs())
        .collect()
}

#[test]
fn verlet_position_error_is_second_order() {
    let err = errors(integrate_verlet);
    let est = estimate_order(&STEPS, &err);
    assert!(
        est.within(2.0, 0.1),
        "Verlet order {} (r2 {}), local {:?}, errors {:?}",
        est.order,
        est.r_squared,
        est.local_orders,
        err
    );
    assert!(est.r_squared > 0.999);
}

#[test]
fn euler_position_error_is_first_order() {
    let err = errors(integrate_euler);
    let est = estimate_order(&STEPS, &err);
    assert!(
        est.within(1.0, 0.15),
        "Euler order {} (r2 {}), local {:?}, errors {:?}",
        est.order,
        est.r_squared,
        est.local_orders,
        err
    );
}
