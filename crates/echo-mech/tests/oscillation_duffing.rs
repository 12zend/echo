//! Tests for the Duffing oscillator:
//!
//! - For small amplitude the numerical frequency from velocity Verlet agrees
//!   with the Lindstedt-Poincare result `omega0 + 3 beta A^2 / (8 omega0)`.
//! - For hardening `beta > 0` the period agrees with the exact Jacobi elliptic
//!   solution period `T = 4 K(k) / sqrt(omega0^2 + beta A^2)`,
//!   `k^2 = beta A^2 / (2 (omega0^2 + beta A^2))`, with `K` from independent
//!   Gauss-Legendre quadrature.
//! - Hardening shortens the period, softening lengthens it relative to `T0`.
//! - Mechanical energy is conserved under velocity Verlet.
//!
//! Terms: PH-03-048

use std::f64::consts::{FRAC_PI_4, PI};

use echo_core::units::{Length, Mass, Time, Velocity};
use echo_mech::oscillation::duffing::{CubicSpringConstant, DuffingOscillator};
use echo_mech::oscillator::SpringConstant;

fn gauss_legendre(n: usize) -> Vec<(f64, f64)> {
    let mut nodes = Vec::with_capacity(n);
    for i in 1..=n {
        let mut x = (PI * (i as f64 - 0.25) / (n as f64 + 0.5)).cos();
        let mut derivative = 0.0;
        for _ in 0..100 {
            let (mut p_prev, mut p) = (1.0_f64, x);
            for degree in 2..=n {
                let next = ((2 * degree - 1) as f64 * x * p - (degree - 1) as f64 * p_prev)
                    / degree as f64;
                p_prev = p;
                p = next;
            }
            derivative = n as f64 * (x * p - p_prev) / (x * x - 1.0);
            let delta = -p / derivative;
            x += delta;
            if delta.abs() < 1e-16 {
                break;
            }
        }
        nodes.push((x, 2.0 / ((1.0 - x * x) * derivative * derivative)));
    }
    nodes
}

fn elliptic_k(k: f64) -> f64 {
    let mut sum = 0.0;
    for (x, weight) in gauss_legendre(64) {
        let phi = FRAC_PI_4 * (x + 1.0);
        sum += weight * FRAC_PI_4 / (1.0 - k * k * phi.sin().powi(2)).sqrt();
    }
    sum
}

fn numerical_period(osc: &DuffingOscillator, amplitude: f64, dt: f64) -> f64 {
    let h = Time::new(dt);
    let mut x = Length::new(amplitude);
    let mut v = Velocity::new(0.0);
    let mut t = 0.0;
    let mut first_down: Option<f64> = None;
    for _ in 0..4_000_000usize {
        let (x1, v1) = osc.verlet_step(x, v, h);
        if x.value() > 0.0 && x1.value() <= 0.0 {
            let frac = x.value() / (x.value() - x1.value());
            let crossing = t + frac * dt;
            if let Some(first) = first_down {
                return crossing - first;
            }
            first_down = Some(crossing);
        }
        x = x1;
        v = v1;
        t += dt;
    }
    panic!("Duffing oscillator did not complete a period");
}

fn duffing(cubic: f64) -> DuffingOscillator {
    DuffingOscillator::new(
        Mass::new(1.0),
        SpringConstant::new(1.0),
        CubicSpringConstant::new(cubic),
    )
    .unwrap()
}

#[test]
fn small_amplitude_frequency_matches_lindstedt_poincare() {
    let osc = duffing(4.0);
    let amplitude = (0.004_f64 / 4.0).sqrt();
    let expected = osc
        .frequency_perturbation(Length::new(amplitude))
        .unwrap()
        .value();
    assert!((expected - (1.0 + 0.0015)).abs() < 1e-12);
    let dt = std::f64::consts::TAU / 1024.0;
    let period = numerical_period(&osc, amplitude, dt);
    let measured = std::f64::consts::TAU / period;
    let rel = (measured - expected).abs() / expected;
    assert!(
        rel < 1e-4,
        "measured frequency {measured} vs {expected}, rel {rel}"
    );
}

#[test]
fn hardening_period_matches_exact_elliptic_solution() {
    let beta = 4.0_f64;
    let osc = duffing(beta);
    let omega0 = osc.omega0().value();
    let dt = std::f64::consts::TAU / 2048.0;
    for amplitude in [0.15_f64, 0.3, 0.45] {
        let beta_a2 = beta * amplitude * amplitude;
        let big_omega = (omega0 * omega0 + beta_a2).sqrt();
        let modulus_sq = beta_a2 / (2.0 * big_omega * big_omega);
        let exact_period = 4.0 * elliptic_k(modulus_sq.sqrt()) / big_omega;
        let numerical = numerical_period(&osc, amplitude, dt);
        let rel = (numerical - exact_period).abs() / exact_period;
        assert!(
            rel < 1e-5,
            "A {amplitude}: period {numerical} vs exact {exact_period}, rel {rel}"
        );
        assert!(exact_period < std::f64::consts::TAU);
    }
}

#[test]
fn softening_lengthens_period_and_hardening_shortens_it() {
    let amplitude = 0.2_f64;
    let dt = std::f64::consts::TAU / 2048.0;
    let t0 = std::f64::consts::TAU;
    let hardening = numerical_period(&duffing(6.0), amplitude, dt);
    let softening = numerical_period(&duffing(-3.0), amplitude, dt);
    assert!(hardening < t0 - 1e-3, "hardening period {hardening}");
    assert!(softening > t0 + 1e-3, "softening period {softening}");
}

#[test]
fn energy_is_conserved_over_many_periods() {
    let osc = duffing(4.0);
    let amplitude = 0.3_f64;
    let dt = std::f64::consts::TAU / 2048.0;
    let period = numerical_period(&osc, amplitude, dt);
    let mut x = Length::new(amplitude);
    let mut v = Velocity::new(0.0);
    let initial = osc.energy(x, v).value();
    let steps = (10.0 * period / dt).round() as usize;
    let mut max_relative = 0.0_f64;
    for _ in 0..steps {
        (x, v) = osc.verlet_step(x, v, Time::new(dt));
        let relative = (osc.energy(x, v).value() - initial).abs() / initial;
        max_relative = max_relative.max(relative);
    }
    assert!(
        max_relative < 1e-5,
        "max energy relative drift {max_relative}"
    );
    let acceleration = osc.acceleration(Length::new(amplitude));
    assert!((acceleration.value() - (-(amplitude + 4.0 * amplitude.powi(3)))).abs() < 1e-12);
}

#[test]
fn invalid_duffing_parameters_are_rejected() {
    assert!(
        DuffingOscillator::new(
            Mass::new(0.0),
            SpringConstant::new(1.0),
            CubicSpringConstant::new(1.0)
        )
        .is_err()
    );
    assert!(
        DuffingOscillator::new(
            Mass::new(1.0),
            SpringConstant::new(0.0),
            CubicSpringConstant::new(1.0)
        )
        .is_err()
    );
    let softening = duffing(-100.0);
    assert!(
        softening
            .harmonic_balance_frequency(Length::new(1.0))
            .is_err()
    );
}
