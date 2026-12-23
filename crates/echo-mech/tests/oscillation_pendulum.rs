//! Tests for the finite-amplitude pendulum:
//!
//! - `complete_elliptic_k` is compared with independent Gauss-Legendre
//!   quadrature of its defining integral for `k` up to `sin(85 deg)`.
//! - The numerical period from velocity Verlet is compared with the period
//!   integral evaluated by that quadrature for amplitudes 10° to 170°.
//! - The small-amplitude expansion matches `1 + theta0^2 / 16`.
//! - Energy is conserved over ten large-amplitude periods, and the period error
//!   converges at second order as the time step is halved.
//!
//! Terms: PH-03-015, PH-03-048

use std::f64::consts::{FRAC_PI_4, PI, TAU};

use echo_core::units::{Acceleration, Dimensionless, Length, Mass, Time};
use echo_mech::oscillation::pendulum::{Pendulum, complete_elliptic_k};

/// Gauss-Legendre nodes and weights on `[-1, 1]` from the Legendre recurrence.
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
        let weight = 2.0 / ((1.0 - x * x) * derivative * derivative);
        nodes.push((x, weight));
    }
    nodes
}

/// Independent reference for `K(k)` by 64-point Gauss-Legendre quadrature.
fn elliptic_k_quadrature(k: f64) -> f64 {
    let nodes = gauss_legendre(64);
    let mut sum = 0.0;
    for (x, weight) in nodes {
        let phi = FRAC_PI_4 * (x + 1.0);
        let integrand = 1.0 / (1.0 - k * k * phi.sin().powi(2)).sqrt();
        sum += weight * FRAC_PI_4 * integrand;
    }
    sum
}

/// Reference period `4 sqrt(L/g) K(k)` using quadrature, independent of AGM.
fn reference_period(length: f64, gravity: f64, theta0: f64) -> f64 {
    let k = (0.5 * theta0.abs()).sin();
    4.0 * (length / gravity).sqrt() * elliptic_k_quadrature(k)
}

/// Measures the pendulum period by linear interpolation of downward zero
/// crossings over one full period.
fn numerical_period(pendulum: &Pendulum, theta0: f64, dt: f64) -> f64 {
    let h = Time::new(dt);
    let mut theta = Dimensionless::new(theta0);
    let mut omega = echo_mech::oscillation::AngularVelocity::new(0.0);
    let mut t = 0.0;
    let mut first_down: Option<f64> = None;
    // Enough for the largest amplitude (period ~2.44 T0) at a very fine step.
    let max_steps = 4_000_000usize;
    for _ in 0..max_steps {
        let (theta1, omega1) = pendulum.verlet_step(theta, omega, h);
        if theta.value() > 0.0 && theta1.value() <= 0.0 {
            let frac = theta.value() / (theta.value() - theta1.value());
            let crossing = t + frac * dt;
            if let Some(first) = first_down {
                return crossing - first;
            }
            first_down = Some(crossing);
        }
        theta = theta1;
        omega = omega1;
        t += dt;
    }
    panic!("pendulum did not complete two downward zero crossings");
}

#[test]
fn elliptic_k_matches_independent_quadrature() {
    for k in [
        0.0,
        0.1,
        0.5,
        0.9,
        0.99,
        0.996,
        (85.0_f64 * PI / 180.0).sin(),
    ] {
        let value = complete_elliptic_k(Dimensionless::new(k)).unwrap().value();
        let reference = elliptic_k_quadrature(k);
        let rel = (value - reference).abs() / reference;
        assert!(rel < 1e-12, "k = {k}: {value} vs {reference}, rel {rel}");
    }
    assert!(complete_elliptic_k(Dimensionless::new(1.0)).is_err());
    assert!(complete_elliptic_k(Dimensionless::new(1.2)).is_err());
}

#[test]
fn period_matches_complete_elliptic_integral_from_10_to_170_degrees() {
    let length = Length::new(1.7);
    let gravity = Acceleration::new(9.80665); // standard gravity, unit-conversion convention
    let pendulum = Pendulum::new(length, gravity).unwrap();
    let t0 = TAU * (length.value() / gravity.value()).sqrt();
    let dt = t0 / 4096.0;

    for degrees in [10.0, 30.0, 60.0, 90.0, 120.0, 150.0, 170.0] {
        let theta0 = degrees * PI / 180.0;
        let reference = reference_period(length.value(), gravity.value(), theta0);
        let from_api = pendulum
            .exact_period(Dimensionless::new(theta0))
            .unwrap()
            .value();
        let rel_api = (from_api - reference).abs() / reference;
        assert!(
            rel_api < 1e-12,
            "{degrees} deg: exact_period {from_api} vs quadrature {reference}"
        );
        let numeric = numerical_period(&pendulum, theta0, dt);
        let rel_numeric = (numeric - reference).abs() / reference;
        // Velocity Verlet at 4096 steps per small-amplitude period has a
        // frequency error of order (2 pi / 4096)^2 / 24 ~ 4e-7.
        assert!(
            rel_numeric < 2e-6,
            "{degrees} deg: numeric {numeric} vs quadrature {reference}, rel {rel_numeric}"
        );
    }
}

#[test]
fn small_amplitude_limit_matches_first_period_correction() {
    let pendulum = Pendulum::new(Length::new(1.0), Acceleration::new(9.80665)).unwrap();
    let t0 = pendulum.small_amplitude_period().value();
    let theta0 = 0.01_f64;
    let period = pendulum
        .exact_period(Dimensionless::new(theta0))
        .unwrap()
        .value();
    // T / T0 = 1 + theta0^2 / 16 + 11 theta0^4 / 3072 + ...
    let expected = 1.0 + theta0 * theta0 / 16.0;
    let measured = period / t0;
    assert!(
        (measured - expected).abs() < 1e-10,
        "T/T0 = {measured} vs {expected}"
    );
    let zero = pendulum
        .exact_period(Dimensionless::new(0.0))
        .unwrap()
        .value();
    assert!((zero - t0).abs() < 1e-14 * t0);
}

#[test]
fn energy_is_conserved_and_period_converges_at_second_order() {
    let pendulum = Pendulum::new(Length::new(2.0), Acceleration::new(9.80665)).unwrap();
    let mass = Mass::new(0.75);
    let theta0 = 120.0_f64 * PI / 180.0;
    let t0 = pendulum.small_amplitude_period().value();

    // Energy over ten periods at 120 degrees.
    let dt = t0 / 4096.0;
    let mut theta = Dimensionless::new(theta0);
    let mut omega = echo_mech::oscillation::AngularVelocity::new(0.0);
    let initial_energy = pendulum.energy(theta, omega, mass).value();
    let periods = 10.0_f64;
    let reference = reference_period(pendulum.length.value(), pendulum.gravity.value(), theta0);
    let steps = (periods * reference / dt) as usize;
    let mut max_relative_error: f64 = 0.0;
    for _ in 0..steps {
        (theta, omega) = pendulum.verlet_step(theta, omega, Time::new(dt));
        let relative = (pendulum.energy(theta, omega, mass).value() / initial_energy - 1.0).abs();
        max_relative_error = max_relative_error.max(relative);
    }
    assert!(
        max_relative_error < 1e-5,
        "max energy relative error {max_relative_error}"
    );

    // Convergence order: halve the step and compare periods at 120 degrees.
    let exact = reference_period(pendulum.length.value(), pendulum.gravity.value(), theta0);
    let errors: Vec<f64> = [1024.0, 2048.0, 4096.0]
        .into_iter()
        .map(|steps_per_t0| {
            let h = t0 / steps_per_t0;
            let period = numerical_period(&pendulum, theta0, h);
            (period - exact).abs() / exact
        })
        .collect();
    for pair in errors.windows(2) {
        let ratio = pair[0] / pair[1];
        assert!(
            (3.6..=4.4).contains(&ratio),
            "error ratio {ratio} in {:?}",
            errors
        );
    }
    assert!(errors[2] < 2e-6, "finest period error {:?}", errors[2]);
}
