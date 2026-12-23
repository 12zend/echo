//! Tests for the Vicsek model (PH-19-009, including flocking PH-19-010).

use std::f64::consts::TAU;

use echo_complex::collective::vicsek::{Vicsek, VicsekError, VicsekParams};
use echo_core::units::{Length, Time, Velocity};

fn params(n: usize, l: f64, v0: f64, r0: f64, eta: f64, dt: f64) -> VicsekParams {
    VicsekParams {
        count: n,
        box_length: Length::new(l),
        speed: Velocity::new(v0),
        interaction_radius: Length::new(r0),
        noise_amplitude: eta,
        dt: Time::new(dt),
    }
}

fn wrap_angle(x: f64) -> f64 {
    (x + std::f64::consts::PI).rem_euclid(TAU) - std::f64::consts::PI
}

#[test]
fn rejects_invalid_parameters() {
    assert_eq!(
        Vicsek::new(params(0, 10.0, 0.5, 1.0, 0.2, 1.0), 1).unwrap_err(),
        VicsekError::EmptyFlock
    );
    assert_eq!(
        Vicsek::new(params(10, 0.0, 0.5, 1.0, 0.2, 1.0), 1).unwrap_err(),
        VicsekError::NonPositiveParameter
    );
    assert_eq!(
        Vicsek::new(params(10, 10.0, 0.5, 1.0, -0.1, 1.0), 1).unwrap_err(),
        VicsekError::InvalidNoise
    );
}

#[test]
fn zero_noise_aligns_everyone_in_one_step() {
    // Box of side 5 with radius 4: every minimum-image distance is below 4,
    // so all particles are neighbours of each other.
    let n = 32usize;
    let p = params(n, 5.0, 0.5, 4.0, 0.0, 1.0);
    let mut flock = Vicsek::new(p, 42).expect("valid");
    let initial = flock.angles().to_vec();
    let (mut c, mut s) = (0.0_f64, 0.0_f64);
    for &th in &initial {
        c += th.cos();
        s += th.sin();
    }
    let mean = s.atan2(c);
    flock.step();
    for (i, &th) in flock.angles().iter().enumerate() {
        let diff = wrap_angle(th - mean).abs();
        assert!(diff < 1e-9, "particle {i}: heading {th} vs mean {mean}");
    }
    assert!((flock.order_parameter().value() - 1.0).abs() < 1e-12);

    // Positions have moved by v0 * dt along the common heading and stay wrapped.
    let positions = flock.positions();
    assert_eq!(positions.len(), n);
    for (x, y) in &positions {
        assert!((0.0..5.0).contains(&x.value()));
        assert!((0.0..5.0).contains(&y.value()));
    }
}

fn averaged_order(eta: f64, seed: u64) -> f64 {
    // Standard Vicsek regime: N=200, L=10, v0=0.5, r0=1, density 2.
    let p = params(200, 10.0, 0.5, 1.0, eta, 1.0);
    let mut flock = Vicsek::new(p, seed).expect("valid");
    for _ in 0..120 {
        flock.step();
    }
    let mut sum = 0.0;
    let samples = 80usize;
    for _ in 0..samples {
        flock.step();
        sum += flock.order_parameter().value();
    }
    sum / samples as f64
}

#[test]
fn order_changes_with_noise() {
    let low = averaged_order(0.2, 123);
    let mid = averaged_order(1.0, 123);
    let high = averaged_order(2.5, 123);
    assert!(low > 0.85, "low-noise order {low}");
    assert!(high < 0.25, "high-noise order {high}");
    assert!(
        mid < low && mid > high,
        "mid {mid} between {low} and {high}"
    );
    assert!(low - high > 0.5, "order drop {low} -> {high}");
}

#[test]
fn dynamics_are_deterministic_in_seed() {
    let p = params(60, 10.0, 0.5, 1.5, 0.6, 1.0);
    let mut a = Vicsek::new(p, 777).expect("valid");
    let mut b = Vicsek::new(p, 777).expect("valid");
    let mut c = Vicsek::new(p, 778).expect("valid");
    for _ in 0..25 {
        a.step();
        b.step();
        c.step();
    }
    assert_eq!(a.angles(), b.angles());
    assert_eq!(a.order_parameter(), b.order_parameter());
    assert_eq!(a.step_count(), 25);
    assert_ne!(a.angles(), c.angles());
}
