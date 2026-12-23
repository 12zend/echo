//! Ivantsov (2D paraboloid) relation tests.
//!
//! The reference is the integral representation
//! `Ω = 2√P ∫₀^∞ exp(−t² − 2√P t) dt`, which follows from
//! `e^{x²} erfc(x) = (2/√π) ∫₀^∞ exp(−t² − 2xt) dt`. It is evaluated by quadrature,
//! so it does not use the erfc code in the implementation.

use echo_core::units::Dimensionless;
use echo_thermo::phase_field::ivantsov::{IvantsovError, peclet_from_undercooling, undercooling};

/// Ω(P) by composite Simpson quadrature of the integral representation.
fn omega_by_quadrature(p: f64) -> f64 {
    let x = p.sqrt();
    // The integrand decays like exp(−t²); integrate on [0, T] with T large enough.
    let big_t = 12.0;
    let n = 20_000;
    let h = big_t / n as f64;
    let f = |t: f64| (-t * t - 2.0 * x * t).exp();
    let mut sum = f(0.0) + f(big_t);
    for i in 1..n {
        let t = i as f64 * h;
        sum += if i % 2 == 1 { 4.0 * f(t) } else { 2.0 * f(t) };
    }
    2.0 * x * sum * h / 3.0
}

#[test]
fn undercooling_matches_quadrature_representation() {
    for p in [1.0e-4_f64, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0] {
        let num = omega_by_quadrature(p);
        let ana = undercooling(Dimensionless::new(p)).value();
        let rel = (ana - num).abs() / num;
        assert!(
            rel < 1.0e-9,
            "P = {p}: erfc form {ana}, quadrature {num}, rel {rel}"
        );
    }
}

#[test]
fn small_peclet_limit_is_square_root() {
    // Ω ≈ √(πP) for P → 0. The error is of order P^{3/2}.
    for p in [1.0e-6_f64, 1.0e-4, 1.0e-2] {
        let ana = undercooling(Dimensionless::new(p)).value();
        let lead = (std::f64::consts::PI * p).sqrt();
        let rel = (ana - lead).abs() / lead;
        // Ω/√(πP) = (1 + P + …)(1 − 2√(P/π) + …), so the relative deviation is
        // 2√(P/π) − P + O(P^{3/2}). The test allows an O(P) remainder.
        let expected = 2.0 * (p / std::f64::consts::PI).sqrt() - p;
        assert!(
            (rel - expected).abs() < 1.0 * p.powf(1.5) + 1.0e-12,
            "P = {p}: {rel} vs {expected}"
        );
    }
}

#[test]
fn large_peclet_limit_approaches_one_with_one_over_two_p_correction() {
    // Asymptotic series e^P erfc(√P) ~ (1/√(πP))(1 − 1/(2P) + 3/(4P²)…), so Ω ≈ 1 − 1/(2P).
    for p in [1.0e3_f64, 1.0e4] {
        let ana = undercooling(Dimensionless::new(p)).value();
        let approx = 1.0 - 0.5 / p;
        let err = (ana - approx).abs();
        assert!(
            err < 2.0 * 0.75 / (p * p),
            "P = {p}: |Ω − (1 − 1/2P)| = {err}"
        );
    }
}

#[test]
fn inverse_round_trips_and_is_monotonic() {
    let mut last = 0.0;
    for w in [0.01_f64, 0.1, 0.3, 0.55, 0.8, 0.95] {
        let p = peclet_from_undercooling(Dimensionless::new(w))
            .unwrap()
            .value();
        let back = undercooling(Dimensionless::new(p)).value();
        assert!((back - w).abs() < 1.0e-12, "Ω = {w}: round trip {back}");
        assert!(p > last, "P(Ω) must increase");
        last = p;
    }
}

#[test]
fn undercooling_outside_the_steady_range_is_an_error() {
    assert_eq!(
        peclet_from_undercooling(Dimensionless::new(1.0)),
        Err(IvantsovError::UndercoolingOutOfRange)
    );
    assert_eq!(
        peclet_from_undercooling(Dimensionless::new(0.0)),
        Err(IvantsovError::UndercoolingOutOfRange)
    );
}
