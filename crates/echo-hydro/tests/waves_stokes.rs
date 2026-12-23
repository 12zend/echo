//! Deep-water Stokes waves to second order, and the breaking judgement (PH-05-037, PH-05-038).
//!
//! The second-order coefficient is checked by a numerical Fourier integral of the profile,
//! which does not use the formula under test. The third-order speed correction is checked
//! for its amplitude scaling and against the linear dispersion limit. The breaking threshold
//! is tested for the crossing and monotonicity only (the empirical value is not verified).

use echo_core::units::{Acceleration, Dimensionless, InverseLength, Length};
use echo_hydro::waves::breaking::{
    BreakerType, MICHELL_DEEP_STEEPNESS, classify_breaker, deep_water_breaks, surf_similarity,
};
use echo_hydro::waves::stokes::{second_order_elevation, third_order_phase_speed};

const G: f64 = 9.80665;

#[test]
fn second_harmonic_of_the_profile_is_k_a_squared_over_two() {
    // Fourier coefficients by midpoint quadrature over one period (independent of the formula).
    let (a, k) = (0.1_f64, 1.0_f64);
    let n = 4096usize;
    let mut c1 = 0.0;
    let mut c2 = 0.0;
    for i in 0..n {
        let th = std::f64::consts::TAU * (i as f64 + 0.5) / n as f64;
        let eta = second_order_elevation(Length::new(a), InverseLength::new(k), th).value();
        c1 += eta * th.cos();
        c2 += eta * (2.0 * th).cos();
    }
    c1 *= 2.0 / n as f64;
    c2 *= 2.0 / n as f64;
    assert!((c1 - a).abs() < 1e-12, "first harmonic {c1}");
    assert!((c2 - 0.5 * k * a * a).abs() < 1e-12, "second harmonic {c2}");
}

#[test]
fn crest_and_trough_asymmetry_is_second_order() {
    let (a, k) = (0.2, 3.0);
    let crest = second_order_elevation(Length::new(a), InverseLength::new(k), 0.0).value();
    let trough =
        second_order_elevation(Length::new(a), InverseLength::new(k), std::f64::consts::PI).value();
    // Crest a + ka^2/2, trough -a + ka^2/2: the mean level is raised by ka^2/2.
    assert!((crest - (a + 0.5 * k * a * a)).abs() < 1e-14);
    assert!((trough - (-a + 0.5 * k * a * a)).abs() < 1e-14);
}

#[test]
fn small_amplitude_limit_is_linear() {
    let k = 2.0_f64;
    for &th in &[0.3_f64, 1.9, 4.0] {
        let lin = 1e-4 * th.cos();
        let eta = second_order_elevation(Length::new(1e-4), InverseLength::new(k), th).value();
        assert!((eta - lin).abs() < 0.5 * k * 1e-8 + 1e-15);
    }
}

#[test]
fn third_order_speed_correction_scales_with_steepness_squared() {
    let g = Acceleration::new(G);
    let k = InverseLength::new(1.0);
    let c0 = (G / 1.0_f64).sqrt();
    let corr = |a: f64| third_order_phase_speed(g, k, Length::new(a)).value() / c0 - 1.0;
    let c1 = corr(0.1);
    let c2 = corr(0.05);
    // (c/c0 - 1) is proportional to (k a)^2: halving a divides it by 4.
    assert!(((c1 / c2) - 4.0).abs() < 1e-9, "ratio {}", c1 / c2);
    // Coefficient 1/2 of (k a)^2 (Stokes 1847 form, unverified against the text).
    assert!((c1 - 0.5 * 0.01).abs() < 1e-12);
}

#[test]
fn breaking_threshold_is_crossed_at_the_steepness_limit() {
    let lambda = Length::new(100.0);
    let thr = Dimensionless::new(MICHELL_DEEP_STEEPNESS);
    assert!(!deep_water_breaks(Length::new(0.141 * 100.0), lambda, thr));
    assert!(deep_water_breaks(Length::new(0.142 * 100.0), lambda, thr));
    // Monotone in height: once it breaks, a higher wave breaks too.
    let mut seen = false;
    for i in 0..200 {
        let h = Length::new(0.001 * i as f64 * 100.0);
        let b = deep_water_breaks(h, lambda, thr);
        assert!(!seen || b, "not monotone at {i}");
        seen |= b;
    }
}

#[test]
fn surf_similarity_and_classification_follow_the_bands() {
    // xi = tan(beta) / sqrt(H / L0): tan(0.1) = 0.100334, H = 1, L0 = 25 -> sqrt(1/25) = 0.2 -> xi = 0.50167.
    let xi = surf_similarity(0.1, Length::new(1.0), Length::new(25.0));
    assert!((xi - 0.1_f64.tan() / 0.2).abs() < 1e-14);
    assert_eq!(classify_breaker(0.2), BreakerType::Spilling);
    assert_eq!(classify_breaker(xi), BreakerType::Plunging);
    assert_eq!(classify_breaker(3.0), BreakerType::Surging);
}
