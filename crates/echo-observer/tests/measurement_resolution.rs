//! Tests for resolution and quantization (PH-20-003, T-0235).
//!
//! Test-side expectations are computed independently of the implementation:
//! Bessel functions are evaluated by numerical quadrature of their integral
//! representation `J_n(x) = (1/pi) int_0^pi cos(n tau - x sin tau) d tau`,
//! and the Rayleigh/Sparrow roots and valley depth are obtained from those
//! quadratures.
//!
//! Terms: PH-20-003

use std::f64::consts::PI;

use echo_core::units::{Dimensionless, Length};
use echo_observer::measurement::resolution::{
    AIRY_FIRST_ZERO, airy_psf, quantize, rayleigh_angle, sparrow_angle, two_point_psf,
    uniform_quantization_variance, valley_depth,
};

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

fn len(x: f64) -> Length {
    Length::new(x)
}

/// Composite Simpson integral of `f` on `[a, b]`.
fn simpson<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, panels: usize) -> f64 {
    let n = panels * 2;
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let x = a + h * i as f64;
        sum += if i % 2 == 0 { 2.0 } else { 4.0 } * f(x);
    }
    sum * h / 3.0
}

/// Independent Bessel J0 via its integral representation.
fn quad_j0(x: f64) -> f64 {
    simpson(|tau| (x * tau.sin()).cos(), 0.0, PI, 2048) / PI
}

/// Independent Bessel J1 via its integral representation.
fn quad_j1(x: f64) -> f64 {
    simpson(|tau| (tau - x * tau.sin()).cos(), 0.0, PI, 2048) / PI
}

/// Independent Airy intensity from the quadrature Bessel function.
fn quad_airy(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let f = 2.0 * quad_j1(x) / x;
        f * f
    }
}

/// Independent `A''(x)` in terms of quadrature Bessel functions.
fn quad_airy_second(x: f64) -> f64 {
    let j0 = quad_j0(x);
    let j1 = quad_j1(x);
    let inv = 1.0 / x;
    let f = 2.0 * j1 * inv;
    let fp = 2.0 * (j0 - j1 * inv) * inv - 2.0 * j1 * inv * inv;
    let fpp = -6.0 * j0 * inv * inv - 2.0 * j1 * inv + 12.0 * j1 * inv * inv * inv;
    2.0 * (fp * fp + f * fpp)
}

fn bisect<F: Fn(f64) -> f64>(f: F, mut lo: f64, mut hi: f64) -> f64 {
    let mut f_lo = f(lo);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let f_mid = f(mid);
        if f_lo * f_mid <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
            f_lo = f_mid;
        }
        if hi - lo < 1e-14 {
            break;
        }
    }
    0.5 * (lo + hi)
}

#[test]
fn airy_first_zero_matches_independent_bessel_root_and_rayleigh_angle() {
    let x1_quad = bisect(quad_j1, 3.0, 4.5);
    assert!(
        (x1_quad - AIRY_FIRST_ZERO).abs() < 1e-12,
        "quadrature root {x1_quad} vs constant {AIRY_FIRST_ZERO}"
    );

    let lambda = 550e-9;
    let diameter = 0.05;
    let theta = rayleigh_angle(len(lambda), len(diameter)).unwrap().value();
    let want = x1_quad * lambda / (PI * diameter);
    assert!(
        (theta - want).abs() / want < 1e-12,
        "Rayleigh angle {theta} vs {want}"
    );
    // Rounded textbook coefficient: 1.22 lambda / D (card tolerance 1e-3).
    let rounded = 1.22 * lambda / diameter;
    assert!((theta - rounded).abs() / rounded < 1e-3);

    // The Airy PSF vanishes at the Rayleigh angle and is 1 on axis.
    let on_axis = airy_psf(d(0.0), len(lambda), len(diameter))
        .unwrap()
        .value();
    assert_eq!(on_axis, 1.0);
    let at_zero = airy_psf(d(theta), len(lambda), len(diameter))
        .unwrap()
        .value();
    assert!(at_zero.abs() < 1e-12, "PSF at first zero = {at_zero}");
    // Symmetry in angle.
    let a = airy_psf(d(0.003), len(lambda), len(diameter))
        .unwrap()
        .value();
    let b = airy_psf(d(-0.003), len(lambda), len(diameter))
        .unwrap()
        .value();
    assert!((a - b).abs() < 1e-15);
    // Matches the independent quadrature at an off-axis point.
    let x = PI * diameter * 0.003 / lambda;
    assert!((a - quad_airy(x)).abs() < 1e-3);
}

#[test]
fn sparrow_limit_matches_independent_root_and_is_smaller_than_rayleigh() {
    let x_root = bisect(quad_airy_second, 1.0, 2.0);
    let lambda = 532e-9;
    let diameter = 0.08;
    let sep = sparrow_angle(len(lambda), len(diameter)).unwrap().value();
    let want = 2.0 * x_root * lambda / (PI * diameter);
    assert!(
        (sep - want).abs() / want < 1e-8,
        "Sparrow {sep} vs {want} (root x={x_root})"
    );

    let r = rayleigh_angle(len(lambda), len(diameter)).unwrap().value();
    assert!(sep < r, "Sparrow limit must be below Rayleigh");
    // Known rounded ratio for a circular aperture (0.94-0.95 lambda/D).
    let ratio = sep / (lambda / diameter);
    println!("Sparrow: x_root {x_root:.12}, ratio {ratio:.6}");
    assert!(ratio > 0.94 && ratio < 0.95, "Sparrow ratio {ratio}");

    // At the Sparrow separation the midpoint curvature vanishes.
    let x_sep = PI * diameter * sep / lambda;
    let curvature = quad_airy_second(0.5 * x_sep);
    assert!(curvature.abs() < 1e-6, "curvature at Sparrow = {curvature}");
}

#[test]
fn rayleigh_valley_depth_matches_quadrature_and_monotonicity() {
    let lambda = 600e-9;
    let diameter = 0.04;
    let r = rayleigh_angle(len(lambda), len(diameter)).unwrap().value();
    let depth = valley_depth(d(r), len(lambda), len(diameter))
        .unwrap()
        .value();

    let x1 = bisect(quad_j1, 3.0, 4.5);
    let want = 1.0 - 2.0 * quad_airy(0.5 * x1);
    assert!(
        (depth - want).abs() < 1e-10,
        "Rayleigh valley depth {depth} vs quadrature {want}"
    );
    // Known value for two equal Airy patterns at the Rayleigh separation.
    println!("Rayleigh valley depth: {depth:.12} (quadrature {want:.12})");
    assert!(
        (depth - 0.264_968).abs() < 5e-6,
        "valley depth {depth} is not the expected ~0.26497"
    );

    // Combined intensity at midpoint is the sum of the two PSFs.
    let mid = two_point_psf(d(0.0), d(r), len(lambda), len(diameter))
        .unwrap()
        .value();
    assert!(mid < 2.0);

    // No dip at zero separation; beyond Rayleigh the valley deepens.
    assert_eq!(
        valley_depth(d(0.0), len(lambda), len(diameter))
            .unwrap()
            .value(),
        0.0
    );
    let mut previous = 0.0;
    for &fraction in &[1.0, 1.2, 1.5] {
        let v = valley_depth(d(r * fraction), len(lambda), len(diameter))
            .unwrap()
            .value();
        assert!(
            v > previous,
            "depth did not increase at {fraction} * Rayleigh: {v} <= {previous}"
        );
        previous = v;
    }
}

#[test]
fn quantization_variance_and_small_amplitude_breakdown() {
    let q = 1.0;
    let v = uniform_quantization_variance(d(q)).unwrap().value();
    assert_eq!(v, q * q / 12.0);

    assert_eq!(quantize(d(0.49), d(1.0)).unwrap().value(), 0.0);
    assert_eq!(quantize(d(0.51), d(1.0)).unwrap().value(), 1.0);
    assert_eq!(quantize(d(-0.51), d(1.0)).unwrap().value(), -1.0);
    assert_eq!(quantize(d(2.6), d(0.5)).unwrap().value(), 2.5);

    // Deterministic sinusoidal sweep over one full period.
    let n = 200_000usize;
    let measure_variance = |amplitude: f64| -> f64 {
        let mut sum_sq = 0.0;
        for i in 0..n {
            let phase = 2.0 * PI * (i as f64) / (n as f64);
            let x = amplitude * phase.sin();
            let y = quantize(d(x), d(q)).unwrap().value();
            let e = y - x;
            sum_sq += e * e;
        }
        sum_sq / (n as f64)
    };

    // Large amplitude (many steps): the uniform-error result q^2/12 holds.
    let large = measure_variance(1000.0 * q);
    let rel_err = (large - q * q / 12.0).abs() / (q * q / 12.0);
    println!("quantization variance: large A=1000q -> {large:.6}, rel err {rel_err:.4}");
    assert!(
        rel_err < 0.02,
        "large-amplitude variance {large} vs {} (rel {rel_err})",
        q * q / 12.0
    );

    // Small amplitude (A = 0.1 q, |x| < q/2 everywhere): the output is zero and
    // the error equals the signal, with variance A^2/2, far below q^2/12.
    let amplitude = 0.1 * q;
    let small = measure_variance(amplitude);
    println!("quantization variance: small A=0.1q -> {small:.6e}");
    assert!(
        (small - 0.5 * amplitude * amplitude).abs() < 1e-10,
        "small-amplitude variance {small} vs {}",
        0.5 * amplitude * amplitude
    );
    assert!(
        small < 0.1 * q * q / 12.0,
        "small-amplitude variance {small} should break q^2/12"
    );
}

#[test]
fn resolution_domain_errors_are_reported() {
    assert!(rayleigh_angle(len(0.0), len(0.05)).is_err());
    assert!(rayleigh_angle(len(-550e-9), len(0.05)).is_err());
    assert!(rayleigh_angle(len(550e-9), len(0.0)).is_err());
    // Aperture smaller than wavelength: scalar diffraction is out of domain.
    assert!(rayleigh_angle(len(500e-9), len(400e-9)).is_err());
    assert!(airy_psf(d(0.0), len(f64::NAN), len(0.05)).is_err());
    assert!(valley_depth(d(-1.0), len(550e-9), len(0.05)).is_err());
    assert!(uniform_quantization_variance(d(0.0)).is_err());
    assert!(quantize(d(1.0), d(-0.1)).is_err());
    assert!(sparrow_angle(len(550e-9), len(0.05)).is_ok());
}
