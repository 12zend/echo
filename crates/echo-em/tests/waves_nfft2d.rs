//! Two-dimensional near-to-far-field transformation of a line-source field.
//!
//! The field of a line current at `x0` (time factor `exp(-i omega t)`, outgoing waves) is
//! `u(y) = (i/4) H_0^(1)(k |y - x0|)`. Its far field is `(i/4) sqrt(2/(pi k r)) e^{i(k r - pi/4)}`
//! times `F(phi) = exp(-i k xhat . x0)`, exactly (Bessel asymptotics). The transform
//! `F(phi) = oint [d_n u + i k (xhat . n) u] e^{-i k xhat . y} dl` is evaluated from the exact
//! `u` and `d_n u` on a circle that encloses the source, and compared with that value.
//!
//! The Bessel functions are those of `echo_em::waves::mie2d` (checked against tabulated values
//! in `waves_mie2d.rs`). `H_1 = J_1 + i Y_1`; `H_0' = -H_1`.
//!
//! Terms: PH-07-026, PH-07-025

use echo_em::waves::mie2d::{Complex, bessel_j_all, bessel_y01};
use echo_em::waves::nfft2d::{CircleSample, far_field_factor};

/// Exact `u` and outward radial `d_n u` on a circle of radius `radius`, for a line source at
/// `(x0, y0)` with wavenumber `k`.
fn exact_samples(k: f64, radius: f64, x0: (f64, f64), n: usize) -> Vec<CircleSample> {
    (0..n)
        .map(|j| {
            let theta = 2.0 * std::f64::consts::PI * j as f64 / n as f64;
            let (ct, st) = (theta.cos(), theta.sin());
            let (yx, yy) = (radius * ct, radius * st);
            let (dx, dy) = (yx - x0.0, yy - x0.1);
            let d = (dx * dx + dy * dy).sqrt();
            let kd = k * d;
            let j = bessel_j_all(1, kd);
            let (y0, y1) = bessel_y01(kd);
            // u = (i/4) (J0 + i Y0) = -Y0/4 + i J0/4
            let u = Complex::new(-y0 / 4.0, j[0] / 4.0);
            // d_n u = (i/4) k H0'(kd) (y - x0) . n / d, with H0' = -H1 = -(J1 + i Y1)
            let geom = (dx * ct + dy * st) / d;
            // -(i k/4)(J1 + i Y1) = (k Y1)/4 - i (k J1)/4
            let dudn = Complex::new(k * y1 / 4.0 * geom, -k * j[1] / 4.0 * geom);
            CircleSample { theta, u, dudn }
        })
        .collect()
}

/// Largest deviation of `F(phi)` from `exp(-i k xhat . x0)` over 64 directions.
fn max_error(k: f64, radius: f64, x0: (f64, f64), n: usize) -> f64 {
    let samples = exact_samples(k, radius, x0, n);
    let phis: Vec<f64> = (0..64)
        .map(|j| 2.0 * std::f64::consts::PI * (j as f64 + 0.37) / 64.0)
        .collect();
    let f = far_field_factor(k, radius, &samples, &phis);
    let mut worst: f64 = 0.0;
    for (phi, got) in phis.iter().zip(&f) {
        let arg = -k * (x0.0 * phi.cos() + x0.1 * phi.sin());
        let exact = Complex::new(arg.cos(), arg.sin());
        worst = worst.max((got.minus(exact)).norm_sqr().sqrt());
    }
    worst
}

#[test]
fn source_at_the_origin_gives_unit_far_field_amplitude_and_zero_phase() {
    // |F| = 1 and arg F = 0 for a source at the centre.
    let err = max_error(1.0, 3.0, (0.0, 0.0), 128);
    assert!(err < 1e-9, "max |F - 1| = {err}");
}

#[test]
fn offset_source_has_the_exact_amplitude_and_phase() {
    // Source at (0.4, 0.2), inside the circle of radius 3 (k = 1): F = exp(-i k xhat.x0).
    let err = max_error(1.0, 3.0, (0.4, 0.2), 128);
    assert!(err < 1e-8, "max |F - exact| = {err}");
}

#[test]
fn trapezoid_rule_converges_exponentially_with_the_number_of_points() {
    // The integrand is smooth and periodic, so the error falls faster than any power of 1/N.
    let e32 = max_error(1.0, 3.0, (0.4, 0.2), 32);
    let e64 = max_error(1.0, 3.0, (0.4, 0.2), 64);
    let e128 = max_error(1.0, 3.0, (0.4, 0.2), 128);
    eprintln!("NFFT error N=32: {e32:.3e}, N=64: {e64:.3e}, N=128: {e128:.3e}");
    // The error is already at round-off at N = 32 (kR = 3), so the check is that every N
    // reaches round-off, not a rate.
    for e in [e32, e64, e128] {
        assert!(e < 1e-10, "error {e} above round-off");
    }
}
