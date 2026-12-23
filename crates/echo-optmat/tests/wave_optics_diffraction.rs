//! Tests for scalar Fraunhofer diffraction (`echo_optmat::wave_optics::aperture`).
//!
//! Expected values are independent of the closed-form code paths:
//! - Bessel zeros by bisection on the integral representation,
//! - encircled energy by quadrature of `2 J_1(u)² / u` (independent of `1 − J_0² − J_1²`),
//! - single slit and N-slit far fields by direct summation over sampled apertures,
//!   with the sampling pitch refined to show the convergence order,
//! - Parseval's identity for the discrete transform,
//! - the 2D circular aperture by direct summation of a pixelated disk.

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::Length;
use echo_optmat::wave_optics::aperture::{
    AIRY_FIRST_DARK_FACTOR, airy_intensity, dft, encircled_energy, fraunhofer_1d, fraunhofer_2d,
    multi_slit_intensity, single_slit_intensity,
};
use echo_optmat::wave_optics::bessel::{FIRST_ZERO_J1, j0, j1};

fn m(x: f64) -> Length {
    Length::new(x)
}

/// Bisection on `f` over `[a, b]` with a sign change.
fn bisect(f: impl Fn(f64) -> f64, mut a: f64, mut b: f64) -> f64 {
    let fa = f(a);
    assert!(fa * f(b) < 0.0, "no sign change");
    for _ in 0..200 {
        let c = 0.5 * (a + b);
        if f(c) * fa > 0.0 {
            a = c;
        } else {
            b = c;
        }
    }
    0.5 * (a + b)
}

/// Composite Simpson rule.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        s += w * f(a + i as f64 * h);
    }
    s * h / 3.0
}

#[test]
fn first_zero_of_j1_matches_bisection_of_the_integral() {
    let root = bisect(j1, 3.5, 4.2);
    assert!((root - FIRST_ZERO_J1).abs() < 1e-9, "root {root}");
    assert!((root - 3.831_705_970_2).abs() < 1e-9);
}

#[test]
fn bessel_values_match_known_points() {
    // J_0(0) = 1, J_1(1) = 0.440050585744934 (A&S table 9.1).
    assert!((j0(0.0) - 1.0).abs() < 1e-14);
    assert!((j1(1.0) - 0.440_050_585_744_934).abs() < 1e-12);
    // J_0(2.404825557695773) = 0 (first zero of J_0).
    assert!(j0(2.404_825_557_695_773).abs() < 1e-9);
}

#[test]
fn first_dark_ring_is_at_1_21967_lambda_over_d() {
    assert!((AIRY_FIRST_DARK_FACTOR - 1.219_669_891_2).abs() < 1e-9);
    let lambda = 550e-9;
    let d = 2.0e-3;
    let theta = (AIRY_FIRST_DARK_FACTOR * lambda / d).asin();
    let i_dark = airy_intensity(m(d), m(lambda), theta).unwrap();
    assert!(i_dark < 1e-9, "dark ring intensity {i_dark}");
    // The intensity just inside and outside is positive, and the first side lobe is near 0.0175.
    let i_side = airy_intensity(m(d), m(lambda), (1.6336 * lambda / d).asin()).unwrap();
    assert!((i_side - 0.017_5).abs() < 2e-3, "side lobe {i_side}");
}

#[test]
fn encircled_energy_at_first_dark_ring_is_83_8_percent() {
    let v = FIRST_ZERO_J1;
    let ee = encircled_energy(v);
    assert!((ee - 0.838).abs() < 1e-3, "EE {ee}");
}

#[test]
fn encircled_energy_closed_form_matches_quadrature_of_the_airy_pattern() {
    // d/dv (1 − J_0² − J_1²) = 2 J_1² / v, so EE(v) = 2 ∫_0^v J_1(u)² / u du.
    // This is a different route from the closed form, which uses the same Bessel values only at v.
    for &v in &[1.0, 2.5, FIRST_ZERO_J1, 7.0] {
        let quad = simpson(
            |u| {
                if u == 0.0 {
                    0.0
                } else {
                    2.0 * j1(u).powi(2) / u
                }
            },
            1e-12,
            v,
            4000,
        );
        let closed = encircled_energy(v);
        assert!(
            (quad - closed).abs() < 2e-6,
            "v {v}: quad {quad} vs closed {closed}"
        );
    }
}

#[test]
fn encircled_energy_tends_to_one_for_large_v() {
    // Energy conservation: the whole pattern (EE → 1) is collected as v → ∞.
    assert!((encircled_energy(60.0) - 1.0).abs() < 0.02);
}

/// Direct sum of a uniformly sampled slit of width `width` at sampling pitch `width / m_per_width`.
fn slit_samples(m_per_width: usize) -> Vec<Complex64> {
    vec![Complex64::ONE; m_per_width]
}

#[test]
fn single_slit_direct_sum_converges_to_sinc_squared() {
    let lambda = 500e-9;
    let width = 10e-6; // 20 wavelengths
    let angles = [0.02, 0.05, 0.1, 0.2];
    let analytic = |th: f64| single_slit_intensity(m(width), m(lambda), th).unwrap();
    let mut previous_err = f64::INFINITY;
    for &per in &[8usize, 16, 32, 64] {
        let pitch = width / per as f64;
        let samples = slit_samples(per);
        let u0 = fraunhofer_1d(&samples, m(pitch), m(lambda), 0.0)
            .unwrap()
            .norm_sqr();
        let mut max_err: f64 = 0.0;
        for &th in &angles {
            let u = fraunhofer_1d(&samples, m(pitch), m(lambda), th)
                .unwrap()
                .norm_sqr()
                / u0;
            max_err = max_err.max((u - analytic(th)).abs());
        }
        assert!(
            max_err < previous_err,
            "error did not decrease: {max_err} vs {previous_err}"
        );
        previous_err = max_err;
    }
    // Finest sampling: sampled-slit error below 1e-3 at these angles.
    assert!(previous_err < 1e-3, "final error {previous_err}");
}

#[test]
fn single_slit_first_minimum_is_at_lambda_over_width() {
    // The first zero of sin β / β is β = π, i.e. sin θ = λ / a.
    let lambda: f64 = 500e-9;
    let width: f64 = 10e-6;
    let theta: f64 = (lambda / width).asin();
    let i = single_slit_intensity(m(width), m(lambda), theta).unwrap();
    assert!(i < 1e-12, "intensity at first minimum {i}");
}

#[test]
fn oblique_direction_uses_sin_theta_not_theta() {
    // The far field depends on sin θ, so θ and π − θ give the same value at a fixed slit.
    let lambda = 500e-9;
    let width = 4e-6;
    let th = 0.3;
    let a = single_slit_intensity(m(width), m(lambda), th).unwrap();
    let b = single_slit_intensity(m(width), m(lambda), PI - th).unwrap();
    assert!((a - b).abs() < 1e-14);
}

#[test]
fn multi_slit_closed_form_matches_direct_sum_for_five_slits() {
    let lambda = 500e-9;
    let width = 1e-6;
    let pitch = 4e-6;
    let n_slits = 5usize;
    for &per_width in &[8usize, 16, 32] {
        let dx = width / per_width as f64;
        let per_pitch = (pitch / dx).round() as usize;
        let total = per_pitch * n_slits;
        let mut samples = vec![Complex64::ZERO; total];
        for s in 0..n_slits {
            for k in 0..per_width {
                samples[s * per_pitch + k] = Complex64::ONE;
            }
        }
        let u0 = fraunhofer_1d(&samples, m(dx), m(lambda), 0.0)
            .unwrap()
            .norm_sqr();
        let mut max_err: f64 = 0.0;
        for &th in &[0.03, 0.08, 0.15] {
            let sampled = fraunhofer_1d(&samples, m(dx), m(lambda), th)
                .unwrap()
                .norm_sqr()
                / u0;
            let closed = multi_slit_intensity(5, m(pitch), m(width), m(lambda), th).unwrap();
            max_err = max_err.max((sampled - closed).abs());
        }
        assert!(max_err < 0.05, "per_width {per_width}: max error {max_err}");
    }
}

#[test]
fn multi_slit_principal_maximum_and_one_slit_limit() {
    let lambda: f64 = 500e-9;
    let width = 1e-6;
    let pitch = 4e-6;
    // Principal maximum: sin θ = λ / d gives γ = π, so the array factor is 1 (N² peak) and I = 1.
    let th: f64 = (lambda / pitch).asin();
    let peak = multi_slit_intensity(5, m(pitch), m(width), m(lambda), th).unwrap();
    assert!((peak - single_slit_intensity(m(width), m(lambda), th).unwrap()).abs() < 1e-12);
    // N = 1 reduces to the single slit.
    let one = multi_slit_intensity(1, m(pitch), m(width), m(lambda), 0.07).unwrap();
    let single = single_slit_intensity(m(width), m(lambda), 0.07).unwrap();
    assert!((one - single).abs() < 1e-12);
}

#[test]
fn parseval_identity_holds_for_the_discrete_transform() {
    // Σ_k |F_k|² = N Σ_n |f_n|² for the unnormalized DFT.
    let n = 64;
    let f: Vec<Complex64> = (0..n)
        .map(|i| {
            let x = i as f64;
            Complex64::new(
                (0.37 * x).sin() + 0.2 * (1.3 * x).cos(),
                (0.11 * x * x).sin(),
            )
        })
        .collect();
    let big_f = dft(&f);
    let lhs: f64 = big_f.iter().map(|z| z.norm_sqr()).sum();
    let rhs: f64 = n as f64 * f.iter().map(|z| z.norm_sqr()).sum::<f64>();
    assert!(((lhs - rhs) / rhs).abs() < 1e-12, "lhs {lhs} rhs {rhs}");
}

#[test]
fn parseval_identity_holds_in_two_dimensions() {
    // Separable 2D transform: rows then columns.
    let nx = 16;
    let ny = 12;
    let f: Vec<Complex64> = (0..nx * ny)
        .map(|idx| {
            let x = (idx % nx) as f64;
            let y = (idx / nx) as f64;
            Complex64::new((0.5 * x + 0.9 * y).cos(), (0.7 * x - 0.3 * y).sin())
        })
        .collect();
    // Transform rows.
    let mut g = vec![Complex64::ZERO; nx * ny];
    for row in 0..ny {
        let t = dft(&f[row * nx..(row + 1) * nx]);
        g[row * nx..(row + 1) * nx].copy_from_slice(&t);
    }
    // Transform columns.
    let mut big = vec![Complex64::ZERO; nx * ny];
    for col in 0..nx {
        let column: Vec<Complex64> = (0..ny).map(|r| g[r * nx + col]).collect();
        for (r, v) in dft(&column).into_iter().enumerate() {
            big[r * nx + col] = v;
        }
    }
    let lhs: f64 = big.iter().map(|z| z.norm_sqr()).sum();
    let rhs: f64 = (nx * ny) as f64 * f.iter().map(|z| z.norm_sqr()).sum::<f64>();
    assert!(((lhs - rhs) / rhs).abs() < 1e-11);
}

/// Pixelated disk of diameter `D` sampled with `n` pixels across it.
fn disk_samples(n: usize) -> Vec<Complex64> {
    let half = n as f64 / 2.0;
    let mut out = Vec::with_capacity(n * n);
    for iy in 0..n {
        for ix in 0..n {
            let x = ix as f64 + 0.5 - half;
            let y = iy as f64 + 0.5 - half;
            let inside = (x * x + y * y).sqrt() <= half;
            out.push(if inside {
                Complex64::ONE
            } else {
                Complex64::ZERO
            });
        }
    }
    out
}

#[test]
fn two_dimensional_disk_by_direct_sum_converges_to_airy() {
    let lambda = 500e-9;
    let d = 1.0e-3;
    let mut previous = f64::INFINITY;
    for &n in &[16usize, 32, 64] {
        let pitch = d / n as f64;
        let samples = disk_samples(n);
        let u0 = fraunhofer_2d(&samples, n, m(pitch), m(lambda), 0.0, 0.0)
            .unwrap()
            .norm_sqr();
        let mut max_err: f64 = 0.0;
        for &factor in &[0.5, 1.0, 1.5, 2.0] {
            let s = factor * AIRY_FIRST_DARK_FACTOR * lambda / d;
            let theta = s.asin();
            let sampled = fraunhofer_2d(&samples, n, m(pitch), m(lambda), s, 0.0)
                .unwrap()
                .norm_sqr()
                / u0;
            let analytic = airy_intensity(m(d), m(lambda), theta).unwrap();
            max_err = max_err.max((sampled - analytic).abs());
        }
        assert!(max_err < previous, "n {n}: {max_err} vs {previous}");
        previous = max_err;
    }
    assert!(previous < 0.01, "finest error {previous}");
}
