//! Tests for the knife edge, Newton rings, moire and speckle.
//!
//! Independent references:
//! - knife edge: a direct Huygens sum over the half-plane aperture (the Fresnel
//!   integral formula is not used for the reference), plus the value 1/4 at the edge,
//! - Newton rings: the exact gap `d(r) = R − √(R² − r²)` evaluated at the ring radius,
//!   with the paraxial limit checked for convergence in `λ / R`,
//! - moire: the beat frequency of the product of two gratings, found by DFT in a band
//!   that excludes the fundamentals; aliasing by pixel sampling,
//! - speckle: exponential intensity statistics (mean, variance, Kolmogorov–Smirnov),
//!   `1/√N` contrast of averaged patterns, and the grain size from the exact
//!   intensity correlation of a random-phase aperture (Dirichlet kernel).

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{InverseLength, Length};
use echo_optmat::wave_optics::fresnel_diffraction::{
    edge_coordinate, fresnel_c, fresnel_s, knife_edge_intensity,
};
use echo_optmat::wave_optics::moire::{
    alias_frequency, dominant_frequency, moire_frequency, product_transmission, spatial_frequency,
};
use echo_optmat::wave_optics::newton::{
    dark_ring_radius, gap_thickness, paraxial_dark_ring_radius, two_beam_intensity,
};
use echo_optmat::wave_optics::speckle::{averaged_speckle, contrast, speckle_intensity};

fn m(x: f64) -> Length {
    Length::new(x)
}

// ---------------------------------------------------------------------------
// Knife edge
// ---------------------------------------------------------------------------

/// Huygens-Fresnel amplitude of the half-plane aperture `ξ' ≥ 0` (dimensionless
/// coordinates, `ξ = x / √(λ z)`), by direct quadrature of the Fresnel kernel
/// `exp(i π (ξ − ξ')²)` over `[0, L]`. The unobstructed amplitude has unit intensity.
fn huygens_half_plane_intensity(xi: f64, length: f64, step: f64) -> f64 {
    let n = (length / step).round() as usize;
    let h = length / n as f64;
    let (mut re, mut im) = (0.0, 0.0);
    for i in 0..=n {
        let s = i as f64 * h;
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        let phase = PI * (xi - s) * (xi - s);
        re += w * phase.cos();
        im += w * phase.sin();
    }
    let scale = h / 3.0;
    let (re, im) = (re * scale, im * scale);
    re * re + im * im
}

#[test]
fn knife_edge_value_at_the_geometric_edge_is_one_quarter() {
    assert!((knife_edge_intensity(0.0) - 0.25).abs() < 1e-12);
}

#[test]
fn knife_edge_fresnel_integrals_have_their_limits() {
    // Tabulated values (Abramowitz & Stegun, table 7.3): C(1) = 0.7798934, S(1) = 0.4382591.
    assert!((fresnel_c(1.0) - 0.779_893_4).abs() < 1e-6);
    assert!((fresnel_s(1.0) - 0.438_259_1).abs() < 1e-6);
    // C(∞) = S(∞) = 1/2. The remainder oscillates with amplitude 1/(πv), so v = 60 gives ~5e-3.
    assert!((fresnel_c(60.0) - 0.5).abs() < 0.01);
    assert!((fresnel_s(60.0) - 0.5).abs() < 0.01);
    // Odd in v.
    assert!((fresnel_c(0.7) + fresnel_c(-0.7)).abs() < 1e-10);
}

#[test]
fn knife_edge_matches_the_huygens_sum_and_approaches_unity_in_the_lit_region() {
    // Huygens sum with the half-plane aperture; the truncation at L = 200 leaves ~1e-3.
    for &xi in &[-0.4, 0.0, 0.5, 1.0] {
        let v = xi * 2f64.sqrt();
        let formula = knife_edge_intensity(v);
        let huygens = huygens_half_plane_intensity(xi, 200.0, 2e-4);
        assert!(
            (huygens - formula).abs() < 4e-3,
            "ξ={xi}: Huygens {huygens} vs formula {formula}"
        );
    }
    // Far in the lit region the intensity tends to the unobstructed value 1, with ripples
    // of amplitude ~ √2/(πv): 0.0075 at v = 60.
    assert!((knife_edge_intensity(60.0) - 1.0).abs() < 0.01);
}

#[test]
fn knife_edge_coordinate_uses_the_fresnel_scale() {
    let lambda = 500e-9;
    let z = 1.0;
    let v = edge_coordinate(m(1e-3), m(lambda), m(z)).unwrap();
    assert!((v - 1e-3 * (2.0 / (lambda * z)).sqrt()).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// Newton rings
// ---------------------------------------------------------------------------

#[test]
fn newton_dark_rings_satisfy_two_d_equals_m_lambda() {
    let big_r = 1.0;
    let lambda = 550e-9;
    for k in 1..=6u32 {
        let r = dark_ring_radius(m(big_r), m(lambda), k).unwrap();
        let d = gap_thickness(m(big_r), r).unwrap().value();
        assert!((2.0 * d - f64::from(k) * lambda).abs() < 1e-15, "ring {k}");
        // Dark to rounding: sin² of a near-integer multiple of π, with d recovered from the sqrt.
        assert!(two_beam_intensity(m(d), m(lambda)).unwrap() < 1e-14);
    }
}

#[test]
fn newton_paraxial_radius_converges_with_lambda_over_r() {
    // Relative error of √(mλR) against the exact radius scales as mλ/R.
    let lambda = 550e-9;
    let k = 3;
    let rel = |big_r: f64| {
        let exact = dark_ring_radius(m(big_r), m(lambda), k).unwrap().value();
        let approx = paraxial_dark_ring_radius(m(big_r), m(lambda), k)
            .unwrap()
            .value();
        ((approx - exact) / exact).abs()
    };
    let e1 = rel(0.1);
    let e2 = rel(1.0);
    let e3 = rel(10.0);
    assert!(e1 > e2 && e2 > e3, "{e1} {e2} {e3}");
    // Order check: each factor 10 in R reduces the error by about 10 (linear in λ/R).
    assert!((e1 / e2 / 10.0 - 1.0).abs() < 0.2, "ratio {}", e1 / e2);
    assert!((e2 / e3 / 10.0 - 1.0).abs() < 0.2, "ratio {}", e2 / e3);
}

#[test]
fn newton_gap_is_zero_at_the_contact_point_and_intensity_is_dark_there() {
    let zero = dark_ring_radius(m(1.0), m(550e-9), 0).unwrap();
    assert!(zero.value() < 1e-15);
    assert!(two_beam_intensity(m(0.0), m(550e-9)).unwrap() < 1e-20);
}

#[test]
fn newton_two_beam_intensity_is_bright_at_half_wave_gaps() {
    // 2d = (m + ½)λ is the maximum of sin²(2πd/λ) = 1.
    let lambda = 550e-9;
    let d = 0.75 * lambda;
    assert!((two_beam_intensity(m(d), m(lambda)).unwrap() - 1.0).abs() < 1e-12);
}

// ---------------------------------------------------------------------------
// Moire
// ---------------------------------------------------------------------------

#[test]
fn moire_beat_frequency_is_found_below_the_fundamentals() {
    // Gratings of period 1.0 µm and 1.1 µm. Beat |1/1.0 − 1/1.1| = 0.0909 cycles/µm.
    let p1 = m(1.0e-6);
    let p2 = m(1.1e-6);
    let f1 = spatial_frequency(p1).unwrap();
    let f2 = spatial_frequency(p2).unwrap();
    let beat = moire_frequency(f1, f2).value();
    assert!((beat - 0.090_909e6).abs() < 1.0, "analytic beat {beat}");

    // Sample the product at 0.1 µm pitch over N = 2048 points (204.8 µm, bin 4.9e-3 cycles/µm).
    let dx = 0.1e-6;
    for &n in &[2048usize, 1024] {
        let samples: Vec<f64> = (0..n)
            .map(|i| product_transmission(m(i as f64 * dx), p1, p2))
            .collect();
        // The band excludes the fundamentals (1 and 0.909 cycles/µm) and their sum.
        let found = dominant_frequency(
            &samples,
            m(dx),
            InverseLength::new(0.01e6),
            InverseLength::new(0.5e6),
        )
        .unwrap()
        .value();
        let bin = 1.0 / (n as f64 * dx);
        assert!(
            (found - beat).abs() <= 1.01 * bin,
            "N={n}: found {found} vs {beat}, bin {bin}"
        );
    }
}

#[test]
fn moire_fundamental_aliases_when_sampled_by_the_pixel_grid() {
    // Pixel pitch q = 0.7 µm: the fundamental 1/µm folds to |1 − round(0.7)/0.7| = 0.4286 cycles/µm.
    let q = m(0.7e-6);
    let folded = alias_frequency(InverseLength::new(1.0e6), q)
        .unwrap()
        .value();
    let expected_folded: f64 = (1.0f64 - 1.0 / 0.7).abs() * 1e6;
    assert!((folded - expected_folded).abs() < 1.0, "folded {folded}");

    // The product sampled at q has its fundamental at the folded frequency.
    let p1 = m(1.0e-6);
    let p2 = m(1.1e-6);
    let dx = 0.7e-6;
    let n = 2048;
    let samples: Vec<f64> = (0..n)
        .map(|i| product_transmission(m(i as f64 * dx), p1, p2))
        .collect();
    let found = dominant_frequency(
        &samples,
        m(dx),
        InverseLength::new(0.40e6),
        InverseLength::new(0.45e6),
    )
    .unwrap()
    .value();
    let bin = 1.0 / (n as f64 * dx);
    assert!(
        (found - folded).abs() <= 1.01 * bin,
        "found {found} vs folded {folded}"
    );
}

// ---------------------------------------------------------------------------
// Speckle
// ---------------------------------------------------------------------------

fn speckle_samples(rng: &Rng, count: u32, scatterers: u32) -> Vec<f64> {
    (0..count)
        .map(|pixel| speckle_intensity(rng, pixel, 0, scatterers).unwrap())
        .collect()
}

#[test]
fn speckle_intensity_is_exponentially_distributed() {
    let rng = Rng::new(20261223, 7);
    let count = 20_000u32;
    let values = speckle_samples(&rng, count, 80);
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    // Standard errors: mean 1/√M, variance ≈ √(8/M). Use 5σ.
    assert!((mean - 1.0).abs() < 5.0 / n.sqrt(), "mean {mean}");
    assert!((var - 1.0).abs() < 5.0 * (8.0 / n).sqrt(), "variance {var}");
    assert!((contrast(&values).unwrap() - 1.0).abs() < 0.03);

    // Kolmogorov–Smirnov distance to 1 − exp(−x).
    let mut sorted = values.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let mut d: f64 = 0.0;
    for (i, x) in sorted.iter().enumerate() {
        let cdf = 1.0 - (-x).exp();
        let hi = (i + 1) as f64 / n - cdf;
        let lo = cdf - i as f64 / n;
        d = d.max(hi.abs()).max(lo.abs());
    }
    assert!(d < 0.02, "KS distance {d}");
}

#[test]
fn averaging_independent_patterns_lowers_the_contrast_as_one_over_root_n() {
    let rng = Rng::new(99, 3);
    for &patterns in &[4u32, 9] {
        let values: Vec<f64> = (0..10_000u32)
            .map(|pixel| averaged_speckle(&rng, pixel, patterns, 60).unwrap())
            .collect();
        let c = contrast(&values).unwrap();
        let expected = 1.0 / f64::from(patterns).sqrt();
        assert!(
            (c - expected).abs() < 0.02,
            "N={patterns}: contrast {c} vs {expected}"
        );
    }
}

#[test]
fn speckle_is_deterministic_in_the_seed() {
    let a = Rng::new(5, 1);
    let b = Rng::new(5, 1);
    for pixel in 0..50u32 {
        assert_eq!(
            speckle_intensity(&a, pixel, 2, 30).unwrap(),
            speckle_intensity(&b, pixel, 2, 30).unwrap()
        );
    }
}

/// Exact intensity autocorrelation of a random-phase aperture of `na` samples in an
/// `m`-point far-field grid, averaged over `reps` realizations, at lag `delta`.
/// The analytic value is `|D(Δ)|² / N_a²` with the Dirichlet kernel `D`,
/// whose first zero is at `Δ = M / N_a` (grain size λL/D).
fn intensity_correlation(rng: &Rng, na: usize, big_m: usize, reps: u32, delta: usize) -> f64 {
    let mut acc = 0.0;
    let mut count = 0.0;
    for rep in 0..reps {
        let phases: Vec<f64> = (0..na)
            .map(|n| 2.0 * PI * rng.uniform_f64(rep, n as u32, 0))
            .collect();
        let field = |k: usize| {
            let mut re = 0.0;
            let mut im = 0.0;
            for (n, ph) in phases.iter().enumerate() {
                let arg = ph - 2.0 * PI * (k * n) as f64 / big_m as f64;
                re += arg.cos();
                im += arg.sin();
            }
            re * re + im * im
        };
        let intensities: Vec<f64> = (0..big_m).map(field).collect();
        let mean = intensities.iter().sum::<f64>() / big_m as f64;
        for k in 0..big_m {
            acc += intensities[k] * intensities[(k + delta) % big_m] / (mean * mean);
            count += 1.0;
        }
    }
    acc / count - 1.0
}

#[test]
fn speckle_grain_size_matches_the_dirichlet_kernel_of_the_aperture() {
    let rng = Rng::new(777, 2);
    let na = 32;
    let big_m = 512;
    // Analytic: for a finite random-phase sum, E[I_k I_{k+Δ}] / ⟨I⟩² − 1 = |D(Δ)|²/N_a² − 1/N_a,
    // with the Dirichlet kernel D(Δ) = Σ_n exp(−2π i Δ n / M). The −1/N_a comes from the
    // term where all four phasors coincide. |D(Δ)|²/N_a² = sin²(π Δ N_a / M)/(N_a sin(π Δ / M))²
    // vanishes first at Δ = M/N_a = 16, the grain size λL/D.
    let analytic = |delta: usize| {
        let x = PI * delta as f64 / big_m as f64;
        let num = (x * na as f64).sin();
        let den = na as f64 * x.sin();
        (num / den).powi(2) - 1.0 / na as f64
    };
    // 1000 realizations: the lags are correlated over ~16 bins, so the statistical error is ~0.005.
    for &delta in &[8usize, 16] {
        let measured = intensity_correlation(&rng, na, big_m, 1000, delta);
        let expected = analytic(delta);
        assert!(
            (measured - expected).abs() < 0.01,
            "Δ={delta}: measured {measured} vs {expected}"
        );
    }
}
