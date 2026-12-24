//! Johnson–Nyquist noise: the sample variance of the generated thermal voltage
//! equals `4 k_B T R Δf` with `Δf = f_s/2`, the samples are Gaussian, and the
//! generator is deterministic for a seed.
//!
//! Terms: PH-07-069

use echo_core::rng::Rng;
use echo_core::units::{Frequency, Temperature};
use echo_em::circuits::Resistance;
use echo_em::circuits::noise::{johnson_rms, johnson_samples};
use echo_em::plasma::constants::BOLTZMANN;

const N: u32 = 1_000_000;

#[test]
fn sample_variance_equals_four_k_t_r_delta_f() {
    // R = 1 kΩ, T = 300 K, f_s = 2 MHz (band Δf = 1 MHz): σ² = 4 k_B T R Δf = 1.6568 × 10⁻¹¹ V².
    let (r, t, fs) = (1000.0, 300.0, 2e6);
    let rng = Rng::new(0x5EED, 0);
    let x = johnson_samples(
        Resistance::new(r),
        Temperature::new(t),
        Frequency::new(fs),
        &rng,
        N,
    )
    .unwrap();
    let mean = x.iter().map(|v| v.value()).sum::<f64>() / N as f64;
    let var = x.iter().map(|v| (v.value() - mean).powi(2)).sum::<f64>() / N as f64;
    let expected = 4.0 * BOLTZMANN * t * r * (fs / 2.0);
    let rel = (var - expected) / expected;
    // Statistical error of a variance estimate from N samples is √(2/N) ≈ 1.4 × 10⁻³.
    assert!(
        rel.abs() < 5e-3,
        "variance {var:.6e} vs {expected:.6e} (relative {rel:.3e})"
    );
    // The rms matches the closed form for the same band.
    let rms = johnson_rms(
        Resistance::new(r),
        Temperature::new(t),
        Frequency::new(fs / 2.0),
    )
    .unwrap()
    .value();
    assert!((rms * rms - expected).abs() < 1e-12 * expected);
}

#[test]
fn samples_are_gaussian_by_their_fourth_moment() {
    let rng = Rng::new(42, 7);
    let x = johnson_samples(
        Resistance::new(50.0),
        Temperature::new(290.0),
        Frequency::new(1e6),
        &rng,
        N,
    )
    .unwrap();
    let n = N as f64;
    let mean = x.iter().map(|v| v.value()).sum::<f64>() / n;
    let m2 = x.iter().map(|v| (v.value() - mean).powi(2)).sum::<f64>() / n;
    let m4 = x.iter().map(|v| (v.value() - mean).powi(4)).sum::<f64>() / n;
    let kurtosis = m4 / (m2 * m2);
    // A Gaussian has kurtosis 3; its estimator has standard error √(24/N) ≈ 5 × 10⁻³.
    assert!((kurtosis - 3.0).abs() < 0.03, "kurtosis {kurtosis:.4}");
}

#[test]
fn rms_scales_as_the_square_root_of_t_and_r() {
    let f = Frequency::new(1e6);
    let base = johnson_rms(Resistance::new(100.0), Temperature::new(300.0), f)
        .unwrap()
        .value();
    let hot = johnson_rms(Resistance::new(100.0), Temperature::new(1200.0), f)
        .unwrap()
        .value();
    let big = johnson_rms(Resistance::new(400.0), Temperature::new(300.0), f)
        .unwrap()
        .value();
    assert!(((hot / base) - 2.0).abs() < 1e-12);
    assert!(((big / base) - 2.0).abs() < 1e-12);
}

#[test]
fn generator_is_deterministic_and_seed_sensitive() {
    let a = johnson_samples(
        Resistance::new(1e3),
        Temperature::new(300.0),
        Frequency::new(1e6),
        &Rng::new(1, 0),
        1000,
    )
    .unwrap();
    let b = johnson_samples(
        Resistance::new(1e3),
        Temperature::new(300.0),
        Frequency::new(1e6),
        &Rng::new(1, 0),
        1000,
    )
    .unwrap();
    let c = johnson_samples(
        Resistance::new(1e3),
        Temperature::new(300.0),
        Frequency::new(1e6),
        &Rng::new(2, 0),
        1000,
    )
    .unwrap();
    assert_eq!(a, b);
    assert_ne!(a, c);
}
