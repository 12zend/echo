//! Tests for deterministic 1/f^alpha noise synthesis (PH-20-016, T-0235).
//!
//! The spectral slope is measured with a test-side direct DFT of the time
//! series (independent of the implementation's FFT), averaged over many seeds.
//! The truncation check evaluates bins outside the declared band directly.
//!
//! Terms: PH-20-016

use std::f64::consts::TAU;

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Frequency};
use echo_observer::measurement::noise::{PowerLawNoiseSpec, synthesize_power_law_noise};

const N: usize = 2048;
const FS: f64 = 1.0;

fn spec(alpha: f64) -> PowerLawNoiseSpec {
    let df = FS / N as f64;
    PowerLawNoiseSpec {
        alpha,
        low_cutoff: Frequency::new(2.0 * df),
        high_cutoff: Frequency::new(0.45 * FS),
    }
}

/// Test-side DFT power at integer bin `k` for a real series.
fn dft_power(series: &[Dimensionless], k: usize, cos_table: &[f64], sin_table: &[f64]) -> f64 {
    let mut re = 0.0;
    let mut im = 0.0;
    for (i, v) in series.iter().enumerate() {
        let x = v.value();
        re += x * cos_table[(i * k) % N];
        im -= x * sin_table[(i * k) % N];
    }
    re * re + im * im
}

fn log_log_slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let sx: f64 = points.iter().map(|(x, _)| x.ln()).sum();
    let sy: f64 = points.iter().map(|(_, y)| y.ln()).sum();
    let sxx: f64 = points.iter().map(|(x, _)| x.ln().powi(2)).sum();
    let sxy: f64 = points.iter().map(|(x, y)| x.ln() * y.ln()).sum();
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

#[test]
fn reproducibility_and_exact_rms_and_mean() {
    let rng = Rng::new(123, 45);
    let s = spec(1.0);
    let a =
        synthesize_power_law_noise(rng, N, Frequency::new(FS), s, Dimensionless::new(2.5)).unwrap();
    let b =
        synthesize_power_law_noise(rng, N, Frequency::new(FS), s, Dimensionless::new(2.5)).unwrap();
    assert_eq!(a, b, "same seed/stream must be bit-identical");
    let c = synthesize_power_law_noise(
        Rng::new(124, 45),
        N,
        Frequency::new(FS),
        s,
        Dimensionless::new(2.5),
    )
    .unwrap();
    assert_ne!(a, c, "different seed must change the realization");
    let d = synthesize_power_law_noise(
        Rng::new(123, 46),
        N,
        Frequency::new(FS),
        s,
        Dimensionless::new(2.5),
    )
    .unwrap();
    assert_ne!(a, d, "different stream must change the realization");

    let mean = a.iter().map(|v| v.value()).sum::<f64>() / N as f64;
    let rms = (a.iter().map(|v| v.value().powi(2)).sum::<f64>() / N as f64).sqrt();
    assert!(mean.abs() < 1e-12, "mean {mean}");
    assert!((rms - 2.5).abs() < 1e-12, "rms {rms}");
}

#[test]
fn spectral_slopes_match_alpha_zero_one_two() {
    let cos_table: Vec<f64> = (0..N).map(|i| (TAU * i as f64 / N as f64).cos()).collect();
    let sin_table: Vec<f64> = (0..N).map(|i| (TAU * i as f64 / N as f64).sin()).collect();

    // Geometric grid of bins strictly inside the pass band: [8, 0.4 N].
    let mut bins = Vec::new();
    let counts = 28usize;
    for i in 0..counts {
        let pos = 8.0 * (0.4 * N as f64 / 8.0).powf(i as f64 / (counts - 1) as f64);
        let k = pos.round() as usize;
        if bins.last().copied() != Some(k) {
            bins.push(k);
        }
    }

    let seeds = 128usize;
    for alpha in [0.0, 1.0, 2.0] {
        let s = spec(alpha);
        let mut sums = vec![0.0; bins.len()];
        for seed in 0..seeds {
            let rng = Rng::new(20_000 + seed as u64, 11);
            let series =
                synthesize_power_law_noise(rng, N, Frequency::new(FS), s, Dimensionless::new(1.0))
                    .unwrap();
            for (j, &k) in bins.iter().enumerate() {
                sums[j] += dft_power(&series, k, &cos_table, &sin_table);
            }
        }
        let points: Vec<(f64, f64)> = bins
            .iter()
            .zip(sums.iter())
            .map(|(&k, &p)| (k as f64 * FS / N as f64, p / seeds as f64))
            .collect();
        let slope = log_log_slope(&points);
        println!("noise alpha={alpha}: measured slope {slope:.4}");
        assert!(
            (slope + alpha).abs() < 0.05,
            "alpha={alpha}: measured slope {slope} (expected {})",
            -alpha
        );
    }
}

#[test]
fn band_cutoffs_are_explicit_and_stopband_is_empty() {
    let cos_table: Vec<f64> = (0..N).map(|i| (TAU * i as f64 / N as f64).cos()).collect();
    let sin_table: Vec<f64> = (0..N).map(|i| (TAU * i as f64 / N as f64).sin()).collect();
    let series = synthesize_power_law_noise(
        Rng::new(77, 2),
        N,
        Frequency::new(FS),
        spec(1.0),
        Dimensionless::new(1.0),
    )
    .unwrap();

    // k = 1 is below low_cutoff = 2 df; k = 0.47 N is above high_cutoff = 0.45 fs.
    let stop_low = dft_power(&series, 1, &cos_table, &sin_table);
    let stop_high = dft_power(&series, (0.47 * N as f64) as usize, &cos_table, &sin_table);
    let pass = dft_power(&series, 64, &cos_table, &sin_table);
    assert!(pass > 0.0);
    assert!(
        stop_low < 1e-12 * pass,
        "low stopband power {stop_low} vs {pass}"
    );
    assert!(
        stop_high < 1e-12 * pass,
        "high stopband power {stop_high} vs {pass}"
    );
}

#[test]
fn invalid_noise_parameters_are_rejected() {
    let rng = Rng::new(1, 0);
    let fs = Frequency::new(FS);
    let rms = Dimensionless::new(1.0);
    assert!(synthesize_power_law_noise(rng, 1000, fs, spec(1.0), rms).is_err());
    assert!(synthesize_power_law_noise(rng, 4, fs, spec(1.0), rms).is_err());
    assert!(synthesize_power_law_noise(rng, N, fs, spec(-0.1), rms).is_err());
    assert!(synthesize_power_law_noise(rng, N, fs, spec(2.5), rms).is_err());
    assert!(synthesize_power_law_noise(rng, N, fs, spec(f64::NAN), rms).is_err());
    let bad_band = PowerLawNoiseSpec {
        alpha: 1.0,
        low_cutoff: Frequency::new(0.6),
        high_cutoff: Frequency::new(0.7),
    };
    assert!(synthesize_power_law_noise(rng, N, fs, bad_band, rms).is_err());
    let empty_band = PowerLawNoiseSpec {
        alpha: 1.0,
        low_cutoff: Frequency::new(1e-5),
        high_cutoff: Frequency::new(2e-5),
    };
    assert!(synthesize_power_law_noise(rng, N, fs, empty_band, rms).is_err());
    assert!(synthesize_power_law_noise(rng, N, fs, spec(1.0), Dimensionless::new(0.0)).is_err());
}
