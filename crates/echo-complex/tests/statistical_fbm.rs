//! Acceptance tests for fBm spectral synthesis: variance scaling exponent.

use echo_complex::statistical::selfsim::{fbm_spectral_synthesis, structure_function};
use echo_core::units::Dimensionless;

fn log_log_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let lx = x.ln();
        let ly = y.ln();
        sx += lx;
        sy += ly;
        sxx += lx * lx;
        sxy += lx * ly;
    }
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

fn averaged_structure_function(h: f64, n: usize, lags: &[usize], seeds: &[u64]) -> Vec<(f64, f64)> {
    let mut sums = vec![0.0_f64; lags.len()];
    for &seed in seeds {
        let field = fbm_spectral_synthesis(n, Dimensionless::new(h), seed).unwrap();
        for (j, &lag) in lags.iter().enumerate() {
            sums[j] += structure_function(&field, lag).unwrap().into_scalar();
        }
    }
    lags.iter()
        .zip(sums)
        .map(|(&lag, s)| (lag as f64, s / seeds.len() as f64))
        .collect()
}

fn measured_exponent(h: f64, seeds: &[u64]) -> (f64, Vec<(f64, f64)>) {
    let n = 65_536;
    let lags = [16_usize, 32, 64, 128, 256, 512];
    let samples = averaged_structure_function(h, n, &lags, seeds);
    let xs: Vec<f64> = samples.iter().map(|&(h_lag, _)| h_lag).collect();
    let ys: Vec<f64> = samples.iter().map(|&(_, v)| v).collect();
    let slope = log_log_slope(&xs, &ys);
    (slope / 2.0, samples)
}

#[test]
fn fbm_structure_function_scales_with_hurst_exponent() {
    let seeds: Vec<u64> = (0..16).map(|i| 11 + i * 37).collect();
    for &h in &[0.3_f64, 0.7] {
        let (h_measured, samples) = measured_exponent(h, &seeds);
        println!("H={h}: measured H={h_measured:.4}, S2(h)={samples:?}");
        assert!(
            (h_measured - h).abs() < 0.02,
            "H={h}: measured {h_measured}"
        );
    }
}

#[test]
fn brownian_limit_matches_linear_variance() {
    // At H = 1/2 the increments are those of Brownian motion, so the
    // structure function is S_2(h) = h for lags well below the lattice size.
    let n = 65_536;
    let seeds: Vec<u64> = (0..16).map(|i| 101 + i * 53).collect();
    let lags = [4_usize, 8, 16, 32];
    let samples = averaged_structure_function(0.5, n, &lags, &seeds);
    let xs: Vec<f64> = samples.iter().map(|&(h, _)| h).collect();
    let ys: Vec<f64> = samples.iter().map(|&(_, v)| v).collect();
    let h_measured = log_log_slope(&xs, &ys) / 2.0;
    println!("H=0.5: measured H={h_measured:.4}, S2(h)={samples:?}");
    assert!((h_measured - 0.5).abs() < 0.02, "measured {h_measured}");
    for (lag, value) in samples {
        let rel = (value - lag).abs() / lag;
        assert!(rel < 0.02, "lag {lag}: S2={value}, rel={rel}");
    }
}

#[test]
fn synthesis_rejects_invalid_parameters() {
    assert!(fbm_spectral_synthesis(1000, Dimensionless::new(0.5), 1).is_err());
    assert!(fbm_spectral_synthesis(1024, Dimensionless::new(0.0), 1).is_err());
    assert!(fbm_spectral_synthesis(1024, Dimensionless::new(1.0), 1).is_err());
    assert!(structure_function(&[1.0, 2.0], 0).is_err());
}
