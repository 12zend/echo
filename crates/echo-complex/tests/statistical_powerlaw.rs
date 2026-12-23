//! Acceptance tests for power-law maximum-likelihood exponent estimation.

use echo_complex::statistical::powerlaw::{mle_alpha, pareto_sample, select_x_min_ks};
use echo_core::units::Dimensionless;

#[test]
fn mle_recovers_synthetic_pareto_exponent() {
    let alpha = 2.5_f64;
    let n = 120_000_usize;
    let samples = pareto_sample(n, Dimensionless::new(alpha), 1.0, 2024).unwrap();
    let fit = mle_alpha(&samples, 1.0).unwrap();
    let est = fit.alpha.into_scalar();
    let se = fit.standard_error.into_scalar();
    let bound = 3.0 * (alpha - 1.0) / (n as f64).sqrt();
    println!("n={n}: alpha_hat={est:.5} (true {alpha}), se={se:.5}, bound={bound:.5}");
    assert!(
        (est - alpha).abs() < bound,
        "alpha_hat={est}, true={alpha}, bound={bound}"
    );
    assert!((se - (alpha - 1.0) / (n as f64).sqrt()).abs() < 0.001);
}

#[test]
fn mle_standard_error_matches_ensemble_spread() {
    let alpha = 2.5_f64;
    let n = 4000_usize;
    let trials = 64;
    let mut estimates = Vec::new();
    for trial in 0..trials {
        let samples =
            pareto_sample(n, Dimensionless::new(alpha), 2.0, 5000 + trial as u64).unwrap();
        let fit = mle_alpha(&samples, 2.0).unwrap();
        estimates.push(fit.alpha.into_scalar());
    }
    let mean = estimates.iter().sum::<f64>() / trials as f64;
    let var = estimates.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (trials as f64 - 1.0);
    let spread = var.sqrt();
    let predicted = (alpha - 1.0) / (n as f64).sqrt();
    let rel = (spread - predicted).abs() / predicted;
    println!("empirical spread={spread:.5}, asymptotic se={predicted:.5}, rel={rel:.3}");
    assert!(rel < 0.25, "spread={spread} predicted={predicted}");
}

#[test]
fn x_min_selection_recovers_cutoff_on_clean_pareto_data() {
    let samples = pareto_sample(6000, Dimensionless::new(2.2), 1.5, 321).unwrap();
    let fit = select_x_min_ks(&samples, 100).unwrap();
    let alpha = fit.alpha.into_scalar();
    println!(
        "selected x_min={:.4} alpha={alpha:.4} ks={:.4}",
        fit.x_min, fit.ks_distance
    );
    assert!((alpha - 2.2).abs() < 0.15, "alpha={alpha}");
    // On a pure Pareto sample the KS minimum can sit above the true cutoff
    // (dropping part of a still-valid tail) but must not fall below it.
    assert!(fit.x_min >= 1.49 && fit.x_min < 3.2, "x_min={}", fit.x_min);
}

#[test]
fn invalid_inputs_return_errors() {
    assert!(mle_alpha(&[], 1.0).is_err());
    assert!(pareto_sample(10, Dimensionless::new(1.0), 1.0, 1).is_err());
    assert!(mle_alpha(&[1.0, 1.0], 1.0).is_err());
}
