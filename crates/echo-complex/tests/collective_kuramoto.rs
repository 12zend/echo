//! Tests for Kuramoto synchronization (PH-19-008, PH-19-026).
//!
//! Independent references:
//! - K_c = 2/(π g(0)): Lorentzian K_c = 2γ, Gaussian K_c = 2√(2π)σ/π ≈ 1.5958σ;
//! - stationary Lorentzian order parameter r = √(1 − 2γ/K) (Strogatz 2000);
//! - Ott–Antonsen amplitude ODE dr/dt = (K/2)r(1 − r²) − γr integrated
//!   numerically (independent reduced method).

use std::f64::consts::PI;

use echo_complex::collective::kuramoto::{
    FrequencyDistribution, KuramotoError, KuramotoSystem, integrate_ott_antonsen,
    lorentzian_stationary_order,
};
use echo_core::rng::Rng;
use echo_core::units::{Frequency, Time};

#[test]
fn critical_coupling_matches_the_literature_formulas() {
    let gamma = Frequency::new(0.75);
    let lor = FrequencyDistribution::lorentzian(gamma).expect("valid");
    let kc = lor.critical_coupling().expect("kc");
    assert!((kc.value() - 2.0 * 0.75).abs() < 1e-12);

    let sigma = Frequency::new(1.0);
    let gauss = FrequencyDistribution::gaussian(sigma).expect("valid");
    let kc_g = gauss.critical_coupling().expect("kc");
    // K_c = 2 / (π g(0)), g(0) = 1/(√(2π) σ); numerical value 1.5957691216...
    let expected = 2.0 * (2.0 * PI).sqrt() / PI;
    assert!((kc_g.value() - expected).abs() < 1e-12);
    assert!((kc_g.value() - 1.595_769_12).abs() < 1e-6);
    // Scaling with σ.
    let gauss2 = FrequencyDistribution::gaussian(Frequency::new(2.5)).expect("valid");
    assert!((gauss2.critical_coupling().expect("kc").value() - 2.5 * expected).abs() < 1e-12);

    assert_eq!(
        FrequencyDistribution::lorentzian(Frequency::new(0.0)),
        Err(KuramotoError::NonPositiveWidth)
    );
}

#[test]
fn lorentzian_order_parameter_follows_analytic_curve() {
    let gamma = Frequency::new(1.0);
    let dist = FrequencyDistribution::lorentzian(gamma).expect("valid");
    let n = 2000usize;
    let seed_freq = 2024u64;
    let frequencies = dist
        .sample(n, &Rng::new(seed_freq, 1))
        .expect("sample")
        .iter()
        .map(|f| f.value())
        .collect::<Vec<_>>();
    let freqs: Vec<Frequency> = frequencies.iter().map(|&w| Frequency::new(w)).collect();

    // Above critical coupling: K = 4γ, K_c = 2γ, r = √(1 − 2/4) = √0.5.
    let kc = 2.0 * gamma.value();
    let k = 4.0 * gamma.value();
    let mut system = KuramotoSystem::new_random(freqs.clone(), 77).expect("system");
    let dt = Time::new(0.025);
    system
        .integrate(Frequency::new(k), dt, 1600)
        .expect("integrate");
    let r_num = system.order_parameter().value();
    let r_expected = (1.0 - kc / k).sqrt();
    assert!(
        (r_num - r_expected).abs() < 0.05,
        "N-body r = {r_num} vs analytic {r_expected}"
    );
    // Recover K_c from the measured r: K_c = K (1 − r²).
    let kc_measured = k * (1.0 - r_num * r_num);
    let rel = (kc_measured - kc).abs() / kc;
    assert!(rel < 0.10, "measured K_c = {kc_measured} vs 2γ = {kc}");
    // Reduced Ott–Antonsen ODE converges to the same stationary amplitude.
    let r_oa = integrate_ott_antonsen(gamma, Frequency::new(k), 0.1, Time::new(0.01), 2000)
        .expect("OA")
        .value();
    assert!(
        (r_oa - r_expected).abs() < 1e-6,
        "OA r = {r_oa} vs analytic {r_expected}"
    );
    assert!((r_num - r_oa).abs() < 0.05);

    // Below critical coupling: K = 0.5 K_c = γ; no macroscopic order survives.
    let mut below = KuramotoSystem::new_random(freqs, 77).expect("system");
    below
        .integrate(Frequency::new(0.5 * kc), dt, 1600)
        .expect("integrate");
    let r_below = below.order_parameter().value();
    assert!(
        r_below < 0.06,
        "below K_c the order parameter should vanish, got {r_below}"
    );

    // Analytic helper consistent with the same formula.
    assert_eq!(
        lorentzian_stationary_order(gamma, Frequency::new(k))
            .expect("ok")
            .value(),
        r_expected
    );
    assert_eq!(
        lorentzian_stationary_order(gamma, Frequency::new(1.5 * gamma.value()))
            .expect("ok")
            .value(),
        0.0
    );
}

#[test]
fn zero_coupling_gives_finite_size_fluctuation() {
    let n = 4000usize;
    let freqs = vec![Frequency::new(0.0); n];
    let system = KuramotoSystem::new_random(freqs, 99).expect("system");
    let r = system.order_parameter().value();
    // Random phases: E[r] ≈ √π/(2√N) ≈ 0.014 for N = 4000.
    assert!(r > 0.0 && r < 3.0 / (n as f64).sqrt(), "r = {r}");
}

#[test]
fn ott_antonsen_rejects_out_of_range_inputs() {
    let gamma = Frequency::new(1.0);
    assert_eq!(
        integrate_ott_antonsen(gamma, Frequency::new(2.0), 1.2, Time::new(0.1), 1),
        Err(KuramotoError::AmplitudeOutOfRange)
    );
    assert_eq!(
        integrate_ott_antonsen(gamma, Frequency::new(2.0), 0.5, Time::new(0.0), 1),
        Err(KuramotoError::NonPositiveTimeStep)
    );
}

#[test]
fn gaussian_samples_have_expected_width() {
    // The sample standard deviation of 20,000 Box–Muller draws should be close to σ.
    let sigma = Frequency::new(2.0);
    let dist = FrequencyDistribution::gaussian(sigma).expect("valid");
    let samples = dist.sample(20_000, &Rng::new(5, 7)).expect("sample");
    let n = samples.len() as f64;
    let mean: f64 = samples.iter().map(|f| f.value()).sum::<f64>() / n;
    let var: f64 = samples
        .iter()
        .map(|f| {
            let d = f.value() - mean;
            d * d
        })
        .sum::<f64>()
        / (n - 1.0);
    assert!(mean.abs() < 0.1, "sample mean {mean}");
    assert!((var.sqrt() - 2.0).abs() < 0.08, "sample std {}", var.sqrt());
}
