//! Acceptance tests for noise-induced phenomena: Kramers rate and SR SNR.

use echo_complex::statistical::noise_induced::{
    bistable_drift, kramers_rate_bistable, stochastic_resonance_snr,
};
use echo_core::units::Dimensionless;

#[test]
fn kramers_bistable_rate_matches_closed_form() {
    let pref = std::f64::consts::SQRT_2 / (2.0 * std::f64::consts::PI);
    for &d in &[0.05_f64, 0.1, 0.2] {
        let rate = kramers_rate_bistable(Dimensionless::new(d))
            .unwrap()
            .into_scalar();
        let expected = pref * (-0.25 / d).exp();
        let rel = (rate - expected).abs() / expected;
        println!("D={d}: rate={rate:.6e}, expected={expected:.6e}, rel={rel:.2e}");
        assert!(rel < 1e-12);
    }
    // Doubling D from 0.05 to 0.1 raises the rate by exp(2.5) ≈ 12.18.
    let r1 = kramers_rate_bistable(Dimensionless::new(0.05))
        .unwrap()
        .into_scalar();
    let r2 = kramers_rate_bistable(Dimensionless::new(0.1))
        .unwrap()
        .into_scalar();
    let ratio = r2 / r1;
    assert!((ratio - 2.5_f64.exp()).abs() / 2.5_f64.exp() < 1e-12);
    assert_eq!(bistable_drift(0.0), 0.0);
    assert!((bistable_drift(1.0)).abs() < 1e-15);
    assert!(kramers_rate_bistable(Dimensionless::new(0.0)).is_err());
}

#[test]
fn stochastic_resonance_snr_is_positive_and_finite() {
    // Small sanity run of the driven bistable Langevin integrator.
    let snr = stochastic_resonance_snr(
        Dimensionless::new(0.1),
        Dimensionless::new(0.1),
        Dimensionless::new(0.1),
        400,
        4,
        8,
        12,
    )
    .unwrap()
    .into_scalar();
    println!("SR SNR sample: {snr:.4}");
    assert!(snr.is_finite() && snr > 0.0);
}
