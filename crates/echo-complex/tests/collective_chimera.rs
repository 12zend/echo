//! Tests for chimera states in non-locally coupled phase oscillators (PH-19-033).
//!
//! References:
//! - Exact sum rule at α = 0: summing the equations over i makes the
//!   antisymmetric coupling cancel pairwise, so Σ_i φ_i(t) = Σ_i φ_i(0) + Nωt.
//! - Kuramoto & Battogtokh (2002), Abrams & Strogatz (2004): for a nonlocal
//!   ring with R/N ≈ 0.3 and α slightly below π/2 a chimera with coexisting
//!   coherent (|Z_i| ≈ 1) and incoherent (|Z_i| ≪ 1) domains persists.

use std::f64::consts::PI;

use echo_complex::collective::chimera::{Chimera, ChimeraError, ChimeraParams};
use echo_core::units::{Frequency, Time};

fn params(n: usize, r: usize, alpha: f64, dt: f64) -> ChimeraParams {
    ChimeraParams {
        oscillators: n,
        coupling_radius: r,
        phase_lag: alpha,
        angular_frequency: Frequency::new(1.0),
        dt: Time::new(dt),
    }
}

#[test]
fn rejects_invalid_parameters() {
    let p = ChimeraParams {
        oscillators: 4,
        coupling_radius: 2,
        phase_lag: 0.0,
        angular_frequency: Frequency::new(1.0),
        dt: Time::new(0.1),
    };
    assert_eq!(
        Chimera::new(p, vec![0.0; 4]).unwrap_err(),
        ChimeraError::InvalidCouplingRadius
    );
    let p2 = params(8, 2, 0.0, 0.1);
    assert_eq!(
        Chimera::new(p2, vec![0.0; 7]).unwrap_err(),
        ChimeraError::LengthMismatch
    );
    let c = Chimera::new_random(p2, 1).expect("valid");
    assert_eq!(c.local_order(0), Err(ChimeraError::InvalidLocalRadius));
}

#[test]
fn alpha_zero_conserves_total_phase_advance() {
    let n = 64usize;
    let p = params(n, 16, 0.0, 0.05);
    let mut c = Chimera::new_random(p, 5).expect("state");
    let sum0: f64 = c.phases().iter().sum();
    let steps = 200usize; // T = 10
    c.integrate(steps).expect("integrate");
    let sum1: f64 = c.phases().iter().sum();
    let expected = sum0 + n as f64 * 1.0 * (steps as f64 * 0.05);
    let err = (sum1 - expected).abs();
    assert!(
        err < 1e-8,
        "Σφ = {sum1} vs exact {expected} (abs err {err})"
    );
}

#[test]
fn chimera_has_coexisting_coherent_and_incoherent_domains() {
    let n = 256usize;
    let r_coupling = 80usize;
    let alpha = PI / 2.0 - 0.1;
    let p = params(n, r_coupling, alpha, 0.1);
    let local_radius = 20usize;

    for seed in [11u64, 12u64] {
        let mut c = Chimera::new_random(p, seed).expect("state");
        // Transition time to the stable chimera shape.
        c.integrate(3000).expect("integrate to t=300");
        let first: Vec<f64> = c
            .local_order(local_radius)
            .expect("local order")
            .into_iter()
            .map(|z| z.value())
            .collect();
        // Persist for another 100 time units.
        c.integrate(1000).expect("integrate to t=400");
        let second: Vec<f64> = c
            .local_order(local_radius)
            .expect("local order")
            .into_iter()
            .map(|z| z.value())
            .collect();

        for (label, values) in [("t=300", &first), ("t=400", &second)] {
            let max = values.iter().cloned().fold(f64::MIN, f64::max);
            let min = values.iter().cloned().fold(f64::MAX, f64::min);
            let coherent = values.iter().filter(|&&z| z > 0.9).count() as f64 / n as f64;
            let incoherent = values.iter().filter(|&&z| z < 0.5).count() as f64 / n as f64;
            assert!(
                max > 0.9,
                "seed {seed} {label}: no coherent domain (max |Z| = {max})"
            );
            assert!(
                min < 0.45,
                "seed {seed} {label}: no incoherent domain (min |Z| = {min})"
            );
            assert!(
                coherent > 0.05 && coherent < 0.5,
                "seed {seed} {label}: coherent fraction {coherent}"
            );
            assert!(
                incoherent > 0.03,
                "seed {seed} {label}: incoherent fraction {incoherent}"
            );
        }
        // The spatial pattern is persistent rather than a transient.
        let mean1: f64 = first.iter().sum::<f64>() / n as f64;
        let mean2: f64 = second.iter().sum::<f64>() / n as f64;
        let cov: f64 = first
            .iter()
            .zip(&second)
            .map(|(a, b)| (a - mean1) * (b - mean2))
            .sum();
        let var1: f64 = first.iter().map(|a| (a - mean1).powi(2)).sum();
        let var2: f64 = second.iter().map(|b| (b - mean2).powi(2)).sum();
        let corr = cov / (var1 * var2).sqrt();
        assert!(
            corr > 0.7,
            "seed {seed}: local-order pattern changed too much (corr {corr})"
        );
    }
}

#[test]
fn local_order_is_bounded_and_matches_global_for_whole_ring() {
    // Odd N: radius (N − 1)/2 covers every site exactly once.
    let n = 31usize;
    let p = params(n, 9, 1.4, 0.1);
    let mut c = Chimera::new_random(p, 3).expect("state");
    c.integrate(50).expect("integrate");
    let z = c.local_order((n - 1) / 2).expect("whole ring");
    let g = c.global_order().value();
    for zi in z {
        let v = zi.value();
        assert!((0.0..=1.0 + 1e-12).contains(&v));
        assert!((v - g).abs() < 1e-12);
    }
    assert_eq!(
        c.local_order(n.div_ceil(2)).unwrap_err(),
        ChimeraError::InvalidLocalRadius
    );
}

#[test]
fn rk4_shows_fourth_order_convergence() {
    // Short smooth run at small N; compare against a fine reference.
    let n = 64usize;
    let r = 16usize;
    let alpha = PI / 2.0 - 0.1;
    let duration = 2.0;
    let reference_dt = 0.0125;
    let p_ref = params(n, r, alpha, reference_dt);
    let mut reference = Chimera::new_random(p_ref, 7).expect("state");
    reference
        .integrate((duration / reference_dt).round() as usize)
        .expect("reference");
    let reference_phases = reference.phases().to_vec();

    let mut errors = Vec::new();
    for &dt in &[0.2_f64, 0.1, 0.05] {
        let p = params(n, r, alpha, dt);
        let mut state = Chimera::new_random(p, 7).expect("state");
        state
            .integrate((duration / dt).round() as usize)
            .expect("step");
        let err = state
            .phases()
            .iter()
            .zip(&reference_phases)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        errors.push(err);
    }
    assert!(errors[0] > errors[1] && errors[1] > errors[2]);
    assert!(errors[2] < 1e-3, "error at dt=0.05: {}", errors[2]);
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!(
            (8.0..=24.0).contains(&ratio),
            "expected ~16 error reduction, got {ratio} ({errors:?})"
        );
    }
}

#[test]
fn uniform_state_rotates_at_the_lagged_rate() {
    // With all phases equal every term of the sum is sin(-alpha), so the common rate is
    // omega - (2R + 1)/(2R) sin(alpha). The chimera statistics are symmetric under
    // alpha -> -alpha; this rate is not, and fixes the sign of the lag.
    let (n, r, alpha, dt) = (32usize, 5usize, 0.7_f64, 0.05_f64);
    let mut c = Chimera::new(params(n, r, alpha, dt), vec![0.3; n]).expect("state");
    c.integrate(40).expect("integrate");
    let expected = 0.3 + (1.0 - 11.0 / 10.0 * alpha.sin()) * 2.0;
    for &phi in c.phases() {
        assert!((phi - expected).abs() < 1e-12, "{phi} vs {expected}");
    }
}
