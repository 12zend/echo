//! Tests for Allan variance and clock noise processes (PH-20-021, T-0235).
//!
//! - An exact deterministic ramp checks the block averaging and the 1/2 factor.
//! - White frequency noise has the exact expectation sigma_y^2(tau) = rms^2 / m.
//! - Slopes for all five IEC/IEEE power-law processes are measured from
//!   generated series and compared with the theoretical Allan slopes
//!   [-1, -1, -1/2, 0, +1/2].
//!
//! Terms: PH-20-021

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Time};
use echo_observer::measurement::clock::{
    ClockNoiseType, allan_deviation, allan_deviation_at, allan_variance, generate_clock_noise,
};

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

fn variance_slope(points: &[(f64, f64)]) -> f64 {
    let n = points.len() as f64;
    let sx: f64 = points.iter().map(|(x, _)| x.ln()).sum();
    let sy: f64 = points.iter().map(|(_, y)| y.ln()).sum();
    let sxx: f64 = points.iter().map(|(x, _)| x.ln().powi(2)).sum();
    let sxy: f64 = points.iter().map(|(x, y)| x.ln() * y.ln()).sum();
    (n * sxy - sx * sy) / (n * sxx - sx * sx)
}

#[test]
fn deterministic_ramp_and_constant_series() {
    let a = 0.01;
    let series: Vec<Dimensionless> = (0..64).map(|i| d(a * i as f64)).collect();
    for &m in &[1usize, 2, 4, 8, 16] {
        let got = allan_variance(&series, m).unwrap().value();
        let want = 0.5 * (a * m as f64).powi(2);
        assert!(
            (got - want).abs() <= 1e-12 * want,
            "m={m}: variance {got} vs {want}"
        );
    }
    let constant: Vec<Dimensionless> = vec![d(3.0); 16];
    assert_eq!(allan_variance(&constant, 4).unwrap().value(), 0.0);
    assert_eq!(allan_deviation(&constant, 4).unwrap().value(), 0.0);
}

#[test]
fn white_frequency_noise_has_exact_expected_variance() {
    let samples = 16384usize;
    let rms = 2.0;
    let seeds = 16usize;
    for &m in &[4usize, 16, 64, 256] {
        let mut sum = 0.0;
        for seed in 0..seeds {
            let series = generate_clock_noise(
                Rng::new(500 + seed as u64, 3),
                samples,
                ClockNoiseType::WhiteFrequency,
                d(rms),
            )
            .unwrap();
            sum += allan_variance(&series, m).unwrap().value();
        }
        let mean_var = sum / seeds as f64;
        let want = rms * rms / m as f64;
        let rel = (mean_var - want).abs() / want;
        assert!(
            rel < 0.05,
            "m={m}: mean variance {mean_var} vs {want} (rel {rel})"
        );
    }
}

/// Independent finite-band theoretical slope for flicker phase modulation.
///
/// With white phase noise filtered to `1/f` over `[1/N, 1/2]` cycles/sample,
/// the discrete difference has `S_y(f) ~ 4 sin^2(pi f) / f`. The standard
/// Allan variance transfer function is
/// `sin^4(pi f tau) / (pi f tau)^2`. Integrating numerically and fitting the
/// log-log slope gives the expected finite-band slope (slightly shallower than
/// the nominal -1 because of the logarithmic high-frequency term).
fn flicker_phase_finite_band_slope(taus: &[usize], samples: usize) -> f64 {
    let points: Vec<(f64, f64)> = taus
        .iter()
        .map(|&tau_usize| {
            let tau = tau_usize as f64;
            let bins = 4000usize;
            let f_lo = 1.0 / samples as f64;
            let f_hi = 0.5;
            let ratio = f_hi / f_lo;
            let mut integral = 0.0;
            let mut prev_f = f_lo;
            let mut prev_g = 0.0;
            for i in 0..bins {
                let f = f_lo * ratio.powf((i as f64 + 0.5) / bins as f64);
                let x = std::f64::consts::PI * f * tau;
                let w = (x.sin().powi(4)) / (x * x);
                let s_y = 4.0 * (std::f64::consts::PI * f).sin().powi(2) / f;
                let g = s_y * w * f;
                if i > 0 {
                    integral += 0.5 * (g + prev_g) * (f / prev_f).ln();
                }
                prev_f = f;
                prev_g = g;
            }
            (tau, integral)
        })
        .collect();
    variance_slope(&points) * 0.5
}

#[test]
fn all_five_clock_noise_types_have_theoretical_allan_slopes() {
    let samples = 32768usize;
    let seeds = 24usize;
    let taus = [4usize, 8, 16, 32, 64, 128, 256, 512];
    let flicker_phase_theory = flicker_phase_finite_band_slope(&taus, samples);
    for kind in [
        ClockNoiseType::WhitePhase,
        ClockNoiseType::FlickerPhase,
        ClockNoiseType::WhiteFrequency,
        ClockNoiseType::FlickerFrequency,
        ClockNoiseType::RandomWalkFrequency,
    ] {
        let mut sums = vec![0.0f64; taus.len()];
        for seed in 0..seeds {
            let series =
                generate_clock_noise(Rng::new(9000 + seed as u64, 5), samples, kind, d(1.0))
                    .unwrap();
            for (j, &m) in taus.iter().enumerate() {
                sums[j] += allan_variance(&series, m).unwrap().value();
            }
        }
        let points: Vec<(f64, f64)> = taus
            .iter()
            .zip(sums.iter())
            .map(|(&m, &s)| (m as f64, s / seeds as f64))
            .collect();
        let variance_slope = variance_slope(&points);
        let dev_slope = 0.5 * variance_slope;
        let expected = kind.theoretical_allan_slope();
        println!("{kind:?}: deviation slope {dev_slope:.4} (expected {expected})");
        if kind == ClockNoiseType::FlickerPhase {
            // The nominal slope is -1; the finite-band high-frequency term adds
            // a logarithm whose exact slope is computed above independently.
            assert!(
                (dev_slope - flicker_phase_theory).abs() < 0.05,
                "FlickerPhase: measured {dev_slope}, finite-band theory {flicker_phase_theory}"
            );
            assert!(
                (dev_slope - expected).abs() < 0.12,
                "FlickerPhase: measured {dev_slope}, nominal {expected}"
            );
        } else {
            assert!(
                (dev_slope - expected).abs() < 0.06,
                "{kind:?}: measured Allan slope {dev_slope}, expected {expected}"
            );
        }
    }
}

#[test]
fn allan_deviation_at_uses_physical_tau_and_validates_inputs() {
    let series =
        generate_clock_noise(Rng::new(3, 1), 1024, ClockNoiseType::WhiteFrequency, d(1.0)).unwrap();
    let dt = Time::new(0.1);
    let tau = Time::new(0.4);
    let a = allan_deviation_at(&series, dt, tau).unwrap().value();
    let b = allan_deviation(&series, 4).unwrap().value();
    assert_eq!(a, b);
    assert!(allan_deviation_at(&series, dt, Time::new(0.45)).is_err());
    assert!(allan_deviation(&series, 0).is_err());
    assert!(allan_deviation(&series[..6], 4).is_err());
    assert!(
        generate_clock_noise(Rng::new(1, 0), 16, ClockNoiseType::WhiteFrequency, d(1.0)).is_err()
    );
    assert!(
        generate_clock_noise(Rng::new(1, 0), 1024, ClockNoiseType::WhiteFrequency, d(0.0)).is_err()
    );
}
