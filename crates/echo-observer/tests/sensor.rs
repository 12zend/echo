//! Sensor tests (photons to RAW). Expected values come from closed-form
//! Poisson moments, the photon-transfer relation and an analytic integral,
//! not from re-running the implementation.
//!
//! Terms: PH-28-004, PH-20-002, PH-20-004, PH-20-015, PH-28-008

use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_core::units::{Area, Frequency, Length, SpectralRadiance, Time};
use echo_observer::sensor::{
    NoiseSource, Sensor, SensorParams, expected_photoelectrons, read_frame,
};

/// Sample mean and unbiased sample variance.
fn mean_var(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, var)
}

fn base_params() -> SensorParams {
    // Test values only (not a real sensor).
    SensorParams {
        pixel_area: Area::new(1.0e-12),
        exposure: Time::new(0.01),
        dark_rate: Frequency::new(0.0),
        full_well_e: 1.0e6,
        gain_e_per_dn: 2.0,
        read_noise_e_rms: 2.0,
        black_level_dn: 64,
        adc_bits: 14,
    }
}

#[test]
fn poisson_moments_match_theory() {
    // Mean = λ, variance = λ. Var(s²) ≈ (λ + 2λ²)/n for Poisson (μ4 = λ + 3λ²).
    const N: usize = 400_000;
    for (i, &lambda) in [0.5, 5.0, 50.0, 5000.0].iter().enumerate() {
        let mut src = NoiseSource::new(Rng::new(12345, 1), i as u32, 0);
        let xs: Vec<f64> = (0..N).map(|_| src.poisson(lambda) as f64).collect();
        let (mean, var) = mean_var(&xs);
        let n = N as f64;
        let mean_tol = 5.0 * (lambda / n).sqrt();
        let var_tol = 5.0 * ((lambda + 2.0 * lambda * lambda) / n).sqrt();
        assert!(
            (mean - lambda).abs() <= mean_tol,
            "lambda={lambda}: mean {mean} not within {mean_tol} of {lambda}"
        );
        assert!(
            (var - lambda).abs() <= var_tol,
            "lambda={lambda}: variance {var} not within {var_tol} of {lambda}"
        );
    }
}

#[test]
fn poisson_zero_probability_matches_exp_minus_mean() {
    // P(k = 0) = e^{-λ} for λ = 0.5, checked with a binomial 5σ bound.
    const N: usize = 200_000;
    let lambda = 0.5f64;
    let mut src = NoiseSource::new(Rng::new(7, 3), 0, 0);
    let zeros = (0..N).filter(|_| src.poisson(lambda) == 0).count() as f64;
    let p = (-lambda).exp();
    let n = N as f64;
    let tol = 5.0 * (p * (1.0 - p) / n).sqrt();
    assert!((zeros / n - p).abs() <= tol, "P(0) = {} vs {p}", zeros / n);
}

#[test]
fn photon_transfer_variance_matches_theory() {
    // Uniform illumination: Var_DN = mean_DN / g + (σ_read / g)² + 1/12 (rounding).
    // Expected electrons μ = 2000 e⁻, g = 2 e⁻/DN, σ_read = 2 e⁻ rms → mean_DN = 1000.
    const N: usize = 100_000;
    let params = base_params();
    let mu = 2000.0;
    let expected = vec![mu; N];
    let raw = read_frame(&params, &expected, 99, 5).unwrap();
    let dn: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
    let (mean, var) = mean_var(&dn);

    let g = params.gain_e_per_dn;
    let mean_dn_theory = mu / g + f64::from(params.black_level_dn);
    let var_theory = (mu / g) / g + (params.read_noise_e_rms / g).powi(2) + 1.0 / 12.0;

    let n = N as f64;
    let mean_tol = 5.0 * (var_theory / n).sqrt();
    let var_tol = 5.0 * var_theory * (2.0 / n).sqrt();
    assert!(
        (mean - mean_dn_theory).abs() <= mean_tol,
        "mean {mean} vs {mean_dn_theory}"
    );
    assert!(
        (var - var_theory).abs() <= var_tol,
        "variance {var} vs {var_theory}"
    );
}

#[test]
fn saturates_at_full_well_and_clips_at_adc_max() {
    // No read noise: full well 1000 e⁻, gain 1, black 0 → exactly 1000 DN.
    let params = SensorParams {
        full_well_e: 1000.0,
        gain_e_per_dn: 1.0,
        read_noise_e_rms: 0.0,
        black_level_dn: 0,
        adc_bits: 12,
        ..base_params()
    };
    let raw = read_frame(&params, &vec![5000.0; 1000], 1, 0).unwrap();
    assert!(raw.iter().all(|&v| v == 1000), "full-well clamp not exact");

    // Full well 10000 e⁻ exceeds the 12-bit maximum 4095 → ADC clip.
    let params = SensorParams {
        full_well_e: 10_000.0,
        ..params
    };
    let raw = read_frame(&params, &vec![50_000.0; 1000], 1, 0).unwrap();
    assert!(raw.iter().all(|&v| v == 4095), "ADC clip not exact");
}

#[test]
fn same_seed_is_bit_identical_and_different_seed_differs() {
    let params = base_params();
    let expected: Vec<f64> = (0..4096).map(|i| f64::from(i % 97) * 30.0).collect();
    let a = read_frame(&params, &expected, 2026, 9).unwrap();
    let b = read_frame(&params, &expected, 2026, 9).unwrap();
    let c = read_frame(&params, &expected, 2027, 9).unwrap();
    assert_eq!(a, b);
    assert_ne!(a, c);
}

#[test]
fn pixel_result_does_not_depend_on_frame_order() {
    // Pixel i draws from counter (i, 0): reading it alone must equal its value in a frame.
    let params = base_params();
    let expected: Vec<f64> = (0..64).map(|i| 100.0 + f64::from(i)).collect();
    let frame = read_frame(&params, &expected, 42, 1).unwrap();
    let sensor = Sensor::new(params).unwrap();
    let rng = Rng::new(42, 1);
    let mut noise = NoiseSource::new(rng, 17, 0);
    assert_eq!(sensor.read_pixel(expected[17], &mut noise), frame[17]);
}

#[test]
fn invalid_parameters_are_rejected() {
    let bad = SensorParams {
        gain_e_per_dn: 0.0,
        ..base_params()
    };
    assert!(Sensor::new(bad).is_err());
    let bad = SensorParams {
        adc_bits: 17,
        ..base_params()
    };
    assert!(Sensor::new(bad).is_err());
}

#[test]
fn expected_electrons_match_analytic_integral() {
    // E_λ = 1 W m^-2 nm^-1 (constant) over 400–700 nm, QE = 1, A = 1 µm², t = 10 ms.
    // ∫ E_λ λ / (hc) dλ over [λ1, λ2] = E (λ2² − λ1²) / (2 hc) in SI.
    const H: f64 = 6.626_070_15e-34;
    const C: f64 = 299_792_458.0;
    let table: Vec<(Length, SpectralRadiance)> = (400..=700)
        .map(|nm| {
            (
                Length::new(f64::from(nm) * 1e-9),
                SpectralRadiance::from_w_per_sr_m2_nm(1.0),
            )
        })
        .collect();
    let qe = Spectrum::new(&[(Length::new(360e-9), 1.0), (Length::new(830e-9), 1.0)]).unwrap();
    let area = Area::new(1.0e-12);
    let time = Time::new(0.01);

    let got = expected_photoelectrons(&table, &qe, area, time).unwrap();

    let (l1, l2) = (400e-9f64, 700e-9f64);
    let e_si = 1.0e9; // 1 W m^-2 nm^-1 = 1e9 W m^-2 m^-1
    let expected = e_si * (l2 * l2 - l1 * l1) / (2.0 * H * C) * area.value() * time.value();
    assert!(
        ((got - expected) / expected).abs() < 1e-9,
        "got {got}, expected {expected}"
    );
}
