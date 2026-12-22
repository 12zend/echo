//! Homogeneous participating medium and Henyey–Greenstein phase function (T-0044).
//!
//! Reference values are independent of the implementation's sampling code:
//! - transmittance: the Beer–Lambert law `exp(−σ_t d)` (closed form);
//! - free paths: the exponential distribution with mean `1/σ_t` (closed form);
//! - the spectral transmittance estimator: its expectation must equal `exp(−σ_t(λ) d)` for
//!   every wavelength, whichever wavelength is the hero;
//! - the Henyey–Greenstein normalisation: a numerical quadrature of `2π∫p(μ)dμ`;
//! - the mean cosine of sampled directions: `g`;
//! - the albedo random walk: the mean number of scatterings before absorption is `ω/(1−ω)`
//!   (geometric distribution), and with `σ_a = 0` the particle count is conserved.
//!
//! Statistics: Monte Carlo means are checked against the reference within 5 standard errors,
//! with the standard error estimated from the sample variance. Seeds are fixed, so the tests
//! are deterministic.
//!
//! Terms: PH-08-093, PH-08-022, PH-08-029

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::spectral::SampledSpectrum;
use echo_core::units::{InverseLength, Length};
use echo_light::volume::{CollisionEvent, HenyeyGreenstein, HomogeneousMedium, MediumError};

/// Builds a medium from sampled coefficients given as plain m⁻¹ values (test convenience).
fn medium_new(
    sigma_a: SampledSpectrum<4>,
    sigma_s: SampledSpectrum<4>,
) -> Result<HomogeneousMedium<4>, MediumError> {
    HomogeneousMedium::new(
        sigma_a.values().map(InverseLength::new),
        sigma_s.values().map(InverseLength::new),
    )
}

const SEED: u64 = 0x5EED_0044;
const SIGMA_TOL_SE: f64 = 5.0;

/// Sample mean and its standard error from the sample variance.
fn mean_and_se(xs: &[f64]) -> (f64, f64) {
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

fn assert_within_se(name: &str, mean: f64, se: f64, reference: f64) {
    let dev = (mean - reference).abs();
    assert!(
        dev <= SIGMA_TOL_SE * se,
        "{name}: mean {mean} vs reference {reference}, |dev| {dev} > 5 se ({se})"
    );
}

/// Four-wavelength medium with distinct extinction per sample, hero index varies by test.
fn medium() -> HomogeneousMedium<4> {
    let sigma_a = SampledSpectrum::new([0.3, 0.1, 0.8, 0.0]);
    let sigma_s = SampledSpectrum::new([0.7, 0.9, 0.2, 1.5]);
    medium_new(sigma_a, sigma_s).expect("valid medium")
}

#[test]
fn transmittance_is_beer_lambert() {
    let m = medium();
    for d in [0.0, 0.25, 1.0, 3.7, 12.0] {
        let t = m.transmittance(Length::new(d));
        for i in 0..4 {
            let sigma_t = m.sigma_t()[i].value();
            let expected = (-sigma_t * d).exp();
            let got = t.values()[i];
            assert!(
                (got - expected).abs() <= 1e-12,
                "d={d} i={i}: got {got}, expected {expected}"
            );
        }
    }
}

#[test]
fn sigma_t_is_sum_of_absorption_and_scattering() {
    let m = medium();
    for i in 0..4 {
        let expected = m.sigma_a()[i].value() + m.sigma_s()[i].value();
        assert_eq!(m.sigma_t()[i].value(), expected);
    }
    assert_eq!(m.sigma_t()[3].value(), 1.5);
}

#[test]
fn free_path_mean_is_inverse_extinction() {
    let m = medium();
    for hero in 0..4 {
        let n = 2_000_000u32;
        let rng = Rng::new(SEED, 1);
        let samples: Vec<f64> = (0..n)
            .map(|k| {
                m.sample_free_path(hero, rng.uniform_f64(0, k, 0))
                    .expect("sigma_t > 0 for this hero")
                    .value()
            })
            .collect();
        let (mean, se) = mean_and_se(&samples);
        assert_within_se(
            &format!("free path, hero {hero}"),
            mean,
            se,
            1.0 / m.sigma_t()[hero].value(),
        );
    }
}

#[test]
fn free_path_is_none_without_extinction() {
    let m = medium_new(SampledSpectrum::splat(0.0), SampledSpectrum::splat(0.0))
        .expect("vacuum-like medium");
    assert!(m.sample_free_path(0, 0.5).is_none());
    assert!(m.sample_collision(0, 0.5, 0.5).is_none());
    // With no extinction the transmittance is one, and the estimate is the analytic value.
    let est = m.transmittance_estimate(0, Length::new(10.0), 0.3);
    assert_eq!(est.values(), &[1.0; 4]);
}

#[test]
fn spectral_transmittance_estimate_is_unbiased_for_every_hero() {
    let m = medium();
    let d = Length::new(1.0);
    let n = 2_000_000u32;
    for hero in 0..4 {
        let rng = Rng::new(SEED, 2 + hero as u32);
        let mut per_lambda: Vec<Vec<f64>> =
            (0..4).map(|_| Vec::with_capacity(n as usize)).collect();
        for k in 0..n {
            let est = m.transmittance_estimate(hero, d, rng.uniform_f64(0, k, 0));
            for (i, col) in per_lambda.iter_mut().enumerate() {
                col.push(est.values()[i]);
            }
        }
        for (i, col) in per_lambda.iter().enumerate() {
            let (mean, se) = mean_and_se(col);
            let reference = (-m.sigma_t()[i].value() * d.value()).exp();
            assert_within_se(&format!("T(λ{i}) with hero {hero}"), mean, se, reference);
        }
    }
}

#[test]
fn henyey_greenstein_is_normalised() {
    // 2π ∫_{-1}^{1} p(μ) dμ = 1, by composite Simpson on a fine grid.
    let steps = 400_000usize;
    for g in [-0.6, 0.0, 0.3, 0.9] {
        let hg = HenyeyGreenstein::new(g).expect("valid g");
        let h = 2.0 / steps as f64;
        let mut sum = 0.0;
        for k in 0..=steps {
            let mu = -1.0 + k as f64 * h;
            let w = match k {
                0 | 400_000 => 1.0,
                _ if k % 2 == 1 => 4.0,
                _ => 2.0,
            };
            sum += w * hg.value(mu);
        }
        let integral = 2.0 * std::f64::consts::PI * sum * h / 3.0;
        assert!((integral - 1.0).abs() < 1e-6, "g={g}: integral {integral}");
    }
}

#[test]
fn henyey_greenstein_sampled_mean_cosine_is_g() {
    let n = 2_000_000u32;
    for g in [-0.4, 0.0, 0.7, 0.95] {
        let hg = HenyeyGreenstein::new(g).expect("valid g");
        let incident = Vec3::new(0.2, -0.4, 0.8944271909999159); // unit vector
        let rng = Rng::new(SEED, 20);
        let cosines: Vec<f64> = (0..n)
            .map(|k| {
                let new_dir = hg.sample_direction(
                    incident,
                    rng.uniform_f64(0, k, 0),
                    rng.uniform_f64(0, k, 1),
                );
                assert!((new_dir.norm() - 1.0).abs() < 1e-9);
                new_dir.dot(incident)
            })
            .collect();
        let (mean, se) = mean_and_se(&cosines);
        assert_within_se(&format!("mean cosine, g={g}"), mean, se, g);
    }
}

#[test]
fn albedo_walk_mean_scatterings_is_geometric() {
    // Infinite medium, hero wavelength 0: σ_t = 1 m⁻¹, ω = σ_s / σ_t.
    for omega in [0.5, 0.8] {
        let m = medium_new(
            SampledSpectrum::new([1.0 - omega, 0.0, 0.0, 0.0]),
            SampledSpectrum::new([omega, 0.0, 0.0, 0.0]),
        )
        .expect("valid medium");
        let rng = Rng::new(SEED, 30);
        let walks = 1_000_000u32;
        let counts: Vec<f64> = (0..walks)
            .map(|p| {
                let mut scatters = 0u32;
                for step in 0.. {
                    let c = m
                        .sample_collision(
                            0,
                            rng.uniform_f64(p, step, 0),
                            rng.uniform_f64(p, step, 1),
                        )
                        .expect("sigma_t > 0");
                    match c.event {
                        CollisionEvent::Scatter => scatters += 1,
                        CollisionEvent::Absorb => break,
                    }
                }
                f64::from(scatters)
            })
            .collect();
        let (mean, se) = mean_and_se(&counts);
        assert_within_se(
            &format!("scatterings, ω={omega}"),
            mean,
            se,
            omega / (1.0 - omega),
        );
    }
}

#[test]
fn walk_without_absorption_conserves_particles() {
    let m = medium_new(
        SampledSpectrum::splat(0.0),
        SampledSpectrum::new([0.4, 1.0, 2.0, 0.5]),
    )
    .expect("non-absorbing medium");
    let rng = Rng::new(SEED, 40);
    let particles = 1000u32;
    let mut alive = 0u32;
    for p in 0..particles {
        let mut survived = true;
        for step in 0..50 {
            let c = m
                .sample_collision(0, rng.uniform_f64(p, step, 0), rng.uniform_f64(p, step, 1))
                .expect("sigma_t > 0");
            if c.event == CollisionEvent::Absorb {
                survived = false;
                break;
            }
        }
        alive += u32::from(survived);
    }
    assert_eq!(alive, particles);
}

#[test]
fn invalid_parameters_are_rejected() {
    let ok = SampledSpectrum::splat(0.1);
    assert!(matches!(
        medium_new(SampledSpectrum::new([0.1, -0.2, 0.1, 0.1]), ok),
        Err(MediumError::InvalidCoefficient { index: 1, .. })
    ));
    assert!(matches!(
        medium_new(ok, SampledSpectrum::new([f64::NAN, 0.1, 0.1, 0.1])),
        Err(MediumError::InvalidCoefficient { index: 0, .. })
    ));
    assert!(HenyeyGreenstein::new(1.0).is_err());
    assert!(HenyeyGreenstein::new(-1.0).is_err());
    assert!(HenyeyGreenstein::new(0.99).is_ok());
}
