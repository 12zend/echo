//! Tests for dead-time losses (PH-20-014, T-0235).
//!
//! Closed forms are the standard non-paralyzable and paralyzable expressions;
//! the Monte Carlo check compares Poisson event-list counts against the
//! analytic expected count within 5 standard errors of the replicate mean.
//!
//! Terms: PH-20-014

use echo_core::rng::Rng;
use echo_core::units::{Frequency, Time};
use echo_observer::measurement::deadtime::{
    DeadTimeModel, filter_events, monte_carlo_count, monte_carlo_rate, observed_rate,
};

fn freq(x: f64) -> Frequency {
    Frequency::new(x)
}

fn time(x: f64) -> Time {
    Time::new(x)
}

#[test]
fn closed_forms_and_limits() {
    let tau = 1.0e-3;
    for &n in &[0.0, 200.0, 1000.0, 3000.0, 10_000.0] {
        let x = n * tau;
        let nonpar = observed_rate(freq(n), time(tau), DeadTimeModel::NonParalyzable)
            .unwrap()
            .value();
        let par = observed_rate(freq(n), time(tau), DeadTimeModel::Paralyzable)
            .unwrap()
            .value();
        let want_nonpar = n / (1.0 + x);
        let want_par = n * (-x).exp();
        assert!((nonpar - want_nonpar).abs() <= 1e-12 * want_nonpar.max(1.0));
        assert!((par - want_par).abs() <= 1e-12 * want_par.max(1.0));
    }

    // Low-rate limit: both models give m -> n.
    let n = 100.0;
    let small_tau = 1.0e-8; // n tau = 1e-6
    for model in [DeadTimeModel::NonParalyzable, DeadTimeModel::Paralyzable] {
        let m = observed_rate(freq(n), time(small_tau), model)
            .unwrap()
            .value();
        assert!((m - n).abs() / n < 2e-6, "{model:?}: m={m} vs n={n}");
    }

    // High-rate asymptotes: non-paralyzable saturates at 1/tau; paralyzable
    // peaks at n = 1/tau with m = 1/(e tau) and then decreases.
    let huge = 1.0e7;
    let m_nonpar = observed_rate(freq(huge), time(tau), DeadTimeModel::NonParalyzable)
        .unwrap()
        .value();
    assert!((m_nonpar - 1.0 / tau).abs() / (1.0 / tau) < 2e-4);

    let peaked = observed_rate(freq(1.0 / tau), time(tau), DeadTimeModel::Paralyzable)
        .unwrap()
        .value();
    let want_peak = 1.0 / (std::f64::consts::E * tau);
    assert!((peaked - want_peak).abs() < 1e-12 * want_peak);
    let lower = observed_rate(freq(3.0 / tau), time(tau), DeadTimeModel::Paralyzable)
        .unwrap()
        .value();
    let higher_n = observed_rate(freq(5.0 / tau), time(tau), DeadTimeModel::Paralyzable)
        .unwrap()
        .value();
    assert!(
        lower > higher_n,
        "paralyzable rate should fall past n tau = 1"
    );
}

#[test]
fn event_filter_distinguishes_the_two_models() {
    let arrivals: Vec<Time> = [0.0, 0.5, 0.9, 1.5, 1.9, 3.0]
        .into_iter()
        .map(time)
        .collect();
    let tau = time(1.0);

    let nonpar = filter_events(&arrivals, tau, DeadTimeModel::NonParalyzable).unwrap();
    let detected_nonpar: Vec<f64> = nonpar.iter().map(|t| t.value()).collect();
    assert_eq!(detected_nonpar, vec![0.0, 1.5, 3.0]);

    let par = filter_events(&arrivals, tau, DeadTimeModel::Paralyzable).unwrap();
    let detected_par: Vec<f64> = par.iter().map(|t| t.value()).collect();
    assert_eq!(detected_par, vec![0.0, 3.0]);

    // tau = 0 detects every arrival in both models.
    for model in [DeadTimeModel::NonParalyzable, DeadTimeModel::Paralyzable] {
        let all = filter_events(&arrivals, time(0.0), model).unwrap();
        assert_eq!(all.len(), arrivals.len());
    }
}

#[test]
fn monte_carlo_dead_time_rates_match_closed_forms_within_5_sigma() {
    let tau = 1.0e-3;
    let duration = 1.0;
    let replicates = 300usize;
    // Multiple rates: sub-unity, near the paralyzable peak and above it.
    for &rate in &[500.0, 1000.0, 2000.0] {
        for model in [DeadTimeModel::NonParalyzable, DeadTimeModel::Paralyzable] {
            let expected_rate = observed_rate(freq(rate), time(tau), model).unwrap().value();
            let expected_count = expected_rate * duration;
            let mut counts = Vec::with_capacity(replicates);
            for rep in 0..replicates {
                let rng = Rng::new(1000 + rep as u64, 7);
                let count =
                    monte_carlo_count(rng, freq(rate), time(tau), model, time(duration)).unwrap();
                counts.push(count as f64);
            }
            let mean = counts.iter().sum::<f64>() / replicates as f64;
            let variance =
                counts.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / (replicates as f64 - 1.0);
            let se = (variance / replicates as f64).sqrt();
            let z = (mean - expected_count).abs() / se;
            println!(
                "{model:?} rate {rate}: mean {mean:.2} vs analytic {expected_count:.2}, z={z:.2}"
            );
            assert!(
                z <= 5.0,
                "{model:?} rate {rate}: mean {mean} vs analytic {expected_count} ({z:.2} sigma)"
            );
        }
    }

    // monte_carlo_rate is count / duration.
    let count = monte_carlo_count(
        Rng::new(42, 3),
        freq(800.0),
        time(tau),
        DeadTimeModel::NonParalyzable,
        time(duration),
    )
    .unwrap();
    let rate = monte_carlo_rate(
        Rng::new(42, 3),
        freq(800.0),
        time(tau),
        DeadTimeModel::NonParalyzable,
        time(duration),
    )
    .unwrap();
    assert_eq!(rate.value(), count as f64 / duration);
}

#[test]
fn invalid_dead_time_inputs_are_rejected() {
    assert!(observed_rate(freq(-1.0), time(1e-3), DeadTimeModel::NonParalyzable).is_err());
    assert!(observed_rate(freq(100.0), time(-1e-3), DeadTimeModel::Paralyzable).is_err());
    assert!(observed_rate(freq(f64::NAN), time(1e-3), DeadTimeModel::NonParalyzable).is_err());
    let arrivals = [time(0.0), time(0.0)];
    assert!(filter_events(&arrivals, time(1.0), DeadTimeModel::NonParalyzable).is_err());
    let reversed = [time(1.0), time(0.5)];
    assert!(filter_events(&reversed, time(1.0), DeadTimeModel::Paralyzable).is_err());
    assert!(filter_events(&[time(0.0)], time(-1.0), DeadTimeModel::Paralyzable).is_err());
    assert!(
        monte_carlo_count(
            Rng::new(1, 0),
            freq(100.0),
            time(1e-3),
            DeadTimeModel::NonParalyzable,
            time(0.0)
        )
        .is_err()
    );
    assert!(
        monte_carlo_count(
            Rng::new(1, 0),
            freq(1.0e12),
            time(1e-3),
            DeadTimeModel::NonParalyzable,
            time(1.0)
        )
        .is_err()
    );
}
