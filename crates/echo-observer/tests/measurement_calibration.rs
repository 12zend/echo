//! Tests for calibration, drift and uncertainty propagation
//! (PH-20-011, PH-20-012, T-0235).
//!
//! The covariance test compares the reported least-squares parameter
//! covariance against an independent Monte Carlo sampling distribution (and
//! against the analytic Gauss-Markov covariance computed here directly), not
//! against another implementation of the fit.
//!
//! Terms: PH-20-011, PH-20-012

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Temperature, Time};
use echo_observer::measurement::calibration::{
    DriftModel, PerTemperature, apply_linear, fit_linear, invert_linear, prediction_std_dev,
};

fn d(x: f64) -> Dimensionless {
    Dimensionless::new(x)
}

fn t(x: f64) -> Time {
    Time::new(x)
}

#[test]
fn exact_linear_data_is_recovered() {
    let xs = [0.0, 1.5, -2.0, 3.0, 0.5];
    let g = 2.5;
    let o = -0.7;
    let xd: Vec<Dimensionless> = xs.iter().map(|&x| d(x)).collect();
    let yd: Vec<Dimensionless> = xs.iter().map(|&x| d(g * x + o)).collect();
    let fit = fit_linear(&xd, &yd).unwrap();
    assert!((fit.calibration.gain.value() - g).abs() < 1e-12);
    assert!((fit.calibration.offset.value() - o).abs() < 1e-12);
    assert!(fit.residuals.iter().all(|r| r.value().abs() < 1e-12));
    assert!(fit.calibration.residual_variance.value() < 1e-24);
    assert!(
        prediction_std_dev(&fit.calibration, d(1.0))
            .unwrap()
            .value()
            < 1e-12
    );

    let y = apply_linear(&fit.calibration, d(2.2)).unwrap().value();
    assert!((y - (g * 2.2 + o)).abs() < 1e-12);
    let x_back = invert_linear(&fit.calibration, d(y)).unwrap().value();
    assert!((x_back - 2.2).abs() < 1e-12);
}

#[test]
fn residuals_are_orthogonal_and_covariance_is_well_formed() {
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let noise = [0.12, -0.20, 0.07, 0.18, -0.11, -0.03];
    let xd: Vec<Dimensionless> = xs.iter().map(|&x| d(x)).collect();
    let yd: Vec<Dimensionless> = xs
        .iter()
        .zip(noise.iter())
        .map(|(&x, &e)| d(1.4 * x - 0.2 + e))
        .collect();
    let fit = fit_linear(&xd, &yd).unwrap();
    let n = xs.len();
    let x_bar = xs.iter().sum::<f64>() / n as f64;
    let sum_r: f64 = fit.residuals.iter().map(|r| r.value()).sum();
    let sum_xr: f64 = xs
        .iter()
        .zip(fit.residuals.iter())
        .map(|(&x, r)| x * r.value())
        .sum();
    assert!(sum_r.abs() < 1e-12, "sum residuals = {sum_r}");
    assert!(sum_xr.abs() < 1e-12, "sum x*r = {sum_xr}");

    let rss: f64 = fit.residuals.iter().map(|r| r.value().powi(2)).sum();
    let s2 = rss / (n as f64 - 2.0);
    assert!((fit.calibration.residual_variance.value() - s2).abs() < 1e-15);
    let sxx: f64 = xs.iter().map(|&x| (x - x_bar).powi(2)).sum();
    let want_var_gain = s2 / sxx;
    let want_var_offset = s2 * (1.0 / n as f64 + x_bar * x_bar / sxx);
    let want_cov = -s2 * x_bar / sxx;
    assert!((fit.calibration.var_gain.value() - want_var_gain).abs() < 1e-15);
    assert!((fit.calibration.var_offset.value() - want_var_offset).abs() < 1e-15);
    assert!((fit.calibration.cov_offset_gain.value() - want_cov).abs() < 1e-15);
    assert!(fit.calibration.var_gain.value() > 0.0);
    assert!(fit.calibration.var_offset.value() > 0.0);

    // Prediction uncertainty is a quadratic form; minimum near x_bar.
    let su = |x: f64| prediction_std_dev(&fit.calibration, d(x)).unwrap().value();
    assert!(su(x_bar) < su(x_bar + 2.0));
    let want_at_1 = (want_var_offset + 2.0 * want_cov + want_var_gain).sqrt();
    assert!((su(1.0) - want_at_1).abs() < 1e-14);
}

/// Standard normal from the counter-based RNG (test-side Box-Muller).
fn gaussian(rng: Rng, sample: u32) -> f64 {
    let u1 = 1.0 - rng.uniform_f64(0, sample, 0);
    let u2 = rng.uniform_f64(0, sample, 1);
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[test]
fn reported_covariance_matches_monte_carlo_sampling_covariance() {
    let xs = [-3.0, -2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0];
    let n = xs.len();
    let x_bar = xs.iter().sum::<f64>() / n as f64;
    let sxx: f64 = xs.iter().map(|&x| (x - x_bar).powi(2)).sum();
    let g = 1.7;
    let o = -0.4;
    let sigma = 0.6;
    let xd: Vec<Dimensionless> = xs.iter().map(|&x| d(x)).collect();

    let replicates = 6000usize;
    let rng = Rng::new(424_242, 9);
    let mut gains = Vec::with_capacity(replicates);
    let mut offsets = Vec::with_capacity(replicates);
    let mut mean_var_gain = 0.0;
    let mut mean_var_offset = 0.0;
    let mut mean_cov = 0.0;
    for rep in 0..replicates {
        let yd: Vec<Dimensionless> = xs
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let sample = (rep * n + i) as u32;
                d(g * x + o + sigma * gaussian(rng, sample))
            })
            .collect();
        let fit = fit_linear(&xd, &yd).unwrap();
        gains.push(fit.calibration.gain.value());
        offsets.push(fit.calibration.offset.value());
        mean_var_gain += fit.calibration.var_gain.value();
        mean_var_offset += fit.calibration.var_offset.value();
        mean_cov += fit.calibration.cov_offset_gain.value();
    }

    let mean_g = gains.iter().sum::<f64>() / replicates as f64;
    let mean_o = offsets.iter().sum::<f64>() / replicates as f64;
    let emp_var_g =
        gains.iter().map(|v| (v - mean_g).powi(2)).sum::<f64>() / (replicates as f64 - 1.0);
    let emp_var_o =
        offsets.iter().map(|v| (v - mean_o).powi(2)).sum::<f64>() / (replicates as f64 - 1.0);
    let emp_cov = gains
        .iter()
        .zip(offsets.iter())
        .map(|(&gg, &oo)| (gg - mean_g) * (oo - mean_o))
        .sum::<f64>()
        / (replicates as f64 - 1.0);

    // Independent analytic Gauss-Markov covariance C = sigma^2 (X^T X)^{-1}.
    let c_gg = sigma * sigma / sxx;
    let c_oo = sigma * sigma * (1.0 / n as f64 + x_bar * x_bar / sxx);
    let c_go = -sigma * sigma * x_bar / sxx;

    let r = replicates as f64;
    let se_mean_g = (c_gg / r).sqrt();
    let se_mean_o = (c_oo / r).sqrt();
    assert!(
        (mean_g - g).abs() <= 5.0 * se_mean_g,
        "mean gain {mean_g} vs {g}"
    );
    assert!(
        (mean_o - o).abs() <= 5.0 * se_mean_o,
        "mean offset {mean_o} vs {o}"
    );

    println!(
        "calibration MC: Var(g) emp {emp_var_g:.6e} vs {c_gg:.6e}; Var(o) emp {emp_var_o:.6e} vs {c_oo:.6e}; Cov emp {emp_cov:.6e} vs {c_go:.6e}"
    );
    println!(
        "calibration mean reported: Var(g) {:.6e}; Var(o) {:.6e}; Cov {:.6e}",
        mean_var_gain / r,
        mean_var_offset / r,
        mean_cov / r
    );
    // 5-sigma bounds for the empirical sample covariance.
    let tol_var_g = 5.0 * c_gg * (2.0 / (r - 1.0)).sqrt();
    let tol_var_o = 5.0 * c_oo * (2.0 / (r - 1.0)).sqrt();
    let tol_cov = 5.0 * ((c_gg * c_oo + c_go * c_go) / (r - 1.0)).sqrt();
    assert!(
        (emp_var_g - c_gg).abs() <= tol_var_g,
        "empirical Var(g) {emp_var_g} vs analytic {c_gg} (tol {tol_var_g})"
    );
    assert!(
        (emp_var_o - c_oo).abs() <= tol_var_o,
        "empirical Var(o) {emp_var_o} vs analytic {c_oo} (tol {tol_var_o})"
    );
    assert!(
        (emp_cov - c_go).abs() <= tol_cov,
        "empirical Cov(o,g) {emp_cov} vs analytic {c_go} (tol {tol_cov})"
    );

    // The average reported covariance must itself match the analytic covariance.
    let s2_se = sigma * sigma * (2.0 / ((n as f64 - 2.0) * r)).sqrt();
    assert!(
        (mean_var_gain / r - c_gg).abs() <= 5.0 * c_gg * s2_se / (sigma * sigma),
        "mean reported Var(g) {} vs {c_gg}",
        mean_var_gain / r
    );
    assert!(
        (mean_var_offset / r - c_oo).abs() <= 5.0 * c_oo * s2_se / (sigma * sigma),
        "mean reported Var(o) {} vs {c_oo}",
        mean_var_offset / r
    );
    assert!(
        (mean_cov / r - c_go).abs() <= 5.0 * c_go.abs().max(1e-12) * s2_se / (sigma * sigma),
        "mean reported Cov {} vs {c_go}",
        mean_cov / r
    );
}

#[test]
fn drift_linear_relaxation_and_temperature_match_analytic() {
    let temp_ref = Temperature::new(300.0);
    let model = DriftModel::new(d(0.4), d(0.02), d(1.5), temp_ref)
        .unwrap()
        .with_gain_rate(d(0.001))
        .unwrap()
        .with_relaxation(d(0.3), t(0.5))
        .unwrap()
        .with_relaxation(d(-0.1), t(2.0))
        .unwrap()
        .with_temperature_coefficients(PerTemperature::new(-0.01), PerTemperature::new(0.002))
        .unwrap();

    let temp = Temperature::new(305.0);
    for &time in &[0.0, 0.1, 0.5, 2.0, 10.0] {
        let zero = model.zero(t(time), temp).unwrap().value();
        let want_zero = 0.4 + 0.02 * time + 0.3 * (1.0 - (-time / 0.5).exp())
            - 0.1 * (1.0 - (-time / 2.0).exp())
            - 0.01 * (305.0 - 300.0);
        assert!(
            (zero - want_zero).abs() <= 1e-12 * want_zero.abs().max(1.0),
            "t={time}: zero {zero} vs {want_zero}"
        );
        let gain = model.gain(t(time), temp).unwrap().value();
        let want_gain = 1.5 + 0.001 * time + 0.002 * (305.0 - 300.0);
        assert!(
            (gain - want_gain).abs() <= 1e-12 * want_gain.abs().max(1.0),
            "t={time}: gain {gain} vs {want_gain}"
        );
        let reading = model.reading(d(2.5), t(time), temp).unwrap().value();
        assert!((reading - (gain * 2.5 + zero)).abs() < 1e-12);
    }

    // Temperature coefficient ratio (card L3): doubling k_z doubles the zero change.
    let m1 = DriftModel::new(d(0.0), d(0.0), d(1.0), temp_ref)
        .unwrap()
        .with_temperature_coefficients(PerTemperature::new(0.004), PerTemperature::new(0.0))
        .unwrap();
    let m2 = DriftModel::new(d(0.0), d(0.0), d(1.0), temp_ref)
        .unwrap()
        .with_temperature_coefficients(PerTemperature::new(0.008), PerTemperature::new(0.0))
        .unwrap();
    let delta1 = m1.zero(t(0.0), Temperature::new(310.0)).unwrap().value();
    let delta2 = m2.zero(t(0.0), Temperature::new(310.0)).unwrap().value();
    assert!(delta1 != 0.0);
    assert!((delta2 / delta1 - 2.0).abs() < 1e-12);
}

#[test]
fn calibration_residual_grows_with_drift_rate() {
    let temp_ref = Temperature::new(293.15);
    let g = 1.0;
    let a = 0.03;
    let y0 = 0.1;
    let model = DriftModel::new(d(y0), d(a), d(g), temp_ref).unwrap();
    let t_cal = 2.0;
    let ref_inputs = [-2.0, -1.0, 0.0, 1.0, 2.0];
    let xd: Vec<Dimensionless> = ref_inputs.iter().map(|&x| d(x)).collect();
    let yd: Vec<Dimensionless> = ref_inputs
        .iter()
        .map(|&x| model.reading(d(x), t(t_cal), temp_ref).unwrap())
        .collect();
    let cal = fit_linear(&xd, &yd).unwrap().calibration;
    assert!((cal.gain.value() - g).abs() < 1e-12);
    assert!((cal.offset.value() - (y0 + a * t_cal)).abs() < 1e-12);

    let true_input = d(1.3);
    let residual_at_cal = model
        .residual_after_calibration(&cal, true_input, t(t_cal), temp_ref)
        .unwrap()
        .value();
    assert!(residual_at_cal.abs() < 1e-12);

    // Residual is linear in time since calibration with slope a/g.
    let times = [2.0, 3.0, 5.0, 7.0, 9.5];
    let residual: Vec<Dimensionless> = times
        .iter()
        .map(|&time| {
            model
                .residual_after_calibration(&cal, true_input, t(time), temp_ref)
                .unwrap()
        })
        .collect();
    let time_d: Vec<Dimensionless> = times.iter().map(|&time| d(time)).collect();
    let line = fit_linear(&time_d, &residual).unwrap().calibration;
    let want_slope = a / g;
    assert!(
        (line.gain.value() - want_slope).abs() <= 1e-9 * want_slope,
        "residual slope {} vs {want_slope}",
        line.gain.value()
    );
    assert!(
        (line.offset.value() + want_slope * t_cal).abs() < 1e-9,
        "residual line offset {} vs {}",
        line.offset.value(),
        -want_slope * t_cal
    );
}

#[test]
fn invalid_calibration_and_drift_inputs_are_rejected() {
    assert!(fit_linear(&[d(0.0), d(1.0)], &[d(0.0), d(1.0)]).is_err());
    assert!(fit_linear(&[d(0.0), d(1.0), d(2.0)], &[d(0.0), d(1.0)]).is_err());
    assert!(fit_linear(&[d(1.0), d(1.0), d(1.0)], &[d(0.0), d(1.0), d(2.0)]).is_err());
    assert!(fit_linear(&[d(0.0), d(1.0), d(f64::NAN)], &[d(0.0), d(1.0), d(2.0)]).is_err());

    let temp = Temperature::new(300.0);
    assert!(DriftModel::new(d(0.0), d(0.0), d(1.0), temp).is_ok());
    let model = DriftModel::new(d(0.0), d(0.0), d(1.0), temp).unwrap();
    assert!(model.zero(t(-1.0), temp).is_err());
    assert!(model.with_relaxation(d(1.0), t(0.0)).is_err());
    assert!(DriftModel::new(d(f64::INFINITY), d(0.0), d(1.0), temp).is_err());
    let zero_gain = DriftModel::new(d(0.0), d(0.0), d(0.0), temp).unwrap();
    let xs = [d(0.0), d(1.0), d(2.0)];
    let ys: Vec<Dimensionless> = xs
        .iter()
        .map(|&x| zero_gain.reading(x, t(0.0), temp).unwrap())
        .collect();
    let cal = fit_linear(&xs, &ys);
    // Zero gain data still fits as a constant (error from zero spread in y is
    // not required); inversion must reject the zero fitted gain.
    if let Ok(fit) = cal {
        assert!(invert_linear(&fit.calibration, d(1.0)).is_err());
    }
}
