//! Acceptance tests for stochastic processes and SDE integrators.

use echo_complex::statistical::stochastic::{
    gbm_strong_errors, ou_euler_maruyama, wiener_variance,
};
use echo_core::units::Dimensionless;

#[test]
fn wiener_variance_equals_time() {
    let t = 2.0;
    let paths = 60_000;
    let (mean, stderr) = wiener_variance(Dimensionless::new(t), paths, 7).unwrap();
    let mean = mean.into_scalar();
    let stderr = stderr.into_scalar();
    println!("Wiener E[W(2)²]={mean:.4} ± {stderr:.4}, expected {t}");
    assert!(
        (mean - t).abs() <= 3.0 * stderr,
        "mean={mean} stderr={stderr}"
    );
}

#[test]
fn ou_stationary_variance_equals_d_over_gamma() {
    let gamma = 2.0;
    let d = 0.5;
    let dt = 0.02;
    let steps = 600; // T = 12 = 24 relaxation times; gamma*dt = 0.04
    let paths = 20_000;
    let values = ou_euler_maruyama(
        Dimensionless::new(gamma),
        Dimensionless::new(d),
        Dimensionless::new(0.0),
        Dimensionless::new(dt),
        steps,
        paths,
        55,
    )
    .unwrap();
    let mean = values.iter().map(|v| v.into_scalar()).sum::<f64>() / paths as f64;
    let variance = values
        .iter()
        .map(|v| (v.into_scalar() - mean).powi(2))
        .sum::<f64>()
        / (paths as f64 - 1.0);
    let expected = d / gamma;
    let rel = (variance - expected).abs() / expected;
    println!("OU: variance={variance:.5}, D/gamma={expected:.5}, rel={rel:.4}");
    assert!(rel < 0.04, "variance={variance}, expected={expected}");
}

#[test]
fn euler_maruyama_and_milstein_have_strong_orders_half_and_one() {
    let mu = 0.1;
    let sigma = 0.4;
    let time = 1.0;
    let paths = 8000;
    let levels = [8_u32, 16, 32, 64];
    let mut em_errs = Vec::new();
    let mut mi_errs = Vec::new();
    let mut dts = Vec::new();
    for (i, &steps) in levels.iter().enumerate() {
        let errs = gbm_strong_errors(
            Dimensionless::new(mu),
            Dimensionless::new(sigma),
            Dimensionless::new(1.0),
            Dimensionless::new(time),
            steps,
            paths,
            300 + i as u64,
        )
        .unwrap();
        dts.push(time / f64::from(steps));
        em_errs.push(errs.euler_maruyama.into_scalar());
        mi_errs.push(errs.milstein.into_scalar());
    }
    let em_slope = {
        let n = dts.len() as f64;
        let sx: f64 = dts.iter().map(|d| d.ln()).sum();
        let sy: f64 = em_errs.iter().map(|e| e.ln()).sum();
        let sxx: f64 = dts.iter().map(|d| d.ln().powi(2)).sum();
        let sxy: f64 = dts
            .iter()
            .zip(em_errs.iter())
            .map(|(d, e)| d.ln() * e.ln())
            .sum();
        (n * sxy - sx * sy) / (n * sxx - sx * sx)
    };
    let mi_slope = {
        let n = dts.len() as f64;
        let sx: f64 = dts.iter().map(|d| d.ln()).sum();
        let sy: f64 = mi_errs.iter().map(|e| e.ln()).sum();
        let sxx: f64 = dts.iter().map(|d| d.ln().powi(2)).sum();
        let sxy: f64 = dts
            .iter()
            .zip(mi_errs.iter())
            .map(|(d, e)| d.ln() * e.ln())
            .sum();
        (n * sxy - sx * sy) / (n * sxx - sx * sx)
    };
    println!(
        "strong orders: EM={em_slope:.3} (expect 0.5), Milstein={mi_slope:.3} (expect 1.0); EM={em_errs:?} MI={mi_errs:?}"
    );
    assert!((em_slope - 0.5).abs() < 0.1, "EM order {em_slope}");
    assert!((mi_slope - 1.0).abs() < 0.15, "Milstein order {mi_slope}");
}
