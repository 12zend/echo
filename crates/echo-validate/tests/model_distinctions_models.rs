//! Model tests of T-0417 (model_distinctions).

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Length, Temperature, Time};
use echo_validate::model_distinctions::{
    Approximation, Classification, Declaration, FidelityGoal, ModelLayer, Origin,
    RadiationConstants, Scope, curie_weiss_exact, curie_weiss_mean_field, fit_power_law,
    integrate_pendulum, linear_interpolate, logistic_map, max_midpoint_interpolation_error,
    pendulum_period_exact, pendulum_period_small_angle, period_from_zero_crossing,
    planck_exitance_numeric, planck_spectral_radiance, quantize_render,
    rayleigh_jeans_spectral_radiance, stefan_boltzmann_constant, wien_spectral_radiance,
};

#[test]
fn layers_and_approximations_are_complete_and_validated() {
    assert_eq!(ModelLayer::ALL.len(), 6);
    let names: Vec<&str> = ModelLayer::ALL.iter().map(|l| l.name()).collect();
    assert_eq!(
        names,
        vec![
            "phenomenon",
            "law",
            "math_model",
            "numerical_model",
            "render_model",
            "perception_model"
        ]
    );
    assert!(Approximation::new("a", "", 0.1, Origin::FirstPrinciples).is_err());
    assert!(Approximation::new("a", "sin x ~ x", f64::NAN, Origin::Phenomenological).is_err());
    assert!(Approximation::new("a", "sin x ~ x", -1.0, Origin::MeanField).is_err());
    let a = Approximation::new("a", "sin x ~ x", 0.005, Origin::FirstPrinciples).unwrap();
    assert_eq!(a.origin, Origin::FirstPrinciples);
}

#[test]
fn declarations_require_a_scope() {
    assert!(Declaration::new(FidelityGoal::Complete, Vec::new()).is_err());
    assert!(Declaration::new(FidelityGoal::Perceptual, vec![" "]).is_err());
    let d = Declaration::new(FidelityGoal::Physical, vec!["pendulum angle"]).unwrap();
    assert_eq!(d.scope_len(), 1);
    assert_eq!(d.goal, FidelityGoal::Physical);
}

#[test]
fn scope_includes_endpoints_and_flags_extrapolation() {
    let scope = Scope::new("angle", 0.0, 0.3).unwrap();
    assert_eq!(scope.classify(0.0).unwrap(), Classification::Interior);
    assert_eq!(scope.classify(0.3).unwrap(), Classification::Interior);
    assert_eq!(scope.classify(1e-12).unwrap(), Classification::Interior);
    assert_eq!(
        scope.classify(0.300_001).unwrap(),
        Classification::Extrapolated
    );
    assert_eq!(
        scope.classify(-1e-12).unwrap(),
        Classification::Extrapolated
    );
    assert!(scope.classify(f64::NAN).is_err());
    assert!(Scope::new("x", 1.0, 1.0).is_err());
}

#[test]
fn pendulum_layers_agree_in_the_documented_limits() {
    let l = Length::new(1.0);
    let g = Acceleration::new(9.80665);
    let small = pendulum_period_small_angle(l, g).unwrap().value();
    let exact = pendulum_period_exact(l, g, 0.8).unwrap().value();
    assert!(exact > small);
    // Small-angle limit.
    let tiny = pendulum_period_exact(l, g, 1e-4).unwrap().value();
    assert!((tiny / small - 1.0).abs() < 1e-8);
    // Leading correction a^2/16.
    let a = 0.005f64;
    let tc = pendulum_period_exact(l, g, a).unwrap().value();
    let coeff = (tc / small - 1.0) / (a * a);
    assert!((coeff - 1.0 / 16.0).abs() < 1e-6);
    // Integration from rest matches the elliptic period.
    let dt = Time::new(small / 2000.0);
    let path = integrate_pendulum(l, g, 0.5, dt, 5000).unwrap();
    let period = period_from_zero_crossing(&path).unwrap();
    let reference = pendulum_period_exact(l, g, 0.5).unwrap().value();
    assert!((period / reference - 1.0).abs() < 5e-4);
    // Invalid inputs are rejected.
    assert!(pendulum_period_exact(l, g, std::f64::consts::PI).is_err());
    assert!(pendulum_period_exact(Length::new(0.0), g, 0.5).is_err());
}

#[test]
fn quantization_and_radiation_models_match_independent_values() {
    assert!(quantize_render(-0.1, 256).is_err());
    assert!((quantize_render(0.5, 256).unwrap() - 0.5).abs() <= 1.0 / 510.0);
    let c = RadiationConstants::new(6.626_070_15e-34, 299_792_458.0, 1.380_649e-23).unwrap();
    let t = Temperature::new(5772.0);
    let lambda = Length::new(500e-9);
    let p = planck_spectral_radiance(lambda, t, &c).unwrap();
    let w = wien_spectral_radiance(lambda, t, &c).unwrap();
    let rj = rayleigh_jeans_spectral_radiance(lambda, t, &c).unwrap();
    let x = c.plank_h * c.speed_of_light / (lambda.value() * c.boltzmann * t.value());
    assert!(((p - w) / p - (-x).exp()).abs() < 1e-9);
    assert!(((rj - p) / p - (x.exp_m1() / x - 1.0)).abs() < 1e-9);
    // The x-integral of the Planck law equals sigma T^4.
    let sigma = stefan_boltzmann_constant(&c);
    let expected = sigma * t.value().powi(4);
    let numeric = planck_exitance_numeric(t, &c).unwrap();
    assert!((numeric / expected - 1.0).abs() < 1e-7);
    // Power-law fit recovers an exact exponent.
    let xs: Vec<f64> = (1..=6).map(|i| i as f64).collect();
    let ys: Vec<f64> = xs.iter().map(|x| 2.5 * x.powi(4)).collect();
    let (p, amp) = fit_power_law(&xs, &ys).unwrap();
    assert!((p - 4.0).abs() < 1e-12);
    assert!((amp - 2.5).abs() < 1e-10);
}

#[test]
fn mean_field_and_stochastic_models_have_the_expected_limits() {
    // Independent spins: exact magnetisation tanh(beta h).
    let h = 0.2f64;
    let m = curie_weiss_exact(32, 0.0, h).unwrap();
    assert!((m - h.tanh()).abs() < 1e-12);
    // Mean-field consistency.
    let j = 1.5f64;
    let mf = curie_weiss_mean_field(j, 0.15).unwrap();
    assert!(mf > 0.0);
    assert!(((j * mf + 0.15).tanh() - mf).abs() < 1e-12);
    assert!(curie_weiss_mean_field(1.0, 0.15).unwrap() > 0.6);
    // Logistic map: r = 4 stays in [0, 1], r = 2 converges to 1/2.
    let traj = logistic_map(0.3, 4.0, 200).unwrap();
    assert!(traj.iter().all(|&x| (0.0..=1.0).contains(&x)));
    let calm = logistic_map(0.3, 2.0, 200).unwrap();
    assert!((calm[200] - 0.5).abs() < 1e-9);
    // Same seed, same walk.
    let a = echo_validate::model_distinctions::random_walk_final(Rng::new(9, 0), 50).unwrap();
    let b = echo_validate::model_distinctions::random_walk_final(Rng::new(9, 0), 50).unwrap();
    assert_eq!(a, b);
}

#[test]
fn interpolation_is_exact_on_linear_data_and_orders_quadratically() {
    let xs = [0.0, 1.0, 2.0];
    let ys = [1.0, 3.0, 5.0];
    let (v, c) = linear_interpolate(&xs, &ys, 0.5).unwrap();
    assert!((v - 2.0).abs() < 1e-12);
    assert_eq!(c, Classification::Interior);
    let (v, c) = linear_interpolate(&xs, &ys, 2.5).unwrap();
    assert!((v - 6.0).abs() < 1e-12);
    assert_eq!(c, Classification::Extrapolated);
    let f = |x: f64| Ok(x.sin());
    let e1 = max_midpoint_interpolation_error(f, 0.0, 1.0, 8).unwrap();
    let e2 = max_midpoint_interpolation_error(f, 0.0, 1.0, 16).unwrap();
    let ratio = e1 / e2;
    assert!((ratio - 4.0).abs() < 0.2, "ratio {ratio}");
}
