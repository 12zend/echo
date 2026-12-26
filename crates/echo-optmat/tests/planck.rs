//! Tests for Planck's law (`echo_optmat::emission::planck`).
//!
//! The reference values are independent of the implementation:
//! - sigma_SB from `params/core/constants.toml` (CODATA 2022 derived value),
//! - the Wien displacement constant b = 2.897771955e-3 m K
//!   (CODATA 2018 / 2022 table; derived from the exact SI 2019 constants),
//! - the closed-form integral of Planck's law, 2 pi^5 k^4 T^4 / (15 h^3 c^2).

use std::f64::consts::PI;
use std::path::PathBuf;

use echo_core::units::{Dim, Length, Quantity, Temperature};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_params::{Overrides, ParamSet, Registry};
use typenum::consts::{N3, N4, P1, Z0};

/// Stefan-Boltzmann constant, dimension W m^-2 K^-4 = M T^-3 Θ^-4.
type StefanBoltzmann = Quantity<Dim<Z0, P1, N3, Z0, N4, Z0, Z0>, f64>;

/// Wien's displacement constant b = lambda_max * T (m K).
const WIEN_B: f64 = 2.897_771_955e-3;

/// Lower and upper limits of the wavelength integration (m).
/// At 10 nm the Wien tail is below exp(-200) for T <= 5772 K. At 1 m the
/// Rayleigh-Jeans tail is below 1e-14 relative to sigma T^4 / pi.
const LAMBDA_MIN: f64 = 1.0e-8;
const LAMBDA_MAX: f64 = 1.0;
/// Number of Simpson intervals in ln(lambda). Must be even.
const SIMPSON_N: usize = 40_000;

fn registry() -> Registry {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params");
    Registry::load_dir(&root).expect("params/ must load")
}

fn default_params() -> ParamSet {
    registry()
        .with_overrides(&Overrides::new())
        .expect("empty overrides are valid")
}

/// Integral of B_lambda over wavelength (W sr^-1 m^-2), computed by Simpson's rule in s = ln(lambda).
///
/// dlambda = lambda ds, so the integrand is B_lambda(lambda) * lambda.
fn total_radiance(constants: &PlanckConstants, temperature: f64) -> f64 {
    let s0 = LAMBDA_MIN.ln();
    let s1 = LAMBDA_MAX.ln();
    let step = (s1 - s0) / SIMPSON_N as f64;
    let integrand = |s: f64| {
        let lambda = s.exp();
        let radiance = spectral_radiance(
            constants,
            Length::new(lambda),
            Temperature::new(temperature),
        );
        radiance.value() * lambda
    };

    let mut sum = integrand(s0) + integrand(s1);
    for i in 1..SIMPSON_N {
        let weight = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += weight * integrand(s0 + i as f64 * step);
    }
    sum * step / 3.0
}

/// Peak wavelength of B_lambda at temperature `temperature` (m).
/// Golden-section search in s = ln(lambda). B_lambda is unimodal in lambda, so
/// the search is valid on a bracket that contains the peak.
fn peak_wavelength(constants: &PlanckConstants, temperature: f64) -> f64 {
    let objective = |s: f64| {
        spectral_radiance(
            constants,
            Length::new(s.exp()),
            Temperature::new(temperature),
        )
        .value()
    };

    let inv_phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut a = (1.0e-8_f64).ln();
    let mut b = (1.0e-2_f64).ln();
    for _ in 0..300 {
        let c = b - inv_phi * (b - a);
        let d = a + inv_phi * (b - a);
        if objective(c) > objective(d) {
            b = d;
        } else {
            a = c;
        }
    }
    (0.5 * (a + b)).exp()
}

fn relative_error(actual: f64, expected: f64) -> f64 {
    ((actual - expected) / expected).abs()
}

#[test]
fn integral_times_pi_matches_stefan_boltzmann() {
    let params = default_params();
    let sigma = params
        .get::<StefanBoltzmann>("const.sigma_SB")
        .expect("const.sigma_SB has unit W m^-2 K^-4")
        .value();
    let constants = PlanckConstants::from_params(&params).expect("constants");

    for temperature in [300.0, 1000.0, 5772.0] {
        let integrated = PI * total_radiance(&constants, temperature);
        let expected = sigma * temperature.powi(4);
        let error = relative_error(integrated, expected);
        assert!(
            error < 1e-6,
            "T = {temperature} K: pi * integral = {integrated:e}, sigma T^4 = {expected:e}, rel err = {error:e}"
        );
    }
}

#[test]
fn wien_displacement_law_peak() {
    let params = default_params();
    let constants = PlanckConstants::from_params(&params).expect("constants");

    for temperature in [300.0, 1000.0, 5772.0] {
        let lambda_max = peak_wavelength(&constants, temperature);
        let product = lambda_max * temperature;
        let error = relative_error(product, WIEN_B);
        assert!(
            error < 1e-6,
            "T = {temperature} K: lambda_max T = {product:e} m K, b = {WIEN_B:e}, rel err = {error:e}"
        );
    }
}

#[test]
fn overriding_planck_constant_changes_radiance_and_scales_sigma_by_inverse_cube() {
    let reg = registry();
    let defaults = default_params();

    let h_default = defaults
        .get::<echo_optmat::emission::planck::Action>("const.h")
        .expect("const.h")
        .value();
    let mut overrides = Overrides::new();
    overrides.set("const.h", 2.0 * h_default);
    let changed = reg.with_overrides(&overrides).expect("2 h is within range");

    // The override is reported as non-default, and the defaults report nothing.
    assert!(defaults.non_default().is_empty());
    // Constants that follow from h (hbar, sigma, ...) are listed too, with their origin.
    let (non_default, derived): (Vec<_>, Vec<_>) = changed
        .non_default()
        .into_iter()
        .partition(|n| n.derived_from.is_empty());
    assert!(derived.iter().any(|n| n.id == "const.sigma_SB"));
    // `derived_from` names only the direct inputs, so follow the declared graph back to h.
    let followers = reg.dependents("const.h");
    assert!(derived.iter().all(|n| followers.contains(&n.id.as_str())));
    assert_eq!(non_default.len(), 1);
    assert_eq!(non_default[0].id, "const.h");

    let c_default = PlanckConstants::from_params(&defaults).expect("default constants");
    let c_changed = PlanckConstants::from_params(&changed).expect("changed constants");
    assert_eq!(c_changed.h.value(), 2.0 * h_default);

    // Pointwise: the radiance at the same (lambda, T) differs.
    let lambda = Length::new(500.0e-9);
    let t = Temperature::new(5772.0);
    let b_default = spectral_radiance(&c_default, lambda, t).value();
    let b_changed = spectral_radiance(&c_changed, lambda, t).value();
    assert!(
        (b_changed - b_default).abs() > 1e-3 * b_default.abs(),
        "radiance did not change: default {b_default:e}, changed {b_changed:e}"
    );

    // Integrated: pi * integral scales as h^-3, so with h doubled it is sigma T^4 / 8.
    let sigma = defaults
        .get::<StefanBoltzmann>("const.sigma_SB")
        .expect("sigma")
        .value();
    for temperature in [1000.0, 5772.0] {
        let integrated = PI * total_radiance(&c_changed, temperature);
        let expected = sigma * temperature.powi(4) / 8.0;
        let error = relative_error(integrated, expected);
        assert!(
            error < 1e-6,
            "T = {temperature} K: pi * integral = {integrated:e}, sigma T^4 / 8 = {expected:e}, rel err = {error:e}"
        );
    }
}
