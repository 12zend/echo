//! Tests for the simplified Sun (`echo_optmat::emission::sun`).
//!
//! The reference values are independent of the implementation:
//! - the nominal R☉, T_eff and 1 au from `params/astro/sun.toml` (IAU 2015 B3, IAU 2012 B2),
//! - sigma_SB from `params/core/constants.toml` (CODATA 2022 derived value),
//! - the limb-darkening law I(mu)/I(1) = 1 - u (1 - mu) with u = 3/5 (grey Eddington, T0),
//! - the disk integral computed by numerical quadrature, not by the closed form,
//! - the total solar irradiance of 1361 W m^-2 (IAU 2015 B3 nominal S☉^N) and
//!   1360.8 ± 0.5 W m^-2 (Kopp & Lean 2011, GRL 38, L01706, doi:10.1029/2010GL045777).

use std::path::PathBuf;

use echo_core::units::{Dim, Length, Quantity, Temperature};
use echo_optmat::emission::planck::{PlanckConstants, spectral_radiance};
use echo_optmat::emission::sun::SunModel;
use echo_params::{Overrides, ParamSet, Registry};
use typenum::consts::{N3, N4, P1, Z0};

/// Stefan-Boltzmann constant, dimension W m^-2 K^-4 = M T^-3 Θ^-4.
type StefanBoltzmann = Quantity<Dim<Z0, P1, N3, Z0, N4, Z0, Z0>, f64>;

/// Number of Simpson intervals over the disk angle phi in [0, pi/2]. Must be even.
/// The integrand g(cos phi) sin phi cos phi is smooth, so this is far more than enough.
const SIMPSON_PHI_N: usize = 1000;
/// Wavelength integration limits and Simpson intervals in ln(lambda), as in the Planck test.
const LAMBDA_MIN: f64 = 1.0e-8;
const LAMBDA_MAX: f64 = 1.0;
const SIMPSON_LAMBDA_N: usize = 40_000;

fn default_params() -> ParamSet {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../params");
    Registry::load_dir(&root)
        .expect("params/ must load")
        .with_overrides(&Overrides::new())
        .expect("empty overrides are valid")
}

fn simpson_weight(i: usize, n: usize) -> f64 {
    if i == 0 || i == n {
        1.0
    } else if i % 2 == 1 {
        4.0
    } else {
        2.0
    }
}

/// Quadrature nodes over the projected disk, as `(mu, w)` with
/// `integral over disk of f dA = 2 pi R^2 * sum_i w_i f(mu_i)`.
///
/// Uses r/R = sin(phi), so mu = cos(phi) and dA = 2 pi R^2 sin(phi) cos(phi) dphi.
fn disk_nodes() -> Vec<(f64, f64)> {
    let h = (std::f64::consts::FRAC_PI_2) / SIMPSON_PHI_N as f64;
    (0..=SIMPSON_PHI_N)
        .map(|i| {
            let phi = i as f64 * h;
            let w = simpson_weight(i, SIMPSON_PHI_N) * h / 3.0 * phi.sin() * phi.cos();
            (phi.cos(), w)
        })
        .collect()
}

/// Mean of `f(mu)` over the projected disk, normalised by the disk area pi R^2.
fn disk_mean(nodes: &[(f64, f64)], f: impl Fn(f64) -> f64) -> f64 {
    2.0 * nodes.iter().map(|&(mu, w)| w * f(mu)).sum::<f64>()
}

#[test]
fn nominal_values_are_read_from_params() {
    let params = default_params();
    let sun = SunModel::from_params(&params).expect("astro.sun.* must load");
    assert_eq!(sun.radius.value(), 6.957e8);
    assert_eq!(sun.t_eff.value(), 5772.0);
    let au = params
        .get::<Length>("astro.au")
        .expect("astro.au has unit m");
    assert_eq!(au.value(), 149_597_870_700.0);
}

#[test]
fn centre_to_limb_ratio_is_one_minus_u() {
    let params = default_params();
    let constants = PlanckConstants::from_params(&params).unwrap();
    let sun = SunModel::from_params(&params).unwrap();
    let lambda = Length::new(550.0e-9);

    let centre = sun.disk_spectral_radiance(&constants, lambda, 1.0).value();
    let limb = sun.disk_spectral_radiance(&constants, lambda, 0.0).value();
    let half = sun.disk_spectral_radiance(&constants, lambda, 0.5).value();

    // u = 3/5 for the grey Eddington law I(mu)/I(1) = (2 + 3 mu)/5.
    let u = 0.6;
    assert!((limb / centre - (1.0 - u)).abs() < 1e-12);
    // The linear law at mu = 1/2 gives 1 - u (1 - 1/2).
    assert!((half / centre - (1.0 - u * 0.5)).abs() < 1e-12);
}

#[test]
fn disk_average_equals_planck_radiance() {
    let params = default_params();
    let constants = PlanckConstants::from_params(&params).unwrap();
    let sun = SunModel::from_params(&params).unwrap();
    let nodes = disk_nodes();

    for nm in [400.0, 550.0, 700.0] {
        let lambda = Length::new(nm * 1e-9);
        let mean = disk_mean(&nodes, |mu| {
            sun.disk_spectral_radiance(&constants, lambda, mu).value()
        });
        let planck = spectral_radiance(&constants, lambda, sun.t_eff).value();
        let rel = (mean - planck).abs() / planck;
        assert!(rel < 1e-10, "disk mean vs Planck at {nm} nm: rel = {rel:e}");
    }
}

#[test]
fn irradiance_at_one_au_matches_stefan_boltzmann_and_tsi() {
    let params = default_params();
    let constants = PlanckConstants::from_params(&params).unwrap();
    let sun = SunModel::from_params(&params).unwrap();
    let au = params.get::<Length>("astro.au").unwrap().value();
    let sigma = params
        .get::<StefanBoltzmann>("const.sigma_SB")
        .expect("const.sigma_SB has unit W m^-2 K^-4")
        .value();
    let t: Temperature = sun.t_eff;
    let r = sun.radius.value();

    // Irradiance at distance d: E = (1/d^2) * integral over lambda of the disk integral of L_lambda dA.
    let nodes = disk_nodes();
    let s0 = LAMBDA_MIN.ln();
    let s1 = LAMBDA_MAX.ln();
    let step = (s1 - s0) / SIMPSON_LAMBDA_N as f64;
    let integrand = |s: f64| {
        let lambda = s.exp();
        let disk = disk_mean(&nodes, |mu| {
            sun.disk_spectral_radiance(&constants, Length::new(lambda), mu)
                .value()
        });
        // disk_mean is (1/pi R^2) * integral over disk; convert to the area integral.
        disk * std::f64::consts::PI * r * r * lambda
    };
    let mut sum = integrand(s0) + integrand(s1);
    for i in 1..SIMPSON_LAMBDA_N {
        let s = s0 + i as f64 * step;
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * integrand(s);
    }
    let irradiance = sum * step / 3.0 / (au * au);

    let closed = sigma * t.value().powi(4) * (r / au).powi(2);
    let rel = (irradiance - closed).abs() / closed;
    assert!(
        rel < 1e-6,
        "E(1 au) = {irradiance} vs sigma T^4 (R/au)^2 = {closed}: rel = {rel:e}"
    );

    // Nominal S☉^N = 1361 W m^-2 (IAU 2015 B3), within 0.5 %.
    assert!(
        (irradiance - 1361.0).abs() / 1361.0 < 0.005,
        "E = {irradiance}"
    );
    // Observed TSI 1360.8 ± 0.5 W m^-2 (Kopp & Lean 2011), within 0.5 %.
    assert!(
        (irradiance - 1360.8).abs() / 1360.8 < 0.005,
        "E = {irradiance}"
    );
}
