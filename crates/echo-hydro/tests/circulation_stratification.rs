//! Density stratification tests (T-0286, PH-10-011, PH-10-005).
//!
//! Independent references:
//! - The card's worked example: `|dS/dz| = 0.1 g kg^-1 m^-1`, `beta = 7.6e-4`, gives
//!   `N = 0.02730 rad s^-1` and period `2 pi / N = 230.2 s` (card values, g = 9.81).
//! - `N^2` from the density profile by finite differences of the equation of state, which
//!   is a different path from the closed form `g (alpha dT/dz - beta dS/dz)`.
//! - The sign convention: fresh water over salt is stable, salt over fresh is unstable.
//!
//! The coefficients `alpha` and `beta` used here are test values only. Their sources
//! (TEOS-10) are not verified in this module, so they are not stored as defaults.

use std::f64::consts::PI;

use echo_core::units::{Acceleration, Density, Dimensionless, InverseLength};
use echo_hydro::circulation::stratification::{
    DensityGradient, Stability, TemperatureGradient, ThermalExpansion, buoyancy_frequency_squared,
    linear_eos_buoyancy_squared, stability,
};

const G: f64 = 9.81;
const RHO0: f64 = 1025.0;
const BETA: f64 = 7.6e-4;
const ALPHA: f64 = 2.5e-4; // test value, 1/K, not a default

#[test]
fn card_example_gives_n_0_02730_and_period_230_2_s() {
    // N^2 = g beta |dS/dz| for fresh water over salt (dS/dz < 0 with z up).
    let ds_dz = -0.1; // g kg^-1 per m
    let n2 = linear_eos_buoyancy_squared(
        Acceleration::new(G),
        ThermalExpansion::new(0.0),
        Dimensionless::new(BETA),
        TemperatureGradient::new(0.0),
        InverseLength::new(ds_dz),
    )
    .value();
    let hand = G * BETA * 0.1;
    assert!((n2 - hand).abs() / hand < 1e-14);
    let n = n2.sqrt();
    // card: N = 0.02730 rad s^-1 and period 230.2 s (the card rounds; our value is 230.1 s).
    assert!((n - 0.02730).abs() < 1e-5, "N = {n}");
    let period = 2.0 * PI / n;
    assert!((period - 230.2).abs() < 0.2, "period = {period} s");
}

#[test]
fn closed_form_agrees_with_finite_difference_of_the_equation_of_state() {
    // Density profile rho(z) = rho0 (1 + beta S(z)) with S(z) = S0 + s z, so
    // d rho / dz = rho0 beta s. Finite difference of rho(z) must give N^2 = -g/rho0 drho/dz.
    let s_slope = -0.1; // g kg^-1 per m
    let rho = |z: f64| RHO0 * (1.0 + BETA * (35.0 + s_slope * z));
    let h = 0.5;
    let drho_fd = (rho(10.0 + h) - rho(10.0 - h)) / (2.0 * h);
    let n2_fd = buoyancy_frequency_squared(
        Acceleration::new(G),
        Density::new(RHO0),
        DensityGradient::new(drho_fd),
    )
    .value();
    let n2_closed = linear_eos_buoyancy_squared(
        Acceleration::new(G),
        ThermalExpansion::new(0.0),
        Dimensionless::new(BETA),
        TemperatureGradient::new(0.0),
        InverseLength::new(s_slope),
    )
    .value();
    assert!(
        (n2_fd - n2_closed).abs() / n2_closed.abs() < 1e-10,
        "{n2_fd} vs {n2_closed}"
    );
}

#[test]
fn fresh_over_salt_is_stable_and_salt_over_fresh_is_unstable() {
    // z up. Salinity increasing with height (salt on top) gives dS/dz > 0: unstable.
    let fresh_below_salt = linear_eos_buoyancy_squared(
        Acceleration::new(G),
        ThermalExpansion::new(0.0),
        Dimensionless::new(BETA),
        TemperatureGradient::new(0.0),
        InverseLength::new(-0.1),
    );
    assert_eq!(stability(fresh_below_salt), Stability::Stable);
    let salt_over_fresh = linear_eos_buoyancy_squared(
        Acceleration::new(G),
        ThermalExpansion::new(0.0),
        Dimensionless::new(BETA),
        TemperatureGradient::new(0.0),
        InverseLength::new(0.1),
    );
    assert_eq!(stability(salt_over_fresh), Stability::Unstable);
    let uniform = linear_eos_buoyancy_squared(
        Acceleration::new(G),
        ThermalExpansion::new(ALPHA),
        Dimensionless::new(BETA),
        TemperatureGradient::new(0.0),
        InverseLength::new(0.0),
    );
    assert_eq!(stability(uniform), Stability::Neutral);
}

#[test]
fn warm_water_over_cold_is_stable_and_thermal_and_haline_effects_compete() {
    // Warm on top: T increases with z, dT/dz > 0, so N^2 = g alpha dT/dz > 0.
    let dtdz = TemperatureGradient::new(0.05); // K per m
    let warm_top = linear_eos_buoyancy_squared(
        Acceleration::new(G),
        ThermalExpansion::new(ALPHA),
        Dimensionless::new(BETA),
        dtdz,
        InverseLength::new(0.0),
    );
    assert_eq!(stability(warm_top), Stability::Stable);
    assert!((warm_top.value() - G * ALPHA * 0.05).abs() < 1e-15);
    // Salt gradient of the same sign as the temperature effect cancels it when the
    // density effects balance: g alpha dT/dz = g beta dS/dz.
    let dsdz = InverseLength::new(ALPHA * 0.05 / BETA);
    let balanced = linear_eos_buoyancy_squared(
        Acceleration::new(G),
        ThermalExpansion::new(ALPHA),
        Dimensionless::new(BETA),
        dtdz,
        dsdz,
    );
    assert!(
        balanced.value().abs() < 1e-15,
        "balanced N^2 = {}",
        balanced.value()
    );
}

#[test]
fn buoyancy_frequency_from_density_gradient_has_the_expected_sign() {
    // d rho / dz < 0 (lighter on top) is stable.
    let stable = buoyancy_frequency_squared(
        Acceleration::new(G),
        Density::new(RHO0),
        DensityGradient::new(-1.0e-3),
    );
    assert_eq!(stability(stable), Stability::Stable);
    let unstable = buoyancy_frequency_squared(
        Acceleration::new(G),
        Density::new(RHO0),
        DensityGradient::new(1.0e-3),
    );
    assert_eq!(stability(unstable), Stability::Unstable);
    let n2 = stable.value();
    assert!((n2 - G / RHO0 * 1.0e-3).abs() < 1e-15);
}
