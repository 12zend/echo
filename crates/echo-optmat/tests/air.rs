//! Tests for the Ciddor (1996) moist-air refractive index (`echo_optmat::air`).
//!
//! Reference values are independent of the implementation:
//! - 589 nm, 15 °C, 101 325 Pa, dry air: the card value 1.000277 (ADR-0003, lead-corrected).
//! - Ideal-gas scaling of (n − 1) with pressure for dry air (Z ≈ 1).
//! - Normal dispersion and the sign of the temperature dependence (density).

use echo_core::units::{Length, Pressure, Temperature};
use echo_optmat::air::refractive_index;

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

fn kelvin_from_celsius(t: f64) -> Temperature {
    Temperature::new(t + 273.15)
}

fn pa(x: f64) -> Pressure {
    Pressure::new(x)
}

#[test]
fn standard_conditions_589nm_matches_card_value() {
    // ADR-0003 / cards/s08/PH-08-013.md: n = 1.000277 at 589 nm, 15 °C, 101 325 Pa, dry.
    let n = refractive_index(
        nm(589.0),
        kelvin_from_celsius(15.0),
        pa(101_325.0),
        0.0,
        450.0,
    );
    assert!((n - 1.000_277).abs() < 5e-7, "n = {n}");
}

#[test]
fn dry_air_n_minus_one_scales_with_pressure() {
    // For dry air at fixed T, (n − 1) ∝ p (ideal gas); the compressibility
    // correction is below 1e-3 between 60 and 101 kPa.
    let t = kelvin_from_celsius(20.0);
    let n_lo = refractive_index(nm(633.0), t, pa(60_000.0), 0.0, 450.0);
    let n_hi = refractive_index(nm(633.0), t, pa(101_325.0), 0.0, 450.0);
    let ratio = (n_lo - 1.0) / (n_hi - 1.0);
    let expected = 60_000.0 / 101_325.0;
    assert!(
        ((ratio - expected) / expected).abs() < 1e-3,
        "ratio = {ratio}, expected = {expected}"
    );
}

#[test]
fn refractive_index_decreases_with_wavelength() {
    // Normal dispersion over the stated validity range 300–1700 nm.
    let t = kelvin_from_celsius(20.0);
    let p = pa(101_325.0);
    let lambdas = [300.0, 400.0, 500.0, 633.0, 800.0, 1000.0, 1300.0, 1700.0];
    let ns: Vec<f64> = lambdas
        .iter()
        .map(|&l| refractive_index(nm(l), t, p, 0.0, 450.0))
        .collect();
    for w in ns.windows(2) {
        assert!(w[0] > w[1], "not monotonic: {ns:?}");
    }
}

#[test]
fn refractive_index_decreases_with_temperature_at_fixed_pressure() {
    // Warmer air is less dense, so n decreases with temperature.
    let p = pa(100_000.0);
    let temps = [-40.0, 5.0, 20.0, 50.0, 100.0];
    let ns: Vec<f64> = temps
        .iter()
        .map(|&t| refractive_index(nm(633.0), kelvin_from_celsius(t), p, 0.0, 450.0))
        .collect();
    for w in ns.windows(2) {
        assert!(w[0] > w[1], "not monotonic: {ns:?}");
    }
}

#[test]
fn humidity_effect_is_small_at_visible_wavelength() {
    // Water vapour changes n by only ~1e-6 at 20 °C, 633 nm, 1 atm.
    let t = kelvin_from_celsius(20.0);
    let p = pa(101_325.0);
    let dry = refractive_index(nm(633.0), t, p, 0.0, 450.0);
    let wet = refractive_index(nm(633.0), t, p, 100.0, 450.0);
    assert!((wet - dry).abs() < 2e-6, "dry = {dry}, wet = {wet}");
}
