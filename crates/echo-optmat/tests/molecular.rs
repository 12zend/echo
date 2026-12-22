//! Tests for molecular (Rayleigh) scattering of air (`echo_optmat::molecular`).
//!
//! Reference values come from independent sources:
//! - Number density: ideal gas with the exact SI Boltzmann constant, compared with the card
//!   value 2.547 × 10²⁵ m⁻³ (cards/s08/PH-08-024.md, U.S. Standard Atmosphere 1976 sea level).
//! - Cross section: the dipole form `σ = (8π/3) k⁴ α²` with the Clausius–Mossotti polarizability
//!   `α = (3/(4πN)) (n²−1)/(n²+2)`, which is a different starting point (Rayleigh dipole
//!   scattering) from the `24π³` expression that the implementation uses.
//! - Wavelength dependence: λ⁻⁴ exactly (Rayleigh).
//! - King factor: the algebraic identity with the depolarization ratio.
//!
//! Not yet covered (see the final report of T-0075): comparison with the Bodhaine et al. (1999)
//! table of Rayleigh cross sections, and the optical depth against the literature value.

use echo_core::units::{Length, Pressure, Temperature};
use echo_optmat::air::refractive_index;
use echo_optmat::molecular::number_density;
use echo_optmat::molecular::rayleigh::{cross_section, king_factor};

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

fn kelvin(t: f64) -> Temperature {
    Temperature::new(t)
}

fn pa(x: f64) -> Pressure {
    Pressure::new(x)
}

#[test]
fn sea_level_number_density_matches_card_value() {
    // Standard sea level, 288.15 K, 101 325 Pa. Card: 2.547 × 10²⁵ m⁻³.
    let n = number_density(pa(101_325.0), kelvin(288.15)).value();
    assert!(
        ((n - 2.547e25) / 2.547e25).abs() < 1e-3,
        "N = {n:e}, card value 2.547e25"
    );
}

#[test]
fn number_density_is_ideal_gas() {
    // N ∝ p and N ∝ 1/T (ideal gas, exact in this model).
    let base = number_density(pa(100_000.0), kelvin(300.0)).value();
    let double_p = number_density(pa(200_000.0), kelvin(300.0)).value();
    let double_t = number_density(pa(100_000.0), kelvin(600.0)).value();
    assert!((double_p / base - 2.0).abs() < 1e-14);
    assert!((double_t / base - 0.5).abs() < 1e-14);
}

#[test]
fn cross_section_matches_dipole_form() {
    // σ = (8π/3) k⁴ α², α = (3/(4πN)) (n²−1)/(n²+2). Independent of the 24π³ expression.
    let cases = [
        (400.0, 1.000_3, 2.547e25),
        (550.0, 1.000_29, 2.547e25),
        (700.0, 1.000_28, 2.0e25),
        (300.0, 1.001_0, 1.0e25),
    ];
    for (lambda_nm, n, dens) in cases {
        let lambda = lambda_nm * 1e-9;
        let k = 2.0 * std::f64::consts::PI / lambda;
        let cm = (n * n - 1.0) / (n * n + 2.0);
        let alpha = 3.0 / (4.0 * std::f64::consts::PI * dens) * cm;
        let dipole = 8.0 * std::f64::consts::PI / 3.0 * k.powi(4) * alpha * alpha;
        let sigma = cross_section(
            nm(lambda_nm),
            n,
            echo_optmat::molecular::NumberDensity::new(dens),
            1.0,
        )
        .value();
        assert!(
            ((sigma - dipole) / dipole).abs() < 1e-12,
            "λ = {lambda_nm} nm: 24π³ form {sigma:e}, dipole form {dipole:e}"
        );
    }
}

#[test]
fn cross_section_scales_as_inverse_fourth_power_of_wavelength() {
    // At fixed n and N, σ(400 nm) / σ(800 nm) = 2⁴ exactly.
    let dens = echo_optmat::molecular::NumberDensity::new(2.547e25);
    let s400 = cross_section(nm(400.0), 1.0003, dens, 1.0).value();
    let s800 = cross_section(nm(800.0), 1.0003, dens, 1.0).value();
    assert!(
        ((s400 / s800) - 16.0).abs() < 1e-12,
        "ratio {}",
        s400 / s800
    );
}

#[test]
fn king_factor_identity() {
    // Isotropic molecule: F = 1. ρ = 0.03: F = 6.09 / 5.79 exactly.
    assert!((king_factor(0.0) - 1.0).abs() < 1e-15);
    assert!((king_factor(0.03) - 6.09 / 5.79).abs() < 1e-15);
}

#[test]
#[should_panic]
fn king_factor_rejects_out_of_range_depolarization() {
    let _ = king_factor(6.0 / 7.0);
}

#[test]
fn sea_level_sigma_and_column_consistency() {
    // Both n and N at 288.15 K and 101 325 Pa, 550 nm, dry air (RH 0 %, CO₂ 450 µmol/mol).
    // Consistency check only: the sea-level molecular extinction (N σ) should be about 1.2 × 10⁻⁵ m⁻¹
    // (card PH-08-013 §4 and PH-08-024 §4, both marked 要確認 for the exact digit).
    let t = kelvin(288.15);
    let p = pa(101_325.0);
    let n = refractive_index(nm(550.0), t, p, 0.0, 450.0);
    // King factor of air from ρ ≈ 0.0279 (Bates 1984 as quoted in the card, which says ≈ 0.03,
    // to be confirmed against the primary table). With F = 1 the result is 1.095e-5 m⁻¹, about
    // 5 % below the card value, so the King factor is needed here.
    let dens = number_density(p, t);
    let king = king_factor(0.0279);
    let sigma = cross_section(nm(550.0), n, dens, king).value();
    let extinction = sigma * dens.value();
    assert!(
        ((extinction - 1.2e-5) / 1.2e-5).abs() < 0.05,
        "N σ = {extinction:e} m⁻¹ (card ≈ 1.2e-5, to be confirmed)"
    );
}

#[test]
fn mixing_standard_states_changes_cross_section() {
    // Documents the pitfall in the lead's note: n at 15 °C combined with N at 0 °C changes σ by
    // about 11 % (σ ∝ N⁻², so (288.15/273.15)² − 1), so the consistent pair must be used.
    let lambda = nm(550.0);
    let p = pa(101_325.0);
    let n_15 = refractive_index(lambda, kelvin(288.15), p, 0.0, 450.0);
    let consistent = cross_section(lambda, n_15, number_density(p, kelvin(288.15)), 1.0).value();
    let mixed = cross_section(lambda, n_15, number_density(p, kelvin(273.15)), 1.0).value();
    assert!(((mixed - consistent) / consistent).abs() > 0.03);
}
