//! Tests for `echo_mech::tribology::gw` (Greenwood–Williamson statistical contact).
//!
//! Reference values are exact for the exponential height density `φ(z) = λ e^(−λz)`:
//!
//! - `∫_d^∞ (z−d) φ dz = e^(−λd)/λ`
//! - `∫_d^∞ (z−d)^(3/2) φ dz = Γ(5/2) e^(−λd)/λ^(3/2)`, with `Γ(5/2) = 3√π/4`
//!
//! so `A_r = π η R A_n e^(−λd)/λ`, `F = (4/3) E* R^(1/2) η A_n Γ(5/2) e^(−λd)/λ^(3/2)`,
//! and the ratio `A_r/F = √(π R λ)/E*` does not depend on `η`, `A_n` or `d`.
//!
//! Terms: PH-25-001

use echo_core::units::{Area, Length, Pressure};
use echo_mech::tribology::gw::{AsperityDensity, GwSurface, gw_contact};
use std::f64::consts::PI;

fn rel_err(actual: f64, expected: f64) -> f64 {
    ((actual - expected) / expected).abs()
}

/// Exponential height density with rate `lambda` (1/m).
fn exponential(lambda: f64) -> impl Fn(f64) -> f64 {
    move |z| {
        if z < 0.0 {
            0.0
        } else {
            lambda * (-lambda * z).exp()
        }
    }
}

/// Gaussian height density with standard deviation `sigma` (m), mean 0.
fn gaussian(sigma: f64) -> impl Fn(f64) -> f64 {
    move |z| (-z * z / (2.0 * sigma * sigma)).exp() / (sigma * (2.0 * PI).sqrt())
}

fn surface(eta: f64, r: f64, e_star: f64, a_n: f64) -> GwSurface {
    GwSurface {
        asperity_density: AsperityDensity::new(eta),
        asperity_radius: Length::new(r),
        reduced_modulus: Pressure::new(e_star),
        nominal_area: Area::new(a_n),
    }
}

const ETA: f64 = 1.0e10; // asperities per m² (1e6 per cm²-like scale, test value only)
const R_S: f64 = 1.0e-5; // 10 µm summit radius, test value only
const E_STAR: f64 = 2.2e11; // test value only
const A_N: f64 = 1.0e-4; // 1 cm²
const LAMBDA: f64 = 2.0e5; // 1/m, so the mean height is 5 µm

#[test]
fn exponential_heights_match_exact_area_and_load() {
    let s = surface(ETA, R_S, E_STAR, A_N);
    let pdf = exponential(LAMBDA);
    for &d in &[0.0, 5.0e-6, 10.0e-6, 20.0e-6] {
        let z_max = d + 60.0 / LAMBDA;
        let c = gw_contact(s, &pdf, Length::new(d), Length::new(z_max), 20_000);
        let e = (-LAMBDA * d).exp();
        let area_exact = PI * ETA * R_S * A_N * e / LAMBDA;
        let gamma_52 = 3.0 * PI.sqrt() / 4.0;
        let load_exact =
            4.0 / 3.0 * E_STAR * R_S.sqrt() * ETA * A_N * gamma_52 * e / LAMBDA.powf(1.5);
        assert!(
            rel_err(c.real_area.value(), area_exact) < 1e-4,
            "area at d={d}"
        );
        assert!(rel_err(c.load.value(), load_exact) < 1e-4, "load at d={d}");
    }
}

#[test]
fn area_to_load_ratio_is_independent_of_separation() {
    // A_r/F = √(π R λ)/E* (exact for the exponential density).
    let s = surface(ETA, R_S, E_STAR, A_N);
    let pdf = exponential(LAMBDA);
    let expected = (PI * R_S * LAMBDA).sqrt() / E_STAR;
    for &d in &[0.0, 3.0e-6, 15.0e-6] {
        let c = gw_contact(
            s,
            &pdf,
            Length::new(d),
            Length::new(d + 60.0 / LAMBDA),
            20_000,
        );
        let ratio = c.real_area.value() / c.load.value();
        assert!(
            rel_err(ratio, expected) < 1e-4,
            "ratio at d={d}: {ratio} vs {expected}"
        );
    }
}

#[test]
fn area_decays_exactly_as_exp_of_separation() {
    // A_r(d + Δ)/A_r(d) = exp(−λΔ) exactly for the exponential density.
    let s = surface(ETA, R_S, E_STAR, A_N);
    let pdf = exponential(LAMBDA);
    let delta = 4.0e-6;
    let a0 = gw_contact(
        s,
        &pdf,
        Length::new(2.0e-6),
        Length::new(2.0e-6 + 60.0 / LAMBDA),
        20_000,
    );
    let a1 = gw_contact(
        s,
        &pdf,
        Length::new(2.0e-6 + delta),
        Length::new(2.0e-6 + delta + 60.0 / LAMBDA),
        20_000,
    );
    let ratio = a1.real_area.value() / a0.real_area.value();
    assert!(rel_err(ratio, (-LAMBDA * delta).exp()) < 1e-4);
}

#[test]
fn scaling_with_density_and_radius() {
    let pdf = exponential(LAMBDA);
    let d = Length::new(4.0e-6);
    let z = Length::new(4.0e-6 + 60.0 / LAMBDA);
    let base = gw_contact(surface(ETA, R_S, E_STAR, A_N), &pdf, d, z, 20_000);
    // Doubling η doubles both A_r and F.
    let twice = gw_contact(surface(2.0 * ETA, R_S, E_STAR, A_N), &pdf, d, z, 20_000);
    assert!(rel_err(twice.real_area.value() / base.real_area.value(), 2.0) < 1e-9);
    assert!(rel_err(twice.load.value() / base.load.value(), 2.0) < 1e-9);
    // Radius × 4: A_r ∝ R (×4), F ∝ R^(1/2) (×2).
    let big_r = gw_contact(surface(ETA, 4.0 * R_S, E_STAR, A_N), &pdf, d, z, 20_000);
    assert!(rel_err(big_r.real_area.value() / base.real_area.value(), 4.0) < 1e-9);
    assert!(rel_err(big_r.load.value() / base.load.value(), 2.0) < 1e-9);
}

#[test]
fn gaussian_heights_converge_and_load_is_nearly_proportional_to_area() {
    let sigma = 5.0e-6; // 5 µm
    let s = surface(ETA, R_S, E_STAR, A_N);
    let pdf = gaussian(sigma);
    let z_max = 9.0 * sigma;
    // Simpson convergence: doubling the panel count changes the result very little.
    // The integrand (z − d)^(3/2) has a kink at z = d, so the observed order is below 4
    // (about 2.5 for the load). The order is estimated from three refinements.
    let d = Length::new(2.0 * sigma);
    let zz = Length::new(z_max);
    let c2 = gw_contact(s, &pdf, d, zz, 2_000);
    let c4 = gw_contact(s, &pdf, d, zz, 4_000);
    let c8 = gw_contact(s, &pdf, d, zz, 8_000);
    let c16 = gw_contact(s, &pdf, d, zz, 16_000);
    let e_a = (c2.load.value() - c4.load.value()).abs();
    let e_b = (c4.load.value() - c8.load.value()).abs();
    let e_c = (c8.load.value() - c16.load.value()).abs();
    let order_1 = (e_a / e_b).log2();
    let order_2 = (e_b / e_c).log2();
    assert!(order_1 > 2.0 && order_2 > 2.0, "orders {order_1} {order_2}");
    assert!(rel_err(c8.load.value(), c16.load.value()) < 1e-6);
    let fine = c16;
    let coarse = c4;
    assert!(rel_err(coarse.real_area.value(), fine.real_area.value()) < 1e-4);
    // The area and load are both positive and the load falls as the separation grows.
    let far = gw_contact(s, &pdf, Length::new(3.0 * sigma), Length::new(z_max), 4_000);
    assert!(far.load.value() < fine.load.value());
    assert!(far.real_area.value() < fine.real_area.value());
    // Measured finding, not an exact law: for a Gaussian density the area-to-load ratio
    // changes by about 13 % between separations 2σ and 3σ (the exponential case is exact).
    // The bound below records the measured behaviour; it is not a claim of proportionality.
    let ratio_2 = fine.real_area.value() / fine.load.value();
    let ratio_3 = far.real_area.value() / far.load.value();
    assert!(
        rel_err(ratio_3, ratio_2) < 0.20,
        "ratio spread {}",
        rel_err(ratio_3, ratio_2)
    );
}
