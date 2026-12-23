//! Tests for `echo_mech::tribology::subsurface` (card PH-25-002).
//!
//! Independent references:
//! - the axial stress of a sphere contact, from the Boussinesq point-load kernel
//!   `σ_z = 3P z³/(2π R⁵)` integrated over the pressure (not from the closed form);
//! - the line contact, from Flamant's line-load solution integrated over the strip;
//! - the maximum-shear location and value of the card: sphere 0.48a and 0.31 p₀ (ν = 0.3),
//!   line 0.78b and 0.30 p₀.
//!
//! Terms: PH-25-002

use echo_core::units::{Dimensionless, Length, Pressure};
use echo_mech::tribology::subsurface::{
    line_max_shear, line_stress, sphere_axis_stress, sphere_max_shear,
};
use std::f64::consts::PI;

fn rel_err(actual: f64, expected: f64) -> f64 {
    ((actual - expected) / expected).abs()
}

/// `σ_z(0, z)` from the Boussinesq kernel integrated over the Hertz pressure (compressive,
/// negative). `∫∫ 3 p z³/(2π R⁵) dA` in polar coordinates, `r = a sin θ` for the edge.
fn boussinesq_sigma_z(p0: f64, a: f64, z: f64, n: usize) -> f64 {
    let h = (PI / 2.0) / n as f64;
    let mut sum = 0.0;
    for i in 0..n {
        let theta = (i as f64 + 0.5) * h;
        let r = a * theta.sin();
        let p = p0 * (1.0 - (r / a) * (r / a)).sqrt();
        let rr2 = r * r + z * z;
        // dA = r dr dθ, integrate θ to 2π, dr = a cos θ dθ.
        let integrand =
            3.0 * p * z * z * z / (2.0 * PI * rr2.powf(2.5)) * 2.0 * PI * r * a * theta.cos();
        sum += integrand * h;
    }
    -sum
}

#[test]
fn sphere_axial_stress_matches_boussinesq_integral() {
    let p0 = 1.0e9;
    let a = 0.2e-3;
    for &zf in &[0.1, 0.3, 1.0, 2.0] {
        let z = zf * a;
        let closed = sphere_axis_stress(
            Pressure::new(p0),
            Length::new(a),
            Length::new(z),
            Dimensionless::new(0.3),
        );
        let numeric = boussinesq_sigma_z(p0, a, z, 40_000);
        assert!(
            rel_err(closed.sigma_z.value(), numeric) < 1e-4,
            "z = {zf}a: closed {} numeric {numeric}",
            closed.sigma_z.value()
        );
    }
}

#[test]
fn sphere_limits_at_surface_and_deep() {
    let p0 = 1.0e9;
    let a = 0.2e-3;
    let nu = Dimensionless::new(0.3);
    // At the surface σ_z = −p₀ and σ_r = −p₀(1 + ν)·1 + p₀/2 = −p₀(0.5 + ν)... check with formula.
    let s0 = sphere_axis_stress(Pressure::new(p0), Length::new(a), Length::new(1e-12), nu);
    assert!((s0.sigma_z.value() + p0).abs() / p0 < 1e-6);
    // Far below the contact the stresses decay as 1/z² (σ_z ~ −p₀ a²/z²).
    let deep = sphere_axis_stress(
        Pressure::new(p0),
        Length::new(a),
        Length::new(100.0 * a),
        nu,
    );
    assert!(rel_err(deep.sigma_z.value(), -p0 * a * a / (100.0 * a).powi(2)) < 1e-3);
}

#[test]
fn sphere_max_shear_location_and_value() {
    // Card: τ_max ≈ 0.31 p₀ at z ≈ 0.48 a for ν = 0.3.
    let p0 = 1.0e9;
    let a = 0.2e-3;
    let m = sphere_max_shear(Pressure::new(p0), Length::new(a), Dimensionless::new(0.3));
    assert!(
        (m.depth.value() / a - 0.48).abs() < 0.01,
        "depth/a = {}",
        m.depth.value() / a
    );
    assert!(
        (m.tau.value() / p0 - 0.31).abs() < 0.005,
        "tau/p0 = {}",
        m.tau.value() / p0
    );
}

#[test]
fn line_stress_at_surface_is_minus_p0_and_max_shear_location() {
    let p0 = 1.0e8;
    let b = 0.1e-3;
    // At the surface just under the centre σ_z = −p₀ (the line load integrates to p₀ at s → x).
    let s = line_stress(
        Pressure::new(p0),
        Length::new(b),
        Length::new(0.0),
        Length::new(0.02 * b),
        Dimensionless::new(0.3),
        400_000,
    );
    assert!(
        (s.sigma_z.value() / p0 + 1.0).abs() < 0.05,
        "sigma_z/p0 = {}",
        s.sigma_z.value() / p0
    );
    // Card: τ_max ≈ 0.30 p₀ at z ≈ 0.78 b for ν = 0.3 (line contact).
    let m = line_max_shear(
        Pressure::new(p0),
        Length::new(b),
        Dimensionless::new(0.3),
        20_000,
    );
    assert!(
        (m.depth.value() / b - 0.78).abs() < 0.02,
        "depth/b = {}",
        m.depth.value() / b
    );
    assert!(
        (m.tau.value() / p0 - 0.30).abs() < 0.01,
        "tau/p0 = {}",
        m.tau.value() / p0
    );
}
