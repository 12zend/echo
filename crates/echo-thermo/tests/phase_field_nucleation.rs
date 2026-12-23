//! Classical nucleation theory tests.
//!
//! Expected values come from direct numerical maximization of the free energy
//! `ΔG(r) = 4πγ r² − (4π/3) r³ Δg`, and from the geometry of a spherical cap.
//! They do not reuse the closed-form expressions in the implementation.

use echo_core::units::{Dimensionless, Temperature, Volume};
use echo_thermo::phase_field::nucleation::{
    BOLTZMANN, NucleationError, SurfaceEnergy, critical_radius, driving_force,
    heterogeneous_shape_factor, homogeneous_barrier,
};

/// Free energy of a sphere in a driving force `dg` (J m⁻³), written independently.
fn sphere_free_energy(r: f64, gamma: f64, dg: f64) -> f64 {
    4.0 * std::f64::consts::PI * gamma * r * r - 4.0 / 3.0 * std::f64::consts::PI * r.powi(3) * dg
}

/// Maximum of `ΔG(r)`: coarse scan, then golden-section refinement.
fn numeric_maximum(gamma: f64, dg: f64) -> (f64, f64) {
    let guess = 2.0 * gamma / dg;
    let n = 200_000;
    let mut best_r = 0.0;
    let mut best_e = f64::NEG_INFINITY;
    for i in 1..=n {
        let r = guess * 3.0 * i as f64 / n as f64;
        let e = sphere_free_energy(r, gamma, dg);
        if e > best_e {
            best_e = e;
            best_r = r;
        }
    }
    let h = 3.0 * guess / n as f64;
    let (mut a, mut b) = (best_r - h, best_r + h);
    let phi = (5.0_f64.sqrt() - 1.0) / 2.0;
    for _ in 0..200 {
        let c = b - phi * (b - a);
        let d = a + phi * (b - a);
        if sphere_free_energy(c, gamma, dg) > sphere_free_energy(d, gamma, dg) {
            b = d;
        } else {
            a = c;
        }
    }
    let r = 0.5 * (a + b);
    (r, sphere_free_energy(r, gamma, dg))
}

/// Illustrative inputs for a test only. They are not material defaults.
fn test_inputs() -> (SurfaceEnergy, Volume, Temperature) {
    (
        SurfaceEnergy::new(0.03),
        Volume::new(3.0e-29),
        Temperature::new(250.0),
    )
}

#[test]
fn critical_radius_matches_numerical_maximum_of_free_energy() {
    let (gamma, v_m, t) = test_inputs();
    for ln_s in [0.2_f64, 0.5, 1.0] {
        let dg = driving_force(v_m, t, Dimensionless::new(ln_s)).unwrap();
        let (r_num, _) = numeric_maximum(gamma.value(), dg);
        let r = critical_radius(gamma, v_m, t, Dimensionless::new(ln_s)).unwrap();
        let rel = (r.value() - r_num).abs() / r_num;
        assert!(rel < 1.0e-6, "ln S = {ln_s}: relative error {rel}");
    }
}

#[test]
fn barrier_matches_numerical_maximum_and_one_third_of_surface_term() {
    let (gamma, v_m, t) = test_inputs();
    let ln_s = 0.5;
    let dg = driving_force(v_m, t, Dimensionless::new(ln_s)).unwrap();
    let (r_num, e_num) = numeric_maximum(gamma.value(), dg);
    let barrier = homogeneous_barrier(gamma, v_m, t, Dimensionless::new(ln_s)).unwrap();
    let rel = (barrier.value() - e_num).abs() / e_num;
    assert!(rel < 1.0e-6, "barrier relative error {rel}");
    // At the critical radius the surface term is three times the barrier (ΔG* = A γ / 3).
    let surface = 4.0 * std::f64::consts::PI * r_num * r_num * gamma.value();
    let rel3 = (surface / 3.0 - barrier.value()).abs() / barrier.value();
    assert!(rel3 < 1.0e-6, "one-third rule relative error {rel3}");
}

#[test]
fn scaling_with_supersaturation_is_inverse_and_inverse_square() {
    let (gamma, v_m, t) = test_inputs();
    let r1 = critical_radius(gamma, v_m, t, Dimensionless::new(0.4))
        .unwrap()
        .value();
    let r2 = critical_radius(gamma, v_m, t, Dimensionless::new(0.8))
        .unwrap()
        .value();
    assert!(
        (r1 / r2 - 2.0).abs() < 1.0e-12,
        "r* ∝ 1/ln S violated: {}",
        r1 / r2
    );
    let b1 = homogeneous_barrier(gamma, v_m, t, Dimensionless::new(0.4))
        .unwrap()
        .value();
    let b2 = homogeneous_barrier(gamma, v_m, t, Dimensionless::new(0.8))
        .unwrap()
        .value();
    assert!(
        (b1 / b2 - 4.0).abs() < 1.0e-12,
        "ΔG* ∝ 1/(ln S)² violated: {}",
        b1 / b2
    );
}

#[test]
fn no_driving_force_is_an_error() {
    let (gamma, v_m, t) = test_inputs();
    assert_eq!(
        homogeneous_barrier(gamma, v_m, t, Dimensionless::new(0.0)),
        Err(NucleationError::NoDrivingForce)
    );
}

#[test]
fn heterogeneous_shape_factor_matches_spherical_cap_volume() {
    // Cap of a sphere of radius R with contact angle θ: height h = R(1 − cos θ).
    // Volume by Simpson integration of the disk areas π(2Rz − z²) over z ∈ [0, h].
    for theta_deg in [10.0_f64, 45.0, 90.0, 135.0, 170.0] {
        let theta = theta_deg.to_radians();
        let big_r = 1.0;
        let h = big_r * (1.0 - theta.cos());
        let n = 2000;
        let dz = h / n as f64;
        let area = |z: f64| std::f64::consts::PI * (2.0 * big_r * z - z * z);
        let mut sum = area(0.0) + area(h);
        for i in 1..n {
            let z = i as f64 * dz;
            sum += if i % 2 == 1 {
                4.0 * area(z)
            } else {
                2.0 * area(z)
            };
        }
        let volume = sum * dz / 3.0;
        let full = 4.0 / 3.0 * std::f64::consts::PI * big_r.powi(3);
        let f_num = volume / full;
        let f = heterogeneous_shape_factor(theta).unwrap();
        assert!(
            (f - f_num).abs() < 1.0e-9,
            "θ = {theta_deg} deg: f = {f}, cap ratio = {f_num}"
        );
    }
    assert!(heterogeneous_shape_factor(0.0).unwrap().abs() < 1e-15);
    assert!((heterogeneous_shape_factor(std::f64::consts::PI).unwrap() - 1.0).abs() < 1e-15);
}

#[test]
fn boltzmann_constant_is_the_si_2019_value() {
    assert_eq!(BOLTZMANN, 1.380_649e-23);
}
