//! Tests for the Fresnel equations (`echo_optmat::fresnel`).
//!
//! Reference values are closed-form results that do not use the
//! implementation's code path:
//! - normal incidence: R = ((n1 - n2) / (n1 + n2))^2,
//! - Brewster angle theta_B = atan(n2 / n1) with R_p = 0,
//! - critical angle asin(n2 / n1) with total reflection above it,
//! - normal incidence on a conductor: R = ((n - 1)^2 + k^2) / ((n + 1)^2 + k^2),
//! - Snell's law n1 sin(theta_i) = n2 sin(theta_t) for lossless media,
//! - energy conservation R + T = 1 for lossless media.

use std::f64::consts::FRAC_PI_2;

use echo_optmat::fresnel::{
    Complex, ComplexIor, amplitudes, brewster_angle, critical_angle, energy, refracted_cos,
};

const TOL: f64 = 1e-12;

fn deg(d: f64) -> f64 {
    d.to_radians()
}

#[test]
fn normal_incidence_matches_closed_form() {
    for &(n1, n2) in &[(1.0, 1.5), (1.5, 1.0), (1.0, 2.4), (1.33, 1.0)] {
        let e = energy(ComplexIor::real(n1), ComplexIor::real(n2), 0.0);
        let expected = ((n1 - n2) / (n1 + n2)).powi(2);
        assert!(
            (e.reflectance_s - expected).abs() < TOL,
            "R_s at normal incidence ({n1} -> {n2}): {} vs {expected}",
            e.reflectance_s
        );
        assert!(
            (e.reflectance_p - expected).abs() < TOL,
            "R_p at normal incidence ({n1} -> {n2}): {} vs {expected}",
            e.reflectance_p
        );
    }
}

#[test]
fn air_to_glass_is_four_percent_at_normal_incidence() {
    // Textbook value for n = 1.5: R = 0.04 exactly.
    let e = energy(ComplexIor::real(1.0), ComplexIor::real(1.5), 0.0);
    assert!((e.reflectance() - 0.04).abs() < TOL);
}

#[test]
fn normal_incidence_sign_convention_is_born_wolf() {
    // Born & Wolf: r_s(0) = (n1 - n2)/(n1 + n2), r_p(0) = (n2 - n1)/(n2 + n1).
    let (n1, n2) = (1.0, 1.5);
    let a = amplitudes(ComplexIor::real(n1), ComplexIor::real(n2), 0.0);
    let rs = (n1 - n2) / (n1 + n2);
    let rp = (n2 - n1) / (n2 + n1);
    assert!((a.r_s.re - rs).abs() < TOL && a.r_s.im.abs() < TOL);
    assert!((a.r_p.re - rp).abs() < TOL && a.r_p.im.abs() < TOL);
    // Normal-incidence transmission: t = 2 n1 / (n1 + n2) for s, and 2 n1 / (n1 + n2) for p.
    let ts = 2.0 * n1 / (n1 + n2);
    assert!((a.t_s.re - ts).abs() < TOL && a.t_s.im.abs() < TOL);
    assert!((a.t_p.re - ts).abs() < TOL && a.t_p.im.abs() < TOL);
}

#[test]
fn brewster_angle_zeroes_p_reflectance() {
    for &(n1, n2) in &[(1.0, 1.5), (1.5, 1.0), (1.0, 1.33)] {
        let theta_b = brewster_angle(n1, n2);
        assert!((theta_b - (n2 / n1).atan()).abs() < TOL);
        let e = energy(ComplexIor::real(n1), ComplexIor::real(n2), theta_b);
        assert!(
            e.reflectance_p < 1e-15,
            "R_p at Brewster angle ({n1} -> {n2}) = {}",
            e.reflectance_p
        );
        // s-polarization is still reflected at Brewster's angle.
        assert!(e.reflectance_s > 0.0);
    }
}

#[test]
fn total_internal_reflection_above_critical_angle() {
    let (n1, n2) = (1.5, 1.0);
    let theta_c = critical_angle(n1, n2).expect("n1 > n2 has a critical angle");
    assert!((theta_c - (n2 / n1).asin()).abs() < TOL);
    assert!(critical_angle(1.0, 1.5).is_none());

    for &d in &[45.0, 60.0, 80.0] {
        let theta = deg(d);
        assert!(theta > theta_c);
        let e = energy(ComplexIor::real(n1), ComplexIor::real(n2), theta);
        assert!(
            (e.reflectance_s - 1.0).abs() < TOL,
            "R_s at {d} deg = {}",
            e.reflectance_s
        );
        assert!(
            (e.reflectance_p - 1.0).abs() < TOL,
            "R_p at {d} deg = {}",
            e.reflectance_p
        );
        assert_eq!(e.transmittance_s, 0.0);
        assert_eq!(e.transmittance_p, 0.0);
    }
}

#[test]
fn lossless_energy_is_conserved_over_angle_sweep() {
    let pairs = [(1.0, 1.5), (1.5, 1.0), (1.0, 1.33), (1.33, 1.0), (1.0, 2.4)];
    for &(n1, n2) in &pairs {
        // Sweep 0..89 deg in 0.25 deg steps, covering both sides of the critical angle.
        let steps = 356;
        for i in 0..=steps {
            let theta = (i as f64 * 0.25).min(89.0).to_radians();
            let e = energy(ComplexIor::real(n1), ComplexIor::real(n2), theta);
            let sum_s = e.reflectance_s + e.transmittance_s;
            let sum_p = e.reflectance_p + e.transmittance_p;
            assert!(
                (sum_s - 1.0).abs() < TOL,
                "R_s + T_s = {sum_s} at {n1}->{n2}, {} deg",
                theta.to_degrees()
            );
            assert!(
                (sum_p - 1.0).abs() < TOL,
                "R_p + T_p = {sum_p} at {n1}->{n2}, {} deg",
                theta.to_degrees()
            );
        }
    }
}

#[test]
fn transmitted_angle_obeys_snell_law() {
    let (n1, n2) = (1.0, 1.5);
    for &d in &[0.0, 15.0, 30.0, 50.0, 70.0] {
        let theta_i = deg(d);
        let cos_t = refracted_cos(ComplexIor::real(n1), ComplexIor::real(n2), theta_i);
        assert!(
            cos_t.im.abs() < TOL,
            "lossless refraction must be real below critical angle"
        );
        // Independent Snell angle.
        let theta_t = (n1 * theta_i.sin() / n2).asin();
        assert!(
            (cos_t.re - theta_t.cos()).abs() < TOL,
            "cos(theta_t) at {d} deg: {} vs {}",
            cos_t.re,
            theta_t.cos()
        );
    }
}

#[test]
fn conductor_normal_incidence_matches_closed_form() {
    // (n, k) pairs for metal-like extinction. Values are illustrative inputs.
    for &(n, k) in &[(0.18, 3.42), (0.2, 3.9), (1.0, 0.0), (0.5, 1.0)] {
        let e = energy(ComplexIor::real(1.0), ComplexIor::new(n, k), 0.0);
        let expected = ((n - 1.0).powi(2) + k * k) / ((n + 1.0).powi(2) + k * k);
        assert!(
            (e.reflectance() - expected).abs() < TOL,
            "conductor (n={n}, k={k}): R = {} vs {expected}",
            e.reflectance()
        );
    }
}

#[test]
fn conductor_reflectance_is_bounded_and_absorbing() {
    let n2 = ComplexIor::new(0.18, 3.42);
    for i in 0..=89 {
        let theta = deg(i as f64);
        let e = energy(ComplexIor::real(1.0), n2, theta);
        assert!((0.0..=1.0 + TOL).contains(&e.reflectance_s));
        assert!((0.0..=1.0 + TOL).contains(&e.reflectance_p));
        // A conductor transmits nothing into a non-absorbing sense: the transmitted
        // flux factor is Re(n2 cos_t) and is at most the absorbed power.
        assert!(e.reflectance_s + e.transmittance_s <= 1.0 + 1e-9);
        assert!(e.reflectance_p + e.transmittance_p <= 1.0 + 1e-9);
    }
}

#[test]
fn complex_sqrt_uses_principal_branch() {
    // sqrt(-4) = +2i (evanescent branch: non-negative imaginary part).
    let s = Complex::new(-4.0, 0.0).sqrt();
    assert!(s.re.abs() < TOL && (s.im - 2.0).abs() < TOL);
    // sqrt(3 + 4i) = 2 + i.
    let s = Complex::new(3.0, 4.0).sqrt();
    assert!((s.re - 2.0).abs() < TOL && (s.im - 1.0).abs() < TOL);
}

#[test]
fn amplitude_reflection_is_consistent_with_energy() {
    let n1 = ComplexIor::new(1.0, 0.0);
    let n2 = ComplexIor::new(1.5, 0.3);
    for &d in &[0.0, 20.0, 45.0, 70.0] {
        let theta = deg(d);
        let a = amplitudes(n1, n2, theta);
        let e = energy(n1, n2, theta);
        assert!((a.r_s.norm_sqr() - e.reflectance_s).abs() < TOL);
        assert!((a.r_p.norm_sqr() - e.reflectance_p).abs() < TOL);
        // Absorption is non-negative for a passive absorbing medium.
        assert!(1.0 - e.reflectance_s - e.transmittance_s >= -1e-9);
        assert!(1.0 - e.reflectance_p - e.transmittance_p >= -1e-9);
    }
    // Grazing incidence reflects everything.
    let e = energy(n1, n2, FRAC_PI_2);
    assert!((e.reflectance_s - 1.0).abs() < TOL);
    assert!((e.reflectance_p - 1.0).abs() < TOL);
}
