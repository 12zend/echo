//! Tests for the transfer-matrix thin-film code (`echo_optmat::thinfilm`).
//!
//! Reference values are independent of the matrix implementation:
//! - bare-interface Fresnel reflectance from the closed-form Fresnel equations
//!   (Snell's law + Born & Wolf amplitude coefficients, only |r|^2 is used),
//! - the quarter-wave and half-wave closed forms,
//! - the two-interface Airy formula for a single film (independent of the
//!   matrix product; the film phase uses the same admittance convention).

use std::f64::consts::PI;

use echo_core::units::Length;
use echo_optmat::thinfilm::{Complex, Layer, Polarization, Stack, ThinFilmError, response};

const TOL: f64 = 1e-12;

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

fn real_stack(incident: f64, layers: &[(f64, f64)], substrate: f64) -> Stack {
    Stack {
        incident: Complex::real(incident),
        layers: layers
            .iter()
            .map(|&(n, d_nm)| Layer {
                index: Complex::real(n),
                thickness: nm(d_nm),
            })
            .collect(),
        substrate: Complex::real(substrate),
    }
}

/// Closed-form bare-interface reflectance |r|^2 for real indices (no TIR).
fn fresnel_reflectance(n1: f64, theta1: f64, n2: f64, pol: Polarization) -> f64 {
    let sin2 = n1 * theta1.sin() / n2;
    let cos1 = theta1.cos();
    let cos2 = (1.0 - sin2 * sin2).sqrt();
    let r = match pol {
        Polarization::S => (n1 * cos1 - n2 * cos2) / (n1 * cos1 + n2 * cos2),
        Polarization::P => (n2 * cos1 - n1 * cos2) / (n2 * cos1 + n1 * cos2),
    };
    r * r
}

/// Real-index tilted admittance `eta` for a medium with index `n` and Snell
/// invariant `n0 sin(theta0)` (Macleod convention: N cos, or N / cos for p).
fn eta_real(n: f64, invariant: f64, pol: Polarization) -> f64 {
    let cos = (1.0 - (invariant / n).powi(2)).sqrt();
    match pol {
        Polarization::S => n * cos,
        Polarization::P => n / cos,
    }
}

/// Two-interface Airy reflectance for a single film (real indices, no TIR).
fn airy_reflectance(
    n0: f64,
    n1: f64,
    n2: f64,
    d_nm: f64,
    lambda_nm: f64,
    theta0: f64,
    pol: Polarization,
) -> f64 {
    let invariant = n0 * theta0.sin();
    let e0 = eta_real(n0, invariant, pol);
    let e1 = eta_real(n1, invariant, pol);
    let e2 = eta_real(n2, invariant, pol);
    let r01 = (e0 - e1) / (e0 + e1);
    let r12 = (e1 - e2) / (e1 + e2);
    let cos1 = (1.0 - (invariant / n1).powi(2)).sqrt();
    let beta = 2.0 * PI * n1 * cos1 * d_nm / lambda_nm;
    // e^{2 i beta} = cos(2 beta) + i sin(2 beta)
    let (re, im) = ((2.0 * beta).cos(), (2.0 * beta).sin());
    // numerator r01 + r12 e^{2i beta}, denominator 1 + r01 r12 e^{2i beta}
    let num = (r01 + r12 * re, r12 * im);
    let den = (1.0 + r01 * r12 * re, r01 * r12 * im);
    let norm = |z: (f64, f64)| z.0 * z.0 + z.1 * z.1;
    norm(num) / norm(den)
}

#[test]
fn zero_thickness_layer_matches_bare_interface() {
    let n0 = 1.0;
    let n1 = 1.38;
    let ns = 1.52;
    for pol in [Polarization::S, Polarization::P] {
        for i in 0..=80 {
            let theta = (i as f64).to_radians();
            let with_layer = response(&real_stack(n0, &[(n1, 0.0)], ns), theta, nm(550.0), pol)
                .expect("valid input");
            let bare = fresnel_reflectance(n0, theta, ns, pol);
            assert!(
                (with_layer.reflectance - bare).abs() < TOL,
                "pol {pol:?} theta {i} deg: {} vs bare {bare}",
                with_layer.reflectance
            );
        }
    }
}

#[test]
fn quarter_wave_mgf2_normal_incidence_closed_form() {
    let n0: f64 = 1.0;
    let n1: f64 = 1.38; // MgF2-like
    let ns: f64 = 1.52;
    let lambda = 550.0;
    let d = lambda / (4.0 * n1);
    let expected = ((n0 * ns - n1 * n1) / (n0 * ns + n1 * n1)).powi(2);
    let got = response(
        &real_stack(n0, &[(n1, d)], ns),
        0.0,
        nm(lambda),
        Polarization::S,
    )
    .unwrap()
    .reflectance;
    assert!((got - expected).abs() < TOL, "{got} vs {expected}");
}

#[test]
fn half_wave_film_at_normal_incidence_equals_bare_substrate() {
    let n0 = 1.0;
    let ns = 1.52;
    let lambda = 600.0;
    for n1 in [1.38, 2.35] {
        let d = lambda / (2.0 * n1);
        let got = response(
            &real_stack(n0, &[(n1, d)], ns),
            0.0,
            nm(lambda),
            Polarization::S,
        )
        .unwrap()
        .reflectance;
        let bare = fresnel_reflectance(n0, 0.0, ns, Polarization::S);
        assert!((got - bare).abs() < TOL, "n1 {n1}: {got} vs {bare}");
    }
}

#[test]
fn lossless_stack_conserves_energy_over_angle_wavelength_and_polarization() {
    // Includes an incident medium of index 1.5 so that total internal
    // reflection occurs for theta > asin(1/1.5); there T must be exactly 0.
    let stacks = [
        real_stack(1.0, &[(1.38, 98.0), (2.35, 55.0), (1.46, 130.0)], 1.52),
        real_stack(1.5, &[(1.9, 80.0), (1.38, 110.0)], 1.0),
    ];
    for stack in &stacks {
        for pol in [Polarization::S, Polarization::P] {
            for lambda in (380..=780).step_by(20) {
                for i in 0..=85 {
                    let theta = (i as f64).to_radians();
                    let r = response(stack, theta, nm(lambda as f64), pol).unwrap();
                    let sum = r.reflectance + r.transmittance;
                    assert!(
                        (sum - 1.0).abs() < TOL,
                        "R+T = {sum} at pol {pol:?}, lambda {lambda} nm, theta {i} deg"
                    );
                    assert!(r.absorptance.abs() < TOL, "A = {}", r.absorptance);
                }
            }
        }
    }
}

#[test]
fn total_internal_reflection_gives_unit_reflectance_and_zero_transmittance() {
    // Glass (n = 1.5) to air through a lossless film, beyond the critical angle.
    let stack = real_stack(1.5, &[(1.38, 120.0)], 1.0);
    let theta = 60.0_f64.to_radians();
    for pol in [Polarization::S, Polarization::P] {
        let r = response(&stack, theta, nm(550.0), pol).unwrap();
        assert!((r.reflectance - 1.0).abs() < TOL, "R = {}", r.reflectance);
        assert!(r.transmittance.abs() < TOL, "T = {}", r.transmittance);
    }
}

#[test]
fn single_film_matches_airy_formula() {
    let (n0, n1, n2) = (1.0, 1.38, 1.52);
    let lambda = 500.0;
    for d in [30.0, 90.0, 137.0, 250.0] {
        for pol in [Polarization::S, Polarization::P] {
            for i in 0..=60 {
                let theta = (i as f64).to_radians();
                let matrix = response(&real_stack(n0, &[(n1, d)], n2), theta, nm(lambda), pol)
                    .unwrap()
                    .reflectance;
                let airy = airy_reflectance(n0, n1, n2, d, lambda, theta, pol);
                assert!(
                    (matrix - airy).abs() < 1e-10,
                    "d {d} pol {pol:?} theta {i}: matrix {matrix} vs Airy {airy}"
                );
            }
        }
    }
}

#[test]
fn absorbing_layer_gives_positive_absorptance_within_bounds() {
    let stack = Stack {
        incident: Complex::real(1.0),
        layers: vec![Layer {
            index: Complex::new(2.0, -0.3),
            thickness: nm(100.0),
        }],
        substrate: Complex::real(1.52),
    };
    let r = response(&stack, 0.3, nm(550.0), Polarization::P).unwrap();
    assert!(
        r.absorptance > 0.0 && r.absorptance < 1.0,
        "A = {}",
        r.absorptance
    );
    assert!(r.reflectance >= 0.0 && r.transmittance >= 0.0);
}

#[test]
fn invalid_inputs_are_rejected() {
    let stack = real_stack(1.0, &[(1.38, 100.0)], 1.52);
    assert_eq!(
        response(&stack, 0.0, Length::new(0.0), Polarization::S),
        Err(ThinFilmError::InvalidWavelength)
    );
    let bad = real_stack(1.0, &[(1.38, -5.0)], 1.52);
    assert_eq!(
        response(&bad, 0.0, nm(550.0), Polarization::S),
        Err(ThinFilmError::InvalidThickness)
    );
}
