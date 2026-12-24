//! Parabolic oxide growth and thin-film interference (PH-06-062).

use echo_core::math::complex::Complex64;
use echo_core::units::{Length, Temperature, Time};
use echo_optmat::thinfilm::{Layer, Polarization, Stack, response};
use echo_thermo::equilibrium::oxide::{ParabolicOxidation, airy_reflectance};
use echo_thermo::kinetic::GAS_CONSTANT;

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn parity_of_parabolic_growth_numeric_and_analytic() {
    let model = ParabolicOxidation::new(1.0e-6, 100.0e3, GAS_CONSTANT, 1.0).expect("model");
    for t_k in [500.0, 573.15, 650.0] {
        for t_s in [5.0, 60.0, 300.0] {
            let numeric = model
                .thickness_numeric(Temperature::new(t_k), Time::new(t_s), 2000)
                .expect("thickness")
                .value();
            let k_p = model.rate_constant(Temperature::new(t_k)).expect("rate");
            let analytic = (k_p * t_s).sqrt();
            assert!(
                rel(numeric, analytic) < 1e-5,
                "T={t_k} t={t_s}: {numeric:e} vs {analytic:e} rel {}",
                rel(numeric, analytic)
            );
        }
    }
    // Higher temperature and longer time both increase thickness.
    let a = model
        .thickness_numeric(Temperature::new(500.0), Time::new(60.0), 1000)
        .expect("a")
        .value();
    let b = model
        .thickness_numeric(Temperature::new(600.0), Time::new(60.0), 1000)
        .expect("b")
        .value();
    assert!(b > a);
    assert!(model.rate_constant(Temperature::new(0.0)).is_err());
    assert!(ParabolicOxidation::new(1e-6, 1e5, GAS_CONSTANT, -1.0).is_err());
}

#[test]
fn airy_reflectance_agrees_with_transfer_matrix_and_bare_substrate_limit() {
    let film = 2.5;
    let substrate = Complex64::new(2.9, -3.0);
    for d_nm in [0.0, 50.0, 200.0, 400.7] {
        for lambda_nm in [400.0, 550.0, 700.0] {
            let d = Length::new(d_nm * 1e-9);
            let lambda = Length::new(lambda_nm * 1e-9);
            let r_airy = airy_reflectance(film, d, lambda, substrate).expect("airy");
            let stack = Stack {
                incident: Complex64::real(1.0),
                layers: vec![Layer {
                    index: Complex64::real(film),
                    thickness: d,
                }],
                substrate,
            };
            let r_tmm = response(&stack, 0.0, lambda, Polarization::S)
                .expect("tmm")
                .reflectance;
            assert!(
                rel(r_airy, r_tmm) < 1e-10,
                "d={d_nm} nm lambda={lambda_nm} nm: {r_airy} vs {r_tmm}"
            );
            if d_nm == 0.0 {
                let bare = (Complex64::real(1.0) - substrate) / (Complex64::real(1.0) + substrate);
                assert!(rel(r_airy, bare.norm_sqr()) < 1e-10);
            }
        }
    }
    assert!(airy_reflectance(film, Length::new(-1e-9), Length::new(550e-9), substrate).is_err());
    assert!(airy_reflectance(film, Length::new(100e-9), Length::new(0.0), substrate).is_err());
    // Absorbing metal substrate reflects strongly; quarter-wave film alters the colour.
    let bare = airy_reflectance(film, Length::new(0.0), Length::new(550e-9), substrate).expect("r");
    let coated =
        airy_reflectance(film, Length::new(200e-9), Length::new(550e-9), substrate).expect("r");
    assert!(bare > 0.5 && coated > 0.5);
    assert!((coated - bare).abs() > 1e-2);
}
