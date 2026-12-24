//! Model tests for T-0398 (cosmology).

use core::f64::consts::PI;

use echo_core::units::{Frequency, Length, Mass, Temperature};
use echo_cosmos::cosmology::*;

const C: f64 = 299_792_458.0;
const G: f64 = 6.674_30e-11;
const H_P: f64 = 6.626_070_15e-34;
const K_B: f64 = 1.380_649e-23;
const HBAR: f64 = 1.054_571_817e-34;
const SIGMA: f64 = 5.670_374_419_184e-8;

#[test]
fn cmb_blackbody_and_dipole() {
    let t = Temperature::new(2.72548);
    let peak = cmb_peak_frequency(t, K_B, H_P).unwrap().value();
    assert!((peak / 160.2e9 - 1.0).abs() < 2e-3);
    let lam = cmb_peak_wavelength(t).unwrap().value();
    assert!((lam / 1.063e-3 - 1.0).abs() < 2e-3);
    let n = cmb_number_density(t, K_B, HBAR, C).unwrap();
    assert!((n / 411.0e6 - 1.0).abs() < 5e-3);
    let u = cmb_energy_density(t, SIGMA, C).unwrap();
    assert!((u / 4.17e-14 - 1.0).abs() < 0.02);
    let b = planck_b_nu(Frequency::new(160.2e9), t, H_P, K_B, C).unwrap();
    assert!(b > 0.0);
    let hot = dipole_temperature(t, 1.2335e-3, 1.0).unwrap().value();
    assert!((hot - t.value() - 3.36e-3).abs() < 5e-5);
    assert!(dipole_temperature(t, 1.0, 0.0).is_err());
}

#[test]
fn press_schechter_and_nfw() {
    let h0 = Frequency::new(2.184_27e-18);
    let rho_c = critical_density(h0, G).unwrap().value();
    assert!((rho_c / 8.5e-27 - 1.0).abs() < 0.03);
    let rho = rho_c * 0.315;
    let m8 = 4.0 / 3.0 * PI * rho * (8.0_f64 / 0.674 * 3.085_677_581_491_367e22).powi(3);
    let m = Mass::new(1.0e14 * 1.988_41e30);
    let sigma = sigma_of_mass(m, 0.811, m8, (0.965 + 3.0) / 6.0).unwrap();
    let dsigma = -(0.965 + 3.0) / 6.0 * sigma / m.value();
    let dn = press_schechter_dndm(m, sigma, dsigma, rho, 1.686).unwrap();
    assert!(dn > 0.0);
    assert!(nfw_mass(Length::new(-1.0), 1.0, 1.0).is_err());
    let mass = nfw_mass(Length::new(5.0e22), 1.0e-22, 1.0e22).unwrap();
    assert!(mass.value() > 0.0);
    let (rho_s, r_s) =
        nfw_from_mass_concentration(Mass::new(1.0e12 * 1.988_41e30), 10.0, rho_c).unwrap();
    assert!(rho_s > 0.0 && r_s > 0.0);
    let v = nfw_velocity(Length::new(10.0 * r_s), rho_s, r_s, G).unwrap();
    assert!(v.value() > 1.0e4 && v.value() < 1.0e6);
}

#[test]
fn lensing_factor_of_two() {
    let m = Mass::new(1.0e11 * 1.988_41e30);
    let b = Length::new(1000.0 * G * m.value() / (C * C));
    let alpha = point_lens_deflection(m, b, G, C).unwrap();
    let gr = 4.0 * G * m.value() / (C * C * b.value());
    assert!((alpha - gr).abs() / gr < 1e-12);
    let same = isothermal_velocity(200.0e3).unwrap().value();
    assert!((same - 200.0e3 * 2.0_f64.sqrt()).abs() < 1e-6);
    let te = einstein_radius(
        m,
        Length::new(1.0),
        Length::new(2.0),
        Length::new(1.0),
        G,
        C,
    );
    assert!(te.is_ok());
}

#[test]
fn expansion_and_growth() {
    let h0 = Frequency::new(2.184_27e-18);
    let e = hubble_e2(1.0, 0.315, -1.0, 0.0).unwrap();
    assert!((e - 1.0).abs() < 1e-12);
    let a = lcdm_scale_factor(4.0e17, h0.value(), 0.315, 0.685).unwrap();
    assert!(a > 0.0);
    let q = deceleration_parameter(1.0, 0.315, -1.0, 0.0).unwrap();
    assert!((q - (0.315 / 2.0 - 0.685)).abs() < 1e-12);
    let d = comoving_distance(0.1, h0, 0.315, -1.0, 0.0, C)
        .unwrap()
        .value();
    assert!(d > 1.0e24 && d < 1.0e26);
    assert!(hubble_e2(0.0, 0.3, -1.0, 0.0).is_err());
    // Einstein-de Sitter growth factor D(a) = a.
    let d_eds = growth_factor(0.5, 1.0).unwrap();
    assert!((d_eds - 0.5).abs() < 1e-6);
    let t = bbks_transfer(0.1, 0.315, 0.674).unwrap();
    assert!(t > 0.0 && t < 1.0);
    assert!((tophat_window(0.0) - 1.0).abs() < 1e-12);
}

#[test]
fn zeldovich_determinant_is_positive_near_origin() {
    let (x, jac) = zeldovich([0.0, 0.0], 1.0, 1.0).unwrap();
    assert!(jac > 0.0);
    let (x2, _) = zeldovich([0.0, 0.0], 0.0, 1.0).unwrap();
    assert_eq!(x, x2);
    assert!(zeldovich([0.0, 0.0], 1.0, 0.0).is_err());
    // Small displacement is close to q.
    let (x3, _) = zeldovich([0.2, -0.3], 1e-4, 1.0).unwrap();
    assert!((x3[0] - 0.2).abs() < 1e-3 && (x3[1] + 0.3).abs() < 1e-3);
}
