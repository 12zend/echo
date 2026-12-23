//! Tests for the density-fluctuation scattering of pure water (`echo_optmat::ocean::water_scattering`).
//!
//! Independent references:
//! - Lorentz-Lorenz form of rho (d n²/d rho)_T (Zhang & Hu 2009, Table 1, ref. [3]) against the
//!   numerical derivative of the IAPWS R9-97 index (a different formula for the same quantity).
//! - Density of pure water at 20 °C: 998.2 kg m^-3 (the table's polynomial, transcribed).
//! - Wavelength scaling λ⁻⁴ of the Einstein-Smoluchowski formula.
//!
//! Terms: (none in coverage yet)

use echo_core::units::Length;
use echo_optmat::ocean::water_scattering::{
    beta90_density, cabannes_factor, lorentz_rho_dn2_drho, pure_water_compressibility,
    pure_water_density, rho_dn2_drho_numeric,
};
use echo_optmat::transparent::WaterIor;

fn ior() -> WaterIor {
    WaterIor::load().expect("water_r97.toml")
}

#[test]
fn pure_water_density_at_20_c_matches_998_2() {
    let rho = pure_water_density(20.0);
    assert!((rho - 998.2).abs() < 0.05, "rho(20 C) = {rho}");
}

#[test]
fn compressibility_at_20_c_is_about_4_6e_minus_10_per_pa() {
    // Pure water at 20 °C: about 4.6e-10 Pa^-1 (order-of-magnitude check of the transcribed
    // coefficients, which are in bar^-1 and converted here).
    let k = pure_water_compressibility(20.0);
    assert!(k > 4.4e-10 && k < 4.7e-10, "kappa_T(20 C) = {k}");
}

#[test]
fn cabannes_factor_is_above_one_for_small_depolarisation() {
    let f = cabannes_factor(0.039);
    assert!((f - 6.234 / 5.727).abs() < 1e-12);
    assert!(f > 1.0);
}

#[test]
fn rho_dn2_drho_from_iapws_matches_the_lorentz_form() {
    // Two formulas for the same quantity: the numerical derivative of R9-97 and the
    // Lorentz-Lorenz form in Table 1 of Zhang & Hu (2009). Their difference is reported.
    let ior = ior();
    let lambda = Length::new(550e-9);
    let t_c = 20.0;
    let rho = pure_water_density(t_c);
    let numeric = rho_dn2_drho_numeric(&ior, lambda, t_c, rho).expect("R9-97 state in range");
    let lorentz = lorentz_rho_dn2_drho(&ior, lambda, t_c, rho).expect("R9-97 state in range");
    let rel = (numeric - lorentz).abs() / numeric;
    println!("RHO_DN2 numeric = {numeric:.6}, Lorentz = {lorentz:.6}, rel diff = {rel:.4}");
    assert!(rel < 0.05, "numeric {numeric} vs Lorentz {lorentz}");
}

#[test]
fn beta90_has_the_lambda_minus_four_prefactor_times_the_squared_derivative() {
    // Structure of Eq. (2): beta * lambda^4 / g² is independent of wavelength, where g = rho dn²/drho.
    // The other factors (k, T, beta_T, f(delta)) do not depend on wavelength. The g² term itself
    // varies with wavelength through the index dispersion, so beta alone is not exactly λ⁻⁴.
    let ior = ior();
    let mut vals = Vec::new();
    for &nm in &[450.0, 550.0, 900.0] {
        let lambda = Length::new(nm * 1e-9);
        let b = beta90_density(&ior, lambda, 20.0).expect("beta");
        let g = rho_dn2_drho_numeric(&ior, lambda, 20.0, pure_water_density(20.0)).expect("g");
        vals.push(b * lambda.value().powi(4) / (g * g));
    }
    let spread = (vals[0] - vals[2]).abs() / vals[1];
    println!(
        "BETA_STRUCTURE beta*lambda^4/g^2 at 450, 550, 900 nm = {:?}, spread = {spread:.3e}",
        vals
    );
    assert!(spread < 1e-12, "{vals:?}");
}

#[test]
fn beta90_at_450_and_550_nm_is_positive_and_reported() {
    let ior = ior();
    let b450 = beta90_density(&ior, Length::new(450e-9), 20.0).expect("450 nm");
    let b550 = beta90_density(&ior, Length::new(550e-9), 20.0).expect("550 nm");
    println!("BETA90 450 nm = {b450:.6e} m^-1 sr^-1, 550 nm = {b550:.6e} m^-1 sr^-1");
    assert!(b450 > 0.0 && b550 > 0.0);
    assert!(b450 > b550, "shorter wavelength scatters more");
}
