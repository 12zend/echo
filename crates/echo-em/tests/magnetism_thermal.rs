//! Tests for Langevin/Brillouin functions, mean-field ferro- and antiferromagnets,
//! Curie-Weiss laws and magnetostriction
//! (PH-07-017, PH-07-018, PH-07-019, PH-07-020, PH-07-046).

use echo_core::units::Temperature;
use echo_em::magnetism::magnetostriction::{
    isotropic_magnetostriction, longitudinal_magnetostriction, transverse_magnetostriction,
};
use echo_em::magnetism::thermal::{
    Antiferromagnet, MeanFieldFerromagnet, brillouin, brillouin_derivative,
    brillouin_magnetization, curie_constant_molar, curie_susceptibility, langevin,
};
use echo_em::magnetism::{MagneticFluxDensity, MagnetismError};
use echo_em::plasma::NumberDensity;
use echo_em::plasma::constants::MU_0;

/// Langevin function values from the series and asymptotes on the card.
#[test]
fn langevin_series_limits_and_interior_values() {
    let small = langevin(0.1);
    let series = 0.1 / 3.0 - 0.1f64.powi(3) / 45.0 + 2.0 * 0.1f64.powi(5) / 945.0;
    assert!(
        (small - series).abs() / series < 1e-8,
        "small {small} series {series}"
    );
    assert!((small - 0.0333111).abs() / 0.0333111 < 1e-6);
    let one = langevin(1.0);
    assert!((one - 0.3130352855).abs() / 0.3130352855 < 1e-9);
    let ten = langevin(10.0);
    assert!((ten - 0.9000000041).abs() / 0.9000000041 < 1e-9);
    // Small-x linear limit and large-x saturation.
    let tiny = langevin(1.0e-5);
    assert!((tiny - 1.0e-5 / 3.0).abs() / tiny < 1e-9);
    let big = langevin(1.0e5);
    assert!((big - 1.0).abs() < 1e-4);
    // Odd symmetry.
    assert!((langevin(-0.7) + langevin(0.7)).abs() < 1e-14);
    // Derivative agrees with a central difference at a non-degenerate point.
    let x = 0.6;
    let h = 1.0e-6;
    let num = (langevin(x + h) - langevin(x - h)) / (2.0 * h);
    let ana = echo_em::magnetism::thermal::langevin_derivative(x);
    assert!((num - ana).abs() / ana < 1e-8);
}

/// Brillouin function: Curie linear limit for J = 1/2, derivative consistency for
/// J = 3/2, and the Gd3+ molar Curie constant (9.900e-5 m^3 K mol^-1).
#[test]
fn brillouin_curie_limit_derivative_and_gd_curie_constant() {
    let j = 0.5;
    let x = 1.0e-3;
    let b = brillouin(j, x).expect("brillouin");
    let curie = (j + 1.0) / (3.0 * j) * x;
    assert!((b - curie).abs() / curie < 1e-6, "b={b} curie={curie}");

    // Derivative check at J = 3/2, x = 1.7 (not a degenerate spin-1/2 case).
    let jj = 1.5;
    let xx = 1.7;
    let h = 1.0e-6;
    let num = (brillouin(jj, xx + h).expect("b") - brillouin(jj, xx - h).expect("b")) / (2.0 * h);
    let ana = brillouin_derivative(jj, xx).expect("db");
    assert!((num - ana).abs() / ana < 1e-7, "num {num} ana {ana}");

    // Gd3+: g = 2, J = 7/2. C = 9.900e-5 m^3 K mol^-1 = 7.878 emu K mol^-1.
    let c = curie_constant_molar(2.0, 3.5).expect("C");
    assert!((c - 9.900e-5).abs() / 9.900e-5 < 2e-4);
    let emu = c * 1.0e6 / (4.0 * std::f64::consts::PI);
    assert!((emu - 7.878).abs() / 7.878 < 2e-4);

    // Low-field paramagnetic magnetization matches the Curie law for Gd3+.
    let n = NumberDensity::new(1.0e28);
    let temperature = Temperature::new(300.0);
    let field = MagneticFluxDensity::new(1.0e-3);
    let mag = brillouin_magnetization(n, 2.0, 3.5, field, temperature).expect("M");
    let chi_numeric = MU_0 * mag.value() / field.value();
    let chi_curie = curie_susceptibility(n, 2.0, 3.5, temperature).expect("chi");
    assert!(
        (chi_numeric - chi_curie).abs() / chi_curie < 1e-5,
        "chi {chi_numeric} vs {chi_curie}"
    );
    // Invalid spin is rejected.
    assert!(matches!(
        brillouin(0.0, 1.0),
        Err(MagnetismError::InvalidParameter(_))
    ));
}

/// Mean-field ferromagnet: J = 1/2 has m = tanh(m T_c/T), the asymptotic
/// sqrt(3(1-T/T_c)) is approached with error O(1-T/T_c), the card values at
/// T/T_c = 0.99 are reproduced, and chi = C/(T - T_c) above T_c (also checked by
/// a small-field magnetization solve).
#[test]
fn ferromagnet_spontaneous_magnetization_asymptotic_and_curie_weiss() {
    let model =
        MeanFieldFerromagnet::new(NumberDensity::new(1.0e28), 2.0, 0.5, 1000.0).expect("model");
    let tc = model.curie_temperature().value();
    assert!(tc > 50.0 && tc < 120.0, "T_c={tc}");

    // T/T_c = 0.99 card value 0.17251, and exact fixed point residual.
    let m99 = model
        .reduced_magnetization(Temperature::new(0.99 * tc))
        .expect("m");
    println!("ferro: Tc={tc} K, m(0.99)={m99:.6}");
    assert!((m99 - 0.17251).abs() / 0.17251 < 1e-3, "m99={m99}");
    let residual = (m99 - (m99 * 0.99f64.recip()).tanh()).abs();
    assert!(residual < 1e-12, "tanh residual {residual}");

    let asym99 = (3.0_f64 * (1.0 - 0.99)).sqrt();
    let rel99 = (m99 - asym99).abs() / m99;
    let m9999 = model
        .reduced_magnetization(Temperature::new(0.9999 * tc))
        .expect("m");
    let asym9999 = (3.0_f64 * (1.0 - 0.9999)).sqrt();
    let rel9999 = (m9999 - asym9999).abs() / m9999;
    assert!(rel99 < 1e-2 && rel9999 < 1e-4, "{rel99} {rel9999}");
    assert!(
        rel99 / rel9999 > 30.0,
        "error not O(1-T/T_c): {rel99} {rel9999}"
    );
    assert!((m9999 - 0.0173205).abs() / 0.0173205 < 1e-3);

    // Above T_c the spontaneous magnetization is exactly zero.
    assert_eq!(
        model
            .reduced_magnetization(Temperature::new(1.05 * tc))
            .expect("m"),
        0.0
    );

    // Non-degenerate spin J = 1: verify fixed point m = B_1((3*1/2)(Tc/T)m).
    let model_j1 =
        MeanFieldFerromagnet::new(NumberDensity::new(5.0e27), 2.0, 1.0, 800.0).expect("model J=1");
    let tc1 = model_j1.curie_temperature().value();
    let m_j1 = model_j1
        .reduced_magnetization(Temperature::new(0.85 * tc1))
        .expect("m J=1");
    let rhs = brillouin(1.0, 1.5 * m_j1 / 0.85).expect("B1");
    assert!((m_j1 - rhs).abs() < 1e-10, "J=1 fixed point {m_j1} {rhs}");
    assert!(m_j1 > 0.2 && m_j1 < 1.0);

    // Curie-Weiss above T_c: both the formula and a small-field solve.
    let t_high = Temperature::new(1.2 * tc);
    let chi_formula = model.susceptibility_above(t_high).expect("chi");
    let c = model.curie_constant();
    assert!((chi_formula - c / (1.2 * tc - tc)).abs() / chi_formula < 1e-12);
    // Small applied field in the linear regime: chi = mu0 M / B.
    let b = MagneticFluxDensity::new(1.0e-3);
    let mag = model.magnetization_in_field(t_high, b).expect("M");
    let chi_numeric = MU_0 * mag.value() / b.value();
    let chi_rel = (chi_numeric - chi_formula).abs() / chi_formula;
    println!("ferro: chi_formula={chi_formula:.6e}, chi_numeric_rel={chi_rel:.3e}");
    assert!(
        chi_rel < 1e-5,
        "chi numeric {chi_numeric} formula {chi_formula}"
    );
    // At and below T_c the susceptibility formula is out of range.
    assert!(matches!(
        model.susceptibility_above(Temperature::new(0.99 * tc)),
        Err(MagnetismError::InvalidParameter(_))
    ));
}

/// Two-sublattice antiferromagnet: sublattices cancel exactly at zero field,
/// chi = C/(T + T_N) above T_N, theta_CW = -T_N and the susceptibility peaks at T_N.
#[test]
fn antiferromagnet_symmetry_curie_weiss_and_neel_peak() {
    let model =
        Antiferromagnet::new(NumberDensity::new(2.0e28), 2.0, 1.5, 700.0).expect("AF model");
    let tn = model.neel_temperature().value();
    assert!(tn > 20.0 && tn < 400.0, "T_N={tn}");
    assert!((model.curie_weiss_temperature().value() + tn).abs() < 1e-12);

    // Zero-field symmetry below and above T_N.
    for tau in [0.5, 0.9, 1.5] {
        let (ma, mb) = model
            .sublattice_magnetizations(Temperature::new(tau * tn))
            .expect("sublattices");
        assert!((ma.value() + mb.value()).abs() < 1e-12);
        if tau < 1.0 {
            assert!(ma.value() > 0.0 && mb.value() < 0.0);
        } else {
            assert!(ma.value() == 0.0 && mb.value() == 0.0);
        }
    }

    // Above T_N: chi = C/(T + T_N), i.e. 1/chi linear with intercept -T_N.
    let t1 = 1.3 * tn;
    let t2 = 1.8 * tn;
    let chi1 = model
        .susceptibility_above(Temperature::new(t1))
        .expect("chi");
    let chi2 = model
        .susceptibility_above(Temperature::new(t2))
        .expect("chi");
    let c = model.curie_constant();
    assert!((chi1 - c / (t1 + tn)).abs() / chi1 < 1e-12);
    let slope = (1.0 / chi2 - 1.0 / chi1) / (t2 - t1);
    let intercept = 1.0 / chi1 - slope * t1;
    assert!((slope - 1.0 / c).abs() / (1.0 / c) < 1e-12);
    // 1/chi = (T + T_N)/C: the intercept is T_N/C, so intercept * C = T_N.
    assert!((intercept * c - tn).abs() / tn < 1e-12);

    // Susceptibility maximum is at T_N, with value C/(2 T_N).
    let chi_low = model
        .susceptibility(Temperature::new(0.7 * tn))
        .expect("chi");
    let chi_at = model.susceptibility(Temperature::new(tn)).expect("chi");
    let chi_high = model
        .susceptibility(Temperature::new(1.3 * tn))
        .expect("chi");
    assert!(
        chi_at > chi_low && chi_at > chi_high,
        "{chi_low} {chi_at} {chi_high}"
    );
    let chi_at_rel = (chi_at - c / (2.0 * tn)).abs() / chi_at;
    println!("AF: TN={tn} K, chi(TN)={chi_at:.6e}, rel_to_C/2TN={chi_at_rel:.3e}");
    assert!(chi_at_rel < 1e-12);
}

/// Isotropic polycrystal magnetostriction: endpoints, an interior angle, and
/// volume conservation lambda_parallel + 2 lambda_perp = 0.
#[test]
fn magnetostriction_endpoints_interior_and_volume_conservation() {
    let lambda_s = -40.0e-6;
    let l0 = longitudinal_magnetostriction(lambda_s).expect("l0");
    let l90 = transverse_magnetostriction(lambda_s).expect("l90");
    assert!((l0.value() - lambda_s).abs() / lambda_s.abs() < 1e-12);
    assert!((l90.value() + 0.5 * lambda_s).abs() / (0.5 * lambda_s.abs()) < 1e-12);
    // Example on the card: -40 ppm and +20 ppm.
    assert!((l0.value() * 1.0e6 + 40.0).abs() < 1e-9);
    assert!((l90.value() * 1.0e6 - 20.0).abs() < 1e-9);
    assert!((l0.value() + 2.0 * l90.value()).abs() < 1e-12);

    // theta = pi/3, cos^2 = 1/4 -> (3/2)(1/4 - 1/3) = -1/8.
    let theta = std::f64::consts::PI / 3.0;
    let mid = isotropic_magnetostriction(lambda_s, theta).expect("mid");
    let expect = -0.125 * lambda_s;
    assert!((mid.value() - expect).abs() / expect.abs() < 1e-12);
    assert!(matches!(
        isotropic_magnetostriction(f64::NAN, 0.0),
        Err(MagnetismError::InvalidParameter(_))
    ));
}
