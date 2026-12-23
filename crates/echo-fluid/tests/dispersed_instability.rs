//! T-0216: Laplace pressure, Plateau–Rayleigh instability and drip drop size.
//! Terms: PH-05-040, PH-05-060

use echo_core::units::{Acceleration, Density, InverseLength, Length};
use echo_fluid::dispersed::instability::{
    laplace_pressure, most_unstable_mode, plateau_rayleigh_growth_rate,
    plateau_rayleigh_omega_squared, tate_drop_mass, tate_drop_volume,
};
use echo_fluid::dispersed::{GrowthRate, SurfaceTension};

fn assert_rel(actual: f64, expected: f64, rel: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1.0e-300);
    assert!(
        err <= rel,
        "{label}: actual={actual:e} expected={expected:e} rel_err={err:e} tol={rel:e}"
    );
}

#[test]
fn laplace_pressure_matches_card_example_and_scaling() {
    let sigma = SurfaceTension::new(0.0728);
    let p = laplace_pressure(sigma, Length::new(1.0e-3)).expect("Laplace");
    assert_rel(p.value(), 2.0 * 0.0728 / 1.0e-3, 1.0e-12, "2 sigma / R");
    assert_rel(p.value(), 146.0, 5.0e-3, "card 146 Pa");

    let p_half = laplace_pressure(sigma, Length::new(0.5e-3)).expect("R/2");
    assert_rel(p_half.value() / p.value(), 2.0, 1.0e-12, "p ~ 1/R");
    let p_2sigma =
        laplace_pressure(SurfaceTension::new(2.0 * 0.0728), Length::new(1.0e-3)).expect("2 sigma");
    assert_rel(p_2sigma.value() / p.value(), 2.0, 1.0e-12, "p ~ sigma");
    assert_eq!(
        laplace_pressure(SurfaceTension::new(0.0), Length::new(1.0e-3))
            .expect("zero sigma")
            .value(),
        0.0
    );
    assert!(laplace_pressure(sigma, Length::new(0.0)).is_err());
    assert!(laplace_pressure(SurfaceTension::new(-0.01), Length::new(1.0e-3)).is_err());
}

#[test]
fn plateau_rayleigh_dispersion_limits_and_sign() {
    let a = Length::new(1.0e-3);
    let rho = Density::new(998.0);
    let gamma = SurfaceTension::new(0.0728);
    let scale = 0.0728 / (998.0 * (1.0e-3_f64).powi(3));

    // Long-wave limit: omega^2 -> gamma k^2 / (2 rho a).
    let k_small = 10.0; // x = 0.01
    let omega_sq = plateau_rayleigh_omega_squared(InverseLength::new(k_small), a, rho, gamma)
        .expect("long wave");
    let approx = 0.0728 * k_small * k_small / (2.0 * 998.0 * 1.0e-3);
    assert_rel(omega_sq.value(), approx, 1.0e-3, "long-wave limit");
    assert_rel(
        omega_sq.value() / approx,
        1.0,
        2.0e-4,
        "long-wave remainder",
    );

    // Cutoff x = 1: omega^2 = 0 (within 1e-9 of the scale, card tolerance).
    let cutoff = plateau_rayleigh_omega_squared(InverseLength::new(1.0 / 1.0e-3), a, rho, gamma)
        .expect("cutoff");
    assert!(
        cutoff.value().abs() <= 1.0e-9 * scale,
        "cutoff omega^2 = {:e}",
        cutoff.value()
    );
    assert!(plateau_rayleigh_growth_rate(InverseLength::new(1.0 / 1.0e-3), a, rho, gamma).is_err());

    // Unstable band 0 < x < 1 and stable band x > 1 (several non-degenerate modes).
    for x in [0.2, 0.5, 0.697, 0.9] {
        let k = InverseLength::new(x / 1.0e-3);
        let w2 = plateau_rayleigh_omega_squared(k, a, rho, gamma).expect("unstable");
        assert!(w2.value() > 0.0, "x={x} should be unstable");
        let growth = plateau_rayleigh_growth_rate(k, a, rho, gamma).expect("growth");
        assert_rel(
            growth.value(),
            w2.value().sqrt(),
            1.0e-12,
            "growth = sqrt(omega^2)",
        );
    }
    for x in [1.05, 1.5, 2.0, 3.0] {
        let k = InverseLength::new(x / 1.0e-3);
        let w2 = plateau_rayleigh_omega_squared(k, a, rho, gamma).expect("stable value");
        assert!(w2.value() < 0.0, "x={x} should be stable (oscillatory)");
        assert!(plateau_rayleigh_growth_rate(k, a, rho, gamma).is_err());
    }

    // Zero surface tension gives zero growth rate at every wavenumber.
    let zero_gamma =
        plateau_rayleigh_omega_squared(InverseLength::new(500.0), a, rho, SurfaceTension::new(0.0))
            .expect("zero sigma");
    assert_eq!(zero_gamma.value(), 0.0);

    // Scaling: fixed x, omega^2 ~ gamma / (rho a^3).
    let x = 0.6;
    let w2_base = plateau_rayleigh_omega_squared(InverseLength::new(x / 1.0e-3), a, rho, gamma)
        .expect("base");
    let w2_2a = plateau_rayleigh_omega_squared(
        InverseLength::new(x / 2.0e-3),
        Length::new(2.0e-3),
        rho,
        gamma,
    )
    .expect("2a");
    assert_rel(
        w2_2a.value() / w2_base.value(),
        1.0 / 8.0,
        1.0e-12,
        "omega^2 ~ a^-3",
    );
    let w2_2gamma = plateau_rayleigh_omega_squared(
        InverseLength::new(x / 1.0e-3),
        a,
        rho,
        SurfaceTension::new(2.0 * 0.0728),
    )
    .expect("2 gamma");
    assert_rel(
        w2_2gamma.value() / w2_base.value(),
        2.0,
        1.0e-12,
        "omega^2 ~ gamma",
    );
    let w2_2rho = plateau_rayleigh_omega_squared(
        InverseLength::new(x / 1.0e-3),
        a,
        Density::new(2.0 * 998.0),
        gamma,
    )
    .expect("2 rho");
    assert_rel(
        w2_2rho.value() / w2_base.value(),
        0.5,
        1.0e-12,
        "omega^2 ~ rho^-1",
    );

    // Out of range dimensionless wavenumber.
    let huge = plateau_rayleigh_omega_squared(InverseLength::new(1.0e6), a, rho, gamma);
    assert!(huge.is_err());
}

#[test]
fn plateau_rayleigh_most_unstable_mode() {
    let a = Length::new(1.0e-3);
    let rho = Density::new(998.0);
    let gamma = SurfaceTension::new(0.0728);
    let mode = most_unstable_mode(a, rho, gamma).expect("most unstable mode");
    eprintln!(
        "Plateau-Rayleigh mode: x_max = {:.6}, lambda_max/a = {:.6}, omega_max(1 mm water) = {:.4} s^-1",
        mode.x.value(),
        mode.wavelength.value() / a.value(),
        mode.growth_rate.value()
    );

    // Card reference values: x_max = 0.69702, lambda_max = 9.014 a (about 9.0 r).
    assert_rel(mode.x.value(), 0.69702, 1.0e-4, "x_max");
    assert_rel(
        mode.wavelength.value() / a.value(),
        9.014,
        1.0e-3,
        "lambda_max / a",
    );
    assert_rel(
        mode.wavelength.value(),
        9.0 * a.value(),
        5.0e-3,
        "about 9.0 r",
    );
    assert_rel(
        mode.wavenumber.value(),
        0.69702 / a.value(),
        1.0e-4,
        "k_max",
    );
    assert_rel(
        mode.growth_rate.value(),
        92.7306,
        1.0e-3,
        "omega_max for 1 mm water column",
    );
    assert_rel(
        mode.growth_rate.value(),
        0.3433 / (998.0 * (1.0e-3_f64).powi(3) / 0.0728).sqrt(),
        1.0e-3,
        "omega_max = 0.3433 / tau",
    );

    // The mode really maximizes the dispersion relation relative to nearby modes.
    let target = mode.growth_rate.value();
    for dx in [-0.05, 0.05] {
        let k = InverseLength::new((mode.x.value() + dx) / a.value());
        let w = plateau_rayleigh_growth_rate(k, a, rho, gamma).expect("nearby mode");
        assert!(
            w.value() < target,
            "nearby mode x={} should grow slower",
            mode.x.value() + dx
        );
    }

    // Scaling with radius at fixed dimensionless wavenumber: lambda ~ a, omega ~ a^-3/2.
    let a_half = Length::new(0.5e-3);
    let mode_half = most_unstable_mode(a_half, rho, gamma).expect("half radius");
    assert_rel(
        mode_half.x.value(),
        mode.x.value(),
        1.0e-6,
        "x_max independent of a",
    );
    assert_rel(
        mode_half.wavelength.value() / mode.wavelength.value(),
        0.5,
        1.0e-6,
        "lambda ~ a",
    );
    assert_rel(
        mode_half.growth_rate.value() / mode.growth_rate.value(),
        2.0_f64.powf(1.5),
        1.0e-6,
        "omega ~ a^-3/2",
    );

    // Different liquid properties: omega ~ sqrt(gamma/rho), wavelength unchanged.
    let a_2mm = Length::new(2.0e-3);
    let mode_2mm = most_unstable_mode(
        a_2mm,
        Density::new(1996.0),
        SurfaceTension::new(2.0 * 0.0728),
    )
    .expect("other liquid");
    // lambda scales as a; here a doubles so lambda doubles, and gamma/rho is unchanged.
    let expected_ratio = 2.0;
    assert_rel(
        mode_2mm.wavelength.value() / mode.wavelength.value(),
        expected_ratio,
        1.0e-6,
        "lambda 2mm",
    );
    assert_rel(
        mode_2mm.growth_rate.value() / mode.growth_rate.value(),
        2.0_f64.powf(-1.5),
        1.0e-6,
        "omega unchanged by gamma/rho",
    );

    // The returned growth rate agrees with the dispersion relation at the returned wavenumber.
    let direct = plateau_rayleigh_growth_rate(mode.wavenumber, a, rho, gamma).expect("direct");
    assert_rel(
        direct.value(),
        mode.growth_rate.value(),
        1.0e-12,
        "mode consistency",
    );

    let _: GrowthRate = mode.growth_rate;
}

#[test]
fn tate_drop_mass_and_volume_scale_with_parameters() {
    let a = Length::new(2.0e-3);
    let sigma = SurfaceTension::new(0.0728);
    let g = Acceleration::new(9.81);
    let rho = Density::new(998.0);

    let m = tate_drop_mass(a, sigma, g).expect("Tate mass");
    let expected_m = 2.0 * std::f64::consts::PI * 0.002 * 0.0728 / 9.81;
    assert_rel(m.value(), expected_m, 1.0e-12, "Tate mass formula");
    assert_rel(m.value(), 9.3255e-5, 1.0e-4, "93.26 mg for 2 mm nozzle");

    let v = tate_drop_volume(a, sigma, rho, g).expect("Tate volume");
    assert_rel(
        v.value(),
        expected_m / 998.0,
        1.0e-12,
        "Tate volume formula",
    );
    assert_rel(v.value(), 9.3442e-8, 1.0e-4, "93.44 mm^3 equivalent");

    // Linear in nozzle radius and surface tension, inverse in gravity.
    let m_half_a = tate_drop_mass(Length::new(1.0e-3), sigma, g).expect("a/2");
    assert_rel(m_half_a.value() / m.value(), 0.5, 1.0e-12, "m ~ a");
    let m_half_sigma = tate_drop_mass(a, SurfaceTension::new(0.0364), g).expect("sigma/2");
    assert_rel(m_half_sigma.value() / m.value(), 0.5, 1.0e-12, "m ~ sigma");
    let m_double_g = tate_drop_mass(a, sigma, Acceleration::new(19.62)).expect("2g");
    assert_rel(m_double_g.value() / m.value(), 0.5, 1.0e-12, "m ~ 1/g");

    assert!(tate_drop_mass(Length::new(0.0), sigma, g).is_err());
    assert!(tate_drop_mass(a, sigma, Acceleration::new(0.0)).is_err());
    assert!(tate_drop_volume(a, sigma, Density::new(0.0), g).is_err());
}
