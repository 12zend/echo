//! Tests for boundary lubrication and seizure flash-temperature models.
//! Terms: PH-25-005, PH-25-006

use echo_core::units::{
    Acceleration, Area, Density, Dimensionless, Force, Length, Pressure, Temperature, Velocity,
};
use echo_mech::tribology::flash::ThermalDiffusivity;
use echo_mech::tribology::gw::{AsperityDensity, GwSurface};
use echo_mech::tribology::heating::ThermalConductivity;
use echo_mech::wear::lubrication::{
    LubricationRegime, film_thickness_ratio, load_fraction_from_gw, lubrication_regime,
    mixed_friction_coefficient, mixed_friction_from_gw,
};
use echo_mech::wear::seizure::{
    contact_peclet, fast_heat_partition, flash_temperature_fast, flash_temperature_slow,
    interface_temperature, seizure_criterion,
};

fn rel(actual: f64, expected: f64, tol: f64, label: &str) {
    let err = (actual - expected).abs() / expected.abs().max(1e-300);
    assert!(
        err <= tol,
        "{label}: {actual:e} vs {expected:e} (rel {err:e})"
    );
}

#[test]
fn film_ratio_regimes_and_mixed_rule() {
    let lambda = film_thickness_ratio(
        Length::new(0.5e-6),
        Length::new(0.5e-6),
        Length::new(0.5e-6),
    )
    .unwrap()
    .value();
    rel(lambda, 1.0 / 2.0_f64.sqrt(), 1e-12, "film ratio");
    assert_eq!(
        lubrication_regime(Dimensionless::new(0.999)).unwrap(),
        LubricationRegime::Boundary
    );
    assert_eq!(
        lubrication_regime(Dimensionless::new(1.0)).unwrap(),
        LubricationRegime::Mixed
    );
    assert_eq!(
        lubrication_regime(Dimensionless::new(3.0)).unwrap(),
        LubricationRegime::Mixed
    );
    assert_eq!(
        lubrication_regime(Dimensionless::new(3.001)).unwrap(),
        LubricationRegime::FullFilm
    );
    let mu = mixed_friction_coefficient(
        Dimensionless::new(0.3),
        Dimensionless::new(0.15),
        Dimensionless::new(0.02),
    )
    .unwrap()
    .value();
    rel(
        mu,
        0.3 * 0.15 + 0.7 * 0.02,
        1e-12,
        "mixed friction at f=0.3",
    );
    let end0 = mixed_friction_coefficient(
        Dimensionless::new(0.0),
        Dimensionless::new(0.15),
        Dimensionless::new(0.02),
    )
    .unwrap()
    .value();
    let end1 = mixed_friction_coefficient(
        Dimensionless::new(1.0),
        Dimensionless::new(0.15),
        Dimensionless::new(0.02),
    )
    .unwrap()
    .value();
    rel(end0, 0.02, 1e-12, "f_b=0 fluid");
    rel(end1, 0.15, 1e-12, "f_b=1 boundary");
    assert!(
        mixed_friction_coefficient(
            Dimensionless::new(1.1),
            Dimensionless::new(0.1),
            Dimensionless::new(0.01)
        )
        .is_err()
    );
}

#[test]
fn gw_load_fraction_matches_exponential_height_density() {
    // phi(z) = lambda exp(-lambda z), z >= 0; exact load
    // W_a = E* sqrt(R_s) eta A_n sqrt(pi) exp(-lambda d) / lambda^(3/2).
    let lambda = 1.0e6_f64;
    let d = 2.0e-6_f64;
    let z_max = d + 30.0 / lambda;
    let eta = 1.0e10_f64;
    let rs = 1.0e-5_f64;
    let e_star = 1.0e11_f64;
    let a_n = 1.0e-6_f64;
    let surface = GwSurface {
        asperity_density: AsperityDensity::new(eta),
        asperity_radius: Length::new(rs),
        reduced_modulus: Pressure::new(e_star),
        nominal_area: Area::new(a_n),
    };
    let pdf = |z: f64| lambda * (-lambda * z).exp();
    let w_a_exact =
        e_star * rs.sqrt() * eta * a_n * std::f64::consts::PI.sqrt() * (-lambda * d).exp()
            / lambda.powf(1.5);
    let total = Force::new(2.0 * w_a_exact);
    let (f_b, contact) = load_fraction_from_gw(
        surface,
        pdf,
        Length::new(d),
        Length::new(z_max),
        total,
        4000,
    )
    .unwrap();
    rel(f_b.value(), 0.5, 1e-5, "GW load fraction");
    rel(contact.load.value(), w_a_exact, 1e-5, "GW load");
    // Area moment: A_r = pi eta R_s A_n e^{-lambda d} / lambda^2.
    let a_r_exact = std::f64::consts::PI * eta * rs * a_n * (-lambda * d).exp() / lambda;
    rel(contact.real_area.value(), a_r_exact, 1e-5, "GW real area");
    // Mixed friction wrapper agrees with the rule.
    let mu = mixed_friction_from_gw(
        surface,
        pdf,
        Length::new(d),
        Length::new(z_max),
        total,
        Dimensionless::new(0.14),
        Dimensionless::new(0.01),
        4000,
    )
    .unwrap()
    .value();
    rel(mu, 0.5 * 0.14 + 0.5 * 0.01, 1e-5, "mixed friction from GW");
    // If solid contact would carry more than the applied load, reject.
    assert!(
        load_fraction_from_gw(
            surface,
            pdf,
            Length::new(d),
            Length::new(z_max),
            Force::new(0.5 * w_a_exact),
            4000
        )
        .is_err()
    );
}

#[test]
fn flash_temperature_card_example_and_scaling() {
    let k1 = ThermalConductivity::new(50.0);
    let k2 = ThermalConductivity::new(50.0);
    let dt = flash_temperature_slow(
        Dimensionless::new(0.1),
        Force::new(100.0),
        Velocity::new(0.01),
        Length::new(0.19e-3),
        k1,
        k2,
    )
    .unwrap()
    .value();
    rel(
        dt,
        0.1 * 100.0 * 0.01 / (4.0 * 0.19e-3 * 100.0),
        1e-12,
        "slow rise",
    );
    rel(dt, 1.3157894736842106, 1e-12, "card 1.316 K");
    let dt2 = flash_temperature_slow(
        Dimensionless::new(0.1),
        Force::new(200.0),
        Velocity::new(0.02),
        Length::new(0.19e-3),
        k1,
        k2,
    )
    .unwrap()
    .value();
    rel(dt2 / dt, 4.0, 1e-12, "linear in W and v");
    assert!(
        flash_temperature_slow(
            Dimensionless::new(0.1),
            Force::new(100.0),
            Velocity::new(0.0),
            Length::new(0.19e-3),
            k1,
            k2
        )
        .unwrap()
        .value()
            == 0.0
    );
}

#[test]
fn fast_flash_partition_and_equal_rises() {
    let k1 = ThermalConductivity::new(60.0);
    let k2 = ThermalConductivity::new(25.0);
    let a1 = ThermalDiffusivity::new(1.2e-5);
    let a2 = ThermalDiffusivity::new(4.6e-6);
    let f1 = fast_heat_partition(k1, k2, a1, a2).unwrap().value();
    let c1 = 60.0 / (1.2e-5_f64).sqrt();
    let c2 = 25.0 / (4.6e-6_f64).sqrt();
    rel(f1, c1 / (c1 + c2), 1e-12, "partition");
    rel(f1 + (1.0 - f1), 1.0, 1e-12, "partition sum");
    let dt = flash_temperature_fast(
        Dimensionless::new(0.1),
        Force::new(100.0),
        Velocity::new(12.0),
        Length::new(0.19e-3),
        k1,
        k2,
        a1,
        a2,
    )
    .unwrap()
    .value();
    let q = 0.1 * 100.0 * 12.0;
    let rise1 = 0.310 * (f1 * q / (60.0 * 0.19e-3)) * (1.2e-5_f64 / (12.0 * 0.19e-3)).sqrt();
    let rise2 =
        0.310 * ((1.0 - f1) * q / (25.0 * 0.19e-3)) * (4.6e-6_f64 / (12.0 * 0.19e-3)).sqrt();
    rel(dt, rise1, 1e-12, "fast rise");
    rel(rise1, rise2, 1e-12, "equal interface rises");
    let dt2 = flash_temperature_fast(
        Dimensionless::new(0.1),
        Force::new(100.0),
        Velocity::new(48.0),
        Length::new(0.19e-3),
        k1,
        k2,
        a1,
        a2,
    )
    .unwrap()
    .value();
    rel(dt2 / dt, 2.0, 1e-12, "fast v^(1/2) since Q scales with v");
    let pe = contact_peclet(Velocity::new(12.0), Length::new(0.19e-3), a1)
        .unwrap()
        .value();
    rel(pe, 12.0 * 0.19e-3 / 1.2e-5, 1e-12, "Peclet");
}

#[test]
fn seizure_threshold_and_interface_temperature() {
    let bulk = Temperature::new(320.0);
    let limit = Temperature::new(650.0);
    assert!(!seizure_criterion(bulk, Temperature::new(329.0), limit).unwrap());
    assert!(seizure_criterion(bulk, Temperature::new(330.0), limit).unwrap());
    assert!(seizure_criterion(bulk, Temperature::new(331.0), limit).unwrap());
    let t = interface_temperature(bulk, Temperature::new(12.5))
        .unwrap()
        .value();
    rel(t, 332.5, 1e-12, "interface temperature");
    let _ = Acceleration::new(0.0);
    let _ = Density::new(0.0);
}
