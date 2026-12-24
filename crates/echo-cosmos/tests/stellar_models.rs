//! Model tests for T-0396 (stellar).

use core::f64::consts::PI;

use echo_core::units::{Density, Length, Mass, Power, Temperature, Time, Velocity};
use echo_cosmos::stellar::*;

const G: f64 = 6.674_30e-11;
const C: f64 = 299_792_458.0;

#[test]
fn jeans_scales_match_the_card_typical_cloud() {
    let rho = 2.33 * HYDROGEN_ATOM_MASS_KG * 1.0e10;
    let t = free_fall_time(Density::new(rho), G).unwrap().value();
    let myr = t / (1.0e6 * 3.155_76e7);
    assert!((myr - 0.34).abs() < 0.02, "t_ff = {myr} Myr");
    let lambda = jeans_length(
        Temperature::new(10.0),
        Density::new(rho),
        2.33,
        1.380_649e-23,
        G,
    )
    .unwrap()
    .value();
    let pc = lambda / PARSEC_M;
    assert!((pc - 0.21).abs() < 0.02, "lambda_J = {pc} pc");
}

#[test]
fn jeans_mass_closed_form_matches_definition() {
    let temp = Temperature::new(20.0);
    let rho = Density::new(1.0e-16);
    let cs = isothermal_sound_speed(temp, 2.0, 1.380_649e-23)
        .unwrap()
        .value();
    let m = jeans_mass(temp, rho, 2.0, 1.380_649e-23, G)
        .unwrap()
        .value();
    let closed = PI.powf(2.5) / 6.0 * cs.powi(3) / (G.powf(1.5) * rho.value().sqrt());
    assert!((m - closed).abs() / closed < 1e-12);
    assert!(jeans_length(Temperature::new(-1.0), rho, 2.0, 1.380_649e-23, G).is_err());
}

#[test]
fn parker_wind_passes_through_the_sonic_point() {
    let m = Mass::new(SOLAR_MASS_KG);
    let t = Temperature::new(1.5e6);
    let k_b = 1.380_649e-23;
    let m_p = 1.672_621_925_95e-27;
    let cs = parker_sound_speed(t, k_b, m_p).unwrap();
    let rc = parker_critical_radius(m, t, k_b, m_p, G).unwrap();
    let v = parker_velocity(rc, rc, cs, false).unwrap();
    assert!((v.value() / cs.value() - 1.0).abs() < 1e-9);
    let far = parker_velocity(Length::new(10.0 * rc.value()), rc, cs, false).unwrap();
    assert!(far.value() > cs.value());
    let near = parker_velocity(Length::new(0.5 * rc.value()), rc, cs, false).unwrap();
    assert!(near.value() < cs.value());
}

#[test]
fn fusion_and_supernova_energy_accounting() {
    let f = fusion_mass_defect_fraction(1.007_825_032_07, 4.002_603_254_13).unwrap();
    assert!((f - 0.00712).abs() < 1e-5);
    let q = fusion_q_mev(1.007_825_032_07, 4.002_603_254_13, C).unwrap();
    assert!((q - 26.73).abs() < 0.1);
    let tau = mean_life_from_half_life(Time::new(86_400.0)).unwrap();
    assert!((tau.value() - 86_400.0 / 2.0_f64.ln()).abs() < 1e-6);
    assert!(mass_loss_rate_kg_s(Power::new(1.0), 0.0, C).is_err());
}

#[test]
fn neutron_star_tov_matches_analytic_for_another_compactness() {
    let m = Mass::new(1.8 * SOLAR_MASS_KG);
    let r = Length::new(11_000.0);
    let pc = uniform_star_central_pressure(m, r, G, C).unwrap();
    let rho = 3.0 * m.value() / (4.0 * PI * r.value().powi(3));
    let star = tov_uniform_density(rho, pc.value(), G, C, r.value() / 3000.0, 10_000).unwrap();
    assert!((star.radius_m / r.value() - 1.0).abs() < 2e-3);
    assert!((star.mass_kg / m.value() - 1.0).abs() < 2e-3);
    // Buchdahl constraint: 2GM/(Rc^2) < 8/9.
    let compact = 2.0 * G * m.value() / (r.value() * C * C);
    assert!(compact < 8.0 / 9.0);
}

#[test]
fn white_dwarf_and_nova_scales() {
    let m_ch = chandrasekhar_mass(2.0, SOLAR_MASS_KG).unwrap().value();
    assert!((m_ch / SOLAR_MASS_KG - 1.4575).abs() < 1e-3);
    let r = white_dwarf_radius(
        Mass::new(0.6 * SOLAR_MASS_KG),
        2.0,
        SOLAR_MASS_KG,
        SOLAR_RADIUS_M,
    )
    .unwrap()
    .value();
    assert!((r / SOLAR_RADIUS_M - 0.0125).abs() < 2e-3);
    assert!(
        white_dwarf_radius(
            Mass::new(1.5 * SOLAR_MASS_KG),
            2.0,
            SOLAR_MASS_KG,
            SOLAR_RADIUS_M
        )
        .is_err()
    );
    let m = apparent_magnitude(-8.0, Length::new(1000.0 * PARSEC_M)).unwrap();
    assert!((m - 2.0).abs() < 1e-12);
    let v = nova_shell_radius(Velocity::new(1.0e6), Time::new(10.0 * 86_400.0)).unwrap();
    assert!((v.value() - 8.64e11).abs() < 1.0);
}
