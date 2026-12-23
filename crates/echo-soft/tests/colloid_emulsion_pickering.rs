//! Emulsion maximum droplet size (Kolmogorov–Hinze), Laplace pressure and
//! Pickering detachment energy.
//!
//! Terms: PH-23-006, PH-23-008

use echo_core::units::{Density, Energy, Length, Temperature};
use echo_soft::colloid::emulsion::{kolmogorov_hinze_max_diameter, laplace_pressure};
use echo_soft::colloid::pickering::{pickering_detachment_energy, pickering_detachment_ratio};
use echo_soft::colloid::{Angle, SpecificPower, SurfaceTension};

#[test]
fn kolmogorov_hinze_matches_card_numeric_values() {
    let gamma = SurfaceTension::new(0.030);
    let rho = Density::new(1000.0);
    let c_kh = 0.725;
    let cases = [(1.0_f64, 1.4e-3_f64), (10.0, 0.56e-3), (100.0, 0.22e-3)];
    for &(epsilon, card_value) in &cases {
        let d = kolmogorov_hinze_max_diameter(gamma, rho, SpecificPower::new(epsilon), c_kh)
            .expect("valid")
            .value();
        let rel = (d - card_value).abs() / card_value;
        assert!(
            rel < 2.0e-2,
            "epsilon {epsilon}: d {d:e} vs card {card_value:e} (rel {rel:e})"
        );
    }
    // Scaling in interfacial tension: d ∝ gamma^(3/5).
    let d1 = kolmogorov_hinze_max_diameter(gamma, rho, SpecificPower::new(10.0), c_kh)
        .expect("valid")
        .value();
    let d2 = kolmogorov_hinze_max_diameter(
        SurfaceTension::new(0.060),
        rho,
        SpecificPower::new(10.0),
        c_kh,
    )
    .expect("valid")
    .value();
    let expected_ratio = 2.0_f64.powf(0.6);
    assert!(((d2 / d1) - expected_ratio).abs() / expected_ratio < 1.0e-12);
    // Scaling in energy dissipation: d ∝ epsilon^(-2/5).
    let d10 = kolmogorov_hinze_max_diameter(gamma, rho, SpecificPower::new(10.0), c_kh)
        .expect("valid")
        .value();
    let d100 = kolmogorov_hinze_max_diameter(gamma, rho, SpecificPower::new(100.0), c_kh)
        .expect("valid")
        .value();
    let expected_eps_ratio = 10.0_f64.powf(-0.4);
    assert!(((d100 / d10) - expected_eps_ratio).abs() / expected_eps_ratio < 1.0e-12);
    // Invalid coefficient / dissipation.
    assert!(kolmogorov_hinze_max_diameter(gamma, rho, SpecificPower::new(0.0), c_kh).is_err());
    assert!(kolmogorov_hinze_max_diameter(gamma, rho, SpecificPower::new(1.0), 0.0).is_err());
}

#[test]
fn laplace_pressure_matches_card_value_and_inverse_radius_scaling() {
    let gamma = SurfaceTension::new(0.030);
    let p = laplace_pressure(gamma, Length::new(1.0e-6))
        .expect("valid")
        .value();
    // Card: r = 1 um, gamma = 0.030 N/m -> 60 kPa.
    assert!(((p - 60_000.0) / 60_000.0).abs() < 1.0e-12);
    let p2 = laplace_pressure(gamma, Length::new(2.0e-6))
        .expect("valid")
        .value();
    assert!(((p2 - 0.5 * p) / (0.5 * p)).abs() < 1.0e-12);
    assert!(laplace_pressure(SurfaceTension::new(0.03), Length::new(0.0)).is_err());
}

#[test]
fn pickering_detachment_energy_matches_card_value_and_symmetry() {
    let gamma = SurfaceTension::new(0.030);
    let r = Length::new(50.0e-9);
    let e90 = pickering_detachment_energy(r, gamma, Angle::new(std::f64::consts::FRAC_PI_2))
        .expect("valid")
        .value();
    // Card: E ~ 2.4e-16 J at r = 50 nm, theta = 90 deg, gamma = 0.030 N/m.
    let exact = std::f64::consts::PI * 2.5e-15 * 0.030;
    assert!(((e90 - exact) / exact).abs() < 1.0e-12);
    assert!(((e90 - 2.4e-16) / 2.4e-16).abs() < 3.0e-2, "E = {e90:e}");
    let ratio = pickering_detachment_ratio(Energy::new(e90), Temperature::new(298.15))
        .expect("valid")
        .value();
    // Card: ~5.7e4 times k_B T at 298 K.
    assert!(((ratio - 5.7e4) / 5.7e4).abs() < 2.0e-2, "E/kT = {ratio:e}");

    // theta = 60 deg: (1 - |cos 60|)^2 = 0.25 of the 90 deg value.
    let e60 = pickering_detachment_energy(r, gamma, Angle::new(std::f64::consts::PI / 3.0))
        .expect("valid")
        .value();
    assert!(((e60 - 0.25 * e90) / (0.25 * e90)).abs() < 1.0e-12);

    // Symmetry theta <-> pi - theta and maximum at 90 deg across a grid of angles.
    for degrees in [10.0_f64, 30.0, 45.0, 60.0, 75.0] {
        let theta = degrees.to_radians();
        let e_theta = pickering_detachment_energy(r, gamma, Angle::new(theta))
            .expect("valid")
            .value();
        let e_supp =
            pickering_detachment_energy(r, gamma, Angle::new(std::f64::consts::PI - theta))
                .expect("valid")
                .value();
        assert!(
            ((e_theta - e_supp) / e_theta).abs() < 1.0e-12,
            "theta {degrees} deg: {e_theta:e} vs {e_supp:e}"
        );
        assert!(e_theta < e90, "theta {degrees} deg should be below 90 deg");
    }
    // r^2 scaling.
    let e_double = pickering_detachment_energy(
        Length::new(100.0e-9),
        gamma,
        Angle::new(std::f64::consts::FRAC_PI_2),
    )
    .expect("valid")
    .value();
    assert!(((e_double - 4.0 * e90) / (4.0 * e90)).abs() < 1.0e-12);
    assert!(pickering_detachment_energy(Length::new(0.0), gamma, Angle::new(1.0)).is_err());
}
