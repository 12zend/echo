//! Sedimentation, creaming and sedimentation–diffusion equilibrium.
//!
//! Terms: PH-23-001, PH-23-007

use echo_core::units::{Acceleration, Density, Length, Temperature};
use echo_soft::colloid::sedimentation::{
    richardson_zaki_factor, richardson_zaki_velocity, sedimentation_equilibrium_number_density,
    sedimentation_scale_height, stokes_creaming_velocity, stokes_einstein_diffusivity,
    stokes_velocity,
};
use echo_soft::colloid::{DynamicViscosity, NumberDensity};

const K_B: f64 = 1.380_649e-23;
const T: f64 = 298.15;
const G: f64 = 9.80665;
const MU: f64 = 0.890e-3;

fn gravity() -> Acceleration {
    Acceleration::new(G)
}

fn viscosity() -> DynamicViscosity {
    DynamicViscosity::new(MU)
}

#[test]
fn stokes_settling_and_diffusion_match_card_numeric_examples() {
    let r = Length::new(0.5e-6);
    let delta = Density::new(50.0);
    let v = stokes_velocity(r, delta, gravity(), viscosity())
        .expect("valid")
        .value();
    // Card: v_s ~ 3.06e-8 m s^-1 = 0.110 mm h^-1.
    let expected = (2.0 / 9.0) * 50.0 * G * (0.5e-6_f64).powi(2) / MU;
    assert!(((v - expected) / expected).abs() < 1.0e-12);
    assert!(((v - 3.06e-8) / 3.06e-8).abs() < 2.0e-3, "v = {v:e}");
    let mm_per_hour = v * 1000.0 * 3600.0;
    assert!(
        ((mm_per_hour - 0.110) / 0.110).abs() < 5.0e-3,
        "v = {mm_per_hour} mm/h"
    );

    let d = stokes_einstein_diffusivity(r, Temperature::new(T), viscosity())
        .expect("valid")
        .value();
    let expected_d = K_B * T / (6.0 * std::f64::consts::PI * MU * 0.5e-6);
    assert!(((d - expected_d) / expected_d).abs() < 1.0e-12);
    let um2_per_s = d * 1.0e12;
    // Card: D ~ 0.49 um^2 s^-1.
    assert!(
        ((um2_per_s - 0.49) / 0.49).abs() < 5.0e-3,
        "D = {um2_per_s} um^2/s"
    );
}

#[test]
fn creaming_and_hindered_settling_match_card_examples() {
    let r = Length::new(2.0e-6);
    let v = stokes_creaming_velocity(
        r,
        Density::new(1000.0),
        Density::new(920.0),
        gravity(),
        viscosity(),
    )
    .expect("valid")
    .value();
    // Card: r = 2 um, rho_c - rho_d = 80 kg m^-3 -> v ~ 0.78 um s^-1 (0.784 rounded).
    assert!(
        ((v - 0.78e-6) / 0.78e-6).abs() < 1.0e-2,
        "creaming v = {v:e}"
    );

    let phi = echo_core::units::Dimensionless::new(0.3);
    let factor = richardson_zaki_factor(phi, 4.65).expect("valid").value();
    // Card: (1 - 0.3)^4.65 ~ 0.19.
    assert!((factor - 0.19).abs() < 5.0e-3, "factor = {factor}");
    let hindered = richardson_zaki_velocity(echo_core::units::Velocity::new(v), phi, 4.65)
        .expect("valid")
        .value();
    assert!(((hindered - v * factor) / (v * factor)).abs() < 1.0e-12);
    // Density difference sign controls the direction.
    let settling = stokes_creaming_velocity(
        r,
        Density::new(920.0),
        Density::new(1000.0),
        gravity(),
        viscosity(),
    )
    .expect("valid")
    .value();
    assert!(settling < 0.0);
}

#[test]
fn sedimentation_equilibrium_is_exponential_with_stokes_einstein_scale_height() {
    let r = Length::new(0.5e-6);
    let delta = Density::new(50.0);
    let temp = Temperature::new(T);
    let h = sedimentation_scale_height(r, delta, gravity(), temp)
        .expect("valid")
        .value();
    assert!(h > 0.0);

    // Independent relation H = D / v from the Stokes drift and Stokes-Einstein diffusion.
    let v = stokes_velocity(r, delta, gravity(), viscosity())
        .expect("valid")
        .value();
    let d = stokes_einstein_diffusivity(r, temp, viscosity())
        .expect("valid")
        .value();
    let h_dv = d / v;
    assert!(
        ((h - h_dv) / h_dv).abs() < 1.0e-12,
        "H {h:e} vs D/v {h_dv:e}"
    );

    // Explicit exponential Boltzmann profile at several heights.
    let n0 = NumberDensity::new(1.0e15);
    for &z in &[0.0_f64, 0.5, 1.0, 2.0, 4.0] {
        let height = Length::new(z * h);
        let expected = 1.0e15 * (-z).exp();
        let actual = sedimentation_equilibrium_number_density(n0, height, Length::new(h))
            .expect("valid")
            .value();
        assert!(
            ((actual - expected) / expected).abs() < 1.0e-12,
            "z/H {z}: n {actual:e} vs {expected:e}"
        );
    }

    // Larger particles settle more steeply: H ∝ 1 / r^3.
    let h2 = sedimentation_scale_height(Length::new(2.0 * r.value()), delta, gravity(), temp)
        .expect("valid")
        .value();
    assert!(((h2 - h / 8.0) / (h / 8.0)).abs() < 1.0e-12);
    // Denser particles also have smaller H: H ∝ 1 / delta_rho.
    let h_double = sedimentation_scale_height(r, Density::new(100.0), gravity(), temp)
        .expect("valid")
        .value();
    assert!(((h_double - h / 2.0) / (h / 2.0)).abs() < 1.0e-12);
}

#[test]
fn invalid_inputs_return_errors() {
    let r = Length::new(0.5e-6);
    let delta = Density::new(50.0);
    let temp = Temperature::new(T);
    assert!(stokes_velocity(r, delta, gravity(), DynamicViscosity::new(0.0)).is_err());
    assert!(stokes_velocity(Length::new(0.0), delta, gravity(), viscosity()).is_err());
    assert!(stokes_einstein_diffusivity(r, Temperature::new(0.0), viscosity()).is_err());
    assert!(richardson_zaki_factor(echo_core::units::Dimensionless::new(1.0), 4.65).is_err());
    assert!(richardson_zaki_factor(echo_core::units::Dimensionless::new(-0.1), 4.65).is_err());
    assert!(sedimentation_scale_height(r, Density::new(0.0), gravity(), temp).is_err());
    assert!(
        sedimentation_equilibrium_number_density(
            NumberDensity::new(1.0e15),
            Length::new(-1.0e-6),
            Length::new(1.0e-6),
        )
        .is_err()
    );
}
