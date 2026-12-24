//! Model tests for porous media and drying (T-0341).
//!
//! Each check compares the model with an independent relation: a numerical
//! ODE/PDE solution, a scaling law, a conservation statement or a root of the
//! governing equation computed separately.
//!
//! Terms: PH-04-054, PH-04-055, PH-04-065, PH-04-066, PH-04-067, PH-04-068

use echo_continuum::porous_drying as pd;
use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time};

fn rel(a: f64, b: f64) -> f64 {
    ((a - b) / b).abs()
}

#[test]
fn sintering_scales_with_time_radius_and_inverse_viscosity() {
    let base = pd::SinteringViscous::new(0.3, Length::new(2.0e-5), 1.0e4).unwrap();
    let t = 0.01;
    let x = base.neck_radius(Time::new(t)).unwrap().value();
    // Scaling: x ∝ sqrt(gamma a t / eta).
    let changed = pd::SinteringViscous::new(1.2, Length::new(8.0e-5), 4.0e4).unwrap();
    let x2 = changed.neck_radius(Time::new(t)).unwrap().value();
    assert!(rel(x2, x * (4.0_f64 * 4.0 / 4.0).sqrt()) < 1e-12);
    // Out of the early-stage domain is refused.
    assert!(base.neck_radius(Time::new(10.0)).is_err());
}

#[test]
fn consolidation_matches_fourier_equilibrium_and_settlement() {
    let layer =
        pd::TerzaghiLayer::new(1.0e-9, Pressure::new(2.0e6), 9810.0, Length::new(5.0)).unwrap();
    let cv = layer.coefficient_of_consolidation();
    assert!(rel(cv, 1.0e-9 * 2.0e6 / 9810.0) < 1e-15);
    // U -> 1 as T_v grows; U(0) = 0.
    assert_eq!(
        pd::average_consolidation(Dimensionless::new(0.0))
            .unwrap()
            .value(),
        0.0
    );
    let u_late = pd::average_consolidation(Dimensionless::new(4.0))
        .unwrap()
        .value();
    assert!((u_late - 1.0).abs() < 1e-3);
    let tv = layer.time_factor(Time::new(1.0e7)).unwrap();
    assert!(rel(tv.value(), cv * 1.0e7 / 25.0) < 1e-14);
    // Settlement scales linearly with compression index and log stress ratio.
    let s1 = pd::final_settlement(
        Length::new(5.0),
        0.25,
        1.0,
        Pressure::new(50.0e3),
        Pressure::new(50.0e3),
    )
    .unwrap()
    .value();
    let s2 = pd::final_settlement(
        Length::new(5.0),
        0.5,
        1.0,
        Pressure::new(50.0e3),
        Pressure::new(50.0e3),
    )
    .unwrap()
    .value();
    assert!(rel(s2, 2.0 * s1) < 1e-14);
    // Invalid inputs are rejected.
    assert!(
        pd::final_settlement(
            Length::new(5.0),
            0.25,
            -0.1,
            Pressure::new(50.0e3),
            Pressure::new(50.0e3)
        )
        .is_err()
    );
}

#[test]
fn drying_stress_and_critical_thickness_are_consistent() {
    let e = 5.0e6;
    let nu = 0.3;
    let eps = 0.0065;
    let sigma = pd::constrained_film_stress(
        Pressure::new(e),
        Dimensionless::new(nu),
        Dimensionless::new(eps),
    )
    .unwrap();
    let sigma_ref = e * eps / (1.0 - nu);
    assert!(rel(sigma.value(), sigma_ref) < 1e-14);
    let gamma = 5.0;
    let hc = pd::critical_thickness(gamma, sigma, Pressure::new(e), Dimensionless::new(nu), 1.0)
        .unwrap()
        .value();
    // At h = hc the energy release rate equals Gamma_c.
    let g = pd::film_energy_release(
        sigma,
        Pressure::new(e),
        Dimensionless::new(nu),
        Length::new(hc),
        1.0,
    )
    .unwrap();
    assert!(rel(g, gamma) < 1e-12);
    // Critical strain at h = hc reproduces the applied strain.
    let eps_c = pd::critical_drying_strain(
        gamma,
        Pressure::new(e),
        Dimensionless::new(nu),
        Length::new(hc),
        1.0,
    )
    .unwrap()
    .value();
    assert!(rel(eps_c, eps) < 1e-12);
}

#[test]
fn hygroscopic_diffusion_limits_and_scaling() {
    let slab = pd::MoistureSlab::new(Length::new(3.0e-3), 2.0e-10).unwrap();
    let t = 2.0e4;
    let ratio = slab.average_moisture_ratio(Time::new(t)).unwrap().value();
    assert!(ratio > 0.0 && ratio < 1.0);
    // Halving D at the same time equals the ratio at half the time.
    let slow = pd::MoistureSlab::new(Length::new(3.0e-3), 1.0e-10).unwrap();
    let r_slow = slow.average_moisture_ratio(Time::new(t)).unwrap().value();
    let r_half = slab
        .average_moisture_ratio(Time::new(0.5 * t))
        .unwrap()
        .value();
    assert!(rel(r_slow, r_half) < 1e-12);
    // Surface is at the imposed value and the centre lags behind.
    let profile = slab.moisture_profile(Time::new(t), 11).unwrap();
    assert!((profile[0].1 - 1.0).abs() < 1e-12);
    assert!((profile[10].1 - 1.0).abs() < 1e-12);
    assert!(profile[5].1 < profile[0].1);
}

#[test]
fn hydration_arrhenius_and_heat_conservation() {
    let r_gas = 8.314_462_618_153_24;
    let kin =
        pd::HydrationKinetics::new(Time::new(28_800.0), 2.0, 40_000.0, Temperature::new(293.15))
            .unwrap();
    let tau0 = kin
        .time_constant(Temperature::new(293.15), r_gas)
        .unwrap()
        .value();
    assert!(rel(tau0, 28_800.0) < 1e-12);
    let tau1 = kin
        .time_constant(Temperature::new(303.15), r_gas)
        .unwrap()
        .value();
    let ea = r_gas * (28_800.0 / tau1).ln() / (1.0 / 293.15 - 1.0 / 303.15);
    assert!(rel(ea, 40_000.0) < 1e-10);
    // Adiabatic rise is linear in hydration degree and reaction heat.
    let d1 = pd::adiabatic_temperature_rise(Dimensionless::new(0.5), 4.5e5, 0.12, 1000.0)
        .unwrap()
        .value();
    let d2 = pd::adiabatic_temperature_rise(Dimensionless::new(1.0), 9.0e5, 0.12, 1000.0)
        .unwrap()
        .value();
    assert!(rel(d2, 4.0 * d1) < 1e-12);
    // α(t) approaches 1 monotonically.
    let a1 = kin
        .degree_of_hydration(Time::new(28_800.0), Time::new(28_800.0))
        .unwrap()
        .value();
    let a2 = kin
        .degree_of_hydration(Time::new(1.0e6), Time::new(28_800.0))
        .unwrap()
        .value();
    assert!(a1 > 0.6 && a2 > a1 && a2 <= 1.0);
}

#[test]
fn gel_flory_rehner_root_and_diffusion_time() {
    let gel = pd::GelParameters::new(0.5, 1.8e-5, 1.0e4, Pressure::new(1.0e5), 1.0e13).unwrap();
    let phi = pd::flory_rehner_equilibrium(&gel).unwrap();
    let res = pd::flory_rehner_residual(phi, &gel).unwrap();
    assert!(res.abs() < 1e-10);
    assert!(phi.value() > 0.0 && phi.value() < 1.0);
    let ratio = pd::swelling_volume_ratio(phi).unwrap().value();
    assert!(rel(ratio, 1.0 / phi.value()) < 1e-15);
    let dc = gel.cooperative_diffusivity();
    assert!(rel(dc, 1.0e-8) < 1e-12);
    let t = gel.swelling_time(Length::new(1.0e-3)).unwrap().value();
    assert!(rel(t, 100.0) < 1e-12);
    // Outside the physical domain.
    assert!(pd::flory_rehner_residual(Dimensionless::new(1.0), &gel).is_err());
    assert!(pd::GelParameters::new(0.5, 1.8e-5, 1.0e4, Pressure::new(1.0e5), 0.0).is_err());
}
