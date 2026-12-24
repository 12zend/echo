//! Model tests for the magnetic-media module (T-0352).

use echo_core::units::{
    Acceleration, Area, ElectricCharge, ElectricCurrent, Energy, Frequency, Length, Pressure, Time,
    Velocity,
};
use echo_em::magnetic_media::{
    AnisotropyConstant, Capacitance, ElectricalConductivity, ExchangeStiffness,
    MagneticFieldStrength, MagneticFluxDensity, Resistance, SaturationMagnetization, Viscosity,
    Voltage, domains, em_waves, radiation, rheology, spin_wave, superconductivity,
};
use echo_em::magnetism::MagneticFlux;
use echo_em::plasma::NumberDensity;
use echo_em::plasma::constants::{ELEMENTARY_CHARGE, PLANCK};

#[test]
fn london_and_meissner_models() {
    let depth = superconductivity::london_penetration_depth(NumberDensity::new(1.0e28))
        .unwrap()
        .value();
    assert!((depth - 53.08e-9).abs() / 53.08e-9 < 1e-2);
    let decay = superconductivity::london_field_profile(
        MagneticFluxDensity::new(1.0),
        Length::new(depth),
        Length::new(depth),
    )
    .unwrap()
    .value();
    assert!((decay - (-1.0_f64).exp()).abs() < 1e-12);

    let b0 = MagneticFluxDensity::new(2.0);
    let eq = superconductivity::meissner_sphere_equator_field(b0)
        .unwrap()
        .value();
    assert!((eq - 3.0).abs() < 1e-12);
    let sc = superconductivity::field_inside_after_cooling(
        superconductivity::CoolingMode::Superconductor,
        b0,
    )
    .unwrap()
    .value();
    let pc = superconductivity::field_inside_after_cooling(
        superconductivity::CoolingMode::PerfectConductor,
        b0,
    )
    .unwrap()
    .value();
    assert!(sc == 0.0 && (pc - 2.0).abs() < 1e-12);
}

#[test]
fn josephson_models_hit_card_examples() {
    let v1 = superconductivity::shapiro_step_voltage(Frequency::new(1.0e10), 1)
        .unwrap()
        .value();
    let expected = PLANCK * 1.0e10 / (2.0 * ELEMENTARY_CHARGE);
    assert!((v1 - expected).abs() / expected < 1e-12);
    assert!((v1 * 1e6 - 20.683).abs() < 0.01);

    let phi0 = superconductivity::flux_quantum().value();
    let zero = superconductivity::fraunhofer_current(
        MagneticFlux::new(phi0),
        ElectricCurrent::new(1.0e-3),
    )
    .unwrap()
    .value();
    assert!(zero < 1e-15);
    let peak =
        superconductivity::fraunhofer_current(MagneticFlux::new(0.0), ElectricCurrent::new(2.0e-3))
            .unwrap()
            .value();
    assert!((peak - 2.0e-3).abs() < 1e-18);

    let beta = superconductivity::stewart_mccumber_beta(
        ElectricCurrent::new(1.0e-3),
        Resistance::new(1.0),
        Capacitance::new(1.0e-12),
    )
    .unwrap();
    assert!(beta > 1.0 && beta < 10.0);
    let omega = superconductivity::rcsj_plasma_frequency(
        ElectricCurrent::new(1.0e-3),
        Capacitance::new(1.0e-12),
    )
    .unwrap()
    .value();
    assert!(omega > 1.0e12 && omega < 3.0e12);

    let delta = Energy::new(1.40e-3 * ELEMENTARY_CHARGE);
    let ic_rn = superconductivity::ambegaokar_baratoff(delta, None)
        .unwrap()
        .value();
    assert!((ic_rn * 1e3 - 2.19).abs() < 0.02);
    let step = superconductivity::rcsj_step(0.0, 0.0, 0.5, 1.0, 0.01).unwrap();
    assert!(step.0.is_finite() && step.1.is_finite());
    assert!(superconductivity::rcsj_step(0.0, 0.0, 0.5, 0.0, 0.01).is_err());
}

#[test]
fn radiation_models_match_larmor_and_poynting() {
    let q = ElectricCharge::new(ELEMENTARY_CHARGE);
    let a = Acceleration::new(1.0e15);
    let p = radiation::larmor_power(q, a).unwrap().value();
    assert!((p - 5.71e-24).abs() / 5.71e-24 < 1e-2);
    let lienard = radiation::lienard_power(
        q,
        Velocity::new(1.0e-3 * 299_792_458.0),
        Acceleration::new(0.0),
        a,
    )
    .unwrap()
    .value();
    assert!((lienard - p).abs() / p < 1e-5);

    let mut integral = 0.0;
    let n = 2000usize;
    let dt = core::f64::consts::PI / n as f64;
    let r = Length::new(1.0);
    for i in 0..=n {
        let th = i as f64 * dt;
        let e = radiation::radiation_electric_field(q, a, r, th)
            .unwrap()
            .value();
        let w = if i == 0 || i == n {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        integral += w * 8.854_187_818_8e-12 * 299_792_458.0 * e * e * th.sin();
    }
    integral *= 2.0 * core::f64::consts::PI * dt / 3.0;
    assert!((integral - p).abs() / p < 1e-5);
    assert!(
        radiation::lienard_power(q, Velocity::new(299_792_458.0), a, Acceleration::new(0.0))
            .is_err()
    );
}

#[test]
fn shielding_loss_and_absorption_models() {
    let sigma = ElectricalConductivity::new(5.80e7);
    let f = Frequency::new(1.0e6);
    let delta = em_waves::skin_depth(f, sigma, 1.0).unwrap().value();
    assert!((delta - 66.1e-6).abs() / 66.1e-6 < 1e-2);
    let a = em_waves::shielding_absorption_db(Length::new(1.0e-3), Length::new(delta)).unwrap();
    assert!((a - 131.4).abs() < 1.0);
    let r = em_waves::shielding_reflection_db(f, sigma, 1.0).unwrap();
    assert!((r - 108.0).abs() < 1.0);

    let eps_cu = em_waves::conductor_relative_permittivity(f, sigma).unwrap();
    let slab = em_waves::slab_coefficients(f, eps_cu, 1.0, Length::new(1.0e-3)).unwrap();
    assert!((slab.reflectance + slab.transmittance + slab.absorptance - 1.0).abs() < 1e-9);
    let empty = em_waves::slab_coefficients(f, eps_cu, 1.0, Length::new(0.0)).unwrap();
    assert!(empty.reflectance == 0.0 && empty.absorptance == 0.0);

    let (mu_p, mu_pp) = em_waves::debye_permeability(f, 200.0, Time::new(1.59e-7)).unwrap();
    assert!(mu_p > 1.0 && mu_pp > 0.0 && mu_pp <= 100.0);
    let p = em_waves::magnetic_loss_density(f, 100.0, MagneticFieldStrength::new(1.0))
        .unwrap()
        .value();
    assert!((p - 394.8).abs() / 394.8 < 1e-3);

    let (alpha, beta) =
        em_waves::propagation_constants(Frequency::new(2.45e9), 77.2, 9.20, 1.0).unwrap();
    assert!((alpha.value() - 26.84).abs() / 26.84 < 1e-3);
    assert!(beta.value() > 400.0);
    let approx = em_waves::low_loss_attenuation(Frequency::new(2.45e9), 77.2, 9.20)
        .unwrap()
        .value();
    assert!((approx - 26.89).abs() / 26.89 < 1e-2);
    let depth = em_waves::power_penetration_depth(alpha).unwrap().value();
    assert!((depth - 1.86e-2).abs() / 1.86e-2 < 1e-2);
}

#[test]
fn domain_wall_and_barkhausen_models() {
    let a = ExchangeStiffness::new(1.0e-11);
    let k = AnisotropyConstant::new(1.0e4);
    let delta = domains::bloch_wall_delta(a, k).unwrap().value();
    let width = domains::bloch_wall_width(a, k).unwrap().value();
    assert!((width - 99.3e-9).abs() / 99.3e-9 < 1e-2);
    assert!((width - core::f64::consts::PI * delta).abs() < 1e-18);
    let energy = domains::bloch_wall_energy(a, k).unwrap().value();
    assert!((energy - 1.265e-3).abs() / 1.265e-3 < 1e-2);
    let mid = domains::bloch_wall_angle(Length::new(0.0), Length::new(delta)).unwrap();
    assert!((mid - core::f64::consts::FRAC_PI_2).abs() < 1e-12);

    let j1 = domains::barkhausen_flux_jumps(42, 20, MagneticFluxDensity::new(0.1), 1.5).unwrap();
    let j2 = domains::barkhausen_flux_jumps(42, 20, MagneticFluxDensity::new(0.1), 1.5).unwrap();
    assert_eq!(j1, j2);
    let sum: f64 = j1.iter().map(|j| j.value()).sum();
    assert!((sum - 0.1).abs() < 1e-12);
    let v = domains::coil_pulse_voltage(
        100.0,
        Area::new(1.0e-6),
        MagneticFluxDensity::new(0.1),
        Time::new(1.0e-6),
    )
    .unwrap()
    .value();
    assert!((v - 10.0).abs() < 1e-9);
}

#[test]
fn spin_wave_and_llg_models() {
    let b0 = MagneticFluxDensity::new(0.1);
    let f0 = spin_wave::uniform_resonance_frequency(b0).unwrap().value();
    assert!((f0 / (2.0 * core::f64::consts::PI) - 2.8e9).abs() / 2.8e9 < 1e-2);

    let a = ExchangeStiffness::new(3.6e-12);
    let ms = SaturationMagnetization::new(1.4e5);
    let k = echo_em::magnetic_media::InverseLength::new(1.0e7);
    let fb = spin_wave::exchange_spin_wave_frequency(b0, a, ms, k)
        .unwrap()
        .value();
    assert!(fb > f0);

    let b = [
        MagneticFluxDensity::new(0.0),
        MagneticFluxDensity::new(0.0),
        b0,
    ];
    let tilt = 0.01_f64;
    let mut m = [tilt.sin(), 0.0, tilt.cos()];
    let period = 2.0 * core::f64::consts::PI / f0;
    let dt = period / 200.0;
    for _ in 0..2000 {
        m = spin_wave::llg_step(m, b, 0.0, Time::new(dt)).unwrap();
        let norm = (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
        assert!((norm - 1.0).abs() < 1e-12);
    }
    let gamma = spin_wave::ELECTRON_GYROMAGNETIC_RATIO;
    let rate = spin_wave::gilbert_relaxation_rate(b0, 0.01)
        .unwrap()
        .value();
    assert!((rate - 0.01 * gamma * 0.1 / (1.0 + 1e-4)).abs() / rate < 1e-12);
}

#[test]
fn rheology_models_scale_and_flow() {
    let tau1 = rheology::er_yield_stress(
        0.2,
        1000.0,
        2.5,
        echo_em::plasma::ElectricField::new(1.0e6),
        1.0,
    )
    .unwrap()
    .value();
    let tau2 = rheology::er_yield_stress(
        0.2,
        1000.0,
        2.5,
        echo_em::plasma::ElectricField::new(2.0e6),
        1.0,
    )
    .unwrap()
    .value();
    assert!((tau1 - 4.3).abs() < 0.2);
    assert!((tau2 / tau1 - 4.0).abs() < 1e-12);

    let zero = rheology::er_yield_stress(
        0.2,
        2.5,
        2.5,
        echo_em::plasma::ElectricField::new(1.0e6),
        1.0,
    )
    .unwrap()
    .value();
    assert!(zero == 0.0);

    let profile = rheology::bingham_slit_velocity(
        Pressure::new(500.0),
        Pressure::new(0.0),
        Length::new(5.0e-4),
        Viscosity::new(0.1),
        101,
    )
    .unwrap();
    let center = profile.velocities[50].value();
    assert!((center - 500.0 * 5.0e-4 / (2.0 * 0.1)).abs() < 1e-9);
    assert!(profile.velocities[0].value().abs() < 1e-12);

    let stuck = rheology::bingham_slit_velocity(
        Pressure::new(50.0),
        Pressure::new(100.0),
        Length::new(5.0e-4),
        Viscosity::new(0.1),
        11,
    )
    .unwrap();
    assert!(stuck.velocities.iter().all(|v| v.value() == 0.0));
    let _ = Voltage::new(0.0);
}
