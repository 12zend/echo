//! Independent model tests of the metallurgy module (T-0338).

use echo_continuum::metallurgy::{
    MetallurgyError, age_hardening, anneal, dislocation, grain_growth, hyperelasticity, martensite,
    quench, recrystallization, shape_memory, twinning,
};
use echo_core::units::{Dimensionless, Energy, Length, Pressure, Temperature, Time, Velocity};

const K_B: f64 = 1.380_649e-23;
const EV: f64 = 1.602_176_634e-19;

fn al_material(v0: f64) -> dislocation::DislocationMaterial {
    dislocation::DislocationMaterial {
        burgers: Length::new(2.8634e-10),
        critical_shear: Pressure::new(1.0e6),
        activation_energy: Energy::new(0.5 * EV),
        p: 0.5,
        q: 1.5,
        attempt_velocity: Velocity::new(v0),
    }
}

#[test]
fn dislocation_orowan_and_thermal_activation() {
    let mat = al_material(1.0e3);
    let tau = Pressure::new(0.5e6);
    let t = Temperature::new(293.15);

    // Peach–Koehler force per unit length is τ b.
    let f = dislocation::peach_koehler_force(tau, mat.burgers);
    assert!((f - 0.5e6 * 2.8634e-10).abs() < 1e-20);

    // Activation energy limits from the Kocks form.
    let g0 = dislocation::activation_energy(Pressure::new(0.0), &mat).unwrap();
    assert!((g0.value() - 0.5 * EV).abs() < 1e-25);
    let gc = dislocation::activation_energy(Pressure::new(1.0e6), &mat).unwrap();
    assert!(gc.value().abs() < 1e-25);
    assert!(matches!(
        dislocation::activation_energy(Pressure::new(1.1e6), &mat),
        Err(MetallurgyError::OutOfRange(_))
    ));

    // Velocity increases with stress and with a higher attempt velocity.
    let v_low = dislocation::dislocation_velocity(tau, t, K_B, &mat).unwrap();
    let v_high = dislocation::dislocation_velocity(Pressure::new(0.8e6), t, K_B, &mat).unwrap();
    assert!(v_high.value() > v_low.value());
    let mat_fast = al_material(2.0e3);
    let v_fast = dislocation::dislocation_velocity(tau, t, K_B, &mat_fast).unwrap();
    assert!((v_fast.value() / v_low.value() - 2.0).abs() < 1e-12);

    // Orowan relation γ̇ = ρ b v and its time integral.
    let rate = dislocation::orowan_strain_rate(1.0e12, mat.burgers, v_low).unwrap();
    let expected = 1.0e12 * 2.8634e-10 * v_low.value();
    assert!((rate.value() - expected).abs() <= 1e-12 * expected);
    let gamma = dislocation::shear_strain(rate, Time::new(10.0)).unwrap();
    assert!((gamma.value() - 10.0 * rate.value()).abs() < 1e-12);

    // Thermodynamic derivative of ΔG is negative and matches finite differences.
    let eps = 1.0e-2 * 1.0e6;
    let gp = dislocation::activation_energy(Pressure::new(0.5e6 + eps), &mat)
        .unwrap()
        .value();
    let gm = dislocation::activation_energy(Pressure::new(0.5e6 - eps), &mat)
        .unwrap()
        .value();
    let slope = -(gp - gm) / (2.0 * eps);
    let expected_slope =
        0.5 * EV * 1.5 * (1.0 - 0.5_f64.powf(0.5)).powf(0.5) * 0.5 * 0.5_f64.powf(-0.5) / 1.0e6;
    assert!((slope - expected_slope).abs() <= 1e-4 * expected_slope);
}

#[test]
fn twinning_schmid_shear_and_volume() {
    // Exact fcc twin shear from geometry.
    let derived = (6.0_f64.sqrt() / 6.0) * 3.0_f64.sqrt();
    assert!((twinning::FCC_TWIN_SHEAR - derived).abs() < 1e-15);

    // (111)[10-1] under [001] gives m = 1/√6.
    let m = twinning::schmid_factor([1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]).unwrap();
    assert!((m.value() - (1.0 / 6.0_f64).sqrt()).abs() < 1e-14);

    // Sign and normalization: scaling inputs must not change m.
    let scaled =
        twinning::schmid_factor([2.0, 2.0, 2.0], [3.0, 0.0, -3.0], [0.0, 5.0, 0.0]).unwrap();
    assert!(scaled.value() < 1e-14);

    let tau = twinning::resolved_shear_stress(Pressure::new(100.0e6), m).unwrap();
    assert!((tau.value() - 100.0e6 * m.value()).abs() < 1e-6);

    let f = twinning::twin_deformation_gradient(
        twinning::FCC_TWIN_SHEAR,
        [1.0, 1.0, 1.0],
        [1.0, 0.0, -1.0],
    )
    .unwrap();
    assert!((twinning::determinant3(&f) - 1.0).abs() < 1e-14);

    // A shear direction in the plane preserves volume; one with a normal component does not.
    let oblique =
        twinning::twin_deformation_gradient(0.5, [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]).unwrap();
    assert!((twinning::determinant3(&oblique) - 1.0).abs() < 1e-14);
    let not_orthogonal =
        twinning::twin_deformation_gradient(0.5, [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]).unwrap();
    assert!((twinning::determinant3(&not_orthogonal) - 1.5).abs() < 1e-14);

    let gamma =
        twinning::twin_shear_strain(Dimensionless::new(0.4), twinning::FCC_TWIN_SHEAR).unwrap();
    assert!((gamma.value() - 0.4 * twinning::FCC_TWIN_SHEAR).abs() < 1e-15);
    assert!(twinning::twin_shear_strain(Dimensionless::new(1.1), 0.7).is_err());
}

#[test]
fn recrystallization_jmak_and_arrhenius() {
    let k = 2.0e-3;
    let n = 2.0;
    assert_eq!(
        recrystallization::jmak_fraction(k, n, Time::new(0.0))
            .unwrap()
            .value(),
        0.0
    );
    let late = recrystallization::jmak_fraction(k, n, Time::new(1.0e4))
        .unwrap()
        .value();
    assert!((late - 1.0).abs() < 1e-12);

    // The rate is the time derivative: check with a central difference.
    let t = 20.0;
    let dt = 1e-4;
    let num = (recrystallization::jmak_fraction(k, n, Time::new(t + dt))
        .unwrap()
        .value()
        - recrystallization::jmak_fraction(k, n, Time::new(t - dt))
            .unwrap()
            .value())
        / (2.0 * dt);
    let rate = recrystallization::jmak_rate(k, n, Time::new(t))
        .unwrap()
        .value();
    assert!((num - rate).abs() <= 1e-6 * rate.abs());

    // Arrhenius ratio between two temperatures.
    let r = 8.314_462_618;
    let k1 = recrystallization::arrhenius_rate(1.0e10, 1.4e5, r, Temperature::new(500.0)).unwrap();
    let k2 = recrystallization::arrhenius_rate(1.0e10, 1.4e5, r, Temperature::new(600.0)).unwrap();
    let expected = (1.4e5 / r * (1.0 / 500.0 - 1.0 / 600.0)).exp();
    assert!((k2 / k1 - expected).abs() <= 1e-10 * expected);
}

#[test]
fn grain_growth_mean_field_law() {
    let gamma = 0.5;
    let mobility = 3.0e-13;
    let k = grain_growth::burke_turnbull_k(mobility, gamma).unwrap();
    assert!((k - 16.0 * mobility * gamma).abs() < 1e-22);

    let d0 = Length::new(1.0e-5);
    let d_end = grain_growth::grain_growth_diameter(d0, k, 2.0, Time::new(3600.0)).unwrap();
    let expected = (d0.value().powi(2) + k * 3600.0).sqrt();
    assert!((d_end.value() - expected).abs() < 1e-16);

    let pressure = grain_growth::grain_boundary_pressure(gamma, Length::new(1.0e-6)).unwrap();
    assert!((pressure.value() - 1.0e6).abs() < 1e-6);

    // Growth rate is the derivative of the diameter law.
    let t = 600.0;
    let dt = 1e-2;
    let num = (grain_growth::grain_growth_diameter(d0, k, 2.0, Time::new(t + dt))
        .unwrap()
        .value()
        - grain_growth::grain_growth_diameter(d0, k, 2.0, Time::new(t - dt))
            .unwrap()
            .value())
        / (2.0 * dt);
    let rate = grain_growth::grain_growth_rate(
        grain_growth::grain_growth_diameter(d0, k, 2.0, Time::new(t)).unwrap(),
        k,
        2.0,
    )
    .unwrap()
    .value();
    assert!((num - rate).abs() <= 1e-5 * rate.abs());
    assert!(grain_growth::grain_growth_diameter(d0, k, 2.0, Time::new(-1.0)).is_err());
}

#[test]
fn quench_lumped_capacitance() {
    let vol_heat = 4.71e6;
    let v_over_a = 5.0e-3;
    let h = 1000.0;
    let tau = quench::thermal_time_constant(vol_heat, h, Length::new(v_over_a)).unwrap();
    assert!((tau.value() - vol_heat * v_over_a / h).abs() < 1e-12);

    let t0 = Temperature::new(1123.15);
    let bath = Temperature::new(293.15);
    assert!(
        (quench::lumped_cooling(t0, bath, tau, Time::new(0.0))
            .unwrap()
            .value()
            - t0.value())
        .abs()
            < 1e-12
    );
    let late = quench::lumped_cooling(t0, bath, tau, Time::new(1.0e4)).unwrap();
    assert!((late.value() - bath.value()).abs() < 1e-6);

    // dT/dt matches a central difference of the closed-form temperature.
    let t = 30.0;
    let dt = 1e-4;
    let num = (quench::lumped_cooling(t0, bath, tau, Time::new(t + dt))
        .unwrap()
        .value()
        - quench::lumped_cooling(t0, bath, tau, Time::new(t - dt))
            .unwrap()
            .value())
        / (2.0 * dt);
    let rate = quench::lumped_cooling_rate(
        quench::lumped_cooling(t0, bath, tau, Time::new(t)).unwrap(),
        bath,
        tau,
    )
    .unwrap();
    assert!((num - rate).abs() <= 1e-6 * rate.abs());
}

#[test]
fn annealing_relaxation_and_hardness() {
    let r = 8.314_462_618;
    let tau0 = Time::new(1.0e-12);
    let tau = anneal::relaxation_time(tau0, 2.5e5, r, Temperature::new(873.15)).unwrap();
    let expected = 1.0e-12 * (2.5e5 / (r * 873.15)).exp();
    assert!((tau.value() - expected).abs() <= 1e-12 * expected);

    let sigma0 = Pressure::new(200.0e6);
    assert!(
        (anneal::residual_stress(sigma0, Time::new(0.0), tau)
            .unwrap()
            .value()
            - sigma0.value())
        .abs()
            < 1e-6
    );
    assert!(
        anneal::residual_stress(sigma0, Time::new(1.0e6), tau)
            .unwrap()
            .value()
            < 1e-3
    );

    let rate = anneal::relaxation_rate(sigma0, tau).unwrap();
    assert!((rate + sigma0.value() / tau.value()).abs() < 1e-12);

    let h_final = anneal::hardness(
        Pressure::new(2.5e9),
        Pressure::new(1.2e9),
        Dimensionless::new(1.0),
    )
    .unwrap();
    assert!((h_final.value() - 1.2e9).abs() < 1e-3);
    assert!(
        anneal::hardness(
            Pressure::new(2.5e9),
            Pressure::new(1.2e9),
            Dimensionless::new(1.1)
        )
        .is_err()
    );
}

#[test]
fn age_hardening_lsw_orowan_and_solute_balance() {
    let r0 = Length::new(1.0e-9);
    let k = 1.2e-30;
    assert!(
        (age_hardening::lsw_radius(r0, k, Time::new(0.0))
            .unwrap()
            .value()
            - r0.value())
        .abs()
            < 1e-22
    );
    let r = age_hardening::lsw_radius(r0, k, Time::new(1.0e5)).unwrap();
    assert!((r.value().powi(3) - (r0.value().powi(3) + k * 1.0e5)).abs() < 1e-30);

    // Rate matches central difference of r(t).
    let t = 2.0e4;
    let dt = 1.0;
    let num = (age_hardening::lsw_radius(r0, k, Time::new(t + dt))
        .unwrap()
        .value()
        - age_hardening::lsw_radius(r0, k, Time::new(t - dt))
            .unwrap()
            .value())
        / (2.0 * dt);
    let rate = age_hardening::lsw_rate(age_hardening::lsw_radius(r0, k, Time::new(t)).unwrap(), k)
        .unwrap()
        .value();
    assert!((num - rate).abs() <= 1e-4 * rate.abs());

    let spacing =
        age_hardening::interparticle_spacing(Dimensionless::new(0.03), Length::new(2.0e-9))
            .unwrap();
    let g = Pressure::new(26.0e9);
    let b = Length::new(2.8634e-10);
    let d = Length::new(4.0e-9);
    let core = Length::new(5.0e-10);
    let ds = age_hardening::orowan_increment(3.06, g, b, spacing, d, core).unwrap();
    let manual = 3.06 * g.value() * b.value() / (2.0 * std::f64::consts::PI * spacing.value())
        * (d.value() / (2.0 * core.value())).ln();
    assert!((ds.value() - manual).abs() <= 1e-10 * manual);

    // Log must be positive: d > 2 r_core is required.
    assert!(
        age_hardening::orowan_increment(3.06, g, b, spacing, Length::new(1.0e-9), core).is_err()
    );

    let c = age_hardening::dissolved_solute(0.04, Dimensionless::new(0.25), 0.04).unwrap();
    assert!((c + 0.25 * 0.04 - 0.04).abs() < 1e-15);
}

#[test]
fn martensite_fraction_and_bain_strain() {
    let ms = Temperature::new(573.15);
    let alpha = 0.011;
    assert_eq!(
        martensite::koistinen_marburger_fraction(ms, ms, alpha)
            .unwrap()
            .value(),
        0.0
    );
    let f = martensite::koistinen_marburger_fraction(Temperature::new(293.15), ms, alpha)
        .unwrap()
        .value();
    let expected = 1.0 - (-alpha * (573.15 - 293.15)).exp();
    assert!((f - expected).abs() < 1e-15);
    let f_colder = martensite::koistinen_marburger_fraction(Temperature::new(273.15), ms, alpha)
        .unwrap()
        .value();
    assert!(f_colder > f);

    let a_g = Length::new(0.362e-9);
    let a_m = Length::new(0.287e-9);
    let c_m = Length::new(0.304e-9);
    let stretches = martensite::bain_stretches(a_g, a_m, c_m).unwrap();
    let fmat = martensite::transformation_deformation_gradient(Dimensionless::new(1.0), stretches)
        .unwrap();
    let det = martensite::determinant(&fmat);
    let ratio = 2.0 * a_m.value().powi(2) * c_m.value() / a_g.value().powi(3);
    assert!((det - ratio).abs() < 1e-14);
    assert!(ratio > 1.0);

    let change =
        martensite::transformation_volume_change(Dimensionless::new(1.0), stretches).unwrap();
    assert!((change.value() - (ratio - 1.0)).abs() < 1e-14);
    assert!(martensite::koistinen_marburger_fraction(ms, ms, -1.0).is_err());
}

#[test]
fn shape_memory_reverse_transformation() {
    let a_s = Temperature::new(338.15);
    let a_f = Temperature::new(358.15);
    assert_eq!(
        shape_memory::reverse_fraction(Temperature::new(300.0), a_s, a_f)
            .unwrap()
            .value(),
        0.0
    );
    assert_eq!(
        shape_memory::reverse_fraction(Temperature::new(400.0), a_s, a_f)
            .unwrap()
            .value(),
        1.0
    );
    let mid = shape_memory::reverse_fraction(Temperature::new(348.15), a_s, a_f)
        .unwrap()
        .value();
    assert!((mid - 0.5).abs() < 1e-15);
    let quarter = shape_memory::reverse_fraction(Temperature::new(343.15), a_s, a_f)
        .unwrap()
        .value();
    assert!(quarter > 0.0 && quarter < 0.5);

    let eps = Dimensionless::new(0.06);
    let xi = shape_memory::reverse_fraction(Temperature::new(343.15), a_s, a_f).unwrap();
    let rec = shape_memory::recovery_strain(eps, xi).unwrap().value();
    let res = shape_memory::residual_strain(eps, xi).unwrap().value();
    assert!((rec + res - 0.06).abs() < 1e-15);
    assert!(res <= 0.06);
    assert!(
        shape_memory::reverse_fraction(
            Temperature::new(300.0),
            Temperature::new(360.0),
            Temperature::new(350.0)
        )
        .is_err()
    );
}

#[test]
fn neo_hookean_energy_and_stress() {
    let mu = Pressure::new(0.5e6);
    assert_eq!(
        hyperelasticity::neo_hookean_energy(mu, Dimensionless::new(1.0))
            .unwrap()
            .value(),
        0.0
    );
    let lambda = 2.0;
    let w = hyperelasticity::neo_hookean_energy(mu, Dimensionless::new(lambda))
        .unwrap()
        .value();
    let p = hyperelasticity::neo_hookean_nominal_stress(mu, Dimensionless::new(lambda))
        .unwrap()
        .value();
    let sigma = hyperelasticity::neo_hookean_true_stress(mu, Dimensionless::new(lambda))
        .unwrap()
        .value();
    assert!((p - mu.value() * (lambda - 1.0 / lambda.powi(2))).abs() < 1e-9);
    assert!((sigma - lambda * p).abs() < 1e-6);

    // Nominal stress is dW/dλ (central difference of the independent energy formula).
    let h = 1e-5;
    let dw = 0.5 * mu.value() * ((lambda + h).powi(2) + 2.0 / (lambda + h) - 3.0)
        - 0.5 * mu.value() * ((lambda - h).powi(2) + 2.0 / (lambda - h) - 3.0);
    let slope = dw / (2.0 * h);
    assert!((slope - p).abs() <= 1e-7 * p.abs());
    assert!(w > 0.0);

    // Small-strain slope tends to 3 μ.
    let eps = 1.0e-5;
    let p_plus = hyperelasticity::neo_hookean_nominal_stress(mu, Dimensionless::new(1.0 + eps))
        .unwrap()
        .value();
    let p_minus = hyperelasticity::neo_hookean_nominal_stress(mu, Dimensionless::new(1.0 - eps))
        .unwrap()
        .value();
    let e = (p_plus - p_minus) / (2.0 * eps);
    let expected_e = hyperelasticity::small_strain_modulus(mu).unwrap().value();
    assert!((e - expected_e).abs() <= 1e-6 * expected_e);

    // Load-controlled stretch solves P(λ) = target and unloading returns to 1.
    let target = Pressure::new(0.8e6);
    let lam = hyperelasticity::solve_uniaxial_stretch(mu, target, 1e-12).unwrap();
    let back = hyperelasticity::neo_hookean_nominal_stress(mu, lam).unwrap();
    assert!((back.value() - target.value()).abs() <= 1e-6 * target.value());
    let unloaded = hyperelasticity::solve_uniaxial_stretch(mu, Pressure::new(0.0), 1e-12).unwrap();
    assert_eq!(unloaded.value(), 1.0);
    assert!(hyperelasticity::neo_hookean_nominal_stress(mu, Dimensionless::new(0.0)).is_err());
}
