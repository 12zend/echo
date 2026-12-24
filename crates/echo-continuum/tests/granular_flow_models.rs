//! Independent checks of the T-0340 granular-flow models.
//!
//! Terms: PH-04-014, PH-04-015, PH-04-017, PH-04-024, PH-04-026,
//! PH-04-027, PH-04-056, PH-04-059, PH-04-061

use echo_continuum::granular_flow::{
    self as gf, adhesion, avalanche, brazil_nut, caking, dilatancy, dust, erosion, segregation,
    wear,
};
use echo_core::units::{
    Acceleration, Density, Dimensionless, Force, Length, Pressure, Time, Velocity, Volume,
};

#[test]
fn wear_matches_archard_and_conserves_volume() {
    let k = Dimensionless::new(1.0e-4);
    let f = Force::new(100.0);
    let h = Pressure::new(2.0e9);
    let s = Length::new(1.0);
    let a = Length::new(1.0e-3);
    let field = wear::wear_field(k, f, h, s, a, 112, 32).unwrap();
    let expected = k.value() * f.value() * s.value() / h.value();
    let rel = (field.removed_volume.value() - expected).abs() / expected;
    assert!(rel < 0.02, "volume error {rel}");
    assert!(field.history.len() == 33);
    let last = field.history.last().unwrap().1.value();
    assert_eq!(last, field.removed_volume.value());
    let zero = wear::wear_field(k, f, h, Length::new(0.0), a, 32, 4).unwrap();
    assert_eq!(zero.removed_volume.value(), 0.0);
}

#[test]
fn erosion_threshold_angles_and_mass_balance() {
    let peak = (0..=1800)
        .map(|i| {
            let a = i as f64 / 1800.0 * core::f64::consts::FRAC_PI_2;
            (
                a,
                erosion::ductile_angle_factor(Dimensionless::new(a))
                    .unwrap()
                    .value(),
            )
        })
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
        .unwrap()
        .0
        .to_degrees();
    assert!((20.0..=30.0).contains(&peak), "peak {peak}");
    let zero = erosion::shear_erosion_rate(
        1.0,
        Pressure::new(0.5),
        Pressure::new(1.0),
        Dimensionless::new(1.5),
    )
    .unwrap();
    assert_eq!(zero.value(), 0.0);
    let r1 = erosion::shear_erosion_rate(
        2.0,
        Pressure::new(2.0),
        Pressure::new(1.0),
        Dimensionless::new(1.5),
    )
    .unwrap()
    .value();
    let r2 = erosion::shear_erosion_rate(
        2.0,
        Pressure::new(4.0),
        Pressure::new(1.0),
        Dimensionless::new(1.5),
    )
    .unwrap()
    .value();
    assert!((r2 / r1 - 3.0_f64.powf(1.5)).abs() < 1e-12);
    let field = erosion::erode_wavy_surface(
        4.0e-9,
        Velocity::new(50.0),
        Dimensionless::new(2.0),
        Density::new(2500.0),
        gf::ArealMass::new(1.0),
        Dimensionless::new(0.5),
        Length::new(0.002),
        Length::new(0.02),
        Length::new(0.02),
        32,
    )
    .unwrap();
    let dx = 0.02 / 32.0;
    let geom = 2500.0 * dx * dx * field.depth.iter().map(|d| d.value()).sum::<f64>();
    let rel = (geom - field.removed_mass.value()).abs() / field.removed_mass.value();
    assert!(rel < 1e-12);
}

#[test]
fn adhesion_jkr_dmt_and_hertz_limits() {
    let w = gf::SurfaceEnergy::new(0.05);
    let r = Length::new(5.0e-4);
    let e = Pressure::new(7.0e10);
    let pull = adhesion::jkr_pull_off(w, r).unwrap().value();
    let analytic = 1.5 * core::f64::consts::PI * 0.05 * 5.0e-4;
    assert!((pull - analytic).abs() / analytic < 1e-14);
    let dmt = adhesion::dmt_pull_off(w, r).unwrap().value();
    assert!((dmt / pull - 4.0 / 3.0).abs() < 1e-14);
    // W = 0 Hertz contact radius via the JKR load relation.
    let p = 1.0e-4;
    let a = adhesion::hertz_contact_radius(Force::new(p), r, e)
        .unwrap()
        .value();
    let p_back = adhesion::jkr_normal_load(Length::new(a), gf::SurfaceEnergy::new(0.0), r, e)
        .unwrap()
        .value();
    assert!((p_back - p).abs() / p < 1e-12);
    let a_zero = adhesion::jkr_contact_radius(Force::new(p), w, r, e).unwrap();
    assert!(a_zero.value() > a);
    let curve = adhesion::jkr_force_displacement(w, r, e, 20).unwrap();
    assert_eq!(curve.len(), 20);
    assert!(curve[0].load.value() < 0.0);
}

#[test]
fn segregation_conserves_and_reaches_logistic_profile() {
    let cells = 32usize;
    let dz = Length::new(0.05 / cells as f64);
    let d = gf::Diffusivity::new(1.0e-5);
    let u = Velocity::new(4.0e-4);
    let dt_bound = 0.35 * (dz.value() * dz.value() / d.value()).min(dz.value() / u.value());
    let dt = Time::new(dt_bound);
    let mut phi = vec![0.5; cells];
    let before: f64 = phi.iter().sum::<f64>() * dz.value();
    for _ in 0..4000 {
        segregation::segregation_step(&mut phi, d, u, dz, dt).unwrap();
    }
    let after: f64 = phi.iter().sum::<f64>() * dz.value();
    assert!((after - before).abs() / before < 1e-12);
    // Identical species: no change.
    let mut same = vec![0.5; cells];
    segregation::segregation_step(&mut same, d, Velocity::new(0.0), dz, dt).unwrap();
    assert!(same.iter().all(|v| (*v - 0.5).abs() < 1e-15));
    let top = segregation::segregation_stationary_top(d, u, dz, cells).unwrap();
    assert!(phi[cells - 1] > 0.5);
    assert!((phi[cells - 1] - top.value()).abs() / top.value() < 5e-3);
    // Unstable time step is rejected.
    let bad = segregation::segregation_step(&mut phi, d, u, dz, Time::new(10.0 * dt.value()));
    assert!(bad.is_err());
}

#[test]
fn avalanche_reproduces_kinematics_and_thresholds() {
    let mu_s = Dimensionless::new(0.60);
    let mu_k = Dimensionless::new(0.45);
    let theta = Dimensionless::new(0.70);
    let g = Acceleration::new(9.80665);
    let dt = 5.0e-4;
    let steps = 1000;
    let path = avalanche::block_slide(theta, mu_s, mu_k, g, Time::new(dt), steps).unwrap();
    let t = steps as f64 * dt;
    let a = 9.80665 * (0.70_f64.sin() - 0.45 * 0.70_f64.cos());
    let expected = 0.5 * a * t * t;
    let got = path.last().unwrap().distance.value();
    assert!((got - expected).abs() / expected < 1e-12);
    let stop_theta = 0.50; // tan(0.50) = 0.546 < mu_s = 0.60, so no start.
    let still = avalanche::block_slide(
        Dimensionless::new(stop_theta),
        mu_s,
        mu_k,
        g,
        Time::new(dt),
        10,
    )
    .unwrap();
    assert!(
        still
            .iter()
            .all(|s| !s.sliding && s.distance.value() == 0.0)
    );
    let start = avalanche::start_slope_threshold(mu_s).unwrap().value();
    let stop = avalanche::stop_slope_threshold(mu_k).unwrap().value();
    assert!(start > stop);
    let _ = avalanche::sliding_acceleration(theta, mu_k, g).unwrap();
}

#[test]
fn dust_threshold_and_transport_laws() {
    let rho_p = Density::new(2650.0);
    let rho_a = Density::new(1.225);
    let g = Acceleration::new(9.80665);
    let d = Length::new(2.5e-4);
    let a = Dimensionless::new(0.1);
    let ut = dust::threshold_friction_velocity(rho_p, rho_a, g, d, a).unwrap();
    let ut2 = dust::threshold_friction_velocity(rho_p, rho_a, g, Length::new(4.0 * d.value()), a)
        .unwrap();
    assert!((ut2.value() / ut.value() - 2.0).abs() < 1e-12);
    let zero = dust::transport_rate(
        Velocity::new(0.99 * ut.value()),
        ut,
        rho_a,
        g,
        Dimensionless::new(1.0),
    )
    .unwrap();
    assert_eq!(zero.value(), 0.0);
    let q_low = dust::transport_rate(
        Velocity::new(100.0 * ut.value()),
        ut,
        rho_a,
        g,
        Dimensionless::new(1.0),
    )
    .unwrap()
    .value();
    let q_high = dust::transport_rate(
        Velocity::new(200.0 * ut.value()),
        ut,
        rho_a,
        g,
        Dimensionless::new(1.0),
    )
    .unwrap()
    .value();
    let slope = (q_high / q_low).ln() / 2.0_f64.ln();
    assert!((slope - 3.0).abs() < 0.01, "slope {slope}");
}

#[test]
fn dilatancy_integrates_and_conserves_geometry() {
    let psi = 0.2_f64;
    let gamma = 0.15_f64;
    let e0 = 0.55_f64;
    let path = dilatancy::shear_layer(
        Length::new(0.1),
        Dimensionless::new(e0),
        Dimensionless::new(psi),
        Dimensionless::new(gamma),
        50,
    )
    .unwrap();
    let last = path.last().unwrap();
    assert!((last.volumetric_strain.value() - gamma * psi.tan()).abs() < 1e-13);
    let expected_h = 0.1 * (1.0 + last.void_ratio.value()) / (1.0 + e0);
    assert!((last.height.value() - expected_h).abs() < 1e-13);
    let zero = dilatancy::shear_layer(
        Length::new(0.1),
        Dimensionless::new(e0),
        Dimensionless::new(0.0),
        Dimensionless::new(gamma),
        10,
    )
    .unwrap();
    assert_eq!(zero.last().unwrap().volumetric_strain.value(), 0.0);
    let phi_p = dilatancy::peak_friction_angle(Dimensionless::new(0.5), Dimensionless::new(psi))
        .unwrap()
        .value();
    assert!((phi_p - 0.5 - 0.8 * psi).abs() < 1e-14);
}

#[test]
fn caking_capillary_laws_and_volume_conservation() {
    let gamma = gf::SurfaceEnergy::new(0.0728);
    let r = Length::new(5.0e-5);
    let theta = Dimensionless::new(0.35);
    let plane = caking::capillary_force_sphere_plane(r, gamma, theta)
        .unwrap()
        .value();
    let expected = 4.0 * core::f64::consts::PI * 5.0e-5 * 0.0728 * 0.35_f64.cos();
    assert!((plane - expected).abs() / expected < 1e-14);
    let two = caking::capillary_force_spheres(r, r, gamma, theta)
        .unwrap()
        .value();
    assert!((two / plane - 0.5).abs() < 1e-14);
    let far = caking::capillary_force_spheres(r, Length::new(5.0e5), gamma, theta)
        .unwrap()
        .value();
    assert!((far - plane).abs() / plane < 1e-8);
    let w = caking::surface_work(
        gf::SurfaceEnergy::new(0.05),
        gf::SurfaceEnergy::new(0.02),
        gamma,
    )
    .unwrap();
    assert!(w.value() > 0.0);
    let young = caking::contact_angle_young(
        gf::SurfaceEnergy::new(0.02 + 0.0728 * 0.35_f64.cos()),
        gf::SurfaceEnergy::new(0.02),
        gamma,
    )
    .unwrap();
    assert!((young.value() - 0.35).abs() < 1e-12);
    let merged = caking::merge_bridges(&[Volume::new(1.0e-12), Volume::new(2.0e-12)]).unwrap();
    assert_eq!(merged.value(), 3.0e-12);
}

#[test]
fn brazil_nut_gamma_mass_and_rise() {
    let params = brazil_nut::BrazilNutParams {
        amplitude: Length::new(0.002),
        frequency: echo_core::units::Frequency::new(18.0),
        gravity: Acceleration::new(9.80665),
        small_radius: Length::new(1.5e-3),
        large_radius: Length::new(4.5e-3),
        container_width: Length::new(0.018),
        container_height: Length::new(0.032),
        density: Density::new(1000.0),
        friction: Dimensionless::new(0.3),
        dt: Time::new(1.0e-4),
        cycles: 20,
        steps_per_cycle: 556,
        settle_steps: 1200,
        seed: 40,
    };
    let out = brazil_nut::simulate_brazil_nut(&params).unwrap();
    let omega = core::f64::consts::TAU * 18.0;
    let gamma = 0.002 * omega * omega / 9.80665;
    assert!((out.gamma.value() - gamma).abs() < 1e-12);
    let mass_expected = 1000.0
        * core::f64::consts::PI
        * (out.small_count as f64 * 1.5e-3 * 1.5e-3 + 4.5e-3 * 4.5e-3);
    assert!((out.total_mass.value() - mass_expected).abs() / mass_expected < 1e-12);
    assert!(out.small_count >= 20, "small count {}", out.small_count);
    let rise = out.final_large_height.value() - out.initial_large_height.value();
    println!(
        "brazil nut: small={} initial={:.4} final={:.4} rise={:.4}",
        out.small_count,
        out.initial_large_height.value(),
        out.final_large_height.value(),
        rise
    );
    assert!(rise > 0.0, "intruder did not rise: {rise}");
    assert!(out.disks.len() == out.small_count + 1);
}
