//! Independent checks of the tectonics models (T-0373).
//!
//! Each expected value is an analytic limit, a conservation statement, a scaling
//! invariant or a separate numerical method.

use echo_core::units::{
    Acceleration, Density, Force, Length, Pressure, Temperature, Time, Velocity,
};
use echo_geo::tectonics::{convection, heat, lithosphere, magnetism, plate, subduction};

fn close(a: f64, b: f64, rel: f64) -> bool {
    (a - b).abs() <= rel * b.abs().max(1.0e-300)
}

#[test]
fn plate_velocity_matches_angular_distance_formula_and_closes() {
    let radius = Length::new(6.371e6);
    let poles = [
        plate::EulerPole {
            lon: 0.4,
            lat: 0.3,
            omega: 2.3e-16,
        },
        plate::EulerPole {
            lon: -1.1,
            lat: -0.7,
            omega: -1.7e-16,
        },
        plate::EulerPole {
            lon: 2.4,
            lat: 1.0,
            omega: 0.9e-16,
        },
    ];
    let (lon, lat) = (1.9, -0.4);
    let point = plate::unit_vector(lon, lat);
    let v_cross = plate::surface_speed(poles[0], radius, lon, lat).value();
    let axis = plate::unit_vector(poles[0].lon, poles[0].lat);
    let dot = axis[0] * point[0] + axis[1] * point[1] + axis[2] * point[2];
    let delta = dot.clamp(-1.0, 1.0).acos();
    let v_analytic = radius.value() * poles[0].omega.abs() * delta.sin();
    assert!(
        close(v_cross, v_analytic, 1.0e-12),
        "{v_cross} vs {v_analytic}"
    );

    let omega: Vec<[f64; 3]> = poles.iter().map(|p| p.omega_vector()).collect();
    let ab = plate::relative_velocity(omega[0], omega[1], radius, lon, lat);
    let bc = plate::relative_velocity(omega[1], omega[2], radius, lon, lat);
    let ca = plate::relative_velocity(omega[2], omega[0], radius, lon, lat);
    for k in 0..3 {
        let sum = ab[k].value() + bc[k].value() + ca[k].value();
        assert!(sum.abs() <= 1.0e-12 * v_cross.max(1.0e-30));
    }
    let normal = [1.0, 0.0, 0.0];
    assert_eq!(
        plate::boundary_kind(
            [Velocity::new(1.0), Velocity::new(0.0), Velocity::new(0.0)],
            normal,
            0.2
        ),
        plate::BoundaryKind::Divergent
    );
    assert_eq!(
        plate::boundary_kind(
            [Velocity::new(-1.0), Velocity::new(0.0), Velocity::new(0.0)],
            normal,
            0.2
        ),
        plate::BoundaryKind::Convergent
    );
    assert_eq!(
        plate::boundary_kind(
            [Velocity::new(0.01), Velocity::new(2.0), Velocity::new(0.0)],
            normal,
            0.2
        ),
        plate::BoundaryKind::Transform
    );
}

#[test]
fn subduction_half_space_cooling_and_slab_geometry() {
    // erf(1) = 0.8427007929497149 (standard value).
    assert!((subduction::erf(1.0) - 0.8427007929497149).abs() < 1.0e-12);
    assert!((subduction::erf(-1.0) + 0.8427007929497149).abs() < 1.0e-12);

    // 80 Myr, kappa = 1e-6 m^2/s, ratio 0.90 -> h = 116.88 km (card ~117 km).
    let age = Time::new(80.0e6 * 3.156e7);
    let h = subduction::isotherm_depth(age, 1.0e-6, 0.90)
        .unwrap()
        .value();
    assert!(close(h / 1000.0, 116.884, 1.0e-4), "h={} km", h / 1000.0);

    let surface = Temperature::new(273.0);
    let mantle = Temperature::new(1573.0);
    let t0 =
        subduction::half_space_temperature(Length::new(0.0), age, 1.0e-6, surface, mantle).unwrap();
    assert!(close(t0.value(), 273.0, 1.0e-12));
    let t_mid = subduction::half_space_temperature(Length::new(h), age, 1.0e-6, surface, mantle)
        .unwrap()
        .value();
    assert!(close(t_mid, 1443.0, 1.0e-6), "T(h)={t_mid}");

    let dip = 30.0_f64.to_radians();
    let z = subduction::slab_depth(Length::new(200.0e3), Length::new(50.0e3), dip);
    assert!(close(z.value(), 150.0e3 * dip.tan(), 1.0e-12));
    assert_eq!(
        subduction::slab_depth(Length::new(10.0e3), Length::new(50.0e3), dip).value(),
        0.0
    );
}

#[test]
fn lithosphere_isostasy_flexure_and_relaxation() {
    let rho_c = Density::new(2700.0);
    let rho_m = Density::new(3300.0);
    let root = lithosphere::airy_root(Length::new(5000.0), rho_c, rho_m)
        .unwrap()
        .value();
    assert!(close(root, 22_500.0, 1.0e-12), "root={root}");
    let pratt =
        lithosphere::pratt_density(Length::new(0.0), Density::new(2700.0), Length::new(100.0e3))
            .unwrap()
            .value();
    assert!(close(pratt, 2700.0, 1.0e-12));

    let e = Pressure::new(70.0e9);
    let te = Length::new(30.0e3);
    let nu = 0.25;
    let d = lithosphere::flexural_rigidity(e, te, nu).unwrap();
    assert!(close(d, 1.68e23, 1.0e-6), "D={d}");
    let alpha = lithosphere::flexural_parameter(d, Density::new(600.0), Acceleration::new(9.8))
        .unwrap()
        .value();
    assert!(
        close(alpha / 1000.0, 103.4, 5.0e-3),
        "alpha={} km",
        alpha / 1000.0
    );
    let alpha_e24 =
        lithosphere::flexural_parameter(1.0e23, Density::new(600.0), Acceleration::new(9.8))
            .unwrap()
            .value();
    assert!(close(alpha_e24 / 1000.0, 90.8, 5.0e-3));

    // Flexure response to a cosine load vs analytic ODE solution, and both limits.
    let n = 64usize;
    let g = Acceleration::new(9.8);
    let drho = Density::new(600.0);
    let load_amp = 1.0e9_f64;
    for (length_m, expected_ratio_lo, expected_ratio_hi) in [
        (50.0e3, 0.0, 0.01),
        (400.0e3, 0.2, 0.8),
        (4000.0e3, 0.999, 1.001),
    ] {
        let spacing = Length::new(length_m / n as f64);
        let load: Vec<Pressure> = (0..n)
            .map(|j| {
                let angle = std::f64::consts::TAU * j as f64 / n as f64;
                Pressure::new(load_amp * angle.cos())
            })
            .collect();
        let profile = lithosphere::flexure_profile(&load, spacing, d, drho, g).unwrap();
        let k = std::f64::consts::TAU / length_m;
        let analytic = load_amp / (d * k.powi(4) + drho.value() * g.value());
        assert!(close(profile[0].value(), analytic, 1.0e-9));
        let local_airy = load_amp / (drho.value() * g.value());
        let ratio = profile[0].value() / local_airy;
        assert!(
            ratio > expected_ratio_lo && ratio < expected_ratio_hi,
            "length={length_m} ratio={ratio}"
        );
    }

    // Boussinesq displacement scales as 1/r.
    let e_pa = Pressure::new(70.0e9);
    let w1 = lithosphere::boussinesq_point_displacement(
        Force::new(1.0e9),
        Length::new(1000.0),
        e_pa,
        nu,
    )
    .unwrap()
    .value();
    let w2 = lithosphere::boussinesq_point_displacement(
        Force::new(1.0e9),
        Length::new(2000.0),
        e_pa,
        nu,
    )
    .unwrap()
    .value();
    assert!(close(w1 / w2, 2.0, 1.0e-12));

    // Maxwell time 1e21 / 1e11 = 1e10 s = 317 yr.
    let tau = lithosphere::maxwell_time(1.0e21, Pressure::new(1.0e11))
        .unwrap()
        .value();
    assert!(close(tau, 1.0e10, 1.0e-12));
    assert!(close(tau / (3.15576e7), 316.9, 2.0e-3));

    let u =
        lithosphere::maxwell_relaxation(Length::new(100.0), Time::new(tau), Time::new(tau), 400)
            .unwrap()
            .value();
    assert!(close(u, 100.0 * (-1.0_f64).exp(), 1.0e-8));

    let d0 = lithosphere::ice_load_depression(Length::new(3000.0), Density::new(917.0), rho_m)
        .unwrap()
        .value();
    assert!(close(d0, 917.0 * 3000.0 / 3300.0, 1.0e-12));
    let up =
        lithosphere::postglacial_uplift(Length::new(d0), Time::new(tau), Time::new(3.0 * tau), 400)
            .unwrap()
            .value();
    assert!(close(up, d0 * (1.0 - (-3.0_f64).exp()), 1.0e-7));
}

#[test]
fn magnetism_dipole_diffusion_reversals_and_rikitake() {
    let moment = 7.7e22;
    let r = Length::new(6.371e6);
    let pole = magnetism::dipole_surface_field(moment, r, 0.0);
    let equator = magnetism::dipole_surface_field(moment, r, std::f64::consts::FRAC_PI_2);
    let analytic_pole =
        magnetism::VACUUM_PERMEABILITY * moment / (2.0 * std::f64::consts::PI * r.value().powi(3));
    assert!(close(pole, analytic_pole, 1.0e-12), "pole={pole}");
    assert!(close(pole / equator, 2.0, 1.0e-12));

    let sigma = 7.0e5;
    let eta = magnetism::magnetic_diffusivity(sigma).unwrap();
    assert!(close(
        eta,
        1.0 / (magnetism::VACUUM_PERMEABILITY * sigma),
        1.0e-12
    ));
    assert!(close(eta, 1.14, 2.0e-2), "eta={eta}");
    let tau = magnetism::magnetic_diffusion_time(Length::new(2000.0e3), eta)
        .unwrap()
        .value();
    assert!(tau / (1.0e5 * 3.15576e7) > 0.9 && tau / (1.0e5 * 3.15576e7) < 1.2);
    let rm =
        magnetism::magnetic_reynolds(Velocity::new(5.0e-4), Length::new(3480.0e3), eta).unwrap();
    assert!(rm > 1000.0 && rm < 2000.0, "Rm={rm}");

    let mean = Time::new(2.5e5 * 3.15576e7);
    let a = magnetism::reversal_intervals(mean, 4000, 42).unwrap();
    let b = magnetism::reversal_intervals(mean, 4000, 42).unwrap();
    assert_eq!(a, b);
    let sample_mean: f64 = a.iter().map(|t| t.value()).sum::<f64>() / a.len() as f64;
    assert!(
        (sample_mean - mean.value()).abs() < 0.08 * mean.value(),
        "mean={sample_mean}"
    );
    assert!(a.iter().all(|t| t.value() > 0.0));

    let (mu, param_a) = (0.7, 1.3);
    let eq = magnetism::rikitake_equilibrium(mu, param_a).unwrap();
    let deriv = magnetism::rikitake_derivative(eq, mu, param_a);
    assert!(deriv.iter().all(|v| v.abs() < 1.0e-12));
    assert!(close(eq[0] * eq[1], 1.0, 1.0e-12));
    let j = magnetism::rikitake_jacobian(eq, mu, param_a);
    let v = [eq[0], -eq[1], 0.0];
    for i in 0..3 {
        let jv = j[i][0] * v[0] + j[i][1] * v[1] + j[i][2] * v[2];
        assert!((jv + 2.0 * mu * v[i]).abs() < 1.0e-12, "row {i}: {jv}");
    }
}

#[test]
fn convection_onset_and_nusselt() {
    let ra = convection::rayleigh_number(
        Density::new(3300.0),
        3.0e-5,
        1000.0,
        Length::new(2.891e6),
        1.0e-6,
        1.0e21,
        Acceleration::new(9.8),
    )
    .unwrap();
    assert!(ra > 1.0e7 && ra < 5.0e7, "Ra={ra}");

    let ra_c = 27.0 * std::f64::consts::PI.powi(4) / 4.0;
    assert!(close(
        convection::critical_rayleigh_2d_free_slip(),
        ra_c,
        1.0e-15
    ));
    let k_c = std::f64::consts::PI / 2.0_f64.sqrt();
    let growth = convection::linear_growth_rate(ra_c, k_c, 1);
    assert!(growth.abs() < 1.0e-9, "growth={growth}");
    assert!(convection::linear_growth_rate(ra_c * 1.01, k_c, 1) > 0.0);

    assert_eq!(convection::nusselt_number(ra_c * 0.5), 1.0);
    let nu = convection::nusselt_number(ra_c * 8.0);
    assert!(close(nu, 2.0, 1.0e-12));
}

#[test]
fn heat_flow_and_steady_profile() {
    assert!(close(heat::fourier_heat_flow(2.5, 0.025), 0.0625, 1.0e-12));
    let h = Length::new(35.0e3);
    let qs = heat::surface_heat_flow(0.030, 1.0e-6, h);
    assert!(close(qs, 0.065, 1.0e-12));
    let qb = heat::bottom_heat_flow(qs, 1.0e-6, h).unwrap();
    assert!(close(qb, 0.030, 1.0e-12));

    let ts = Temperature::new(273.0);
    let k = 2.7;
    let a = 1.0e-6;
    let z = Length::new(10.0e3);
    let t = heat::steady_temperature(z, h, ts, qs, k, a)
        .unwrap()
        .value();
    assert!(close(
        t,
        273.0 + (qs * z.value() - 0.5 * a * z.value().powi(2)) / k,
        1.0e-12
    ));

    // PDE residual at two points by central differences (quadratic is exact).
    let dz = 500.0;
    for z_mid in [8.0e3, 22.0e3] {
        let tp = heat::steady_temperature(Length::new(z_mid + dz), h, ts, qs, k, a)
            .unwrap()
            .value();
        let tc = heat::steady_temperature(Length::new(z_mid), h, ts, qs, k, a)
            .unwrap()
            .value();
        let tm = heat::steady_temperature(Length::new(z_mid - dz), h, ts, qs, k, a)
            .unwrap()
            .value();
        let residual = k * (tp - 2.0 * tc + tm) / (dz * dz) + a;
        assert!(residual.abs() < 1.0e-12, "residual={residual}");
        let flux = k * (tp - tm) / (2.0 * dz);
        assert!(close(flux, qs - a * z_mid, 1.0e-9));
    }

    let profile = heat::steady_temperature_profile(h, 11, ts, qs, k, a).unwrap();
    assert_eq!(profile.len(), 11);
    assert_eq!(profile[0].0.value(), 0.0);
    assert!(close(profile[10].0.value(), h.value(), 1.0e-12));
}
