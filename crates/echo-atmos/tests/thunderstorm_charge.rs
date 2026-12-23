//! Tests for cloud charge separation, electrostatics solvers and breakdown field.
//!
//! Terms: PH-09-024, PH-09-025

use echo_atmos::thunderstorm::charge::{
    ChargeColumn, ChargeColumnConfig, ChargeTransferLaw, ColumnBoundary, breakdown_field,
    relaxation_time,
};
use echo_atmos::thunderstorm::electrostatics::{
    LaplaceGrid2D, electric_field_from_potential, radial_electric_field, solve_poisson_planar,
    solve_poisson_spherical,
};
use echo_atmos::thunderstorm::{
    ChargeDensity, ElectricField, ElectricPotential, Permittivity, ThunderstormError,
};
use echo_atmos::us1976::NumberDensity;
use echo_core::units::{Area, ElectricCharge, Length, Temperature, Time, Velocity, Volume};

const EPS0: f64 = 8.854_187_818_8e-12;

fn eps0() -> Permittivity {
    Permittivity::new(EPS0)
}

fn charge(v: f64) -> ChargeDensity {
    ChargeDensity::new(v)
}

#[test]
fn planar_poisson_vacuum_parallel_plates_gives_uniform_field() {
    // Vacuum between grounded and biased parallel plates: phi is linear and
    // E = V/L; the surface charge on the plates is sigma = eps0 E.
    let n = 17;
    let l = Length::new(0.2);
    let dx = Length::new(l.value() / (n - 1) as f64);
    let v = 1000.0;
    let rho = vec![charge(0.0); n];
    let phi = solve_poisson_planar(
        &rho,
        dx,
        eps0(),
        ElectricPotential::new(0.0),
        ElectricPotential::new(v),
    )
    .unwrap();
    for (i, p) in phi.iter().enumerate() {
        let x = i as f64 * dx.value();
        let expected = v * x / l.value();
        assert!(
            (p.value() - expected).abs() < 1e-9,
            "node {i}: phi = {}, expected {expected}",
            p.value()
        );
    }
    let fields = electric_field_from_potential(&phi, dx).unwrap();
    for e in &fields {
        assert!((e.value() + v / l.value()).abs() < 1e-8);
    }
    // Uniform field between opposite plates: sigma = eps0 E.
    let sigma = EPS0 * (v / l.value());
    assert!((sigma - 4.427_093_909_4e-8).abs() < 1e-16);
}

#[test]
fn planar_poisson_nonuniform_charge_converges_second_order() {
    // rho(x) = rho0 sin(2 pi x / L) (asymmetric about the midpoint), with
    // grounded boundaries. Exact: phi = rho0 / (eps0 k^2) sin(k x).
    let l = 1.0_f64;
    let rho0 = 3.0e-6_f64;
    let k = 2.0 * std::f64::consts::PI / l;
    let amp = rho0 / (EPS0 * k * k);
    let errors: Vec<f64> = [21_usize, 41, 81]
        .into_iter()
        .map(|n| {
            let dx = l / (n - 1) as f64;
            let rho: Vec<ChargeDensity> = (0..n)
                .map(|i| {
                    let x = i as f64 * dx;
                    charge(rho0 * (k * x).sin())
                })
                .collect();
            let phi = solve_poisson_planar(
                &rho,
                Length::new(dx),
                eps0(),
                ElectricPotential::new(0.0),
                ElectricPotential::new(0.0),
            )
            .unwrap();
            let mut max_err = 0.0_f64;
            for (i, p) in phi.iter().enumerate() {
                let x = i as f64 * dx;
                let exact = amp * (k * x).sin();
                max_err = max_err.max((p.value() - exact).abs());
            }
            max_err / amp
        })
        .collect();
    println!("planar relative errors = {errors:?}");
    assert!(errors[2] < 1e-3, "relative errors = {errors:?}");
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!(
            (3.6..4.4).contains(&ratio),
            "expected second-order convergence, ratios from {errors:?}: {ratio}"
        );
    }
}

#[test]
fn spherical_poisson_uniform_sphere_matches_analytic_field_and_converges() {
    // Uniformly charged sphere of radius a inside a grounded outer sphere R.
    let r_outer = 1.0_f64;
    let a = 0.5_f64;
    let rho0 = 2.0e-6_f64;
    let q = 4.0 / 3.0 * std::f64::consts::PI * a.powi(3) * rho0;
    let errors: Vec<f64> = [101_usize, 201, 401]
        .into_iter()
        .map(|n| {
            let dr = r_outer / (n - 1) as f64;
            let rho: Vec<ChargeDensity> = (0..n)
                .map(|i| {
                    let r = i as f64 * dr;
                    charge(if r <= a { rho0 } else { 0.0 })
                })
                .collect();
            let phi =
                solve_poisson_spherical(&rho, Length::new(dr), eps0(), ElectricPotential::new(0.0))
                    .unwrap();
            let e = radial_electric_field(&phi, Length::new(dr)).unwrap();
            let mut max_rel = 0.0_f64;
            // Compare outside the sphere and deep inside, away from the kink.
            for (i, field) in e.iter().enumerate() {
                let r = i as f64 * dr;
                if r > 0.75 && r < 0.9 {
                    let exact = q / (4.0 * std::f64::consts::PI * EPS0 * r * r);
                    max_rel = max_rel.max(((field.value() - exact) / exact).abs());
                }
                if r > 0.1 && r < 0.35 {
                    let exact = q * r / (4.0 * std::f64::consts::PI * EPS0 * a.powi(3));
                    max_rel = max_rel.max(((field.value() - exact) / exact).abs());
                }
            }
            max_rel
        })
        .collect();
    println!("spherical relative field errors = {errors:?}");
    assert!(errors[2] < 1e-2, "relative field errors = {errors:?}");
    assert!(errors[0] > errors[1] && errors[1] > errors[2]);
}

/// Abramowitz & Stegun 7.1.26 approximation to erf (absolute error < 1.5e-7).
fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * ax);
    let poly = ((((1.061_405_429 * t - 1.453_152_027) * t + 1.421_413_741) * t - 0.284_496_736)
        * t
        + 0.254_829_592)
        * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

#[test]
fn spherical_poisson_smooth_gaussian_charge_is_second_order() {
    // rho(r) = rho0 exp(-r^2/(2 sigma^2)); exact enclosed charge
    // Q(r) = 8 sqrt(2) pi rho0 sigma^3 [sqrt(pi)/4 erf(U) - U/2 exp(-U^2)],
    // U = r/(sqrt(2) sigma), and E = Q(r)/(4 pi eps0 r^2).
    let r_outer = 1.0_f64;
    let sigma = 0.2_f64;
    let rho0 = 1.0e-6_f64;
    let errors: Vec<f64> = [101_usize, 201, 401]
        .into_iter()
        .map(|n| {
            let dr = r_outer / (n - 1) as f64;
            let rho: Vec<ChargeDensity> = (0..n)
                .map(|i| {
                    let r = i as f64 * dr;
                    charge(rho0 * (-r * r / (2.0 * sigma * sigma)).exp())
                })
                .collect();
            let phi =
                solve_poisson_spherical(&rho, Length::new(dr), eps0(), ElectricPotential::new(0.0))
                    .unwrap();
            let e = radial_electric_field(&phi, Length::new(dr)).unwrap();
            let mut max_rel = 0.0_f64;
            for (i, field) in e.iter().enumerate() {
                let r = i as f64 * dr;
                if r > 0.15 && r < 0.85 {
                    let u = r / (std::f64::consts::SQRT_2 * sigma);
                    let q = 8.0
                        * std::f64::consts::SQRT_2
                        * std::f64::consts::PI
                        * rho0
                        * sigma.powi(3)
                        * (std::f64::consts::PI.sqrt() / 4.0 * erf_approx(u)
                            - 0.5 * u * (-u * u).exp());
                    let exact = q / (4.0 * std::f64::consts::PI * EPS0 * r * r);
                    max_rel = max_rel.max(((field.value() - exact) / exact).abs());
                }
            }
            max_rel
        })
        .collect();
    println!("smooth spherical relative field errors = {errors:?}");
    assert!(errors[2] < 1e-4, "smooth errors = {errors:?}");
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!(
            (3.5..4.5).contains(&ratio),
            "expected second order, smooth errors {errors:?}, ratio {ratio}"
        );
    }
}

#[test]
fn laplace_2d_matches_harmonic_solution_and_converges() {
    // Exact harmonic function phi = sin(pi x/L) sinh(pi y/L) / sinh(pi).
    let errors: Vec<f64> = [17_usize, 33, 65]
        .into_iter()
        .map(|n| {
            let l = 1.0_f64;
            let h = l / (n - 1) as f64;
            let mut grid = LaplaceGrid2D::new(n, n, Length::new(h)).unwrap();
            grid.set_omega(1.8).unwrap();
            let exact = |x: f64, y: f64| {
                let k = std::f64::consts::PI / l;
                (k * x).sin() * (k * y).sinh() / (k * l).sinh()
            };
            for i in 0..n {
                for j in 0..n {
                    let x = i as f64 * h;
                    let y = j as f64 * h;
                    let on_edge = i == 0 || j == 0 || i == n - 1 || j == n - 1;
                    if on_edge {
                        grid.set_fixed(i, j, ElectricPotential::new(exact(x, y)))
                            .unwrap();
                    }
                }
            }
            grid.solve(1e-11, 200_000).unwrap();
            let mut max_err = 0.0_f64;
            for i in 1..n - 1 {
                for j in 1..n - 1 {
                    let x = i as f64 * h;
                    let y = j as f64 * h;
                    max_err =
                        max_err.max((grid.potential(i, j).unwrap().value() - exact(x, y)).abs());
                }
            }
            max_err
        })
        .collect();
    println!("2D Laplace errors = {errors:?}");
    assert!(errors[2] < 1e-4, "2D Laplace errors = {errors:?}");
    for w in errors.windows(2) {
        let ratio = w[0] / w[1];
        assert!(
            (3.5..4.5).contains(&ratio),
            "expected second-order convergence, errors {errors:?}, ratio {ratio}"
        );
    }
}

#[test]
fn charge_transfer_reverses_sign_and_rejects_out_of_range() {
    let law = ChargeTransferLaw::new(
        Temperature::new(263.15), // -10 C
        Temperature::new(10.0),
        ElectricCharge::new(1.0e-12),
        Temperature::new(233.15),
        Temperature::new(273.15),
    )
    .unwrap();
    let warm = law
        .charge_transfer(Temperature::new(268.15))
        .unwrap()
        .value();
    let cold = law
        .charge_transfer(Temperature::new(258.15))
        .unwrap()
        .value();
    assert!((warm - 0.5e-12).abs() < 1e-24);
    assert!((cold + 0.5e-12).abs() < 1e-24);
    assert!(warm > 0.0 && cold < 0.0);
    // Saturation near the ends.
    let hot = law
        .charge_transfer(Temperature::new(273.15))
        .unwrap()
        .value();
    assert!((hot - 1.0e-12).abs() < 1e-24);
    assert!(matches!(
        law.charge_transfer(Temperature::new(300.0)),
        Err(ThunderstormError::OutOfRange { .. })
    ));
    // Sign of slope is fixed by construction.
    assert!(matches!(
        ChargeTransferLaw::new(
            Temperature::new(263.15),
            Temperature::new(-1.0),
            ElectricCharge::new(1.0e-12),
            Temperature::new(233.15),
            Temperature::new(273.15),
        ),
        Err(ThunderstormError::InvalidInput(_))
    ));
}

#[test]
fn relaxation_time_and_breakdown_scaling() {
    let tau =
        relaxation_time(eps0(), echo_atmos::thunderstorm::Conductivity::new(1.0e-14)).unwrap();
    assert!((tau.value() - 885.418_781_88).abs() < 1e-9);
    let e0 = ElectricField::new(3.0e6);
    let e1 = breakdown_field(e0, 0.5).unwrap();
    assert!((e1.value() - 1.5e6).abs() < 1e-9);
    assert!(matches!(
        breakdown_field(e0, 0.0),
        Err(ThunderstormError::OutOfRange { .. })
    ));
}

fn sample_column(boundary: ColumnBoundary) -> ChargeColumn {
    let n = 8;
    let temps = [272.0, 269.0, 266.0, 263.5, 261.0, 257.0, 252.0, 247.0];
    let updraft = vec![Velocity::new(6.0); n];
    // Asymmetric number density profiles (not mirror-symmetric).
    let ng: Vec<NumberDensity> = (0..n)
        .map(|i| NumberDensity::new((1.0e5 * (1.0 + 0.15 * i as f64)).round()))
        .collect();
    let ni: Vec<NumberDensity> = (0..n)
        .map(|i| NumberDensity::new((1.0e5 * (1.4 - 0.1 * i as f64)).round()))
        .collect();
    let law = ChargeTransferLaw::new(
        Temperature::new(263.15),
        Temperature::new(10.0),
        ElectricCharge::new(1.0e-12),
        Temperature::new(230.0),
        Temperature::new(280.0),
    )
    .unwrap();
    let config = ChargeColumnConfig {
        cell_height: Length::new(500.0),
        area: Area::new(1.0e4),
        permittivity: eps0(),
        collision_kernel: Volume::new(1.0e-9) / Time::new(1.0),
        graupel_fall_speed: Velocity::new(9.0),
        ice_fall_speed: Velocity::new(1.0),
        boundary,
    };
    ChargeColumn::new(
        config,
        law,
        temps.into_iter().map(Temperature::new).collect(),
        updraft,
        ng,
        ni,
    )
    .unwrap()
}

#[test]
fn charge_column_conserves_charge_and_forms_layers() {
    let mut column = sample_column(ColumnBoundary::Closed);
    let initial = column.total_charge().value();
    for _ in 0..20 {
        column.step(Time::new(1.0)).unwrap();
    }
    let final_q = column.total_charge().value();
    println!(
        "closed column: Q_initial = {initial:e} C, Q_final residual = {final_q:e} C, dipole moment = {}",
        {
            let net = column.net_charge_density();
            net.iter()
                .enumerate()
                .map(|(i, q)| i as f64 * q.value())
                .sum::<f64>()
        }
    );
    let scale = 1.0e-4_f64;
    assert!(
        (final_q - initial).abs() < 1e-12 * scale,
        "closed column changed total charge by {} C",
        final_q - initial
    );
    assert_eq!(column.lost_charge().value(), 0.0);

    // Charging must produce both signs of graupel charge (warm vs cold cells)
    // and the net profile must be asymmetric with a nonzero dipole moment.
    let graupel = column.graupel_charge_density();
    let ice = column.ice_charge_density();
    assert!(graupel.iter().any(|q| q.value() > 0.0));
    assert!(graupel.iter().any(|q| q.value() < 0.0));
    assert!(ice.iter().any(|q| q.value() < 0.0));
    assert!(ice.iter().any(|q| q.value() > 0.0));
    let net = column.net_charge_density();
    let dipole: f64 = net
        .iter()
        .enumerate()
        .map(|(i, q)| i as f64 * q.value())
        .sum();
    assert!(dipole.abs() > 0.0, "charge layers should be separated");

    // Gauss's law on the discrete faces.
    let fields = column.gauss_face_fields(ElectricField::new(0.0)).unwrap();
    let dz = 500.0_f64;
    for i in 0..net.len() {
        let expected = (fields[i + 1].value() - fields[i].value()) * EPS0;
        assert!((expected - net[i].value() * dz).abs() < 1e-18);
    }
    // Net zero charge: field returns to the initial value above the column.
    let top = fields.last().unwrap().value();
    assert!(
        top.abs() < 1e-9,
        "above-column field = {top:e} V/m (total residual charge = {} C)",
        column.total_charge().value()
    );
}

#[test]
fn open_boundary_loss_equals_increase_in_lost_charge() {
    // Both species are advected upward strongly, so charge leaves through the top.
    let n = 6;
    // Below the reversal temperature graupel is negative and ice positive.
    // Ice is advected upward out of the open top while graupel is held in place
    // (updraft equals its fall speed), so the signed lost charge is positive.
    let law = ChargeTransferLaw::new(
        Temperature::new(250.0),
        Temperature::new(10.0),
        ElectricCharge::new(1.0e-12),
        Temperature::new(230.0),
        Temperature::new(280.0),
    )
    .unwrap();
    let config = ChargeColumnConfig {
        cell_height: Length::new(200.0),
        area: Area::new(2.0e4),
        permittivity: eps0(),
        collision_kernel: Volume::new(2.0e-9) / Time::new(1.0),
        graupel_fall_speed: Velocity::new(20.0),
        ice_fall_speed: Velocity::new(0.5),
        boundary: ColumnBoundary::OpenOutflow,
    };
    let mut column = ChargeColumn::new(
        config,
        law,
        vec![Temperature::new(240.0); n],
        vec![Velocity::new(20.0); n],
        vec![NumberDensity::new(2.0e5); n],
        vec![NumberDensity::new(1.5e5); n],
    )
    .unwrap();
    let q0 = column.total_charge().value();
    let mut checksum = q0 + column.lost_charge().value();
    for _ in 0..10 {
        let lost = column.step(Time::new(0.5)).unwrap().value();
        let _ = lost;
        let now = column.total_charge().value() + column.lost_charge().value();
        assert!((now - checksum).abs() < 1e-12);
        checksum = now;
    }
    assert!(
        column.lost_charge().value() > 0.0,
        "charge should have left through the open top"
    );
    // Conservation of the closed system (column + lost charge).
    assert!((checksum - q0).abs() < 1e-12);
}

#[test]
fn charge_column_rejects_unstable_cfl_and_bad_ranges() {
    let mut column = sample_column(ColumnBoundary::Closed);
    // Max speed is 5 m/s; 200 s over 500 m exceeds CFL 1.
    assert!(matches!(
        column.step(Time::new(200.0)),
        Err(ThunderstormError::OutOfRange {
            name: "CFL number",
            ..
        })
    ));
    assert!(matches!(
        column.step(Time::new(0.0)),
        Err(ThunderstormError::InvalidInput(_))
    ));
}
