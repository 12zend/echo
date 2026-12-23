//! Analytic relations tests for T-0236 (PH-05-012, 014, 015, 016).

use echo_core::units::{Density, Dimensionless, Length, Pressure, Temperature, Time, Velocity};
use echo_fluid::compressible::{
    BoundaryCondition, GladstoneDale, IdealGas, Limiter, NozzleBranch, ObliqueBranch, Scheme,
    Solver1D, Solver2D, SpecificGasConstant, State1D, State2D, TimeIntegrator, WaveKind,
    area_mach_ratio, choked_mass_flux, exact_riemann, isentropic_nozzle_state, mach_angle,
    mach_from_area_ratio, mach_from_prandtl_meyer, normal_shock_ratios, normal_shock_state,
    oblique_shock_from_beta, oblique_shock_from_deflection, prandtl_glauert_cp, prandtl_meyer,
    prandtl_meyer_expansion, refractive_index,
};

fn air(gamma: f64, rs: f64) -> IdealGas {
    IdealGas::new(Dimensionless::new(gamma), SpecificGasConstant::new(rs)).unwrap()
}

fn assert_rel(actual: f64, expected: f64, tol: f64, label: &str) {
    let scale = expected.abs().max(1.0e-300);
    let err = (actual - expected).abs() / scale;
    assert!(
        err <= tol,
        "{label}: actual {actual} expected {expected} rel err {err:e} > {tol:e}"
    );
}

#[test]
fn isentropic_relations_and_sound_speed_match_card_checks() {
    let gas = air(1.4, 287.05);
    let m01 = Dimensionless::new(0.1);
    let m03 = Dimensionless::new(0.3);
    assert_rel(
        gas.density_stagnation_ratio(m01).unwrap().into_scalar(),
        1.00501,
        1.0e-4,
        "rho0/rho at M=0.1 (card rounded value)",
    );
    assert_rel(
        gas.density_stagnation_ratio(m03).unwrap().into_scalar(),
        1.04561,
        1.0e-4,
        "rho0/rho at M=0.3 (card rounded value)",
    );
    assert_rel(
        gas.pressure_stagnation_ratio(m03).unwrap().into_scalar(),
        1.06443,
        1.0e-4,
        "p0/p at M=0.3 (card rounded value)",
    );

    // Independently re-evaluate the closed forms.
    for m in [0.1_f64, 0.3, 0.6, 1.0, 2.0] {
        let mm = Dimensionless::new(m);
        let t_ratio = 1.0 + 0.2 * m * m;
        assert_rel(
            gas.temperature_stagnation_ratio(mm).unwrap().into_scalar(),
            t_ratio,
            1.0e-14,
            "T0/T",
        );
        assert_rel(
            gas.pressure_stagnation_ratio(mm).unwrap().into_scalar(),
            t_ratio.powf(3.5),
            1.0e-14,
            "p0/p",
        );
        assert_rel(
            gas.density_stagnation_ratio(mm).unwrap().into_scalar(),
            t_ratio.powf(2.5),
            1.0e-14,
            "rho0/rho",
        );
    }

    // Sound speed checks from PH-05-014/PH-05-012: 340.3 m/s at 288.15 K,
    // 343.2 m/s at 293.15 K for air (gamma = 1.4, R_s = 287.05).
    let a288 = gas
        .sound_speed_from_temperature(Temperature::new(288.15))
        .unwrap()
        .value();
    let a293 = gas
        .sound_speed_from_temperature(Temperature::new(293.15))
        .unwrap()
        .value();
    assert_rel(a288, 340.3, 1.0e-4, "sound speed at 288.15 K");
    assert_rel(a293, 343.2, 1.0e-4, "sound speed at 293.15 K");
    eprintln!("sound speeds measured: {a288:.4} m/s at 288.15 K, {a293:.4} m/s at 293.15 K");
    let rho = Density::new(1.225);
    let t = Temperature::new(288.15);
    let p = gas.pressure(rho, t);
    let a_pt = gas.sound_speed(rho, p).unwrap().value();
    assert_rel(a_pt, a288, 1.0e-14, "sound speed from (rho,p)");

    // M = 0.1 and 0.3: deviation from incompressible scales as M^2/2.
    for m in [0.1_f64, 0.3, 0.5] {
        let mm = Dimensionless::new(m);
        let rho_dev = gas.density_stagnation_ratio(mm).unwrap().into_scalar() - 1.0;
        assert_rel(rho_dev, 0.5 * m * m, 5.0e-2, "isentropic M^2 scaling");
    }
}

#[test]
fn prandtl_glauert_checks_and_limits() {
    let cp0 = Dimensionless::new(-1.0);
    let cp05 = prandtl_glauert_cp(cp0, Dimensionless::new(0.5))
        .unwrap()
        .into_scalar();
    let cp07 = prandtl_glauert_cp(cp0, Dimensionless::new(0.7))
        .unwrap()
        .into_scalar();
    assert_rel(cp05, -1.1547, 1.0e-4, "C_p at M=0.5 (card rounded)");
    assert_rel(cp07, -1.4003, 1.0e-4, "C_p at M=0.7 (card rounded)");
    assert_rel(
        prandtl_glauert_cp(cp0, Dimensionless::new(0.0))
            .unwrap()
            .into_scalar(),
        -1.0,
        1.0e-14,
        "M -> 0 limit",
    );
    let cp099 = prandtl_glauert_cp(cp0, Dimensionless::new(0.99))
        .unwrap()
        .into_scalar();
    assert!(cp099.abs() > cp07.abs() * 3.0);
    assert!(prandtl_glauert_cp(cp0, Dimensionless::new(1.0)).is_err());
    assert!(prandtl_glauert_cp(cp0, Dimensionless::new(-0.1)).is_err());
}

#[test]
fn normal_shock_ratios_match_card_values_and_limits() {
    let gas = air(1.4, 287.05);
    let r = normal_shock_ratios(&gas, Dimensionless::new(2.0)).unwrap();
    assert_rel(r.pressure_ratio.into_scalar(), 4.5, 1.0e-9, "p2/p1");
    assert_rel(
        r.density_ratio.into_scalar(),
        8.0 / 3.0,
        1.0e-9,
        "rho2/rho1",
    );
    assert_rel(r.temperature_ratio.into_scalar(), 1.6875, 1.0e-9, "T2/T1");
    assert_rel(r.mach2.into_scalar(), 0.57735, 1.0e-4, "M2 rounded");
    assert_rel(
        r.mach2.into_scalar(),
        (1.0_f64 / 3.0_f64).sqrt(),
        1.0e-12,
        "M2",
    );

    // Weak-shock expansion rho2/rho1 = 1 + (5/6) eps + O(eps^2).
    let eps = 0.002_f64;
    let m = (1.0 + eps).sqrt();
    let rr = normal_shock_ratios(&gas, Dimensionless::new(m)).unwrap();
    let first_order = 1.0 + (5.0 / 6.0) * eps;
    let second_order = (1.0 + eps) / (1.0 + eps / 6.0);
    assert!((rr.density_ratio.into_scalar() - first_order).abs() < 8.0e-6);
    assert_rel(
        rr.density_ratio.into_scalar(),
        second_order,
        1.0e-12,
        "exact weak shock ratio",
    );
    let near_one = normal_shock_ratios(&gas, Dimensionless::new(1.0)).unwrap();
    for value in [
        near_one.density_ratio.into_scalar(),
        near_one.pressure_ratio.into_scalar(),
        near_one.temperature_ratio.into_scalar(),
        near_one.mach2.into_scalar(),
    ] {
        assert_rel(value, 1.0, 1.0e-14, "M1=1 unity");
    }

    // Strong-shock limit rho2/rho1 -> (gamma+1)/(gamma-1) = 6.
    let strong = normal_shock_ratios(&gas, Dimensionless::new(1000.0)).unwrap();
    assert_rel(
        strong.density_ratio.into_scalar(),
        6.0,
        3.0e-5,
        "strong shock density limit",
    );
    assert!(strong.temperature_ratio.into_scalar() > 1000.0);
    assert!(strong.stagnation_pressure_ratio.into_scalar() < 1.0);

    // M1 < 1 cannot form a shock.
    assert!(normal_shock_ratios(&gas, Dimensionless::new(0.9)).is_err());
    assert!(normal_shock_ratios(&gas, Dimensionless::new(0.0)).is_err());
}

#[test]
fn normal_shock_state_conserves_mass_momentum_energy() {
    let gas = air(1.4, 287.05);
    let p1 = 101_325.0_f64;
    let t1 = 300.0_f64;
    let rho1 = p1 / (287.05 * t1);
    for mach in [1.5_f64, 2.0, 3.0] {
        let a1 = (1.4 * p1 / rho1).sqrt();
        let u1 = mach * a1;
        let upstream = State1D::new(Density::new(rho1), Velocity::new(u1), Pressure::new(p1));
        let downstream = normal_shock_state(&gas, upstream).unwrap();
        let rho2 = downstream.density.value();
        let u2 = downstream.velocity.value();
        let p2 = downstream.pressure.value();
        let e1 = p1 / (0.4 * rho1) + 0.5 * u1 * u1;
        let e2 = p2 / (0.4 * rho2) + 0.5 * u2 * u2;

        let mass_res = (rho1 * u1 - rho2 * u2).abs() / (rho1 * u1).abs();
        let mom_res =
            (rho1 * u1 * u1 + p1 - (rho2 * u2 * u2 + p2)).abs() / (rho1 * u1 * u1 + p1).abs();
        let ene_res =
            ((rho1 * e1 + p1) * u1 - (rho2 * e2 + p2) * u2).abs() / ((rho1 * e1 + p1) * u1).abs();
        assert!(mass_res < 1.0e-13, "mass residual {mass_res:e}");
        assert!(mom_res < 1.0e-13, "momentum residual {mom_res:e}");
        assert!(ene_res < 1.0e-13, "energy residual {ene_res:e}");

        let ratios = normal_shock_ratios(&gas, Dimensionless::new(mach)).unwrap();
        let ds = gas
            .entropy_increase(
                Density::new(rho1),
                Pressure::new(p1),
                Density::new(rho2),
                Pressure::new(p2),
            )
            .unwrap()
            .value();
        assert!(ds > 0.0, "shock entropy increase must be positive");
        assert!(ratios.mach2.into_scalar() < 1.0, "M2 must be subsonic");
    }
}

fn oblique_conservation_residuals(
    gas: &IdealGas,
    mach1: f64,
    theta_rad: f64,
    branch: ObliqueBranch,
) -> (f64, f64, f64, f64, f64) {
    let gamma = gas.gamma();
    let rs = gas.specific_gas_constant();
    let p1 = 80_000.0_f64;
    let t1 = 280.0_f64;
    let rho1 = p1 / (rs.value() * t1);
    let a1 = (gamma.value() * p1 / rho1).sqrt();
    let v1 = mach1 * a1;
    let shock = oblique_shock_from_deflection(
        gas,
        Dimensionless::new(mach1),
        Dimensionless::new(theta_rad),
        branch,
    )
    .unwrap();
    let beta = shock.beta.into_scalar();
    let rho2 = rho1 * shock.density_ratio.into_scalar();
    let p2 = p1 * shock.pressure_ratio.into_scalar();
    let a2 = (gamma.value() * p2 / rho2).sqrt();

    // Geometric decomposition with normal n = (sin beta, -cos beta) and
    // tangent t = (cos beta, sin beta).
    let un1 = v1 * beta.sin();
    let ut1 = v1 * beta.cos();
    let un2 = un1 / shock.density_ratio.into_scalar();
    let ut2 = ut1;
    let vx2 = ut2 * beta.cos() + un2 * beta.sin();
    let vy2 = ut2 * beta.sin() - un2 * beta.cos();
    let speed2 = (vx2 * vx2 + vy2 * vy2).sqrt();
    let theta_num = vy2.atan2(vx2);
    let m2_num = speed2 / a2;

    let e1 = p1 / ((gamma.value() - 1.0) * rho1) + 0.5 * v1 * v1;
    let e2 = p2 / ((gamma.value() - 1.0) * rho2) + 0.5 * speed2 * speed2;
    let mass_res = (rho1 * un1 - rho2 * un2).abs() / (rho1 * un1).abs();
    let mom_n_res =
        (rho1 * un1 * un1 + p1 - (rho2 * un2 * un2 + p2)).abs() / (rho1 * un1 * un1 + p1).abs();
    let mom_t_res = (rho1 * un1 * ut1 - rho2 * un2 * ut2).abs() / (rho1 * un1 * ut1).abs();
    let ene_res =
        ((rho1 * e1 + p1) * un1 - (rho2 * e2 + p2) * un2).abs() / ((rho1 * e1 + p1) * un1).abs();
    let theta_res = (theta_num - theta_rad).abs();
    let m2_res = (m2_num - shock.mach2.into_scalar()).abs();
    // Enforce all consistency checks inside the helper; return geometry numbers
    // for the caller to inspect.
    assert!(mass_res < 1.0e-12, "oblique mass residual {mass_res:e}");
    assert!(mom_n_res < 1.0e-12, "oblique normal momentum {mom_n_res:e}");
    assert!(
        mom_t_res < 1.0e-12,
        "oblique tangential momentum {mom_t_res:e}"
    );
    assert!(ene_res < 1.0e-12, "oblique energy residual {ene_res:e}");
    assert!(theta_res < 1.0e-11, "deflection residue {theta_res:e}");
    assert!(m2_res < 1.0e-10, "M2 residue {m2_res:e}");
    assert!(
        shock.speed_ratio.into_scalar() - speed2 / v1 < 1.0e-12,
        "speed ratio"
    );
    (
        beta,
        theta_num,
        shock.normal_mach1.into_scalar(),
        shock.mach2.into_scalar(),
        theta_res,
    )
}

#[test]
fn oblique_shock_satisfies_conservation_and_geometry() {
    let gas = air(1.4, 287.05);
    let mut weak_beta = 0.0;
    let cases: [(f64, &[f64]); 3] = [
        (1.5, &[5.0, 8.0]),
        (2.0, &[5.0, 10.0, 15.0]),
        (3.0, &[5.0, 10.0, 15.0]),
    ];
    for (mach, thetas) in cases {
        for &theta_deg in thetas {
            let theta = theta_deg.to_radians();
            let (beta_w, theta_w, mn1_w, m2_w, _) =
                oblique_conservation_residuals(&gas, mach, theta, ObliqueBranch::Weak);
            assert_rel(mn1_w, mach * beta_w.sin(), 1.0e-12, "Mn1");
            assert_rel(theta_w, theta, 1.0e-10, "theta");
            let (beta_s, _, _, m2_s, _) =
                oblique_conservation_residuals(&gas, mach, theta, ObliqueBranch::Strong);
            assert!(beta_s > beta_w, "strong branch angle must exceed weak");
            assert!(m2_s < m2_w.max(mach), "strong branch slows more");
            if mach == 2.0 && theta_deg == 10.0 {
                weak_beta = beta_w;
                // Known Anderson-table class value: beta ~ 39.3 deg for M=2,
                // theta=10 deg. The source page was not re-opened for this task.
                eprintln!(
                    "oblique shock M=2 theta=10deg weak beta={:.4} deg (M2={:.4})",
                    beta_w.to_degrees(),
                    m2_w
                );
                assert!(
                    (beta_w.to_degrees() - 39.31).abs() < 0.2,
                    "weak beta for M=2,theta=10deg: {} deg",
                    beta_w.to_degrees()
                );
            }
        }
    }
    assert!(weak_beta > 0.0);

    // Recover theta from the solved beta and check round trip.
    let theta = 12.0_f64.to_radians();
    let weak = oblique_shock_from_deflection(
        &gas,
        Dimensionless::new(2.5),
        Dimensionless::new(theta),
        ObliqueBranch::Weak,
    )
    .unwrap();
    let from_beta = oblique_shock_from_beta(&gas, Dimensionless::new(2.5), weak.beta).unwrap();
    assert_rel(
        from_beta.theta.into_scalar(),
        theta,
        1.0e-10,
        "theta from beta",
    );
    // Zero deflection: weak branch is the Mach line.
    let zero = oblique_shock_from_deflection(
        &gas,
        Dimensionless::new(2.0),
        Dimensionless::new(0.0),
        ObliqueBranch::Weak,
    )
    .unwrap();
    assert_rel(
        zero.beta.into_scalar(),
        30.0_f64.to_radians(),
        1.0e-12,
        "weak beta at theta=0 is Mach angle",
    );
    assert_rel(zero.theta.into_scalar(), 0.0, 1.0e-14, "theta=0");

    // Detached shock: M=1.5 max deflection is around 12 deg; 40 deg is invalid.
    assert!(
        oblique_shock_from_deflection(
            &gas,
            Dimensionless::new(1.5),
            Dimensionless::new(40.0_f64.to_radians()),
            ObliqueBranch::Weak,
        )
        .is_err()
    );
    assert!(
        oblique_shock_from_deflection(
            &gas,
            Dimensionless::new(1.0),
            Dimensionless::new(5.0_f64.to_radians()),
            ObliqueBranch::Weak,
        )
        .is_err()
    );
    assert!(
        oblique_shock_from_beta(
            &gas,
            Dimensionless::new(2.0),
            Dimensionless::new(10.0_f64.to_radians()),
        )
        .is_err()
    );
}

#[test]
fn prandtl_meyer_mach_angle_and_expansion() {
    let gas = air(1.4, 287.05);
    let nu2 = prandtl_meyer(&gas, Dimensionless::new(2.0))
        .unwrap()
        .into_scalar()
        .to_degrees();
    let nu3 = prandtl_meyer(&gas, Dimensionless::new(3.0))
        .unwrap()
        .into_scalar()
        .to_degrees();
    assert_rel(nu2, 26.380, 1.0e-4, "nu(2) deg");
    assert_rel(nu3, 49.757, 1.0e-4, "nu(3) deg");
    assert_rel(
        prandtl_meyer(&gas, Dimensionless::new(1.0))
            .unwrap()
            .into_scalar(),
        0.0,
        1.0e-14,
        "nu(1)",
    );
    let limit = 0.5 * std::f64::consts::PI * (6.0_f64.sqrt() - 1.0);
    let nu_large = prandtl_meyer(&gas, Dimensionless::new(1.0e9))
        .unwrap()
        .into_scalar();
    assert!((nu_large - limit).abs() < 1.0e-6, "nu limit {nu_large}");
    assert_rel(limit.to_degrees(), 130.45, 1.0e-4, "nu vacuum limit deg");
    assert!(prandtl_meyer(&gas, Dimensionless::new(0.99)).is_err());

    // Inverse round trip across the range, including oblique/non-symmetric M.
    for m in [1.01_f64, 1.5, 2.0, 3.0, 10.0] {
        let nu = prandtl_meyer(&gas, Dimensionless::new(m))
            .unwrap()
            .into_scalar();
        let back = mach_from_prandtl_meyer(&gas, Dimensionless::new(nu))
            .unwrap()
            .into_scalar();
        assert_rel(back, m, 1.0e-10, "PM inverse");
    }
    assert!(mach_from_prandtl_meyer(&gas, Dimensionless::new(limit + 0.1)).is_err());

    for (m, expected_deg) in [(1.0_f64, 90.0), (2.0, 30.0), (3.0, 19.47122063449069)] {
        let mu = mach_angle(Dimensionless::new(m))
            .unwrap()
            .into_scalar()
            .to_degrees();
        assert_rel(mu, expected_deg, 1.0e-9, "Mach angle");
    }
    assert!(mach_angle(Dimensionless::new(0.9)).is_err());

    // Expansion through 10 degrees from M=2.
    let theta = 10.0_f64.to_radians();
    let exp =
        prandtl_meyer_expansion(&gas, Dimensionless::new(2.0), Dimensionless::new(theta)).unwrap();
    assert!(exp.mach2.into_scalar() > 2.0);
    let nu1 = prandtl_meyer(&gas, exp.mach1).unwrap().into_scalar();
    let nu2_exp = prandtl_meyer(&gas, exp.mach2).unwrap().into_scalar();
    assert_rel(nu2_exp - nu1, theta, 1.0e-9, "expansion turning angle");
    // Stagnation pressure stays constant in isentropic expansion.
    let p_ratio = exp.pressure_ratio.into_scalar();
    let t_ratio = exp.temperature_ratio.into_scalar();
    assert!(p_ratio < 1.0 && t_ratio < 1.0);
    assert_rel(
        p_ratio,
        t_ratio.powf(1.4 / 0.4),
        1.0e-12,
        "isentropic p-T relation",
    );
    assert_rel(
        exp.density_ratio.into_scalar(),
        t_ratio.powf(1.0 / 0.4),
        1.0e-12,
        "isentropic rho-T relation",
    );
    assert_rel(
        exp.speed_ratio.into_scalar(),
        exp.mach2.into_scalar() / 2.0 * t_ratio.sqrt(),
        1.0e-12,
        "speed ratio",
    );
    // Zero deflection returns the upstream state exactly.
    let no_turn =
        prandtl_meyer_expansion(&gas, Dimensionless::new(2.3), Dimensionless::new(0.0)).unwrap();
    assert_rel(no_turn.mach2.into_scalar(), 2.3, 1.0e-12, "theta=0 M2");
    assert_rel(
        no_turn.pressure_ratio.into_scalar(),
        1.0,
        1.0e-12,
        "theta=0 p",
    );
    assert!(
        prandtl_meyer_expansion(&gas, Dimensionless::new(2.0), Dimensionless::new(10.0),).is_err()
    );
}

#[test]
fn isentropic_nozzle_area_mach_and_mass_flux() {
    let gas = air(1.4, 287.05);
    for m in [0.1_f64, 0.3, 0.7, 1.0, 1.5, 2.0, 4.0] {
        let a = area_mach_ratio(&gas, Dimensionless::new(m)).unwrap();
        assert!(a.into_scalar() >= 1.0 - 1.0e-14);
        if m != 1.0 {
            assert!(a.into_scalar() > 1.0);
        }
        let branch = if m < 1.0 {
            NozzleBranch::Subsonic
        } else {
            NozzleBranch::Supersonic
        };
        let back = mach_from_area_ratio(&gas, a, branch).unwrap().into_scalar();
        assert_rel(back, m, 1.0e-10, "area-Mach round trip");
    }
    assert!(mach_from_area_ratio(&gas, Dimensionless::new(0.8), NozzleBranch::Subsonic).is_err());
    assert!(area_mach_ratio(&gas, Dimensionless::new(0.0)).is_err());

    let p0 = 200_000.0_f64;
    let t0 = 600.0_f64;
    let choked = choked_mass_flux(&gas, Pressure::new(p0), Temperature::new(t0))
        .unwrap()
        .value();
    // Independent evaluation of the choked flux from the M=1 static state.
    let ratio = gas
        .pressure_stagnation_ratio(Dimensionless::new(1.0))
        .unwrap()
        .into_scalar();
    let p_star = p0 / ratio;
    let t_star = t0
        / gas
            .temperature_stagnation_ratio(Dimensionless::new(1.0))
            .unwrap()
            .into_scalar();
    let rho_star = p_star / (287.05 * t_star);
    let u_star = (1.4 * p_star / rho_star).sqrt();
    assert_rel(choked, rho_star * u_star, 1.0e-12, "choked flux");

    for (ratio, branch) in [
        (1.0_f64, NozzleBranch::Supersonic),
        (1.5, NozzleBranch::Subsonic),
        (1.5, NozzleBranch::Supersonic),
        (2.5, NozzleBranch::Subsonic),
        (4.0, NozzleBranch::Supersonic),
    ] {
        let state = isentropic_nozzle_state(
            &gas,
            Pressure::new(p0),
            Temperature::new(t0),
            Dimensionless::new(ratio),
            branch,
        )
        .unwrap();
        // Mass flow rate rho u A = (mass_flux) * (ratio * A*) is constant.
        let mass_flow_per_astar = state.mass_flux.value() * ratio;
        assert_rel(
            mass_flow_per_astar,
            choked,
            1.0e-11,
            "nozzle mass conservation",
        );
        assert!(state.pressure.value() < p0 && state.temperature.value() < t0);
        assert!(state.mach.value() <= 1.0 || branch == NozzleBranch::Supersonic);
        assert!(state.mach.value() >= 1.0 || branch == NozzleBranch::Subsonic);
    }
}

#[test]
fn exact_riemann_self_consistency_and_vacuum_flag() {
    let gas = air(1.4, 287.05);
    // Asymmetric states with nonzero velocities.
    let left = State1D::new(
        Density::new(1.4),
        Velocity::new(25.0),
        Pressure::new(120_000.0),
    );
    let right = State1D::new(
        Density::new(0.35),
        Velocity::new(-15.0),
        Pressure::new(18_000.0),
    );
    let sol = exact_riemann(&gas, left, right).unwrap();
    assert!(!sol.has_vacuum());
    let p_star = sol.pressure_star().value();
    let u_star = sol.velocity_star().value();
    assert!(p_star > 18_000.0 && p_star < 120_000.0);
    // Left pressure is high enough that the converging flow still lowers the
    // left pressure into a rarefaction, while the low right pressure is shocked.
    assert_eq!(sol.left_wave(), WaveKind::Rarefaction);
    assert_eq!(sol.right_wave(), WaveKind::Shock);

    // Left and right star samples agree in p and u across the contact.
    let eps = 1.0e-6;
    let left_star = sol.sample(Velocity::new(u_star - eps));
    let right_star = sol.sample(Velocity::new(u_star + eps));
    assert_rel(
        left_star.pressure.value(),
        right_star.pressure.value(),
        1.0e-4,
        "p* continuity",
    );
    assert_rel(
        left_star.velocity.value(),
        right_star.velocity.value(),
        1.0e-4,
        "u* continuity",
    );
    assert!(sol.density_star_left().value() > sol.density_star_right().value());

    // Far-field limits recover the initial states.
    let far_left = sol.sample(Velocity::new(-5000.0));
    let far_right = sol.sample(Velocity::new(5000.0));
    assert_rel(
        far_left.density.value(),
        left.density.value(),
        1.0e-14,
        "far left rho",
    );
    assert_rel(
        far_left.pressure.value(),
        left.pressure.value(),
        1.0e-14,
        "far left p",
    );
    assert_rel(
        far_right.density.value(),
        right.density.value(),
        1.0e-14,
        "far right rho",
    );
    assert_rel(
        far_right.pressure.value(),
        right.pressure.value(),
        1.0e-14,
        "far right p",
    );

    // Entropy must not decrease anywhere across the sampled solution.
    let s_left = gas
        .specific_entropy(left.density, left.pressure)
        .unwrap()
        .value();
    let s_right = gas
        .specific_entropy(right.density, right.pressure)
        .unwrap()
        .value();
    let mut xi = -1000.0;
    let mut min_s = f64::INFINITY;
    let mut max_p = 0.0_f64;
    let mut min_p = f64::INFINITY;
    while xi <= 1000.0 {
        let st = sol.sample(Velocity::new(xi));
        let rho = st.density.value();
        let p = st.pressure.value();
        if rho > 1.0e-12 && p > 1.0e-12 {
            let s = gas
                .specific_entropy(st.density, st.pressure)
                .unwrap()
                .value();
            min_s = min_s.min(s);
            max_p = max_p.max(p);
            min_p = min_p.min(p);
        }
        xi += 1.0;
    }
    assert!(
        min_s >= s_left.min(s_right) - 1.0e-9,
        "entropy must not decrease"
    );
    assert!(min_p > 0.0 && max_p >= p_star);

    // Vacuum formation: supersonic diverging states (u = +-600 m/s).
    let vac_left = State1D::new(
        Density::new(1.0),
        Velocity::new(-300.0),
        Pressure::new(1000.0),
    );
    let vac_right = State1D::new(
        Density::new(1.0),
        Velocity::new(300.0),
        Pressure::new(1000.0),
    );
    let vac = exact_riemann(&gas, vac_left, vac_right).unwrap();
    assert!(vac.has_vacuum());
    assert_eq!(vac.pressure_star().value(), 0.0);
    let mid = vac.sample(Velocity::new(0.0));
    assert_eq!(mid.density.value(), 0.0);
    assert_eq!(mid.pressure.value(), 0.0);
}

#[test]
fn solver_shock_tube_converges_to_exact_riemann() {
    let gas = air(1.4, 287.05);
    let scheme = Scheme::new(Limiter::Mc, TimeIntegrator::SspRk3);
    let cfl = Dimensionless::new(0.4);
    let cases = [
        (100_000.0, 1.0, 0.0, 10_000.0, 0.125, 0.0),
        (100_000.0, 1.0, 0.0, 50_000.0, 0.5, 0.0),
        (100_000.0, 1.0, 20.0, 12_000.0, 0.25, -10.0),
        (1_000_000.0, 2.0, 0.0, 10_000.0, 0.5, 0.0),
    ];
    let resolutions = [50_usize, 100, 200];
    for &(pl, rhol, ul, pr, rhor, ur) in &cases {
        let left = State1D::new(Density::new(rhol), Velocity::new(ul), Pressure::new(pl));
        let right = State1D::new(Density::new(rhor), Velocity::new(ur), Pressure::new(pr));
        let exact = exact_riemann(&gas, left, right).unwrap();
        let a_max = (1.4 * pl / rhol)
            .sqrt()
            .max((1.4 * pr / rhor).sqrt())
            .max(ul.abs() + 1.0)
            .max(ur.abs() + 1.0);
        let t_end = 0.2 / a_max;
        let mut previous_err = f64::INFINITY;
        let mut orders = Vec::new();
        for &n in &resolutions {
            let length = 1.0;
            let mut solver = Solver1D::new(
                gas,
                n,
                Length::new(length),
                left,
                BoundaryCondition::Transmissive,
                BoundaryCondition::Transmissive,
            )
            .unwrap();
            let dx = length / n as f64;
            for i in 0..n {
                let x = (i as f64 + 0.5) * dx;
                let st = if x < 0.5 { left } else { right };
                solver.set_state(i, st).unwrap();
            }
            solver.run_to_time(Time::new(t_end), cfl, &scheme).unwrap();
            let mut err = 0.0;
            for i in 0..n {
                let x = (i as f64 + 0.5) * dx;
                let xi = (x - 0.5) / t_end;
                let ex = exact.sample(Velocity::new(xi));
                let num = solver.state(i);
                err += (num.density.value() - ex.density.value()).abs() * dx;
            }
            if previous_err.is_finite() {
                let order = (previous_err / err).log2() / 2.0_f64.log2();
                orders.push(order);
                assert!(
                    order > 0.45,
                    "shock tube L1 order too low: {order} (err {previous_err:e} -> {err:e})"
                );
            }
            previous_err = err;
        }
        eprintln!(
            "shock tube pl={pl:e} pr={pr:e}: L1 density error at N={} is {:.6e}, orders={:?}",
            resolutions[resolutions.len() - 1],
            previous_err,
            orders
        );
        assert!(
            previous_err < 0.03,
            "shock tube L1 error not small enough: {previous_err:e}"
        );
    }
}

#[test]
fn smooth_density_wave_second_order_convergence() {
    let gas = air(1.4, 287.05);
    let scheme = Scheme::new(Limiter::Mc, TimeIntegrator::SspRk3);
    let cfl = Dimensionless::new(0.4);
    let length = 1.0_f64;
    let rho0 = 1.0_f64;
    let p0 = 100_000.0_f64;
    let u0 = 100.0_f64;
    let amplitude = 0.2;
    let t_end = 0.0025;
    let resolutions = [32_usize, 64, 128, 256];
    let mut errors = Vec::new();
    for &n in &resolutions {
        let mut solver = Solver1D::new(
            gas,
            n,
            Length::new(length),
            State1D::new(Density::new(rho0), Velocity::new(u0), Pressure::new(p0)),
            BoundaryCondition::Periodic,
            BoundaryCondition::Periodic,
        )
        .unwrap();
        let dx = length / n as f64;
        for i in 0..n {
            let x = (i as f64 + 0.5) * dx;
            let rho = rho0 * (1.0 + amplitude * (2.0 * std::f64::consts::PI * x / length).sin());
            solver
                .set_state(
                    i,
                    State1D::new(Density::new(rho), Velocity::new(u0), Pressure::new(p0)),
                )
                .unwrap();
        }
        solver.run_to_time(Time::new(t_end), cfl, &scheme).unwrap();
        let mut err = 0.0;
        for i in 0..n {
            let x = (i as f64 + 0.5) * dx;
            let x_shift = x - u0 * t_end;
            let rho_exact =
                rho0 * (1.0 + amplitude * (2.0 * std::f64::consts::PI * x_shift / length).sin());
            let rho_num = solver.state(i).density.value();
            err += (rho_num - rho_exact).abs() * dx;
        }
        errors.push(err);
    }
    let mut orders = Vec::new();
    for w in errors.windows(2) {
        let order = (w[0] / w[1]).log2();
        orders.push(order);
    }
    eprintln!("smooth density wave L1 errors={errors:?} orders={orders:?}");
    for &order in &orders {
        assert!(
            order > 1.65,
            "smooth wave convergence order {order} below second-order expectation (orders {orders:?})"
        );
    }
    assert!(errors.last().unwrap() < &1.0e-4);
}

#[test]
fn conservation_in_periodic_1d_and_2d() {
    let gas = air(1.4, 287.05);
    let scheme = Scheme::new(Limiter::Mc, TimeIntegrator::SspRk3);
    let cfl = Dimensionless::new(0.4);

    // 1-D periodic non-symmetric state.
    let n = 64_usize;
    let length = 1.0;
    let dx = length / n as f64;
    let mut solver = Solver1D::new(
        gas,
        n,
        Length::new(length),
        State1D::new(
            Density::new(1.0),
            Velocity::new(0.0),
            Pressure::new(100_000.0),
        ),
        BoundaryCondition::Periodic,
        BoundaryCondition::Periodic,
    )
    .unwrap();
    for i in 0..n {
        let x = (i as f64 + 0.5) * dx;
        let theta = 2.0 * std::f64::consts::PI * x / length;
        let rho = 1.0 + 0.15 * theta.sin() + 0.05 * (2.0 * theta).cos();
        let u = 30.0 * theta.cos() + 10.0;
        let p = 100_000.0 * (1.0 + 0.1 * (theta + 0.3).cos());
        solver
            .set_state(
                i,
                State1D::new(Density::new(rho), Velocity::new(u), Pressure::new(p)),
            )
            .unwrap();
    }
    let integrate_1d = |s: &Solver1D| -> [f64; 3] {
        let mut sums = [0.0; 3];
        for c in s.conserved_densities() {
            sums[0] += c.density.value() * s.cell_width().value();
            sums[1] += c.momentum.value() * s.cell_width().value();
            sums[2] += c.total_energy.value() * s.cell_width().value();
        }
        sums
    };
    let before = integrate_1d(&solver);
    solver.run_to_time(Time::new(0.005), cfl, &scheme).unwrap();
    let after = integrate_1d(&solver);
    for k in 0..3 {
        let rel = (after[k] - before[k]).abs() / before[k].abs().max(1.0);
        eprintln!("1D conserved component {k} relative drift: {rel:e}");
        assert!(rel < 1.0e-12, "1D conserved component {k} drift {rel:e}");
    }

    // 2-D periodic non-symmetric state.
    let nx = 16_usize;
    let ny = 12_usize;
    let lx = 1.0;
    let ly = 0.8;
    let dx2 = lx / nx as f64;
    let dy2 = ly / ny as f64;
    let mut solver2 = Solver2D::new(
        gas,
        nx,
        ny,
        Length::new(lx),
        Length::new(ly),
        State2D::new(
            Density::new(1.0),
            [Velocity::new(0.0), Velocity::new(0.0)],
            Pressure::new(100_000.0),
        ),
        [
            [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
            [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
        ],
    )
    .unwrap();
    for j in 0..ny {
        for i in 0..nx {
            let x = (i as f64 + 0.5) * dx2;
            let y = (j as f64 + 0.5) * dy2;
            let tx = 2.0 * std::f64::consts::PI * x / lx;
            let ty = 2.0 * std::f64::consts::PI * y / ly;
            let rho = 1.1 + 0.12 * tx.sin() + 0.08 * ty.cos();
            let u = 20.0 * ty.sin() - 5.0;
            let v = 15.0 * tx.cos() + 8.0;
            let p = 100_000.0 * (1.0 + 0.07 * (tx + ty).sin());
            solver2
                .set_state(
                    i,
                    j,
                    State2D::new(
                        Density::new(rho),
                        [Velocity::new(u), Velocity::new(v)],
                        Pressure::new(p),
                    ),
                )
                .unwrap();
        }
    }
    let integrate_2d = |s: &Solver2D| -> [f64; 4] {
        let mut sums = [0.0; 4];
        for c in s.conserved_densities() {
            sums[0] += c.density.value() * dx2 * dy2;
            sums[1] += c.momentum_x.value() * dx2 * dy2;
            sums[2] += c.momentum_y.value() * dx2 * dy2;
            sums[3] += c.total_energy.value() * dx2 * dy2;
        }
        sums
    };
    let before2 = integrate_2d(&solver2);
    solver2.run_to_time(Time::new(0.002), cfl, &scheme).unwrap();
    let after2 = integrate_2d(&solver2);
    for k in 0..4 {
        let rel = (after2[k] - before2[k]).abs() / before2[k].abs().max(1.0);
        eprintln!("2D conserved component {k} relative drift: {rel:e}");
        assert!(rel < 1.0e-12, "2D conserved component {k} drift {rel:e}");
    }

    // 1-D closed reflective box: mass and total energy are conserved.
    let mut closed = Solver1D::new(
        gas,
        32,
        Length::new(1.0),
        State1D::new(
            Density::new(1.0),
            Velocity::new(0.0),
            Pressure::new(100_000.0),
        ),
        BoundaryCondition::Reflective,
        BoundaryCondition::Reflective,
    )
    .unwrap();
    let dxc = 1.0 / 32.0;
    for i in 0..32 {
        let x = (i as f64 + 0.5) * dxc;
        let s = (std::f64::consts::PI * x).cos();
        closed
            .set_state(
                i,
                State1D::new(
                    Density::new(1.0 + 0.1 * s),
                    Velocity::new(3.0 * s),
                    Pressure::new(100_000.0 + 5_000.0 * s),
                ),
            )
            .unwrap();
    }
    let integrate_closed = |s: &Solver1D| -> (f64, f64) {
        let mut mass = 0.0;
        let mut energy = 0.0;
        for c in s.conserved_densities() {
            mass += c.density.value() * dxc;
            energy += c.total_energy.value() * dxc;
        }
        (mass, energy)
    };
    let (m0, e0) = integrate_closed(&closed);
    closed.run_to_time(Time::new(0.001), cfl, &scheme).unwrap();
    let (m1, e1) = integrate_closed(&closed);
    let mass_drift = (m1 - m0).abs() / m0;
    let energy_drift = (e1 - e0).abs() / e0;
    eprintln!("reflective 1D mass/energy drift: {mass_drift:e}, {energy_drift:e}");
    assert!(mass_drift < 1.0e-12 && energy_drift < 1.0e-12);

    // 2-D slip channel (periodic x, reflective y): a uniform tangential stream
    // must stay exactly uniform (no spurious wall flux).
    let mut channel = Solver2D::new(
        gas,
        8,
        8,
        Length::new(1.0),
        Length::new(1.0),
        State2D::new(
            Density::new(1.0),
            [Velocity::new(0.5), Velocity::new(0.0)],
            Pressure::new(1.0),
        ),
        [
            [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
            [BoundaryCondition::Reflective, BoundaryCondition::Reflective],
        ],
    )
    .unwrap();
    channel.step(Time::new(0.005), &scheme).unwrap();
    let mut channel_drift = 0.0_f64;
    for j in 0..8 {
        for i in 0..8 {
            let st = channel.state(i, j);
            channel_drift = channel_drift
                .max((st.density.value() - 1.0).abs())
                .max((st.pressure.value() - 1.0).abs())
                .max((st.velocity[0].value() - 0.5).abs())
                .max(st.velocity[1].value().abs());
        }
    }
    eprintln!("reflective 2D channel drift: {channel_drift:e}");
    assert!(channel_drift < 1.0e-13);
}

#[test]
fn small_amplitude_sound_wave_speed_matches_linear_sound_speed() {
    let gas = air(1.4, 1.0);
    let scheme = Scheme::new(Limiter::Mc, TimeIntegrator::SspRk3);
    let cfl = Dimensionless::new(0.4);
    let n = 256_usize;
    let length = 1.0_f64;
    let dx = length / n as f64;
    let rho0 = 1.0_f64;
    let p0 = 1.0_f64;
    let a0 = (1.4 * p0 / rho0).sqrt();
    let k = 2.0 * std::f64::consts::PI / length;
    let t_end = 0.25_f64;

    let mut measured = Vec::new();
    for amplitude in [1.0e-5_f64, 1.0e-4] {
        let mut solver = Solver1D::new(
            gas,
            n,
            Length::new(length),
            State1D::new(Density::new(rho0), Velocity::new(0.0), Pressure::new(p0)),
            BoundaryCondition::Periodic,
            BoundaryCondition::Periodic,
        )
        .unwrap();
        // Right-going sinusoidal acoustic wave:
        // p' = eps p0 cos(k x), rho' = p'/a0^2, u' = p'/(rho0 a0).
        for i in 0..n {
            let x = (i as f64 + 0.5) * dx;
            let phase = k * x;
            let p_prime = amplitude * p0 * phase.cos();
            let rho = rho0 + p_prime / (a0 * a0);
            let u = p_prime / (rho0 * a0);
            solver
                .set_state(
                    i,
                    State1D::new(
                        Density::new(rho),
                        Velocity::new(u),
                        Pressure::new(p0 + p_prime),
                    ),
                )
                .unwrap();
        }
        solver.run_to_time(Time::new(t_end), cfl, &scheme).unwrap();
        // Project the pressure perturbation onto the fundamental Fourier mode.
        let mut a_cos = 0.0;
        let mut b_sin = 0.0;
        for i in 0..n {
            let x = (i as f64 + 0.5) * dx;
            let p_prime = solver.state(i).pressure.value() - p0;
            a_cos += p_prime * (k * x).cos();
            b_sin += p_prime * (k * x).sin();
        }
        let phase_shift = b_sin.atan2(a_cos);
        let speed = phase_shift / (k * t_end);
        let mode_amplitude = (a_cos * a_cos + b_sin * b_sin).sqrt() * 2.0 / n as f64;
        measured.push(speed);
        eprintln!(
            "acoustic mode amplitude {amplitude:e}: phase speed {speed:.6} vs a0 {a0:.6} (rel err {:.3e}), mode amp ratio {:.6}",
            (speed - a0).abs() / a0,
            mode_amplitude / (amplitude * p0)
        );
        assert!(
            (speed - a0).abs() / a0 < 0.005,
            "acoustic wave speed {speed} differs from sound speed {a0}"
        );
        let ratio = mode_amplitude / (amplitude * p0);
        assert!(
            (ratio - 1.0).abs() < 0.02,
            "acoustic amplitude distorted: {ratio}"
        );
    }
    let difference = (measured[0] - measured[1]).abs() / a0;
    assert!(
        difference < 0.002,
        "speed varies with amplitude in linear regime: {difference:e}"
    );
}

#[test]
fn near_vacuum_double_rarefaction_stays_positive() {
    let gas = air(1.4, 1.0);
    let scheme = Scheme::new(Limiter::Mc, TimeIntegrator::SspRk3);
    let cfl = Dimensionless::new(0.35);
    let n = 200_usize;
    let length = 1.0_f64;
    let dx = length / n as f64;
    let left = State1D::new(Density::new(1.0), Velocity::new(-2.0), Pressure::new(0.4));
    let right = State1D::new(Density::new(1.0), Velocity::new(2.0), Pressure::new(0.4));
    let t_end = 0.15_f64;
    let mut solver = Solver1D::new(
        gas,
        n,
        Length::new(length),
        left,
        BoundaryCondition::Transmissive,
        BoundaryCondition::Transmissive,
    )
    .unwrap();
    for i in 0..n {
        let x = (i as f64 + 0.5) * dx;
        solver
            .set_state(i, if x < 0.5 { left } else { right })
            .unwrap();
    }
    let exact = exact_riemann(&gas, left, right).unwrap();
    assert!(!exact.has_vacuum());
    assert!(exact.pressure_star().value() < 0.01 * 0.4);
    solver.run_to_time(Time::new(t_end), cfl, &scheme).unwrap();
    let mut min_rho = f64::INFINITY;
    let mut min_p = f64::INFINITY;
    let mut err = 0.0;
    for i in 0..n {
        let x = (i as f64 + 0.5) * dx;
        let st = solver.state(i);
        let rho = st.density.value();
        let p = st.pressure.value();
        assert!(
            rho.is_finite() && rho > 0.0,
            "non-positive density {rho} at cell {i}"
        );
        assert!(
            p.is_finite() && p > 0.0,
            "non-positive pressure {p} at cell {i}"
        );
        min_rho = min_rho.min(rho);
        min_p = min_p.min(p);
        let ex = exact.sample(Velocity::new((x - 0.5) / t_end));
        err += (rho - ex.density.value()).abs() * dx;
    }
    eprintln!(
        "near-vacuum 123 problem: min rho={min_rho:.6e}, min p={min_p:.6e}, exact p*={:.6e}, L1 rho err={err:.4e}",
        exact.pressure_star().value()
    );
    assert!(
        min_p < 0.01,
        "test did not actually approach a low pressure"
    );
    assert!(
        err < 0.05,
        "near-vacuum L1 density error too large: {err:e}"
    );
}

#[test]
fn two_dimensional_isentropic_vortex_converges() {
    let gas = air(1.4, 1.0);
    let scheme = Scheme::new(Limiter::Mc, TimeIntegrator::SspRk3);
    let cfl = Dimensionless::new(0.4);
    let beta = 5.0_f64;
    let gamma = 1.4_f64;
    let u_inf = 1.0_f64;
    let v_inf = 1.0_f64;
    let _ = beta;
    let domain = 10.0_f64;
    let t_end = 1.0_f64;

    let vortex_state = |x: f64, y: f64| -> State2D {
        let xc = x - u_inf * t_end;
        let yc = y - v_inf * t_end;
        let r2 = xc * xc + yc * yc;
        let expv = (-0.5 * (r2 - 1.0)).exp();
        let factor = beta / (2.0 * std::f64::consts::PI);
        let u = u_inf - factor * expv * yc;
        let v = v_inf + factor * expv * xc;
        let t = 1.0
            - (gamma - 1.0) * beta * beta / (8.0 * gamma * std::f64::consts::PI.powi(2))
                * (-(r2 - 1.0)).exp();
        let rho = t.powf(1.0 / (gamma - 1.0));
        let p = rho.powf(gamma);
        State2D::new(
            Density::new(rho),
            [Velocity::new(u), Velocity::new(v)],
            Pressure::new(p),
        )
    };

    let resolutions = [24_usize, 48];
    let mut errors = Vec::new();
    for &n in &resolutions {
        let dx = domain / n as f64;
        let mut solver = Solver2D::new(
            gas,
            n,
            n,
            Length::new(domain),
            Length::new(domain),
            vortex_state(-5.0 + 0.5 * dx, -5.0 + 0.5 * dx),
            [
                [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
                [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
            ],
        )
        .unwrap();
        for j in 0..n {
            for i in 0..n {
                let x = -5.0 + (i as f64 + 0.5) * dx;
                let y = -5.0 + (j as f64 + 0.5) * dx;
                let xc = x;
                let yc = y;
                let r2 = xc * xc + yc * yc;
                let expv = (-0.5 * (r2 - 1.0)).exp();
                let factor = beta / (2.0 * std::f64::consts::PI);
                let u = u_inf - factor * expv * yc;
                let v = v_inf + factor * expv * xc;
                let t = 1.0
                    - (gamma - 1.0) * beta * beta / (8.0 * gamma * std::f64::consts::PI.powi(2))
                        * (-(r2 - 1.0)).exp();
                let rho = t.powf(1.0 / (gamma - 1.0));
                let p = rho.powf(gamma);
                solver
                    .set_state(
                        i,
                        j,
                        State2D::new(
                            Density::new(rho),
                            [Velocity::new(u), Velocity::new(v)],
                            Pressure::new(p),
                        ),
                    )
                    .unwrap();
            }
        }
        solver.run_to_time(Time::new(t_end), cfl, &scheme).unwrap();
        let cell_area = dx * dx;
        let mut err = 0.0;
        let mut err_p = 0.0;
        for j in 0..n {
            for i in 0..n {
                let x = -5.0 + (i as f64 + 0.5) * dx;
                let y = -5.0 + (j as f64 + 0.5) * dx;
                let ex = vortex_state(x, y);
                let num = solver.state(i, j);
                err += (num.density.value() - ex.density.value()).abs() * cell_area;
                err_p += (num.pressure.value() - ex.pressure.value()).abs() * cell_area;
            }
        }
        errors.push((err, err_p));
    }
    eprintln!("vortex L1 density/pressure errors: {errors:?}");
    assert!(errors[1].0 < errors[0].0);
    assert!(errors[1].0 < 0.08, "vortex L1 density error too large");
    let order = (errors[0].0 / errors[1].0).log2();
    eprintln!("vortex density L1 order (24->48): {order:.3}");
    assert!(order > 1.5, "vortex convergence order {order} too low");
}

#[test]
fn axis_swap_and_galilean_invariance() {
    let gas = air(1.4, 1.0);
    let scheme = Scheme::new(Limiter::Mc, TimeIntegrator::SspRk3);

    // Axis swap in 2-D on a periodic square with a non-symmetric field.
    let n = 16_usize;
    let length = 1.0_f64;
    let dx = length / n as f64;
    let pi2 = 2.0 * std::f64::consts::PI;
    let init = |x: f64, y: f64| -> State2D {
        let rho = 1.0 + 0.1 * (pi2 * x).sin() + 0.06 * (pi2 * y).cos();
        let u = 0.25 * (pi2 * y).sin() + 0.15;
        let v = 0.18 * (pi2 * x).cos() - 0.1;
        let p = 1.0 + 0.08 * (pi2 * (x + y)).sin();
        State2D::new(
            Density::new(rho),
            [Velocity::new(u), Velocity::new(v)],
            Pressure::new(p),
        )
    };
    let mut base = Solver2D::new(
        gas,
        n,
        n,
        Length::new(length),
        Length::new(length),
        State2D::new(
            Density::new(1.0),
            [Velocity::new(0.0), Velocity::new(0.0)],
            Pressure::new(1.0),
        ),
        [
            [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
            [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
        ],
    )
    .unwrap();
    let mut swapped = base.clone();
    for j in 0..n {
        for i in 0..n {
            let x = (i as f64 + 0.5) * dx;
            let y = (j as f64 + 0.5) * dx;
            base.set_state(i, j, init(x, y)).unwrap();
            // Swapped field: rho'(x,y)=rho(y,x), u'=v(y,x), v'=u(y,x), p'=p(y,x).
            let s = init(y, x);
            swapped
                .set_state(
                    i,
                    j,
                    State2D::new(s.density, [s.velocity[1], s.velocity[0]], s.pressure),
                )
                .unwrap();
        }
    }
    let dt = Time::new(0.002);
    for _ in 0..5 {
        base.step(dt, &scheme).unwrap();
        swapped.step(dt, &scheme).unwrap();
    }
    let mut max_diff = 0.0_f64;
    for j in 0..n {
        for i in 0..n {
            let a = base.state(i, j);
            let b = swapped.state(j, i);
            max_diff = max_diff
                .max((a.density.value() - b.density.value()).abs())
                .max((a.pressure.value() - b.pressure.value()).abs())
                .max((a.velocity[0].value() - b.velocity[1].value()).abs())
                .max((a.velocity[1].value() - b.velocity[0].value()).abs());
        }
    }
    eprintln!("axis swap max mismatch: {max_diff:e}");
    assert!(max_diff < 1.0e-10, "axis swap mismatch {max_diff:e}");

    // Galilean boost in 1-D periodic smooth flow: with V*t = k*dx the boosted
    // solution is the base solution shifted by k cells in density/pressure and
    // by k cells plus V in velocity. Refine the grid and time step together and
    // check that the residual (discretisation, not a model asymmetry) decreases.
    let pi2 = 2.0 * std::f64::consts::PI;
    let galilean_mismatch = |n1: usize, steps: usize, dt1: f64| -> f64 {
        let l1 = 1.0_f64;
        let dx1 = l1 / n1 as f64;
        let t_total = steps as f64 * dt1;
        let k = 1_usize;
        let boost = (k as f64 * dx1) / t_total;
        let initial_1d = |x: f64| -> State1D {
            let s = (pi2 * x).sin();
            let c = (pi2 * x).cos();
            State1D::new(
                Density::new(1.0 + 0.1 * s),
                Velocity::new(0.25 * s + 0.3),
                Pressure::new(1.0 + 0.12 * c),
            )
        };
        let mut base1 = Solver1D::new(
            gas,
            n1,
            Length::new(l1),
            initial_1d(0.5 * dx1),
            BoundaryCondition::Periodic,
            BoundaryCondition::Periodic,
        )
        .unwrap();
        let mut boosted = base1.clone();
        for i in 0..n1 {
            let x = (i as f64 + 0.5) * dx1;
            let st = initial_1d(x);
            base1.set_state(i, st).unwrap();
            boosted
                .set_state(
                    i,
                    State1D::new(
                        st.density,
                        Velocity::new(st.velocity.value() + boost),
                        st.pressure,
                    ),
                )
                .unwrap();
        }
        for _ in 0..steps {
            base1.step(Time::new(dt1), &scheme).unwrap();
            boosted.step(Time::new(dt1), &scheme).unwrap();
        }
        let mut max_diff = 0.0_f64;
        for i in 0..n1 {
            let base_shifted = base1.state((i + n1 - k) % n1);
            let b = boosted.state(i);
            max_diff = max_diff
                .max((b.density.value() - base_shifted.density.value()).abs())
                .max((b.pressure.value() - base_shifted.pressure.value()).abs())
                .max(((b.velocity.value() - boost) - base_shifted.velocity.value()).abs());
        }
        max_diff
    };
    let coarse = galilean_mismatch(64, 10, 0.002);
    let fine = galilean_mismatch(128, 10, 0.001);
    eprintln!("Galilean boost max mismatch: coarse={coarse:e}, fine={fine:e}");
    assert!(fine < 2.0e-4, "Galilean boost mismatch {fine:e}");
    assert!(
        coarse > 2.0 * fine,
        "Galilean residual does not decrease with refinement"
    );
}

#[test]
fn diagonal_entropy_wave_in_2d_with_rk2_and_non_square_grid() {
    let gas = air(1.4, 1.0);
    let scheme = Scheme::new(Limiter::Mc, TimeIntegrator::SspRk2);
    let cfl = Dimensionless::new(0.4);
    let lx = 1.0_f64;
    let ly = 0.8_f64;
    let rho0 = 1.0_f64;
    let p0 = 1.0_f64;
    let u0 = 0.7_f64;
    let v0 = -0.4_f64;
    let amplitude = 0.15_f64;
    let kx = 2.0 * std::f64::consts::PI / lx;
    let ky = 2.0 * std::f64::consts::PI / ly;
    let t_end = 0.15_f64;
    let resolutions = [(16_usize, 12_usize), (32, 24)];
    let mut errors = Vec::new();
    for &(nx, ny) in &resolutions {
        let dx = lx / nx as f64;
        let dy = ly / ny as f64;
        let mut solver = Solver2D::new(
            gas,
            nx,
            ny,
            Length::new(lx),
            Length::new(ly),
            State2D::new(
                Density::new(rho0),
                [Velocity::new(u0), Velocity::new(v0)],
                Pressure::new(p0),
            ),
            [
                [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
                [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
            ],
        )
        .unwrap();
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dy;
                let rho = rho0 + amplitude * (kx * x + ky * y).sin();
                solver
                    .set_state(
                        i,
                        j,
                        State2D::new(
                            Density::new(rho),
                            [Velocity::new(u0), Velocity::new(v0)],
                            Pressure::new(p0),
                        ),
                    )
                    .unwrap();
            }
        }
        solver.run_to_time(Time::new(t_end), cfl, &scheme).unwrap();
        let mut err = 0.0;
        let mut max_vel_err = 0.0_f64;
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dy;
                let phase = kx * (x - u0 * t_end) + ky * (y - v0 * t_end);
                let rho_exact = rho0 + amplitude * phase.sin();
                let st = solver.state(i, j);
                err += (st.density.value() - rho_exact).abs() * dx * dy;
                max_vel_err = max_vel_err
                    .max((st.velocity[0].value() - u0).abs())
                    .max((st.velocity[1].value() - v0).abs());
                assert!(
                    (st.pressure.value() - p0).abs() < 1.0e-8,
                    "uniform pressure not preserved"
                );
            }
        }
        errors.push(err);
        assert!(max_vel_err < 1.0e-4, "velocity drifted by {max_vel_err:e}");
    }
    let order = (errors[0] / errors[1]).log2();
    eprintln!("2D diagonal entropy wave L1 errors={errors:?} order={order:.3}");
    assert!(order > 1.6, "diagonal wave order {order} too low");
    assert!(
        errors[1] < 2.0e-3,
        "diagonal wave error too large: {:e}",
        errors[1]
    );
}

#[test]
fn thread_count_does_not_change_bits() {
    let gas = air(1.4, 1.0);
    let scheme = Scheme::new(Limiter::Mc, TimeIntegrator::SspRk3);
    let n = 24_usize;
    let length = 1.0_f64;
    let dx = length / n as f64;
    let pi2 = 2.0 * std::f64::consts::PI;
    let make_solver = || {
        let mut solver = Solver2D::new(
            gas,
            n,
            n,
            Length::new(length),
            Length::new(length),
            State2D::new(
                Density::new(1.0),
                [Velocity::new(0.2), Velocity::new(-0.1)],
                Pressure::new(1.0),
            ),
            [
                [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
                [BoundaryCondition::Periodic, BoundaryCondition::Periodic],
            ],
        )
        .unwrap();
        for j in 0..n {
            for i in 0..n {
                let x = (i as f64 + 0.5) * dx;
                let y = (j as f64 + 0.5) * dx;
                solver
                    .set_state(
                        i,
                        j,
                        State2D::new(
                            Density::new(1.0 + 0.1 * (pi2 * x).sin() + 0.05 * (pi2 * y).cos()),
                            [
                                Velocity::new(0.2 + 0.1 * (pi2 * y).sin()),
                                Velocity::new(-0.1 + 0.08 * (pi2 * x).cos()),
                            ],
                            Pressure::new(1.0 + 0.06 * (pi2 * (x - y)).sin()),
                        ),
                    )
                    .unwrap();
            }
        }
        solver
    };
    let run = |threads: usize| -> Vec<[u64; 4]> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let mut solver = make_solver();
            let dt = Time::new(0.0015);
            for _ in 0..4 {
                solver.step(dt, &scheme).unwrap();
            }
            solver
                .conserved_densities()
                .iter()
                .map(|c| {
                    [
                        c.density.value().to_bits(),
                        c.momentum_x.value().to_bits(),
                        c.momentum_y.value().to_bits(),
                        c.total_energy.value().to_bits(),
                    ]
                })
                .collect()
        })
    };
    let one = run(1);
    let four = run(4);
    assert_eq!(one.len(), four.len());
    for (a, b) in one.iter().zip(four.iter()) {
        assert_eq!(a, b, "bitwise result changed with thread count");
    }
}

#[test]
fn refractive_index_field_is_linear_in_density() {
    let k = GladstoneDale::new(2.26e-4);
    let n1 = refractive_index(Density::new(1.0), k);
    let n2 = refractive_index(Density::new(2.0), k);
    assert_rel(n1.into_scalar(), 1.0 + 2.26e-4, 1.0e-15, "n at rho=1");
    assert_rel(
        n2.into_scalar() - 1.0,
        2.0 * (n1.into_scalar() - 1.0),
        1.0e-12,
        "linearity",
    );
    let gas = air(1.4, 1.0);
    let mut solver = Solver1D::new(
        gas,
        4,
        Length::new(1.0),
        State1D::new(Density::new(1.0), Velocity::new(0.0), Pressure::new(1.0)),
        BoundaryCondition::Periodic,
        BoundaryCondition::Periodic,
    )
    .unwrap();
    solver
        .set_state(
            1,
            State1D::new(Density::new(2.0), Velocity::new(0.0), Pressure::new(1.0)),
        )
        .unwrap();
    let field = solver.refractive_index_field(k);
    assert_eq!(field.len(), 4);
    assert_rel(
        field[0].into_scalar(),
        1.0 + 2.26e-4,
        1.0e-15,
        "field cell 0",
    );
    assert_rel(
        field[1].into_scalar(),
        1.0 + 2.0 * 2.26e-4,
        1.0e-15,
        "field cell 1",
    );
}
