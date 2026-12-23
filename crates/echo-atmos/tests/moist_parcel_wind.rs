//! Lifted-parcel CAPE/CIN (independent pressure-coordinate integration) and balanced-wind
//! tests.
//!
//! Terms: PH-09-002, PH-09-003, PH-09-007, PH-09-012, PH-09-039

use echo_atmos::moist::{
    EnvironmentLevel, EnvironmentProfile, MoistError, PressureGradient, PressureSystem,
    StabilityParams, analyze_parcel, coriolis_parameter, geostrophic_wind,
    gradient_wind_rotation_sign, gradient_wind_speed, pressure_gradient,
    pressure_gradient_magnitude, wind_speed_log_law, wind_speed_monin_obukhov,
};
use echo_core::units::{
    Density, Dimensionless, Frequency, Length, Pressure, Temperature, Velocity,
};

fn es_clausius(t: Temperature) -> Pressure {
    let t0 = 273.15_f64;
    let lv = 2.501e6_f64;
    let rv = 461.5_f64;
    Pressure::new(611.2_f64 * (-(lv / rv) * (1.0 / t.value() - 1.0 / t0)).exp())
}

fn env_temperature(z: f64) -> f64 {
    if z <= 11_000.0 {
        300.0 - 0.0065 * z
    } else {
        300.0 - 0.0065 * 11_000.0
    }
}

fn env_mixing_ratio(z: f64) -> f64 {
    0.010 * (-z / 2500.0).exp()
}

fn env_levels() -> Vec<EnvironmentLevel> {
    // Pressure is built hydrostatically from the environment virtual temperature:
    // d ln p / dz = -g / (R_d T_v), integrated per 500 m layer with Simpson's rule.
    let g = 9.80665_f64;
    let rd = 287.05_f64;
    let rv = 461.5_f64;
    let eps = rd / rv;
    let tv_env = |z: f64| {
        let t = env_temperature(z);
        let r = env_mixing_ratio(z);
        t * (1.0 + r / eps) / (1.0 + r)
    };
    let mut levels = Vec::new();
    let mut p = 100_000.0_f64;
    for i in 0..=24 {
        let z = i as f64 * 500.0;
        if i > 0 {
            let z0 = z - 500.0;
            let f = |zz: f64| -g / (rd * tv_env(zz));
            let dz = 500.0;
            let integral = dz / 6.0 * (f(z0) + 4.0 * f(z0 + 0.5 * dz) + f(z));
            p *= integral.exp();
        }
        levels.push(EnvironmentLevel {
            altitude: Length::new(z),
            pressure: Pressure::new(p),
            temperature: Temperature::new(env_temperature(z)),
            mixing_ratio: Dimensionless::new(env_mixing_ratio(z)),
        });
    }
    levels
}

// Independent helpers for the pressure-coordinate CAPE integral (all in f64, separately
// coded from the library).
const G: f64 = 9.80665;
const CP: f64 = 1005.0;
const RD: f64 = 287.05;
const RV: f64 = 461.5;
const LV: f64 = 2.501e6;
const EPS: f64 = RD / RV;

fn es_f64(t: f64) -> f64 {
    611.2 * (-(LV / RV) * (1.0 / t - 1.0 / 273.15)).exp()
}

fn rs_f64(t: f64, p: f64) -> f64 {
    let e = es_f64(t);
    EPS * e / (p - e)
}

fn tv_f64(t: f64, r: f64) -> f64 {
    t * (1.0 + r / EPS) / (1.0 + r)
}

fn p_along_dry(t: f64, t0: f64, p0: f64) -> f64 {
    p0 * (t / t0).powf(CP / RD)
}

fn independent_lcl(t0: f64, p0: f64, r0: f64) -> (f64, f64) {
    let mut lo = 150.0_f64;
    let mut hi = t0;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let f = rs_f64(mid, p_along_dry(mid, t0, p0)) - r0;
        if f < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t = 0.5 * (lo + hi);
    (t, p_along_dry(t, t0, p0))
}

fn dtdlnp_sat(t: f64, p: f64) -> f64 {
    let rs = rs_f64(t, p);
    let num = RD * t * (1.0 + LV * rs / (RD * t));
    let den = CP + LV * LV * rs * EPS / (RD * t * t);
    num / den
}

fn rk4_sat(t: f64, x_from: f64, x_to: f64, steps: usize) -> f64 {
    let mut tt = t;
    let mut xx = x_from;
    let h = (x_to - x_from) / steps as f64;
    for _ in 0..steps {
        let k1 = dtdlnp_sat(tt, xx.exp());
        let k2 = dtdlnp_sat(tt + 0.5 * h * k1, (xx + 0.5 * h).exp());
        let k3 = dtdlnp_sat(tt + 0.5 * h * k2, (xx + 0.5 * h).exp());
        let k4 = dtdlnp_sat(tt + h * k3, (xx + h).exp());
        tt += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        xx += h;
    }
    tt
}

type TestLevel = (f64, f64, f64, f64);

fn test_levels() -> Vec<TestLevel> {
    env_levels()
        .iter()
        .map(|l| {
            (
                l.altitude.value(),
                l.pressure.value(),
                l.temperature.value(),
                l.mixing_ratio.value(),
            )
        })
        .collect()
}

fn env_interp_at_z(levels: &[TestLevel], z: f64) -> (f64, f64, f64) {
    let n = levels.len();
    if z <= levels[0].0 {
        return (levels[0].1, levels[0].2, levels[0].3);
    }
    if z >= levels[n - 1].0 {
        return (levels[n - 1].1, levels[n - 1].2, levels[n - 1].3);
    }
    for i in 0..n - 1 {
        let (za, pa, ta, ra) = levels[i];
        let (zb, pb, tb, rb) = levels[i + 1];
        if z <= zb {
            let f = (z - za) / (zb - za);
            let p = (pa.ln() + f * (pb.ln() - pa.ln())).exp();
            let t = ta + f * (tb - ta);
            let r = ra + f * (rb - ra);
            return (p, t, r);
        }
    }
    let (_, p, t, r) = levels[n - 1];
    (p, t, r)
}

fn env_interp_at_p(levels: &[TestLevel], p: f64) -> (f64, f64, f64) {
    let n = levels.len();
    for i in 0..n - 1 {
        let (za, pa, ta, ra) = levels[i];
        let (zb, pb, tb, rb) = levels[i + 1];
        if p <= pa && p >= pb {
            let f = (pa.ln() - p.ln()) / (pa.ln() - pb.ln());
            let z = za + f * (zb - za);
            let t = ta + f * (tb - ta);
            let r = ra + f * (rb - ra);
            return (z, t, r);
        }
    }
    let (z, _, t, r) = levels[n - 1];
    (z, t, r)
}

fn parcel_state_from_pressure(
    t0: f64,
    p0: f64,
    r0: f64,
    t_lcl: f64,
    p_lcl: f64,
    p: f64,
) -> (f64, f64) {
    if p > p_lcl {
        (t0 * (p / p0).powf(RD / CP), r0)
    } else {
        let tp = rk4_sat(t_lcl, p_lcl.ln(), p.ln(), 64);
        (tp, rs_f64(tp, p))
    }
}

#[test]
fn cape_matches_independent_pressure_coordinate_integration() {
    let c = echo_atmos::moist::MoistThermoConstants {
        gravity: echo_core::units::Acceleration::new(G),
        cp_dry: echo_core::units::Energy::new(CP)
            / (echo_core::units::Mass::new(1.0) * Temperature::new(1.0)),
        rd: echo_core::units::Energy::new(RD)
            / (echo_core::units::Mass::new(1.0) * Temperature::new(1.0)),
        rv: echo_core::units::Energy::new(RV)
            / (echo_core::units::Mass::new(1.0) * Temperature::new(1.0)),
        latent_heat: echo_core::units::Energy::new(LV) / echo_core::units::Mass::new(1.0),
        reference_pressure: Pressure::new(100_000.0),
    };
    let env = EnvironmentProfile::new(env_levels()).unwrap();
    let t0 = 300.0_f64;
    let p0 = 100_000.0_f64;
    let r0 = 0.015_f64;

    let step = Length::new(25.0);
    let analysis = analyze_parcel(
        &c,
        &es_clausius,
        &env,
        Temperature::new(t0),
        Dimensionless::new(r0),
        step,
    )
    .unwrap();
    let lfc = analysis.lfc.expect("LFC must exist");
    let el = analysis.el.expect("EL must exist");
    let cape = analysis.cape.value();
    let cin = analysis.cin.value();
    println!(
        "parcel analysis: LCL = {:.1} K / {:.1} hPa, LFC = {:.0} m, EL = {:.0} m, CAPE = {:.2} J/kg, CIN = {:.2} J/kg",
        analysis.lcl.temperature.value(),
        analysis.lcl.pressure.value() / 100.0,
        lfc.value(),
        el.value(),
        cape,
        cin
    );
    assert!(analysis.lcl_altitude.is_some());
    assert!(lfc.value() > analysis.lcl_altitude.unwrap().value());
    assert!(el.value() > lfc.value());
    assert!(cape > 0.0);
    assert!(cin > 0.0);

    // Independent check in pressure coordinates:
    // CAPE = integral_{ln p_EL}^{ln p_LFC} R_d (T_v,parcel - T_v,env) d ln p.
    let levels = test_levels();
    let (t_lcl, p_lcl) = independent_lcl(t0, p0, r0);
    assert!((p_lcl - analysis.lcl.pressure.value()).abs() / p_lcl < 1e-7);
    assert!((t_lcl - analysis.lcl.temperature.value()).abs() < 1e-5);

    let (p_lfc, _, _) = env_interp_at_z(&levels, lfc.value());
    let (p_el, _, _) = env_interp_at_z(&levels, el.value());
    let n = 4000_usize;
    let x_lfc = p_lfc.ln();
    let x_el = p_el.ln();
    let h = (x_el - x_lfc) / n as f64;
    let mut t = rk4_sat(t_lcl, p_lcl.ln(), x_lfc, 800);
    let mut fvals = Vec::with_capacity(n + 1);
    for j in 0..=n {
        let x = x_lfc + j as f64 * h;
        let p = x.exp();
        let (_, t_env, r_env) = env_interp_at_p(&levels, p);
        let rp = rs_f64(t, p);
        let t_vp = tv_f64(t, rp);
        let t_ve = tv_f64(t_env, r_env);
        fvals.push(RD * (t_vp - t_ve));
        if j < n {
            let k1 = dtdlnp_sat(t, x.exp());
            let k2 = dtdlnp_sat(t + 0.5 * h * k1, (x + 0.5 * h).exp());
            let k3 = dtdlnp_sat(t + 0.5 * h * k2, (x + 0.5 * h).exp());
            let k4 = dtdlnp_sat(t + h * k3, (x + h).exp());
            t += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
    }
    let mut s = fvals[0] + fvals[n];
    for (k, fv) in fvals.iter().enumerate().take(n).skip(1) {
        let w = if k % 2 == 1 { 4.0 } else { 2.0 };
        s += w * fv;
    }
    let integral_from_lfc_to_el = h / 3.0 * s; // negative: h < 0 and f > 0
    let cape_independent = -integral_from_lfc_to_el;
    let rel = (cape - cape_independent).abs() / cape_independent;
    println!(
        "CAPE(z coordinate) = {cape:.3} J/kg, CAPE(p coordinate, Simpson 4000) = {cape_independent:.3} J/kg, rel = {rel:.2e}"
    );
    assert!(rel < 1e-2, "CAPE mismatch rel = {rel}");

    // Convergence: halving the altitude step changes CAPE by a small amount.
    let analysis_fine = analyze_parcel(
        &c,
        &es_clausius,
        &env,
        Temperature::new(t0),
        Dimensionless::new(r0),
        Length::new(12.5),
    )
    .unwrap();
    let coarse_fine = (analysis_fine.cape.value() - cape).abs() / analysis_fine.cape.value();
    println!("CAPE step 25 m -> 12.5 m change = {coarse_fine:.2e}");
    assert!(coarse_fine < 5e-3);
    assert!((analysis_fine.cape.value() - cape_independent).abs() / cape_independent < 1e-2);

    // Independent negative-buoyancy integral for CIN (test's own z grid and parcel ODE).
    let n_cin = 400_usize;
    let z_lfc = lfc.value();
    let dz = z_lfc / n_cin as f64;
    let mut prev_b = f64::NAN;
    let mut neg_area = 0.0;
    for i in 0..=n_cin {
        let z = i as f64 * dz;
        let (p, t_env, r_env) = env_interp_at_z(&levels, z);
        let (t_p, r_p) = parcel_state_from_pressure(t0, p0, r0, t_lcl, p_lcl, p);
        let t_ve = tv_f64(t_env, r_env);
        let b = G * (tv_f64(t_p, r_p) - t_ve) / t_ve;
        if i > 0 {
            neg_area += -0.5 * (prev_b.min(0.0) + b.min(0.0)) * dz;
        }
        prev_b = b;
    }
    let rel_cin = (cin - neg_area).abs() / neg_area;
    println!(
        "CIN = {cin:.3} J/kg, independent negative area = {neg_area:.3} J/kg, rel = {rel_cin:.2e}"
    );
    assert!(rel_cin < 3e-2, "CIN mismatch rel = {rel_cin}");
}

#[test]
fn balanced_winds_low_high_hemispheres_and_limits() {
    let omega = Frequency::new(7.2921e-5);
    let lat45 = Dimensionless::new(45.0_f64.to_radians());
    let f_n = coriolis_parameter(omega, lat45);
    let f_expected = 2.0 * 7.2921e-5 * 45.0_f64.to_radians().sin();
    assert!((f_n.value() - f_expected).abs() < 1e-18);

    let rho = Density::new(1.225);
    let r = Length::new(1.0e6);
    // 1 hPa / 100 km = 100 Pa / 1e5 m = 0.001 Pa/m.
    let grad = pressure_gradient_magnitude(Pressure::new(100.0), Length::new(100_000.0)).unwrap();
    assert!((grad.value() - 0.001).abs() < 1e-15);

    // Card PH-09-003 / PH-09-002 values: V_g = 7.916, V_low = 7.387, V_high = 8.640 m/s.
    let vg = grad.value() / (rho.value() * f_n.value());
    let v_low = gradient_wind_speed(grad, rho, f_n, r, PressureSystem::Low).unwrap();
    let v_high = gradient_wind_speed(grad, rho, f_n, r, PressureSystem::High).unwrap();
    println!(
        "V_g = {:.4}, V_low = {:.4}, V_high = {:.4} m/s",
        vg,
        v_low.value(),
        v_high.value()
    );
    assert!((vg - 7.916).abs() < 1e-3);
    assert!((v_low.value() - 7.387).abs() < 1e-3);
    assert!((v_high.value() - 8.640).abs() < 1e-3);
    assert!(v_low.value() < vg && vg < v_high.value());

    // Residuals of the balance equations: V^2/r +/- f V - grad/rho.
    let resid_low = v_low.value().powi(2) / r.value() + f_n.value() * v_low.value()
        - grad.value() / rho.value();
    let resid_high = v_high.value().powi(2) / r.value() - f_n.value() * v_high.value()
        + grad.value() / rho.value();
    assert!(resid_low.abs() / (grad.value() / rho.value()) < 1e-12);
    assert!(resid_high.abs() / (grad.value() / rho.value()) < 1e-12);

    // High-pressure limit: discriminant f^2 r^2 - 4 r |grad p|/rho = 0 at
    // |grad p| = f^2 r rho / 4. Beyond it there is no steady solution.
    let grad_limit = PressureGradient::new(f_n.value().powi(2) * r.value() * rho.value() / 4.0);
    let v_limit = gradient_wind_speed(grad_limit, rho, f_n, r, PressureSystem::High).unwrap();
    assert!((v_limit.value() - 0.5 * f_n.value() * r.value()).abs() < 1e-9);
    let below = pressure_gradient(f_n.value().powi(2) * r.value() * rho.value() * 0.24, 0.0).east;
    let v_below = gradient_wind_speed(below, rho, f_n, r, PressureSystem::High).unwrap();
    assert!(v_below.value() < v_limit.value());
    let above = pressure_gradient(f_n.value().powi(2) * r.value() * rho.value() * 0.26, 0.0).east;
    match gradient_wind_speed(above, rho, f_n, r, PressureSystem::High) {
        Err(MoistError::NoSteadySolution { .. }) => {}
        other => panic!("expected NoSteadySolution, got {other:?}"),
    }
    // Low pressure remains solvable near the equator (cyclostrophic limit).
    let f_small = f_n.value() * 1e-8;
    let v_cyclo =
        gradient_wind_speed(grad, rho, Frequency::new(f_small), r, PressureSystem::Low).unwrap();
    let v_cyclo_expected = (r.value() * grad.value() / rho.value()).sqrt();
    assert!((v_cyclo.value() - v_cyclo_expected).abs() / v_cyclo_expected < 1e-6);

    // Large-radius limit -> geostrophic wind for both low and high.
    let r_big = Length::new(1.0e12);
    let v_low_big = gradient_wind_speed(grad, rho, f_n, r_big, PressureSystem::Low).unwrap();
    let v_high_big = gradient_wind_speed(grad, rho, f_n, r_big, PressureSystem::High).unwrap();
    assert!((v_low_big.value() - vg).abs() / vg < 1e-6);
    assert!((v_high_big.value() - vg).abs() / vg < 1e-6);

    // Rotation sense: northern low counterclockwise, northern high clockwise; southern
    // hemisphere reversed.
    let f_s = -f_n;
    assert_eq!(
        gradient_wind_rotation_sign(PressureSystem::Low, f_n).unwrap(),
        1
    );
    assert_eq!(
        gradient_wind_rotation_sign(PressureSystem::High, f_n).unwrap(),
        -1
    );
    assert_eq!(
        gradient_wind_rotation_sign(PressureSystem::Low, f_s).unwrap(),
        -1
    );
    assert_eq!(
        gradient_wind_rotation_sign(PressureSystem::High, f_s).unwrap(),
        1
    );

    // Geostrophic vector: pressure increasing to the north (low pressure to the south)
    // gives westward flow in the northern hemisphere, eastward in the southern.
    let gradient_north = pressure_gradient(0.0, 0.001);
    let w_n = geostrophic_wind(gradient_north, rho, f_n).unwrap();
    let w_s = geostrophic_wind(gradient_north, rho, f_s).unwrap();
    assert!(w_n.east.value() < 0.0 && w_n.north.value().abs() < 1e-15);
    assert!(w_s.east.value() > 0.0);
    assert!((w_n.east.value() + w_s.east.value()).abs() < 1e-15);
    assert!((w_n.east.value().abs() - vg).abs() / vg < 1e-12);
    // f = 0 must error.
    assert!(geostrophic_wind(gradient_north, rho, Frequency::new(0.0)).is_err());
    // dp/dx > 0 gives northward flow in the northern hemisphere.
    let gradient_east = pressure_gradient(0.001, 0.0);
    let w_e = geostrophic_wind(gradient_east, rho, f_n).unwrap();
    assert!(w_e.north.value() > 0.0 && w_e.east.value().abs() < 1e-15);

    // Wind profile neutral limit.
    let params = StabilityParams {
        gamma: Dimensionless::new(16.0),
        beta: Dimensionless::new(5.0),
    };
    let u_log = wind_speed_log_law(
        Velocity::new(0.3),
        Length::new(0.03),
        Length::new(10.0),
        Dimensionless::new(0.4),
    )
    .unwrap();
    let u_mo = wind_speed_monin_obukhov(
        Velocity::new(0.3),
        Length::new(0.03),
        Length::new(10.0),
        Dimensionless::new(0.4),
        Length::new(f64::INFINITY),
        &params,
    )
    .unwrap();
    assert!((u_log.value() - u_mo.value()).abs() < 1e-12);
}
