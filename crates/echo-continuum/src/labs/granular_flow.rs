//! Phenomenon labs of T-0340: wear, erosion, adhesion, segregation, avalanche,
//! dust emission, dilatancy, the Brazil-nut effect and caking.
//!
//! Terms: PH-04-014, PH-04-015, PH-04-017, PH-04-024, PH-04-026,
//! PH-04-027, PH-04-056, PH-04-059, PH-04-061

use crate::granular_flow::{
    self as gf, adhesion, avalanche, brazil_nut, caking, dilatancy, dust, erosion, segregation,
    wear,
};
use echo_core::units::{
    Acceleration, Density, Dimensionless, Force, Length, Pressure, Time, Velocity, Volume,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

/// All labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "continuum.granular_wear",
            title: "摺動面の摩耗（Archard 則）",
            terms: &["PH-04-014"],
            params: &[
                "continuum.granular_flow.wear_coefficient",
                "continuum.granular_flow.wear_hardness",
                "continuum.granular_flow.wear_load",
            ],
            run: wear_lab,
        },
        Lab {
            id: "continuum.granular_erosion",
            title: "粒子流と流れによる侵食",
            terms: &["PH-04-015"],
            params: &[
                "continuum.granular_flow.erosion_coefficient",
                "continuum.granular_flow.erosion_velocity",
                "continuum.granular_flow.erosion_shear_stress",
                "continuum.granular_flow.erosion_critical_stress",
            ],
            run: erosion_lab,
        },
        Lab {
            id: "continuum.granular_adhesion",
            title: "付着接触（JKR と DMT）",
            terms: &["PH-04-017"],
            params: &[
                "continuum.granular_flow.adhesion_work",
                "continuum.granular_flow.adhesion_work_scale",
                "continuum.granular_flow.adhesion_radius",
                "continuum.granular_flow.adhesion_modulus",
            ],
            run: adhesion_lab,
        },
        Lab {
            id: "continuum.granular_segregation",
            title: "振動粒状体の粒径偏析",
            terms: &["PH-04-024"],
            params: &[
                "continuum.granular_flow.segregation_diffusivity",
                "continuum.granular_flow.segregation_velocity",
                "continuum.granular_flow.segregation_initial_fraction",
            ],
            run: segregation_lab,
        },
        Lab {
            id: "continuum.granular_avalanche",
            title: "斜面の雪崩れ（Coulomb 滑り）",
            terms: &["PH-04-026"],
            params: &[
                "continuum.granular_flow.avalanche_static_friction",
                "continuum.granular_flow.avalanche_kinetic_friction",
                "continuum.granular_flow.avalanche_slope_angle",
                "continuum.granular_flow.avalanche_gravity",
            ],
            run: avalanche_lab,
        },
        Lab {
            id: "continuum.granular_dust",
            title: "風による砂塵の放出",
            terms: &["PH-04-027"],
            params: &[
                "continuum.granular_flow.dust_friction_velocity",
                "continuum.granular_flow.dust_grain_diameter",
                "continuum.granular_flow.dust_threshold_coefficient",
                "continuum.granular_flow.dust_particle_density",
            ],
            run: dust_lab,
        },
        Lab {
            id: "continuum.granular_dilatancy",
            title: "密な粒状体のダイラタンシー",
            terms: &["PH-04-056"],
            params: &[
                "continuum.granular_flow.dilatancy_angle",
                "continuum.granular_flow.dilatancy_shear_strain",
                "continuum.granular_flow.dilatancy_initial_void_ratio",
            ],
            run: dilatancy_lab,
        },
        Lab {
            id: "continuum.granular_brazil_nut",
            title: "振動容器のブラジルナッツ効果",
            terms: &["PH-04-059"],
            params: &[
                "continuum.granular_flow.brazil_nut_amplitude_scale",
                "continuum.granular_flow.brazil_nut_frequency",
            ],
            run: brazil_nut_lab,
        },
        Lab {
            id: "continuum.granular_caking",
            title: "液架橋による粉体の固結",
            terms: &["PH-04-061"],
            params: &[
                "continuum.granular_flow.caking_surface_tension",
                "continuum.granular_flow.caking_surface_tension_scale",
                "continuum.granular_flow.caking_contact_angle",
                "continuum.granular_flow.caking_particle_radius",
            ],
            run: caking_lab,
        },
    ]
}

fn wear_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-04-014"];
    let k = Dimensionless::new(p.si_value("continuum.granular_flow.wear_coefficient")?);
    let hardness = p.si_value("continuum.granular_flow.wear_hardness")?;
    let load = p.si_value("continuum.granular_flow.wear_load")?;
    let radius = 1.0e-3_f64;
    let slide = 1.0_f64;
    let field = wear::wear_field(
        k,
        Force::new(load),
        Pressure::new(hardness),
        Length::new(slide),
        Length::new(radius),
        112,
        64,
    )
    .map_err(echo_lab::lab_err)?;
    let expected_v = k.value() * load * slide / hardness;
    let max_depth = field
        .depth
        .iter()
        .map(|d| d.value())
        .fold(0.0_f64, f64::max);
    let depths_nm: Vec<f64> = field.depth.iter().map(|d| d.value() * 1e6).collect();
    let image = LabImage::false_color(
        "wear_scar",
        format!(
            "摩耗深さ (µm)、0..{:.3} µm、接触域 112x112 格子",
            max_depth * 1e6
        ),
        112,
        112,
        &depths_nm,
        (0.0, (max_depth * 1e6).max(1e-30)),
    )?;
    let history: Vec<(f64, f64)> = field
        .history
        .iter()
        .map(|(s, v)| (s.value(), v.value() * 1e9))
        .collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "worn_volume",
            "sliding distance (m)",
            "removed volume (mm^3)",
            history,
        )],
        checks: vec![Check::relative(
            "removed volume (m^3)",
            TERMS,
            (
                Evidence::Analytic,
                "Archard V = k F s / H compared with local Hertz-pressure integration",
            ),
            field.removed_volume.value(),
            expected_v,
            0.02,
        )],
        warnings: vec!["摩耗係数 k と硬さ H は材料データ未整備のため（未照合）".to_string()],
        ..LabOutput::default()
    })
}

fn erosion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-04-015"];
    let k = p.si_value("continuum.granular_flow.erosion_coefficient")?;
    let v = p.si_value("continuum.granular_flow.erosion_velocity")?;
    let tau = p.si_value("continuum.granular_flow.erosion_shear_stress")?;
    let tau_c = p.si_value("continuum.granular_flow.erosion_critical_stress")?;
    let rho = 2500.0_f64;
    let grid = 96usize;
    let side = 0.02_f64;
    let field = erosion::erode_wavy_surface(
        k,
        Velocity::new(v),
        Dimensionless::new(2.0),
        Density::new(rho),
        gf::ArealMass::new(1.0),
        Dimensionless::new(0.5),
        Length::new(0.002),
        Length::new(0.02),
        Length::new(side),
        grid,
    )
    .map_err(echo_lab::lab_err)?;
    let dx = side / grid as f64;
    let geometric_mass = rho * dx * dx * field.depth.iter().map(|d| d.value()).sum::<f64>();
    let depth_nm: Vec<f64> = field.depth.iter().map(|d| d.value() * 1e9).collect();
    let max_depth = depth_nm.iter().copied().fold(0.0_f64, f64::max);
    let image = LabImage::false_color(
        "erosion_wavy_surface",
        format!(
            "侵食深さ (nm)、0..{:.3} nm、96x96 格子の波状表面",
            max_depth
        ),
        grid,
        grid,
        &depth_nm,
        (0.0, max_depth.max(1e-30)),
    )?;
    let mut ductile = Vec::with_capacity(181);
    let mut brittle = Vec::with_capacity(181);
    for i in 0..=180 {
        let a = i as f64 / 180.0 * core::f64::consts::FRAC_PI_2;
        ductile.push((
            a.to_degrees(),
            erosion::ductile_angle_factor(Dimensionless::new(a))
                .map_err(echo_lab::lab_err)?
                .value(),
        ));
        brittle.push((
            a.to_degrees(),
            erosion::brittle_angle_factor(Dimensionless::new(a))
                .map_err(echo_lab::lab_err)?
                .value(),
        ));
    }
    let mut shear_curve = Vec::with_capacity(101);
    for i in 0..=100 {
        let t = 2.0 * tau_c * i as f64 / 100.0;
        let rate = erosion::shear_erosion_rate(
            1.0,
            Pressure::new(t),
            Pressure::new(tau_c),
            Dimensionless::new(1.0),
        )
        .map_err(echo_lab::lab_err)?;
        shear_curve.push((t, rate.value()));
    }
    let applied_rate = erosion::shear_erosion_rate(
        1.0,
        Pressure::new(tau),
        Pressure::new(tau_c),
        Dimensionless::new(1.0),
    )
    .map_err(echo_lab::lab_err)?;
    let zero_rate = erosion::shear_erosion_rate(
        1.0,
        Pressure::new(0.9 * tau_c),
        Pressure::new(tau_c),
        Dimensionless::new(1.0),
    )
    .map_err(echo_lab::lab_err)?;
    let mut peak_angle = 0.0_f64;
    let mut peak = f64::NEG_INFINITY;
    for i in 0..=1800 {
        let a = i as f64 / 1800.0 * core::f64::consts::FRAC_PI_2;
        let f = erosion::ductile_angle_factor(Dimensionless::new(a))
            .map_err(echo_lab::lab_err)?
            .value();
        if f > peak {
            peak = f;
            peak_angle = a.to_degrees();
        }
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "angle_factor_ductile",
                "impact angle (deg)",
                "normalised erosion factor",
                ductile,
            ),
            Series::new(
                "angle_factor_brittle",
                "impact angle (deg)",
                "normalised erosion factor",
                brittle,
            ),
            Series::new(
                "shear_erosion_curve",
                "bed shear stress (Pa)",
                "mass flux (kg m^-2 s^-1)",
                shear_curve,
            ),
            Series::new(
                "shear_erosion_applied",
                "bed shear stress (Pa)",
                "mass flux (kg m^-2 s^-1)",
                vec![(0.0, 0.0), (tau, applied_rate.value())],
            ),
        ],
        checks: vec![
            Check::relative(
                "removed mass from depth (kg)",
                TERMS,
                (
                    Evidence::Invariant,
                    "mass balance: rho * area * sum(depth) equals impact accounting",
                ),
                geometric_mass,
                field.removed_mass.value(),
                1e-12,
            ),
            Check::absolute(
                "shear erosion below threshold (kg m^-2 s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Partheniades threshold law: rate is exactly zero for tau <= tau_c",
                ),
                zero_rate.value(),
                0.0,
                0.0,
            ),
            Check::absolute(
                "ductile peak angle (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Finnie cutting erosion peaks at 20-30 deg (card PH-04-015 T0)",
                ),
                peak_angle,
                25.0,
                5.0,
            ),
        ],
        warnings: vec![
            "K_e と角度形状関数は実験室の形式（未照合）; 速度指数は n=2 に固定".to_string(),
        ],
        ..LabOutput::default()
    })
}

fn adhesion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-04-017"];
    let w_raw = p.si_value("continuum.granular_flow.adhesion_work")?;
    let scale = p.si_value("continuum.granular_flow.adhesion_work_scale")?;
    let r = p.si_value("continuum.granular_flow.adhesion_radius")?;
    let e = p.si_value("continuum.granular_flow.adhesion_modulus")?;
    let w = w_raw * scale;
    let work = gf::SurfaceEnergy::new(w);
    let radius = Length::new(r);
    let modulus = Pressure::new(e);
    let points =
        adhesion::jkr_force_displacement(work, radius, modulus, 80).map_err(echo_lab::lab_err)?;
    let curve: Vec<(f64, f64)> = points
        .iter()
        .map(|pt| (pt.separation.value() * 1e9, pt.load.value() * 1e6))
        .collect();
    // Numerical minimum of P(a) over the contact radius.
    let a_est = ((9.0 / 8.0) * core::f64::consts::PI * w * r * r / e).cbrt();
    let (mut lo, mut hi) = (0.05 * a_est, 4.0 * a_est);
    let phi = 0.618_033_988_749_894_9_f64;
    let eval = |a: f64| -> Result<f64, LabError> {
        Ok(
            adhesion::jkr_normal_load(Length::new(a), work, radius, modulus)
                .map_err(echo_lab::lab_err)?
                .value(),
        )
    };
    let mut c = hi - phi * (hi - lo);
    let mut d = lo + phi * (hi - lo);
    let mut fc = eval(c)?;
    let mut fd = eval(d)?;
    for _ in 0..120 {
        if fc < fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - phi * (hi - lo);
            fc = eval(c)?;
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + phi * (hi - lo);
            fd = eval(d)?;
        }
    }
    let numeric_pull_off = 0.5 * (fc + fd);
    let analytic_pull_off = -1.5 * core::f64::consts::PI * w * r;
    // Hertz limit: solve P(a) = F with W_ad = 0 by bisection.
    let load_test = 100.0e-6_f64;
    let w0 = gf::SurfaceEnergy::new(0.0);
    let mut a_hi = a_est.max(1e-9);
    while adhesion::jkr_normal_load(Length::new(a_hi), w0, radius, modulus)
        .map_err(echo_lab::lab_err)?
        .value()
        < load_test
    {
        a_hi *= 2.0;
    }
    let mut a_lo = 0.0_f64;
    for _ in 0..120 {
        let mid = 0.5 * (a_lo + a_hi);
        let val = adhesion::jkr_normal_load(Length::new(mid), w0, radius, modulus)
            .map_err(echo_lab::lab_err)?
            .value();
        if val < load_test {
            a_lo = mid;
        } else {
            a_hi = mid;
        }
    }
    let hertz_numeric = 0.5 * (a_lo + a_hi);
    let hertz_analytic = (3.0 * load_test * r / (4.0 * e)).cbrt();
    let jkr = adhesion::jkr_pull_off(work, radius).map_err(echo_lab::lab_err)?;
    let dmt = adhesion::dmt_pull_off(work, radius).map_err(echo_lab::lab_err)?;
    Ok(LabOutput {
        series: vec![Series::new(
            "jkr_force_separation",
            "separation (nm)",
            "normal load (µN)",
            curve,
        )],
        checks: vec![
            Check::relative(
                "JKR pull-off from minimum of P(a) (N)",
                TERMS,
                (
                    Evidence::Analytic,
                    "minimum of JKR P(a) = 4 E* a^3/(3R) - sqrt(8 pi W E* a^3) equals 3/2 pi W R",
                ),
                numeric_pull_off,
                analytic_pull_off,
                1e-6,
            ),
            Check::relative(
                "Hertz contact radius limit W=0 (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "bisection root of P(a)=F with W=0 against a=(3FR/(4E*))^(1/3)",
                ),
                hertz_numeric,
                hertz_analytic,
                1e-9,
            ),
            Check::relative(
                "DMT / JKR pull-off ratio",
                TERMS,
                (Evidence::Analytic, "(2 pi W R) / (3/2 pi W R) = 4/3"),
                dmt.value() / jkr.value(),
                4.0 / 3.0,
                1e-12,
            ),
        ],
        warnings: vec!["付着仕事 W_ad は材料データ未整備のため（未照合）".to_string()],
        ..LabOutput::default()
    })
}

fn segregation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-04-024"];
    let d = p.si_value("continuum.granular_flow.segregation_diffusivity")?;
    let u = p.si_value("continuum.granular_flow.segregation_velocity")?;
    let phi0 = p.si_value("continuum.granular_flow.segregation_initial_fraction")?;
    let cells = 64usize;
    let length = 0.05_f64;
    let dz = length / cells as f64;
    let dt = 0.35 * (dz * dz / d.max(1e-30)).min(dz / u.abs().max(1e-30));
    let total_time = 300.0_f64;
    let steps = (total_time / dt).ceil() as usize;
    let dt_actual = total_time / steps as f64;
    let mut phi = vec![phi0; cells];
    let initial_total: f64 = phi.iter().sum::<f64>() * dz;
    let stride = (steps / 110).max(1);
    let mut snapshots: Vec<Vec<f64>> = Vec::new();
    snapshots.push(phi.clone());
    let mut top_history = Vec::new();
    for step in 1..=steps {
        segregation::segregation_step(
            &mut phi,
            gf::Diffusivity::new(d),
            Velocity::new(u),
            Length::new(dz),
            Time::new(dt_actual),
        )
        .map_err(echo_lab::lab_err)?;
        if step % stride == 0 || step == steps {
            snapshots.push(phi.clone());
            top_history.push((step as f64 * dt_actual, phi[cells - 1]));
        }
    }
    let final_total: f64 = phi.iter().sum::<f64>() * dz;
    let top = phi[cells - 1];
    let ncols = snapshots.len().min(140);
    let height = cells;
    let mut field = vec![0.0_f64; ncols * height];
    for (col, snap) in snapshots.iter().take(ncols).enumerate() {
        for row in 0..height {
            let depth_index = height - 1 - row;
            field[row * ncols + col] = snap[depth_index];
        }
    }
    let image = LabImage::false_color(
        "segregation_spacetime",
        "大粒子の体積分率 (1)、0..1、横軸=時間・縦軸=高さ（上が上端）",
        ncols,
        height,
        &field,
        (0.0, 1.0),
    )?;
    let profile: Vec<(f64, f64)> = phi
        .iter()
        .enumerate()
        .map(|(i, v)| ((i as f64 + 0.5) * dz * 1000.0, *v))
        .collect();
    let (sym_change, _) = segregation::segregation_profile(
        Dimensionless::new(phi0),
        gf::Diffusivity::new(d),
        Velocity::new(0.0),
        Length::new(dz),
        Time::new(dt_actual.min(0.01)),
        cells,
        50,
    )
    .map_err(echo_lab::lab_err)?;
    let expected_top = segregation::segregation_stationary_top(
        gf::Diffusivity::new(d),
        Velocity::new(u),
        Length::new(dz),
        cells,
    )
    .map_err(echo_lab::lab_err)?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "final_depth_profile",
                "height above bottom (mm)",
                "large-species volume fraction (1)",
                profile,
            ),
            Series::new(
                "top_fraction_time",
                "time (s)",
                "top-cell volume fraction (1)",
                top_history,
            ),
        ],
        checks: vec![
            Check::relative(
                "column integral of phi dz (m)",
                TERMS,
                (
                    Evidence::Invariant,
                    "zero-flux boundary conditions conserve the integral of phi",
                ),
                final_total,
                initial_total,
                1e-12,
            ),
            Check::absolute(
                "max change with U=0 (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "two identical species (U=0) cannot segregate from a uniform mixture",
                ),
                sym_change.value(),
                0.0,
                1e-12,
            ),
            Check::relative(
                "top-cell stationary fraction (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "cell average of the logistic zero-flux stationary profile phi=1/(1+exp(-(U/D)(z-L/2)))",
                ),
                top,
                expected_top.value(),
                1e-4,
            ),
        ],
        warnings: vec![
            "偏析速度 U の閉じた式はカードで未確定（未照合）; 実験室の代表値".to_string(),
        ],
        ..LabOutput::default()
    })
}

fn avalanche_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-04-026"];
    let mu_s = p.si_value("continuum.granular_flow.avalanche_static_friction")?;
    let mu_k = p.si_value("continuum.granular_flow.avalanche_kinetic_friction")?;
    let theta = p.si_value("continuum.granular_flow.avalanche_slope_angle")?;
    let g = p.si_value("continuum.granular_flow.avalanche_gravity")?;
    let dt = 5.0e-4_f64;
    let steps = 2000usize;
    let samples = avalanche::block_slide(
        Dimensionless::new(theta),
        Dimensionless::new(mu_s),
        Dimensionless::new(mu_k),
        Acceleration::new(g),
        Time::new(dt),
        steps,
    )
    .map_err(echo_lab::lab_err)?;
    let speed: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.time.value(), s.speed.value()))
        .collect();
    let distance: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.time.value(), s.distance.value()))
        .collect();
    let t_final = samples[samples.len() - 1].time.value();
    let starts = theta.tan() > mu_s;
    let accel = g * (theta.sin() - mu_k * theta.cos());
    let expected_distance = if starts && accel > 0.0 {
        0.5 * accel * t_final * t_final
    } else {
        0.0
    };
    // Critical start angle by bisection on the model predicate.
    let mut lo = 0.0_f64;
    let mut hi = core::f64::consts::FRAC_PI_2 - 1e-12;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let probe = avalanche::block_slide(
            Dimensionless::new(mid),
            Dimensionless::new(mu_s),
            Dimensionless::new(mu_k),
            Acceleration::new(g),
            Time::new(1e-4),
            1,
        )
        .map_err(echo_lab::lab_err)?;
        if probe[0].sliding {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let critical = 0.5 * (lo + hi);
    let start =
        avalanche::start_slope_threshold(Dimensionless::new(mu_s)).map_err(echo_lab::lab_err)?;
    let stop =
        avalanche::stop_slope_threshold(Dimensionless::new(mu_k)).map_err(echo_lab::lab_err)?;
    Ok(LabOutput {
        series: vec![
            Series::new("slide_speed", "time (s)", "speed (m s^-1)", speed),
            Series::new("slide_distance", "time (s)", "distance (m)", distance),
        ],
        checks: vec![
            Check::relative(
                "distance at t from numerical block ODE (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "constant-acceleration kinematics: s = 1/2 g(sin theta - mu_k cos theta) t^2",
                ),
                samples[samples.len() - 1].distance.value(),
                expected_distance,
                1e-9,
            ),
            Check::absolute(
                "critical start angle from bisection (rad)",
                TERMS,
                (
                    Evidence::Analytic,
                    "root of tan theta = mu_s found by bisection against atan(mu_s)",
                ),
                critical,
                mu_s.atan(),
                1e-9,
            ),
            Check::relative(
                "start minus stop angle (rad)",
                TERMS,
                (
                    Evidence::Analytic,
                    "hysteresis atan(mu_s) - atan(mu_k) > 0 for mu_s > mu_k",
                ),
                start.value() - stop.value(),
                mu_s.atan() - mu_k.atan(),
                1e-12,
            ),
        ],
        warnings: vec![
            "摩擦係数は材料データ未整備のため（未照合）; T1 の斜面一様ブロックモデル".to_string(),
        ],
        ..LabOutput::default()
    })
}

fn dust_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-04-027"];
    let u = p.si_value("continuum.granular_flow.dust_friction_velocity")?;
    let d = p.si_value("continuum.granular_flow.dust_grain_diameter")?;
    let a_coef = p.si_value("continuum.granular_flow.dust_threshold_coefficient")?;
    let rho_p = p.si_value("continuum.granular_flow.dust_particle_density")?;
    let rho_a = 1.225_f64;
    let g = 9.80665_f64;
    let c_coef = 1.0_f64;
    let ut = dust::threshold_friction_velocity(
        Density::new(rho_p),
        Density::new(rho_a),
        Acceleration::new(g),
        Length::new(d),
        Dimensionless::new(a_coef),
    )
    .map_err(echo_lab::lab_err)?;
    let q = dust::transport_rate(
        Velocity::new(u),
        ut,
        Density::new(rho_a),
        Acceleration::new(g),
        Dimensionless::new(c_coef),
    )
    .map_err(echo_lab::lab_err)?;
    let mut curve = Vec::with_capacity(151);
    for i in 0..=150 {
        let uu = 3.0 * ut.value() * i as f64 / 150.0;
        let qq = dust::transport_rate(
            Velocity::new(uu),
            ut,
            Density::new(rho_a),
            Acceleration::new(g),
            Dimensionless::new(c_coef),
        )
        .map_err(echo_lab::lab_err)?;
        curve.push((uu, qq.value()));
    }
    let operating = vec![(0.0, 0.0), (u, q.value())];
    // Diagnostic map over (u*, d).
    let width = 192usize;
    let height = 128usize;
    let mut field = vec![0.0_f64; width * height];
    let mut max_q = 0.0_f64;
    for row in 0..height {
        let diam = 1.0e-4 * (10.0_f64).powf(row as f64 / (height - 1) as f64);
        let ut_cell = dust::threshold_friction_velocity(
            Density::new(rho_p),
            Density::new(rho_a),
            Acceleration::new(g),
            Length::new(diam),
            Dimensionless::new(a_coef),
        )
        .map_err(echo_lab::lab_err)?;
        for col in 0..width {
            let uu = 0.05 + 0.75 * col as f64 / (width - 1) as f64;
            let qq = dust::transport_rate(
                Velocity::new(uu),
                ut_cell,
                Density::new(rho_a),
                Acceleration::new(g),
                Dimensionless::new(c_coef),
            )
            .map_err(echo_lab::lab_err)?;
            field[row * width + col] = qq.value();
            max_q = max_q.max(qq.value());
        }
    }
    let image = LabImage::false_color(
        "dust_transport_map",
        format!(
            "輸送量 q (kg m^-1 s^-1)、0..{:.4}、横軸 u* 0.05..0.80 m/s・縦軸 d 0.1..1.0 mm",
            max_q
        ),
        width,
        height,
        &field,
        (0.0, max_q.max(1e-30)),
    )?;
    let zero = dust::transport_rate(
        Velocity::new(0.99 * ut.value()),
        ut,
        Density::new(rho_a),
        Acceleration::new(g),
        Dimensionless::new(c_coef),
    )
    .map_err(echo_lab::lab_err)?;
    // Log-log slopes of threshold vs diameter and flux vs u*.
    let n = 17usize;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for j in 0..n {
        let frac = j as f64 / (n - 1) as f64;
        let diam = d * 0.25 * 16.0_f64.powf(frac);
        let utj = dust::threshold_friction_velocity(
            Density::new(rho_p),
            Density::new(rho_a),
            Acceleration::new(g),
            Length::new(diam),
            Dimensionless::new(a_coef),
        )
        .map_err(echo_lab::lab_err)?;
        xs.push(diam.ln());
        ys.push(utj.value().ln());
    }
    let slope_d = log_log_slope(&xs, &ys);
    let m = 33usize;
    let mut xu = Vec::with_capacity(m);
    let mut yq = Vec::with_capacity(m);
    for j in 0..m {
        let frac = j as f64 / (m - 1) as f64;
        let uu = ut.value() * 50.0 * 4.0_f64.powf(frac);
        let qq = dust::transport_rate(
            Velocity::new(uu),
            ut,
            Density::new(rho_a),
            Acceleration::new(g),
            Dimensionless::new(c_coef),
        )
        .map_err(echo_lab::lab_err)?;
        xu.push(uu.ln());
        yq.push(qq.value().ln());
    }
    let slope_q = log_log_slope(&xu, &yq);
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "transport_curve",
                "friction velocity u* (m s^-1)",
                "mass flux q (kg m^-1 s^-1)",
                curve,
            ),
            Series::new(
                "operating_point",
                "friction velocity u* (m s^-1)",
                "mass flux q (kg m^-1 s^-1)",
                operating,
            ),
        ],
        checks: vec![
            Check::absolute(
                "transport below threshold (kg m^-1 s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Owen flux is exactly zero for u* <= u*_t",
                ),
                zero.value(),
                0.0,
                0.0,
            ),
            Check::absolute(
                "log-log slope u*_t vs grain diameter",
                TERMS,
                (
                    Evidence::Analytic,
                    "Bagnold threshold u*_t proportional to sqrt(d), fitted by regression",
                ),
                slope_d,
                0.5,
                1e-9,
            ),
            Check::absolute(
                "log-log slope q vs u* at u* >> u*_t",
                TERMS,
                (
                    Evidence::Analytic,
                    "Owen transport approaches q proportional to u*^3 when u*_t/u* is small",
                ),
                slope_q,
                3.0,
                0.1,
            ),
        ],
        warnings: vec!["Bagnold 係数 A・Owen 係数 C・粒径・密度の既定値は未照合".to_string()],
        ..LabOutput::default()
    })
}

fn log_log_slope(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let mx = xs.iter().sum::<f64>() / n;
    let my = ys.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut den = 0.0;
    for (&x, &y) in xs.iter().zip(ys) {
        num += (x - mx) * (y - my);
        den += (x - mx) * (x - mx);
    }
    num / den
}

fn dilatancy_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-04-056"];
    let psi = p.si_value("continuum.granular_flow.dilatancy_angle")?;
    let gamma_total = p.si_value("continuum.granular_flow.dilatancy_shear_strain")?;
    let e0 = p.si_value("continuum.granular_flow.dilatancy_initial_void_ratio")?;
    let h0 = 0.1_f64;
    let samples = dilatancy::shear_layer(
        Length::new(h0),
        Dimensionless::new(e0),
        Dimensionless::new(psi),
        Dimensionless::new(gamma_total),
        50,
    )
    .map_err(echo_lab::lab_err)?;
    let vol_strain: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.shear_strain.value(), s.volumetric_strain.value()))
        .collect();
    let height_curve: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.shear_strain.value(), s.height.value() * 1000.0))
        .collect();
    let void_curve: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.shear_strain.value(), s.void_ratio.value()))
        .collect();
    let last = samples[samples.len() - 1];
    let side = 64usize;
    let mut field = vec![0.0_f64; side * side];
    let max_disp = gamma_total * h0 * 1000.0;
    for row in 0..side {
        let y = h0 * (side - row) as f64 / side as f64;
        let val = gamma_total * y * 1000.0;
        for col in 0..side {
            field[row * side + col] = val;
        }
    }
    let image = LabImage::false_color(
        "shear_displacement",
        format!("水平変位 u_x (mm)、0..{:.4} mm、模式的な鉛直断面", max_disp),
        side,
        side,
        &field,
        (0.0, max_disp.max(1e-30)),
    )?;
    let expected_void = Dimensionless::new(e0 + (1.0 + e0) * last.volumetric_strain.value());
    let expected_height = h0 * (1.0 + expected_void.value()) / (1.0 + e0);
    let phi_cv = 33.0_f64.to_radians();
    let peak = dilatancy::peak_friction_angle(Dimensionless::new(phi_cv), Dimensionless::new(psi))
        .map_err(echo_lab::lab_err)?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "volumetric_vs_shear",
                "shear strain gamma (1)",
                "volumetric strain eps_v (1)",
                vol_strain,
            ),
            Series::new(
                "height_vs_shear",
                "shear strain gamma (1)",
                "layer height (mm)",
                height_curve,
            ),
            Series::new(
                "void_ratio_vs_shear",
                "shear strain gamma (1)",
                "void ratio (1)",
                void_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "final volumetric strain (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "integral of the ODE d eps_v / d gamma = tan psi equals gamma tan psi",
                ),
                last.volumetric_strain.value(),
                gamma_total * psi.tan(),
                1e-12,
            ),
            Check::relative(
                "final layer height from V = V_s(1+e) (m)",
                TERMS,
                (
                    Evidence::Invariant,
                    "constant-area simple shear: h/h0 = (1+e)/(1+e0)",
                ),
                last.height.value(),
                expected_height,
                1e-12,
            ),
            Check::relative(
                "Bolton peak minus critical angle per psi (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Bolton (1986) plane-strain correlation phi_p - phi_cv = 0.8 psi",
                ),
                (peak.value() - phi_cv) / psi,
                0.8,
                1e-12,
            ),
        ],
        warnings: vec!["密な状態の T1 関係のみ; ゆるい状態の収縮と DEM は扱わない".to_string()],
        ..LabOutput::default()
    })
}

fn brazil_nut_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-04-059"];
    let amp_scale = p.si_value("continuum.granular_flow.brazil_nut_amplitude_scale")?;
    let freq = p.si_value("continuum.granular_flow.brazil_nut_frequency")?;
    let amplitude = 0.002_f64 * amp_scale;
    let g = 9.80665_f64;
    let rs = 1.5e-3_f64;
    let rl = 4.5e-3_f64;
    let rho = 1000.0_f64;
    let dt = 1.0e-4_f64;
    let steps_per_cycle = (1.0 / (freq * dt)).round().max(1.0) as usize;
    let params = brazil_nut::BrazilNutParams {
        amplitude: Length::new(amplitude),
        frequency: echo_core::units::Frequency::new(freq),
        gravity: Acceleration::new(g),
        small_radius: Length::new(rs),
        large_radius: Length::new(rl),
        container_width: Length::new(0.018),
        container_height: Length::new(0.032),
        density: Density::new(rho),
        friction: Dimensionless::new(0.3),
        dt: Time::new(dt),
        cycles: 20,
        steps_per_cycle,
        settle_steps: 1200,
        seed: 40,
    };
    let result = brazil_nut::simulate_brazil_nut(&params).map_err(echo_lab::lab_err)?;
    let history: Vec<(f64, f64)> = result
        .history
        .iter()
        .map(|(t, h)| (t.value(), h.value() * 1000.0))
        .collect();
    let side = 128usize;
    let mut field = vec![0.0_f64; side * side];
    let w = result.container[0].value();
    let h = result.container[1].value();
    let paint = |field: &mut [f64], large: bool, mark: f64| {
        for (pos, radius, is_large) in &result.disks {
            if *is_large != large {
                continue;
            }
            let cx = pos[0].value();
            let cy = pos[1].value();
            let r = radius.value();
            let col_lo = (((cx - r) / w * side as f64).floor() as isize).max(0) as usize;
            let col_hi = (((cx + r) / w * side as f64).ceil() as isize).min(side as isize) as usize;
            let row_lo = (((h - (cy + r)) / h * side as f64).floor() as isize).max(0) as usize;
            let row_hi =
                (((h - (cy - r)) / h * side as f64).ceil() as isize).min(side as isize) as usize;
            for row in row_lo..row_hi.min(side) {
                let py = h * (side - row) as f64 / side as f64;
                for col in col_lo..col_hi.min(side) {
                    let px = w * (col as f64 + 0.5) / side as f64;
                    let dx = px - cx;
                    let dy = py - cy;
                    if dx * dx + dy * dy <= r * r {
                        field[row * side + col] = mark;
                    }
                }
            }
        }
    };
    paint(&mut field, false, 0.5);
    paint(&mut field, true, 1.0);
    let image = LabImage::false_color(
        "brazil_nut_final",
        "粒子分類（0=空隙, 0.5=小粒子, 1=大粒子）の最終フレーム",
        side,
        side,
        &field,
        (0.0, 1.0),
    )?;
    // Gamma from a Richardson-extrapolated central difference of z(t).
    let omega = core::f64::consts::TAU * freq;
    let t0 = core::f64::consts::FRAC_PI_2 / omega;
    let z = |t: f64| amplitude * (omega * t).sin();
    let big_h = (core::f64::consts::TAU / omega) / 1000.0;
    let acc = |hstep: f64| (z(t0 + hstep) - 2.0 * z(t0) + z(t0 - hstep)) / (hstep * hstep);
    let a_h = acc(big_h);
    let a_h2 = acc(0.5 * big_h);
    let a_extrap = (4.0 * a_h2 - a_h) / 3.0;
    let gamma_expected = a_extrap.abs() / g;
    let mass_expected = rho
        * core::f64::consts::PI
        * (result.small_count as f64 * rs * rs + result.large_count as f64 * rl * rl);
    let rise = result.final_large_height.value() - result.initial_large_height.value();
    let rose = if rise > 0.0 { 1.0 } else { 0.0 };
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "intruder_height",
            "time (s)",
            "intruder centre height (mm)",
            history,
        )],
        checks: vec![
            Check::relative(
                "shaking strength Gamma (1)",
                TERMS,
                (
                    Evidence::Convergence,
                    "Richardson-extrapolated central second difference of z=A sin(omega t), divided by g",
                ),
                result.gamma.value(),
                gamma_expected,
                1e-10,
            ),
            Check::relative(
                "total particle mass (kg)",
                TERMS,
                (
                    Evidence::Invariant,
                    "sum of disk masses rho pi r^2 for the initial particle counts",
                ),
                result.total_mass.value(),
                mass_expected,
                1e-12,
            ),
            Check::absolute(
                "large intruder rises above its initial height (flag)",
                TERMS,
                (
                    Evidence::Analytic,
                    "card PH-04-059 T1 qualitative direction: large intruder rises under vibration (unverified literature)",
                ),
                rose,
                1.0,
                0.0,
            ),
        ],
        warnings: vec![
            "2D 非回転円盤の小規模 DEM（T2 の簡略化）; 上昇速度の定量式はカードで未確定（未照合）"
                .to_string(),
            "振動の振幅・振動数はシーン入力（未照合）".to_string(),
        ],
        ..LabOutput::default()
    })
}

fn caking_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-04-061"];
    let gamma_raw = p.si_value("continuum.granular_flow.caking_surface_tension")?;
    let gamma_scale = p.si_value("continuum.granular_flow.caking_surface_tension_scale")?;
    let theta = p.si_value("continuum.granular_flow.caking_contact_angle")?;
    let r = p.si_value("continuum.granular_flow.caking_particle_radius")?;
    let gamma = gamma_raw * gamma_scale;
    let work = gf::SurfaceEnergy::new(gamma);
    let radius = Length::new(r);
    let angle = Dimensionless::new(theta);
    let force_plane =
        caking::capillary_force_sphere_plane(radius, work, angle).map_err(echo_lab::lab_err)?;
    let force_sphere =
        caking::capillary_force_spheres(radius, radius, work, angle).map_err(echo_lab::lab_err)?;
    let gamma_sl = 0.02_f64;
    let gamma_sv = gamma_sl + gamma * theta.cos();
    let theta_young = caking::contact_angle_young(
        gf::SurfaceEnergy::new(gamma_sv),
        gf::SurfaceEnergy::new(gamma_sl),
        gf::SurfaceEnergy::new(gamma),
    )
    .map_err(echo_lab::lab_err)?;
    let force_from_young = caking::capillary_force_sphere_plane(radius, work, theta_young)
        .map_err(echo_lab::lab_err)?;
    let expected_young = 4.0 * core::f64::consts::PI * r * (gamma_sv - gamma_sl);
    let mut curve = Vec::with_capacity(91);
    for i in 0..=90 {
        let th = core::f64::consts::FRAC_PI_2 * i as f64 / 90.0;
        let f = caking::capillary_force_sphere_plane(radius, work, Dimensionless::new(th))
            .map_err(echo_lab::lab_err)?;
        curve.push((th, f.value() * 1e6));
    }
    let side_w = 192usize;
    let side_h = 128usize;
    let mut field = vec![0.0_f64; side_w * side_h];
    let mut max_force = 0.0_f64;
    for row in 0..side_h {
        let rr = r * 0.2 * 10.0_f64.powf(row as f64 / (side_h - 1) as f64);
        for col in 0..side_w {
            let th = core::f64::consts::FRAC_PI_2 * col as f64 / (side_w - 1) as f64;
            let f =
                caking::capillary_force_sphere_plane(Length::new(rr), work, Dimensionless::new(th))
                    .map_err(echo_lab::lab_err)?;
            field[row * side_w + col] = f.value();
            max_force = max_force.max(f.value());
        }
    }
    let image = LabImage::false_color(
        "capillary_force_map",
        format!(
            "毛管力 (N)、0..{:.4e} N、横軸 接触角 0..90 deg・縦軸 R 0.2R..2R",
            max_force
        ),
        side_w,
        side_h,
        &field,
        (0.0, max_force.max(1e-30)),
    )?;
    let mut radius_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let frac = i as f64 / 60.0;
        let rr = r * 0.2 * 10.0_f64.powf(frac);
        let f = caking::capillary_force_sphere_plane(Length::new(rr), work, angle)
            .map_err(echo_lab::lab_err)?;
        radius_curve.push((rr * 1e6, f.value() * 1e6));
    }
    let volumes = [
        Volume::new(1.0e-12),
        Volume::new(2.0e-12),
        Volume::new(3.0e-12),
    ];
    let before: f64 = volumes.iter().map(|v| v.value()).sum();
    let merged = caking::merge_bridges(&volumes).map_err(echo_lab::lab_err)?;
    let far_radius = Length::new(r * 1.0e9);
    let force_far = caking::capillary_force_spheres(radius, far_radius, work, angle)
        .map_err(echo_lab::lab_err)?;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "capillary_force_angle",
                "contact angle (rad)",
                "capillary force (µN)",
                curve,
            ),
            Series::new(
                "capillary_force_radius",
                "particle radius (µm)",
                "capillary force (µN)",
                radius_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "capillary force via Young equation (N)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Young-Dupré: gamma_lv cos theta = gamma_sv - gamma_sl, so F = 4 pi R (gamma_sv - gamma_sl)",
                ),
                force_from_young.value(),
                expected_young,
                1e-9,
            ),
            Check::relative(
                "equal-sphere / sphere-plane force ratio",
                TERMS,
                (
                    Evidence::Analytic,
                    "effective radius R_eff = R/2 for two equal spheres, so F_sphere/F_plane = 1/2",
                ),
                force_sphere.value() / force_plane.value(),
                0.5,
                1e-12,
            ),
            Check::relative(
                "sphere-plane limit R2 -> infinity (N)",
                TERMS,
                (
                    Evidence::Analytic,
                    "R_eff = R1 R2/(R1+R2) tends to R1 as R2 -> infinity",
                ),
                force_far.value(),
                force_plane.value(),
                1e-8,
            ),
            Check::relative(
                "liquid bridge volume after coalescence (m^3)",
                TERMS,
                (
                    Evidence::Invariant,
                    "liquid volume is conserved when pendular bridges coalesce",
                ),
                merged.value(),
                before,
                1e-12,
            ),
        ],
        warnings: vec![
            "液架橋のペンデュラ T1 近似のみ; フニキュラ状態と固体架橋は扱わない".to_string(),
            "接触角と表面張力の既定値は未照合".to_string(),
        ],
        ..LabOutput::default()
    })
}
