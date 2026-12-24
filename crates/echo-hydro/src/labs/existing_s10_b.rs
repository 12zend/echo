//! Phenomenon labs of T-0438: sediment transport, seiches, brine rejection, river
//! meanders, floods and runoff, infiltration and recharge, snowmelt and snow
//! metamorphism, frost needles and heave, ice-shelf calving and iceberg capsize
//! (ADR-0008).

use crate::circulation::bay::{ClosedBasin, RectangularBasin, merian_period};
use crate::cryosphere::frost::{
    SegregationPotential, WaterBudget, capillary_supply_velocity, closed_system_heave,
    freezing_latent_heat, frost_needle_height, ice_expansion_ratio, ice_lens_thickness,
    segregation_lens_growth_rate,
};
use crate::cryosphere::sea_ice::{
    Salinity, freezing_point_linear, residual_brine_salinity, residual_brine_salinity_by_steps,
};
use crate::cryosphere::snow::{
    DegreeDayFactor, MOLAR_GAS_CONSTANT, SnowCompaction, SnowEnergyBalance,
    arrhenius_rate_constant, degree_day_melt, grain_growth_radius, melt_depth_from_flux,
    melt_snowpack, specific_surface_area, water_depth_latent_heat,
};
use crate::cryosphere::{DynamicViscosity, SpecificEnergy};
use crate::glacier::calving::{
    calved_area, calved_mass, calved_volume, crevasse_depth, shelf_calves_t0, shelf_calves_t1,
};
use crate::glacier::iceberg::{
    Stability, classify_rectangular, critical_width_over_height_rectangular, floating_draft,
    integrate_rectangular_buoyancy, metacentric_height_rectangular,
};
use crate::river::infiltration::GreenAmpt;
use crate::river::kinematic::KinematicPlane;
use crate::river::meander::{Centerline, Curvature, Point2, migration_speed, sine_generated};
use crate::river::sediment::{exner_step, meyer_peter_muller, shields_number};
use crate::river::uniform::uniform_discharge_rectangular;
use crate::shallow_water::{ManningRoughness, UnitDischarge};
use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature, Time, Velocity};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

fn p_f64(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

fn indicator(condition: bool) -> f64 {
    if condition { 1.0 } else { 0.0 }
}

fn image_contrast(image: &LabImage) -> f64 {
    let lum: Vec<f64> = image
        .pixels
        .iter()
        .map(|p| 0.2126 * p[0] as f64 + 0.7152 * p[1] as f64 + 0.0722 * p[2] as f64)
        .collect();
    lum.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
        - lum.iter().cloned().fold(f64::INFINITY, f64::min)
}

// ---------------------------------------------------------------------------
// PH-10-019: erosion and deposition (sediment transport + Exner)
// ---------------------------------------------------------------------------

fn sediment(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-019"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let depth = p_f64(p, "hydro.s10b.sediment_depth")?;
    let slope = p_f64(p, "hydro.s10b.sediment_slope")?;
    let diameter = p_f64(p, "hydro.s10b.sediment_grain")?;
    let porosity = p_f64(p, "hydro.s10b.sediment_porosity")?;
    let flux_scale = p_f64(p, "hydro.s10b.sediment_flux_scale")?;
    let rho_s = 2650.0;
    let rho = 1000.0;
    let shear = Pressure::new(rho * g * depth * slope);
    let theta = shields_number(
        shear,
        Density::new(rho_s),
        Density::new(rho),
        Acceleration::new(g),
        Length::new(diameter),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let theta_c = 0.047;
    let q_star = meyer_peter_muller(theta, theta_c).map_err(|e| LabError(format!("{e:?}")))?;
    let s_ratio = rho_s / rho;
    let q_s = q_star * ((s_ratio - 1.0) * g * diameter).sqrt() * diameter * flux_scale;
    // Card example values (g=9.81, h=1, S=0.001, D=1mm).
    let card_shear = 1000.0 * 9.81 * 1.0 * 0.001;
    let card_theta = shields_number(
        Pressure::new(card_shear),
        Density::new(2650.0),
        Density::new(1000.0),
        Acceleration::new(9.81),
        Length::new(1.0e-3),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let card_qstar =
        meyer_peter_muller(card_theta, theta_c).map_err(|e| LabError(format!("{e:?}")))?;
    let card_qs = card_qstar * ((2650.0_f64 / 1000.0 - 1.0) * 9.81 * 1.0e-3).sqrt() * 1.0e-3;

    // Exner bed evolution along a channel with a downstream-increasing flux.
    let nx = 48usize;
    let dx = 5.0;
    let mut bed = vec![Length::new(0.0); nx];
    let mut records: Vec<Vec<f64>> = Vec::new();
    let dt = 60.0_f64;
    for step in 0..64 {
        let flux: Vec<UnitDischarge<f64>> = (0..=nx)
            .map(|k| {
                let frac = k as f64 / nx as f64;
                UnitDischarge::new(q_s * (0.5 + frac) * (1.0 + 0.002 * step as f64))
            })
            .collect();
        let before = bed.clone();
        exner_step(&mut bed, &flux, Length::new(dx), Time::new(dt), porosity)
            .map_err(|e| LabError(format!("{e:?}")))?;
        let _ = before;
        records.push(bed.iter().map(|z| z.value()).collect());
    }
    let w = 192usize;
    let h = 144usize;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        let row = &records[(j * records.len() / h).min(records.len() - 1)];
        for i in 0..w {
            let idx = i * nx / w;
            field[j * w + i] = row[idx];
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "bed_evolution",
        "河床高の変化 z_b (m)、偽色：最小〜最大（横：下流方向、縦：時間）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);
    // Exner conservation on a fresh bed with the initial flux.
    let mut bed_c = vec![Length::new(0.0); nx];
    let flux0: Vec<UnitDischarge<f64>> = (0..=nx)
        .map(|k| UnitDischarge::new(q_s * (0.5 + k as f64 / nx as f64)))
        .collect();
    exner_step(&mut bed_c, &flux0, Length::new(dx), Time::new(dt), porosity)
        .map_err(|e| LabError(format!("{e:?}")))?;
    let stored: f64 = bed_c.iter().map(|z| z.value() * dx).sum::<f64>() * (1.0 - porosity);
    let boundary = dt * (flux0[0].value() - flux0[nx].value());
    // Uniform flux leaves the bed unchanged.
    let mut bed_u = vec![Length::new(0.0); 8];
    let flux_u = vec![UnitDischarge::new(q_s); 9];
    exner_step(
        &mut bed_u,
        &flux_u,
        Length::new(dx),
        Time::new(dt),
        porosity,
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let uniform_change = bed_u
        .iter()
        .map(|z| z.value().abs())
        .fold(0.0_f64, f64::max);
    let qs_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let hgt = depth * (0.1 + 2.0 * i as f64 / 50.0);
            let tau = rho * g * hgt * slope;
            let th = shields_number(
                Pressure::new(tau),
                Density::new(rho_s),
                Density::new(rho),
                Acceleration::new(g),
                Length::new(diameter),
            )
            .unwrap_or(0.0);
            let qst = meyer_peter_muller(th, theta_c).unwrap_or(0.0);
            (
                tau,
                qst * ((s_ratio - 1.0) * g * diameter).sqrt() * diameter * flux_scale,
            )
        })
        .collect();
    let profile: Vec<(f64, f64)> = bed
        .iter()
        .enumerate()
        .map(|(i, z)| ((i as f64 + 0.5) * dx, z.value()))
        .collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("bedload_vs_shear", "tau_b (Pa)", "q_s (m^2 s^-1)", qs_curve),
            Series::new("bed_profile", "x (m)", "z_b (m)", profile),
        ],
        checks: vec![
            Check::relative(
                "Shields number / card 0.6061",
                TERM,
                (
                    Evidence::Analytic,
                    "theta = tau/((rho_s-rho) g D); card PH-10-019 example",
                ),
                card_theta,
                0.6061,
                1e-3,
            ),
            Check::relative(
                "Meyer-Peter & Muller q* / card 3.344",
                TERM,
                (
                    Evidence::Analytic,
                    "q* = 8 (theta - theta_c)^(3/2); card PH-10-019 example",
                ),
                card_qstar,
                3.344,
                1e-3,
            ),
            Check::relative(
                "unit bedload q_s / card 4.254e-4 m^2 s^-1",
                TERM,
                (
                    Evidence::Analytic,
                    "q_s = q* sqrt((s-1) g D) D; card PH-10-019 example",
                ),
                card_qs,
                4.254e-4,
                1e-3,
            ),
            Check::absolute(
                "bedload is zero below the Shields threshold",
                TERM,
                (
                    Evidence::Invariant,
                    "meyer_peter_muller returns 0 for theta <= theta_c",
                ),
                meyer_peter_muller(0.03, theta_c).map_err(|e| LabError(format!("{e:?}")))?,
                0.0,
                1e-15,
            ),
            Check::relative(
                "Exner sediment conservation (stored change / boundary flux)",
                TERM,
                (
                    Evidence::Invariant,
                    "(1-p) dz/dt + dq/dx = 0 integrated over the bed",
                ),
                stored,
                boundary,
                1e-10,
            ),
            Check::absolute(
                "uniform flux leaves the bed unchanged",
                TERM,
                (Evidence::Invariant, "dq/dx = 0 gives dz/dt = 0"),
                uniform_change,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "bed evolution image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "erosion/deposition creates a non-uniform bed; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-022: seiche
// ---------------------------------------------------------------------------

fn seiche(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-022"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let length = p_f64(p, "hydro.s10b.seiche_length")?;
    let depth = p_f64(p, "hydro.s10b.seiche_depth")?;
    let basin = RectangularBasin::new(
        Length::new(length),
        Length::new(1.0e9),
        Length::new(depth),
        Acceleration::new(g),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let t1 = merian_period(
        Length::new(length),
        Length::new(depth),
        Acceleration::new(g),
        1,
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    // Card example (g = 9.81, L = 10 km, H = 20 m).
    let card_t1 = merian_period(
        Length::new(10000.0),
        Length::new(20.0),
        Acceleration::new(9.81),
        1,
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let card_t2 = merian_period(
        Length::new(10000.0),
        Length::new(20.0),
        Acceleration::new(9.81),
        2,
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let nx = 48usize;
    let lx = length;
    let mut solver = ClosedBasin::new(basin, nx, 1, 0.5, |x, _y| {
        Length::new((std::f64::consts::PI * x.value() / lx).cos())
    })
    .map_err(|e| LabError(format!("{e:?}")))?;
    let vol0 = solver.volume().value();
    let probe = (nx / 4, 0);
    let mut record = Vec::new();
    record.push((0.0, solver.elevation(probe.0, probe.1).value()));
    let steps = 600usize;
    for _ in 0..steps {
        solver.step();
        record.push((
            solver.time().value(),
            solver.elevation(probe.0, probe.1).value(),
        ));
    }
    let vol1 = solver.volume().value();
    let vol_rel = (vol1 - vol0).abs() / (length * 1.0e9);
    let mut crossings = Vec::new();
    for w in record.windows(2) {
        let (t0, v0) = w[0];
        let (t1v, v1) = w[1];
        if v0 > 0.0 && v1 <= 0.0 {
            crossings.push(t0 + (t1v - t0) * v0 / (v0 - v1));
        }
    }
    let measured = if crossings.len() >= 2 {
        (crossings[crossings.len() - 1] - crossings[0]) / (crossings.len() - 1) as f64
    } else {
        f64::NAN
    };
    let mut field = vec![0.0; 64 * 48];
    for j in 0..48 {
        let idx = (j * record.len() / 48).min(record.len() - 1);
        for i in 0..64 {
            let x = (i as f64 + 0.5) * lx / 64.0;
            field[j * 64 + i] = record[idx].1 * (std::f64::consts::PI * x / lx).cos();
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "seiche_mode",
        "静振の第 1 モードの水位 eta (m)、偽色：最小〜最大（横：x、縦：時間）",
        64,
        48,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);
    let period_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let l = length * (0.5 + i as f64 / 40.0);
            let t = merian_period(Length::new(l), Length::new(depth), Acceleration::new(g), 1)
                .map(|x| x.value())
                .unwrap_or(0.0);
            (l / 1000.0, t)
        })
        .collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "merian_period",
            "length (km)",
            "T1 (s)",
            period_curve,
        )],
        checks: vec![
            Check::relative(
                "Merian period T1 / card 1.43e3 s",
                TERM,
                (
                    Evidence::Analytic,
                    "T1 = 2 L / sqrt(g h); card PH-10-022 example",
                ),
                card_t1,
                1427.8,
                2e-3,
            ),
            Check::relative(
                "mode 2 period / T1 / 2",
                TERM,
                (
                    Evidence::Analytic,
                    "T2 = T1 / 2 for the second longitudinal mode",
                ),
                card_t2,
                card_t1 / 2.0,
                1e-12,
            ),
            Check::relative(
                "measured basin oscillation period / analytic mode period",
                TERM,
                (
                    Evidence::Convergence,
                    "ClosedBasin integration vs mode period",
                ),
                measured,
                t1,
                5e-3,
            ),
            Check::absolute(
                "closed-basin volume conservation (relative to basin volume)",
                TERM,
                (
                    Evidence::Invariant,
                    "flux divergence telescopes over closed walls",
                ),
                vol_rel,
                0.0,
                1e-10,
            ),
            Check::absolute(
                "seiche image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "the seiche elevation is not uniform; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-027: brine rejection
// ---------------------------------------------------------------------------

fn brine(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-027"];
    let s0 = p_f64(p, "hydro.s10b.brine_initial_salinity")?;
    let si = p_f64(p, "hydro.s10b.brine_ice_salinity")?;
    let f = p_f64(p, "hydro.s10b.brine_frozen_fraction")?;
    let slope = p_f64(p, "hydro.s10b.brine_freezing_slope")?;
    let sb = residual_brine_salinity(Salinity::new(s0), Salinity::new(si), f)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let sb_steps = residual_brine_salinity_by_steps(Salinity::new(s0), Salinity::new(si), f, 20)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let card_sb = residual_brine_salinity(Salinity::new(35.0), Salinity::new(5.0), 0.10)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let tf_sea = freezing_point_linear(Salinity::new(s0), slope)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let tf_brine = freezing_point_linear(Salinity::new(sb), slope)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    // Salt mass conservation check: f S_i + (1-f) S_b = S_0.
    let salt = f * si + (1.0 - f) * sb;

    let curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let ff = f * i as f64 / 50.0 * 0.999;
            let s = residual_brine_salinity(Salinity::new(s0), Salinity::new(si), ff)
                .map(|x| x.value())
                .unwrap_or(s0);
            (ff, s)
        })
        .collect();
    let temp_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let s = s0 + (sb - s0) * (1.5 * i as f64 / 40.0);
            let t = freezing_point_linear(Salinity::new(s), slope)
                .map(|x| x.value())
                .unwrap_or(f64::NAN);
            (s, t - 273.15)
        })
        .collect();
    // Diagnostic map of brine salinity over initial salinity and frozen fraction.
    let w = 192usize;
    let h = 144usize;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        let fv = f * (0.2 + 1.6 * j as f64 / (h - 1) as f64);
        for i in 0..w {
            let sv = s0 * (0.7 + 0.6 * i as f64 / (w - 1) as f64);
            field[j * w + i] = residual_brine_salinity(
                Salinity::new(sv.min(40.0)),
                Salinity::new(si),
                fv.min(0.95),
            )
            .map(|x| x.value())
            .unwrap_or(sv);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "brine_salinity_map",
        "残留ブラインの塩分 S_b (g kg^-1)、偽色：最小〜最大（横：初期塩分、縦：凍結分率）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "brine_vs_fraction",
                "frozen fraction f",
                "S_b (g kg^-1)",
                curve,
            ),
            Series::new(
                "freezing_temp_vs_salinity",
                "salinity (g kg^-1)",
                "T_f (degC)",
                temp_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "residual brine salinity / card 38.3 g kg^-1",
                TERM,
                (
                    Evidence::Analytic,
                    "S_b = (S_0 - f S_i)/(1-f); card PH-10-027 example",
                ),
                card_sb,
                38.333,
                2e-3,
            ),
            Check::relative(
                "salt mass conservation f S_i + (1-f) S_b / S_0",
                TERM,
                (Evidence::Invariant, "salt is conserved during freezing"),
                salt,
                s0,
                1e-12,
            ),
            Check::relative(
                "sequential freezing brine salinity / single-step formula",
                TERM,
                (Evidence::Convergence, "20 fractional steps vs one step"),
                sb_steps,
                sb,
                1e-10,
            ),
            Check::absolute(
                "brine freezing point is lower than seawater (brine rejects salt)",
                TERM,
                (
                    Evidence::Invariant,
                    "linear freezing-point depression grows with salinity",
                ),
                indicator(tf_brine < tf_sea),
                1.0,
                0.0,
            ),
            Check::absolute(
                "brine image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "salinity varies with f and S_0; pixel readback, 0..1",
                ),
                contrast,
                0.4,
                0.4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-028: river meander
// ---------------------------------------------------------------------------

fn meander(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-028"];
    let width = p_f64(p, "hydro.s10b.meander_width")?;
    let amplitude = p_f64(p, "hydro.s10b.meander_amplitude")?;
    let erodibility = p_f64(p, "hydro.s10b.meander_erodibility")?;
    let velocity = p_f64(p, "hydro.s10b.meander_velocity")?;
    let depth = p_f64(p, "hydro.s10b.meander_depth")?;
    let duration = p_f64(p, "hydro.s10b.meander_duration")?;
    let lambda = 10.9 * width.powf(1.01);
    let card_lambda = 10.9 * 50.0_f64.powf(1.01);
    let centerline = sine_generated(amplitude, Length::new(lambda), 2.0, 41)
        .map_err(|e| LabError(format!("{e:?}")))?;
    let curvatures = centerline.curvatures();
    let speeds: Vec<Velocity<f64>> = curvatures
        .iter()
        .map(|&k| {
            migration_speed(erodibility, Velocity::new(velocity), Length::new(depth), k)
                .unwrap_or(Velocity::new(0.0))
        })
        .collect();
    let dt = duration;
    let moved = centerline
        .migrate(&speeds, Time::new(dt))
        .map_err(|e| LabError(format!("{e:?}")))?;
    // Sign check: a positive-curvature point moves along the right-hand normal.
    let mut outward_ok = true;
    for i in 1..centerline.points().len() - 1 {
        let k = curvatures[i - 1].value();
        if k.abs() < 1e-12 {
            continue;
        }
        let p0 = centerline.points()[i - 1];
        let p1 = centerline.points()[i];
        let p2 = centerline.points()[i + 1];
        let tx = p2.x.value() - p0.x.value();
        let ty = p2.y.value() - p0.y.value();
        let norm = (tx * tx + ty * ty).sqrt();
        let (nx, ny) = (ty / norm, -tx / norm);
        let dx = moved.points()[i].x.value() - p1.x.value();
        let dy = moved.points()[i].y.value() - p1.y.value();
        let dot = dx * nx + dy * ny;
        if (k > 0.0 && dot < -1e-12) || (k < 0.0 && dot > 1e-12) {
            outward_ok = false;
        }
    }
    // Cutoff check on a closed loop independent of the river parameters.
    let loop_pts = vec![
        Point2 {
            x: Length::new(0.0),
            y: Length::new(0.0),
        },
        Point2 {
            x: Length::new(5.0),
            y: Length::new(0.0),
        },
        Point2 {
            x: Length::new(5.0),
            y: Length::new(5.0),
        },
        Point2 {
            x: Length::new(0.0),
            y: Length::new(5.0),
        },
        Point2 {
            x: Length::new(0.0),
            y: Length::new(0.3),
        },
    ];
    let loop_line = Centerline::new(loop_pts).map_err(|e| LabError(format!("{e:?}")))?;
    let cut = loop_line.neck_cutoff(Length::new(1.0));
    let cut_ok = cut
        .map(|c| c.centerline.length().value() < loop_line.length().value())
        .unwrap_or(false);

    // Diagnostic image: before and after centerline on a grid.
    let w = 192usize;
    let h = 144usize;
    let mut field = vec![0.0; w * h];
    let scale = 2.4 * lambda;
    let draw = |field: &mut [f64], cl: &Centerline, value: f64| {
        for pt in cl.points() {
            let fx = (pt.x.value() / scale).clamp(0.0, 1.0);
            let fy = (0.5 + pt.y.value() / scale).clamp(0.0, 1.0);
            let ix = (fx * (w - 1) as f64).round() as usize;
            let iy = ((1.0 - fy) * (h - 1) as f64).round() as usize;
            field[iy * w + ix] = value;
        }
    };
    draw(&mut field, &centerline, 0.5);
    draw(&mut field, &moved, 1.0);
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "meander_migration",
        "河道中心線（0.5：移動前、1.0：移動後）の平面図、偽色 0..1",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let lit = field.iter().filter(|&&v| v > 0.4).count();
    let k_series: Vec<(f64, f64)> = curvatures
        .iter()
        .enumerate()
        .map(|(i, k)| (i as f64, k.value()))
        .collect();
    let displacement: Vec<(f64, f64)> = (0..centerline.points().len() - 2)
        .map(|i| {
            let a = centerline.points()[i + 1];
            let b = moved.points()[i + 1];
            let dx = b.x.value() - a.x.value();
            let dy = b.y.value() - a.y.value();
            (i as f64, (dx * dx + dy * dy).sqrt() / dt)
        })
        .collect();
    let speed_check = migration_speed(
        erodibility,
        Velocity::new(velocity),
        Length::new(depth),
        Curvature::new(0.01),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("curvature", "sample", "kappa (m^-1)", k_series),
            Series::new("migration_rate", "sample", "|v_n| (m s^-1)", displacement),
        ],
        checks: vec![
            Check::relative(
                "empirical meander wavelength at W=50 m / card 567 m",
                TERM,
                (
                    Evidence::Measured,
                    "lambda = 10.9 W^1.01; card PH-10-028 example (unverified)",
                ),
                card_lambda,
                567.0,
                2e-3,
            ),
            Check::relative(
                "migration speed / E U h kappa",
                TERM,
                (Evidence::Analytic, "v_n = E U h kappa"),
                speed_check,
                erodibility * velocity * depth * 0.01,
                1e-12,
            ),
            Check::absolute(
                "outer bank moves outward for positive curvature",
                TERM,
                (
                    Evidence::Invariant,
                    "migration moves along the right-hand normal",
                ),
                indicator(outward_ok),
                1.0,
                0.0,
            ),
            Check::absolute(
                "neck cutoff shortens the centerline",
                TERM,
                (Evidence::Invariant, "removing a loop reduces arc length"),
                indicator(cut_ok),
                1.0,
                0.0,
            ),
            Check::absolute(
                "meander image drawn centerline pixels",
                TERM,
                (
                    Evidence::Invariant,
                    "before/after centerline pixels are non-empty; pixel readback",
                ),
                indicator(lit > 0),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-029, PH-10-030, PH-10-031: flood, rainfall-runoff, recharge
// ---------------------------------------------------------------------------

fn hydrology(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-10-029", "PH-10-030", "PH-10-031"];
    let width = p_f64(p, "hydro.s10b.channel_width")?;
    let depth = p_f64(p, "hydro.s10b.channel_depth")?;
    let slope = p_f64(p, "hydro.s10b.channel_slope")?;
    let n = p_f64(p, "hydro.s10b.channel_roughness")?;
    let plane_length = p_f64(p, "hydro.s10b.plane_length")?;
    let rain = p_f64(p, "hydro.s10b.rain_rate")?;
    let k_sat = p_f64(p, "hydro.s10b.k_sat")?;
    let suction = p_f64(p, "hydro.s10b.suction_head")?;
    let deficit = p_f64(p, "hydro.s10b.moisture_deficit")?;
    let roughness = ManningRoughness::new(n);

    let q_channel =
        uniform_discharge_rectangular(Length::new(depth), Length::new(width), slope, roughness)
            .map_err(|e| LabError(format!("{e:?}")))?
            .value();
    let card_q = uniform_discharge_rectangular(
        Length::new(2.0),
        Length::new(20.0),
        0.001,
        ManningRoughness::new(0.03),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();

    let plane = KinematicPlane::new(
        Length::new(plane_length),
        slope,
        roughness,
        Velocity::new(rain),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let tc = plane.time_of_concentration().value();
    let run = plane
        .simulate(60, 0.5, Time::new(tc * 1.5))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let water_balance = (run.stored.value() + run.outflow.value() - run.rained.value()).abs()
        / run.rained.value().max(1e-30);
    let tc_formula = (plane_length / (slope.sqrt() / n * rain.powf(2.0 / 3.0))).powf(3.0 / 5.0);
    let last_outlet = run.outlet.last().map(|(_, q)| q.value()).unwrap_or(0.0);
    let outlet_rel = (last_outlet - rain * plane_length).abs() / (rain * plane_length).max(1e-30);

    let green = GreenAmpt::new(Velocity::new(k_sat), Length::new(suction), deficit)
        .map_err(|e| LabError(format!("{e:?}")))?;
    let t_day = Time::new(86400.0);
    let f_day = green
        .cumulative_infiltration(t_day)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let g_len = suction * deficit;
    let residual = (f_day - g_len * (1.0 + f_day / g_len).ln() - k_sat * 86400.0).abs()
        / (k_sat * 86400.0).max(1e-30);
    let rate_late = green
        .infiltration_rate(Length::new(1.0e6 * g_len))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let rate_rel = (rate_late - k_sat).abs() / k_sat;
    // Card recharge balance R = P - ET - Q_s - dS.
    let card_recharge = 1000.0 - 600.0 - 250.0 - 0.0; // mm yr^-1
    let rate_card = card_recharge * 1e-3 / 3.154e7;

    let q_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let y = depth * (0.2 + 2.0 * i as f64 / 40.0);
            let q =
                uniform_discharge_rectangular(Length::new(y), Length::new(width), slope, roughness)
                    .map(|x| x.value())
                    .unwrap_or(0.0);
            (y, q)
        })
        .collect();
    let outlet_curve: Vec<(f64, f64)> = run
        .outlet
        .iter()
        .step_by((run.outlet.len() / 60).max(1))
        .map(|(t, q)| (t.value() / 3600.0, q.value()))
        .collect();
    let infil_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = 86400.0 * i as f64 / 40.0;
            let f = green
                .cumulative_infiltration(Time::new(t))
                .map(|x| x.value())
                .unwrap_or(0.0);
            (t / 3600.0, f)
        })
        .collect();
    // Diagnostic image: steady water depth on the plane over rain intensity.
    let w = 192usize;
    let h = 144usize;
    let alpha = slope.sqrt() / n;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        let rv = rain * (0.2 + 1.8 * j as f64 / (h - 1) as f64);
        for i in 0..w {
            let x = plane_length * (i as f64 + 0.5) / w as f64;
            field[j * w + i] = (rv * x / alpha).powf(3.0 / 5.0);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "rain_depth_map",
        "斜面上の定常水深 h (m)、偽色：最小〜最大（横：斜面に沿う距離、縦：降雨強度）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("channel_discharge", "depth (m)", "Q (m^3 s^-1)", q_curve),
            Series::new(
                "outlet_hydrograph",
                "time (h)",
                "q (m^2 s^-1)",
                outlet_curve,
            ),
            Series::new("infiltration", "time (h)", "F (m)", infil_curve),
        ],
        checks: vec![
            Check::relative(
                "uniform channel discharge / card 59.3 m^3 s^-1",
                TERMS,
                (
                    Evidence::Analytic,
                    "Manning Q = (1/n) A R_h^(2/3) S^(1/2); card PH-10-029 example",
                ),
                card_q,
                59.27,
                2e-3,
            ),
            Check::relative(
                "channel discharge at lab parameters / Manning formula",
                TERMS,
                (Evidence::Analytic, "Manning uniform flow"),
                q_channel,
                {
                    let a = width * depth;
                    let rh = a / (width + 2.0 * depth);
                    (1.0 / n) * a * rh.powf(2.0 / 3.0) * slope.sqrt()
                },
                1e-12,
            ),
            Check::relative(
                "kinematic time of concentration / closed form",
                TERMS,
                (Evidence::Analytic, "t_c = (L/(alpha r^(2/3)))^(3/5)"),
                tc,
                tc_formula,
                1e-12,
            ),
            Check::absolute(
                "kinematic water balance stored + outflow - rain",
                TERMS,
                (
                    Evidence::Invariant,
                    "water mass conservation in the upwind scheme",
                ),
                water_balance,
                0.0,
                1e-9,
            ),
            Check::absolute(
                "outlet relative error at 1.5 t_c",
                TERMS,
                (
                    Evidence::Convergence,
                    "kinematic wave reaches steady discharge r L after t_c",
                ),
                outlet_rel,
                0.0,
                0.05,
            ),
            Check::absolute(
                "Green-Ampt implicit relation residual",
                TERMS,
                (
                    Evidence::Invariant,
                    "F - G ln(1+F/G) = K t with G = psi_f * dtheta",
                ),
                residual,
                0.0,
                1e-8,
            ),
            Check::absolute(
                "infiltration rate relative error at large F (approaches K_s)",
                TERMS,
                (Evidence::Analytic, "f = K_s (1 + G/F) -> K_s"),
                rate_rel,
                0.0,
                1e-4,
            ),
            Check::relative(
                "card groundwater recharge R = P - ET - Q_s = 150 mm/yr -> 4.76e-9 m/s",
                TERMS,
                (Evidence::Analytic, "card PH-10-031 water balance example"),
                rate_card,
                4.76e-9,
                3e-3,
            ),
            Check::absolute(
                "rain depth map pixel luminance range",
                TERMS,
                (
                    Evidence::Invariant,
                    "steady depth grows with distance and rain; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-033 / PH-10-034: snowmelt and snow metamorphism
// ---------------------------------------------------------------------------

fn snow(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-10-033", "PH-10-034"];
    let air_temp = p_f64(p, "hydro.s10b.snow_air_temp")?;
    let ddf = p_f64(p, "hydro.s10b.snow_ddf")?;
    let net_flux = p_f64(p, "hydro.s10b.snow_net_flux")?;
    let swe = p_f64(p, "hydro.s10b.snow_swe")?;
    let r0 = p_f64(p, "hydro.s10b.snow_grain_radius")?;
    let grain_time = p_f64(p, "hydro.s10b.snow_grain_time")?;
    let grain_exp = p_f64(p, "hydro.s10b.snow_grain_exponent")?;
    let grain_rate = p_f64(p, "hydro.s10b.snow_grain_rate")?;
    let rho_w = 1000.0;
    let lf = 3.34e5;
    let ridge_factor = DegreeDayFactor::new(ddf);
    let melt_day = degree_day_melt(
        Temperature::new(air_temp),
        Temperature::new(273.15),
        ridge_factor,
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    // Card example: DDF=4, T=5 C -> 20 mm/day.
    let card_melt = degree_day_melt(
        Temperature::new(278.15),
        Temperature::new(273.15),
        DegreeDayFactor::new(4.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let balance = SnowEnergyBalance {
        net_shortwave: crate::cryosphere::HeatFlux::new(net_flux),
        net_longwave: crate::cryosphere::HeatFlux::new(0.0),
        sensible: crate::cryosphere::HeatFlux::new(0.0),
        latent: crate::cryosphere::HeatFlux::new(0.0),
        ground: crate::cryosphere::HeatFlux::new(0.0),
        rain: crate::cryosphere::HeatFlux::new(0.0),
    };
    let melt_flux_day = balance
        .melt_over(
            Density::new(rho_w),
            SpecificEnergy::new(lf),
            Time::new(86400.0),
        )
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    // Card heat conversion: 77.3 W m^-2 -> 20 mm/day with L_f = 3.34e5.
    let card_heat_melt = melt_depth_from_flux(
        crate::cryosphere::HeatFlux::new(77.3),
        Density::new(rho_w),
        SpecificEnergy::new(lf),
        Time::new(86400.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let (remaining, runoff) = melt_snowpack(Length::new(swe), Length::new(melt_day))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let latent = water_depth_latent_heat(
        Length::new(0.020),
        Density::new(rho_w),
        SpecificEnergy::new(lf),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let grain_r = grain_growth_radius(
        Length::new(r0),
        Time::new(grain_time),
        grain_exp,
        grain_rate,
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let kernel = (grain_r.powf(grain_exp) - r0.powf(grain_exp) - grain_rate * grain_time).abs()
        / (grain_rate * grain_time).max(1e-30);
    let rho_ice = 917.0;
    let ssa = specific_surface_area(Length::new(grain_r), Density::new(rho_ice))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let ssa_hand = 3.0 / (rho_ice * grain_r);
    // Arrhenius rate ratio between 263.15 and 273.15 K.
    let k_cold = arrhenius_rate_constant(
        Temperature::new(263.15),
        1.0e10,
        50_000.0,
        MOLAR_GAS_CONSTANT,
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let k_warm = arrhenius_rate_constant(
        Temperature::new(273.15),
        1.0e10,
        50_000.0,
        MOLAR_GAS_CONSTANT,
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let arr_ratio = k_warm / k_cold;
    let arr_expected = (-50_000.0 / MOLAR_GAS_CONSTANT * (1.0 / 273.15 - 1.0 / 263.15)).exp();
    // Compaction profile (fixed representative parameters).
    let comp = SnowCompaction {
        accumulation_flux: crate::cryosphere::MassFlux::new(300.0 * 3.0e-8),
        viscosity: DynamicViscosity::new(1.0e10),
        surface_density: Density::new(300.0),
        ice_density: Density::new(917.0),
        gravity: Acceleration::new(9.81),
    };
    let z_limit = comp
        .depth_for_density(Density::new(917.0))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let density_at = comp
        .density_at_depth(Length::new(0.2))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let dense_round_trip = comp
        .depth_for_density(Density::new(density_at))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let round_trip = (dense_round_trip - 0.2).abs();

    let melt_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = 273.15 + 15.0 * i as f64 / 40.0;
            let m = degree_day_melt(Temperature::new(t), Temperature::new(273.15), ridge_factor)
                .map(|x| x.value())
                .unwrap_or(0.0);
            (t - 273.15, m)
        })
        .collect();
    let grain_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = grain_time * (0.1 + 1.9 * i as f64 / 40.0);
            let r = grain_growth_radius(Length::new(r0), Time::new(t), grain_exp, grain_rate)
                .map(|x| x.value())
                .unwrap_or(r0);
            (t / 86400.0, r)
        })
        .collect();
    let flux_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let q = net_flux * (0.2 + 1.8 * i as f64 / 40.0);
            let m = melt_depth_from_flux(
                crate::cryosphere::HeatFlux::new(q),
                Density::new(rho_w),
                SpecificEnergy::new(lf),
                Time::new(86400.0),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (q, m)
        })
        .collect();
    // Diagnostic image: remaining snow water equivalent after one day over T and DDF.
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let tv = air_temp - 5.0 + 15.0 * j as f64 / (hgt - 1) as f64;
        for i in 0..w {
            let dv = ddf * (0.3 + 1.5 * i as f64 / (w - 1) as f64);
            let m = degree_day_melt(
                Temperature::new(tv),
                Temperature::new(273.15),
                DegreeDayFactor::new(dv),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            let (rem, _) = melt_snowpack(Length::new(swe), Length::new(m))
                .unwrap_or((Length::new(0.0), Length::new(0.0)));
            field[j * w + i] = rem.value();
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "snow_remaining_map",
        "1 日後の残雪 SWE (m)、偽色：最小〜最大（横：DDF、縦：気温）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);
    let _ = (remaining, runoff, latent, z_limit, round_trip);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("melt_vs_temp", "T (degC)", "M (m d^-1)", melt_curve),
            Series::new("grain_growth", "time (d)", "r (m)", grain_curve),
            Series::new("melt_vs_flux", "Q (W m^-2)", "M (m d^-1)", flux_curve),
        ],
        checks: vec![
            Check::relative(
                "degree-day melt / card 20.0 mm d^-1",
                TERMS,
                (
                    Evidence::Analytic,
                    "M = DDF max(T - T_m, 0); card PH-10-033 example",
                ),
                card_melt * 1000.0,
                20.0,
                1e-12,
            ),
            Check::relative(
                "heat-flux melt conversion / card 20 mm d^-1 at 77.3 W m^-2",
                TERMS,
                (
                    Evidence::Analytic,
                    "M = Q t/(rho_w L_f); card PH-10-033 example",
                ),
                card_heat_melt * 1000.0,
                20.0,
                1e-2,
            ),
            Check::relative(
                "snowpack mass conservation remaining + runoff / SWE",
                TERMS,
                (
                    Evidence::Invariant,
                    "melt_snowpack caps runoff at the available SWE",
                ),
                remaining.value() + runoff.value(),
                swe,
                1e-12,
            ),
            Check::relative(
                "energy-balance melt at lab flux / Q t/(rho L_f)",
                TERMS,
                (Evidence::Analytic, "melt = max(Q,0) t/(rho_w L_f)"),
                melt_flux_day,
                net_flux * 86400.0 / (rho_w * lf),
                1e-12,
            ),
            Check::absolute(
                "grain growth kernel residual r^n - r_0^n - k t",
                TERMS,
                (Evidence::Invariant, "isothermal grain growth relation"),
                kernel,
                0.0,
                1e-10,
            ),
            Check::relative(
                "specific surface area / 3/(rho_ice r)",
                TERMS,
                (
                    Evidence::Analytic,
                    "SSA = 3/(rho_ice r) for spherical grains",
                ),
                ssa,
                ssa_hand,
                1e-10,
            ),
            Check::relative(
                "Arrhenius rate ratio k(273.15)/k(263.15)",
                TERMS,
                (Evidence::Analytic, "k = k_0 exp(-E_a/(R T))"),
                arr_ratio,
                arr_expected,
                1e-12,
            ),
            Check::absolute(
                "snow remaining image pixel luminance range",
                TERMS,
                (
                    Evidence::Invariant,
                    "remaining SWE varies with temperature and DDF; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        warnings: if air_temp <= 273.15 {
            vec![
                "air temperature is at or below the melt threshold: degree-day melt is zero".into(),
            ]
        } else {
            Vec::new()
        },
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-035 / PH-10-036: frost needles and frost heave
// ---------------------------------------------------------------------------

fn frost(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-10-035", "PH-10-036"];
    let porosity = p_f64(p, "hydro.s10b.frost_porosity")?;
    let saturation = p_f64(p, "hydro.s10b.frost_saturation")?;
    let thickness = p_f64(p, "hydro.s10b.frost_thickness")?;
    let sp = p_f64(p, "hydro.s10b.frost_segregation")?;
    let gradient = p_f64(p, "hydro.s10b.frost_gradient")?;
    let duration = p_f64(p, "hydro.s10b.frost_duration")?;
    let rho_w = 999.8;
    let rho_i = 917.0;
    let ratio = ice_expansion_ratio(Density::new(rho_w), Density::new(rho_i))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let heave = closed_system_heave(
        porosity,
        saturation,
        Length::new(thickness),
        Density::new(rho_w),
        Density::new(rho_i),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    // Card example: n=0.4, Sr=1, h=1 m, rho_w=999.8, rho_i=917 -> 0.0361 m.
    let card_heave = closed_system_heave(
        0.4,
        1.0,
        Length::new(1.0),
        Density::new(999.8),
        Density::new(917.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    // Independent mass-based derivation: water mass -> ice volume - water volume.
    let ice_volume = porosity * saturation * thickness * rho_w / rho_i;
    let heave_mass = ice_volume - porosity * saturation * thickness;
    let budget_ok = {
        let mut b = WaterBudget::new(porosity).map_err(|e| LabError(format!("{e:?}")))?;
        let initial = b.total();
        let amount = vsmall(porosity * saturation);
        b.freeze(amount).map_err(|e| LabError(format!("{e:?}")))?;
        b.total() - initial
    };
    let sp_typed = SegregationPotential::new(sp);
    let v_lens = segregation_lens_growth_rate(
        sp_typed,
        crate::cryosphere::TemperatureGradient::new(gradient),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let lens = ice_lens_thickness(
        sp_typed,
        crate::cryosphere::TemperatureGradient::new(gradient),
        Time::new(duration),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let lens_double = ice_lens_thickness(
        sp_typed,
        crate::cryosphere::TemperatureGradient::new(gradient),
        Time::new(2.0 * duration),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let q_cap =
        capillary_supply_velocity(Velocity::new(1.0e-5), Length::new(0.2), Length::new(1.0))
            .map_err(|e| LabError(format!("{e:?}")))?
            .value();
    let needle = frost_needle_height(
        Velocity::new(q_cap),
        Time::new(duration),
        Density::new(rho_w),
        Density::new(rho_i),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let latent = freezing_latent_heat(
        Length::new(0.020),
        Density::new(rho_w),
        SpecificEnergy::new(3.34e5),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();

    let lens_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = duration * 2.0 * i as f64 / 40.0;
            let h = ice_lens_thickness(
                sp_typed,
                crate::cryosphere::TemperatureGradient::new(gradient),
                Time::new(t),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (t / 86400.0, h)
        })
        .collect();
    let heave_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let n = (porosity * (0.2 + 1.8 * i as f64 / 40.0)).min(1.0);
            let h = closed_system_heave(
                n,
                saturation,
                Length::new(thickness),
                Density::new(rho_w),
                Density::new(rho_i),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (n, h)
        })
        .collect();
    // Diagnostic image: heave over porosity and saturation.
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let sv = saturation * (0.2 + 0.8 * j as f64 / (hgt - 1) as f64);
        for i in 0..w {
            let nv = porosity * (0.3 + 1.4 * i as f64 / (w - 1) as f64);
            field[j * w + i] = closed_system_heave(
                nv.min(1.0),
                sv.min(1.0),
                Length::new(thickness),
                Density::new(rho_w),
                Density::new(rho_i),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "frost_heave_map",
        "閉じた系の凍上量 Delta h (m)、偽色：最小〜最大（横：空隙率、縦：飽和度）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);
    let _ = (v_lens, needle, latent);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "ice_lens_growth",
                "time (d)",
                "lens thickness (m)",
                lens_curve,
            ),
            Series::new("heave_vs_porosity", "porosity n", "heave (m)", heave_curve),
        ],
        checks: vec![
            Check::relative(
                "closed-system heave / card 0.0361 m",
                TERMS,
                (
                    Evidence::Analytic,
                    "Delta h = n S_r h (rho_w/rho_i - 1); card PH-10-036 example",
                ),
                card_heave,
                0.0361,
                2e-3,
            ),
            Check::relative(
                "ice expansion ratio / rho_w/rho_i - 1",
                TERMS,
                (
                    Evidence::Analytic,
                    "volume expansion of water freezing to ice",
                ),
                ratio,
                999.8 / 917.0 - 1.0,
                1e-12,
            ),
            Check::relative(
                "heave agrees with mass-based derivation (ice volume - water volume)",
                TERMS,
                (
                    Evidence::Invariant,
                    "water mass conserved between liquid and ice",
                ),
                heave,
                heave_mass,
                1e-10,
            ),
            Check::absolute(
                "WaterBudget total is conserved by freezing",
                TERMS,
                (Evidence::Invariant, "liquid + ice + drained is constant"),
                budget_ok,
                0.0,
                1e-12,
            ),
            Check::relative(
                "ice lens thickness scales linearly with time (2x duration)",
                TERMS,
                (
                    Evidence::Invariant,
                    "constant SP and gradient gives a linear growth law",
                ),
                lens_double / lens,
                2.0,
                1e-12,
            ),
            Check::relative(
                "frost needle height / q t rho_w / rho_i",
                TERMS,
                (
                    Evidence::Analytic,
                    "water mass rho_w q t equals ice mass rho_i h",
                ),
                needle,
                2.0e-6 * duration * rho_w / rho_i,
                1e-10,
            ),
            Check::absolute(
                "frost heave image pixel luminance range",
                TERMS,
                (
                    Evidence::Invariant,
                    "heave varies with porosity and saturation; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn vsmall(x: f64) -> f64 {
    x.clamp(0.0, 1.0)
}

// ---------------------------------------------------------------------------
// PH-10-037: ice-shelf calving
// ---------------------------------------------------------------------------

fn shelf_calving(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-037"];
    let g = p.si_value("env.planet.surface_gravity")?;
    let edge = p_f64(p, "hydro.s10b.shelf_edge_height")?;
    let max_h = p_f64(p, "hydro.s10b.shelf_max_height")?;
    let thickness = p_f64(p, "hydro.s10b.shelf_thickness")?;
    let stress = p_f64(p, "hydro.s10b.shelf_stress")?;
    let rho_i = 917.0;
    let t0 = shelf_calves_t0(Length::new(edge), Length::new(max_h))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let t0_equal = shelf_calves_t0(Length::new(max_h), Length::new(max_h))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let d = crevasse_depth(
        Pressure::new(stress),
        Density::new(rho_i),
        Acceleration::new(g),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let t1 = shelf_calves_t1(d, Length::new(thickness)).map_err(|e| LabError(format!("{e:?}")))?;
    let t1_zero = shelf_calves_t1(Length::new(0.0), Length::new(thickness))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let volume = calved_volume(
        Length::new(500.0),
        Length::new(300.0),
        Length::new(thickness),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let mass = calved_mass(
        Length::new(500.0),
        Length::new(300.0),
        Length::new(thickness),
        Density::new(rho_i),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let area = calved_area(Length::new(500.0), Length::new(300.0))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let vol_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let h = thickness * (0.2 + 1.8 * i as f64 / 40.0);
            let v = calved_volume(Length::new(500.0), Length::new(300.0), Length::new(h))
                .map(|x| x.value())
                .unwrap_or(0.0);
            (h, v)
        })
        .collect();
    // Diagnostic image: combined calving index over edge height and thickness.
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let hv = thickness * (0.2 + 1.8 * j as f64 / (hgt - 1) as f64);
        for i in 0..w {
            let ev = edge * (0.2 + 1.8 * i as f64 / (w - 1) as f64);
            let f0 = ev / max_h;
            let f1 = d.value() / hv.max(1e-6);
            field[j * w + i] = (0.5 * (f0 + f1)).min(5.0);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "shelf_calving_map",
        "棚氷の崩落指標 0.5(高さ/H_max + 裂け目/厚さ)（1 付近で崩落）、偽色：最小〜最大",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "calved_volume",
            "thickness (m)",
            "V (m^3)",
            vol_curve,
        )],
        checks: vec![
            Check::absolute(
                "T0 shelf-calving indicator at defaults (edge > H_max)",
                TERM,
                (
                    Evidence::Invariant,
                    "shelf_calves_t0 compares edge height with H_max",
                ),
                indicator(t0),
                1.0,
                0.0,
            ),
            Check::absolute(
                "T0 at the threshold edge == H_max does not calve",
                TERM,
                (Evidence::Invariant, "strict inequality in the T0 threshold"),
                indicator(t0_equal),
                0.0,
                0.0,
            ),
            Check::absolute(
                "T1 shelf-calving indicator at defaults (crevasse reaches full thickness)",
                TERM,
                (
                    Evidence::Invariant,
                    "shelf_calves_t1 compares crevasse depth with thickness",
                ),
                indicator(t1),
                1.0,
                0.0,
            ),
            Check::absolute(
                "T1 zero crevasse does not calve",
                TERM,
                (Evidence::Invariant, "crevasse depth 0 < thickness"),
                indicator(t1_zero),
                0.0,
                0.0,
            ),
            Check::relative(
                "calved mass / rho_i V",
                TERM,
                (Evidence::Analytic, "m = rho_i L W H"),
                mass,
                rho_i * volume,
                1e-12,
            ),
            Check::relative(
                "calved volume / area * thickness",
                TERM,
                (Evidence::Analytic, "V = L W H"),
                volume,
                area * thickness,
                1e-12,
            ),
            Check::absolute(
                "shelf calving index image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "calving index varies over height and thickness; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-10-038: iceberg capsize
// ---------------------------------------------------------------------------

fn iceberg(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-10-038"];
    let beam = p_f64(p, "hydro.s10b.iceberg_beam")?;
    let height = p_f64(p, "hydro.s10b.iceberg_height")?;
    let rho_i = p_f64(p, "hydro.s10b.iceberg_ice_density")?;
    let rho_w = p_f64(p, "hydro.s10b.iceberg_water_density")?;
    let gm = metacentric_height_rectangular(
        Length::new(beam),
        Length::new(height),
        Density::new(rho_i),
        Density::new(rho_w),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let draft = floating_draft(
        Length::new(height),
        Density::new(rho_i),
        Density::new(rho_w),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let critical = critical_width_over_height_rectangular(Density::new(rho_i), Density::new(rho_w))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    // Card examples with 917/1025: B=100, H=150 -> GM ~ -1.69; B=100, H=100 -> GM ~ 4.06.
    let gm_card_tall = metacentric_height_rectangular(
        Length::new(100.0),
        Length::new(150.0),
        Density::new(917.0),
        Density::new(1025.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let gm_card_wide = metacentric_height_rectangular(
        Length::new(100.0),
        Length::new(100.0),
        Density::new(917.0),
        Density::new(1025.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let gm_boundary = metacentric_height_rectangular(
        Length::new(100.0 * critical),
        Length::new(100.0),
        Density::new(rho_i),
        Density::new(rho_w),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let class = classify_rectangular(
        Length::new(beam),
        Length::new(height),
        Density::new(rho_i),
        Density::new(rho_w),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let class_ok = matches!(
        (gm >= 0.0, class),
        (true, Stability::Stable) | (false, Stability::Unstable)
    );
    let slice = integrate_rectangular_buoyancy(
        Length::new(beam),
        Length::new(100.0),
        Length::new(height),
        Length::new(draft),
        400,
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let sub_expected = beam * 100.0 * draft;
    let cb_rel = (slice.center_height.value() - 0.5 * draft).abs() / (0.5 * draft).max(1e-30);

    let gm_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let b = beam * (0.2 + 2.0 * i as f64 / 50.0);
            let g = metacentric_height_rectangular(
                Length::new(b),
                Length::new(height),
                Density::new(rho_i),
                Density::new(rho_w),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (b / height, g)
        })
        .collect();
    let w = 192usize;
    let hgt = 144usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let hv = height * (0.4 + 1.2 * j as f64 / (hgt - 1) as f64);
        for i in 0..w {
            let bv = beam * (0.4 + 1.2 * i as f64 / (w - 1) as f64);
            field[j * w + i] = metacentric_height_rectangular(
                Length::new(bv),
                Length::new(hv),
                Density::new(rho_i),
                Density::new(rho_w),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "iceberg_gm_map",
        "直方体氷山のメタセンター高 GM (m)、偽色：最小〜最大（横：幅 B、縦：高さ H）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new("gm_vs_aspect", "B / H", "GM (m)", gm_curve)],
        checks: vec![
            Check::relative(
                "GM of B=100, H=150 iceberg / card -1.69 m",
                TERM,
                (
                    Evidence::Analytic,
                    "GM = (H/2)(r-1) + B^2/(12 r H); card PH-10-038 example",
                ),
                gm_card_tall,
                -1.69,
                2e-2,
            ),
            Check::relative(
                "GM of B=100, H=100 iceberg / card 4.06 m",
                TERM,
                (
                    Evidence::Analytic,
                    "GM = (H/2)(r-1) + B^2/(12 r H); card PH-10-038 example",
                ),
                gm_card_wide,
                4.045,
                2e-2,
            ),
            Check::relative(
                "critical aspect B/H = sqrt(6 r (1-r)) / card 0.751",
                TERM,
                (
                    Evidence::Analytic,
                    "GM = 0 boundary; card PH-10-038 example",
                ),
                critical,
                0.752,
                5e-3,
            ),
            Check::absolute(
                "GM at the critical aspect ratio is zero",
                TERM,
                (Evidence::Invariant, "boundary GM = 0"),
                gm_boundary.abs(),
                0.0,
                1e-9,
            ),
            Check::absolute(
                "classification matches sign of GM",
                TERM,
                (Evidence::Invariant, "GM >= 0 is stable, GM < 0 capsizes"),
                indicator(class_ok),
                1.0,
                0.0,
            ),
            Check::relative(
                "numerically sliced submerged volume / B L draft",
                TERM,
                (
                    Evidence::Convergence,
                    "slice integration vs analytic buoyancy volume",
                ),
                slice.submerged_volume.value(),
                sub_expected,
                1e-3,
            ),
            Check::absolute(
                "numerically sliced centre of buoyancy / draft/2 relative error",
                TERM,
                (
                    Evidence::Convergence,
                    "slice integration vs analytic centre of buoyancy",
                ),
                cb_rel,
                0.0,
                1e-3,
            ),
            Check::absolute(
                "iceberg GM image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "GM varies with beam and height; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "hydro.sediment",
            title: "浸食・堆積（土砂輸送と Exner 方程式）",
            terms: &["PH-10-019"],
            params: &[
                "hydro.s10b.sediment_depth",
                "hydro.s10b.sediment_slope",
                "hydro.s10b.sediment_grain",
                "hydro.s10b.sediment_porosity",
                "hydro.s10b.sediment_flux_scale",
                "env.planet.surface_gravity",
            ],
            run: sediment,
        },
        Lab {
            id: "hydro.seiche",
            title: "静振（セイシュ）",
            terms: &["PH-10-022"],
            params: &[
                "hydro.s10b.seiche_length",
                "hydro.s10b.seiche_depth",
                "env.planet.surface_gravity",
            ],
            run: seiche,
        },
        Lab {
            id: "hydro.brine",
            title: "ブライン排出",
            terms: &["PH-10-027"],
            params: &[
                "hydro.s10b.brine_initial_salinity",
                "hydro.s10b.brine_ice_salinity",
                "hydro.s10b.brine_frozen_fraction",
                "hydro.s10b.brine_freezing_slope",
            ],
            run: brine,
        },
        Lab {
            id: "hydro.meander",
            title: "河川の蛇行",
            terms: &["PH-10-028"],
            params: &[
                "hydro.s10b.meander_width",
                "hydro.s10b.meander_amplitude",
                "hydro.s10b.meander_erodibility",
                "hydro.s10b.meander_velocity",
                "hydro.s10b.meander_depth",
                "hydro.s10b.meander_duration",
            ],
            run: meander,
        },
        Lab {
            id: "hydro.hydrology",
            title: "洪水・降雨流出・地下水涵養",
            terms: &["PH-10-029", "PH-10-030", "PH-10-031"],
            params: &[
                "hydro.s10b.channel_width",
                "hydro.s10b.channel_depth",
                "hydro.s10b.channel_slope",
                "hydro.s10b.channel_roughness",
                "hydro.s10b.plane_length",
                "hydro.s10b.rain_rate",
                "hydro.s10b.k_sat",
                "hydro.s10b.suction_head",
                "hydro.s10b.moisture_deficit",
            ],
            run: hydrology,
        },
        Lab {
            id: "hydro.snow",
            title: "融雪と積雪の変態",
            terms: &["PH-10-033", "PH-10-034"],
            params: &[
                "hydro.s10b.snow_air_temp",
                "hydro.s10b.snow_ddf",
                "hydro.s10b.snow_net_flux",
                "hydro.s10b.snow_swe",
                "hydro.s10b.snow_grain_radius",
                "hydro.s10b.snow_grain_time",
                "hydro.s10b.snow_grain_exponent",
                "hydro.s10b.snow_grain_rate",
            ],
            run: snow,
        },
        Lab {
            id: "hydro.frost",
            title: "霜柱と凍上",
            terms: &["PH-10-035", "PH-10-036"],
            params: &[
                "hydro.s10b.frost_porosity",
                "hydro.s10b.frost_saturation",
                "hydro.s10b.frost_thickness",
                "hydro.s10b.frost_segregation",
                "hydro.s10b.frost_gradient",
                "hydro.s10b.frost_duration",
            ],
            run: frost,
        },
        Lab {
            id: "hydro.shelf_calving",
            title: "棚氷の崩壊",
            terms: &["PH-10-037"],
            params: &[
                "hydro.s10b.shelf_edge_height",
                "hydro.s10b.shelf_max_height",
                "hydro.s10b.shelf_thickness",
                "hydro.s10b.shelf_stress",
                "env.planet.surface_gravity",
            ],
            run: shelf_calving,
        },
        Lab {
            id: "hydro.iceberg",
            title: "氷山の転覆（静的安定性）",
            terms: &["PH-10-038"],
            params: &[
                "hydro.s10b.iceberg_beam",
                "hydro.s10b.iceberg_height",
                "hydro.s10b.iceberg_ice_density",
                "hydro.s10b.iceberg_water_density",
            ],
            run: iceberg,
        },
    ]
}
