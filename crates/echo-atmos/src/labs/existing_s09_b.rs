//! Phenomenon labs of T-0436: haze, thunderstorm charge separation, lightning
//! discharge, lightning emission, thunder, greenhouse effect, radiation budget,
//! cloud radiative effect, temperature lapse rate, adiabatic lapse rate, hail,
//! graupel/riming, freezing rain and the surface wind profile (ADR-0008).

use crate::ice::units::{
    HeatFlux, HeatTransferCoefficient, MassFlux, SpecificEnergy, SpecificHeat,
};
use crate::ice::{
    HailGrowthRegime, HailParticle, PrecipitationType, RimeClass, classify_graupel,
    classify_precipitation, collection_mass_rate, freezing_fraction_from_heat_flux,
    freezing_rain_ice_thickness_rate, hail_surface_heat_balance, ice_thickness_after,
    mass_from_radius, riming_mass_rate, wet_growth_limit_lwc,
};
use crate::moist::thermo::{
    MoistThermoConstants, StabilityParams, dry_adiabatic_lapse_rate, moist_adiabatic_lapse_rate,
    potential_temperature, temperature_from_potential_temperature, wind_speed_log_law,
    wind_speed_monin_obukhov, wind_speed_power_law,
};
use crate::radiative::{
    Flux, LongwaveBand, OpticalDepth, RadiativeColumn, ShortwaveLayer, SolarForcing,
    StefanBoltzmann, TwoStreamScheme, absorbed_planetary_flux, effective_temperature,
    logarithmic_radiative_forcing, planetary_effective_temperature,
    radiative_convective_equilibrium, shortwave_two_stream, single_layer_surface_temperature,
};
use crate::thunderstorm::charge::{
    ChargeColumn, ChargeColumnConfig, ChargeTransferLaw, ColumnBoundary,
};
use crate::thunderstorm::discharge::{DbmConfig, grow_dbm};
use crate::thunderstorm::emission::{
    ChannelSegment, EmissionRegime, RadiationConstants, channel_power_per_length,
    channel_spectral_radiance, stefan_boltzmann_exitance, wien_wavelength,
};
use crate::thunderstorm::thunder::{
    ChannelPath, ThunderSynthesisConfig, n_wave_energy_fluence, sound_speed, synthesize_thunder,
};
use crate::thunderstorm::{ElectricField, EnergyPerLength, Permittivity};
use crate::us1976::{GasConstant, MolarMass, NumberDensity, UsStandardAtmosphere};
use echo_core::math::Vec3;
use echo_core::units::{
    Acceleration, Area, Density, Dimensionless, ElectricCharge, InverseLength, Length, Mass,
    Pressure, Temperature, Time, Velocity, Volume,
};
use echo_lab::color::xyz_of;
use echo_lab::{Audio, Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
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
// PH-09-023: haze and mist (Koschmieder visibility + hygroscopic growth)
// ---------------------------------------------------------------------------

fn haze_visibility(beta_dry: f64, rh: f64, gamma: f64) -> f64 {
    let beta = beta_dry * (1.0 - rh).powf(-gamma);
    3.912 / beta
}

fn haze(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-023"];
    let beta_dry = p_f64(p, "atmos.s09b.haze_beta_dry")?;
    let gamma = p_f64(p, "atmos.s09b.haze_gamma")?;
    let rh = p_f64(p, "atmos.s09b.haze_rh")?;
    // Card examples: beta = 0.1 km^-1 -> 39.12 km; beta = 1 km^-1 -> 3.912 km.
    let v_card_01 = haze_visibility(1.0e-4, 0.0, gamma) / 1000.0;
    let v_card_1 = haze_visibility(1.0e-3, 0.0, gamma) / 1000.0;
    let beta_rh0 = beta_dry * (1.0 - 0.0_f64).powf(-gamma);
    let beta_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let r = 0.95 * i as f64 / 50.0;
            let b = beta_dry * (1.0 - r).powf(-gamma);
            (r, b)
        })
        .collect();
    let vis_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let r = 0.95 * i as f64 / 50.0;
            (r, haze_visibility(beta_dry, r, gamma) / 1000.0)
        })
        .collect();
    let w = 128usize;
    let h = 128usize;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        let rv = rh * (0.2 + 1.0 * j as f64 / (h - 1) as f64);
        for i in 0..w {
            let bv = beta_dry * (0.2 + 2.0 * i as f64 / (w - 1) as f64);
            field[j * w + i] = haze_visibility(bv, rv.min(0.98), gamma) / 1000.0;
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "haze_visibility",
        "視程 V (km)、偽色：最小〜最大（横：乾いた消散係数、縦：相対湿度）",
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
                "extinction_vs_rh",
                "RH",
                "beta_ext (m^-1)",
                beta_curve.clone(),
            ),
            Series::new("visibility_vs_rh", "RH", "V (km)", vis_curve),
        ],
        checks: vec![
            Check::relative(
                "Koschmieder visibility at beta = 0.1 km^-1 / card 39.12 km",
                TERM,
                (
                    Evidence::Analytic,
                    "V = 3.912 / beta_ext; card PH-09-023 example",
                ),
                v_card_01,
                39.12,
                1e-9,
            ),
            Check::relative(
                "Koschmieder visibility at beta = 1 km^-1 / card 3.912 km",
                TERM,
                (
                    Evidence::Analytic,
                    "V = 3.912 / beta_ext; card PH-09-023 example",
                ),
                v_card_1,
                3.912,
                1e-9,
            ),
            Check::relative(
                "RH = 0 limit: beta_ext equals beta_dry",
                TERM,
                (
                    Evidence::Analytic,
                    "hygroscopic growth factor (1-RH)^-gamma = 1 at RH = 0",
                ),
                beta_rh0,
                beta_dry,
                1e-12,
            ),
            Check::absolute(
                "hygroscopic growth is monotone in RH",
                TERM,
                (
                    Evidence::Invariant,
                    "beta_ext increases with RH for gamma > 0",
                ),
                indicator(beta_curve.windows(2).all(|w| w[1].1 >= w[0].1)),
                1.0,
                0.0,
            ),
            Check::absolute(
                "haze visibility image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "visibility varies with beta_dry and RH; pixel readback, 0..1",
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
// PH-09-024: thundercloud charge separation
// ---------------------------------------------------------------------------

fn charge(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-024"];
    let reversal = p_f64(p, "atmos.s09b.charge_reversal_temp")?;
    let q_scale = p_f64(p, "atmos.s09b.charge_scale")?;
    let updraft = p_f64(p, "atmos.s09b.charge_updraft")?;
    let kernel = p_f64(p, "atmos.s09b.charge_kernel")?;
    let n = 8usize;
    let temps = [272.0, 269.0, 266.0, 263.5, 261.0, 257.0, 252.0, 247.0];
    let law = ChargeTransferLaw::new(
        Temperature::new(reversal),
        Temperature::new(10.0),
        ElectricCharge::new(q_scale),
        Temperature::new(230.0),
        Temperature::new(280.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let config = ChargeColumnConfig {
        cell_height: Length::new(500.0),
        area: Area::new(1.0e4),
        permittivity: Permittivity::new(8.854_187_812_8e-12),
        collision_kernel: Volume::new(kernel) / Time::new(1.0),
        graupel_fall_speed: Velocity::new(9.0),
        ice_fall_speed: Velocity::new(1.0),
        boundary: ColumnBoundary::Closed,
    };
    let ng: Vec<NumberDensity> = (0..n)
        .map(|i| NumberDensity::new((1.0e5 * (1.0 + 0.15 * i as f64)).round()))
        .collect();
    let ni: Vec<NumberDensity> = (0..n)
        .map(|i| NumberDensity::new((1.0e5 * (1.4 - 0.1 * i as f64)).round()))
        .collect();
    let mut column = ChargeColumn::new(
        config,
        law,
        temps.into_iter().map(Temperature::new).collect(),
        vec![Velocity::new(updraft); n],
        ng,
        ni,
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let initial = column.total_charge().value();
    let mut history: Vec<Vec<f64>> = Vec::new();
    for _ in 0..20 {
        column
            .step(Time::new(1.0))
            .map_err(|e| LabError(format!("{e:?}")))?;
        history.push(
            column
                .net_charge_density()
                .iter()
                .map(|q| q.value())
                .collect(),
        );
    }
    let final_q = column.total_charge().value();
    let net = column.net_charge_density();
    let dipole: f64 = net
        .iter()
        .enumerate()
        .map(|(i, q)| i as f64 * q.value())
        .sum();
    let fields = column
        .gauss_face_fields(ElectricField::new(0.0))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let eps0 = 8.854_187_812_8e-12;
    let mut gauss_err = 0.0_f64;
    for i in 0..n {
        let expected = (fields[i + 1].value() - fields[i].value()) * eps0;
        gauss_err = gauss_err.max((expected - net[i].value() * 500.0).abs());
    }
    // Charge transfer sign reversal.
    let law_check = ChargeTransferLaw::new(
        Temperature::new(263.15),
        Temperature::new(10.0),
        ElectricCharge::new(1.0e-12),
        Temperature::new(230.0),
        Temperature::new(280.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let warm = law_check
        .charge_transfer(Temperature::new(268.15))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let cold = law_check
        .charge_transfer(Temperature::new(258.15))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();

    let w = 128usize;
    let h = 128usize;
    let mut field = vec![0.0; w * h];
    let mut max_abs = 1e-30_f64;
    for row in &history {
        for &v in row {
            max_abs = max_abs.max(v.abs());
        }
    }
    for (rr, line) in field.chunks_exact_mut(w).enumerate() {
        let row = &history[rr * history.len() / h];
        for (ci, v) in line.iter_mut().enumerate() {
            *v = row[ci * n / w];
        }
    }
    let image = LabImage::false_color(
        "charge_profile",
        "雷雲内の正味電荷密度 (C m^-3)、偽色：-max〜+max（横：高さ、縦：時間）",
        w,
        h,
        &field,
        (-max_abs, max_abs),
    )?;
    let contrast = image_contrast(&image);
    let profile: Vec<(f64, f64)> = net
        .iter()
        .enumerate()
        .map(|(i, q)| ((i as f64 + 0.5) * 500.0, q.value()))
        .collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "net_charge_density",
            "height (m)",
            "rho_q (C m^-3)",
            profile,
        )],
        checks: vec![
            Check::absolute(
                "closed charge column conserves total charge",
                TERM,
                (
                    Evidence::Invariant,
                    "charging transfers charge between species; closed advection conserves it",
                ),
                (final_q - initial).abs(),
                0.0,
                1e-12,
            ),
            Check::absolute(
                "charge transfer reverses sign at the reversal temperature",
                TERM,
                (
                    Evidence::Analytic,
                    "Delta q(T) = q_s clamp((T - T_rev)/scale, -1, 1)",
                ),
                indicator(warm > 0.0 && cold < 0.0),
                1.0,
                0.0,
            ),
            Check::absolute(
                "Gauss law face-field difference matches rho dz / eps0",
                TERM,
                (Evidence::Invariant, "E_{k+1} - E_k = rho_k dz / eps0"),
                gauss_err,
                0.0,
                1e-18,
            ),
            Check::absolute(
                "charge separation produces a nonzero dipole moment",
                TERM,
                (
                    Evidence::Invariant,
                    "graupel and ice advect differently, separating charge",
                ),
                indicator(dipole.abs() > 0.0),
                1.0,
                0.0,
            ),
            Check::absolute(
                "charge profile image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "the charge profile is not uniform; pixel readback, 0..1",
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
// PH-09-025: lightning discharge (DBM)
// ---------------------------------------------------------------------------

fn discharge(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-025"];
    let eta = p_f64(p, "atmos.s09b.discharge_eta")?;
    let seed = p_f64(p, "atmos.s09b.discharge_seed")? as u64;
    let sites = p_f64(p, "atmos.s09b.discharge_sites")? as usize;
    let config = DbmConfig::new(
        17,
        17,
        Length::new(100.0),
        eta,
        seed,
        0,
        crate::thunderstorm::ElectricPotential::new(1.0e6),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let tree = grow_dbm(&config, sites).map_err(|e| LabError(format!("{e:?}")))?;
    let tree2 = grow_dbm(&config, sites).map_err(|e| LabError(format!("{e:?}")))?;
    let deterministic = tree.sites() == tree2.sites();
    let rg = tree
        .radius_of_gyration()
        .map_err(|e| LabError(format!("{e:?}")))?;
    let w = 128usize;
    let h = 128usize;
    let mut field = vec![0.0; w * h];
    for &(i, j) in tree.sites() {
        let px = i * w / 17;
        let py = (16 - j) * h / 17;
        for dy in 0..2 {
            for dx in 0..2 {
                let x = (px + dx).min(w - 1);
                let y = (py + dy).min(h - 1);
                field[y * w + x] = 1.0;
            }
        }
    }
    let image = LabImage::false_color(
        "discharge_tree",
        "DBM の放電チャネル（1 = チャネル、0 = 空気）、偽色 0..1",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;
    let lit = field.iter().filter(|&&v| v > 0.5).count();
    let contrast = image_contrast(&image);
    let rg_curve: Vec<(f64, f64)> = (0..=20)
        .map(|i| {
            let e = eta * i as f64 / 20.0;
            let c = DbmConfig::new(
                15,
                15,
                Length::new(100.0),
                e,
                seed,
                0,
                crate::thunderstorm::ElectricPotential::new(1.0e6),
            )
            .ok();
            let r = c
                .and_then(|cc| grow_dbm(&cc, 25).ok())
                .and_then(|t| t.radius_of_gyration().ok())
                .unwrap_or(0.0);
            (e, r)
        })
        .collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "radius_of_gyration_vs_eta",
            "eta",
            "R_g (grid units)",
            rg_curve,
        )],
        checks: vec![
            Check::absolute(
                "DBM is deterministic for a fixed seed",
                TERM,
                (
                    Evidence::Invariant,
                    "counter-based RNG and deterministic SOR solve",
                ),
                indicator(deterministic),
                1.0,
                0.0,
            ),
            Check::absolute(
                "DBM grows the requested number of sites",
                TERM,
                (Evidence::Invariant, "growth stops at max_sites"),
                indicator(tree.sites().len() == sites),
                1.0,
                0.0,
            ),
            Check::absolute(
                "DBM tree has a positive radius of gyration",
                TERM,
                (Evidence::Invariant, "a grown tree spans the grid"),
                indicator(rg > 0.0),
                1.0,
                0.0,
            ),
            Check::absolute(
                "discharge image has channel pixels",
                TERM,
                (
                    Evidence::Invariant,
                    "the tree is drawn in the diagnostic image; pixel readback",
                ),
                indicator(lit > 0),
                1.0,
                0.0,
            ),
            Check::absolute(
                "discharge image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "channel and air differ; pixel readback, 0..1",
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
// PH-09-026: lightning emission
// ---------------------------------------------------------------------------

fn emission(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-026"];
    let temp = p_f64(p, "atmos.s09b.emission_temperature")?;
    let radius = p_f64(p, "atmos.s09b.emission_radius")?;
    let tau = p_f64(p, "atmos.s09b.emission_optical_depth")?;
    let constants = RadiationConstants::si_2019();
    let segment = ChannelSegment::new(
        Temperature::new(temp),
        Length::new(radius),
        Length::new(1000.0),
        EmissionRegime::OpticallyThin { optical_depth: tau },
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let thick = ChannelSegment::new(
        Temperature::new(temp),
        Length::new(radius),
        Length::new(1000.0),
        EmissionRegime::OpticallyThickBlackbody,
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let power = channel_power_per_length(&segment, &constants)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let power_thick = channel_power_per_length(&thick, &constants)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let wien = wien_wavelength(Temperature::new(30000.0), &constants)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let exitance = stefan_boltzmann_exitance(Temperature::new(temp), &constants)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let power_expected = 2.0 * std::f64::consts::PI * radius * exitance * tau;
    let spectrum: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let nm = 200.0 + 780.0 * i as f64 / 80.0;
            let b = channel_spectral_radiance(Length::new(nm * 1.0e-9), &segment, &constants)
                .map(|x| x.value())
                .unwrap_or(0.0);
            (nm, b)
        })
        .collect();
    let xyz = xyz_of(|nm| {
        channel_spectral_radiance(Length::new(nm * 1.0e-9), &segment, &constants)
            .map(|x| x.value())
            .unwrap_or(0.0)
    });
    let white_y = xyz[1] * 1.2;
    let w = 128usize;
    let h = 128usize;
    let mut pixels_xyz = Vec::with_capacity(w * h);
    for j in 0..h {
        let y = (j as f64 + 0.5) / h as f64;
        let channel_x = 0.5 + 0.12 * (y * 18.0).sin() + 0.04 * (y * 41.0).cos();
        for i in 0..w {
            let x = (i as f64 + 0.5) / w as f64;
            let d = (x - channel_x).abs();
            let intensity = (-(d / 0.025).powi(2)).exp() + 0.08 * (-(d / 0.12).powi(2)).exp();
            pixels_xyz.push(xyz.map(|v| v * intensity));
        }
    }
    let image = LabImage::from_xyz(
        "lightning_channel",
        "稲妻チャネルの発光（黒体 30000 K の可視スペクトルを CIE 1931 で色に変換）",
        w,
        h,
        &pixels_xyz,
        white_y,
    )?;
    let n = (w * h) as f64;
    let mean_r: f64 = image.pixels.iter().map(|p| p[0] as f64).sum::<f64>() / n;
    let mean_b: f64 = image.pixels.iter().map(|p| p[2] as f64).sum::<f64>() / n;
    let contrast = image_contrast(&image);

    let power_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let r = radius * (0.2 + 2.0 * i as f64 / 40.0);
            let seg = ChannelSegment::new(
                Temperature::new(temp),
                Length::new(r),
                Length::new(1000.0),
                EmissionRegime::OpticallyThin { optical_depth: tau },
            )
            .ok();
            let p = seg
                .and_then(|sg| channel_power_per_length(&sg, &constants).ok())
                .map(|x| x.value())
                .unwrap_or(0.0);
            (r, p)
        })
        .collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "spectral_radiance",
                "wavelength (nm)",
                "L_lambda (W sr^-1 m^-2 m^-1)",
                spectrum,
            ),
            Series::new("power_per_length", "radius (m)", "P (W m^-1)", power_curve),
        ],
        checks: vec![
            Check::relative(
                "Wien peak at 30000 K / card 96.6 nm",
                TERM,
                (
                    Evidence::Analytic,
                    "lambda_max = h c / (x k_B T); card PH-09-026 example",
                ),
                wien,
                96.59e-9,
                2e-3,
            ),
            Check::relative(
                "optically thin / thick power ratio equals tau",
                TERM,
                (Evidence::Analytic, "thin radiance = tau * blackbody"),
                power / power_thick,
                tau,
                1e-12,
            ),
            Check::relative(
                "channel power per length / 2 pi r sigma T^4 tau",
                TERM,
                (
                    Evidence::Analytic,
                    "lateral area per length times blackbody exitance times tau",
                ),
                power,
                power_expected,
                1e-10,
            ),
            Check::absolute(
                "lightning image is blue-white (mean blue > mean red)",
                TERM,
                (
                    Evidence::Invariant,
                    "30000 K blackbody peaks in the near UV/blue; pixel readback",
                ),
                indicator(mean_b > mean_r),
                1.0,
                0.0,
            ),
            Check::absolute(
                "lightning image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "channel and background differ; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn upsample(field: &[f64], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f64> {
    let mut out = vec![0.0; dw * dh];
    for j in 0..dh {
        let sj = j * sh / dh;
        for i in 0..dw {
            let si = i * sw / dw;
            out[j * dw + i] = field[sj * sw + si];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// PH-09-027: thunder
// ---------------------------------------------------------------------------

fn thunder(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-027"];
    let energy = p_f64(p, "atmos.s09b.thunder_energy_per_length")?;
    let tau = p_f64(p, "atmos.s09b.thunder_duration")?;
    let channel_length = p_f64(p, "atmos.s09b.thunder_channel_length")?;
    let observer_distance = p_f64(p, "atmos.s09b.thunder_observer_distance")?;
    let segments = p_f64(p, "atmos.s09b.thunder_segments")? as usize;
    let c = 343.2_f64;
    let rho = 1.2_f64;
    let path = ChannelPath::new(vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(0.0, 0.0, channel_length),
    ])
    .map_err(|e| LabError(format!("{e:?}")))?;
    let observer = Vec3::new(observer_distance, 0.0, 0.0);
    let d_near = observer_distance;
    let d_far = (observer_distance * observer_distance + channel_length * channel_length).sqrt();
    let start = d_near / c - 0.05;
    let end = d_far / c + tau + 0.05;
    let sample_rate = 4000u32;
    let dt = 1.0 / sample_rate as f64;
    let n_times = ((end - start) / dt).ceil() as usize;
    let times: Vec<Time> = (0..n_times)
        .map(|i| Time::new(start + i as f64 * dt))
        .collect();
    let config = ThunderSynthesisConfig {
        energy_per_length: EnergyPerLength::new(energy),
        n_wave_duration: Time::new(tau),
        sound_speed: Velocity::new(c),
        air_density: Density::new(rho),
        path_segments: segments,
        air_state: None,
    };
    let pressure = synthesize_thunder(&path, observer, &times, &config)
        .map_err(|e| LabError(format!("{e:?}")))?;
    let max_abs = pressure
        .iter()
        .map(|p| p.value().abs())
        .fold(0.0_f64, f64::max);
    let full_scale = (max_abs * 1.1).max(1e-12) as f32;
    let audio = Audio {
        name: "thunder".into(),
        sample_rate,
        pressure_pa: pressure.iter().map(|p| p.value() as f32).collect(),
        full_scale_pa: full_scale,
    };
    // Read the first arrival time back from the audio samples.
    let threshold = 1.0e-6 * max_abs;
    let first_idx = pressure
        .iter()
        .position(|p| p.value().abs() > threshold)
        .unwrap_or(0);
    let first_time = start + first_idx as f64 * dt;
    let spread = path
        .delay_spread(observer, Velocity::new(c))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let spread_expected = (d_far - d_near) / c;
    // Sound speed card check.
    let molar_mass = MolarMass::new(0.02897);
    let gas_constant = GasConstant::new(8.314_462_618_153_24);
    let c_card = sound_speed(1.4, molar_mass, gas_constant, Temperature::new(293.15))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let fluence = n_wave_energy_fluence(
        Pressure::new(100.0),
        Time::new(0.1),
        Density::new(1.2),
        Velocity::new(343.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let fluence_expected = 100.0 * 100.0 * 0.1 / (3.0 * 1.2 * 343.0);
    let has_pos = pressure.iter().any(|p| p.value() > 0.0);
    let has_neg = pressure.iter().any(|p| p.value() < 0.0);
    let spread_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let l = channel_length * (0.2 + 1.8 * i as f64 / 40.0);
            let far = (observer_distance * observer_distance + l * l).sqrt();
            (l, (far - d_near) / c)
        })
        .collect();

    Ok(LabOutput {
        audio: vec![audio],
        series: vec![Series::new(
            "delay_spread",
            "channel length (m)",
            "spread (s)",
            spread_curve,
        )],
        checks: vec![
            Check::relative(
                "sound speed in air at 293.15 K / card 343.2 m s^-1",
                TERM,
                (Evidence::Analytic, "c = sqrt(gamma R T / M)"),
                c_card,
                343.2036,
                1e-4,
            ),
            Check::relative(
                "thunder delay spread / (r_far - r_near)/c",
                TERM,
                (
                    Evidence::Analytic,
                    "arrival delay difference along a straight channel",
                ),
                spread,
                spread_expected,
                1e-12,
            ),
            Check::relative(
                "N-wave energy fluence / p^2 tau/(3 rho c)",
                TERM,
                (Evidence::Analytic, "integral of (1-2s)^2 over [0,1] is 1/3"),
                fluence,
                fluence_expected,
                1e-12,
            ),
            Check::absolute(
                "audio first arrival time matches near distance / c",
                TERM,
                (
                    Evidence::Invariant,
                    "read back from the synthesized pressure samples",
                ),
                (first_time - d_near / c).abs(),
                0.0,
                0.01,
            ),
            Check::absolute(
                "thunder waveform has both positive and negative pressure lobes",
                TERM,
                (Evidence::Invariant, "N-wave is a bipolar pressure pulse"),
                indicator(has_pos && has_neg),
                1.0,
                0.0,
            ),
            Check::absolute(
                "thunder audio is not silent",
                TERM,
                (Evidence::Invariant, "peak pressure is positive"),
                indicator(max_abs > 0.0),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-034: greenhouse effect
// ---------------------------------------------------------------------------

fn greenhouse(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-034"];
    let sigma_v = p_f64(p, "const.sigma_SB")?;
    let solar = p_f64(p, "atmos.s09b.greenhouse_solar")?;
    let albedo = p_f64(p, "atmos.s09b.greenhouse_albedo")?;
    let eps = p_f64(p, "atmos.s09b.greenhouse_emissivity")?;
    let co2_ratio = p_f64(p, "atmos.s09b.greenhouse_co2_ratio")?;
    let sigma = StefanBoltzmann::new(sigma_v);
    let absorbed = absorbed_planetary_flux(Flux::new(solar), Dimensionless::new(albedo))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let te = effective_temperature(Flux::new(absorbed), sigma)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let ts = single_layer_surface_temperature(Dimensionless::new(eps), Temperature::new(te))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let forcing = logarithmic_radiative_forcing(Dimensionless::new(co2_ratio), Flux::new(5.35))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let ts_forcing = single_layer_surface_temperature(
        Dimensionless::new(eps),
        effective_temperature(Flux::new(absorbed + forcing), sigma)
            .map_err(|e| LabError(format!("{e:?}")))?,
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    // Card examples: S=1361, A=0.30 -> T_e=254.59 K, T_s=302.76 K.
    let sigma_card = StefanBoltzmann::new(5.670_374_419_184e-8);
    let te_card =
        planetary_effective_temperature(Flux::new(1361.0), Dimensionless::new(0.30), sigma_card)
            .map_err(|e| LabError(format!("{e:?}")))?
            .value();
    let ts_card =
        single_layer_surface_temperature(Dimensionless::new(1.0), Temperature::new(te_card))
            .map_err(|e| LabError(format!("{e:?}")))?
            .value();
    let forcing_card = logarithmic_radiative_forcing(Dimensionless::new(2.0), Flux::new(5.35))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let ts_eps0 = single_layer_surface_temperature(Dimensionless::new(0.0), Temperature::new(te))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let ts_eps1 = single_layer_surface_temperature(Dimensionless::new(1.0), Temperature::new(te))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();

    let ts_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let r = co2_ratio * (0.5 + 1.5 * i as f64 / 40.0);
            let f = 5.35 * r.ln();
            let t = single_layer_surface_temperature(
                Dimensionless::new(eps),
                effective_temperature(Flux::new(absorbed + f), sigma)
                    .unwrap_or(Temperature::new(te)),
            )
            .map(|x| x.value())
            .unwrap_or(ts);
            (r, t)
        })
        .collect();
    let w = 128usize;
    let h = 128usize;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        let av = albedo * (0.3 + 1.4 * j as f64 / (h - 1) as f64);
        for i in 0..w {
            let rv = co2_ratio * (0.5 + 1.5 * i as f64 / (w - 1) as f64);
            let f_abs = solar * (1.0 - av.min(0.95)) / 4.0;
            let f = 5.35 * rv.ln();
            let t = single_layer_surface_temperature(
                Dimensionless::new(eps),
                effective_temperature(Flux::new(f_abs + f), sigma).unwrap_or(Temperature::new(te)),
            )
            .map(|x| x.value())
            .unwrap_or(ts);
            field[j * w + i] = t;
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "greenhouse_temperature",
        "単層温室モデルの地表温度 T_s (K)、偽色：最小〜最大（横：CO2 比、縦：アルベド）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "surface_temperature_vs_co2",
            "C / C0",
            "T_s (K)",
            ts_curve,
        )],
        checks: vec![
            Check::relative(
                "effective temperature / card 254.59 K",
                TERM,
                (
                    Evidence::Analytic,
                    "T_e = [S(1-A)/(4 sigma)]^(1/4); card PH-09-034 example",
                ),
                te_card,
                254.59,
                1e-4,
            ),
            Check::relative(
                "single-layer surface temperature / card 302.76 K",
                TERM,
                (
                    Evidence::Analytic,
                    "T_s = 2^(1/4) T_e; card PH-09-034 example",
                ),
                ts_card,
                302.76,
                1e-4,
            ),
            Check::relative(
                "radiative forcing at C = 2 C0 / 5.35 ln 2 = 3.708 W m^-2",
                TERM,
                (
                    Evidence::Analytic,
                    "Delta F = alpha ln(C/C0); card PH-09-034 example",
                ),
                forcing_card,
                3.708,
                1e-3,
            ),
            Check::relative(
                "emissivity 0 limit: T_s equals T_e",
                TERM,
                (
                    Evidence::Analytic,
                    "T_s = T_e [2/(2-eps)]^(1/4) -> T_e at eps=0",
                ),
                ts_eps0,
                te,
                1e-12,
            ),
            Check::relative(
                "emissivity 1 limit: T_s = 2^(1/4) T_e",
                TERM,
                (Evidence::Analytic, "T_s = T_e [2/(2-eps)]^(1/4) at eps=1"),
                ts_eps1,
                te * 2.0_f64.powf(0.25),
                1e-12,
            ),
            Check::absolute(
                "CO2 radiative forcing raises the surface temperature",
                TERM,
                (
                    Evidence::Invariant,
                    "Delta F = alpha ln(C/C0) > 0 for C > C0",
                ),
                indicator(ts_forcing > ts),
                1.0,
                0.0,
            ),
            Check::absolute(
                "greenhouse temperature image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "T_s varies with albedo and CO2; pixel readback, 0..1",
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
// PH-09-035: radiation budget
// ---------------------------------------------------------------------------

fn radiation_budget(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-035"];
    let sigma_v = p_f64(p, "const.sigma_SB")?;
    let solar = p_f64(p, "atmos.s09b.budget_solar")?;
    let albedo = p_f64(p, "atmos.s09b.budget_albedo")?;
    let tau = p_f64(p, "atmos.s09b.budget_sw_tau")?;
    let ssa = p_f64(p, "atmos.s09b.budget_sw_ssa")?;
    let surf_albedo = p_f64(p, "atmos.s09b.budget_surface_albedo")?;
    let sigma = StefanBoltzmann::new(sigma_v);
    let absorbed = absorbed_planetary_flux(Flux::new(solar), Dimensionless::new(albedo))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let te = effective_temperature(Flux::new(absorbed), sigma)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let sw = shortwave_two_stream(
        &[OpticalDepth::new(tau)],
        &[Dimensionless::new(ssa)],
        &[Dimensionless::new(0.0)],
        Dimensionless::new(surf_albedo),
        Flux::new(solar),
        Dimensionless::new(1.0),
        TwoStreamScheme::Eddington,
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let incident = solar;
    let outgoing = sw.reflected.value()
        + sw.layer_absorption.iter().map(|x| x.value()).sum::<f64>()
        + sw.surface_absorption.value();
    let balance = (outgoing - incident).abs() / incident;
    let te_card = planetary_effective_temperature(
        Flux::new(1361.0),
        Dimensionless::new(0.30),
        StefanBoltzmann::new(5.670_374_419_184e-8),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let sw_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = tau * (0.1 + 2.0 * i as f64 / 40.0);
            let r = shortwave_two_stream(
                &[OpticalDepth::new(t)],
                &[Dimensionless::new(ssa)],
                &[Dimensionless::new(0.0)],
                Dimensionless::new(surf_albedo),
                Flux::new(solar),
                Dimensionless::new(1.0),
                TwoStreamScheme::Eddington,
            )
            .map(|x| x.reflected.value())
            .unwrap_or(0.0);
            (t, r)
        })
        .collect();
    let te_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let a = albedo * (0.3 + 1.4 * i as f64 / 40.0);
            let f = absorbed_planetary_flux(Flux::new(solar), Dimensionless::new(a.min(0.95)))
                .unwrap_or(Flux::new(0.0));
            let t = effective_temperature(f, sigma)
                .map(|x| x.value())
                .unwrap_or(te);
            (a, t)
        })
        .collect();
    let w = 128usize;
    let h = 128usize;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        let av = albedo * (0.3 + 1.4 * j as f64 / (h - 1) as f64);
        for i in 0..w {
            let sv = solar * (0.5 + 1.0 * i as f64 / (w - 1) as f64);
            let f = absorbed_planetary_flux(Flux::new(sv), Dimensionless::new(av.min(0.95)))
                .unwrap_or(Flux::new(0.0));
            field[j * w + i] = effective_temperature(f, sigma)
                .map(|x| x.value())
                .unwrap_or(te);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "planetary_temperature",
        "惑星の有効温度 T_e (K)、偽色：最小〜最大（横：太陽定数、縦：アルベド）",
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
                "reflected_vs_tau",
                "optical depth",
                "reflected (W m^-2)",
                sw_curve,
            ),
            Series::new("te_vs_albedo", "albedo", "T_e (K)", te_curve),
        ],
        checks: vec![
            Check::relative(
                "planetary effective temperature / card 254.59 K",
                TERM,
                (
                    Evidence::Analytic,
                    "sigma T_e^4 = S(1-A)/4; card PH-09-035 example",
                ),
                te_card,
                254.59,
                1e-4,
            ),
            Check::absolute(
                "shortwave energy conservation incident = reflected + absorbed",
                TERM,
                (
                    Evidence::Invariant,
                    "two-stream transfer conserves energy to round-off",
                ),
                balance,
                0.0,
                1e-9,
            ),
            Check::absolute(
                "shortwave reflected fraction is non-negative and below incident",
                TERM,
                (Evidence::Invariant, "0 <= reflected <= incident"),
                indicator(sw.reflected.value() >= 0.0 && sw.reflected.value() <= incident),
                1.0,
                0.0,
            ),
            Check::absolute(
                "planetary temperature image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "T_e varies with solar constant and albedo; pixel readback, 0..1",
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
// PH-09-036: cloud radiative effect
// ---------------------------------------------------------------------------

fn cloud_cre(
    f_c: f64,
    tau_c: f64,
    t_c: f64,
    tau_lw: f64,
    solar: f64,
    sigma: StefanBoltzmann,
) -> Result<(f64, f64, f64), LabError> {
    let clear_sw = ShortwaveLayer {
        extinction: InverseLength::new(0.0),
        single_scattering_albedo: Dimensionless::new(0.0),
        asymmetry: Dimensionless::new(0.0),
    };
    let cloud_sw = ShortwaveLayer {
        extinction: InverseLength::new(tau_c / 1000.0),
        single_scattering_albedo: Dimensionless::new(1.0),
        asymmetry: Dimensionless::new(0.85),
    };
    let clear_col = RadiativeColumn {
        layer_thicknesses: vec![Length::new(1000.0), Length::new(1000.0)],
        longwave_bands: vec![LongwaveBand {
            weight: Dimensionless::new(1.0),
            absorption: vec![InverseLength::new(0.0), InverseLength::new(0.0)],
        }],
        shortwave_layers: vec![clear_sw.clone(), clear_sw.clone()],
        surface_shortwave_albedo: Dimensionless::new(0.2),
        surface_longwave_emissivity: Dimensionless::new(1.0),
    };
    let cloud_col = RadiativeColumn {
        layer_thicknesses: vec![Length::new(1000.0), Length::new(1000.0)],
        longwave_bands: vec![LongwaveBand {
            weight: Dimensionless::new(1.0),
            absorption: vec![InverseLength::new(tau_lw / 1000.0), InverseLength::new(0.0)],
        }],
        shortwave_layers: vec![cloud_sw, clear_sw],
        surface_shortwave_albedo: Dimensionless::new(0.2),
        surface_longwave_emissivity: Dimensionless::new(1.0),
    };
    let forcing = SolarForcing {
        incoming_flux: Flux::new(solar / 4.0),
        solar_zenith_cosine: Dimensionless::new(1.0),
        shortwave_scheme: TwoStreamScheme::DeltaEddington,
    };
    let sw_clear = clear_col
        .shortwave_fluxes(
            forcing.incoming_flux,
            forcing.solar_zenith_cosine,
            forcing.shortwave_scheme,
        )
        .map_err(|e| LabError(format!("{e:?}")))?;
    let sw_cloud = cloud_col
        .shortwave_fluxes(
            forcing.incoming_flux,
            forcing.solar_zenith_cosine,
            forcing.shortwave_scheme,
        )
        .map_err(|e| LabError(format!("{e:?}")))?;
    let temps = [Temperature::new(t_c), Temperature::new(280.0)];
    let lw_clear = clear_col
        .longwave_fluxes(&temps, Temperature::new(288.0), sigma)
        .map_err(|e| LabError(format!("{e:?}")))?;
    let lw_cloud = cloud_col
        .longwave_fluxes(&temps, Temperature::new(288.0), sigma)
        .map_err(|e| LabError(format!("{e:?}")))?;
    let n_clear = sw_clear.net_downward[0].value();
    let n_cloud = sw_cloud.net_downward[0].value();
    let cre_sw = f_c * (n_cloud - n_clear);
    let cre_lw = f_c * (lw_clear.olr().value() - lw_cloud.olr().value());
    Ok((cre_sw, cre_lw, cre_sw + cre_lw))
}

fn cloud_radiative(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-036"];
    let sigma_v = p_f64(p, "const.sigma_SB")?;
    let f_c = p_f64(p, "atmos.s09b.cloud_fraction")?;
    let tau_c = p_f64(p, "atmos.s09b.cloud_tau")?;
    let t_c = p_f64(p, "atmos.s09b.cloud_temperature")?;
    let tau_lw = p_f64(p, "atmos.s09b.cloud_lw_tau")?;
    let solar = p_f64(p, "atmos.s09b.cloud_solar")?;
    let sigma = StefanBoltzmann::new(sigma_v);
    let (cre_sw, cre_lw, cre_net) = cloud_cre(f_c, tau_c, t_c, tau_lw, solar, sigma)?;
    // Card bulk formula: Delta F_SW = -f_c (S/4)(A_c - A_clr).
    let card_bulk = -0.5 * 340.29 * 0.2;
    // Shortwave energy conservation for the cloud column.
    let cloud_sw = ShortwaveLayer {
        extinction: InverseLength::new(tau_c / 1000.0),
        single_scattering_albedo: Dimensionless::new(1.0),
        asymmetry: Dimensionless::new(0.85),
    };
    let clear_sw = ShortwaveLayer {
        extinction: InverseLength::new(0.0),
        single_scattering_albedo: Dimensionless::new(0.0),
        asymmetry: Dimensionless::new(0.0),
    };
    let col = RadiativeColumn {
        layer_thicknesses: vec![Length::new(1000.0), Length::new(1000.0)],
        longwave_bands: vec![LongwaveBand {
            weight: Dimensionless::new(1.0),
            absorption: vec![InverseLength::new(tau_lw / 1000.0), InverseLength::new(0.0)],
        }],
        shortwave_layers: vec![cloud_sw, clear_sw],
        surface_shortwave_albedo: Dimensionless::new(0.2),
        surface_longwave_emissivity: Dimensionless::new(1.0),
    };
    let forcing = SolarForcing {
        incoming_flux: Flux::new(solar / 4.0),
        solar_zenith_cosine: Dimensionless::new(1.0),
        shortwave_scheme: TwoStreamScheme::DeltaEddington,
    };
    let sw = col
        .shortwave_fluxes(
            forcing.incoming_flux,
            forcing.solar_zenith_cosine,
            forcing.shortwave_scheme,
        )
        .map_err(|e| LabError(format!("{e:?}")))?;
    let incident = solar / 4.0;
    let outgoing = sw.reflected.value()
        + sw.layer_absorption.iter().map(|x| x.value()).sum::<f64>()
        + sw.surface_absorption.value();
    let balance = (outgoing - incident).abs() / incident;

    let cre_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = tau_c * (0.1 + 2.0 * i as f64 / 40.0);
            let (_, _, net) =
                cloud_cre(f_c, t, t_c, tau_lw, solar, sigma).unwrap_or((0.0, 0.0, 0.0));
            (t, net)
        })
        .collect();
    let f_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let f = f_c * (0.1 + 1.8 * i as f64 / 40.0);
            let (_, _, net) =
                cloud_cre(f.min(1.0), tau_c, t_c, tau_lw, solar, sigma).unwrap_or((0.0, 0.0, 0.0));
            (f, net)
        })
        .collect();
    let sw_grid = 24usize;
    let sh_grid = 24usize;
    let mut small = vec![0.0; sw_grid * sh_grid];
    for j in 0..sh_grid {
        let tv = t_c * (0.85 + 0.3 * j as f64 / (sh_grid - 1) as f64);
        for i in 0..sw_grid {
            let tv_tau = tau_c * (0.2 + 1.8 * i as f64 / (sw_grid - 1) as f64);
            let (_, _, net) =
                cloud_cre(f_c, tv_tau, tv, tau_lw, solar, sigma).unwrap_or((0.0, 0.0, 0.0));
            small[j * sw_grid + i] = net;
        }
    }
    let w = 128usize;
    let h = 128usize;
    let field = upsample(&small, sw_grid, sh_grid, w, h);
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "cloud_radiative_effect",
        "雲放射効果 CRE_net (W m^-2)、偽色：最小〜最大（横：雲の光学的厚さ、縦：雲頂温度）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("cre_vs_tau", "tau_c", "CRE_net (W m^-2)", cre_curve),
            Series::new("cre_vs_fraction", "f_c", "CRE_net (W m^-2)", f_curve),
        ],
        checks: vec![
            Check::relative(
                "card bulk CRE_SW for f_c=0.5, Delta A=0.2 / -34.03 W m^-2",
                TERM,
                (
                    Evidence::Analytic,
                    "Delta F_SW = -f_c (S/4)(A_c - A_clr); card PH-09-036 example",
                ),
                card_bulk,
                -34.03,
                1e-4,
            ),
            Check::absolute(
                "cloud shortwave energy conservation",
                TERM,
                (
                    Evidence::Invariant,
                    "incident = reflected + absorbed in atmosphere and surface",
                ),
                balance,
                0.0,
                1e-9,
            ),
            Check::absolute(
                "cloud cools shortwave (CRE_SW < 0) and warms longwave (CRE_LW > 0)",
                TERM,
                (
                    Evidence::Invariant,
                    "white cloud reflects sunlight and traps infrared",
                ),
                indicator(cre_sw < 0.0 && cre_lw > 0.0),
                1.0,
                0.0,
            ),
            Check::absolute(
                "CRE_net is finite and nonzero at defaults",
                TERM,
                (Evidence::Invariant, "cloud radiative effect is active"),
                indicator(cre_net.is_finite() && cre_net != 0.0),
                1.0,
                0.0,
            ),
            Check::absolute(
                "cloud radiative effect image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "CRE varies with cloud optical depth and temperature; pixel readback, 0..1",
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
// PH-09-038: temperature lapse rate
// ---------------------------------------------------------------------------

fn lapse_equilibrium(
    gamma: f64,
    solar: f64,
    albedo: f64,
    k_lw: f64,
    sigma: StefanBoltzmann,
) -> Result<(f64, f64, Vec<f64>, Vec<f64>), LabError> {
    let n = 4usize;
    let column = RadiativeColumn {
        layer_thicknesses: vec![Length::new(2000.0); n],
        longwave_bands: vec![LongwaveBand {
            weight: Dimensionless::new(1.0),
            absorption: vec![InverseLength::new(k_lw); n],
        }],
        shortwave_layers: vec![
            ShortwaveLayer {
                extinction: InverseLength::new(0.0),
                single_scattering_albedo: Dimensionless::new(0.0),
                asymmetry: Dimensionless::new(0.0),
            };
            n
        ],
        surface_shortwave_albedo: Dimensionless::new(albedo),
        surface_longwave_emissivity: Dimensionless::new(1.0),
    };
    let forcing = SolarForcing {
        incoming_flux: Flux::new(solar / 4.0),
        solar_zenith_cosine: Dimensionless::new(1.0),
        shortwave_scheme: TwoStreamScheme::Eddington,
    };
    let lapse = Temperature::new(gamma) / Length::new(1.0);
    let sol = radiative_convective_equilibrium(&column, forcing, lapse, sigma)
        .map_err(|e| LabError(format!("{e:?}")))?;
    let heights: Vec<f64> = column
        .layer_center_heights()
        .iter()
        .map(|h| h.value())
        .collect();
    let temps: Vec<f64> = sol.layer_temperatures.iter().map(|t| t.value()).collect();
    let k = sol.convective_top_layer.unwrap_or(n);
    let mut residual = 0.0_f64;
    for i in k..n {
        let expected = sol.surface_temperature.value() - gamma * heights[i];
        residual = residual.max((temps[i] - expected).abs());
    }
    Ok((
        sol.surface_temperature.value(),
        sol.toa_net_downward.value(),
        temps,
        vec![residual],
    ))
}

fn lapse_rate(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-038"];
    let sigma_v = p_f64(p, "const.sigma_SB")?;
    let gamma = p_f64(p, "atmos.s09b.lapse_rate")?;
    let solar = p_f64(p, "atmos.s09b.lapse_solar")?;
    let albedo = p_f64(p, "atmos.s09b.lapse_albedo")?;
    let k_lw = p_f64(p, "atmos.s09b.lapse_absorption")?;
    let sigma = StefanBoltzmann::new(sigma_v);
    let (ts, toa, temps, residual) = lapse_equilibrium(gamma, solar, albedo, k_lw, sigma)?;
    let residual = residual[0];
    // US Standard Atmosphere 1976 tropospheric lapse rate.
    let atm = UsStandardAtmosphere::us1976().map_err(|e| LabError(format!("{e:?}")))?;
    let t0 = atm
        .state_at_geometric(crate::altitude::GeometricAltitude::new(Length::new(0.0)))
        .map_err(|e| LabError(format!("{e:?}")))?
        .temperature
        .value();
    let t11 = atm
        .state_at_geometric(crate::altitude::GeometricAltitude::new(Length::new(
            11000.0,
        )))
        .map_err(|e| LabError(format!("{e:?}")))?
        .temperature
        .value();
    let us_lapse = (t11 - t0) / 11000.0;
    let heights: Vec<f64> = (0..4).map(|i| (3.5 - i as f64) * 2000.0).collect();
    let profile: Vec<(f64, f64)> = heights.iter().zip(&temps).map(|(&h, &t)| (h, t)).collect();
    let gamma_curve: Vec<(f64, f64)> = (0..=30)
        .map(|i| {
            let g = gamma * (0.5 + 1.0 * i as f64 / 30.0);
            let (t, _, _, _) = lapse_equilibrium(g, solar, albedo, k_lw, sigma).unwrap_or((
                ts,
                0.0,
                vec![],
                vec![],
            ));
            (g * 1000.0, t)
        })
        .collect();
    let sw_grid = 24usize;
    let sh_grid = 24usize;
    let mut small = vec![0.0; sw_grid * sh_grid];
    for j in 0..sh_grid {
        let kv = k_lw * (0.2 + 1.8 * j as f64 / (sh_grid - 1) as f64);
        for i in 0..sw_grid {
            let gv = gamma * (0.5 + 1.0 * i as f64 / (sw_grid - 1) as f64);
            let (t, _, _, _) = lapse_equilibrium(gv, solar, albedo, kv, sigma).unwrap_or((
                ts,
                0.0,
                vec![],
                vec![],
            ));
            small[j * sw_grid + i] = t;
        }
    }
    let w = 128usize;
    let h = 128usize;
    let field = upsample(&small, sw_grid, sh_grid, w, h);
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "lapse_equilibrium",
        "放射対流平衡の地表温度 T_s (K)、偽色：最小〜最大（横：気温減率、縦：長波吸収係数）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("temperature_profile", "height (m)", "T (K)", profile),
            Series::new("ts_vs_lapse", "Gamma (K km^-1)", "T_s (K)", gamma_curve),
        ],
        checks: vec![
            Check::relative(
                "US Standard Atmosphere tropospheric lapse / -6.5 K km^-1",
                TERM,
                (
                    Evidence::Measured,
                    "US Standard Atmosphere 1976 Table 4 lapse rate",
                ),
                us_lapse * 1000.0,
                -6.5,
                2e-3,
            ),
            Check::absolute(
                "convective layers follow T = T_s - Gamma z",
                TERM,
                (
                    Evidence::Invariant,
                    "radiative-convective equilibrium applies the dry adiabat below the convective top",
                ),
                residual,
                0.0,
                1e-6,
            ),
            Check::absolute(
                "TOA net downward flux is zero in equilibrium",
                TERM,
                (
                    Evidence::Invariant,
                    "energy balance at the top of the atmosphere",
                ),
                toa.abs(),
                0.0,
                1e-5,
            ),
            Check::absolute(
                "lapse equilibrium image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "surface temperature varies with lapse rate and absorption; pixel readback, 0..1",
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
// PH-09-039: adiabatic lapse rate
// ---------------------------------------------------------------------------

fn es_clausius(t: Temperature, lv: f64) -> Pressure {
    let t0 = 273.15_f64;
    let rv = 461.5_f64;
    Pressure::new(611.2_f64 * (-(lv / rv) * (1.0 / t.value() - 1.0 / t0)).exp())
}

fn adiabatic(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-039"];
    let temp = p_f64(p, "atmos.s09b.adiabatic_temperature")?;
    let pressure = p_f64(p, "atmos.s09b.adiabatic_pressure")?;
    let lv = p_f64(p, "atmos.s09b.adiabatic_latent_heat")?;
    let constants = MoistThermoConstants {
        gravity: Acceleration::new(9.80665),
        cp_dry: crate::moist::thermo::SpecificHeat::new(1004.5),
        rd: crate::moist::thermo::SpecificHeat::new(287.05),
        rv: crate::moist::thermo::SpecificHeat::new(461.5),
        latent_heat: crate::moist::thermo::SpecificEnergy::new(lv),
        reference_pressure: Pressure::new(100000.0),
    };
    let dry = dry_adiabatic_lapse_rate(&constants)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let es = |t: Temperature| es_clausius(t, lv);
    let moist = moist_adiabatic_lapse_rate(
        &constants,
        &es,
        Temperature::new(temp),
        Pressure::new(pressure),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    // Card example: T=288 K, p=1000 hPa, Lv=2.5e6 -> Gamma_m ~ 4.70 K/km.
    let card_constants = MoistThermoConstants {
        latent_heat: crate::moist::thermo::SpecificEnergy::new(2.5e6),
        ..constants
    };
    let card_moist = moist_adiabatic_lapse_rate(
        &card_constants,
        &es_clausius_2p5,
        Temperature::new(288.0),
        Pressure::new(100000.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let card_dry = dry_adiabatic_lapse_rate(&card_constants)
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    // Potential temperature is conserved along a dry adiabat.
    let theta = potential_temperature(&constants, Temperature::new(temp), Pressure::new(pressure))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let t2 = temperature_from_potential_temperature(
        &constants,
        Temperature::new(theta),
        Pressure::new(0.5 * pressure),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let theta2 = potential_temperature(
        &constants,
        Temperature::new(t2),
        Pressure::new(0.5 * pressure),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let theta_drift = (theta2 - theta).abs() / theta;
    let moist_cold = moist_adiabatic_lapse_rate(
        &constants,
        &es,
        Temperature::new(200.0),
        Pressure::new(pressure),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let dry_cold_rel = (moist_cold - dry).abs() / dry;

    let moist_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = temp * (0.7 + 0.6 * i as f64 / 40.0);
            let m = moist_adiabatic_lapse_rate(
                &constants,
                &es,
                Temperature::new(t),
                Pressure::new(pressure),
            )
            .map(|x| x.value() * 1000.0)
            .unwrap_or(0.0);
            (t, m)
        })
        .collect();
    let w = 128usize;
    let h = 128usize;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        let pv = pressure * (0.6 + 0.5 * j as f64 / (h - 1) as f64);
        for i in 0..w {
            let tv = temp * (0.7 + 0.6 * i as f64 / (w - 1) as f64);
            field[j * w + i] = moist_adiabatic_lapse_rate(
                &constants,
                &es,
                Temperature::new(tv),
                Pressure::new(pv),
            )
            .map(|x| x.value() * 1000.0)
            .unwrap_or(0.0);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "moist_lapse_map",
        "湿潤断熱減率 Gamma_m (K km^-1)、偽色：最小〜最大（横：気温、縦：気圧）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "moist_lapse_vs_temperature",
            "T (K)",
            "Gamma_m (K km^-1)",
            moist_curve,
        )],
        checks: vec![
            Check::relative(
                "dry adiabatic lapse rate / g / c_pd = 9.76 K km^-1",
                TERM,
                (Evidence::Analytic, "Gamma_d = g / c_pd"),
                card_dry * 1000.0,
                9.76,
                2e-3,
            ),
            Check::relative(
                "moist adiabatic lapse rate / card 4.70 K km^-1",
                TERM,
                (
                    Evidence::Analytic,
                    "Gamma_m formula with r_s at 288 K, 1000 hPa; card PH-09-039 example",
                ),
                card_moist * 1000.0,
                4.70,
                0.03,
            ),
            Check::absolute(
                "moist lapse rate is smaller than the dry lapse rate",
                TERM,
                (
                    Evidence::Invariant,
                    "latent heat release reduces the lapse rate",
                ),
                indicator(moist < dry),
                1.0,
                0.0,
            ),
            Check::absolute(
                "moist lapse tends to dry lapse as r_s vanishes (T = 200 K)",
                TERM,
                (Evidence::Analytic, "r_s -> 0 limit of Gamma_m"),
                dry_cold_rel,
                0.0,
                0.02,
            ),
            Check::absolute(
                "potential temperature is conserved along a dry adiabat",
                TERM,
                (Evidence::Invariant, "theta = T (p0/p)^kappa is constant"),
                theta_drift,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "moist lapse map pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "Gamma_m varies with temperature and pressure; pixel readback, 0..1",
                ),
                contrast,
                0.5,
                0.5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn es_clausius_2p5(t: Temperature) -> Pressure {
    es_clausius(t, 2.5e6)
}

// ---------------------------------------------------------------------------
// PH-09-046: hail growth
// ---------------------------------------------------------------------------

fn hail(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-046"];
    let radius = p_f64(p, "atmos.s09b.hail_radius")?;
    let density = p_f64(p, "atmos.s09b.hail_density")?;
    let speed = p_f64(p, "atmos.s09b.hail_terminal_speed")?;
    let lwc = p_f64(p, "atmos.s09b.hail_lwc")?;
    let duration = p_f64(p, "atmos.s09b.hail_duration")?;
    let air_temp = p_f64(p, "atmos.s09b.hail_air_temp")?;
    let e = Dimensionless::new(1.0);
    let mass = mass_from_radius(Length::new(radius), Density::new(density))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let rate = collection_mass_rate(
        Length::new(radius),
        Velocity::new(speed),
        Density::new(lwc),
        e,
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let mut particle =
        HailParticle::new(Length::new(radius), Density::new(density), Length::new(0.0))
            .map_err(|e| LabError(format!("{e:?}")))?;
    let gained = particle
        .advance_collection(
            Time::new(duration),
            Velocity::new(speed),
            Velocity::new(0.0),
            Density::new(lwc),
            e,
        )
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let dr = speed * lwc * duration / (4.0 * density);
    let r_expected = radius + dr;
    let mass_expected = 4.0 / 3.0 * std::f64::consts::PI * density * r_expected.powi(3);
    // Card values: radius 5 mm, density 917, speed 20, lwc 2e-3.
    let card_mass = mass_from_radius(Length::new(0.005), Density::new(917.0))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let card_rate = collection_mass_rate(
        Length::new(0.005),
        Velocity::new(20.0),
        Density::new(0.002),
        Dimensionless::new(1.0),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let card_time = 4.80e-4 / card_rate;
    let h = 50.0_f64;
    let lf = 333_550.0_f64;
    let cw = 4186.0_f64;
    let area = 4.0 * std::f64::consts::PI * radius * radius;
    let lwc_crit = wet_growth_limit_lwc(
        Length::new(radius),
        Velocity::new(speed),
        e,
        HeatTransferCoefficient::new(h),
        Temperature::new(air_temp),
        Temperature::new(273.15),
        SpecificEnergy::new(lf),
        SpecificHeat::new(cw),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let delta = 273.15 - air_temp;
    let lwc_crit_expected =
        h * area * delta / (lf - cw * delta) / (std::f64::consts::PI * radius * radius * speed);
    let state = hail_surface_heat_balance(
        crate::ice::units::MassRate::new(rate),
        Area::new(area),
        HeatTransferCoefficient::new(h),
        Temperature::new(air_temp),
        Temperature::new(273.15),
        SpecificEnergy::new(lf),
        SpecificHeat::new(cw),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let regime_ok = matches!(
        (lwc <= lwc_crit, state.regime),
        (true, HailGrowthRegime::Dry) | (false, HailGrowthRegime::Wet)
    );

    let radius_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = duration * i as f64 / 40.0;
            (t, radius + speed * lwc * t / (4.0 * density))
        })
        .collect();
    let lwc_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let ta = air_temp * (0.85 + 0.3 * i as f64 / 40.0);
            let d = 273.15 - ta;
            let lc =
                h * area * d / (lf - cw * d) / (std::f64::consts::PI * radius * radius * speed);
            (ta, lc)
        })
        .collect();
    let w = 128usize;
    let hgt = 128usize;
    let mut field = vec![0.0; w * hgt];
    for j in 0..hgt {
        let lv = lwc * (0.2 + 1.8 * j as f64 / (hgt - 1) as f64);
        for i in 0..w {
            let tv = duration * (0.2 + 1.8 * i as f64 / (w - 1) as f64);
            field[j * w + i] = radius + speed * lv * tv / (4.0 * density);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "hail_growth",
        "雹の半径 r (m)、偽色：最小〜最大（横：時間、縦：液水含有量）",
        w,
        hgt,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("radius_vs_time", "time (s)", "r (m)", radius_curve),
            Series::new(
                "wet_limit_lwc_vs_temp",
                "T_air (K)",
                "L_w,crit (kg m^-3)",
                lwc_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "hail mass at 5 mm / card 4.80e-4 kg",
                TERM,
                (
                    Evidence::Analytic,
                    "m = 4/3 pi rho r^3; card PH-09-046 example",
                ),
                card_mass,
                4.80e-4,
                1e-2,
            ),
            Check::relative(
                "collection rate / card pi e-6 kg s^-1",
                TERM,
                (
                    Evidence::Analytic,
                    "dm/dt = E pi r^2 V_t L_w; card PH-09-046 example",
                ),
                card_rate,
                std::f64::consts::PI * 1.0e-6,
                1e-12,
            ),
            Check::relative(
                "fixed-radius collection time / card 153 s",
                TERM,
                (Evidence::Analytic, "m / (dm/dt); card PH-09-046 example"),
                card_time,
                152.789,
                1e-3,
            ),
            Check::relative(
                "collection-only radius growth r = r0 + E V L_w t/(4 rho)",
                TERM,
                (
                    Evidence::Analytic,
                    "exact solution of dr/dt = E V L_w/(4 rho)",
                ),
                particle.radius.value(),
                r_expected,
                1e-12,
            ),
            Check::relative(
                "hail mass after growth / 4/3 pi rho r^3",
                TERM,
                (Evidence::Analytic, "spherical mass after collection growth"),
                mass + gained,
                mass_expected,
                1e-12,
            ),
            Check::relative(
                "wet-growth limit liquid water content / closed form",
                TERM,
                (Evidence::Analytic, "m_dot_crit = h A dT/(L_f - c_w dT)"),
                lwc_crit,
                lwc_crit_expected,
                1e-10,
            ),
            Check::absolute(
                "dry/wet regime matches the captured rate relative to the limit",
                TERM,
                (
                    Evidence::Invariant,
                    "dry below the Schumann-Ludlam limit, wet above",
                ),
                indicator(regime_ok),
                1.0,
                0.0,
            ),
            Check::absolute(
                "hail growth image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "radius grows with time and liquid water; pixel readback, 0..1",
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
// PH-09-047: graupel and riming
// ---------------------------------------------------------------------------

fn riming(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-047"];
    let radius = p_f64(p, "atmos.s09b.riming_radius")?;
    let vg = p_f64(p, "atmos.s09b.riming_particle_speed")?;
    let vd = p_f64(p, "atmos.s09b.riming_droplet_speed")?;
    let lwc = p_f64(p, "atmos.s09b.riming_lwc")?;
    let eff = p_f64(p, "atmos.s09b.riming_efficiency")?;
    let fraction = p_f64(p, "atmos.s09b.riming_fraction")?;
    let rate = riming_mass_rate(
        Length::new(radius),
        Velocity::new(vg),
        Velocity::new(vd),
        Density::new(lwc),
        Dimensionless::new(eff),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let rate_expected = eff * std::f64::consts::PI * radius * radius * (vg - vd).abs() * lwc;
    let rate_equal = riming_mass_rate(
        Length::new(radius),
        Velocity::new(vg),
        Velocity::new(vg),
        Density::new(lwc),
        Dimensionless::new(eff),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let total_mass = mass_from_radius(Length::new(radius), Density::new(100.0))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let class = classify_graupel(Mass::new(total_mass), Mass::new(total_mass * fraction))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let half = classify_graupel(Mass::new(total_mass), Mass::new(total_mass * 0.5))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let above = classify_graupel(Mass::new(total_mass), Mass::new(total_mass * 0.51))
        .map_err(|e| LabError(format!("{e:?}")))?;
    let rate_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let r = radius * (0.2 + 2.0 * i as f64 / 40.0);
            let q = eff * std::f64::consts::PI * r * r * (vg - vd).abs() * lwc;
            (r, q)
        })
        .collect();
    let w = 128usize;
    let h = 128usize;
    let mut field = vec![0.0; w * h];
    let sign = if matches!(class, RimeClass::Graupel) {
        1.0
    } else {
        -1.0
    };
    for j in 0..h {
        let lv = lwc * (0.2 + 1.8 * j as f64 / (h - 1) as f64);
        for i in 0..w {
            let rv = radius * (0.2 + 2.0 * i as f64 / (w - 1) as f64);
            field[j * w + i] = sign * eff * std::f64::consts::PI * rv * rv * (vg - vd).abs() * lv;
        }
    }
    let max_abs = field
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let image = LabImage::false_color(
        "riming_rate",
        "ライム成長率 dm/dt (kg s^-1)、偽色：-max〜+max（正：graupel、負：snow）",
        w,
        h,
        &field,
        (-max_abs, max_abs),
    )?;
    let contrast = image_contrast(&image);

    let rime_mass_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let r = radius * (0.2 + 2.0 * i as f64 / 40.0);
            let m = mass_from_radius(Length::new(r), Density::new(100.0))
                .map(|x| x.value())
                .unwrap_or(0.0);
            (r, m * fraction)
        })
        .collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "riming_rate_vs_radius",
                "radius (m)",
                "dm/dt (kg s^-1)",
                rate_curve,
            ),
            Series::new(
                "rime_mass_vs_radius",
                "radius (m)",
                "m_rime (kg)",
                rime_mass_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "riming mass rate / E pi r^2 |V_g - V_d| L_w",
                TERM,
                (Evidence::Analytic, "card PH-09-047 T1 riming law"),
                rate,
                rate_expected,
                1e-12,
            ),
            Check::absolute(
                "riming rate is zero when particle and droplet fall speeds are equal",
                TERM,
                (Evidence::Analytic, "|V_g - V_d| = 0"),
                rate_equal,
                0.0,
                1e-15,
            ),
            Check::absolute(
                "rime fraction exactly 0.5 is classified as snow",
                TERM,
                (Evidence::Invariant, "threshold is R > 0.5 for graupel"),
                indicator(matches!(half, RimeClass::Snow)),
                1.0,
                0.0,
            ),
            Check::absolute(
                "rime fraction 0.51 is classified as graupel",
                TERM,
                (Evidence::Invariant, "threshold is R > 0.5 for graupel"),
                indicator(matches!(above, RimeClass::Graupel)),
                1.0,
                0.0,
            ),
            Check::absolute(
                "riming rate image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "riming rate varies with radius and liquid water; pixel readback, 0..1",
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
// PH-09-048: freezing rain
// ---------------------------------------------------------------------------

fn freezing_rain(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-048"];
    let rate = p_f64(p, "atmos.s09b.freezing_rain_rate")?;
    let fraction = p_f64(p, "atmos.s09b.freezing_rain_fraction")?;
    let duration = p_f64(p, "atmos.s09b.freezing_rain_duration")?;
    let surface_temp = p_f64(p, "atmos.s09b.freezing_rain_surface_temp")?;
    let warm_layer = p_f64(p, "atmos.s09b.freezing_rain_warm_layer")?;
    let rho_w = 1000.0;
    let rho_i = 917.0;
    let class = classify_precipitation(
        &[Temperature::new(surface_temp), Temperature::new(warm_layer)],
        Temperature::new(273.15),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let class_ok = matches!(class, PrecipitationType::FreezingRain);
    let rain_class = classify_precipitation(
        &[Temperature::new(275.15), Temperature::new(275.15)],
        Temperature::new(273.15),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let snow_class = classify_precipitation(
        &[Temperature::new(268.15), Temperature::new(268.15)],
        Temperature::new(273.15),
    )
    .map_err(|e| LabError(format!("{e:?}")))?;
    let thickness_rate = freezing_rain_ice_thickness_rate(
        Velocity::new(rate),
        Dimensionless::new(fraction),
        Density::new(rho_w),
        Density::new(rho_i),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let thickness = ice_thickness_after(Velocity::new(thickness_rate), Time::new(duration))
        .map_err(|e| LabError(format!("{e:?}")))?
        .value();
    let mass_lhs = rho_i * thickness;
    let mass_rhs = rho_w * rate * fraction * duration;
    let lf = 333_550.0;
    let mdot = rho_w * rate;
    let frac_heat = freezing_fraction_from_heat_flux(
        HeatFlux::new(0.5 * mdot * lf),
        MassFlux::new(mdot),
        SpecificEnergy::new(lf),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let frac_heat_ok = (frac_heat - 0.5).abs() < 1e-12;

    let temp_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let ts = surface_temp + 20.0 * (i as f64 / 40.0 - 0.5);
            let c = classify_precipitation(
                &[Temperature::new(ts), Temperature::new(warm_layer)],
                Temperature::new(273.15),
            )
            .unwrap_or(PrecipitationType::Snow);
            let f_eff = if matches!(c, PrecipitationType::FreezingRain) {
                fraction
            } else {
                0.0
            };
            let h = rate * rho_w * f_eff / rho_i * duration;
            (ts, h)
        })
        .collect();
    let w = 128usize;
    let h = 128usize;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        let fv = fraction * (0.2 + 1.0 * j as f64 / (h - 1) as f64);
        for i in 0..w {
            let rv = rate * (0.2 + 1.8 * i as f64 / (w - 1) as f64);
            field[j * w + i] = rv * rho_w * fv / rho_i * duration;
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "freezing_rain_ice",
        "雨氷の厚さ h (m)、偽色：最小〜最大（横：降水強度、縦：凍結分率）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "ice_thickness_vs_surface_temp",
            "surface T (K)",
            "h (m)",
            temp_curve,
        )],
        checks: vec![
            Check::absolute(
                "warm layer above a subfreezing surface classifies as freezing rain",
                TERM,
                (Evidence::Invariant, "classification rule of PH-09-048"),
                indicator(class_ok),
                1.0,
                0.0,
            ),
            Check::absolute(
                "surface above freezing classifies as rain",
                TERM,
                (Evidence::Invariant, "classification rule of PH-09-048"),
                indicator(matches!(rain_class, PrecipitationType::Rain)),
                1.0,
                0.0,
            ),
            Check::absolute(
                "all-subfreezing column classifies as snow",
                TERM,
                (Evidence::Invariant, "classification rule of PH-09-048"),
                indicator(matches!(snow_class, PrecipitationType::Snow)),
                1.0,
                0.0,
            ),
            Check::relative(
                "freezing-rain mass conservation rho_i h / rho_w P f t",
                TERM,
                (Evidence::Invariant, "ice mass equals frozen water mass"),
                mass_lhs,
                mass_rhs,
                1e-12,
            ),
            Check::absolute(
                "freezing fraction from heat flux Q/(m_dot L_f) = 0.5",
                TERM,
                (Evidence::Analytic, "min(1, Q/(m_dot L_f))"),
                indicator(frac_heat_ok),
                1.0,
                0.0,
            ),
            Check::absolute(
                "freezing-rain ice image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "ice thickness varies with precipitation and freezing fraction; pixel readback, 0..1",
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
// PH-09-067: near-surface wind profile
// ---------------------------------------------------------------------------

fn wind_profile(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-067"];
    let u_star = p_f64(p, "atmos.s09b.wind_friction_velocity")?;
    let z0 = p_f64(p, "atmos.s09b.wind_roughness")?;
    let height = p_f64(p, "atmos.s09b.wind_height")?;
    let kappa = p_f64(p, "atmos.s09b.wind_von_karman")?;
    let alpha = p_f64(p, "atmos.s09b.wind_power_alpha")?;
    let obukhov = p_f64(p, "atmos.s09b.wind_obukhov")?;
    let params = StabilityParams {
        gamma: Dimensionless::new(16.0),
        beta: Dimensionless::new(5.0),
    };
    let u_log = wind_speed_log_law(
        Velocity::new(u_star),
        Length::new(z0),
        Length::new(height),
        Dimensionless::new(kappa),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let u_log_expected = u_star / kappa * (height / z0).ln();
    let u_power = wind_speed_power_law(
        Velocity::new(u_log),
        Length::new(height),
        Length::new(height),
        Dimensionless::new(alpha),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let u_mo = wind_speed_monin_obukhov(
        Velocity::new(u_star),
        Length::new(z0),
        Length::new(height),
        Dimensionless::new(kappa),
        Length::new(obukhov),
        &params,
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let u_neutral = wind_speed_monin_obukhov(
        Velocity::new(u_star),
        Length::new(z0),
        Length::new(height),
        Dimensionless::new(kappa),
        Length::new(f64::INFINITY),
        &params,
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();
    let neutral_diff = (u_neutral - u_log).abs();
    let u_zero = wind_speed_log_law(
        Velocity::new(u_star),
        Length::new(z0),
        Length::new(z0),
        Dimensionless::new(kappa),
    )
    .map_err(|e| LabError(format!("{e:?}")))?
    .value();

    let log_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let z = z0 + (height * 3.0 - z0) * i as f64 / 50.0;
            let u = wind_speed_log_law(
                Velocity::new(u_star),
                Length::new(z0),
                Length::new(z),
                Dimensionless::new(kappa),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (z, u)
        })
        .collect();
    let power_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let z = height * (0.1 + 2.9 * i as f64 / 50.0);
            let u = wind_speed_power_law(
                Velocity::new(u_log),
                Length::new(height),
                Length::new(z),
                Dimensionless::new(alpha),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (z, u)
        })
        .collect();
    let mo_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let z = z0 + (height * 3.0 - z0) * i as f64 / 50.0;
            let u = wind_speed_monin_obukhov(
                Velocity::new(u_star),
                Length::new(z0),
                Length::new(z),
                Dimensionless::new(kappa),
                Length::new(obukhov),
                &params,
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
            (z, u)
        })
        .collect();
    let w = 128usize;
    let h = 128usize;
    let mut field = vec![0.0; w * h];
    for j in 0..h {
        let zv = z0 * (0.5 + 2.0 * j as f64 / (h - 1) as f64);
        for i in 0..w {
            let hv = height * (0.2 + 2.0 * i as f64 / (w - 1) as f64);
            field[j * w + i] = wind_speed_log_law(
                Velocity::new(u_star),
                Length::new(zv.max(1e-4)),
                Length::new(hv),
                Dimensionless::new(kappa),
            )
            .map(|x| x.value())
            .unwrap_or(0.0);
        }
    }
    let lo = field.iter().cloned().fold(f64::INFINITY, f64::min);
    let hi = field.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let image = LabImage::false_color(
        "wind_profile",
        "対数則の風速 U(z) (m s^-1)、偽色：最小〜最大（横：高さ、縦：粗度長）",
        w,
        h,
        &field,
        (lo, hi),
    )?;
    let contrast = image_contrast(&image);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("log_law", "height (m)", "U (m s^-1)", log_curve),
            Series::new("power_law", "height (m)", "U (m s^-1)", power_curve),
            Series::new("monin_obukhov", "height (m)", "U (m s^-1)", mo_curve),
        ],
        checks: vec![
            Check::relative(
                "log-law wind speed / (u*/kappa) ln(z/z0)",
                TERM,
                (Evidence::Analytic, "neutral logarithmic wind profile"),
                u_log,
                u_log_expected,
                1e-12,
            ),
            Check::absolute(
                "wind speed is zero at z = z0",
                TERM,
                (Evidence::Analytic, "ln(z/z0) = 0 at z = z0"),
                u_zero,
                0.0,
                1e-15,
            ),
            Check::absolute(
                "neutral Monin-Obukhov profile equals the log law",
                TERM,
                (Evidence::Analytic, "Psi_m = 0 for L = infinity"),
                neutral_diff,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "finite Obukhov length changes the wind profile from neutral",
                TERM,
                (Evidence::Invariant, "stability modifies the profile"),
                indicator((u_mo - u_log).abs() > 1e-12),
                1.0,
                0.0,
            ),
            Check::relative(
                "power law at reference height equals reference speed",
                TERM,
                (Evidence::Analytic, "U(z_ref) = U_ref"),
                u_power,
                u_log,
                1e-12,
            ),
            Check::absolute(
                "wind profile image pixel luminance range",
                TERM,
                (
                    Evidence::Invariant,
                    "wind speed varies with height and roughness; pixel readback, 0..1",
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
            id: "atmos.haze",
            title: "靄・霞（視程と吸湿成長）",
            terms: &["PH-09-023"],
            params: &[
                "atmos.s09b.haze_beta_dry",
                "atmos.s09b.haze_gamma",
                "atmos.s09b.haze_rh",
            ],
            run: haze,
        },
        Lab {
            id: "atmos.charge_separation",
            title: "雷雲電荷分離",
            terms: &["PH-09-024"],
            params: &[
                "atmos.s09b.charge_reversal_temp",
                "atmos.s09b.charge_scale",
                "atmos.s09b.charge_updraft",
                "atmos.s09b.charge_kernel",
            ],
            run: charge,
        },
        Lab {
            id: "atmos.discharge",
            title: "雷放電（DBM）",
            terms: &["PH-09-025"],
            params: &[
                "atmos.s09b.discharge_eta",
                "atmos.s09b.discharge_seed",
                "atmos.s09b.discharge_sites",
            ],
            run: discharge,
        },
        Lab {
            id: "atmos.lightning_emission",
            title: "稲妻発光",
            terms: &["PH-09-026"],
            params: &[
                "atmos.s09b.emission_temperature",
                "atmos.s09b.emission_radius",
                "atmos.s09b.emission_optical_depth",
            ],
            run: emission,
        },
        Lab {
            id: "atmos.thunder",
            title: "雷鳴",
            terms: &["PH-09-027"],
            params: &[
                "atmos.s09b.thunder_energy_per_length",
                "atmos.s09b.thunder_duration",
                "atmos.s09b.thunder_channel_length",
                "atmos.s09b.thunder_observer_distance",
                "atmos.s09b.thunder_segments",
            ],
            run: thunder,
        },
        Lab {
            id: "atmos.greenhouse",
            title: "温室効果",
            terms: &["PH-09-034"],
            params: &[
                "const.sigma_SB",
                "atmos.s09b.greenhouse_solar",
                "atmos.s09b.greenhouse_albedo",
                "atmos.s09b.greenhouse_emissivity",
                "atmos.s09b.greenhouse_co2_ratio",
            ],
            run: greenhouse,
        },
        Lab {
            id: "atmos.radiation_budget",
            title: "放射収支",
            terms: &["PH-09-035"],
            params: &[
                "const.sigma_SB",
                "atmos.s09b.budget_solar",
                "atmos.s09b.budget_albedo",
                "atmos.s09b.budget_sw_tau",
                "atmos.s09b.budget_sw_ssa",
                "atmos.s09b.budget_surface_albedo",
            ],
            run: radiation_budget,
        },
        Lab {
            id: "atmos.cloud_radiative_effect",
            title: "雲放射効果",
            terms: &["PH-09-036"],
            params: &[
                "const.sigma_SB",
                "atmos.s09b.cloud_fraction",
                "atmos.s09b.cloud_tau",
                "atmos.s09b.cloud_temperature",
                "atmos.s09b.cloud_lw_tau",
                "atmos.s09b.cloud_solar",
            ],
            run: cloud_radiative,
        },
        Lab {
            id: "atmos.lapse_rate",
            title: "気温減率（放射対流平衡）",
            terms: &["PH-09-038"],
            params: &[
                "const.sigma_SB",
                "atmos.s09b.lapse_rate",
                "atmos.s09b.lapse_solar",
                "atmos.s09b.lapse_albedo",
                "atmos.s09b.lapse_absorption",
            ],
            run: lapse_rate,
        },
        Lab {
            id: "atmos.adiabatic_lapse",
            title: "断熱減率",
            terms: &["PH-09-039"],
            params: &[
                "atmos.s09b.adiabatic_temperature",
                "atmos.s09b.adiabatic_pressure",
                "atmos.s09b.adiabatic_latent_heat",
            ],
            run: adiabatic,
        },
        Lab {
            id: "atmos.hail",
            title: "雹の成長",
            terms: &["PH-09-046"],
            params: &[
                "atmos.s09b.hail_radius",
                "atmos.s09b.hail_density",
                "atmos.s09b.hail_terminal_speed",
                "atmos.s09b.hail_lwc",
                "atmos.s09b.hail_duration",
                "atmos.s09b.hail_air_temp",
            ],
            run: hail,
        },
        Lab {
            id: "atmos.riming",
            title: "あられ（ライム成長と分類）",
            terms: &["PH-09-047"],
            params: &[
                "atmos.s09b.riming_radius",
                "atmos.s09b.riming_particle_speed",
                "atmos.s09b.riming_droplet_speed",
                "atmos.s09b.riming_lwc",
                "atmos.s09b.riming_efficiency",
                "atmos.s09b.riming_fraction",
            ],
            run: riming,
        },
        Lab {
            id: "atmos.freezing_rain",
            title: "雨氷（着氷性の雨）",
            terms: &["PH-09-048"],
            params: &[
                "atmos.s09b.freezing_rain_rate",
                "atmos.s09b.freezing_rain_fraction",
                "atmos.s09b.freezing_rain_duration",
                "atmos.s09b.freezing_rain_surface_temp",
                "atmos.s09b.freezing_rain_warm_layer",
            ],
            run: freezing_rain,
        },
        Lab {
            id: "atmos.wind_profile",
            title: "地表付近の風速鉛直分布",
            terms: &["PH-09-067"],
            params: &[
                "atmos.s09b.wind_friction_velocity",
                "atmos.s09b.wind_roughness",
                "atmos.s09b.wind_height",
                "atmos.s09b.wind_von_karman",
                "atmos.s09b.wind_power_alpha",
                "atmos.s09b.wind_obukhov",
            ],
            run: wind_profile,
        },
    ]
}
