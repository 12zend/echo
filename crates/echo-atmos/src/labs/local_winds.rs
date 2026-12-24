//! Phenomenon labs for T-0359 (local winds, mountain waves, turbulence, moisture, urban heat).
//!
//! Terms: PH-09-004, PH-09-005, PH-09-006, PH-09-009, PH-09-011, PH-09-022, PH-09-052,
//! PH-09-053, PH-09-054, PH-09-056, PH-09-057, PH-09-066

use std::f64::consts::PI;

use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::local_winds::dew;
use crate::local_winds::dust_devil::{self, RankineVortex};
use crate::local_winds::fog;
use crate::local_winds::inversion::{self, Layer};
use crate::local_winds::mountain_wave::{self, MountainWaveSettings};
use crate::local_winds::sea_breeze::{self, SeaBreezeSettings};
use crate::local_winds::slope_wind::{self, SlopeWindSettings};
use crate::local_winds::terrain_wind;
use crate::local_winds::turbulence::{self, GustSettings};
use crate::local_winds::urban_heat::{self, SurfaceSettings, UrbanHeatSettings};
use crate::local_winds::{
    Circulation, HeatFlux, HeatTransferCoefficient, LapseRate, LiquidWaterContent,
    SurfaceHeatCapacity,
};

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "atmos.local_winds.terrain_flow",
            title: "地形の上の風・山岳波・レンズ雲",
            terms: &["PH-09-004", "PH-09-053", "PH-09-054"],
            params: &[
                "atmos.local_winds.friction_velocity",
                "atmos.local_winds.roughness_length",
                "atmos.local_winds.von_karman",
                "atmos.local_winds.wind_speed",
                "atmos.local_winds.brunt_vaisala",
                "atmos.local_winds.mountain_height",
                "atmos.local_winds.mountain_width",
                "atmos.local_winds.dew_point_depression",
            ],
            run: terrain_flow,
        },
        Lab {
            id: "atmos.local_winds.sea_breeze",
            title: "海陸風の日変化",
            terms: &["PH-09-005"],
            params: &[
                "atmos.local_winds.land_heat_capacity",
                "atmos.local_winds.sea_heat_capacity",
                "atmos.local_winds.sea_breeze_relaxation",
                "atmos.local_winds.sea_breeze_solar_flux",
                "atmos.local_winds.coriolis_parameter",
                "atmos.local_winds.sea_breeze_drag",
            ],
            run: sea_breeze_lab,
        },
        Lab {
            id: "atmos.local_winds.slope_wind",
            title: "山谷風（斜面風）の日変化",
            terms: &["PH-09-006"],
            params: &[
                "atmos.local_winds.slope_angle",
                "atmos.local_winds.slope_aspect",
                "atmos.local_winds.slope_solar_flux",
                "atmos.local_winds.slope_longwave_cooling",
                "atmos.local_winds.slope_heat_capacity",
                "atmos.local_winds.slope_relaxation",
                "atmos.local_winds.slope_drag",
                "atmos.local_winds.slope_air_temperature",
            ],
            run: slope_wind_lab,
        },
        Lab {
            id: "atmos.local_winds.turbulence_gusts",
            title: "乱気流の安定度と突風のスペクトル",
            terms: &["PH-09-009", "PH-09-066"],
            params: &[
                "atmos.local_winds.mean_wind",
                "atmos.local_winds.gust_friction_velocity",
                "atmos.local_winds.gust_height",
                "atmos.local_winds.wind_direction",
                "atmos.local_winds.wind_shear",
                "atmos.local_winds.potential_temperature_gradient",
                "atmos.local_winds.kolmogorov_constant",
            ],
            run: turbulence_gusts_lab,
        },
        Lab {
            id: "atmos.local_winds.inversion",
            title: "温度逆転と静水圧の鉛直分布",
            terms: &["PH-09-011"],
            params: &[
                "atmos.local_winds.surface_inversion_lapse",
                "atmos.local_winds.stratospheric_heating_scale",
                "atmos.local_winds.inversion_surface_temperature",
                "atmos.local_winds.inversion_surface_pressure",
            ],
            run: inversion_lab,
        },
        Lab {
            id: "atmos.local_winds.fog",
            title: "霧の消散係数・視程と Köhler 曲線",
            terms: &["PH-09-022"],
            params: &[
                "atmos.local_winds.fog_droplet_radius",
                "atmos.local_winds.fog_liquid_water_content",
                "atmos.local_winds.fog_extinction_efficiency",
                "atmos.local_winds.fog_temperature",
                "atmos.local_winds.fog_solute_b",
            ],
            run: fog_lab,
        },
        Lab {
            id: "atmos.local_winds.dew",
            title: "放射冷却・露点と露の形成",
            terms: &["PH-09-056"],
            params: &[
                "atmos.local_winds.dew_emissivity",
                "atmos.local_winds.dew_sky_temperature",
                "atmos.local_winds.dew_heat_transfer",
                "atmos.local_winds.dew_heat_capacity",
                "atmos.local_winds.dew_air_temperature",
                "atmos.local_winds.dew_relative_humidity",
                "atmos.local_winds.dew_initial_temperature",
            ],
            run: dew_lab,
        },
        Lab {
            id: "atmos.local_winds.dust_devil",
            title: "塵旋風（Rankine 渦）",
            terms: &["PH-09-052"],
            params: &[
                "atmos.local_winds.vortex_circulation",
                "atmos.local_winds.vortex_core_radius",
                "atmos.local_winds.vortex_air_density",
                "atmos.local_winds.dust_column_height",
            ],
            run: dust_devil_lab,
        },
        Lab {
            id: "atmos.local_winds.urban_heat",
            title: "都市ヒートアイランドのエネルギー収支",
            terms: &["PH-09-057"],
            params: &[
                "atmos.local_winds.urban_anthropogenic_heat",
                "atmos.local_winds.urban_albedo",
                "atmos.local_winds.building_height",
                "atmos.local_winds.urban_storage_capacity",
                "atmos.local_winds.rural_evaporative_fraction",
                "atmos.local_winds.urban_solar_flux",
            ],
            run: urban_heat_lab,
        },
    ]
}

// ---------------------------------------------------------------------------
// Small shared helpers

fn param(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

fn gravity(p: &ParamSet) -> Result<f64, LabError> {
    param(p, "env.planet.surface_gravity")
}

fn solar_spectrum(nm: f64) -> f64 {
    // Relative to the value at 550 nm.
    let shape = |nm: f64| 1.0 / (nm.powi(5) * ((1.438_776_877e7 / (nm * 5800.0)).exp() - 1.0));
    shape(nm) / shape(550.0)
}

fn make_camera(
    name: &str,
    caption: impl Into<String>,
    width: usize,
    height: usize,
    xyz: &[[f64; 3]],
) -> Result<LabImage, LabError> {
    let max_y = xyz
        .iter()
        .map(|c| c[1])
        .fold(0.0_f64, f64::max)
        // Exposed for a sunlit scene, so a dark scene stays dark.
        .max(0.7 * white_xyz()[1]);
    LabImage::from_xyz_lit(
        name,
        caption,
        width,
        height,
        xyz,
        max_y * 1.05,
        echo_lab::color::sunlight(),
    )
}

fn mix_xyz(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] * (1.0 - t) + b[0] * t,
        a[1] * (1.0 - t) + b[1] * t,
        a[2] * (1.0 - t) + b[2] * t,
    ]
}

/// Clear sky at 0.3 of a sunlit white surface at 550 nm (order of magnitude, 未照合).
fn sky_xyz() -> [f64; 3] {
    xyz_of(|nm| 0.3 * solar_spectrum(nm) * (550.0 / nm).powi(4))
}

fn white_xyz() -> [f64; 3] {
    xyz_of(solar_spectrum)
}

/// Mass extinction of silt dust, `3 Q / (4 rho a)` with Q = 2, rho = 2650 kg m^-3 and a = 20 µm.
const DUST_EXTINCTION_M2_KG: f64 = 3.0 * 2.0 / (4.0 * 2650.0 * 20.0e-6);

/// Sunlit dust with a reflectance of 0.4 at 550 nm (dry soil, 未照合).
fn dust_xyz() -> [f64; 3] {
    xyz_of(|nm| 0.4 * solar_spectrum(nm) * (nm / 550.0).powf(2.0))
}

/// Leaf with a green reflectance peak of 0.15 (未照合).
fn leaf_xyz() -> [f64; 3] {
    xyz_of(|nm| solar_spectrum(nm) * (0.04 + 0.11 * (-((nm - 550.0) / 80.0).powi(2)).exp()))
}

fn bisect<F: Fn(f64) -> f64>(mut lo: f64, mut hi: f64, f: F) -> Result<f64, LabError> {
    let mut flo = f(lo);
    let fhi = f(hi);
    if !(flo.is_finite() && fhi.is_finite()) || flo * fhi > 0.0 {
        return Err(LabError("bisection has no sign bracket".into()));
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if flo * fm <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
            flo = fm;
        }
    }
    Ok(0.5 * (lo + hi))
}

fn peak_log_coordinate<F: Fn(f64) -> f64>(mut lo: f64, mut hi: f64, f: F) -> f64 {
    // Bisection on the sign of a central-difference derivative in the log coordinate.
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let h = 1.0e-6;
        let d = (f(mid + h) - f(mid - h)) / (2.0 * h);
        if d > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn simpson_uniform(y: &[f64], h: f64) -> f64 {
    let n = y.len();
    if n < 2 {
        return 0.0;
    }
    if n % 2 == 0 {
        return trapezoid(y, h);
    }
    let mut sum = y[0] + y[n - 1];
    for (i, v) in y.iter().enumerate().take(n - 1).skip(1) {
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * *v;
    }
    sum * h / 3.0
}

fn trapezoid(y: &[f64], h: f64) -> f64 {
    let mut sum = 0.0;
    for i in 0..y.len().saturating_sub(1) {
        sum += 0.5 * (y[i] + y[i + 1]) * h;
    }
    sum
}

fn sample_variance(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    values.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / values.len() as f64
}

fn zero_crossings(z: &[f64], y: &[f64]) -> Vec<f64> {
    let mut out = Vec::new();
    for i in 1..y.len().saturating_sub(1) {
        let (ym, y0, yp) = (y[i - 1], y[i], y[i + 1]);
        if y0 == 0.0 || (y0 > 0.0) != (yp > 0.0) {
            // Quadratic root in t in [0, 1] through (-1, ym), (0, y0), (1, yp).
            let a = 0.5 * (yp + ym) - y0;
            let b = 0.5 * (yp - ym);
            let c = y0;
            let t = if a.abs() < 1.0e-14 {
                if b.abs() < 1.0e-14 { 0.0 } else { -c / b }
            } else {
                let disc = (b * b - 4.0 * a * c).max(0.0);
                let r1 = (-b - disc.sqrt()) / (2.0 * a);
                let r2 = (-b + disc.sqrt()) / (2.0 * a);
                if (0.0..=1.0).contains(&r1) {
                    r1
                } else if (0.0..=1.0).contains(&r2) {
                    r2
                } else {
                    0.5
                }
            };
            let step = z[i + 1] - z[i];
            let crossing = z[i] + t * step;
            if out
                .last()
                .is_none_or(|last: &f64| (crossing - last).abs() > 1.0e-9)
            {
                out.push(crossing);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Lab 1: terrain flow, mountain waves and lenticular clouds

fn terrain_flow(p: &ParamSet) -> Result<LabOutput, LabError> {
    let u_star = param(p, "atmos.local_winds.friction_velocity")?;
    let z0 = param(p, "atmos.local_winds.roughness_length")?;
    let kappa = p.get_f64("atmos.local_winds.von_karman")?;
    let wind = param(p, "atmos.local_winds.wind_speed")?;
    let brunt = param(p, "atmos.local_winds.brunt_vaisala")?;
    let height = param(p, "atmos.local_winds.mountain_height")?;
    let half_width = param(p, "atmos.local_winds.mountain_width")?;
    let depression = param(p, "atmos.local_winds.dew_point_depression")?;
    let g = gravity(p)?;

    // Neutral log wind profile.
    let profile: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let z = z0 * (200.0_f64).powf(i as f64 / 60.0);
            (z, 0.0)
        })
        .collect();
    let mut log_points = Vec::with_capacity(profile.len());
    for (z, _) in &profile {
        let u = terrain_wind::log_wind_speed(
            echo_core::units::Velocity::new(u_star),
            echo_core::units::Length::new(z0),
            echo_core::units::Length::new(*z),
            echo_core::units::Dimensionless::new(kappa),
        )
        .map_err(echo_lab::lab_err)?;
        log_points.push((*z, u.value()));
    }
    let reference_height = 10.0_f64.max(2.0 * z0);
    let model_log_u = terrain_wind::log_wind_speed(
        echo_core::units::Velocity::new(u_star),
        echo_core::units::Length::new(z0),
        echo_core::units::Length::new(reference_height),
        echo_core::units::Dimensionless::new(kappa),
    )
    .map_err(echo_lab::lab_err)?
    .value();
    // Independent expected value: integrate dU/dz = u*/(kappa z) in ln z with midpoint rule.
    let ln_lo = z0.ln();
    let ln_hi = reference_height.ln();
    let steps = 20000;
    let dln = (ln_hi - ln_lo) / steps as f64;
    let expected_log_u: f64 = (0..steps)
        .map(|i| {
            let x = ln_lo + (i as f64 + 0.5) * dln;
            let z = x.exp();
            (u_star / (kappa * z)) * (z * dln)
        })
        .sum();

    // Mountain wave.
    let wavelength = 2.0 * PI * wind.abs() / brunt;
    let domain = (16.0 * half_width).max(4.0 * wavelength);
    let nx = 128usize;
    let nz = 97usize;
    let z_max = 1.5 * wavelength;
    let settings = MountainWaveSettings {
        wind: echo_core::units::Velocity::new(wind),
        brunt_vaisala: echo_core::units::Frequency::new(brunt),
        height: echo_core::units::Length::new(height),
        half_width: echo_core::units::Length::new(half_width),
        domain_length: echo_core::units::Length::new(domain),
        nx,
    };
    let field = mountain_wave::mountain_wave(&settings, echo_core::units::Length::new(z_max), nz)
        .map_err(echo_lab::lab_err)?;

    // Zero-mean Gaussian ridge expectation for the boundary check (independent of model DFT).
    let mut terrain = Vec::with_capacity(nx);
    for ix in 0..nx {
        let x = -0.5 * domain + ix as f64 * domain / nx as f64;
        terrain.push(height * (-0.5 * (x / half_width) * (x / half_width)).exp());
    }
    let mean = terrain.iter().sum::<f64>() / nx as f64;
    let terrain_zero_mean: Vec<f64> = terrain.iter().map(|v| v - mean).collect();
    let ix_center = nx / 2;
    let surface_eta = field.eta_at(ix_center, 0);

    // Vertical wavelength measured from zero crossings at x = 0.
    let crest_profile: Vec<f64> = (0..nz).map(|iz| field.eta_at(ix_center, iz)).collect();
    let z_values: Vec<f64> = (0..nz)
        .map(|iz| field.z[field.index(ix_center, iz)])
        .collect();
    let crossings = zero_crossings(&z_values, &crest_profile);
    let measured_wavelength = if crossings.len() >= 3 {
        crossings[2] - crossings[0]
    } else if crossings.len() >= 2 {
        2.0 * (crossings[1] - crossings[0])
    } else {
        0.0
    };

    // Vertical momentum flux at two heights.
    let flux_at = |iz: usize| -> f64 {
        let mut sum = 0.0;
        for ix in 0..nx {
            let idx = field.index(ix, iz);
            sum += field.u_pert[idx] * field.w[idx];
        }
        sum / nx as f64
    };
    let flux_low = flux_at(nz / 8);
    let flux_high = flux_at(3 * nz / 4);

    // Reversed wind mirrors the wave pattern.
    let reversed = MountainWaveSettings {
        wind: echo_core::units::Velocity::new(-wind),
        ..settings
    };
    let field_rev =
        mountain_wave::mountain_wave(&reversed, echo_core::units::Length::new(z_max), nz)
            .map_err(echo_lab::lab_err)?;
    let mut max_eta = 0.0_f64;
    let mut mirror_error = 0.0_f64;
    for ix in 0..nx {
        for iz in 0..nz {
            let a = field.eta_at(ix, iz);
            max_eta = max_eta.max(a.abs());
            let mirror = (nx - ix) % nx;
            let b = field_rev.eta_at(mirror, iz);
            mirror_error = mirror_error.max((a - b).abs());
        }
    }
    let mirror_relative = if max_eta > 0.0 {
        mirror_error / max_eta
    } else {
        0.0
    };

    // Flat terrain (h = 0) gives no wave.
    let flat_settings = MountainWaveSettings {
        height: echo_core::units::Length::new(0.0),
        ..settings
    };
    let flat_field =
        mountain_wave::mountain_wave(&flat_settings, echo_core::units::Length::new(z_max), nz)
            .map_err(echo_lab::lab_err)?;
    let flat_max = flat_field
        .eta
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max);

    // Lifting condensation level and cloud.
    let cp_dry = 1004.0_f64;
    let gamma_d = g / cp_dry;
    let gamma_dp = 1.8e-3_f64;
    let t_surface = 288.15_f64;
    let t_dew = t_surface - depression;
    let model_lcl = mountain_wave::lcl_height(
        echo_core::units::Temperature::new(t_surface),
        echo_core::units::Temperature::new(t_dew),
        LapseRate::new(gamma_d),
        LapseRate::new(gamma_dp),
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let expected_lcl = bisect(0.0, 5000.0, |eta| {
        (t_surface - gamma_d * eta) - (t_dew - gamma_dp * eta)
    })?;
    let cloud = mountain_wave::lenticular_cloud(&field, echo_core::units::Length::new(model_lcl))
        .map_err(echo_lab::lab_err)?;
    let mut upwind_cond = 0.0;
    let mut downwind_cond = 0.0;
    for ix in 0..nx {
        for iz in 0..nz {
            let idx = field.index(ix, iz);
            if cloud.cloud[idx] > 0.0 {
                if ix < ix_center {
                    upwind_cond += cloud.condensation[idx];
                } else if ix > ix_center {
                    downwind_cond += cloud.condensation[idx];
                }
            }
        }
    }
    let cloud_sign_ok = if upwind_cond > 0.0 && downwind_cond < 0.0 {
        1.0
    } else {
        0.0
    };

    // Images.
    let max_cloud = cloud
        .cloud
        .iter()
        .copied()
        .fold(0.0_f64, f64::max)
        .max(1.0e-12);
    let sky = sky_xyz();
    let cloud_white = white_xyz();
    let mirror_sky = mix_xyz(sky, [0.0, 0.0, 0.0], 0.25);
    let img_w = 256usize;
    let img_h = 160usize;
    let mut camera_pixels = Vec::with_capacity(img_w * img_h);
    for row in 0..img_h {
        let z_frac = 1.0 - row as f64 / (img_h - 1) as f64;
        for col in 0..img_w {
            let ix = col * (nx - 1) / (img_w - 1);
            let iz = ((z_frac * (nz - 1) as f64).round() as usize).min(nz - 1);
            let idx = field.index(ix, iz);
            let alpha = (cloud.cloud[idx] / max_cloud).clamp(0.0, 1.0).sqrt();
            let background = mix_xyz(sky, mirror_sky, z_frac * 0.5);
            camera_pixels.push(mix_xyz(background, cloud_white, alpha * 0.9));
        }
    }
    let camera = make_camera(
        "lenticular_cloud",
        format!(
            "山岳波の上昇域のレンズ雲（鉛直変位しきい値 {:.0} m、可視域の相対強度）",
            model_lcl
        ),
        img_w,
        img_h,
        &camera_pixels,
    )?;

    let eta_max = field
        .eta
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0e-12);
    // Rows from the top of the domain down to the ground.
    let eta_field: Vec<f64> = (0..nz)
        .rev()
        .flat_map(|iz| (0..nx).map(move |ix| (ix, iz)))
        .map(|(ix, iz)| field.eta_at(ix, iz) / eta_max)
        .collect();
    let diagnostic = LabImage::false_color(
        "wave_displacement",
        format!(
            "鉛直変位 eta (m) の断面、範囲 ±{:.1} m（x: -{:.0}〜{:.0} km、z: 0〜{:.1} km）",
            eta_max,
            domain / 2000.0,
            domain / 2000.0,
            z_max / 1000.0
        ),
        nx,
        nz,
        &eta_field,
        (-1.0, 1.0),
    )?;

    Ok(LabOutput {
        images: vec![camera, diagnostic],
        series: vec![
            Series::new(
                "log_wind_profile",
                "height (m)",
                "wind speed (m s^-1)",
                log_points,
            ),
            Series::new(
                "crest_displacement_profile",
                "height (m)",
                "vertical displacement (m)",
                z_values
                    .iter()
                    .copied()
                    .zip(crest_profile.iter().copied())
                    .collect(),
            ),
        ],
        checks: vec![
            Check::relative(
                "log-law wind at reference height (m s^-1)",
                &["PH-09-004"],
                (
                    Evidence::Convergence,
                    "midpoint integration of dU/dz = u*/(kappa z) in ln z",
                ),
                model_log_u,
                expected_log_u,
                1e-9,
            ),
            Check::absolute(
                "flat-terrain wave amplitude (m)",
                &["PH-09-004"],
                (Evidence::Invariant, "h = 0 gives zero terrain forcing"),
                flat_max,
                0.0,
                1e-12,
            ),
            Check::relative(
                "surface displacement at ridge crest (m)",
                &["PH-09-053"],
                (
                    Evidence::Analytic,
                    "boundary condition eta(x, 0) = h(x) - mean(h)",
                ),
                surface_eta,
                terrain_zero_mean[ix_center],
                1e-10,
            ),
            Check::relative(
                "vertical wavelength lambda_z (m)",
                &["PH-09-053"],
                (Evidence::Analytic, "Scorer hydrostatic wave: 2 pi |U| / N"),
                measured_wavelength,
                wavelength,
                1e-3,
            ),
            Check::relative(
                "vertical momentum flux at upper level / lower level",
                &["PH-09-053"],
                (
                    Evidence::Invariant,
                    "Eliassen-Palm momentum flux is constant with height",
                ),
                flux_high,
                flux_low,
                1e-6,
            ),
            Check::absolute(
                "wind-reversal mirror error / max eta",
                &["PH-09-053"],
                (
                    Evidence::Invariant,
                    "reversing U mirrors the steady wave pattern",
                ),
                mirror_relative,
                0.0,
                1e-10,
            ),
            Check::relative(
                "lifting condensation level (m)",
                &["PH-09-054"],
                (
                    Evidence::Convergence,
                    "bisection root of T - Gamma_d eta = T_d - Gamma_dp eta",
                ),
                model_lcl,
                expected_lcl,
                1e-9,
            ),
            Check::absolute(
                "cloud condensation sign (1 = upwind positive, downwind negative)",
                &["PH-09-054"],
                (
                    Evidence::Invariant,
                    "condensation upwind, evaporation downwind (card PH-09-054)",
                ),
                cloud_sign_ok,
                1.0,
                0.0,
            ),
        ],
        warnings: {
            let mut w = Vec::new();
            if height / wavelength > 0.1 {
                w.push("山の高さが鉛直波長の 0.1 を超える（線形理論の適用範囲の境界）".to_string());
            }
            if wind.abs() / (brunt * height) < 2.0 {
                w.push("フルード数 Fr = U/(N h) が 2 未満（線形理論の範囲外）".to_string());
            }
            w
        },
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: sea breeze

#[derive(Clone, Copy)]
struct Cx(f64, f64);

impl Cx {
    fn new(re: f64, im: f64) -> Self {
        Self(re, im)
    }
    fn add(self, o: Self) -> Self {
        Self(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: Self) -> Self {
        Self(self.0 - o.0, self.1 - o.1)
    }
    fn mul(self, o: Self) -> Self {
        Self(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn div(self, o: Self) -> Self {
        let d = o.0 * o.0 + o.1 * o.1;
        Self(
            (self.0 * o.0 + self.1 * o.1) / d,
            (self.1 * o.0 - self.0 * o.1) / d,
        )
    }
    fn imag(self) -> f64 {
        self.1
    }
}

fn sea_breeze_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let c_l = param(p, "atmos.local_winds.land_heat_capacity")?;
    let c_s = param(p, "atmos.local_winds.sea_heat_capacity")?;
    let lambda = param(p, "atmos.local_winds.sea_breeze_relaxation")?;
    let q0 = param(p, "atmos.local_winds.sea_breeze_solar_flux")?;
    let f = param(p, "atmos.local_winds.coriolis_parameter")?;
    let r = param(p, "atmos.local_winds.sea_breeze_drag")?;
    let g = gravity(p)?;
    let t_a = 290.0_f64;
    let period = 86400.0_f64;
    let dt = 300.0_f64;
    let days = 1800usize;
    let settings = SeaBreezeSettings {
        land_heat_capacity: SurfaceHeatCapacity::new(c_l),
        sea_heat_capacity: SurfaceHeatCapacity::new(c_s),
        relaxation: HeatTransferCoefficient::new(lambda),
        solar_flux_amplitude: HeatFlux::new(q0),
        gravity: echo_core::units::Acceleration::new(g),
        air_temperature: echo_core::units::Temperature::new(t_a),
        coriolis: echo_core::units::Frequency::new(f),
        drag_rate: echo_core::units::Frequency::new(r),
        period: echo_core::units::Time::new(period),
        time_step: echo_core::units::Time::new(dt),
    };
    let samples = sea_breeze::sea_breeze(&settings, days).map_err(echo_lab::lab_err)?;
    let first = samples
        .first()
        .ok_or_else(|| LabError("no sea breeze sample".into()))?;

    // Independent analytic periodic solution at phase zero.
    let omega = 2.0 * PI / period;
    let t_hat_l = Cx::new(q0, 0.0).div(Cx::new(lambda, omega * c_l));
    let t_hat_s = Cx::new(q0, 0.0).div(Cx::new(lambda, omega * c_s));
    let b_hat = t_hat_l.sub(t_hat_s).mul(Cx::new(g / t_a, 0.0));
    let a = Cx::new(r, omega);
    let denom = a.mul(a).add(Cx::new(f * f, 0.0));
    let u_hat = b_hat.mul(a).div(denom);
    let v_hat = b_hat.mul(Cx::new(f, 0.0)).div(denom);

    // Series.
    let time_points: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.time.value(), s.wind_onshore.value()))
        .collect();
    let along_points: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.time.value(), s.wind_alongshore.value()))
        .collect();
    let temp_points: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.time.value(), s.land_anomaly.value()))
        .collect();

    // Zero capacity difference check.
    let equal = SeaBreezeSettings {
        sea_heat_capacity: SurfaceHeatCapacity::new(c_l),
        ..settings
    };
    let equal_samples = sea_breeze::sea_breeze(&equal, 3).map_err(echo_lab::lab_err)?;
    let equal_max = equal_samples
        .iter()
        .map(|s| {
            s.wind_onshore
                .value()
                .abs()
                .max(s.wind_alongshore.value().abs())
        })
        .fold(0.0_f64, f64::max);

    // Day/night reversal sign.
    let max_u = samples
        .iter()
        .map(|s| s.wind_onshore.value())
        .fold(f64::NEG_INFINITY, f64::max);
    let min_u = samples
        .iter()
        .map(|s| s.wind_onshore.value())
        .fold(f64::INFINITY, f64::min);
    let reversal = if max_u > 0.0 && min_u < 0.0 { 1.0 } else { 0.0 };

    // Mirror symmetry: swap land and sea and flip f.
    let mirror = SeaBreezeSettings {
        land_heat_capacity: SurfaceHeatCapacity::new(c_s),
        sea_heat_capacity: SurfaceHeatCapacity::new(c_l),
        coriolis: echo_core::units::Frequency::new(-f),
        ..settings
    };
    let mirror_samples = sea_breeze::sea_breeze(&mirror, 20).map_err(echo_lab::lab_err)?;
    let short_samples = sea_breeze::sea_breeze(&settings, 20).map_err(echo_lab::lab_err)?;
    let mut mirror_err = 0.0_f64;
    let mut scale = 0.0_f64;
    for (orig, mir) in short_samples.iter().zip(mirror_samples.iter()) {
        scale = scale
            .max(orig.wind_onshore.value().abs())
            .max(orig.wind_alongshore.value().abs())
            .max(1.0e-12);
        mirror_err = mirror_err
            .max((mir.wind_onshore.value() + orig.wind_onshore.value()).abs())
            .max((mir.wind_alongshore.value() - orig.wind_alongshore.value()).abs());
    }
    let mirror_relative = mirror_err / scale;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "onshore_wind",
                "time (s)",
                "onshore wind (m s^-1)",
                time_points,
            ),
            Series::new(
                "alongshore_wind",
                "time (s)",
                "alongshore wind (m s^-1)",
                along_points,
            ),
            Series::new(
                "land_temperature_anomaly",
                "time (s)",
                "temperature anomaly (K)",
                temp_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "land temperature anomaly at phase 0 (K)",
                &["PH-09-005"],
                (
                    Evidence::Analytic,
                    "periodic harmonic solution Im[Q0/(lambda + i omega C) e^{i omega t}]",
                ),
                first.land_anomaly.value(),
                t_hat_l.imag(),
                1.0e-4,
            ),
            Check::relative(
                "sea temperature anomaly at phase 0 (K)",
                &["PH-09-005"],
                (
                    Evidence::Analytic,
                    "periodic harmonic solution for the sea reservoir",
                ),
                first.sea_anomaly.value(),
                t_hat_s.imag(),
                1.0e-4,
            ),
            Check::relative(
                "onshore wind at phase 0 (m s^-1)",
                &["PH-09-005"],
                (
                    Evidence::Analytic,
                    "linear harmonic response u_hat = b_hat (r+i omega)/((r+i omega)^2+f^2)",
                ),
                first.wind_onshore.value(),
                u_hat.imag(),
                1.0e-4,
            ),
            Check::relative(
                "alongshore wind at phase 0 (m s^-1)",
                &["PH-09-005"],
                (
                    Evidence::Analytic,
                    "linear harmonic response v_hat = b_hat f/((r+i omega)^2+f^2)",
                ),
                first.wind_alongshore.value(),
                v_hat.imag(),
                1.0e-4,
            ),
            Check::absolute(
                "wind with equal land and sea heat capacities (m s^-1)",
                &["PH-09-005"],
                (
                    Evidence::Invariant,
                    "equal heat capacities give zero buoyancy forcing",
                ),
                equal_max,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "day/night wind reversal sign (1 = reverses)",
                &["PH-09-005"],
                (
                    Evidence::Invariant,
                    "sea breeze by day, land breeze by night",
                ),
                reversal,
                1.0,
                0.0,
            ),
            Check::absolute(
                "land/sea swap with f -> -f mirror error / wind scale",
                &["PH-09-005"],
                (
                    Evidence::Invariant,
                    "mirror symmetry: u -> -u, v -> v when land and sea swap and f flips",
                ),
                mirror_relative,
                0.0,
                1.0e-10,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: slope wind

fn slope_wind_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let slope_angle = param(p, "atmos.local_winds.slope_angle")?;
    let aspect = param(p, "atmos.local_winds.slope_aspect")?;
    let solar = param(p, "atmos.local_winds.slope_solar_flux")?;
    let longwave = param(p, "atmos.local_winds.slope_longwave_cooling")?;
    let capacity = param(p, "atmos.local_winds.slope_heat_capacity")?;
    let relaxation = param(p, "atmos.local_winds.slope_relaxation")?;
    let drag = param(p, "atmos.local_winds.slope_drag")?;
    let air_t = param(p, "atmos.local_winds.slope_air_temperature")?;
    let g = gravity(p)?;
    let lat = PI / 4.0;
    let settings = SlopeWindSettings {
        slope_angle: echo_core::units::Dimensionless::new(slope_angle),
        aspect: echo_core::units::Dimensionless::new(aspect),
        solar_flux: HeatFlux::new(solar),
        longwave_cooling: HeatFlux::new(longwave),
        heat_capacity: SurfaceHeatCapacity::new(capacity),
        relaxation: HeatTransferCoefficient::new(relaxation),
        drag_rate: echo_core::units::Frequency::new(drag),
        air_temperature: echo_core::units::Temperature::new(air_t),
        gravity: echo_core::units::Acceleration::new(g),
        period: echo_core::units::Time::new(86400.0),
        time_step: echo_core::units::Time::new(100.0),
        latitude: echo_core::units::Dimensionless::new(lat),
    };
    let samples = slope_wind::slope_wind(&settings, 10).map_err(echo_lab::lab_err)?;

    let wind_points: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.time.value(), s.wind.value()))
        .collect();
    let temp_points: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.time.value(), s.temperature_anomaly.value()))
        .collect();

    // Flat slope (alpha = 0) gives zero slope wind.
    let flat_settings = SlopeWindSettings {
        slope_angle: echo_core::units::Dimensionless::new(0.0),
        ..settings
    };
    let flat = slope_wind::slope_wind(&flat_settings, 2).map_err(echo_lab::lab_err)?;
    let flat_max = flat
        .iter()
        .map(|s| s.wind.value().abs())
        .fold(0.0_f64, f64::max);

    // Day/night sign.
    let max_w = samples
        .iter()
        .map(|s| s.wind.value())
        .fold(f64::NEG_INFINITY, f64::max);
    let min_w = samples
        .iter()
        .map(|s| s.wind.value())
        .fold(f64::INFINITY, f64::min);
    let day_night = if max_w > 0.0 && min_w < 0.0 { 1.0 } else { 0.0 };

    // Geometry check via an independent vector dot product.
    let alpha = 0.3_f64;
    let aspect_test = 0.4_f64;
    let elev = PI / 6.0;
    let model_incidence = slope_wind::slope_insolation(elev.sin(), elev.cos(), alpha, aspect_test);
    let n = [
        alpha.sin() * aspect_test.cos(),
        alpha.sin() * aspect_test.sin(),
        alpha.cos(),
    ];
    let s_vec = [elev.cos(), 0.0, elev.sin()];
    let expected_incidence = n[0] * s_vec[0] + n[1] * s_vec[1] + n[2] * s_vec[2];

    // Energy conservation over the last day.
    let n_samp = samples.len();
    let dt = 100.0_f64;
    if n_samp < 3 {
        return Err(LabError("too few slope samples".into()));
    }
    let mut net_energy = Vec::with_capacity(n_samp);
    for s in &samples {
        net_energy.push(s.net_heat_flux.value() - relaxation * s.temperature_anomaly.value());
    }
    let integrated = simpson_uniform(&net_energy, dt);
    let energy_change = capacity
        * (samples[n_samp - 1].temperature_anomaly.value()
            - samples[0].temperature_anomaly.value());
    let residual = integrated - energy_change;
    let energy_scale = (integrated.abs() + energy_change.abs()).max(1.0);

    // Aspect comparison (south vs north).
    let north_settings = SlopeWindSettings {
        aspect: echo_core::units::Dimensionless::new(PI),
        ..settings
    };
    let south_samples = slope_wind::slope_wind(&settings, 5).map_err(echo_lab::lab_err)?;
    let north_samples = slope_wind::slope_wind(&north_settings, 5).map_err(echo_lab::lab_err)?;
    let peak = |v: &[slope_wind::SlopeWindSample]| {
        v.iter()
            .map(|s| s.wind.value())
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let aspect_ok = if peak(&south_samples) > peak(&north_samples) {
        1.0
    } else {
        0.0
    };

    Ok(LabOutput {
        series: vec![
            Series::new(
                "slope_wind",
                "time (s)",
                "along-slope wind (m s^-1)",
                wind_points,
            ),
            Series::new(
                "slope_temperature_anomaly",
                "time (s)",
                "surface temperature anomaly (K)",
                temp_points,
            ),
        ],
        checks: vec![
            Check::absolute(
                "flat-slope wind (m s^-1)",
                &["PH-09-006"],
                (
                    Evidence::Invariant,
                    "alpha = 0 gives zero along-slope buoyancy",
                ),
                flat_max,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "day upslope / night downslope sign (1 = reverses)",
                &["PH-09-006"],
                (Evidence::Invariant, "anabatic by day, katabatic by night"),
                day_night,
                1.0,
                0.0,
            ),
            Check::relative(
                "slope solar incidence cosine",
                &["PH-09-006"],
                (
                    Evidence::Analytic,
                    "dot product of unit sun ray and tilted slope normal",
                ),
                model_incidence,
                expected_incidence,
                1.0e-12,
            ),
            Check::absolute(
                "last-day slope energy balance residual (J m^-2)",
                &["PH-09-006"],
                (
                    Evidence::Invariant,
                    "C dT/dt = Q_net - lambda T integrated with Simpson's rule",
                ),
                residual,
                0.0,
                1.0e-4 * energy_scale,
            ),
            Check::absolute(
                "south-facing slope has stronger daytime wind (1 = yes)",
                &["PH-09-006"],
                (
                    Evidence::Invariant,
                    "north/south insolation difference at latitude 45 deg",
                ),
                aspect_ok,
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 4: turbulence and gusts

fn turbulence_gusts_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let mean_wind = param(p, "atmos.local_winds.mean_wind")?;
    let u_star = param(p, "atmos.local_winds.gust_friction_velocity")?;
    let height = param(p, "atmos.local_winds.gust_height")?;
    let direction = param(p, "atmos.local_winds.wind_direction")?;
    let shear = param(p, "atmos.local_winds.wind_shear")?;
    let grad = param(p, "atmos.local_winds.potential_temperature_gradient")?;
    let c_k = p.get_f64("atmos.local_winds.kolmogorov_constant")?;
    let g = gravity(p)?;
    let theta0 = 290.0_f64;

    let settings = GustSettings {
        mean_wind: echo_core::units::Velocity::new(mean_wind),
        friction_velocity: echo_core::units::Velocity::new(u_star),
        height: echo_core::units::Length::new(height),
        sample_rate: echo_core::units::Frequency::new(1.0),
        samples: 2048,
        band_low: echo_core::units::Frequency::new(0.002),
        band_high: echo_core::units::Frequency::new(0.4),
        modes: 128,
        seed: 20261224,
        direction: echo_core::units::Dimensionless::new(direction),
    };
    let gust = turbulence::synthesize_gusts(&settings).map_err(echo_lab::lab_err)?;
    let n_out = gust.time.len();
    let fluct: Vec<f64> = gust.fluctuation.iter().map(|v| v.value()).collect();
    let gust_mean = fluct.iter().sum::<f64>() / n_out as f64;
    let gust_var = sample_variance(&fluct);
    let sample_rate = 1.0_f64;
    let duration = (n_out as f64) / sample_rate;
    let bandwidth = 0.4 - 0.002;
    let n_eff = (2.0 * bandwidth * duration).max(1.0);
    let rel_se = (2.0 / n_eff).sqrt();

    // Independent band integral of the Kaimal spectrum in reduced frequency f.
    let f_lo = 0.002 * height / mean_wind;
    let f_hi = 0.4 * height / mean_wind;
    let quad_n = 4000usize;
    let df = (f_hi - f_lo) / quad_n as f64;
    let mut integrand = Vec::with_capacity(quad_n + 1);
    for i in 0..=quad_n {
        let f = f_lo + i as f64 * df;
        integrand.push(105.0 / (1.0 + 33.0 * f).powf(5.0 / 3.0));
    }
    let band_integral = simpson_uniform(&integrand, df);
    let expected_band_variance = u_star * u_star * band_integral;

    // Full Kaimal integral via independent quadrature with t = ln(1 + 33 f).
    let n_quad = 6000usize;
    let t_max = 60.0_f64;
    let h_t = t_max / n_quad as f64;
    let mut full_vals = Vec::with_capacity(n_quad + 1);
    for i in 0..=n_quad {
        let t = i as f64 * h_t;
        let f = ((t).exp() - 1.0) / 33.0;
        let n = f * mean_wind / height;
        let s = turbulence::kaimal_spectrum(
            echo_core::units::Frequency::new(n),
            echo_core::units::Velocity::new(u_star),
            echo_core::units::Length::new(height),
            echo_core::units::Velocity::new(mean_wind),
        )
        .map_err(echo_lab::lab_err)?;
        let dn_dt = (mean_wind / height) * t.exp() / 33.0;
        full_vals.push(s * dn_dt);
    }
    let full_integral = simpson_uniform(&full_vals, h_t);
    let expected_full_integral = u_star * u_star * 105.0 / 22.0;

    // Peak reduced frequency by independent golden-section search on the dimensionless
    // variance-preserving Kaimal spectrum.
    let peak_ln = peak_log_coordinate((1.0e-5_f64).ln(), (10.0_f64).ln(), |ln_f: f64| {
        turbulence::kaimal_dimensionless(ln_f.exp()).unwrap_or(f64::NEG_INFINITY)
    });
    let measured_peak = peak_ln.exp();
    let expected_peak = 1.0_f64 / 22.0;

    // Finite-difference check of Ri with analytic linear profiles.
    let z0 = 10.0_f64;
    let h_fd = 1.0e-3_f64;
    let theta_z = |z: f64| theta0 + grad * z;
    let u_z = |z: f64| 5.0 + shear * z;
    let ri_model = turbulence::richardson_number(
        echo_core::units::Acceleration::new(g),
        echo_core::units::Temperature::new(theta_z(z0)),
        LapseRate::new(grad),
        echo_core::units::Frequency::new(shear),
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let dtheta_fd = (theta_z(z0 + h_fd) - theta_z(z0 - h_fd)) / (2.0 * h_fd);
    let du_fd = (u_z(z0 + h_fd) - u_z(z0 - h_fd)) / (2.0 * h_fd);
    let ri_expected = (g / theta_z(z0)) * dtheta_fd / (du_fd * du_fd);

    // Kolmogorov slope and coefficient.
    let eps = 1.0e-3_f64;
    let k1 = 1.0_f64;
    let e1 = turbulence::kolmogorov_spectrum(k1, eps, echo_core::units::Dimensionless::new(c_k))
        .map_err(echo_lab::lab_err)?;
    let e10 =
        turbulence::kolmogorov_spectrum(k1 * 10.0, eps, echo_core::units::Dimensionless::new(c_k))
            .map_err(echo_lab::lab_err)?;
    let slope = (e10 / e1).ln() / 10.0_f64.ln();
    let coeff = e1 / (eps.powf(2.0 / 3.0) * k1.powf(-5.0 / 3.0));

    // Direction invariance.
    let settings_north = GustSettings {
        direction: echo_core::units::Dimensionless::new(PI / 2.0),
        ..settings
    };
    let gust_north = turbulence::synthesize_gusts(&settings_north).map_err(echo_lab::lab_err)?;
    let mut dir_err = 0.0_f64;
    let mut dir_scale = 0.0_f64;
    for j in 0..gust.time.len() {
        let m1 = (gust.wind_east[j].value().powi(2) + gust.wind_north[j].value().powi(2)).sqrt();
        let m2 = (gust_north.wind_east[j].value().powi(2)
            + gust_north.wind_north[j].value().powi(2))
        .sqrt();
        dir_scale = dir_scale.max(m1).max(1.0e-12);
        dir_err = dir_err.max((m1 - m2).abs());
    }
    let dir_relative = dir_err / dir_scale;

    // Series.
    let stride = 4usize;
    let time_series: Vec<(f64, f64)> = gust
        .time
        .iter()
        .zip(gust.fluctuation.iter())
        .step_by(stride)
        .map(|(t, v)| (t.value(), mean_wind + v.value()))
        .collect();
    let east_series: Vec<(f64, f64)> = gust
        .time
        .iter()
        .zip(gust.wind_east.iter())
        .step_by(stride)
        .map(|(t, v)| (t.value(), v.value()))
        .collect();
    let north_series: Vec<(f64, f64)> = gust
        .time
        .iter()
        .zip(gust.wind_north.iter())
        .step_by(stride)
        .map(|(t, v)| (t.value(), v.value()))
        .collect();
    let mut spectrum_points = Vec::new();
    for i in 0..200 {
        let f = 0.001 * (1000.0_f64).powf(i as f64 / 199.0);
        let s = turbulence::kaimal_spectrum(
            echo_core::units::Frequency::new(f),
            echo_core::units::Velocity::new(u_star),
            echo_core::units::Length::new(height),
            echo_core::units::Velocity::new(mean_wind),
        )
        .map_err(echo_lab::lab_err)?;
        spectrum_points.push((f, s));
    }
    let mut ri_points = Vec::new();
    for i in 0..=20 {
        let g_i = grad * (0.5 + i as f64 / 20.0);
        let ri = turbulence::richardson_number(
            echo_core::units::Acceleration::new(g),
            echo_core::units::Temperature::new(theta0),
            LapseRate::new(g_i),
            echo_core::units::Frequency::new(shear),
        )
        .map_err(echo_lab::lab_err)?
        .value();
        ri_points.push((g_i, ri));
    }
    let mut kol_points = Vec::new();
    for i in 0..100 {
        let k = 1.0e-2 * (1.0e4_f64).powf(i as f64 / 99.0);
        let e = turbulence::kolmogorov_spectrum(k, eps, echo_core::units::Dimensionless::new(c_k))
            .map_err(echo_lab::lab_err)?;
        kol_points.push((k, e));
    }

    Ok(LabOutput {
        series: vec![
            Series::new("gust_wind", "time (s)", "wind speed (m s^-1)", time_series),
            Series::new("gust_east", "time (s)", "east wind (m s^-1)", east_series),
            Series::new(
                "gust_north",
                "time (s)",
                "north wind (m s^-1)",
                north_series,
            ),
            Series::new(
                "kaimal_spectrum",
                "frequency (Hz)",
                "S_u (m^2 s^-2 Hz^-1)",
                spectrum_points,
            ),
            Series::new(
                "richardson_number",
                "dtheta/dz (K m^-1)",
                "Ri (1)",
                ri_points,
            ),
            Series::new(
                "kolmogorov_spectrum",
                "wavenumber (m^-1)",
                "E(k) (m^3 s^-2)",
                kol_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "gradient Richardson number via finite differences (1)",
                &["PH-09-009"],
                (
                    Evidence::Convergence,
                    "central finite differences of analytic U(z) and theta(z) profiles",
                ),
                ri_model,
                ri_expected,
                1.0e-8,
            ),
            Check::absolute(
                "Kolmogorov spectrum slope (log slope)",
                &["PH-09-009"],
                (Evidence::Analytic, "E(k) proportional to k^(-5/3)"),
                slope,
                -5.0 / 3.0,
                1.0e-12,
            ),
            Check::relative(
                "Kolmogorov coefficient C_K (1)",
                &["PH-09-009"],
                (Evidence::Analytic, "E(k) = C_K eps^(2/3) k^(-5/3)"),
                coeff,
                c_k,
                1.0e-12,
            ),
            Check::relative(
                "integral of Kaimal spectrum (m^2 s^-2)",
                &["PH-09-066"],
                (
                    Evidence::Analytic,
                    "integral_0^inf 105/(1+33f)^(5/3) df = 105/22",
                ),
                full_integral,
                expected_full_integral,
                1.0e-8,
            ),
            Check::relative(
                "Kaimal peak reduced frequency f (1)",
                &["PH-09-066"],
                (
                    Evidence::Analytic,
                    "d/df [f/(1+33f)^(5/3)] = 0 gives f = 1/22",
                ),
                measured_peak,
                expected_peak,
                1.0e-8,
            ),
            Check::absolute(
                "time-mean gust fluctuation / 5 x standard error (1)",
                &["PH-09-066"],
                (Evidence::Invariant, "zero-mean stationary fluctuation"),
                gust_mean / (5.0 * (gust_var / n_eff).sqrt()).max(1.0e-12),
                0.0,
                1.0,
            ),
            Check::absolute(
                "sample gust variance (m^2 s^-2)",
                &["PH-09-066"],
                (
                    Evidence::Convergence,
                    "5-sigma chi-square bound with N_eff = 2 B T",
                ),
                gust_var,
                expected_band_variance,
                5.0 * rel_se * expected_band_variance,
            ),
            Check::relative(
                "synthesized spectral variance (m^2 s^-2)",
                &["PH-09-066"],
                (
                    Evidence::Analytic,
                    "quadrature of the Kaimal spectrum over the synthesis band",
                ),
                gust.spectral_variance,
                expected_band_variance,
                0.02,
            ),
            Check::absolute(
                "direction rotation wind-speed error / speed scale (1)",
                &["PH-09-066"],
                (
                    Evidence::Invariant,
                    "rotating the mean wind rotates the vector without changing its magnitude",
                ),
                dir_relative,
                0.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 5: temperature inversion

fn inversion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let inv_lapse = param(p, "atmos.local_winds.surface_inversion_lapse")?;
    let strat_scale = p.get_f64("atmos.local_winds.stratospheric_heating_scale")?;
    let t0 = param(p, "atmos.local_winds.inversion_surface_temperature")?;
    let p0 = param(p, "atmos.local_winds.inversion_surface_pressure")?;
    let g = gravity(p)?;
    let n_a = param(p, "const.N_A")?;
    let k_b = param(p, "const.k_B")?;
    let m_d = 0.028_964_4_f64;
    let rd = n_a * k_b / m_d;

    let g_acc = echo_core::units::Acceleration::new(g);
    let rd_q = crate::moist::thermo::SpecificHeat::new(rd);

    let layer_specs = [
        (100.0_f64, inv_lapse),
        (900.0, -0.0065),
        (19000.0, -0.0065),
        (12000.0, 0.001 * strat_scale),
        (18000.0, -0.0028),
        (100000.0, 0.0),
    ];
    let layers: Vec<Layer> = layer_specs
        .iter()
        .map(|(thickness, lapse)| Layer {
            thickness: echo_core::units::Length::new(*thickness),
            lapse: LapseRate::new(*lapse),
        })
        .collect();
    let profile = inversion::hydrostatic_profile(
        echo_core::units::Temperature::new(t0),
        echo_core::units::Pressure::new(p0),
        &layers,
        g_acc,
        rd_q,
    )
    .map_err(echo_lab::lab_err)?;

    let temp_points: Vec<(f64, f64)> = profile
        .iter()
        .map(|pt| (pt.height.value(), pt.temperature.value()))
        .collect();
    let pressure_points: Vec<(f64, f64)> = profile
        .iter()
        .map(|pt| (pt.height.value(), pt.pressure.value()))
        .collect();

    // Independent RK4 integration of the hydrostatic ODE for one linear layer.
    let rk4_pressure = |t_base: f64, lapse: f64, dz: f64| -> f64 {
        let n = 20000usize;
        let h = dz / n as f64;
        let mut p = p0;
        for i in 0..n {
            let z0 = i as f64 * h;
            let f = |z: f64, pp: f64| -pp * g / (rd * (t_base + lapse * z));
            let k1 = f(z0, p);
            let k2 = f(z0 + 0.5 * h, p + 0.5 * h * k1);
            let k3 = f(z0 + 0.5 * h, p + 0.5 * h * k2);
            let k4 = f(z0 + h, p + h * k3);
            p += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        p
    };
    let inv_model = inversion::hydrostatic_layer_pressure(
        echo_core::units::Pressure::new(p0),
        echo_core::units::Temperature::new(t0),
        LapseRate::new(inv_lapse),
        echo_core::units::Length::new(100.0),
        g_acc,
        rd_q,
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let inv_expected = rk4_pressure(t0, inv_lapse, 100.0);
    let iso_model = inversion::hydrostatic_layer_pressure(
        echo_core::units::Pressure::new(p0),
        echo_core::units::Temperature::new(t0),
        LapseRate::new(0.0),
        echo_core::units::Length::new(8400.0),
        g_acc,
        rd_q,
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let iso_expected = rk4_pressure(t0, 0.0, 8400.0);
    let lapse_model = inversion::hydrostatic_layer_pressure(
        echo_core::units::Pressure::new(p0),
        echo_core::units::Temperature::new(t0),
        LapseRate::new(-inv_lapse),
        echo_core::units::Length::new(100.0),
        g_acc,
        rd_q,
    )
    .map_err(echo_lab::lab_err)?
    .value();
    let lapse_expected = rk4_pressure(t0, -inv_lapse, 100.0);

    // Total column mass with 100 m sublayers integrated by Simpson.
    let mut fine_layers = Vec::new();
    let regions: [(f64, usize, f64); 6] = [
        (100.0, 4, inv_lapse),
        (900.0, 36, -0.0065),
        (19000.0, 760, -0.0065),
        (12000.0, 480, 0.001 * strat_scale),
        (18000.0, 720, -0.0028),
        (100000.0, 4000, 0.0),
    ];
    for (thickness, count, lapse) in regions {
        let dz = thickness / count as f64;
        for _ in 0..count {
            fine_layers.push(Layer {
                thickness: echo_core::units::Length::new(dz),
                lapse: LapseRate::new(lapse),
            });
        }
    }
    let fine = inversion::hydrostatic_profile(
        echo_core::units::Temperature::new(t0),
        echo_core::units::Pressure::new(p0),
        &fine_layers,
        g_acc,
        rd_q,
    )
    .map_err(echo_lab::lab_err)?;
    let densities: Vec<f64> = fine.iter().map(|pt| pt.density.value()).collect();
    let dz_fine = fine[1].height.value() - fine[0].height.value();
    let column_mass = simpson_uniform(&densities, dz_fine);
    let expected_mass = p0 / g;

    // Stratospheric lapse from the fine profile (finite difference around 25 km).
    let idx_25 = fine
        .iter()
        .position(|pt| pt.height.value() >= 25000.0)
        .ok_or_else(|| LabError("no 25 km point".into()))?;
    let strat_lapse = (fine[idx_25 + 1].temperature.value() - fine[idx_25 - 1].temperature.value())
        / (fine[idx_25 + 1].height.value() - fine[idx_25 - 1].height.value());

    Ok(LabOutput {
        series: vec![
            Series::new(
                "temperature_profile",
                "height (m)",
                "temperature (K)",
                temp_points,
            ),
            Series::new(
                "pressure_profile",
                "height (m)",
                "pressure (Pa)",
                pressure_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "pressure at top of surface inversion layer (Pa)",
                &["PH-09-011"],
                (Evidence::Convergence, "RK4 integration of dp/dz = -rho g"),
                inv_model,
                inv_expected,
                1.0e-9,
            ),
            Check::relative(
                "pressure at top of isothermal layer (Pa)",
                &["PH-09-011"],
                (
                    Evidence::Convergence,
                    "RK4 integration of the isothermal hydrostatic ODE",
                ),
                iso_model,
                iso_expected,
                1.0e-9,
            ),
            Check::relative(
                "pressure ratio inversion / lapse layer (1)",
                &["PH-09-011"],
                (
                    Evidence::Convergence,
                    "RK4 ratios for a > 0 and a < 0 layers",
                ),
                inv_model / lapse_model,
                inv_expected / lapse_expected,
                1.0e-9,
            ),
            Check::relative(
                "column mass per area (kg m^-2)",
                &["PH-09-011"],
                (Evidence::Invariant, "hydrostatic column mass equals p0 / g"),
                column_mass,
                expected_mass,
                1.0e-5,
            ),
            Check::relative(
                "stratospheric lapse rate at 25 km (K m^-1)",
                &["PH-09-011"],
                (
                    Evidence::Analytic,
                    "US Standard Atmosphere 1976 +1 K km^-1 scaled by input",
                ),
                strat_lapse,
                0.001 * strat_scale,
                1.0e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 6: fog

fn fog_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let radius = param(p, "atmos.local_winds.fog_droplet_radius")?;
    let lwc = param(p, "atmos.local_winds.fog_liquid_water_content")?;
    let q_ext = p.get_f64("atmos.local_winds.fog_extinction_efficiency")?;
    let temp = param(p, "atmos.local_winds.fog_temperature")?;
    let b = param(p, "atmos.local_winds.fog_solute_b")?;

    let a = fog::kohler_a(echo_core::units::Temperature::new(temp)).map_err(echo_lab::lab_err)?;
    let critical = fog::kohler_critical(a, b).map_err(echo_lab::lab_err)?;
    let radius_q = echo_core::units::Length::new(radius);
    let lwc_q = LiquidWaterContent::new(lwc);
    let beta = fog::extinction_from_lwc(
        lwc_q,
        radius_q,
        fog::WATER_DENSITY,
        echo_core::units::Dimensionless::new(q_ext),
    )
    .map_err(echo_lab::lab_err)?;
    let contrast = echo_core::units::Dimensionless::new(0.02);
    let visibility = fog::koschmieder_visibility(beta, contrast).map_err(echo_lab::lab_err)?;

    // Independent critical point by bisection on the derivative of ln S in ln r.
    let rc_ln = peak_log_coordinate((1.0e-10_f64).ln(), (1.0e-3_f64).ln(), |ln_r: f64| {
        fog::kohler_log_saturation(echo_core::units::Length::new(ln_r.exp()), a, b)
            .unwrap_or(f64::NEG_INFINITY)
    });
    let numeric_rc = rc_ln.exp();
    let numeric_ln_sc = fog::kohler_log_saturation(echo_core::units::Length::new(numeric_rc), a, b)
        .map_err(echo_lab::lab_err)?;
    let critical = critical.ok_or_else(|| LabError("Köhler critical point missing".into()))?;

    // B = 0 has no finite critical point.
    let no_solute = fog::kohler_critical(a, 0.0).map_err(echo_lab::lab_err)?;
    let no_solute_flag = if no_solute.is_none() { 1.0 } else { 0.0 };

    // Series: Köhler curve and visibility vs liquid water content.
    let mut kohler_points = Vec::new();
    for i in 0..200 {
        let r = (a.value() * 0.05) * 2000.0_f64.powf(i as f64 / 199.0);
        let ln_s = fog::kohler_log_saturation(echo_core::units::Length::new(r), a, b)
            .map_err(echo_lab::lab_err)?;
        kohler_points.push((r, ln_s));
    }
    let mut visibility_points = Vec::new();
    for i in 0..100 {
        let l_i = 1.0e-5 * (100.0_f64).powf(i as f64 / 99.0);
        let b_i = fog::extinction_from_lwc(
            LiquidWaterContent::new(l_i),
            radius_q,
            fog::WATER_DENSITY,
            echo_core::units::Dimensionless::new(q_ext),
        )
        .map_err(echo_lab::lab_err)?;
        let v_i = fog::koschmieder_visibility(b_i, contrast).map_err(echo_lab::lab_err)?;
        visibility_points.push((l_i, v_i.value()));
    }

    // Camera image of a landscape seen through fog.
    let sky = sky_xyz();
    let ground = leaf_xyz();
    let fog_color = white_xyz();
    let w = 240usize;
    let h = 160usize;
    let beta_val = beta.value();
    let mut pixels = Vec::with_capacity(w * h);
    let near = 10.0_f64;
    let far = 1000.0_f64;
    for row in 0..h {
        let y_frac = row as f64 / (h - 1) as f64;
        let base = if y_frac < 0.55 {
            mix_xyz(
                sky,
                [0.5 * sky[0], 0.5 * sky[1], 0.5 * sky[2]],
                y_frac / 0.55,
            )
        } else {
            ground
        };
        for col in 0..w {
            let dist = near * (far / near).powf(col as f64 / (w - 1) as f64);
            let trans = (-beta_val * dist).exp();
            let xyz = mix_xyz(base, fog_color, 1.0 - trans);
            pixels.push(xyz);
        }
    }
    let camera = make_camera(
        "fog_visibility",
        format!(
            "霧の視界（Koschmieder 視程 {:.0} m、消散係数 {:.4} m^-1、距離 {:.0}–{:.0} m）",
            visibility.value(),
            beta_val,
            near,
            far
        ),
        w,
        h,
        &pixels,
    )?;

    Ok(LabOutput {
        images: vec![camera],
        series: vec![
            Series::new("kohler_curve", "radius (m)", "ln S (1)", kohler_points),
            Series::new(
                "visibility_vs_lwc",
                "liquid water content (kg m^-3)",
                "visibility (m)",
                visibility_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Koschmieder invariant beta * V (1)",
                &["PH-09-022"],
                (
                    Evidence::Analytic,
                    "beta * V = -ln(epsilon) for epsilon = 0.02",
                ),
                beta.value() * visibility.value(),
                -(0.02_f64).ln(),
                1.0e-12,
            ),
            Check::relative(
                "monodisperse extinction coefficient (m^-1)",
                &["PH-09-022"],
                (
                    Evidence::Analytic,
                    "mass balance n (4/3) pi r^3 rho_w = LWC and beta = n pi r^2 Q_ext",
                ),
                beta.value(),
                3.0 * lwc * q_ext / (4.0 * fog::WATER_DENSITY * radius),
                1.0e-12,
            ),
            Check::relative(
                "Köhler critical radius (m)",
                &["PH-09-022"],
                (
                    Evidence::Convergence,
                    "bisection on the derivative of ln S(r) in ln r",
                ),
                critical.radius.value(),
                numeric_rc,
                1.0e-8,
            ),
            Check::absolute(
                "Köhler critical ln S (1)",
                &["PH-09-022"],
                (Evidence::Convergence, "maximum of the Köhler curve"),
                critical.log_saturation,
                numeric_ln_sc,
                1.0e-8,
            ),
            Check::relative(
                "Köhler coefficient A at 293.15 K (m)",
                &["PH-09-022"],
                (
                    Evidence::Analytic,
                    "card PH-09-022 check value A ~ 1.07e-9 m (sigma and rho unverified)",
                ),
                fog::kohler_a(echo_core::units::Temperature::new(293.15))
                    .map_err(echo_lab::lab_err)?
                    .value(),
                1.07e-9,
                5.0e-3,
            ),
            Check::absolute(
                "no-solute Köhler curve has no finite maximum (1 = yes)",
                &["PH-09-022"],
                (
                    Evidence::Analytic,
                    "B = 0 gives ln S = A/r, which diverges as r -> infinity",
                ),
                no_solute_flag,
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 7: dew

fn dew_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let emissivity = p.get_f64("atmos.local_winds.dew_emissivity")?;
    let sky_t = param(p, "atmos.local_winds.dew_sky_temperature")?;
    let h = param(p, "atmos.local_winds.dew_heat_transfer")?;
    let capacity = param(p, "atmos.local_winds.dew_heat_capacity")?;
    let air_t = param(p, "atmos.local_winds.dew_air_temperature")?;
    let rh = p.get_f64("atmos.local_winds.dew_relative_humidity")?;
    let initial_t = param(p, "atmos.local_winds.dew_initial_temperature")?;

    let settings = dew::DewSettings {
        surface_heat_capacity: SurfaceHeatCapacity::new(capacity),
        emissivity: echo_core::units::Dimensionless::new(emissivity),
        heat_transfer: HeatTransferCoefficient::new(h),
        air_temperature: echo_core::units::Temperature::new(air_t),
        sky_temperature: echo_core::units::Temperature::new(sky_t),
        relative_humidity: echo_core::units::Dimensionless::new(rh),
        initial_surface_temperature: echo_core::units::Temperature::new(initial_t),
        duration: echo_core::units::Time::new(8.0 * 3600.0),
        time_step: echo_core::units::Time::new(30.0),
    };
    let samples = dew::simulate_dew(&settings).map_err(echo_lab::lab_err)?;
    let last = samples
        .last()
        .ok_or_else(|| LabError("no dew sample".into()))?;

    // Independent numerical dew point from the Magnus saturation pressure relation.
    let t_c = 20.0_f64;
    let es = |t_deg_c: f64| 611.2 * (dew::MAGNUS_B * t_deg_c / (dew::MAGNUS_C + t_deg_c)).exp();
    let target = 0.5 * es(t_c);
    let root_c = bisect(-30.0, 30.0, |tc| es(tc) - target)?;
    let model_td = dew::dew_point_magnus(
        echo_core::units::Temperature::new(t_c + dew::KELVIN_OFFSET),
        echo_core::units::Dimensionless::new(0.5),
    )
    .map_err(echo_lab::lab_err)?
    .value()
        - dew::KELVIN_OFFSET;

    // Linearised dry cooling against the analytic exponential.
    let t_eq = bisect(200.0, 320.0, |t| {
        emissivity * dew::STEFAN_BOLTZMANN * (t.powi(4) - sky_t.powi(4)) + h * (t - air_t)
    })?;
    let delta = 0.01_f64;
    let dry_settings = dew::DewSettings {
        relative_humidity: echo_core::units::Dimensionless::new(0.05),
        initial_surface_temperature: echo_core::units::Temperature::new(t_eq + delta),
        duration: echo_core::units::Time::new(600.0),
        time_step: echo_core::units::Time::new(10.0),
        ..settings
    };
    let dry = dew::simulate_dew(&dry_settings).map_err(echo_lab::lab_err)?;
    let dry_end = dry.last().ok_or_else(|| LabError("no dry sample".into()))?;
    let rate = (4.0 * emissivity * dew::STEFAN_BOLTZMANN * t_eq.powi(3) + h) / capacity;
    let expected_decay = delta * (-rate * 600.0).exp();

    // Clear vs cloudy night.
    let cloudy_settings = dew::DewSettings {
        sky_temperature: echo_core::units::Temperature::new(285.0),
        ..settings
    };
    let cloudy = dew::simulate_dew(&cloudy_settings).map_err(echo_lab::lab_err)?;
    let cloudy_mass = cloudy.last().map(|s| s.dew_mass.value()).unwrap_or(0.0);
    let clear_vs_cloudy = if last.dew_mass.value() > cloudy_mass {
        1.0
    } else {
        0.0
    };

    // Low vs high relative humidity.
    let low_settings = dew::DewSettings {
        relative_humidity: echo_core::units::Dimensionless::new(0.4),
        ..settings
    };
    let high_settings = dew::DewSettings {
        relative_humidity: echo_core::units::Dimensionless::new(0.9),
        ..settings
    };
    let low = dew::simulate_dew(&low_settings).map_err(echo_lab::lab_err)?;
    let high = dew::simulate_dew(&high_settings).map_err(echo_lab::lab_err)?;
    let low_mass = low.last().map(|s| s.dew_mass.value()).unwrap_or(0.0);
    let high_mass = high.last().map(|s| s.dew_mass.value()).unwrap_or(0.0);
    let humidity_ok = if low_mass == 0.0 && high_mass > 0.0 {
        1.0
    } else {
        0.0
    };

    // Energy balance from the output samples: L_v m = C dT + integral Q_cool dt.
    let dt = 30.0_f64;
    let flux_vals: Vec<f64> = samples.iter().map(|s| s.cooling_flux.value()).collect();
    let q_integral = simpson_uniform(&flux_vals, dt);
    let capacity_term =
        capacity * (last.surface_temperature.value() - samples[0].surface_temperature.value());
    let latent_term = dew::LATENT_HEAT_VAPORIZATION * last.dew_mass.value();
    let residual = latent_term - (capacity_term + q_integral);
    let energy_scale = (latent_term.abs() + capacity_term.abs() + q_integral.abs()).max(1.0);

    // Camera image of dew on a leaf.
    let leaf = leaf_xyz();
    let droplet = white_xyz();
    let w = 192usize;
    let h_img = 128usize;
    let coverage = 1.0 - (-last.dew_mass.value() / 0.05).exp();
    let mut pixels = Vec::with_capacity(w * h_img);
    for row in 0..h_img {
        for col in 0..w {
            let x = col as f64 / w as f64;
            let y = row as f64 / h_img as f64;
            let drop = (-((x - 0.3).powi(2) + (y - 0.35).powi(2)) / 0.008).exp()
                + (-((x - 0.68).powi(2) + (y - 0.6).powi(2)) / 0.012).exp()
                + (-((x - 0.5).powi(2) + (y - 0.25).powi(2)) / 0.004).exp();
            let alpha = (coverage * drop.clamp(0.0, 1.0)).clamp(0.0, 1.0);
            pixels.push(mix_xyz(leaf, droplet, alpha * 0.8));
        }
    }
    let camera = make_camera(
        "dew_on_leaf",
        format!(
            "葉の表面の露（面積あたりの露量 {:.4} kg m^-2、朝の空の反射）",
            last.dew_mass.value()
        ),
        w,
        h_img,
        &pixels,
    )?;

    Ok(LabOutput {
        images: vec![camera],
        series: vec![
            Series::new(
                "surface_and_dew_point",
                "time (s)",
                "temperature (K)",
                samples
                    .iter()
                    .map(|s| (s.time.value(), s.surface_temperature.value()))
                    .collect(),
            ),
            Series::new(
                "dew_point",
                "time (s)",
                "temperature (K)",
                samples
                    .iter()
                    .map(|s| (s.time.value(), s.dew_point.value()))
                    .collect(),
            ),
            Series::new(
                "dew_mass",
                "time (s)",
                "dew mass per area (kg m^-2)",
                samples
                    .iter()
                    .map(|s| (s.time.value(), s.dew_mass.value()))
                    .collect(),
            ),
        ],
        checks: vec![
            Check::absolute(
                "Magnus dew point at 20 C and 50 % RH (deg C)",
                &["PH-09-056"],
                (
                    Evidence::Convergence,
                    "bisection root of Magnus e_s(T_d) = RH e_s(T)",
                ),
                model_td,
                root_c,
                1.0e-8,
            ),
            Check::relative(
                "linearised dry cooling decay after 600 s (K)",
                &["PH-09-056"],
                (
                    Evidence::Analytic,
                    "delta exp(-((4 eps sigma T_eq^3 + h)/C) t)",
                ),
                dry_end.surface_temperature.value() - t_eq,
                expected_decay,
                1.0e-4,
            ),
            Check::absolute(
                "clear night has more dew than cloudy night (1 = yes)",
                &["PH-09-056"],
                (
                    Evidence::Invariant,
                    "higher sky temperature reduces longwave cooling",
                ),
                clear_vs_cloudy,
                1.0,
                0.0,
            ),
            Check::absolute(
                "low RH has no dew, high RH has dew (1 = yes)",
                &["PH-09-056"],
                (
                    Evidence::Invariant,
                    "dew point threshold at RH = 40 % and 90 % (card PH-09-056)",
                ),
                humidity_ok,
                1.0,
                0.0,
            ),
            Check::absolute(
                "energy balance residual L_v m - C dT - integral Q dt (J m^-2)",
                &["PH-09-056"],
                (Evidence::Invariant, "C dT/dt = -Q_cool + L_v dm/dt"),
                residual,
                0.0,
                1.0e-6 * energy_scale,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 8: dust devil

fn dust_devil_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let circulation = param(p, "atmos.local_winds.vortex_circulation")?;
    let core_radius = param(p, "atmos.local_winds.vortex_core_radius")?;
    let density = param(p, "atmos.local_winds.vortex_air_density")?;
    let column_height = param(p, "atmos.local_winds.dust_column_height")?;

    let vortex = RankineVortex {
        circulation: Circulation::new(circulation),
        core_radius: echo_core::units::Length::new(core_radius),
        density: echo_core::units::Density::new(density),
    };
    vortex.validate().map_err(echo_lab::lab_err)?;

    let mut vel_points = Vec::new();
    let mut pressure_points = Vec::new();
    for i in 0..=200 {
        let r = core_radius * (0.01 * 1000.0_f64.powf(i as f64 / 200.0));
        let v = vortex
            .tangential_velocity(echo_core::units::Length::new(r))
            .map_err(echo_lab::lab_err)?;
        let dp = vortex
            .pressure_deficit(echo_core::units::Length::new(r))
            .map_err(echo_lab::lab_err)?;
        vel_points.push((r, v.value()));
        pressure_points.push((r, dp.value()));
    }

    // Independent numerical integration of the cyclostrophic balance.
    let v_r = circulation / (2.0 * PI * core_radius);
    let mut outer = vec![0.0_f64; 4001];
    for (j, val) in outer.iter_mut().enumerate() {
        let s = j as f64 * 100000.0_f64.ln() / 4000.0;
        let r = core_radius * s.exp();
        let v = circulation / (2.0 * PI * r);
        // d(dp)/ds = -rho v^2 (integrate from infinity inward).
        *val = -density * v * v;
    }
    let ds = 100000.0_f64.ln() / 4000.0;
    let outer_integral = -simpson_uniform(&outer, ds);
    let inner_n = 4000usize;
    let dr = core_radius / inner_n as f64;
    let mut inner_sum = 0.0_f64;
    for j in 0..inner_n {
        let r = (j as f64 + 0.5) * dr;
        let v = circulation * r / (2.0 * PI * core_radius * core_radius);
        inner_sum += density * v * v / r * dr;
    }
    let expected_center_deficit = outer_integral.abs() + inner_sum;
    let model_center = vortex
        .pressure_deficit(echo_core::units::Length::new(0.0))
        .map_err(echo_lab::lab_err)?
        .value();
    let analytic_center = density * v_r * v_r;

    // 1/r decay outside the core.
    let r2 = 2.0 * core_radius;
    let r3 = 3.0 * core_radius;
    let v2 = vortex
        .tangential_velocity(echo_core::units::Length::new(r2))
        .map_err(echo_lab::lab_err)?
        .value();
    let v3 = vortex
        .tangential_velocity(echo_core::units::Length::new(r3))
        .map_err(echo_lab::lab_err)?
        .value();
    let decay_ratio = (v2 * r2) / (v3 * r3);

    // Circulation sign reversal.
    let reversed = RankineVortex {
        circulation: Circulation::new(-circulation),
        ..vortex
    };
    let v_rev = reversed
        .tangential_velocity(echo_core::units::Length::new(1.5 * core_radius))
        .map_err(echo_lab::lab_err)?
        .value();
    let v_ref = vortex
        .tangential_velocity(echo_core::units::Length::new(1.5 * core_radius))
        .map_err(echo_lab::lab_err)?
        .value();
    let sign_ratio = v_ref / v_rev;

    let edge_deficit = vortex
        .pressure_deficit(echo_core::units::Length::new(core_radius))
        .map_err(echo_lab::lab_err)?
        .value();
    let edge_ratio = edge_deficit / model_center;

    // Pressure deficit maximum at the centre and monotone decreasing outward.
    let mut monotone = 1.0;
    let mut previous = f64::INFINITY;
    for &frac in &[0.0_f64, 0.25, 0.5, 1.0, 2.0, 5.0] {
        let dp = vortex
            .pressure_deficit(echo_core::units::Length::new(frac * core_radius))
            .map_err(echo_lab::lab_err)?
            .value();
        if dp >= previous && frac > 0.0 {
            monotone = 0.0;
        }
        previous = dp;
    }

    // Camera image of the dust column.
    let sky = sky_xyz();
    let dirt = dust_xyz();
    let ground = mix_xyz(leaf_xyz(), dirt, 0.5);
    let w = 240usize;
    let h = 180usize;
    let base_c = 0.002_f64;
    let mut pixels = Vec::with_capacity(w * h);
    for row in 0..h {
        let z_frac = 1.0 - row as f64 / (h - 1) as f64;
        let z = z_frac * 2.5 * column_height;
        for col in 0..w {
            let x = (col as f64 / (w - 1) as f64 - 0.5) * 10.0 * core_radius;
            // Dust mass along the line of sight, out to five core radii on either side.
            let ds = 0.25 * core_radius;
            let mut mass = 0.0;
            for i in -20..=20 {
                let s = f64::from(i) * ds;
                mass += ds
                    * dust_devil::dust_concentration(
                        &vortex,
                        echo_core::units::Length::new(x.hypot(s)),
                        echo_core::units::Length::new(z),
                        base_c,
                        echo_core::units::Length::new(column_height),
                    )
                    .map_err(echo_lab::lab_err)?;
            }
            let alpha = 1.0 - (-DUST_EXTINCTION_M2_KG * mass).exp();
            let background = if z < 0.15 * column_height {
                ground
            } else {
                sky
            };
            pixels.push(mix_xyz(background, dirt, alpha));
        }
    }
    let camera = make_camera(
        "dust_column",
        format!(
            "塵旋風の塵の柱（半径 0–{:.0} m、高さ 0–{:.0} m、基準濃度 {:.4} kg m^-3）",
            5.0 * core_radius,
            2.5 * column_height,
            base_c
        ),
        w,
        h,
        &pixels,
    )?;

    Ok(LabOutput {
        images: vec![camera],
        series: vec![
            Series::new(
                "tangential_velocity",
                "radius (m)",
                "v_theta (m s^-1)",
                vel_points,
            ),
            Series::new(
                "pressure_deficit",
                "radius (m)",
                "pressure deficit (Pa)",
                pressure_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "centre pressure deficit by independent quadrature (Pa)",
                &["PH-09-052"],
                (
                    Evidence::Convergence,
                    "Simpson integration of dp/dr = rho v^2 / r from r = infinity inward",
                ),
                model_center,
                expected_center_deficit,
                1.0e-6,
            ),
            Check::relative(
                "centre pressure deficit rho v_R^2 (Pa)",
                &["PH-09-052"],
                (
                    Evidence::Analytic,
                    "cyclostrophic balance for a Rankine vortex gives rho v_R^2",
                ),
                model_center,
                analytic_center,
                1.0e-12,
            ),
            Check::relative(
                "outer 1/r decay product v theta * r / (Gamma / 2 pi)",
                &["PH-09-052"],
                (Evidence::Analytic, "v_theta = Gamma / (2 pi r) for r > R"),
                decay_ratio,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "circulation sign reversal ratio (1)",
                &["PH-09-052"],
                (Evidence::Analytic, "v_theta is linear in Gamma"),
                sign_ratio,
                -1.0,
                1.0e-12,
            ),
            Check::relative(
                "core-edge to centre pressure deficit ratio (1)",
                &["PH-09-052"],
                (
                    Evidence::Analytic,
                    "inner Rankine profile gives Delta p(R) = Delta p(0) / 2",
                ),
                edge_ratio,
                0.5,
                1.0e-12,
            ),
            Check::absolute(
                "pressure deficit decreases monotonically outward (1 = yes)",
                &["PH-09-052"],
                (
                    Evidence::Invariant,
                    "low pressure at the vortex centre, monotone to ambient",
                ),
                monotone,
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 9: urban heat island

fn urban_heat_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let qf = param(p, "atmos.local_winds.urban_anthropogenic_heat")?;
    let albedo = p.get_f64("atmos.local_winds.urban_albedo")?;
    let building_height = param(p, "atmos.local_winds.building_height")?;
    let urban_capacity = param(p, "atmos.local_winds.urban_storage_capacity")?;
    let rural_beta = p.get_f64("atmos.local_winds.rural_evaporative_fraction")?;
    let solar = param(p, "atmos.local_winds.urban_solar_flux")?;

    let street_width = 20.0_f64;
    let svf = urban_heat::street_canyon_sky_view_factor(
        echo_core::units::Length::new(building_height),
        echo_core::units::Length::new(street_width),
    )
    .map_err(echo_lab::lab_err)?;

    let air_t = 290.0_f64;
    let sky_t = 265.0_f64;
    let urban = SurfaceSettings {
        albedo: echo_core::units::Dimensionless::new(albedo),
        sky_view_factor: svf,
        evaporative_fraction: echo_core::units::Dimensionless::new(0.1),
        storage_capacity: SurfaceHeatCapacity::new(urban_capacity),
        anthropogenic_heat: HeatFlux::new(qf),
        emissivity: echo_core::units::Dimensionless::new(0.9),
        heat_transfer: HeatTransferCoefficient::new(15.0),
    };
    let rural = SurfaceSettings {
        albedo: echo_core::units::Dimensionless::new(0.25),
        sky_view_factor: echo_core::units::Dimensionless::new(1.0),
        evaporative_fraction: echo_core::units::Dimensionless::new(rural_beta),
        storage_capacity: SurfaceHeatCapacity::new(300000.0),
        anthropogenic_heat: HeatFlux::new(0.0),
        emissivity: echo_core::units::Dimensionless::new(0.95),
        heat_transfer: HeatTransferCoefficient::new(15.0),
    };
    let settings = UrbanHeatSettings {
        solar_flux: HeatFlux::new(solar),
        air_temperature: echo_core::units::Temperature::new(air_t),
        sky_temperature: echo_core::units::Temperature::new(sky_t),
        period: echo_core::units::Time::new(86400.0),
        time_step: echo_core::units::Time::new(150.0),
        urban,
        rural,
    };
    let samples = urban_heat::simulate_urban_heat(&settings, 10).map_err(echo_lab::lab_err)?;
    let n_samp = samples.len();
    let dt = 150.0_f64;

    // Conservative integration over the last day for the urban surface.
    let mut source = Vec::with_capacity(n_samp);
    for s in &samples {
        let f = s.urban_fluxes;
        source.push(
            f.net_radiation.value() + f.anthropogenic.value()
                - f.sensible.value()
                - f.latent.value(),
        );
    }
    let integrated = simpson_uniform(&source, dt);
    let stored = urban_capacity
        * (samples[n_samp - 1].urban_temperature.value() - samples[0].urban_temperature.value());
    let budget_residual = integrated - stored;
    let mut abs_flux = Vec::with_capacity(n_samp);
    for s in &samples {
        let f = s.urban_fluxes;
        abs_flux.push(
            f.net_radiation.value().abs()
                + f.anthropogenic.value().abs()
                + f.sensible.value().abs()
                + f.latent.value().abs(),
        );
    }
    let energy_scale = simpson_uniform(&abs_flux, dt).max(1.0);

    // Single-layer exponential response.
    let storage = urban_heat::single_layer_response(
        echo_core::units::Temperature::new(air_t),
        HeatFlux::new(100.0),
        SurfaceHeatCapacity::new(500000.0),
        HeatTransferCoefficient::new(10.0),
        echo_core::units::Temperature::new(air_t),
        echo_core::units::Time::new(30.0),
        200,
    )
    .map_err(echo_lab::lab_err)?;
    let storage_last = storage
        .last()
        .ok_or_else(|| LabError("no storage sample".into()))?;
    let expected_rise = 10.0_f64 * (1.0 - (-10.0_f64 * 6000.0_f64 / 500000.0_f64).exp());

    // Night-time mean UHI.
    let mean_night_uhi = |v: &[urban_heat::UrbanHeatSample]| -> f64 {
        let omega = 2.0 * PI / 86400.0;
        let mut sum = 0.0;
        let mut count = 0usize;
        for s in v {
            if (omega * s.time.value()).sin() <= 0.0 {
                sum += s.urban_temperature.value() - s.rural_temperature.value();
                count += 1;
            }
        }
        if count > 0 { sum / count as f64 } else { 0.0 }
    };
    let night_uhi = mean_night_uhi(&samples);

    // Anthropogenic heat sign.
    let no_qf_settings = UrbanHeatSettings {
        urban: SurfaceSettings {
            anthropogenic_heat: HeatFlux::new(0.0),
            ..urban
        },
        ..settings
    };
    let no_qf = urban_heat::simulate_urban_heat(&no_qf_settings, 10).map_err(echo_lab::lab_err)?;
    let qf_ok = if night_uhi > mean_night_uhi(&no_qf) {
        1.0
    } else {
        0.0
    };

    // Building height (sky view factor) sign.
    let low_settings = UrbanHeatSettings {
        urban: SurfaceSettings {
            sky_view_factor: urban_heat::street_canyon_sky_view_factor(
                echo_core::units::Length::new(5.0),
                echo_core::units::Length::new(street_width),
            )
            .map_err(echo_lab::lab_err)?,
            ..urban
        },
        ..settings
    };
    let tall_settings = UrbanHeatSettings {
        urban: SurfaceSettings {
            sky_view_factor: urban_heat::street_canyon_sky_view_factor(
                echo_core::units::Length::new(60.0),
                echo_core::units::Length::new(street_width),
            )
            .map_err(echo_lab::lab_err)?,
            ..urban
        },
        ..settings
    };
    let low = urban_heat::simulate_urban_heat(&low_settings, 10).map_err(echo_lab::lab_err)?;
    let tall = urban_heat::simulate_urban_heat(&tall_settings, 10).map_err(echo_lab::lab_err)?;
    let height_ok = if mean_night_uhi(&tall) > mean_night_uhi(&low) {
        1.0
    } else {
        0.0
    };

    // Series.
    let urban_points: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.time.value(), s.urban_temperature.value()))
        .collect();
    let rural_points: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| (s.time.value(), s.rural_temperature.value()))
        .collect();
    let uhi_points: Vec<(f64, f64)> = samples
        .iter()
        .map(|s| {
            (
                s.time.value(),
                s.urban_temperature.value() - s.rural_temperature.value(),
            )
        })
        .collect();

    // Diagnostic image of the UHI diurnal cycle (time x rows of urban/rural).
    let w = 192usize;
    let h = 128usize;
    let mut field = Vec::with_capacity(w * h);
    let uhi_min = uhi_points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
    let uhi_max = uhi_points
        .iter()
        .map(|p| p.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let range = (uhi_max - uhi_min).max(1.0e-9);
    for row in 0..h {
        for col in 0..w {
            let idx = col * (n_samp - 1) / (w - 1);
            let base = (uhi_points[idx].1 - uhi_min) / range;
            let row_shift = 0.05 * (row as f64 / h as f64 - 0.5);
            field.push(base + row_shift);
        }
    }
    let diagnostic = LabImage::false_color(
        "urban_heat_island_cycle",
        format!(
            "都市と郊外の気温差 UHI (K) の日変化、{:.2}〜{:.2} K（横軸 0–24 h）",
            uhi_min, uhi_max
        ),
        w,
        h,
        &field,
        (-0.2, 1.2),
    )?;

    Ok(LabOutput {
        images: vec![diagnostic],
        series: vec![
            Series::new(
                "urban_temperature",
                "time (s)",
                "temperature (K)",
                urban_points,
            ),
            Series::new(
                "rural_temperature",
                "time (s)",
                "temperature (K)",
                rural_points,
            ),
            Series::new(
                "urban_heat_island",
                "time (s)",
                "temperature difference (K)",
                uhi_points,
            ),
        ],
        checks: vec![
            Check::absolute(
                "last-day urban energy balance residual (J m^-2)",
                &["PH-09-057"],
                (
                    Evidence::Invariant,
                    "Q* + Q_F = Q_H + Q_E + C dT/dt integrated with Simpson's rule",
                ),
                budget_residual,
                0.0,
                1.0e-7 * energy_scale,
            ),
            Check::relative(
                "single-layer exponential temperature rise after 6000 s (K)",
                &["PH-09-057"],
                (Evidence::Analytic, "F/h (1 - exp(-h t/C))"),
                storage_last.temperature.value() - air_t,
                expected_rise,
                1.0e-9,
            ),
            Check::absolute(
                "anthropogenic heat increases night-time UHI (1 = yes)",
                &["PH-09-057"],
                (Evidence::Invariant, "Q_F > 0 warms the urban canopy"),
                qf_ok,
                1.0,
                0.0,
            ),
            Check::absolute(
                "taller buildings reduce sky view and raise night-time UHI (1 = yes)",
                &["PH-09-057"],
                (
                    Evidence::Invariant,
                    "smaller sky view factor reduces longwave cooling",
                ),
                height_ok,
                1.0,
                0.0,
            ),
            Check::relative(
                "street-canyon sky view factor at H = W = 20 m (1)",
                &["PH-09-057"],
                (Evidence::Analytic, "1 / sqrt(1 + (H/W)^2) = cos(atan(H/W))"),
                svf.value(),
                1.0 / 2.0_f64.sqrt(),
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}
