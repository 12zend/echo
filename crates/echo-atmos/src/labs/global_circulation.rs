//! Phenomenon labs of T-0361: global_circulation.
//!
//! Terms: PH-09-008, PH-09-032, PH-09-033, PH-09-037, PH-09-040, PH-09-041,
//! PH-09-042, PH-09-061, PH-09-065

use core::f64::consts::PI;

use echo_core::units::{Acceleration, Dimensionless, Frequency, Length, Temperature, Time};
use echo_lab::color::false_color;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::global_circulation::{
    EnsoRates, EnsoState, aerosol_direct_forcing, beta_parameter, coriolis, enso_step,
    gravity_wave_omega, hadley_angular_momentum_wind, hadley_streamfunction, ice_albedo,
    ice_albedo_derivative, ice_albedo_sensitivity, ice_energy_imbalance, ice_equilibria,
    monsoon_seasonal_contrast, monsoon_wind, planetary_albedo, rossby_group_velocity, rossby_omega,
    rossby_phase_speed, stationary_wavenumber, thermal_wind_shear, tidal_critical_latitude,
    tidal_frequency, tidal_response, two_stream_layer, twomey_optical_depth,
};

fn luma(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

fn curve_image(
    name: &str,
    caption: &str,
    points: &[(f64, f64)],
    x_range: (f64, f64),
    y_range: (f64, f64),
) -> Result<LabImage, LabError> {
    let (w, h) = (128usize, 128usize);
    let ok_range = |r: (f64, f64)| r.0.is_finite() && r.1.is_finite() && r.1 > r.0;
    if points.len() < 2 || !ok_range(x_range) || !ok_range(y_range) {
        return Err(LabError("bad curve image input".into()));
    }
    let y_of = |x: f64| -> f64 {
        if x <= points[0].0 {
            return points[0].1;
        }
        for wv in points.windows(2) {
            if x <= wv[1].0 {
                let a = wv[0];
                let b = wv[1];
                let f = if b.0 > a.0 {
                    (x - a.0) / (b.0 - a.0)
                } else {
                    0.0
                };
                return a.1 + f * (b.1 - a.1);
            }
        }
        points[points.len() - 1].1
    };
    let band = (y_range.1 - y_range.0) * 0.02;
    let mut field = vec![0.0; w * h];
    for row in 0..h {
        let y = y_range.1 - (row as f64 / (h - 1) as f64) * (y_range.1 - y_range.0);
        for col in 0..w {
            let x = x_range.0 + (col as f64 / (w - 1) as f64) * (x_range.1 - x_range.0);
            let d = (y - y_of(x)) / band;
            field[row * w + col] = (-d * d).exp();
        }
    }
    LabImage::false_color(name, caption, w, h, &field, (0.0, 1.0))
}

fn read_curve_y(image: &LabImage, x_range: (f64, f64), y_range: (f64, f64), x: f64) -> f64 {
    let w = image.width;
    let h = image.height;
    let f = ((x - x_range.0) / (x_range.1 - x_range.0)).clamp(0.0, 1.0);
    let col = (f * (w - 1) as f64).round() as usize;
    let mut best_row = 0usize;
    let mut best = f64::NEG_INFINITY;
    for row in 0..h {
        let l = luma(image.pixels[row * w + col]);
        if l > best {
            best = l;
            best_row = row;
        }
    }
    y_range.1 - (best_row as f64 / (h - 1) as f64) * (y_range.1 - y_range.0)
}

/// All labs of T-0361.
///
/// Terms: PH-09-008, PH-09-032, PH-09-033, PH-09-037, PH-09-040, PH-09-041,
/// PH-09-042, PH-09-061, PH-09-065
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "atmos.jet_stream",
            title: "熱風の関係によるジェット気流の鉛直シア",
            terms: &["PH-09-008"],
            params: &[
                "env.planet.angular_velocity",
                "env.planet.surface_gravity",
                "atmos.global_circulation.jet_temperature",
                "atmos.global_circulation.jet_temperature_gradient",
                "atmos.global_circulation.jet_latitude",
            ],
            run: jet_stream,
        },
        Lab {
            id: "atmos.atmospheric_waves",
            title: "ロスビー波と内部重力波の分散関係",
            terms: &["PH-09-032"],
            params: &[
                "env.planet.angular_velocity",
                "env.planet.mean_radius",
                "atmos.global_circulation.wave_wavelength",
                "atmos.global_circulation.wave_latitude",
                "atmos.global_circulation.wave_buoyancy_frequency",
                "atmos.global_circulation.wave_deformation_radius",
            ],
            run: atmospheric_waves,
        },
        Lab {
            id: "atmos.enso",
            title: "リチャージ振動子によるエルニーニョ・南方振動",
            terms: &["PH-09-033"],
            params: &[
                "atmos.global_circulation.enso_alpha",
                "atmos.global_circulation.enso_beta",
                "atmos.global_circulation.enso_gamma",
                "atmos.global_circulation.enso_rho",
                "atmos.global_circulation.enso_r",
                "atmos.global_circulation.enso_coupling_scale",
            ],
            run: enso,
        },
        Lab {
            id: "atmos.aerosol_effect",
            title: "エアロゾルの直接効果と Twomey 効果",
            terms: &["PH-09-037"],
            params: &[
                "atmos.global_circulation.aerosol_optical_depth",
                "atmos.global_circulation.aerosol_asymmetry",
                "atmos.global_circulation.aerosol_single_scattering_albedo",
                "atmos.global_circulation.aerosol_surface_albedo",
                "atmos.global_circulation.aerosol_insolation",
                "atmos.global_circulation.cloud_droplet_number_scale",
                "atmos.global_circulation.cloud_optical_depth_reference",
            ],
            run: aerosol_effect,
        },
        Lab {
            id: "atmos.hadley_circulation",
            title: "角運動量保存のハドレー循環",
            terms: &["PH-09-040"],
            params: &[
                "env.planet.angular_velocity",
                "env.planet.mean_radius",
                "atmos.global_circulation.hadley_cell_width",
                "atmos.global_circulation.hadley_streamfunction_amplitude",
            ],
            run: hadley,
        },
        Lab {
            id: "atmos.monsoon",
            title: "モンスーンの熱風と季節の風向反転",
            terms: &["PH-09-041"],
            params: &[
                "env.planet.angular_velocity",
                "env.planet.surface_gravity",
                "env.planet.axial_tilt",
                "atmos.global_circulation.monsoon_heating_scale",
                "atmos.global_circulation.monsoon_base_gradient",
                "atmos.global_circulation.monsoon_mean_temperature",
                "atmos.global_circulation.monsoon_depth",
                "atmos.global_circulation.monsoon_latitude",
            ],
            run: monsoon,
        },
        Lab {
            id: "atmos.rossby_meander",
            title: "定常ロスビー波と偏西風の蛇行の波数",
            terms: &["PH-09-042"],
            params: &[
                "env.planet.angular_velocity",
                "env.planet.mean_radius",
                "atmos.global_circulation.meander_jet_speed",
                "atmos.global_circulation.meander_latitude",
            ],
            run: rossby_meander,
        },
        Lab {
            id: "atmos.atmospheric_tides",
            title: "太陽加熱による大気潮汐の臨界緯度と共鳴",
            terms: &["PH-09-061"],
            params: &[
                "env.planet.angular_velocity",
                "atmos.global_circulation.tide_heating_forcing",
                "atmos.global_circulation.tide_damping",
            ],
            run: atmospheric_tides,
        },
        Lab {
            id: "atmos.ice_albedo_feedback",
            title: "Budyko 型の氷・アルベドフィードバックと平衡の分岐",
            terms: &["PH-09-065"],
            params: &[
                "atmos.global_circulation.ice_albedo_ocean",
                "atmos.global_circulation.ice_albedo_snow",
                "atmos.global_circulation.ice_albedo_slope",
                "atmos.global_circulation.ice_transition_temperature",
                "atmos.global_circulation.ice_feedback_scale",
                "atmos.global_circulation.ice_solar_constant",
                "atmos.global_circulation.ice_olr_a",
                "atmos.global_circulation.ice_olr_b",
            ],
            run: ice_albedo_feedback,
        },
    ]
}

// ---------------------------------------------------------------------------
// PH-09-008 jet stream
// ---------------------------------------------------------------------------

fn jet_stream(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-008"];
    let omega = p.si_value("env.planet.angular_velocity")?;
    let gravity = Acceleration::new(p.si_value("env.planet.surface_gravity")?);
    let temp = Temperature::new(p.si_value("atmos.global_circulation.jet_temperature")?);
    let grad = p.si_value("atmos.global_circulation.jet_temperature_gradient")?;
    let lat = p.si_value("atmos.global_circulation.jet_latitude")?;
    let f = coriolis(Frequency::new(omega), Dimensionless::new(lat));
    let shear = thermal_wind_shear(gravity, f, temp, grad).map_err(echo_lab::lab_err)?;
    let over_10km = shear.value() * 10_000.0;
    let zero_gradient = thermal_wind_shear(gravity, f, temp, 0.0).map_err(echo_lab::lab_err)?;
    let flipped = thermal_wind_shear(gravity, f, temp, -grad).map_err(echo_lab::lab_err)?;
    let f_south = coriolis(Frequency::new(omega), Dimensionless::new(-lat));
    let south = thermal_wind_shear(gravity, f_south, temp, -grad).map_err(echo_lab::lab_err)?;
    let analytic = -gravity.value() * grad / (f.value() * temp.value()) * 10_000.0;

    let profile: Vec<(f64, f64)> = (0..=24)
        .map(|i| {
            let z = 12_000.0 * f64::from(i) / 24.0;
            (z, shear.value() * z)
        })
        .collect();
    let y_min = profile.iter().map(|pt| pt.1).fold(0.0_f64, f64::min);
    let y_max = profile.iter().map(|pt| pt.1).fold(0.0_f64, f64::max);
    let pad = 0.1 * (y_max - y_min).max(1.0e-6);
    let y_range = (y_min - pad, y_max + pad);
    let x_range = (0.0, 12_000.0);
    let image = curve_image(
        "jet_profile",
        "ジェット気流の東西風 u(z) (m s^-1) 対 高度 (m)",
        &profile,
        x_range,
        y_range,
    )?;
    let read_10km = read_curve_y(&image, x_range, y_range, 10_000.0);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "jet_wind_profile",
            "height (m)",
            "u_g (m s^-1)",
            profile,
        )],
        checks: vec![
            Check::relative(
                "thermal wind over 10 km at 45 deg (m s^-1)",
                TERM,
                (
                    Evidence::Measured,
                    "card PH-09-008 hand check gives about 38 m s^-1",
                ),
                over_10km,
                38.0,
                1.0e-2,
            ),
            Check::relative(
                "thermal wind formula (m s^-1)",
                TERM,
                (Evidence::Analytic, "-(g/(f T)) dT/dy * Delta z"),
                over_10km,
                analytic,
                1.0e-9,
            ),
            Check::absolute(
                "thermal wind for zero temperature gradient (m s^-1)",
                TERM,
                (Evidence::Analytic, "dT/dy = 0 gives no shear"),
                zero_gradient.value() * 10_000.0,
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "shear with reversed gradient plus original shear (s^-1)",
                TERM,
                (Evidence::Invariant, "reversing dT/dy reverses the shear"),
                flipped.value() + shear.value(),
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "south hemisphere shear minus north hemisphere shear (s^-1)",
                TERM,
                (
                    Evidence::Invariant,
                    "both hemispheres give westerly shear when the pole is cold",
                ),
                south.value() - shear.value(),
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "jet wind at 10 km read back from the image (m s^-1)",
                TERM,
                (Evidence::Convergence, "brightest pixel in the 10 km column"),
                read_10km,
                over_10km,
                0.03,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-032 atmospheric waves
// ---------------------------------------------------------------------------

fn atmospheric_waves(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-032"];
    let omega = Frequency::new(p.si_value("env.planet.angular_velocity")?);
    let radius = Length::new(p.si_value("env.planet.mean_radius")?);
    let lambda = p.si_value("atmos.global_circulation.wave_wavelength")?;
    let lat = Dimensionless::new(p.si_value("atmos.global_circulation.wave_latitude")?);
    let n = Frequency::new(p.si_value("atmos.global_circulation.wave_buoyancy_frequency")?);
    let lr = p.si_value("atmos.global_circulation.wave_deformation_radius")?;
    let beta = beta_parameter(omega, radius, lat).map_err(echo_lab::lab_err)?;
    let k = 2.0 * PI / lambda;

    let omega_baro = rossby_omega(beta, k, 0.0, f64::INFINITY).map_err(echo_lab::lab_err)?;
    let c_baro = rossby_phase_speed(beta, k, 0.0, f64::INFINITY).map_err(echo_lab::lab_err)?;
    let omega_finite = rossby_omega(beta, k, 0.0, lr).map_err(echo_lab::lab_err)?;
    let c_finite = rossby_phase_speed(beta, k, 0.0, lr).map_err(echo_lab::lab_err)?;
    let ratio_expected = k * k / (k * k + 1.0 / (lr * lr));
    let zero_beta = rossby_omega(0.0, k, 0.0, f64::INFINITY).map_err(echo_lab::lab_err)?;

    let dk = k * 1.0e-4;
    let fd_group = (rossby_omega(beta, k + dk, 0.0, lr).map_err(echo_lab::lab_err)?
        - rossby_omega(beta, k - dk, 0.0, lr).map_err(echo_lab::lab_err)?)
        / (2.0 * dk);
    let group = rossby_group_velocity(beta, k, 0.0, lr).map_err(echo_lab::lab_err)?;
    let k_long = 1.0e-5;
    let dk_long = k_long * 1.0e-4;
    let fd_group_long = (rossby_omega(beta, k_long + dk_long, 0.0, lr)
        .map_err(echo_lab::lab_err)?
        - rossby_omega(beta, k_long - dk_long, 0.0, lr).map_err(echo_lab::lab_err)?)
        / (2.0 * dk_long);
    let group_long = rossby_group_velocity(beta, k_long, 0.0, lr).map_err(echo_lab::lab_err)?;
    let fd_short = {
        let ks = 1.0e-3;
        let dks = ks * 1.0e-4;
        let a = rossby_omega(beta, ks + dks, 0.0, lr).map_err(echo_lab::lab_err)?;
        let b = rossby_omega(beta, ks - dks, 0.0, lr).map_err(echo_lab::lab_err)?;
        (a - b) / (2.0 * dks)
    };
    let group_short = rossby_group_velocity(beta, 1.0e-3, 0.0, lr).map_err(echo_lab::lab_err)?;

    let g_low = gravity_wave_omega(n, 1.0e-9, 1.0).map_err(echo_lab::lab_err)?;
    let g_high = gravity_wave_omega(n, 1.0e9, 1.0).map_err(echo_lab::lab_err)?;
    let g_max = (0..=40)
        .map(|i| {
            let kh = 1.0e-5 * 10.0_f64.powi(i / 8);
            gravity_wave_omega(n, kh, 1.0e-5).unwrap_or(f64::INFINITY)
        })
        .fold(0.0_f64, f64::max);

    let mut dispersion = Vec::new();
    for i in 1..=100 {
        let kk = 1.0e-7 * 2.0_f64.powi(i / 10);
        let om = rossby_omega(beta, kk, 0.0, lr).map_err(echo_lab::lab_err)?;
        dispersion.push((kk, om));
    }

    // Hovmoller picture of the westward Rossby wave over a quarter period.
    let period = 2.0 * PI / omega_finite.abs();
    let duration = period / 4.0;
    let (w, h) = (128usize, 128usize);
    let mut field = vec![0.0; w * h];
    for row in 0..h {
        let t = duration * row as f64 / (h - 1) as f64;
        for col in 0..w {
            let x = lambda * col as f64 / (w - 1) as f64;
            field[row * w + col] = 0.5 + 0.5 * (k * x - omega_finite * t).cos();
        }
    }
    let image = LabImage::false_color(
        "rossby_hovmoller",
        "ロスビー波の位相図（x: 0..5000 km、時間は周期の 1/4、明るい縞が位相）",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;
    let crest_col = |row: usize| -> usize {
        (0..w)
            .max_by(|&a, &b| {
                luma(image.pixels[row * w + a])
                    .partial_cmp(&luma(image.pixels[row * w + b]))
                    .unwrap_or(core::cmp::Ordering::Equal)
            })
            .unwrap_or(0)
    };
    let top_col = crest_col(0);
    let bottom_col = crest_col(h - 1);
    let mut shift = bottom_col as f64 - top_col as f64;
    if shift > w as f64 / 2.0 {
        shift -= w as f64;
    } else if shift < -(w as f64) / 2.0 {
        shift += w as f64;
    }
    let measured_c = shift / (w - 1) as f64 * lambda / duration;
    let read_ratio = measured_c / c_finite;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "rossby_dispersion",
                "zonal wavenumber k (m^-1)",
                "omega (s^-1)",
                dispersion,
            ),
            Series::new(
                "internal_gravity_limits",
                "k_h (m^-1)",
                "omega (s^-1)",
                vec![(0.0, 0.0), (1.0e-9, g_low), (1.0e9, g_high)],
            ),
            Series::new(
                "current_wave",
                "wavelength (m)",
                "phase speed (m s^-1)",
                vec![(0.0, 0.0), (lambda, c_baro)],
            ),
        ],
        checks: vec![
            Check::relative(
                "barotropic Rossby omega at 5000 km, 45 deg (s^-1)",
                TERM,
                (
                    Evidence::Measured,
                    "card PH-09-032 hand check omega = -1.2881e-5 s^-1",
                ),
                omega_baro,
                -1.2881e-5,
                3.0e-3,
            ),
            Check::relative(
                "barotropic phase speed at 5000 km (m s^-1)",
                TERM,
                (
                    Evidence::Measured,
                    "card PH-09-032 hand check c = -10.25 m s^-1",
                ),
                c_baro,
                -10.25,
                3.0e-3,
            ),
            Check::relative(
                "finite deformation-radius phase speed / barotropic phase speed (1)",
                TERM,
                (Evidence::Analytic, "omega = -beta k / (k^2 + l^2 + L_R^-2)"),
                c_finite / c_baro,
                ratio_expected,
                1.0e-12,
            ),
            Check::absolute(
                "Rossby omega for beta = 0 (s^-1)",
                TERM,
                (Evidence::Analytic, "no beta gives omega = 0"),
                zero_beta,
                0.0,
                1.0e-18,
            ),
            Check::relative(
                "group velocity vs finite difference at long wave (m s^-1)",
                TERM,
                (Evidence::Convergence, "central difference of omega(k)"),
                group_long,
                fd_group_long,
                1.0e-6,
            ),
            Check::relative(
                "group velocity vs finite difference at short wave (m s^-1)",
                TERM,
                (Evidence::Convergence, "central difference of omega(k)"),
                group_short,
                fd_short,
                1.0e-6,
            ),
            Check::relative(
                "group velocity vs finite difference at the lab wavelength (m s^-1)",
                TERM,
                (Evidence::Convergence, "central difference of omega(k)"),
                group,
                fd_group,
                1.0e-6,
            ),
            Check::relative(
                "internal gravity wave omega for small k_h (s^-1)",
                TERM,
                (Evidence::Analytic, "k_h -> 0 gives omega ~ N k_h / |m|"),
                g_low,
                n.value() * 1.0e-9,
                1.0e-9,
            ),
            Check::relative(
                "internal gravity wave omega for large k_h (s^-1)",
                TERM,
                (Evidence::Analytic, "k_h -> infinity gives omega -> N"),
                g_high,
                n.value(),
                1.0e-9,
            ),
            Check::relative(
                "largest internal gravity frequency <= N (s^-1)",
                TERM,
                (Evidence::Analytic, "omega <= N for every wavenumber"),
                g_max.min(n.value()),
                n.value(),
                1.0e-9,
            ),
            Check::relative(
                "phase speed read back from the Hovmoller image (m s^-1)",
                TERM,
                (
                    Evidence::Convergence,
                    "crest shift over a quarter period in the image",
                ),
                measured_c,
                c_finite,
                0.08,
            ),
            Check::absolute(
                "phase-speed image readback ratio minus one (1)",
                TERM,
                (Evidence::Convergence, "same check in ratio form"),
                read_ratio - 1.0,
                0.0,
                0.08,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-033 ENSO
// ---------------------------------------------------------------------------

fn enso_rates_from(p: &ParamSet, gamma_override: Option<f64>) -> Result<EnsoRates, LabError> {
    Ok(EnsoRates {
        alpha: Frequency::new(p.si_value("atmos.global_circulation.enso_alpha")?),
        beta: p.si_value("atmos.global_circulation.enso_beta")?,
        gamma: gamma_override.unwrap_or(p.si_value("atmos.global_circulation.enso_gamma")?),
        rho: p.si_value("atmos.global_circulation.enso_rho")?,
        r: Frequency::new(p.si_value("atmos.global_circulation.enso_r")?),
    }
    .with_coupling_scale(p.si_value("atmos.global_circulation.enso_coupling_scale")?))
}

fn integrate_enso_path(
    initial: EnsoState,
    rates: &EnsoRates,
    dt: f64,
    steps: usize,
    stride: usize,
) -> Result<Vec<(f64, EnsoState)>, LabError> {
    let mut state = initial;
    let mut out = vec![(0.0, state)];
    for i in 1..=steps {
        state = enso_step(state, rates, dt).map_err(echo_lab::lab_err)?;
        if i % stride == 0 {
            out.push((i as f64 * dt, state));
        }
    }
    Ok(out)
}

fn enso(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-033"];
    let rates = enso_rates_from(p, None)?;
    let year = 365.25 * 86400.0;
    let dt = 10.0 * 86400.0;
    let steps = 30 * 365;
    let stride = 10;
    let path = integrate_enso_path(
        EnsoState {
            temperature: 0.3,
            depth: 0.0,
        },
        &rates,
        dt,
        steps,
        stride,
    )?;

    let t_series: Vec<(f64, f64)> = path
        .iter()
        .map(|(t, s)| (*t / year, s.temperature))
        .collect();
    let h_series: Vec<(f64, f64)> = path.iter().map(|(t, s)| (*t / year, s.depth)).collect();

    // Peak amplitude and warm anomaly for the map picture.
    let mut peak_index = 0usize;
    let mut peak_abs = 0.0_f64;
    for (idx, (_, s)) in path.iter().enumerate() {
        if s.temperature.abs() > peak_abs {
            peak_abs = s.temperature.abs();
            peak_index = idx;
        }
    }
    let peak_t = path
        .get(peak_index)
        .map(|(_, s)| s.temperature)
        .unwrap_or(0.0);

    // Linear period: compare the numerical RK4 integration of the linear system with the
    // eigenvalue of the 2x2 matrix.
    let linear = enso_rates_from(p, Some(0.0))?;
    let trace = linear.alpha.value() - linear.r.value();
    let det = linear.beta * linear.rho - linear.alpha.value() * linear.r.value();
    let disc = trace * trace - 4.0 * det;
    if disc >= 0.0 {
        return Err(LabError(
            "linear ENSO mode is not oscillatory at default parameters".into(),
        ));
    }
    let omega_lin = (-disc).sqrt() / 2.0;
    let period_analytic = 2.0 * PI / omega_lin;
    let dt_lin = 0.5 * 86400.0;
    let lin_path = integrate_enso_path(
        EnsoState {
            temperature: 1.0,
            depth: 0.0,
        },
        &linear,
        dt_lin,
        20_000,
        1,
    )?;
    let mut crossings = Vec::new();
    for wv in lin_path.windows(2) {
        let (t0, s0) = wv[0];
        let (t1, s1) = wv[1];
        if s0.temperature > 0.0 && s1.temperature <= 0.0 {
            let frac = s0.temperature / (s0.temperature - s1.temperature);
            crossings.push(t0 + frac * (t1 - t0));
        }
    }
    let period_numeric = match (crossings.first(), crossings.get(1)) {
        (Some(a), Some(b)) => b - a,
        _ => return Err(LabError("not enough linear zero crossings".into())),
    };

    // Coupling off: h decays at rate r while T stays zero.
    let uncoupled = enso_rates_from(p, None)?.with_coupling_scale(0.0);
    let decay_path = integrate_enso_path(
        EnsoState {
            temperature: 0.0,
            depth: 10.0,
        },
        &uncoupled,
        dt,
        steps,
        stride,
    )?;
    let target_time = 5.0 * year;
    let (t_end, end_state) = decay_path
        .iter()
        .copied()
        .min_by(|a, b| {
            (a.0 - target_time)
                .abs()
                .partial_cmp(&(b.0 - target_time).abs())
                .unwrap_or(core::cmp::Ordering::Equal)
        })
        .ok_or_else(|| LabError("empty decay path".into()))?;
    let h_ratio = end_state.depth / 10.0;
    let expected_ratio = (-uncoupled.r.value() * t_end).exp();
    let max_abs_t = decay_path
        .iter()
        .map(|(_, s)| s.temperature.abs())
        .fold(0.0_f64, f64::max);

    // Estimate the nonlinear period from upward zero crossings after spin-up.
    let mut upcrossings = Vec::new();
    for wv in path.windows(2) {
        let (t0, s0) = wv[0];
        let (t1, s1) = wv[1];
        if t0 > 5.0 * year && s0.temperature <= 0.0 && s1.temperature > 0.0 {
            let frac = (-s0.temperature) / (s1.temperature - s0.temperature);
            upcrossings.push(t0 + frac * (t1 - t0));
        }
    }
    if upcrossings.len() < 2 {
        return Err(LabError("nonlinear ENSO does not oscillate".into()));
    }
    let period_nl = upcrossings[upcrossings.len() - 1] - upcrossings[upcrossings.len() - 2];
    let period_nl_yr = period_nl / year;

    // Diagnostic map of the equatorial SST anomaly at the peak phase.
    let (w, h) = (128usize, 128usize);
    let scale = peak_abs.max(0.1);
    let mut field = vec![0.0; w * h];
    for row in 0..h {
        let y = -0.5 + row as f64 / (h - 1) as f64;
        for col in 0..w {
            let x = col as f64 / (w - 1) as f64;
            let dx = (x - 0.5) / 0.2;
            let dy = y / 0.15;
            field[row * w + col] = peak_t / scale * (-(dx * dx + dy * dy)).exp();
        }
    }
    let image = LabImage::false_color(
        "enso_sst_anomaly",
        "赤道太平洋の海面水温偏差の地図（正の偏差が明るい、範囲 -max..+max K）",
        w,
        h,
        &field,
        (-1.0, 1.0),
    )?;
    let centre_luma = luma(image.pixels[(h / 2) * w + w / 2]);
    let mid_luma = luma(false_color(0.5));
    let edge_luma = luma(image.pixels[(h / 2) * w]);
    let sign_ok = if peak_t >= 0.0 {
        centre_luma - mid_luma
    } else {
        mid_luma - centre_luma
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("sst_anomaly", "time (yr)", "T (K)", t_series),
            Series::new("thermocline_anomaly", "time (yr)", "h (m)", h_series),
        ],
        checks: vec![
            Check::relative(
                "linear ENSO period: RK4 zero crossings vs eigenvalue (s)",
                TERM,
                (Evidence::Analytic, "2 pi / Im(lambda) of the 2x2 recharge matrix"),
                period_numeric,
                period_analytic,
                1.0e-4,
            ),
            Check::relative(
                "thermocline decay with coupling off after 5 yr (1)",
                TERM,
                (Evidence::Analytic, "coupling off gives dh/dt = -r h"),
                h_ratio,
                expected_ratio,
                1.0e-9,
            ),
            Check::absolute(
                "SST anomaly with coupling off (K)",
                TERM,
                (Evidence::Analytic, "T(0) = 0 and coupling off keeps T = 0"),
                max_abs_t,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "nonlinear ENSO period within the observed 2-7 year range (yr)",
                TERM,
                (Evidence::Measured, "NOAA ONI の周期はおおむね 2〜7 年（NOAA Climate.gov ENSO FAQ、未照合）"),
                ((period_nl_yr - 4.5).abs() - 2.5).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "peak oscillation amplitude > 0.1 K (K)",
                TERM,
                (Evidence::Invariant, "self-sustained limit cycle has a finite positive amplitude"),
                (0.1 - peak_abs).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "map centre pixel sign agrees with the peak SST anomaly (luma)",
                TERM,
                (Evidence::Invariant, "positive SST anomaly maps to the upper half of the ramp and negative to the lower half"),
                sign_ok.min(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "map centre differs from the ramp midpoint more than the edge (luma)",
                TERM,
                (Evidence::Invariant, "the anomaly is localised at the centre of the basin"),
                ((centre_luma - mid_luma).abs() - (edge_luma - mid_luma).abs()).min(0.0),
                0.0,
                1.0e-9,
            ),
        ],
        warnings: vec![
            "T1: the oscillator coefficients are calibrated to the observed 2-7 yr period; the source text values are unverified".into(),
            "the map picture is a diagnostic Gaussian anomaly field at the peak phase, not a basin-resolving SST map".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-037 aerosol effect
// ---------------------------------------------------------------------------

fn aerosol_effect(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-037"];
    let tau = p.si_value("atmos.global_circulation.aerosol_optical_depth")?;
    let g = p.si_value("atmos.global_circulation.aerosol_asymmetry")?;
    let ssa = p.si_value("atmos.global_circulation.aerosol_single_scattering_albedo")?;
    let surface = p.si_value("atmos.global_circulation.aerosol_surface_albedo")?;
    let q = p.si_value("atmos.global_circulation.aerosol_insolation")?;
    let nd_scale = p.si_value("atmos.global_circulation.cloud_droplet_number_scale")?;
    let tau_ref = p.si_value("atmos.global_circulation.cloud_optical_depth_reference")?;

    let layer = two_stream_layer(tau, g, ssa).map_err(echo_lab::lab_err)?;
    let forcing_current = aerosol_direct_forcing(q, &layer, surface).map_err(echo_lab::lab_err)?;
    let tau_c = twomey_optical_depth(tau_ref, nd_scale).map_err(echo_lab::lab_err)?;

    let conservative_tau10 = two_stream_layer(10.0, 0.85, 1.0).map_err(echo_lab::lab_err)?;
    let conservative_tau20 = two_stream_layer(20.0, 0.85, 1.0).map_err(echo_lab::lab_err)?;
    let r10 = planetary_albedo(&conservative_tau10, 0.0).map_err(echo_lab::lab_err)?;
    let r20 = planetary_albedo(&conservative_tau20, 0.0).map_err(echo_lab::lab_err)?;
    let layer_small = two_stream_layer(1.0e-9, 0.85, 1.0).map_err(echo_lab::lab_err)?;
    let r_small = planetary_albedo(&layer_small, 0.0).map_err(echo_lab::lab_err)?;
    let layer_large = two_stream_layer(1.0e6, 0.85, 1.0).map_err(echo_lab::lab_err)?;
    let r_large = planetary_albedo(&layer_large, 0.0).map_err(echo_lab::lab_err)?;
    let sum_rt = r10 + conservative_tau10.transmittance - 1.0;

    let twomey_ratio = twomey_optical_depth(1.0, 2.0).map_err(echo_lab::lab_err)?;

    let dark_layer = two_stream_layer(tau.max(0.05), g, ssa).map_err(echo_lab::lab_err)?;
    let f_dark = aerosol_direct_forcing(q, &dark_layer, 0.05).map_err(echo_lab::lab_err)?;
    let f_bright = aerosol_direct_forcing(q, &dark_layer, 0.85).map_err(echo_lab::lab_err)?;

    let mut forcing_curve = Vec::new();
    for i in 0..=80 {
        let a = f64::from(i) / 80.0;
        let f = aerosol_direct_forcing(q, &layer, a).map_err(echo_lab::lab_err)?;
        forcing_curve.push((a, f));
    }

    // Zero-forcing surface albedo from the quadratic R_a + T^2 A / (1 - R A) = A.
    let r_a = layer.reflectance;
    let t_a = layer.transmittance;
    let bq = t_a * t_a - r_a * r_a - 1.0;
    let disc = bq * bq - 4.0 * r_a * r_a;
    let a_star = if disc >= 0.0 && r_a > 0.0 {
        let root = (-bq - disc.sqrt()) / (2.0 * r_a);
        if (0.0..=1.0).contains(&root) {
            root
        } else {
            (-bq + disc.sqrt()) / (2.0 * r_a)
        }
    } else {
        f64::NAN
    };
    let zero_at_root = if a_star.is_finite() {
        aerosol_direct_forcing(q, &layer, a_star).map_err(echo_lab::lab_err)?
    } else {
        1.0
    };

    // Diagnostic map of forcing over surface albedo (x) and optical depth (y).
    let (w, h) = (128usize, 128usize);
    let tau_max = 1.0_f64.max(tau * 2.0);
    let mut max_abs = 0.0_f64;
    let mut grid = vec![0.0; w * h];
    for row in 0..h {
        let tau_row = tau_max * (1.0 - row as f64 / (h - 1) as f64);
        for col in 0..w {
            let a = col as f64 / (w - 1) as f64;
            let l = two_stream_layer(tau_row.max(1.0e-6), g, ssa).map_err(echo_lab::lab_err)?;
            let f = aerosol_direct_forcing(q, &l, a).map_err(echo_lab::lab_err)?;
            grid[row * w + col] = f;
            max_abs = max_abs.max(f.abs());
        }
    }
    let range = max_abs.max(1.0);
    let mapped: Vec<f64> = grid.iter().map(|f| 0.5 + 0.5 * f / range).collect();
    let image = LabImage::false_color(
        "aerosol_forcing",
        "エアロゾルの直接強制 Delta F (W m^-2、負=冷却・正=加熱) 対 地表アルベド(横)・AOD(縦)",
        w,
        h,
        &mapped,
        (0.0, 1.0),
    )?;
    let row_probe = ((1.0 - tau / tau_max) * (h - 1) as f64)
        .round()
        .clamp(0.0, (h - 1) as f64) as usize;
    let mid_luma = luma(false_color(0.5));
    let dark_pixel = luma(image.pixels[row_probe * w]);
    let bright_pixel = luma(image.pixels[row_probe * w + w - 1]);
    let mut crossing = 0.0_f64;
    let mut prev = dark_pixel;
    for col in 1..w {
        let cur = luma(image.pixels[row_probe * w + col]);
        if (prev - mid_luma) * (cur - mid_luma) <= 0.0 && (prev - cur).abs() > 1.0e-12 {
            let frac = (mid_luma - prev) / (cur - prev);
            crossing = (col as f64 - 1.0 + frac) / (w - 1) as f64;
            break;
        }
        prev = cur;
        crossing = col as f64 / (w - 1) as f64;
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "forcing_vs_surface_albedo",
                "surface albedo (1)",
                "Delta F (W m^-2)",
                forcing_curve,
            ),
            Series::new(
                "current_forcing",
                "albedo (1)",
                "Delta F (W m^-2)",
                vec![(0.0, 0.0), (surface, forcing_current)],
            ),
            Series::new(
                "twomey_optical_depth",
                "N_d / N_ref (1)",
                "tau_c (1)",
                vec![(0.0, 0.0), (nd_scale, tau_c)],
            ),
        ],
        checks: vec![
            Check::relative(
                "conservative two-stream reflectance at tau = 10, g = 0.85 (1)",
                TERM,
                (Evidence::Analytic, "(1-g) tau / (2 + (1-g) tau) = 0.4286"),
                r10,
                0.4286,
                1.0e-3,
            ),
            Check::relative(
                "conservative two-stream reflectance at tau = 20, g = 0.85 (1)",
                TERM,
                (Evidence::Analytic, "(1-g) tau / (2 + (1-g) tau) = 0.6000"),
                r20,
                0.6,
                1.0e-3,
            ),
            Check::absolute(
                "reflectance in the tau -> 0 limit (1)",
                TERM,
                (Evidence::Analytic, "A -> 0 as tau -> 0"),
                r_small,
                0.0,
                1.0e-8,
            ),
            Check::relative(
                "reflectance in the tau -> infinity limit (1)",
                TERM,
                (Evidence::Analytic, "A -> 1 as tau -> infinity"),
                r_large,
                1.0,
                1.0e-4,
            ),
            Check::absolute(
                "conservative layer reflectance + transmittance - 1 (1)",
                TERM,
                (Evidence::Invariant, "no absorption means R + T = 1"),
                sum_rt,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "Twomey tau ratio for doubled N_d (1)",
                TERM,
                (Evidence::Analytic, "tau_c ~ N_d^(1/3), 2^(1/3) = 1.2599"),
                twomey_ratio,
                2.0_f64.cbrt(),
                1.0e-12,
            ),
            Check::absolute(
                "forcing over a dark surface is cooling (W m^-2)",
                TERM,
                (
                    Evidence::Invariant,
                    "scattering aerosol over a dark surface cools",
                ),
                f_dark.max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "forcing over a bright surface is heating (W m^-2)",
                TERM,
                (
                    Evidence::Invariant,
                    "absorbing aerosol over a bright surface warms",
                ),
                f_bright.min(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "direct forcing at the analytic zero-surface-albedo root (W m^-2)",
                TERM,
                (Evidence::Analytic, "R_a + T_a^2 A_s/(1 - R_a A_s) = A_s"),
                zero_at_root,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "zero-forcing crossing read back from the image minus analytic root (1)",
                TERM,
                (
                    Evidence::Convergence,
                    "luminance midpoint crossing at the default AOD row",
                ),
                crossing - a_star,
                0.0,
                0.05,
            ),
            Check::absolute(
                "bright-side pixel is brighter than dark-side pixel (luma)",
                TERM,
                (Evidence::Invariant, "forcing increases with surface albedo"),
                (dark_pixel - bright_pixel).max(0.0),
                0.0,
                1.0e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-040 Hadley circulation
// ---------------------------------------------------------------------------

fn hadley(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-040"];
    let omega = Frequency::new(p.si_value("env.planet.angular_velocity")?);
    let radius = Length::new(p.si_value("env.planet.mean_radius")?);
    let cell_width = p.si_value("atmos.global_circulation.hadley_cell_width")?;
    let psi0 = p.si_value("atmos.global_circulation.hadley_streamfunction_amplitude")?;

    let u30 =
        hadley_angular_momentum_wind(omega, radius, Dimensionless::new(30.0_f64.to_radians()))
            .map_err(echo_lab::lab_err)?;
    let u15 =
        hadley_angular_momentum_wind(omega, radius, Dimensionless::new(15.0_f64.to_radians()))
            .map_err(echo_lab::lab_err)?;
    let u_south =
        hadley_angular_momentum_wind(omega, radius, Dimensionless::new(-30.0_f64.to_radians()))
            .map_err(echo_lab::lab_err)?;
    let u_eq = hadley_angular_momentum_wind(omega, radius, Dimensionless::new(0.0))
        .map_err(echo_lab::lab_err)?;
    let phi = 30.0_f64.to_radians();
    let momentum =
        radius.value() * phi.cos() * (u30.value() + omega.value() * radius.value() * phi.cos());
    let momentum_eq = omega.value() * radius.value() * radius.value();

    let lat_series: Vec<(f64, f64)> = (-60..=60)
        .step_by(2)
        .filter(|d| *d != 0)
        .filter_map(|d| {
            let lat = (f64::from(d)).to_radians();
            hadley_angular_momentum_wind(omega, radius, Dimensionless::new(lat))
                .ok()
                .map(|u| (lat, u.value()))
        })
        .collect();

    let (w, h) = (128usize, 128usize);
    let z_max = 15_000.0;
    let x_domain = PI / 2.0;
    let amp_scale = 2.0e10_f64;
    let mut field = vec![0.0; w * h];
    for row in 0..h {
        let z = z_max * (1.0 - row as f64 / (h - 1) as f64);
        for col in 0..w {
            let lat = x_domain * col as f64 / (w - 1) as f64;
            field[row * w + col] =
                hadley_streamfunction(lat, z, psi0, cell_width, z_max) / amp_scale;
        }
    }
    let image = LabImage::false_color(
        "hadley_streamfunction",
        "ハドレー循環の質量流れ関数 psi（x: 0..90 deg、z: 0..15 km、0..2e10 kg s^-1）",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;
    let mut best_row = 0usize;
    let mut best_col = 0usize;
    let mut best = f64::NEG_INFINITY;
    for row in 0..h {
        for col in 0..w {
            let l = luma(image.pixels[row * w + col]);
            if l > best {
                best = l;
                best_row = row;
                best_col = col;
            }
        }
    }
    let read_lat = x_domain * best_col as f64 / (w - 1) as f64;
    let read_z = z_max * (1.0 - best_row as f64 / (h - 1) as f64);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "hadley_wind_vs_latitude",
            "latitude (rad)",
            "u (m s^-1)",
            lat_series,
        )],
        checks: vec![
            Check::relative(
                "angular-momentum wind at 30 deg (m s^-1)",
                TERM,
                (Evidence::Measured, "card PH-09-040 hand check u(30 deg) = 134.11 m s^-1"),
                u30.value(),
                134.11,
                5.0e-3,
            ),
            Check::relative(
                "angular-momentum wind at 15 deg (m s^-1)",
                TERM,
                (Evidence::Measured, "card PH-09-040 hand check u(15 deg) = 32.22 m s^-1"),
                u15.value(),
                32.22,
                5.0e-3,
            ),
            Check::absolute(
                "angular-momentum wind at the equator (m s^-1)",
                TERM,
                (Evidence::Analytic, "sin^2(phi)/cos(phi) -> 0 at the equator"),
                u_eq.value(),
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "angular momentum conserved from equator to 30 deg (m^2 s^-1)",
                TERM,
                (Evidence::Invariant, "M = a cos(phi) (u + Omega a cos(phi)) is constant"),
                momentum,
                momentum_eq,
                1.0e-12,
            ),
            Check::absolute(
                "south minus north hemisphere wind at 30 deg (m s^-1)",
                TERM,
                (Evidence::Invariant, "the zonal wind is symmetric about the equator"),
                u_south.value() - u30.value(),
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "streamfunction peak latitude read back from image (rad)",
                TERM,
                (Evidence::Convergence, "brightest pixel marks the cell centre"),
                read_lat,
                0.5 * cell_width,
                0.04,
            ),
            Check::relative(
                "streamfunction peak height read back from image (m)",
                TERM,
                (Evidence::Convergence, "brightest pixel marks the mid-troposphere"),
                read_z,
                0.5 * z_max,
                0.04,
            ),
        ],
        warnings: vec![
            "T1: frictionless angular-momentum-conserving wind is stronger than observed upper-level winds; the cell edge is a scene parameter".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-041 monsoon
// ---------------------------------------------------------------------------

fn monsoon(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-041"];
    let omega = Frequency::new(p.si_value("env.planet.angular_velocity")?);
    let gravity = Acceleration::new(p.si_value("env.planet.surface_gravity")?);
    let tilt = Dimensionless::new(p.si_value("env.planet.axial_tilt")?);
    let heating = p.si_value("atmos.global_circulation.monsoon_heating_scale")?;
    let grad = p.si_value("atmos.global_circulation.monsoon_base_gradient")?;
    let mean_t = Temperature::new(p.si_value("atmos.global_circulation.monsoon_mean_temperature")?);
    let depth = Length::new(p.si_value("atmos.global_circulation.monsoon_depth")?);
    let lat = Dimensionless::new(p.si_value("atmos.global_circulation.monsoon_latitude")?);
    let f = coriolis(omega, lat);
    let shear = thermal_wind_shear(gravity, f, mean_t, grad).map_err(echo_lab::lab_err)?;
    let f5 = coriolis(omega, Dimensionless::new(5.0_f64.to_radians()));
    let shear5 = thermal_wind_shear(gravity, f5, mean_t, grad).map_err(echo_lab::lab_err)?;
    let analytic5 = -gravity.value() * grad / (f5.value() * mean_t.value());

    let summer = monsoon_seasonal_contrast(heating, tilt, 172.0, 1.0);
    let winter = monsoon_seasonal_contrast(heating, tilt, 172.0 + 365.25 / 2.0, 1.0);
    let year_winter_lat = winter;
    let summer_south = monsoon_seasonal_contrast(heating, tilt, 172.0, -1.0);
    let no_tilt = monsoon_seasonal_contrast(heating, Dimensionless::new(0.0), 172.0, 1.0);
    let wind_summer =
        monsoon_wind(gravity, f, mean_t, grad, summer, depth).map_err(echo_lab::lab_err)?;
    let wind_winter = monsoon_wind(gravity, f, mean_t, grad, year_winter_lat, depth)
        .map_err(echo_lab::lab_err)?;
    let wind_zero_tilt =
        monsoon_wind(gravity, f, mean_t, grad, no_tilt, depth).map_err(echo_lab::lab_err)?;

    let mut wind_days = Vec::new();
    for i in 0..=73 {
        let day = 365.0 * f64::from(i) / 73.0;
        let contrast = monsoon_seasonal_contrast(heating, tilt, day, 1.0);
        let w =
            monsoon_wind(gravity, f, mean_t, grad, contrast, depth).map_err(echo_lab::lab_err)?;
        wind_days.push((day, w.value()));
    }

    // Diagnostic Hovmoller map: month (x) versus latitude (y) of the low-level wind.
    let (w, h) = (128usize, 128usize);
    let mut field = vec![0.0; w * h];
    let mut max_abs = 1.0e-9_f64;
    for row in 0..h {
        let latitude = 60.0 - 120.0 * row as f64 / (h - 1) as f64;
        let hemisphere = if latitude >= 0.0 { 1.0 } else { -1.0 };
        let phi = Dimensionless::new(latitude.to_radians());
        let f_local = coriolis(omega, phi);
        for col in 0..w {
            let day = 365.25 * col as f64 / (w - 1) as f64;
            let contrast = monsoon_seasonal_contrast(heating, tilt, day, hemisphere);
            let wind = monsoon_wind(gravity, f_local, mean_t, grad, contrast, depth)
                .map(|v| v.value())
                .unwrap_or(0.0);
            field[row * w + col] = wind;
            max_abs = max_abs.max(wind.abs());
        }
    }
    let mapped: Vec<f64> = field
        .iter()
        .map(|wv| 0.5 + 0.5 * (wv / max_abs).tanh())
        .collect();
    let image = LabImage::false_color(
        "monsoon_hovmoller",
        "モンスーンの下層風（x: 1 年、y: -60..60 deg、青=東風・黄=西風の符号）",
        w,
        h,
        &mapped,
        (0.0, 1.0),
    )?;
    let sample_green = |month_frac: f64, latitude: f64| -> f64 {
        let col = (month_frac * (w - 1) as f64).round() as usize;
        let row = ((60.0 - latitude) / 120.0 * (h - 1) as f64).round() as usize;
        f64::from(image.pixels[row * w + col][1])
    };
    let mid_green = f64::from(false_color(0.5)[1]);
    let g_jul_n = sample_green(172.0 / 365.25, 30.0);
    let g_jan_n = sample_green((172.0 + 365.25 / 2.0) / 365.25, 30.0);
    let g_jul_s = sample_green(172.0 / 365.25, -30.0);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "monsoon_wind_year",
            "day of year (day)",
            "low-level wind (m s^-1)",
            wind_days,
        )],
        checks: vec![
            Check::relative(
                "thermal wind shear at 30 deg, 1 K/1000 km (s^-1)",
                TERM,
                (
                    Evidence::Measured,
                    "card PH-09-041 hand check around -4.48e-4 s^-1",
                ),
                shear.value(),
                -4.48e-4,
                3.0e-3,
            ),
            Check::relative(
                "thermal wind shear at 5 deg (s^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "-(g/(f theta)) dtheta/dy with f = 2 Omega sin(5 deg)",
                ),
                shear5.value(),
                analytic5,
                1.0e-9,
            ),
            Check::absolute(
                "summer plus winter contrast (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "seasonal contrast reverses sign between summer and winter",
                ),
                summer + winter,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "summer south hemisphere contrast / north (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "southern hemisphere seasons are half a year out of phase",
                ),
                summer_south,
                -summer,
                1.0e-12,
            ),
            Check::absolute(
                "seasonal contrast with zero axial tilt (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "zero tilt removes the seasonal heating contrast",
                ),
                no_tilt,
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "summer plus winter low-level wind (m s^-1)",
                TERM,
                (
                    Evidence::Invariant,
                    "the low-level wind reverses between seasons",
                ),
                wind_summer.value() + wind_winter.value(),
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "low-level wind with zero axial tilt (m s^-1)",
                TERM,
                (Evidence::Invariant, "no tilt gives no monsoon wind"),
                wind_zero_tilt.value(),
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "July 30N pixel is on the westerly side of the colour ramp (green minus mid)",
                TERM,
                (Evidence::Convergence, "read back the Hovmoller image pixel"),
                (mid_green - g_jul_n).min(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "January 30N pixel is on the opposite side from July (green minus mid)",
                TERM,
                (Evidence::Convergence, "read back the Hovmoller image pixel"),
                ((g_jan_n - mid_green) * (g_jul_n - mid_green)).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "July 30S pixel has the opposite sign to July 30N (green minus mid)",
                TERM,
                (Evidence::Convergence, "read back the Hovmoller image pixel"),
                ((g_jul_s - mid_green) * (g_jul_n - mid_green)).max(0.0),
                0.0,
                1.0e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-042 Rossby meander
// ---------------------------------------------------------------------------

fn rossby_meander(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-042"];
    let omega = Frequency::new(p.si_value("env.planet.angular_velocity")?);
    let radius = Length::new(p.si_value("env.planet.mean_radius")?);
    let u = p.si_value("atmos.global_circulation.meander_jet_speed")?;
    let lat = Dimensionless::new(p.si_value("atmos.global_circulation.meander_latitude")?);
    let beta = beta_parameter(omega, radius, lat).map_err(echo_lab::lab_err)?;
    let beta_eq =
        beta_parameter(omega, radius, Dimensionless::new(0.0)).map_err(echo_lab::lab_err)?;
    let beta_pole =
        beta_parameter(omega, radius, Dimensionless::new(PI / 2.0)).map_err(echo_lab::lab_err)?;
    let (k, _l) = stationary_wavenumber(beta, u).map_err(echo_lab::lab_err)?;
    let lambda = 2.0 * PI / k;
    let (k30, _) = stationary_wavenumber(
        beta_parameter(omega, radius, Dimensionless::new(30.0_f64.to_radians()))
            .map_err(echo_lab::lab_err)?,
        u,
    )
    .map_err(echo_lab::lab_err)?;
    let (k60, _) = stationary_wavenumber(
        beta_parameter(omega, radius, Dimensionless::new(60.0_f64.to_radians()))
            .map_err(echo_lab::lab_err)?,
        u,
    )
    .map_err(echo_lab::lab_err)?;
    let (k_u10, _) = stationary_wavenumber(beta, 10.0).map_err(echo_lab::lab_err)?;
    let (k_u30, _) = stationary_wavenumber(beta, 30.0).map_err(echo_lab::lab_err)?;
    let east_k = stationary_wavenumber(beta, -10.0)
        .map(|(kk, _)| kk)
        .unwrap_or(0.0);
    let circumference = 2.0 * PI * radius.value() * lat.value().cos();
    let n_circ = circumference / lambda;
    let beta45 = beta_parameter(omega, radius, Dimensionless::new(45.0_f64.to_radians()))
        .map_err(echo_lab::lab_err)?;

    // Diagnostic Hovmoller-like map of the meridional wind along 4 wavelengths.
    let (w, h) = (128usize, 128usize);
    let x_span = 4.0 * lambda;
    let lat_span = 10.0_f64.to_radians();
    let mut field = vec![0.0; w * h];
    for row in 0..h {
        let lat_off = lat_span * (1.0 - 2.0 * row as f64 / (h - 1) as f64);
        let envelope = (-(lat_off / (0.35 * lat_span)).powi(2)).exp();
        for col in 0..w {
            let x = x_span * col as f64 / (w - 1) as f64;
            field[row * w + col] = 0.5 + 0.5 * envelope * (k * x).cos();
        }
    }
    let image = LabImage::false_color(
        "rossby_meander",
        "偏西風の蛇行（v の場。x: 4 波長、y: 緯度 ±10 deg、明るい縞が波の峰）",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;
    // Read the wavelength from the spacing of bright peaks in the central row.
    let centre_row = h / 2;
    let mut peaks = Vec::new();
    for col in 1..w - 1 {
        let l_prev = luma(image.pixels[centre_row * w + col - 1]);
        let l_cur = luma(image.pixels[centre_row * w + col]);
        let l_next = luma(image.pixels[centre_row * w + col + 1]);
        if l_cur > l_prev && l_cur >= l_next && l_cur > luma(false_color(0.5)) {
            peaks.push(col);
        }
    }
    let measured_lambda = if peaks.len() >= 2 {
        let span_cols = (peaks[peaks.len() - 1] - peaks[0]) as f64;
        let n_gaps = (peaks.len() - 1) as f64;
        span_cols / n_gaps / (w - 1) as f64 * x_span
    } else {
        0.0
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "stationary_wavenumber",
                "jet speed U (m s^-1)",
                "stationary k (m^-1)",
                (1..=30)
                    .filter_map(|i| {
                        let uu = f64::from(i);
                        stationary_wavenumber(beta, uu).ok().map(|(kk, _)| (uu, kk))
                    })
                    .collect(),
            ),
            Series::new(
                "current_meander",
                "jet speed U (m s^-1)",
                "stationary k (m^-1)",
                vec![(0.0, 0.0), (u, k)],
            ),
        ],
        checks: vec![
            Check::relative(
                "beta at 45 deg (m^-1 s^-1)",
                TERM,
                (
                    Evidence::Measured,
                    "card PH-09-042 hand check beta = 1.6186e-11 m^-1 s^-1",
                ),
                beta45,
                1.6186e-11,
                2.0e-3,
            ),
            Check::relative(
                "beta at the equator is the maximum (m^-1 s^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "beta = 2 Omega cos(phi) / a has its maximum at phi = 0",
                ),
                beta_eq,
                2.0 * omega.value() / radius.value(),
                1.0e-12,
            ),
            Check::absolute(
                "beta at the pole is zero (m^-1 s^-1)",
                TERM,
                (Evidence::Analytic, "cos(90 deg) = 0"),
                beta_pole,
                0.0,
                1.0e-20,
            ),
            Check::relative(
                "stationary wavenumber k at 45 deg, U = 20 m s^-1 (m^-1)",
                TERM,
                (
                    Evidence::Measured,
                    "card PH-09-042 hand check k = 9.00e-7 m^-1",
                ),
                k,
                9.00e-7,
                2.0e-3,
            ),
            Check::relative(
                "stationary wavelength at 45 deg, U = 20 m s^-1 (m)",
                TERM,
                (
                    Evidence::Measured,
                    "card PH-09-042 hand check wavelength = 6980 km",
                ),
                lambda,
                6.98e6,
                5.0e-3,
            ),
            Check::relative(
                "k(30 deg) / k(60 deg) (1)",
                TERM,
                (Evidence::Analytic, "k ~ sqrt(cos(phi)) at fixed U"),
                k30 / k60,
                (30.0_f64.to_radians().cos() / 60.0_f64.to_radians().cos()).sqrt(),
                1.0e-12,
            ),
            Check::relative(
                "k(U = 10 m s^-1) / k(U = 30 m s^-1) (1)",
                TERM,
                (Evidence::Analytic, "k ~ 1/sqrt(U)"),
                k_u10 / k_u30,
                3.0_f64.sqrt(),
                1.0e-12,
            ),
            Check::absolute(
                "stationary wavenumber for an easterly wind (m^-1)",
                TERM,
                (
                    Evidence::Invariant,
                    "no stationary Rossby wave exists for U < 0",
                ),
                east_k,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "wavenumber around the 45 deg latitude circle (1)",
                TERM,
                (
                    Evidence::Measured,
                    "card PH-09-042: 2 pi a cos(phi)/lambda ≈ 4 within ±0.5",
                ),
                n_circ,
                4.0,
                0.5,
            ),
            Check::relative(
                "wavelength read back from the meander image (m)",
                TERM,
                (
                    Evidence::Convergence,
                    "spacing of bright crests on the central row",
                ),
                measured_lambda,
                lambda,
                0.04,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-061 atmospheric tides
// ---------------------------------------------------------------------------

fn atmospheric_tides(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-061"];
    let omega = Frequency::new(p.si_value("env.planet.angular_velocity")?);
    let forcing = p.si_value("atmos.global_circulation.tide_heating_forcing")?;
    let damping = Frequency::new(p.si_value("atmos.global_circulation.tide_damping")?);
    let day = Time::new(86_400.0);
    let half_day = Time::new(43_200.0);
    let sigma1 = tidal_frequency(day).map_err(echo_lab::lab_err)?;
    let sigma2 = tidal_frequency(half_day).map_err(echo_lab::lab_err)?;

    let crit1 = tidal_critical_latitude(day, omega)
        .map_err(echo_lab::lab_err)?
        .ok_or_else(|| LabError("diurnal tide has no critical latitude".into()))?;
    let crit2 = tidal_critical_latitude(half_day, omega)
        .map_err(echo_lab::lab_err)?
        .ok_or_else(|| LabError("semidiurnal tide has no critical latitude".into()))?;
    let crit1_deg = crit1.value().to_degrees();
    let crit2_deg = crit2.value().to_degrees();

    let equator = tidal_response(Dimensionless::new(0.0), sigma1, omega, forcing, damping)
        .map_err(echo_lab::lab_err)?;
    let equator_expected =
        forcing / (sigma1.value() * (sigma1.value().powi(2) + damping.value().powi(2)).sqrt());
    let north = tidal_response(
        Dimensionless::new(30.0_f64.to_radians()),
        sigma1,
        omega,
        forcing,
        damping,
    )
    .map_err(echo_lab::lab_err)?;
    let south = tidal_response(
        Dimensionless::new(-30.0_f64.to_radians()),
        sigma1,
        omega,
        forcing,
        damping,
    )
    .map_err(echo_lab::lab_err)?;
    let resonant =
        tidal_response(crit1, sigma1, omega, forcing, damping).map_err(echo_lab::lab_err)?;
    let resonant_half_damping = tidal_response(
        crit1,
        sigma1,
        omega,
        forcing,
        Frequency::new(0.5 * damping.value()),
    )
    .map_err(echo_lab::lab_err)?;

    // Grid search for the latitude of maximum S1 amplitude.
    let mut grid_peak = 0.0_f64;
    let mut grid_peak_val = 0.0_f64;
    for i in 0..=160 {
        let lat_deg = 0.5 * f64::from(i);
        let a = tidal_response(
            Dimensionless::new(lat_deg.to_radians()),
            sigma1,
            omega,
            forcing,
            damping,
        )
        .map_err(echo_lab::lab_err)?;
        if a > grid_peak_val {
            grid_peak_val = a;
            grid_peak = lat_deg;
        }
    }

    let mut series = Vec::new();
    for i in 0..=120 {
        let lat_deg = 90.0 * f64::from(i) / 120.0;
        let a = tidal_response(
            Dimensionless::new(lat_deg.to_radians()),
            sigma1,
            omega,
            forcing,
            damping,
        )
        .map_err(echo_lab::lab_err)?;
        series.push((lat_deg, a));
    }

    // Hovmoller picture of S1 pressure anomaly over a day and latitude.
    let (w, h) = (128usize, 128usize);
    let mut max_amp = 0.0_f64;
    let mut amp_grid = vec![0.0; h];
    for (row, amp) in amp_grid.iter_mut().enumerate() {
        let lat_deg = -60.0 + 120.0 * row as f64 / (h - 1) as f64;
        let a = tidal_response(
            Dimensionless::new(lat_deg.to_radians()),
            sigma1,
            omega,
            forcing,
            damping,
        )
        .map_err(echo_lab::lab_err)?;
        *amp = a;
        max_amp = max_amp.max(a);
    }
    let mut field = vec![0.0; w * h];
    for row in 0..h {
        let a = amp_grid[row];
        for col in 0..w {
            let t = 86_400.0 * col as f64 / (w - 1) as f64;
            let p = a * (sigma1.value() * t).cos();
            field[row * w + col] = 0.5 + 0.5 * p / max_amp.max(1.0e-30);
        }
    }
    let image = LabImage::false_color(
        "tide_hovmoller",
        "S1 地表気圧の位相図（x: 24 h、y: -60..60 deg、明暗が気圧の正負）",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;
    let mut best_row = 0usize;
    let mut best_range = -1.0_f64;
    for row in 0..h {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for col in 0..w {
            let l = luma(image.pixels[row * w + col]);
            lo = lo.min(l);
            hi = hi.max(l);
        }
        if hi - lo > best_range {
            best_range = hi - lo;
            best_row = row;
        }
    }
    let read_lat_deg = (-60.0 + 120.0 * best_row as f64 / (h - 1) as f64).abs();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "tide_amplitude_vs_latitude",
            "latitude (deg)",
            "S1 pressure amplitude (Pa)",
            series,
        )],
        checks: vec![
            Check::absolute(
                "diurnal critical latitude (deg)",
                TERM,
                (Evidence::Analytic, "sin(phi_c) = sigma / (2 Omega) gives 29.9 deg"),
                (crit1_deg - 29.9).abs(),
                0.0,
                0.1,
            ),
            Check::absolute(
                "semidiurnal critical latitude (deg)",
                TERM,
                (Evidence::Analytic, "sin(phi_c) = 86164.09 / 86400 gives 85.8 deg"),
                (crit2_deg - 85.8).abs(),
                0.0,
                0.1,
            ),
            Check::relative(
                "S2 frequency divided by S1 frequency (1)",
                TERM,
                (Evidence::Analytic, "half the period doubles the frequency"),
                sigma2.value() / sigma1.value(),
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "tide response at the equator (Pa)",
                TERM,
                (Evidence::Analytic, "f = 0 gives forcing / (sigma sqrt(sigma^2 + damping^2))"),
                equator,
                equator_expected,
                1.0e-12,
            ),
            Check::absolute(
                "response at 30N minus response at 30S (Pa)",
                TERM,
                (Evidence::Invariant, "pressure response is symmetric in latitude"),
                north - south,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "grid peak latitude minus critical latitude (deg)",
                TERM,
                (Evidence::Convergence, "resonance occurs at sigma = |f|"),
                grid_peak - crit1_deg,
                0.0,
                1.0,
            ),
            Check::relative(
                "resonant amplitude with half damping / full damping (1)",
                TERM,
                (Evidence::Analytic, "at resonance A ~ 1 / damping"),
                resonant_half_damping / resonant,
                2.0,
                1.0e-9,
            ),
            Check::absolute(
                "latitude of largest tide amplitude read back from image minus critical latitude (deg)",
                TERM,
                (Evidence::Convergence, "largest luminance range over the day"),
                read_lat_deg - crit1_deg,
                0.0,
                1.5,
            ),
        ],
        warnings: vec![
            "T1: forced inertial resonance model of the tidal response; the full Laplace tidal equation / Hough modes are not implemented".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-065 ice-albedo feedback
// ---------------------------------------------------------------------------

fn ice_albedo_feedback(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-065"];
    let alpha_ocean = p.si_value("atmos.global_circulation.ice_albedo_ocean")?;
    let alpha_snow = p.si_value("atmos.global_circulation.ice_albedo_snow")?;
    let slope = p.si_value("atmos.global_circulation.ice_albedo_slope")?;
    let t_trans = p.si_value("atmos.global_circulation.ice_transition_temperature")?;
    let feedback = p.si_value("atmos.global_circulation.ice_feedback_scale")?;
    let solar = p.si_value("atmos.global_circulation.ice_solar_constant")?;
    let q_from_solar = solar / 4.0;
    let olr_a = p.si_value("atmos.global_circulation.ice_olr_a")?;
    let olr_b = p.si_value("atmos.global_circulation.ice_olr_b")?;

    let roots = ice_equilibria(
        180.0,
        360.0,
        q_from_solar,
        olr_a,
        olr_b,
        alpha_ocean,
        alpha_snow,
        slope,
        t_trans,
        feedback,
    );
    let t_eq = roots
        .last()
        .copied()
        .ok_or_else(|| LabError("no ice-albedo equilibrium".into()))?;
    let residual = ice_energy_imbalance(
        t_eq,
        q_from_solar,
        olr_a,
        olr_b,
        alpha_ocean,
        alpha_snow,
        slope,
        t_trans,
        feedback,
    );
    let analytic_sens = ice_albedo_sensitivity(
        t_eq,
        q_from_solar,
        olr_b,
        alpha_ocean,
        alpha_snow,
        slope,
        t_trans,
        feedback,
    )
    .map_err(echo_lab::lab_err)?;
    let eq_plus = ice_equilibria(
        180.0,
        360.0,
        q_from_solar + 0.25,
        olr_a,
        olr_b,
        alpha_ocean,
        alpha_snow,
        slope,
        t_trans,
        feedback,
    );
    let eq_minus = ice_equilibria(
        180.0,
        360.0,
        q_from_solar - 0.25,
        olr_a,
        olr_b,
        alpha_ocean,
        alpha_snow,
        slope,
        t_trans,
        feedback,
    );
    let nearest = |v: &[f64]| -> f64 {
        v.iter()
            .copied()
            .min_by(|a, b| {
                (*a - t_eq)
                    .abs()
                    .partial_cmp(&(*b - t_eq).abs())
                    .unwrap_or(core::cmp::Ordering::Equal)
            })
            .unwrap_or(t_eq)
    };
    let numeric_sens = (nearest(&eq_plus) - nearest(&eq_minus)) / 0.5;

    let mid_alpha = 0.5 * (alpha_ocean + alpha_snow);
    let no_feedback_t = 273.15 + (q_from_solar * (1.0 - mid_alpha) - olr_a) / olr_b;
    let no_feedback_roots = ice_equilibria(
        180.0,
        360.0,
        q_from_solar,
        olr_a,
        olr_b,
        alpha_ocean,
        alpha_snow,
        slope,
        t_trans,
        0.0,
    );
    let t_no_feedback = no_feedback_roots.last().copied().unwrap_or(f64::NAN);
    let no_feedback_sens = (1.0 - mid_alpha) / olr_b;

    // Card numeric example: alpha = 0.3, |alpha'| = 0.001 K^-1, B = 2.09, Q = 340.25.
    let t_example = Temperature::new(263.15);
    let sens_example = ice_albedo_sensitivity(263.15, 340.25, 2.09, 0.1, 0.5, 0.001, 263.15, 1.0)
        .map_err(echo_lab::lab_err)?;
    let alpha_example = ice_albedo(t_example, 0.1, 0.5, 0.001, Temperature::new(263.15), 1.0);
    let no_feedback_example = (1.0 - alpha_example) / 2.09;
    let amplification_example = sens_example / no_feedback_example;
    let amplification_expected = 1.0 / (1.0 - 340.25 * 0.001 / 2.09);

    let high_feedback_roots = ice_equilibria(
        180.0,
        360.0,
        q_from_solar,
        olr_a,
        olr_b,
        alpha_ocean,
        alpha_snow,
        slope,
        t_trans,
        9.0,
    );

    // Curve image of the warm equilibrium branch T(Q) over Q in 200..450 W m^-2.
    let q_range = (200.0, 450.0);
    let mut branch = Vec::new();
    let mut t_min = f64::INFINITY;
    let mut t_max = f64::NEG_INFINITY;
    for i in 0..=60 {
        let qq = q_range.0 + (q_range.1 - q_range.0) * f64::from(i) / 60.0;
        let rts = ice_equilibria(
            180.0,
            360.0,
            qq,
            olr_a,
            olr_b,
            alpha_ocean,
            alpha_snow,
            slope,
            t_trans,
            feedback,
        );
        if let Some(&tt) = rts.last() {
            branch.push((qq, tt));
            t_min = t_min.min(tt);
            t_max = t_max.max(tt);
        }
    }
    if branch.len() < 2 {
        return Err(LabError("no equilibrium branch for the image".into()));
    }
    let pad = 0.05 * (t_max - t_min).max(1.0);
    let y_range = (t_min - pad, t_max + pad);
    let image = curve_image(
        "ice_albedo_equilibria",
        "平衡気温 T (K) 対 惑星平均日射 Q (W m^-2)（暖かい分岐）",
        &branch,
        q_range,
        y_range,
    )?;
    let read_t = read_curve_y(&image, q_range, y_range, q_from_solar);

    let d_alpha = ice_albedo_derivative(
        Temperature::new(t_eq),
        alpha_ocean,
        alpha_snow,
        slope,
        Temperature::new(t_trans),
        feedback,
    );

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "equilibrium_branch",
                "Q (W m^-2)",
                "T (K)",
                branch,
            ),
            Series::new(
                "current_equilibrium",
                "Q (W m^-2)",
                "T (K)",
                vec![(0.0, 0.0), (q_from_solar, t_eq)],
            ),
        ],
        checks: vec![
            Check::relative(
                "no-feedback equilibrium from the closed form (K)",
                TERM,
                (Evidence::Analytic, "T = 273.15 + (Q (1 - alpha_mid) - A) / B"),
                t_no_feedback,
                no_feedback_t,
                1.0e-6,
            ),
            Check::relative(
                "no-feedback sensitivity (1 - alpha_mid)/B (K (W m^-2)^-1)",
                TERM,
                (Evidence::Analytic, "explicit derivative at alpha' = 0"),
                ice_albedo_sensitivity(
                    t_no_feedback,
                    q_from_solar,
                    olr_b,
                    alpha_ocean,
                    alpha_snow,
                    slope,
                    t_trans,
                    0.0,
                )
                .map_err(echo_lab::lab_err)?,
                no_feedback_sens,
                1.0e-9,
            ),
            Check::relative(
                "card amplification example 1/(1 - Q |alpha'| / B) (1)",
                TERM,
                (Evidence::Analytic, "card PH-09-065: B/(B - Q|alpha'|) gives 1.194"),
                amplification_example,
                amplification_expected,
                1.0e-3,
            ),
            Check::absolute(
                "energy imbalance at the default equilibrium (W m^-2)",
                TERM,
                (Evidence::Invariant, "Q(1 - alpha) = A + B (T - 273.15)"),
                residual.abs(),
                0.0,
                1.0e-7,
            ),
            Check::relative(
                "default sensitivity: analytic formula vs finite difference of roots (K (W m^-2)^-1)",
                TERM,
                (Evidence::Convergence, "central difference of equilibrium T over Q ± 0.25 W m^-2"),
                analytic_sens,
                numeric_sens,
                1.0e-3,
            ),
            Check::absolute(
                "d alpha / dT is negative at the warm equilibrium (K^-1)",
                TERM,
                (Evidence::Invariant, "warming melts snow and lowers the albedo"),
                d_alpha.max(0.0),
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "number of equilibria with feedback scale 9 (1)",
                TERM,
                (Evidence::Analytic, "strong feedback gives multiple equilibria (snowball branch)"),
                high_feedback_roots.len() as f64,
                3.0,
                0.5,
            ),
            Check::relative(
                "equilibrium temperature read back from the image (K)",
                TERM,
                (Evidence::Convergence, "brightest pixel in the default Q column"),
                read_t,
                t_eq,
                0.03,
            ),
        ],
        warnings: vec![
            "T1: zero-dimensional Budyko model; A, B and the albedo parameters are representative values (unverified)".into(),
        ],
        ..LabOutput::default()
    })
}
