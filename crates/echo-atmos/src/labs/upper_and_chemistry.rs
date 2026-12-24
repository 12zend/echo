//! Phenomenon labs of T-0362: upper_and_chemistry.
//!
//! Terms: PH-09-055, PH-09-058, PH-09-059, PH-09-060, PH-09-062, PH-09-063,
//! PH-09-064

use core::f64::consts::PI;

use echo_core::units::{Length, Pressure, Temperature};
use echo_lab::color::{false_color, planck, xyz_of, xyz_to_linear_srgb};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::altitude::GeometricAltitude;
use crate::upper_and_chemistry::{
    K_B, NlcState, SmogState, acid_carbon_hydrogen, acid_full_hydrogen, acid_strong_hydrogen,
    airglow_emission, contrail_forms, contrail_mixing_slope, contrail_persists,
    contrail_tangency_temperature, contrail_threshold_temperature, exponential_air_density,
    gaussian_production, ice_saturation_pressure, leighton_ozone, nlc_growth_rate, ozone_column,
    ph_from_hydrogen, photon_energy_ev, reduced_field_td, smog_step, sprite_electric_field,
    sprite_intensity, sprite_potential, van_rhijn_factor, water_saturation_pressure,
    water_saturation_slope, water_thermal_speed,
};
use crate::us1976::UsStandardAtmosphere;

/// 1 ppb in number density at standard conditions (m^-3).
const PPB_M3: f64 = 2.5e16;

fn luma(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

fn camera_image(
    name: &str,
    caption: &str,
    width: usize,
    height: usize,
    white_y: f64,
    xyz_at: impl Fn(usize, usize) -> [f64; 3],
) -> Result<LabImage, LabError> {
    let mut xyz = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            xyz.push(xyz_at(x, y));
        }
    }
    LabImage::from_xyz(name, caption, width, height, &xyz, white_y)
}

fn scale_xyz(c: [f64; 3], y: f64) -> [f64; 3] {
    [c[0] * y / c[1], y, c[2] * y / c[1]]
}

/// Decode a false-colour pixel back to the scalar `t` in 0..1 by matching its luminance
/// against the monotone ramp (binary search on the ramp's luminance).
fn decode_false_color(pixel: [f32; 3]) -> f64 {
    let target = luma(pixel);
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if luma(false_color(mid)) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// All labs of T-0362.
///
/// Terms: PH-09-055, PH-09-058, PH-09-059, PH-09-060, PH-09-062, PH-09-063,
/// PH-09-064
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "atmos.contrail",
            title: "Schmidt–Appleman 基準による飛行機雲の形成と持続",
            terms: &["PH-09-055"],
            params: &[
                "atmos.upper_and_chemistry.contrail_ambient_temperature",
                "atmos.upper_and_chemistry.contrail_pressure",
                "atmos.upper_and_chemistry.contrail_relative_humidity_ice",
                "atmos.upper_and_chemistry.contrail_emission_index_scale",
            ],
            run: contrail,
        },
        Lab {
            id: "atmos.smog",
            title: "NO2 光分解と NO–O3 の光定常状態（光化学スモッグ）",
            terms: &["PH-09-058"],
            params: &[
                "atmos.upper_and_chemistry.smog_jno2_scale",
                "atmos.upper_and_chemistry.smog_k1_scale",
                "atmos.upper_and_chemistry.smog_no_initial",
                "atmos.upper_and_chemistry.smog_no2_initial",
                "atmos.upper_and_chemistry.smog_o3_initial",
            ],
            run: smog,
        },
        Lab {
            id: "atmos.acid_rain",
            title: "CO2 と強酸の電荷平衡による雨の pH",
            terms: &["PH-09-059"],
            params: &[
                "atmos.upper_and_chemistry.acid_co2_scale",
                "atmos.upper_and_chemistry.acid_so2_scale",
                "atmos.upper_and_chemistry.acid_nox_scale",
            ],
            run: acid_rain,
        },
        Lab {
            id: "atmos.ozone_layer",
            title: "Chapman 機構と塩素触媒によるオゾン層",
            terms: &["PH-09-060"],
            params: &[
                "atmos.upper_and_chemistry.ozone_j2_scale",
                "atmos.upper_and_chemistry.ozone_j3_scale",
                "atmos.upper_and_chemistry.ozone_cl_loading_scale",
            ],
            run: ozone_layer,
        },
        Lab {
            id: "atmos.noctilucent_clouds",
            title: "自由分子領域の氷成長による夜光雲",
            terms: &["PH-09-062"],
            params: &[
                "atmos.upper_and_chemistry.nlc_altitude",
                "atmos.upper_and_chemistry.nlc_mesopause_temperature",
                "atmos.upper_and_chemistry.nlc_water_vapor_mixing_ratio",
                "atmos.upper_and_chemistry.nlc_adhesion_coefficient",
                "atmos.upper_and_chemistry.nlc_ice_nucleus_scale",
                "atmos.upper_and_chemistry.nlc_solar_depression",
            ],
            run: noctilucent,
        },
        Lab {
            id: "atmos.sprite",
            title: "雷の電荷モーメントによる準静電場と高高度発光",
            terms: &["PH-09-063"],
            params: &[
                "atmos.upper_and_chemistry.tle_charge_moment",
                "atmos.upper_and_chemistry.tle_source_height",
                "atmos.upper_and_chemistry.tle_threshold",
            ],
            run: sprite,
        },
        Lab {
            id: "atmos.airglow",
            title: "大気光の励起・消光と夜空の明るさ",
            terms: &["PH-09-064"],
            params: &[
                "atmos.upper_and_chemistry.airglow_production_scale",
                "atmos.upper_and_chemistry.airglow_quenching_scale",
                "atmos.upper_and_chemistry.airglow_green_line_scale",
                "atmos.upper_and_chemistry.airglow_red_line_scale",
            ],
            run: airglow,
        },
    ]
}

// ---------------------------------------------------------------------------
// PH-09-055 contrail
// ---------------------------------------------------------------------------

fn contrail(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-055"];
    let t_amb = p.si_value("atmos.upper_and_chemistry.contrail_ambient_temperature")?;
    let pressure = Pressure::new(p.si_value("atmos.upper_and_chemistry.contrail_pressure")?);
    let rh_i = p.si_value("atmos.upper_and_chemistry.contrail_relative_humidity_ice")?;
    let ei_scale = p.si_value("atmos.upper_and_chemistry.contrail_emission_index_scale")?;

    let epsilon = 0.622;
    let cp = 1004.0;
    let heat = 43.0e6;
    let eta = 0.3;
    let ei = 1.2 * ei_scale;
    let slope =
        contrail_mixing_slope(ei, cp, pressure, epsilon, heat, eta).map_err(echo_lab::lab_err)?;
    let e_i = ice_saturation_pressure(Temperature::new(t_amb))
        .map_err(echo_lab::lab_err)?
        .value();
    let e_amb = rh_i * e_i;
    let threshold =
        contrail_threshold_temperature(Pressure::new(e_amb), slope).map_err(echo_lab::lab_err)?;
    let t_star = contrail_tangency_temperature(slope).map_err(echo_lab::lab_err)?;
    let forms = contrail_forms(Temperature::new(t_amb), threshold);
    let e_star = water_saturation_pressure(t_star)
        .map_err(echo_lab::lab_err)?
        .value();
    let tangent_line_at_star = e_amb + slope * (t_star.value() - threshold.value());

    let cold_forms = contrail_forms(
        Temperature::new(215.0),
        contrail_threshold_temperature(
            Pressure::new(
                1.08 * ice_saturation_pressure(Temperature::new(215.0))
                    .map_err(echo_lab::lab_err)?
                    .value(),
            ),
            slope,
        )
        .map_err(echo_lab::lab_err)?,
    );
    let warm_forms = contrail_forms(
        Temperature::new(250.0),
        contrail_threshold_temperature(
            Pressure::new(
                1.08 * ice_saturation_pressure(Temperature::new(250.0))
                    .map_err(echo_lab::lab_err)?
                    .value(),
            ),
            slope,
        )
        .map_err(echo_lab::lab_err)?,
    );
    let dry_forms = contrail_forms(
        Temperature::new(215.0),
        contrail_threshold_temperature(
            Pressure::new(
                0.9 * ice_saturation_pressure(Temperature::new(215.0))
                    .map_err(echo_lab::lab_err)?
                    .value(),
            ),
            slope,
        )
        .map_err(echo_lab::lab_err)?,
    );
    let dry_persists = contrail_persists(
        Temperature::new(215.0),
        Pressure::new(
            0.9 * ice_saturation_pressure(Temperature::new(215.0))
                .map_err(echo_lab::lab_err)?
                .value(),
        ),
    )
    .map_err(echo_lab::lab_err)?;
    let wet_persists = contrail_persists(
        Temperature::new(215.0),
        Pressure::new(
            1.1 * ice_saturation_pressure(Temperature::new(215.0))
                .map_err(echo_lab::lab_err)?
                .value(),
        ),
    )
    .map_err(echo_lab::lab_err)?;

    let e_i_233 = ice_saturation_pressure(Temperature::new(233.15))
        .map_err(echo_lab::lab_err)?
        .value();
    let e_i_triple = ice_saturation_pressure(Temperature::new(273.16))
        .map_err(echo_lab::lab_err)?
        .value();

    let mut mixing_line = Vec::new();
    let mut water_curve = Vec::new();
    for i in 0..=80 {
        let temp = 200.0 + 80.0 * f64::from(i) / 80.0;
        mixing_line.push((temp, e_amb + slope * (temp - t_amb)));
        water_curve.push((
            temp,
            water_saturation_pressure(Temperature::new(temp))
                .map_err(echo_lab::lab_err)?
                .value(),
        ));
    }
    // The slope near the tangency point can be checked numerically against the model.
    let slope_check = water_saturation_slope(t_star).map_err(echo_lab::lab_err)?;

    // Camera picture of the sky and the contrail line.
    let (w, h) = (128usize, 128usize);
    let sky_raw = xyz_of(|nm| planck(nm, 5772.0) / (nm / 550.0).powi(4));
    let cloud_raw = xyz_of(|nm| planck(nm, 5772.0));
    let sky = scale_xyz(sky_raw, 0.55);
    let cloud = scale_xyz(cloud_raw, 0.95);
    // Ice per metre of flight path: the emitted water plus the vapour that the supersaturated air
    // in the plume gives up (or takes back when it is dry), as grains of 1.5 um.
    let fuel_per_metre = 0.010_f64; // kg m^-1, twin-engine airliner, representative (unverified)
    let sigma_m = 20.0_f64; // plume half-width a few minutes old
    let vapour_density = e_i / (461.5 * t_amb);
    let plume_area = PI * (2.0 * sigma_m).powi(2);
    let ice_per_metre = if forms {
        (ei * fuel_per_metre + (rh_i - 1.0) * vapour_density * plume_area).max(0.0)
    } else {
        0.0
    };
    let peak_path = ice_per_metre / ((2.0 * PI).sqrt() * sigma_m);
    let optical_depth = 3.0 * 2.0 * peak_path / (4.0 * 917.0 * 1.5e-6);
    let image = camera_image(
        "contrail",
        "青空を横切る飛行機雲（白い線、周囲の青空との混色）",
        w,
        h,
        1.0,
        |col, row| {
            let _ = col;
            let dy = (row as f64 - (h as f64 * 0.45)) / 4.0;
            let a = 1.0 - (-optical_depth * (-0.5 * dy * dy).exp()).exp();
            core::array::from_fn(|i| sky[i] * (1.0 - a) + cloud[i] * a)
        },
    )?;
    let band_row = (h as f64 * 0.45).round() as usize;
    let centre_pixel = image.pixels[band_row * w + w / 2];
    let sky_pixel = image.pixels[4 * w + w / 2];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("mixing_line", "T (K)", "e (Pa)", mixing_line),
            Series::new("water_saturation", "T (K)", "e_w (Pa)", water_curve),
            Series::new(
                "formation_state",
                "temperature (K)",
                "e (Pa)",
                vec![(t_amb, 0.0), (t_amb, e_amb)],
            ),
        ],
        checks: vec![
            Check::relative(
                "ice saturation pressure at 233.15 K (Pa)",
                TERM,
                (Evidence::Measured, "card PH-09-055 hand check e_i ≈ 12.8 Pa (Murphy & Koop 2005)"),
                e_i_233,
                12.8,
                2.0e-2,
            ),
            Check::relative(
                "ice saturation pressure at the triple point (Pa)",
                TERM,
                (Evidence::Measured, "triple point 273.16 K gives 611.66 Pa"),
                e_i_triple,
                611.66,
                5.0e-3,
            ),
            Check::relative(
                "tangency slope of e_w at T* equals the mixing slope (Pa K^-1)",
                TERM,
                (Evidence::Analytic, "Schmidt–Appleman tangency de_w/dT = G"),
                slope_check,
                slope,
                1.0e-4,
            ),
            Check::relative(
                "mixing line at T* equals the water saturation curve (Pa)",
                TERM,
                (Evidence::Analytic, "e_amb + G (T* - T_threshold) = e_w(T*)"),
                tangent_line_at_star,
                e_star,
                1.0e-9,
            ),
            Check::absolute(
                "contrail forms at the default cold ambient state (1)",
                TERM,
                (Evidence::Invariant, "T_amb = 215 K is below the threshold"),
                if forms { 1.0 } else { 0.0 },
                1.0,
                1.0e-9,
            ),
            Check::absolute(
                "colder ambient forms while warmer ambient does not (1)",
                TERM,
                (Evidence::Invariant, "formation is easier colder: 215 K forms, 250 K does not"),
                if cold_forms && !warm_forms { 0.0 } else { 1.0 },
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "RH_i 0.9 forms but does not persist; RH_i 1.1 persists (1)",
                TERM,
                (Evidence::Invariant, "persistence needs ice supersaturation"),
                if dry_forms && !dry_persists && wet_persists { 0.0 } else { 1.0 },
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "contrail line pixel brighter than sky (luma)",
                TERM,
                (Evidence::Invariant, "the white contrail stands out against the blue sky"),
                (luma(sky_pixel) - luma(centre_pixel)).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "contrail line pixel is whiter than the sky (B/R lower) (1)",
                TERM,
                (Evidence::Invariant, "the white ice cloud lowers the blue/red ratio"),
                ((f64::from(centre_pixel[2]) / f64::from(centre_pixel[0]).max(1e-9))
                    - (f64::from(sky_pixel[2]) / f64::from(sky_pixel[0]).max(1e-9)))
                .max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "opacity of the contrail read from the image (1)",
                TERM,
                (Evidence::Analytic, "1 - exp(-3 Q W / (4 rho r)) for the ice path W of the emitted and deposited water, Q = 2"),
                (f64::from(centre_pixel[0]) - f64::from(sky_pixel[0]))
                    / (xyz_to_linear_srgb(cloud)[0] - f64::from(sky_pixel[0])),
                1.0 - (-optical_depth).exp(),
                1.0e-2,
            ),
        ],
        warnings: vec![
            "T1: Schmidt–Appleman mixing line; propulsion efficiency 0.3, EI_H2O 1.2 and fuel heat 43 MJ kg^-1 are representative unverified values".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-058 smog
// ---------------------------------------------------------------------------

fn smog_path(
    initial: SmogState,
    j: f64,
    k: f64,
    dt: f64,
    steps: usize,
    stride: usize,
) -> Result<Vec<(f64, SmogState)>, LabError> {
    let mut state = initial;
    let mut path = vec![(0.0, state)];
    for i in 1..=steps {
        state = smog_step(state, j, k, dt).map_err(echo_lab::lab_err)?;
        if i % stride == 0 {
            path.push((i as f64 * dt, state));
        }
    }
    Ok(path)
}

fn smog(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-058"];
    let j_scale = p.si_value("atmos.upper_and_chemistry.smog_jno2_scale")?;
    let k_scale = p.si_value("atmos.upper_and_chemistry.smog_k1_scale")?;
    let no0 = p.si_value("atmos.upper_and_chemistry.smog_no_initial")?;
    let no20 = p.si_value("atmos.upper_and_chemistry.smog_no2_initial")?;
    let o30 = p.si_value("atmos.upper_and_chemistry.smog_o3_initial")?;

    let j = 8.0e-3 * j_scale;
    let k = 1.9e-20 * k_scale;
    let initial = SmogState {
        no: no0,
        no2: no20,
        o3: o30,
    };
    let path = smog_path(initial, j, k, 1.0, 2400, 20)?;
    let final_state = path
        .last()
        .map(|s| s.1)
        .ok_or_else(|| LabError("empty smog path".into()))?;

    let card_o3_ppb = leighton_ozone(8.0e-3, 1.9e-20, 20.0 * PPB_M3, 10.0 * PPB_M3)
        .map_err(echo_lab::lab_err)?
        / PPB_M3;
    let steady_leighton =
        leighton_ozone(j, k, final_state.no2, final_state.no).map_err(echo_lab::lab_err)?;
    let leighton_rel = (final_state.o3 - steady_leighton).abs() / steady_leighton.max(1e-300);

    let mut max_nox_drift = 0.0_f64;
    let mut max_ox_drift = 0.0_f64;
    let nox0 = no0 + no20;
    let ox0 = o30 + no20;
    for (_, s) in &path {
        max_nox_drift = max_nox_drift.max((s.no + s.no2 - nox0).abs() / nox0);
        max_ox_drift = max_ox_drift.max((s.o3 + s.no2 - ox0).abs() / ox0);
    }

    let high_j_path = smog_path(initial, j * 1.25, k, 1.0, 2400, 2400)?;
    let high_j = high_j_path
        .last()
        .map(|s| s.1)
        .ok_or_else(|| LabError("empty path".into()))?;
    let no_drop = high_j.no - final_state.no;
    let o3_rise = high_j.o3 - final_state.o3;

    let no_curve: Vec<(f64, f64)> = path.iter().map(|(t, s)| (*t, s.no / PPB_M3)).collect();
    let no2_curve: Vec<(f64, f64)> = path.iter().map(|(t, s)| (*t, s.no2 / PPB_M3)).collect();
    let o3_curve: Vec<(f64, f64)> = path.iter().map(|(t, s)| (*t, s.o3 / PPB_M3)).collect();

    // Camera picture of the brownish smog haze over a city horizon.
    let (w, h) = (128usize, 128usize);
    let sky_raw = xyz_of(|nm| 1.0 / (nm / 550.0).powi(4));
    let haze_raw = xyz_of(|nm| {
        (-((nm - 600.0) / 120.0).powi(2)).exp() + 0.2 * (-((nm - 450.0) / 50.0).powi(2)).exp()
    });
    let sky = scale_xyz(sky_raw, 0.5);
    let haze = scale_xyz(haze_raw, 0.75);
    let tau = (final_state.no2 / (5.0 * PPB_M3)) * 0.8 + (final_state.o3 / (50.0 * PPB_M3)) * 0.15;
    let image = camera_image(
        "smog_haze",
        "光化学スモッグの都市の霞（下が茶色がかった霞、上が青空）",
        w,
        h,
        1.0,
        |_col, row| {
            let y = row as f64 / (h - 1) as f64;
            // The haze layer is thin overhead; toward the horizon the path through it is long.
            let a = 1.0 - (-0.05 * tau / (1.0 - y + 0.03)).exp();
            core::array::from_fn(|i| sky[i] * (1.0 - a) + haze[i] * a)
        },
    )?;
    let top_pixel = image.pixels[2 * w + w / 2];
    let bottom_pixel = image.pixels[(h - 3) * w + w / 2];
    let top_rb = f64::from(top_pixel[0]) / f64::from(top_pixel[2]).max(1e-9);
    let bottom_rb = f64::from(bottom_pixel[0]) / f64::from(bottom_pixel[2]).max(1e-9);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("no_ppb", "time (s)", "NO (ppb)", no_curve),
            Series::new("no2_ppb", "time (s)", "NO2 (ppb)", no2_curve),
            Series::new("o3_ppb", "time (s)", "O3 (ppb)", o3_curve),
        ],
        checks: vec![
            Check::relative(
                "Leighton photostationary ozone for the card example (ppb)",
                TERM,
                (
                    Evidence::Analytic,
                    "card PH-09-058 hand check: J NO2/(k1 NO) ≈ 34 ppb",
                ),
                card_o3_ppb,
                34.0,
                1.0e-2,
            ),
            Check::absolute(
                "relative NOx conservation drift over the integration (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "NO + NO2 is conserved by the two reactions",
                ),
                max_nox_drift,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "relative odd-oxygen conservation drift over the integration (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "O3 + NO2 is conserved by the two reactions",
                ),
                max_ox_drift,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "final state reaches the Leighton relation (relative residual)",
                TERM,
                (
                    Evidence::Analytic,
                    "steady state satisfies J NO2 = k1 NO O3",
                ),
                leighton_rel,
                0.0,
                1.0e-3,
            ),
            Check::absolute(
                "higher J_NO2 lowers NO (ppb, positive drop)",
                TERM,
                (
                    Evidence::Invariant,
                    "more photolysis shifts NO2 toward NO and O3",
                ),
                (-no_drop).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "higher J_NO2 raises O3 (ppb, positive rise)",
                TERM,
                (
                    Evidence::Invariant,
                    "more photolysis shifts NO2 toward NO and O3",
                ),
                (-o3_rise).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "haze bottom pixel is browner than the top sky pixel (R/B difference)",
                TERM,
                (
                    Evidence::Invariant,
                    "the smog layer absorbs blue and looks brown",
                ),
                (top_rb - bottom_rb).max(0.0),
                0.0,
                1.0e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-059 acid rain
// ---------------------------------------------------------------------------

fn acid_rain(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-059"];
    let co2_scale = p.si_value("atmos.upper_and_chemistry.acid_co2_scale")?;
    let so2_scale = p.si_value("atmos.upper_and_chemistry.acid_so2_scale")?;
    let nox_scale = p.si_value("atmos.upper_and_chemistry.acid_nox_scale")?;

    let henry = 3.4e-2;
    let ka1 = 4.3e-7;
    let ka2 = 4.7e-11;
    let kw = 1.0e-14;
    let p_co2 = 4.0e-4 * co2_scale;
    let sulfate_base = 5.0e-6;
    let nitrate_base = 5.0e-6;
    let sulfate = sulfate_base * so2_scale;
    let nitrate = nitrate_base * nox_scale;

    let h_carbon = acid_carbon_hydrogen(p_co2, henry, ka1).map_err(echo_lab::lab_err)?;
    let ph_carbon = ph_from_hydrogen(h_carbon);
    let h_full_carbon =
        acid_full_hydrogen(p_co2, henry, ka1, ka2, kw, 0.0, 0.0).map_err(echo_lab::lab_err)?;
    let ph_full_carbon = ph_from_hydrogen(h_full_carbon);
    let h_acid =
        acid_strong_hydrogen(p_co2, henry, ka1, sulfate, nitrate).map_err(echo_lab::lab_err)?;
    let ph_acid = ph_from_hydrogen(h_acid);
    let h_full = acid_full_hydrogen(p_co2, henry, ka1, ka2, kw, sulfate, nitrate)
        .map_err(echo_lab::lab_err)?;
    let ph_full = ph_from_hydrogen(h_full);
    let h_acid_more = acid_strong_hydrogen(p_co2, henry, ka1, 2.0 * sulfate, nitrate)
        .map_err(echo_lab::lab_err)?;
    let ph_acid_more = ph_from_hydrogen(h_acid_more);
    let h_more_co2 = acid_strong_hydrogen(2.0 * p_co2, henry, ka1, sulfate, nitrate)
        .map_err(echo_lab::lab_err)?;
    let ph_more_co2 = ph_from_hydrogen(h_more_co2);

    let charge_residual = {
        let co2_term = ka1 * henry * p_co2 / h_acid;
        (h_acid - (co2_term + 2.0 * sulfate + nitrate)).abs() / h_acid
    };
    let full_residual = {
        let h = h_full;
        let co2_conc = henry * p_co2;
        let rhs = kw / h
            + ka1 * co2_conc / h
            + 2.0 * ka1 * ka2 * co2_conc / (h * h)
            + 2.0 * sulfate
            + nitrate;
        (h - rhs).abs() / h
    };

    // pH map downwind of a sulfur source: x 0..200 km, y -60..60 km.
    let (w, h) = (128usize, 128usize);
    let ph_min = 4.0_f64;
    let ph_max = 7.0_f64;
    let mut field = vec![0.0; w * h];
    let mut min_ph = f64::INFINITY;
    for row in 0..h {
        let y_km = -60.0 + 120.0 * row as f64 / (h - 1) as f64;
        for col in 0..w {
            let x_km = 200.0 * col as f64 / (w - 1) as f64;
            let plume = (-(x_km / 70.0).powi(2) - (y_km / 25.0).powi(2)).exp();
            let s_local = sulfate * (0.15 + 0.85 * plume);
            let n_local = nitrate * (0.25 + 0.5 * plume);
            let h_local = acid_strong_hydrogen(p_co2, henry, ka1, s_local, n_local)
                .map_err(echo_lab::lab_err)?;
            let ph = ph_from_hydrogen(h_local);
            min_ph = min_ph.min(ph);
            field[row * w + col] = ((ph - ph_min) / (ph_max - ph_min)).clamp(0.0, 1.0);
        }
    }
    let image = LabImage::false_color(
        "acid_rain_ph",
        "風下の降水 pH の地図（x: 0..200 km、y: -60..60 km、色は pH 4..7）",
        w,
        h,
        &field,
        (0.0, 1.0),
    )?;
    let centre_pixel = image.pixels[(h / 2) * w];
    let ph_centre_read = ph_min + (ph_max - ph_min) * decode_false_color(centre_pixel);
    let ph_centre_expected = ph_from_hydrogen(
        acid_strong_hydrogen(p_co2, henry, ka1, sulfate, 0.75 * nitrate)
            .map_err(echo_lab::lab_err)?,
    );

    let mut ph_series = Vec::new();
    for i in 0..=80 {
        let x_km = 200.0 * f64::from(i) / 80.0;
        let plume = (-(x_km / 70.0).powi(2)).exp();
        let s_local = sulfate * (0.15 + 0.85 * plume);
        let n_local = nitrate * (0.25 + 0.5 * plume);
        let h_local =
            acid_strong_hydrogen(p_co2, henry, ka1, s_local, n_local).map_err(echo_lab::lab_err)?;
        ph_series.push((x_km, ph_from_hydrogen(h_local)));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "ph_vs_downwind_distance",
            "downwind distance (km)",
            "pH",
            ph_series,
        )],
        checks: vec![
            Check::absolute(
                "clean rain pH for 400 ppm CO2 (pH)",
                TERM,
                (Evidence::Analytic, "card PH-09-059 hand check: pH ≈ 5.6"),
                (ph_carbon - 5.6).abs(),
                0.0,
                0.1,
            ),
            Check::absolute(
                "weak-acid formula minus full equilibrium pH with water and Ka2 (pH)",
                TERM,
                (Evidence::Analytic, "full charge balance with Kw and Ka2 vs sqrt(Ka1 KH pCO2)"),
                (ph_carbon - ph_full_carbon).abs(),
                0.0,
                0.05,
            ),
            Check::absolute(
                "simplified strong-acid pH minus full equilibrium pH for acid rain (pH)",
                TERM,
                (Evidence::Analytic, "full charge balance includes OH- and HCO3-/CO3^2-"),
                (ph_acid - ph_full).abs(),
                0.0,
                0.05,
            ),
            Check::absolute(
                "charge-balance residual of the strong-acid quadratic (1)",
                TERM,
                (Evidence::Invariant, "electroneutrality [H+] = Ka1 KH p/[H+] + strong anions"),
                charge_residual,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "charge-balance residual of the full bisection solution (1)",
                TERM,
                (Evidence::Invariant, "electroneutrality including OH-, HCO3-, CO3^2-"),
                full_residual,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "doubling sulfate lowers pH (negative pH change)",
                TERM,
                (Evidence::Invariant, "more sulfuric acid lowers pH"),
                (ph_acid_more - ph_acid).max(0.0),
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "doubling CO2 lowers pH (negative pH change)",
                TERM,
                (Evidence::Invariant, "more CO2 dissolves as carbonic acid"),
                (ph_more_co2 - ph_acid).max(0.0),
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "plume-centre pH read back from the image minus the model (pH)",
                TERM,
                (Evidence::Convergence, "invert the false-colour luminance at the centre pixel"),
                (ph_centre_read - ph_centre_expected).abs(),
                0.0,
                0.2,
            ),
            Check::absolute(
                "minimum map pH equals the plume-centre pH (pH)",
                TERM,
                (Evidence::Invariant, "the plume axis has the largest acid concentration"),
                (min_ph - ph_centre_expected).abs(),
                0.0,
                1.0e-3,
            ),
        ],
        warnings: vec![
            "T1: pH 4–6 range; limestone/soil buffering, sea salt and liquid-phase oxidation are not included".into(),
            "Henry and dissociation constants are 25 °C representative values (unverified)".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-060 ozone
// ---------------------------------------------------------------------------

fn ozone_layer(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-060"];
    let j2_scale = p.si_value("atmos.upper_and_chemistry.ozone_j2_scale")?;
    let j3_scale = p.si_value("atmos.upper_and_chemistry.ozone_j3_scale")?;
    let cl_scale = p.si_value("atmos.upper_and_chemistry.ozone_cl_loading_scale")?;
    let column = ozone_column(j2_scale, j3_scale, cl_scale).map_err(echo_lab::lab_err)?;

    let mut max_balance = 0.0_f64;
    let mut profile = Vec::new();
    for layer in &column.layers {
        let co2 = 0.21 * exponential_air_density(layer.altitude_m);
        let production = 2.0 * layer.j2 * co2;
        let loss = 2.0 * 8.0e-21 * layer.o * layer.o3 + 2.0 * layer.cl_cycle;
        if production > 1.0e-30 {
            max_balance = max_balance.max((production - loss).abs() / production);
        }
        profile.push((layer.altitude_m / 1000.0, layer.o3));
    }

    let no_j2 = ozone_column(0.0, j3_scale, cl_scale).map_err(echo_lab::lab_err)?;
    let no_cl = ozone_column(j2_scale, j3_scale, 0.0).map_err(echo_lab::lab_err)?;
    let more_cl = ozone_column(j2_scale, j3_scale, 2.0 * cl_scale).map_err(echo_lab::lab_err)?;
    let more_j2 = ozone_column(1.5 * j2_scale, j3_scale, cl_scale).map_err(echo_lab::lab_err)?;
    let more_j3 = ozone_column(j2_scale, 1.5 * j3_scale, cl_scale).map_err(echo_lab::lab_err)?;

    // Diagnostic picture of O3 number density versus local solar time and altitude.
    let (w, h) = (128usize, 128usize);
    let mut field = vec![0.0; w * h];
    let mut max_val = 0.0_f64;
    for col in 0..w {
        let hour = 24.0 * col as f64 / (w - 1) as f64;
        let daylight = (PI * (hour - 6.0) / 12.0).sin().max(0.0);
        let prof =
            ozone_column(j2_scale * daylight, j3_scale, cl_scale).map_err(echo_lab::lab_err)?;
        for row in 0..h {
            let z_km = 60.0 * (1.0 - row as f64 / (h - 1) as f64);
            let idx = ((z_km * 1000.0 / 500.0).round() as usize).min(prof.layers.len() - 1);
            let val = prof.layers[idx].o3;
            max_val = max_val.max(val);
            field[row * w + col] = val;
        }
    }
    let max_val = max_val.max(1.0);
    let mapped: Vec<f64> = field
        .iter()
        .map(|v| (v / max_val).clamp(0.0, 1.0))
        .collect();
    let image = LabImage::false_color(
        "ozone_profile",
        "オゾン数密度の高度・地方時の分布（x: 0..24 h、y: 0..60 km、明るいほど高濃度）",
        w,
        h,
        &mapped,
        (0.0, 1.0),
    )?;
    let noon_col = ((12.0 / 24.0) * (w - 1) as f64).round() as usize;
    let mut best_row = 0usize;
    let mut best_l = f64::NEG_INFINITY;
    for row in 0..h {
        let l = luma(image.pixels[row * w + noon_col]);
        if l > best_l {
            best_l = l;
            best_row = row;
        }
    }
    let peak_read_km = 60.0 * (1.0 - best_row as f64 / (h - 1) as f64);
    let night_col = 2usize;
    let night_luma = luma(image.pixels[(h / 2) * w + night_col]);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "ozone_vertical_profile",
            "altitude (km)",
            "O3 number density (m^-3)",
            profile,
        )],
        checks: vec![
            Check::absolute(
                "total ozone column compared with the WMO ~300 DU value (DU)",
                TERM,
                (Evidence::Measured, "card PH-09-060: mid-latitude total ozone ≈ 300 DU (WMO, unverified)"),
                (column.column_du - 300.0).abs(),
                0.0,
                60.0,
            ),
            Check::absolute(
                "steady odd-oxygen production minus destruction relative residual (1)",
                TERM,
                (Evidence::Analytic, "2 J2 [O2] = 2 k4 [O][O3] + 2 F_Cl at every layer"),
                max_balance,
                0.0,
                1.0e-6,
            ),
            Check::absolute(
                "ozone column with J2 = 0 (DU)",
                TERM,
                (Evidence::Analytic, "no oxygen photolysis gives no ozone"),
                no_j2.column_du,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "increasing chlorine loading lowers the ozone column (DU)",
                TERM,
                (Evidence::Invariant, "the Cl catalytic cycle destroys odd oxygen"),
                (more_cl.column_du - column.column_du).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "turning off chlorine loading raises the ozone column (DU)",
                TERM,
                (Evidence::Invariant, "Chapman alone gives more ozone than with catalysts"),
                (column.column_du - no_cl.column_du).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "increasing J2 raises the ozone column (DU)",
                TERM,
                (Evidence::Invariant, "more O2 photolysis produces more odd oxygen"),
                (column.column_du - more_j2.column_du).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "increasing J3 lowers the ozone column (DU)",
                TERM,
                (Evidence::Invariant, "more O3 photolysis destroys odd oxygen"),
                (more_j3.column_du - column.column_du).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "ozone peak altitude read back from the image minus the model (km)",
                TERM,
                (Evidence::Convergence, "brightest pixel in the noon column"),
                (peak_read_km - column.peak_altitude_m / 1000.0).abs(),
                0.0,
                2.0,
            ),
            Check::absolute(
                "night-side pixel is darker than the noon peak (luma)",
                TERM,
                (Evidence::Invariant, "no photolysis at night removes ozone production"),
                (night_luma - best_l).max(0.0),
                0.0,
                1.0e-9,
            ),
        ],
        warnings: vec![
            "T1: reduced Chapman + Cl catalytic column with prescribed Gaussian O2 photolysis profile calibrated to ~300 DU; J2, J3 and Cl_y are unverified model values".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-062 noctilucent clouds
// ---------------------------------------------------------------------------

fn noctilucent(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-062"];
    let altitude = p.si_value("atmos.upper_and_chemistry.nlc_altitude")?;
    let temperature =
        Temperature::new(p.si_value("atmos.upper_and_chemistry.nlc_mesopause_temperature")?);
    let mixing = p.si_value("atmos.upper_and_chemistry.nlc_water_vapor_mixing_ratio")?;
    let alpha = p.si_value("atmos.upper_and_chemistry.nlc_adhesion_coefficient")?;
    let nucleus_scale = p.si_value("atmos.upper_and_chemistry.nlc_ice_nucleus_scale")?;
    let depression = p.si_value("atmos.upper_and_chemistry.nlc_solar_depression")?;

    let atmosphere = UsStandardAtmosphere::us1976().map_err(echo_lab::lab_err)?;
    let state = atmosphere
        .state_at_geometric(GeometricAltitude::new(Length::new(altitude)))
        .map_err(echo_lab::lab_err)?;
    let pressure = state.pressure;
    let p_h2o = mixing * pressure.value();
    let r_v = K_B / (0.018_015_28 / 6.022_140_76e23);
    let vapor0 = p_h2o / (r_v * temperature.value());
    let sat_p = ice_saturation_pressure(temperature).map_err(echo_lab::lab_err)?;
    let sat_density = sat_p.value() / (r_v * temperature.value());
    let saturation_ratio = p_h2o / sat_p.value();
    let flat_ratio = mixing * pressure.value()
        / ice_saturation_pressure(Temperature::new(160.0))
            .map_err(echo_lab::lab_err)?
            .value();

    let ice_density = 917.0_f64;
    let nuclei = 1.0e8 * nucleus_scale;
    let r0 = 2.0e-8_f64;
    let dt = 30.0_f64;
    let steps = 60usize;
    let mut state_nlc = NlcState {
        radius: r0,
        vapor_density: vapor0,
    };
    let mut radius_series = vec![(0.0, r0)];
    let mut vapor_series = vec![(0.0, vapor0)];
    for i in 1..=steps {
        state_nlc = state_nlc
            .step(temperature, sat_density, alpha, ice_density, nuclei, dt)
            .map_err(echo_lab::lab_err)?;
        if i % 6 == 0 {
            radius_series.push((i as f64 * dt, state_nlc.radius));
            vapor_series.push((i as f64 * dt, state_nlc.vapor_density));
        }
    }
    let mass_initial = vapor0 + nuclei * 4.0 / 3.0 * PI * ice_density * r0.powi(3);
    let mass_final =
        state_nlc.vapor_density + nuclei * 4.0 / 3.0 * PI * ice_density * state_nlc.radius.powi(3);
    let mass_drift = (mass_final - mass_initial).abs() / mass_initial;

    let rate = nlc_growth_rate(temperature, vapor0, sat_density, alpha, ice_density)
        .map_err(echo_lab::lab_err)?;
    let mut free_state = NlcState {
        radius: r0,
        vapor_density: vapor0,
    };
    let duration = 1800.0;
    let mut t = 0.0;
    let free_dt = 30.0_f64;
    while t < duration - 1e-9 {
        let step = free_dt.min(duration - t);
        free_state = free_state
            .step(temperature, sat_density, alpha, ice_density, 0.0, step)
            .map_err(echo_lab::lab_err)?;
        t += step;
    }
    let linear_expected = r0 + rate.value() * duration;
    let vbar = water_thermal_speed(temperature)
        .map_err(echo_lab::lab_err)?
        .value();
    let rate_expected = alpha * vbar * (vapor0 - sat_density) / (4.0 * ice_density);

    // Camera picture of the twilight sky with a wavy NLC band.
    let (w, h) = (128usize, 128usize);
    let dark_raw = xyz_of(|nm| 1.0 / (nm / 450.0).powi(3));
    let nlc_raw = xyz_of(|nm| (-((nm - 470.0) / 140.0).powi(2)).exp() + 0.15);
    let dark = scale_xyz(dark_raw, 0.08);
    let nlc = scale_xyz(nlc_raw, 0.55);
    let window = if (6.0_f64.to_radians()..=16.0_f64.to_radians()).contains(&depression) {
        let x = (depression - 6.0_f64.to_radians()) / 10.0_f64.to_radians();
        (4.0 * x * (1.0 - x)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let scatter = (nuclei * state_nlc.radius * state_nlc.radius) / (1.0e8 * r0 * r0);
    let band_strength = (0.25 * scatter * window).clamp(0.0, 0.9);
    let image = camera_image(
        "noctilucent",
        "夕暮れの夜空に浮かぶ夜光雲の青白い帯（太陽抑角と粒子の散乱強度から）",
        w,
        h,
        1.0,
        |col, row| {
            let x = col as f64 / (w - 1) as f64;
            let band_y = 0.45 + 0.05 * (4.0 * PI * x).sin();
            let y = row as f64 / (h - 1) as f64;
            let dy = (y - band_y) / 0.035;
            let a = band_strength * (-0.5 * dy * dy).exp();
            core::array::from_fn(|i| dark[i] * (1.0 - a) + nlc[i] * a)
        },
    )?;
    let band_row = (0.45 * (h - 1) as f64).round() as usize;
    let band_pixel = image.pixels[band_row * w + w / 2];
    let sky_pixel = image.pixels[5 * w + w - 5];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("particle_radius", "time (s)", "radius (m)", radius_series),
            Series::new("vapor_density", "time (s)", "water vapor (kg m^-3)", vapor_series),
        ],
        checks: vec![
            Check::relative(
                "ice saturation pressure at the triple point (Pa)",
                TERM,
                (Evidence::Measured, "triple point 273.16 K gives 611.66 Pa"),
                ice_saturation_pressure(Temperature::new(273.16))
                    .map_err(echo_lab::lab_err)?
                    .value(),
                611.66,
                5.0e-3,
            ),
            Check::absolute(
                "saturation ratio S >= 1 at the cold mesopause (1)",
                TERM,
                (Evidence::Invariant, "NLC growth needs ice supersaturation"),
                (1.0 - saturation_ratio).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "saturation ratio S <= 1 at 160 K (1)",
                TERM,
                (Evidence::Invariant, "warmer mesopause is not ice-supersaturated at 5 ppmv"),
                (flat_ratio - 1.0).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "free-molecular growth rate dr/dt (m s^-1)",
                TERM,
                (Evidence::Analytic, "alpha vbar Delta rho_v / (4 rho_ice)"),
                rate.value(),
                rate_expected,
                1.0e-12,
            ),
            Check::relative(
                "no-depletion radius after 1800 s (m)",
                TERM,
                (Evidence::Analytic, "constant excess vapor gives r = r0 + rate t"),
                free_state.radius,
                linear_expected,
                1.0e-9,
            ),
            Check::absolute(
                "water mass conservation relative drift (1)",
                TERM,
                (Evidence::Invariant, "vapor loss equals ice mass gain"),
                mass_drift,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "NLC band pixel brighter than the dark sky (luma)",
                TERM,
                (Evidence::Invariant, "the ice particles scatter sunlight into a bright band"),
                (luma(sky_pixel) - luma(band_pixel)).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "NLC band pixel is bluish (B >= R) (1)",
                TERM,
                (Evidence::Invariant, "ice scattering gives a blue-white cloud"),
                (f64::from(band_pixel[0]) - f64::from(band_pixel[2])).max(0.0),
                0.0,
                1.0e-9,
            ),
        ],
        warnings: vec![
            "T1: free-molecular growth; A and quenching data are not used here and the ice nucleus number density is a representative unverified value".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-063 sprite
// ---------------------------------------------------------------------------

fn sprite(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-063"];
    let charge_moment = p.si_value("atmos.upper_and_chemistry.tle_charge_moment")?;
    let source_height = p.si_value("atmos.upper_and_chemistry.tle_source_height")?;
    let threshold_td = p.si_value("atmos.upper_and_chemistry.tle_threshold")? * 1.0e21;

    let atmosphere = UsStandardAtmosphere::us1976().map_err(echo_lab::lab_err)?;
    let n_sea = 101_325.0 / (K_B * 273.15);
    let field_at_sea_for_1td = n_sea * 1.0e-21;

    // Profile from 50 to 86 km.
    let mut profile = Vec::new();
    let mut intensity_profile = Vec::new();
    let mut max_intensity = 0.0_f64;
    let mut threshold_alt = 86_000.0_f64;
    let mut found_threshold = false;
    for i in 0..=36 {
        let z = 50_000.0 + 1000.0 * f64::from(i);
        let st = atmosphere
            .state_at_geometric(GeometricAltitude::new(Length::new(z)))
            .map_err(echo_lab::lab_err)?;
        let n = st.pressure.value() / (K_B * st.temperature.value());
        let field =
            sprite_electric_field(charge_moment, source_height, z).map_err(echo_lab::lab_err)?;
        let en = reduced_field_td(field, n);
        let intensity = sprite_intensity(n, field, threshold_td);
        max_intensity = max_intensity.max(intensity);
        profile.push((z / 1000.0, en));
        intensity_profile.push((z / 1000.0, intensity));
        if !found_threshold && en > threshold_td {
            threshold_alt = z;
            found_threshold = true;
        }
    }
    let _ = atmosphere;

    // Independent check of the electric field by integrating E dz against the potential.
    let z1 = 60_000.0;
    let z2 = 80_000.0;
    let n_int = 2000usize;
    let dz = (z2 - z1) / n_int as f64;
    let mut integral = 0.0_f64;
    for i in 0..=n_int {
        let z = z1 + dz * i as f64;
        let w = if i == 0 || i == n_int {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        let e =
            sprite_electric_field(charge_moment, source_height, z).map_err(echo_lab::lab_err)?;
        integral += w * e;
    }
    integral *= dz / 3.0;
    let potential_drop = sprite_potential(charge_moment, source_height, z1)
        .map_err(echo_lab::lab_err)?
        - sprite_potential(charge_moment, source_height, z2).map_err(echo_lab::lab_err)?;

    // Just below and above the threshold at the density of 70 km.
    let n_70 = {
        let st = atmosphere
            .state_at_geometric(GeometricAltitude::new(Length::new(70_000.0)))
            .map_err(echo_lab::lab_err)?;
        st.pressure.value() / (K_B * st.temperature.value())
    };
    let low_intensity = sprite_intensity(n_70, 0.99 * threshold_td * 1.0e-21 * n_70, threshold_td);
    let more_charge = sprite_electric_field(2.0 * charge_moment, source_height, 70_000.0)
        .map_err(echo_lab::lab_err)?;
    let base_charge =
        sprite_electric_field(charge_moment, source_height, 70_000.0).map_err(echo_lab::lab_err)?;

    // Camera picture of a red sprite above the cloud top.
    let (w, h) = (128usize, 128usize);
    let red_raw = xyz_of(|nm| {
        (-((nm - 640.0) / 30.0).powi(2)).exp()
            + 0.7 * (-((nm - 675.0) / 25.0).powi(2)).exp()
            + 0.2 * (-((nm - 610.0) / 20.0).powi(2)).exp()
    });
    let white_y = 1.0;
    let image = camera_image(
        "sprite",
        "雷雲上空の準静電場で光る領域（スプライトハロー。枝分かれは模型に無い。x: 水平 -30..30 km、y: 高度 50..86 km、N2 の発光帯）",
        w,
        h,
        white_y,
        |col, row| {
            let z = 86_000.0 - 36_000.0 * row as f64 / (h - 1) as f64;
            let st = match atmosphere.state_at_geometric(GeometricAltitude::new(Length::new(z))) {
                Ok(s) => s,
                Err(_) => return [0.0, 0.0, 0.0],
            };
            let n = st.pressure.value() / (K_B * st.temperature.value());
            let field = sprite_electric_field(charge_moment, source_height, z).unwrap_or(0.0);
            let x = -30_000.0 + 60_000.0 * col as f64 / (w - 1) as f64;
            // Off the axis a vertical dipole has (z/R)^3 sqrt(1 + 3 cos^2) / 2 of the field on it.
            let r2 = x * x + z * z;
            let off_axis = (z * z / r2).powf(1.5) * (1.0 + 3.0 * z * z / r2).sqrt() / 2.0;
            let intensity = sprite_intensity(n, field * off_axis, threshold_td);
            let brightness = if max_intensity > 0.0 {
                intensity / max_intensity
            } else {
                0.0
            };
            [
                red_raw[0] * brightness,
                red_raw[1] * brightness,
                red_raw[2] * brightness,
            ]
        },
    )?;
    let mut max_pixel = [0.0_f32; 3];
    let mut max_l = -1.0_f64;
    for row in 0..h {
        for col in 0..w {
            let px = image.pixels[row * w + col];
            let l = luma(px);
            if l > max_l {
                max_l = l;
                max_pixel = px;
            }
        }
    }
    let red_blue = f64::from(max_pixel[0]) / f64::from(max_pixel[2]).max(1e-9);
    // Lowest illuminated altitude from the image (largest row above the 10% luma threshold).
    let mut onset_row = h - 1;
    for row in (0..h).rev() {
        if luma(image.pixels[row * w + w / 2]) > 0.1 * max_l {
            onset_row = row;
            break;
        }
    }
    // The same 10 % level found by bisection of the continuous model between 50 and 86 km.
    let level = |z: f64| -> Result<f64, LabError> {
        let st = atmosphere
            .state_at_geometric(GeometricAltitude::new(Length::new(z)))
            .map_err(echo_lab::lab_err)?;
        let n = st.pressure.value() / (K_B * st.temperature.value());
        let field =
            sprite_electric_field(charge_moment, source_height, z).map_err(echo_lab::lab_err)?;
        Ok(sprite_intensity(n, field, threshold_td) - 0.1 * max_intensity)
    };
    let onset_model_km = {
        let (mut lo, mut hi) = (50_000.0_f64, threshold_alt);
        while hi < 86_000.0 && level(hi)? <= 0.0 {
            hi += 200.0;
        }
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            if level(mid)? > 0.0 {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        0.5 * (lo + hi) / 1000.0
    };
    let onset_alt_km = 86.0 - 36.0 * onset_row as f64 / (h - 1) as f64;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("reduced_field", "altitude (km)", "E/N (Td)", profile),
            Series::new(
                "emission_profile",
                "altitude (km)",
                "emission intensity (a.u.)",
                intensity_profile,
            ),
        ],
        checks: vec![
            Check::relative(
                "sea-level air number density p/(kB T) (m^-3)",
                TERM,
                (Evidence::Analytic, "card PH-09-063: 2.6868e25 m^-3 at 0 °C, 1 atm"),
                n_sea,
                2.6868e25,
                1.0e-4,
            ),
            Check::relative(
                "electric field at sea-level N for 1 Td (V m^-1)",
                TERM,
                (Evidence::Analytic, "E = N × 1e-21 V m^2 gives 2.687e4 V m^-1"),
                field_at_sea_for_1td,
                26_868.0,
                1.0e-4,
            ),
            Check::relative(
                "integral of E dz over 60-80 km equals the potential drop (V)",
                TERM,
                (Evidence::Analytic, "E = -dV/dz for the vertical dipole potential"),
                integral,
                potential_drop,
                1.0e-4,
            ),
            Check::absolute(
                "emission below the threshold altitude is zero (a.u.)",
                TERM,
                (Evidence::Analytic, "E/N < threshold gives no ionisation"),
                low_intensity,
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "doubling the charge moment doubles the field (V m^-1)",
                TERM,
                (Evidence::Invariant, "the quasi-electrostatic field is linear in Delta M"),
                (more_charge - 2.0 * base_charge).abs(),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "altitude where the breakdown field is first exceeded (km)",
                TERM,
                (Evidence::Measured, "sprites start at about 65-85 km (high-speed imaging, Stenbaek-Nielsen and McHarg 2008; unverified)"),
                threshold_alt / 1000.0,
                75.0,
                10.0,
            ),
            Check::absolute(
                "emission region exists above the threshold crossing (1)",
                TERM,
                (Evidence::Invariant, "the default charge moment exceeds threshold in the upper mesosphere"),
                if found_threshold && max_intensity > 0.0 { 0.0 } else { 1.0 },
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "sprite emission is red: (1.5 - R/B)^+ (1)",
                TERM,
                (Evidence::Invariant, "N2 first-positive bands have R/B well above 1.5"),
                (1.5 - red_blue).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "lower edge of the glow read from the image, 10 % of the maximum (km)",
                TERM,
                (Evidence::Convergence, "bisection of the model on the axis; the image has 0.28 km per row"),
                onset_alt_km,
                onset_model_km,
                0.6,
            ),
        ],
        warnings: vec![
            "T1: quasi-electrostatic dipole field approximation; threshold 30 Td and charge moment are representative unverified values; no electron fluid model".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-09-064 airglow
// ---------------------------------------------------------------------------

fn airglow(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-09-064"];
    let prod_scale = p.si_value("atmos.upper_and_chemistry.airglow_production_scale")?;
    let quench_scale = p.si_value("atmos.upper_and_chemistry.airglow_quenching_scale")?;
    let green_scale = p.si_value("atmos.upper_and_chemistry.airglow_green_line_scale")?;
    let red_scale = p.si_value("atmos.upper_and_chemistry.airglow_red_line_scale")?;

    let a_green = 1.26_f64;
    let a_red = 0.0083_f64;
    let kq_green = 4.0e-18_f64;
    let kq_red = 2.6e-17_f64;
    let p0_green = 1.0e8_f64 * prod_scale * green_scale;
    let p0_red = 2.0e6_f64 * prod_scale * red_scale;

    let mut green_profile = Vec::new();
    let mut red_profile = Vec::new();
    let mut balance_residual = 0.0_f64;
    let mut green_vertical_column = 0.0_f64;
    let mut red_vertical_column = 0.0_f64;
    let dz = 1000.0_f64;
    for i in 0..=230 {
        let z = 70_000.0 + dz * f64::from(i);
        let n = exponential_air_density(z);
        let p_green = gaussian_production(z, 97_000.0, 5000.0, p0_green);
        let p_red = gaussian_production(z, 250_000.0, 20_000.0, p0_red);
        let q_green = kq_green * 0.21 * n * quench_scale;
        let q_red = kq_red * 0.78 * n * quench_scale;
        let e_green = airglow_emission(p_green, a_green, q_green).map_err(echo_lab::lab_err)?;
        let e_red = airglow_emission(p_red, a_red, q_red).map_err(echo_lab::lab_err)?;
        if p_green > 1.0e5 {
            let n_exc = e_green / a_green;
            let rate_balance = (e_green + q_green * n_exc - p_green).abs() / p_green;
            balance_residual = balance_residual.max(rate_balance);
        }
        green_profile.push((z / 1000.0, e_green));
        red_profile.push((z / 1000.0, e_red));
        green_vertical_column += e_green * dz;
        red_vertical_column += e_red * dz;
    }

    let no_quench = airglow_emission(7.5, 1.26, 0.0).map_err(echo_lab::lab_err)?;
    let strong_quench = airglow_emission(7.5, 1.26, 1.0e9).map_err(echo_lab::lab_err)?;
    let strong_expected = 1.26 * 7.5 / 1.0e9;
    let energy_557 = photon_energy_ev(557.7).map_err(echo_lab::lab_err)?;
    let green_emission_default = green_profile
        .iter()
        .find(|(z, _)| (*z - 97.0).abs() < 0.01)
        .map(|(_, e)| *e)
        .unwrap_or(0.0);
    let green_half_quench = airglow_emission(
        p0_green,
        a_green,
        kq_green * 0.21 * exponential_air_density(97_000.0) * quench_scale * 2.0,
    )
    .map_err(echo_lab::lab_err)?;

    // Camera picture of the night sky: airglow brightens toward the horizon.
    let (w, h) = (128usize, 128usize);
    let radius = 6.371e6_f64;
    let line_xyz = |nm: f64, centre: f64| -> f64 { (-0.5 * ((nm - centre) / 1.5).powi(2)).exp() };
    let xyz_at = |col: usize, row: usize| -> [f64; 3] {
        let _ = col;
        let elev = (PI / 2.0) * (h - 1 - row) as f64 / (h - 1) as f64;
        let fg = van_rhijn_factor(elev, 97_000.0, radius).unwrap_or(1.0);
        let fr = van_rhijn_factor(elev, 250_000.0, radius).unwrap_or(1.0);
        let g = green_vertical_column * fg;
        let r = red_vertical_column * fr;
        xyz_of(|nm| g * line_xyz(nm, 557.7) + r * line_xyz(nm, 630.0))
    };
    let mut xyz = Vec::with_capacity(w * h);
    for row in 0..h {
        for col in 0..w {
            xyz.push(xyz_at(col, row));
        }
    }
    let white_y = xyz[(h - 1) * w][1].max(1e-30); // the horizon is the brightest row
    let image = LabImage::from_xyz(
        "airglow_sky",
        "大気光でほのかに光る夜空（下が地平線方向で van Rhijn 効果により明るい）",
        w,
        h,
        &xyz,
        white_y,
    )?;
    let zenith_pixel = image.pixels[w / 2];
    let horizon_pixel = image.pixels[(h - 1) * w + w / 2];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("green_line", "altitude (km)", "emission (m^-3 s^-1)", green_profile),
            Series::new("red_line", "altitude (km)", "emission (m^-3 s^-1)", red_profile),
        ],
        checks: vec![
            Check::relative(
                "emission in the zero-quenching limit equals production (a.u.)",
                TERM,
                (Evidence::Analytic, "A P / (A + 0) = P"),
                no_quench,
                7.5,
                1.0e-12,
            ),
            Check::relative(
                "emission in the strong-quenching limit equals A P / q (a.u.)",
                TERM,
                (Evidence::Analytic, "A P / (A + q) -> A P / q for q >> A"),
                strong_quench,
                strong_expected,
                1.0e-6,
            ),
            Check::relative(
                "photon energy of the 557.7 nm green line (eV)",
                TERM,
                (Evidence::Measured, "hc/λ = 1239.84 / 557.7 = 2.2231 eV"),
                energy_557,
                2.2231,
                1.0e-4,
            ),
            Check::absolute(
                "steady-state production minus emission and quenching loss (relative)",
                TERM,
                (Evidence::Invariant, "P = A n* + q n* with epsilon = A n*"),
                balance_residual,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "green emission with doubled quenching over the default (1)",
                TERM,
                (Evidence::Analytic, "(A + q) / (A + 2 q) with q = k [O2] at 97 km"),
                green_half_quench / green_emission_default,
                {
                    let q = kq_green * 0.21 * exponential_air_density(97_000.0) * quench_scale;
                    (a_green + q) / (a_green + 2.0 * q)
                },
                1.0e-9,
            ),
            Check::absolute(
                "green emission at 97 km is positive (m^-3 s^-1)",
                TERM,
                (Evidence::Invariant, "the green line layer emits"),
                (1.0e-30 - green_emission_default).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "horizon brightness is higher than zenith (luma)",
                TERM,
                (Evidence::Invariant, "van Rhijn enhancement along a slant path"),
                (luma(zenith_pixel) - luma(horizon_pixel)).max(0.0),
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "zenith airglow pixel is green (G > R and G > B) (1)",
                TERM,
                (Evidence::Invariant, "the 557.7 nm O(1S) line dominates the visible night sky"),
                (f64::from(zenith_pixel[0]) - f64::from(zenith_pixel[1])).max(0.0)
                    + (f64::from(zenith_pixel[2]) - f64::from(zenith_pixel[1])).max(0.0),
                0.0,
                1.0e-9,
            ),
        ],
        warnings: vec![
            "T1: steady-state two-line volume emission; A, quenching rates and the exponential air density profile are representative unverified values".into(),
        ],
        ..LabOutput::default()
    })
}
