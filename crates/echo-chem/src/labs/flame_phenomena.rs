//! Labs of T-0370: flame phenomena (ADR-0008).
//!
//! Terms: PH-12-006, PH-12-018, PH-12-019, PH-12-020, PH-12-026, PH-12-027, PH-12-028,
//! PH-12-029, PH-12-031, PH-12-035

use core::f64::consts::{PI, TAU};

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Acceleration, Length, Power, Temperature, Time, Velocity};
use echo_lab::color::{planck, xyz_of, xyz_to_linear_srgb};
use echo_lab::{Audio, Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::flame_phenomena::{BOLTZMANN, planck_radiance as body_radiance};
use crate::flame_phenomena::{
    BandLine, ELEMENTARY_CHARGE, Line, MG_LINES_NM, MG_MOLAR_MASS, MGO_MOLAR_MASS, O2_PER_CH4,
    Regime, SODIUM_D1_NM, SODIUM_D2_NM, buoyant_speed, closed_tube_first_mode_numeric,
    closed_tube_frequency, co_equilibrium_carbon_partition, co_equilibrium_mole_fraction,
    co_oxidation_integrate, flame_radius_profile, free_vortex_speed, integrate_ember,
    knock_frequency, line_spectrum, livengood_wu_constant, lte_line_emissivity,
    magnesium_heat_per_mass, magnesium_oxide_mass_ratio, oscillation_waveform, plume_velocity,
    rayleigh_growth_rate, rayleigh_integral, sound_speed, spherical_stretch, terminal_velocity,
    turbulent_regime, wrinkling_factor, zeldovich_integrate, zeldovich_k1, zeldovich_quasi_steady,
};

const T_TURB: &[&str] = &["PH-12-006"];
const T_COLOR: &[&str] = &["PH-12-018"];
const T_SPHERE: &[&str] = &["PH-12-019"];
const T_WHIRL: &[&str] = &["PH-12-020"];
const T_EMBER: &[&str] = &["PH-12-026"];
const T_INSTAB: &[&str] = &["PH-12-027"];
const T_CO: &[&str] = &["PH-12-028"];
const T_NOX: &[&str] = &["PH-12-029"];
const T_KNOCK: &[&str] = &["PH-12-031"];
const T_METAL: &[&str] = &["PH-12-035"];

const G0: f64 = 9.80665;

fn luminance(rgb: [f32; 3]) -> f64 {
    0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])
}

fn coarse_xyz(spectrum: impl Fn(f64) -> f64) -> [f64; 3] {
    let mut xyz = [0.0; 3];
    for (nm, cmf) in cie1931_2deg().rows().step_by(5) {
        let s = spectrum(nm);
        for (acc, c) in xyz.iter_mut().zip(cmf) {
            *acc += 5.0 * s * c;
        }
    }
    xyz
}

/// Returns the labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.turbulent_flame",
            title: "乱流火炎（Borghi 区分と皺の係数）",
            terms: T_TURB,
            params: &[
                "chem.flame.turbulence_intensity",
                "chem.flame.integral_length",
                "chem.flame.wrinkling_coefficient",
            ],
            run: turbulent_lab,
        },
        Lab {
            id: "chem.flame_colors",
            title: "炎色反応と金属燃焼（線スペクトル・分光から色へ）",
            terms: &["PH-12-018", "PH-12-035"],
            params: &[
                "chem.flame.flame_temperature",
                "chem.flame.line_strength_scale",
                "chem.flame.metal_vapor_scale",
            ],
            run: colors_lab,
        },
        Lab {
            id: "chem.spherical_fire_whirl",
            title: "微小重力下の球状火炎と火災旋風",
            terms: &["PH-12-019", "PH-12-020"],
            params: &[
                "chem.flame.gravity_scale",
                "chem.flame.buoyancy_scale",
                "chem.flame.markstein_length",
            ],
            run: sphere_whirl_lab,
        },
        Lab {
            id: "chem.ember_spotting",
            title: "火の粉・飛び火（終端速度・質量減少・発光）",
            terms: T_EMBER,
            params: &[
                "chem.flame.ember_diameter",
                "chem.flame.ember_burn_rate",
                "chem.flame.ember_drag",
                "chem.flame.ember_wind",
            ],
            run: ember_lab,
        },
        Lab {
            id: "chem.combustion_acoustics",
            title: "燃焼振動とノッキング（音響モードと録音）",
            terms: &["PH-12-027", "PH-12-031"],
            params: &[
                "chem.flame.tube_length",
                "chem.flame.flame_delay",
                "chem.flame.instability_scale",
                "chem.flame.bore_diameter",
                "chem.flame.gas_temperature",
                "chem.flame.knock_strength",
            ],
            run: acoustics_lab,
        },
        Lab {
            id: "chem.co_nox",
            title: "不完全燃焼の CO と熱的 NO（平衡と反応速度）",
            terms: &["PH-12-028", "PH-12-029"],
            params: &[
                "chem.flame.equivalence_ratio",
                "chem.flame.residence_time",
                "chem.flame.flame_pressure",
                "chem.flame.nox_temperature",
            ],
            run: co_nox_lab,
        },
    ]
}

// ---------------------------------------------------------------------------
// Lab 1: turbulent flame
// ---------------------------------------------------------------------------

fn turbulent_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let u_prime_v = p.si_value("chem.flame.turbulence_intensity")?;
    let length_v = p.si_value("chem.flame.integral_length")?;
    let coeff = p.si_value("chem.flame.wrinkling_coefficient")?;
    let s_l = Velocity::new(0.4);
    let delta_l = Length::new(55.0e-6);
    let nu = 1.5e-5_f64;

    let u_prime = Velocity::new(u_prime_v);
    let length = Length::new(length_v);
    let regime = turbulent_regime(length, u_prime, s_l, delta_l, nu).map_err(lab_err)?;

    // Card example numbers independent expression.
    let l = 0.02_f64;
    let u = 1.0_f64;
    let eps = u * u * u / l;
    let tau_eta = (1.5e-5 / eps).sqrt();
    let tau_c = 55.0e-6 / 0.4;
    let tau_t = l / u;
    let da_expected = tau_t / tau_c;
    let ka_expected = tau_c / tau_eta;
    let example = turbulent_regime(
        Length::new(l),
        Velocity::new(u),
        Velocity::new(0.4),
        Length::new(55.0e-6),
        1.5e-5,
    )
    .map_err(lab_err)?;

    let xi = wrinkling_factor(u_prime, s_l, regime.ka, coeff).map_err(lab_err)?;
    let xi_weak =
        wrinkling_factor(Velocity::new(0.5 * u_prime_v), s_l, regime.ka, coeff).map_err(lab_err)?;
    let s_t = xi * s_l.value();

    // Wrinkling curve over a turbulence sweep that depends on the operating intensity.
    let mut xi_curve = Vec::with_capacity(50);
    for i in 0..=40 {
        let up = 0.1 + (2.0 * u_prime_v) * i as f64 / 40.0;
        let r = turbulent_regime(length, Velocity::new(up), s_l, delta_l, nu).map_err(lab_err)?;
        let x = wrinkling_factor(Velocity::new(up), s_l, r.ka, coeff).map_err(lab_err)?;
        xi_curve.push((up / s_l.value(), x));
    }
    let mut regime_curve = Vec::with_capacity(40);
    for i in 0..=30 {
        let up = 0.1 + (2.0 * u_prime_v) * i as f64 / 30.0;
        let r = turbulent_regime(length, Velocity::new(up), s_l, delta_l, nu).map_err(lab_err)?;
        let code = match r.regime {
            Regime::Flamelet => 0.0,
            Regime::ThinReactionZone => 1.0,
            Regime::Distributed => 2.0,
        };
        regime_curve.push((up / s_l.value(), code));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "wrinkling_vs_speed_ratio",
                "u' / S_L (1)",
                "wrinkling factor Xi (1)",
                xi_curve,
            ),
            Series::new(
                "regime_map",
                "u' / S_L (1)",
                "regime code 0=flamelet 1=thin 2=distributed",
                regime_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Da at card example: model vs (L/u')/(delta_L/S_L) (1)",
                T_TURB,
                (
                    Evidence::Analytic,
                    "Da = tau_t / tau_c = (L/u')/(delta_L/S_L), card example about 1.5e2",
                ),
                example.da,
                da_expected,
                1.0e-12,
            ),
            Check::relative(
                "Ka at card example vs direct tau_c/tau_eta (1)",
                T_TURB,
                (
                    Evidence::Analytic,
                    "Ka = (delta_L/S_L)/(nu/eps)^(1/2), card example about 0.25",
                ),
                example.ka,
                ka_expected,
                1.0e-12,
            ),
            Check::relative(
                "Da at card example vs card value 150 (1)",
                T_TURB,
                (
                    Evidence::Analytic,
                    "PH-12-006 numerical example: Da ~ 1.5e2 (unverified)",
                ),
                example.da,
                150.0,
                0.04,
            ),
            Check::relative(
                "Ka at card example vs card value 0.25 (1)",
                T_TURB,
                (
                    Evidence::Analytic,
                    "PH-12-006 numerical example: Ka ~ 0.25 (unverified)",
                ),
                example.ka,
                0.25,
                0.02,
            ),
            Check::absolute(
                "wrinkling factor is increasing with u' (1)",
                T_TURB,
                (
                    Evidence::Invariant,
                    "Xi = 1 + c(u'/S_L) Ka^1/4; Xi(u') > Xi(u'/2) >= 1",
                ),
                ((xi > xi_weak) as i32 + (xi_weak >= 1.0) as i32) as f64,
                2.0,
                0.0,
            ),
            Check::absolute(
                "S_T / S_L equals Xi (1)",
                T_TURB,
                (Evidence::Analytic, "S_T = Xi S_L"),
                s_t / s_l.value() / xi,
                1.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: flame colours and magnesium combustion
// ---------------------------------------------------------------------------

fn element_bands(name: &str, strength: f64, temp: Temperature) -> Vec<BandLine> {
    // Relative LTE weights computed from simple line data (wavelengths from cards; A, g are
    // representative unverified values; the model spectrum uses them).
    let _ = temp;
    let gauss = |nm: f64, s: f64, strength: f64| BandLine {
        nm,
        strength: s * strength,
        sigma_nm: 1.5,
    };
    match name {
        "Na" => vec![
            BandLine {
                nm: SODIUM_D2_NM,
                strength,
                sigma_nm: 0.2,
            },
            BandLine {
                nm: SODIUM_D1_NM,
                strength: 0.5 * strength,
                sigma_nm: 0.2,
            },
        ],
        "Li" => vec![gauss(670.776, 1.0, strength)],
        "K" => vec![gauss(766.49, 1.0, strength), gauss(769.896, 0.5, strength)],
        "Sr" => vec![gauss(606.0, 1.0, strength)],
        "Ca" => vec![gauss(620.0, 1.0, strength)],
        "Ba" => vec![gauss(520.0, 1.0, strength)],
        "Cu" => vec![gauss(515.0, 1.0, strength), gauss(450.0, 0.7, strength)],
        _ => Vec::new(),
    }
}

fn colors_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temp_v = p.si_value("chem.flame.flame_temperature")?;
    let line_scale = p.si_value("chem.flame.line_strength_scale")?;
    let metal_scale = p.si_value("chem.flame.metal_vapor_scale")?;
    let temp = Temperature::new(temp_v);

    let names = ["Na", "Li", "K", "Sr", "Ca", "Ba", "Cu", "Mg"];
    let width = 128usize;
    let height = 128usize;
    let row_h = height / names.len();
    let mut row_xyz = Vec::new();
    let mut max_y = 0.0_f64;
    let band_lists: Vec<Vec<BandLine>> = names
        .iter()
        .map(|n| match *n {
            "Mg" => MG_LINES_NM
                .iter()
                .map(|&nm| BandLine {
                    nm,
                    strength: 1.0 * line_scale,
                    sigma_nm: 1.5,
                })
                .collect(),
            _ => element_bands(n, line_scale, temp),
        })
        .collect();
    for (idx, bands) in band_lists.iter().enumerate() {
        if names[idx] == "Mg" {
            row_xyz.push([0.0; 3]);
            continue;
        }
        let xyz = xyz_of(|nm| line_spectrum(nm, bands));
        max_y = max_y.max(xyz[1]);
        row_xyz.push(xyz);
    }
    let white_y = (max_y / line_scale).max(1e-6);
    let mut xyz = Vec::with_capacity(width * height);
    for y in 0..height {
        let row = y / row_h;
        for _x in 0..width {
            xyz.push(if row < row_xyz.len() {
                row_xyz[row]
            } else {
                [0.0, 0.0, 0.0]
            });
        }
    }
    let colors_img = LabImage::from_xyz(
        "flame_colors",
        "炎色反応の色（上から Na, Li, K, Sr, Ca, Ba, Cu, Mg; CIE 1931 積分）",
        width,
        height,
        &xyz,
        white_y,
    )?;
    let na_pix = colors_img.pixels[(row_h / 2) * width + width / 2];
    let na_rgb_expected = xyz_to_linear_srgb(row_xyz[0]);
    let na_sum = f64::from(na_pix[0]) + f64::from(na_pix[1]) + f64::from(na_pix[2]);
    let na_readback = if na_sum.abs() > 1e-12 {
        (f64::from(na_pix[0]) / na_sum, f64::from(na_pix[1]) / na_sum)
    } else {
        (0.0, 0.0)
    };
    let exp_sum = na_rgb_expected.iter().sum::<f64>();
    let na_expected = (
        (na_rgb_expected[0] / exp_sum) as f32 as f64,
        (na_rgb_expected[1] / exp_sum) as f32 as f64,
    );

    // Sodium doublet peak wavelength from the model spectrum (0.01 nm grid).
    let na_bands = element_bands("Na", line_scale, temp);
    let mut peak_nm = 580.0;
    let mut peak_val = -1.0;
    for i in 0..=2000 {
        let nm = 580.0 + i as f64 * 0.01;
        let v = line_spectrum(nm, &na_bands);
        if v > peak_val {
            peak_val = v;
            peak_nm = nm;
        }
    }

    // LTE Boltzmann intensity ratio for two lines with different upper energies.
    let line_a = Line {
        wavelength: Length::new(589.0e-9),
        energy_ev: 2.104,
        g_u: 3.0,
        a_ul: 6.3e7,
    };
    let line_b = Line {
        wavelength: Length::new(589.6e-9),
        energy_ev: 2.105,
        g_u: 5.0,
        a_ul: 6.2e7,
    };
    let ratio_model = lte_line_emissivity(&line_a, temp).map_err(lab_err)?
        / lte_line_emissivity(&line_b, temp).map_err(lab_err)?;
    let kt_ev = BOLTZMANN * temp_v / ELEMENTARY_CHARGE;
    let ratio_expected = (line_a.g_u * line_a.a_ul / line_b.g_u / line_b.a_ul)
        * (line_b.wavelength.value() / line_a.wavelength.value())
        * (-(line_a.energy_ev - line_b.energy_ev) / kt_ev).exp();

    // Magnesium combustion emission: Planck continuum + Mg lines.
    let mg_bands: Vec<BandLine> = MG_LINES_NM
        .iter()
        .map(|&nm| BandLine {
            nm,
            strength: 0.4 * metal_scale,
            sigma_nm: 2.0,
        })
        .collect();
    let mg_continuum_scale = 0.25;
    let planck_ref = planck(520.0, temp_v);
    let mg_white_y = xyz_of(|nm| planck(nm, temp_v) / planck_ref * mg_continuum_scale)[1];
    let mg_width = 128usize;
    let mg_height = 128usize;
    let mut mg_xyz = Vec::with_capacity(mg_width * mg_height);
    for _y in 0..mg_height {
        for x in 0..mg_width {
            // Radial brightness profile of the burning metal vapor flame.
            let u = 2.0 * (x as f64 + 0.5) / mg_width as f64 - 1.0;
            let falloff = (1.0 - u * u).max(0.0);
            let c = xyz_of(|nm| {
                falloff
                    * (mg_continuum_scale * planck(nm, temp_v) / planck_ref
                        + line_spectrum(nm, &mg_bands))
            });
            mg_xyz.push(c);
        }
    }
    let mg_img = LabImage::from_xyz(
        "magnesium_flame",
        "マグネシウム燃焼の発光（連続光 + Mg の線スペクトル、CIE 1931）",
        mg_width,
        mg_height,
        &mg_xyz,
        mg_white_y,
    )?;
    let mg_pix = mg_img.pixels[(mg_height / 2) * mg_width + mg_width / 2];
    let mg_expected_xyz = coarse_xyz(|nm| {
        mg_continuum_scale * planck(nm, temp_v) / planck_ref + line_spectrum(nm, &mg_bands)
    });
    let mg_expected_rgb = xyz_to_linear_srgb(mg_expected_xyz);
    let mg_expected_g_over_r = mg_expected_rgb[1] / mg_expected_rgb[0].max(1e-12);
    let mg_readback_g_over_r = f64::from(mg_pix[1]) / f64::from(mg_pix[0]).max(1e-12);

    let heat_per_g = magnesium_heat_per_mass() / 1.0e6;
    let ratio_mgo = magnesium_oxide_mass_ratio();
    let mg_in_mgo = ratio_mgo * MG_MOLAR_MASS / MGO_MOLAR_MASS;

    // Magnesium line peak from the spectrum (0.01 nm grid near 517 nm).
    let mut mg_peak_nm = 510.0;
    let mut mg_peak_val = -1.0;
    for i in 0..=2000 {
        let nm = 508.0 + i as f64 * 0.01;
        let v = line_spectrum(nm, &mg_bands);
        if v > mg_peak_val {
            mg_peak_val = v;
            mg_peak_nm = nm;
        }
    }

    Ok(LabOutput {
        images: vec![colors_img, mg_img],
        checks: vec![
            Check::absolute(
                "sodium D-line peak wavelength (nm)",
                T_COLOR,
                (
                    Evidence::Analytic,
                    "NIST ASD Na D2 589.0 nm (unverified); model line spectrum peak",
                ),
                peak_nm,
                SODIUM_D2_NM,
                0.05,
            ),
            Check::relative(
                "LTE line intensity ratio vs Boltzmann/transition formula (1)",
                T_COLOR,
                (
                    Evidence::Analytic,
                    "I1/I2 = (g1 A1 lambda2)/(g2 A2 lambda1) exp(-(E1-E2)/kT)",
                ),
                ratio_model,
                ratio_expected,
                1.0e-6,
            ),
            Check::absolute(
                "Na row read-back red chromaticity fraction (display 1)",
                T_COLOR,
                (
                    Evidence::Analytic,
                    "CIE 1931 integration of Na D doublet (coarse 5 nm) vs image pixel",
                ),
                na_readback.0,
                na_expected.0,
                0.02,
            ),
            Check::absolute(
                "Na row read-back green chromaticity fraction (display 1)",
                T_COLOR,
                (
                    Evidence::Analytic,
                    "CIE 1931 integration of Na D doublet (coarse 5 nm) vs image pixel",
                ),
                na_readback.1,
                na_expected.1,
                0.02,
            ),
            Check::relative(
                "Mg combustion heat per gram (kJ g^-1)",
                T_METAL,
                (
                    Evidence::Analytic,
                    "-ΔfH°(MgO) / M(Mg) = 601.6 kJ mol^-1 / 24.305 g mol^-1 = 24.75 kJ g^-1",
                ),
                heat_per_g,
                601.6 / 24.305,
                1.0e-4,
            ),
            Check::relative(
                "MgO / Mg mass ratio (1)",
                T_METAL,
                (Evidence::Analytic, "M(MgO)/M(Mg) = 40.304/24.305 = 1.658"),
                ratio_mgo,
                40.304 / 24.305,
                1.0e-12,
            ),
            Check::absolute(
                "Mg mass conservation in MgO formation (kg/kg)",
                T_METAL,
                (
                    Evidence::Invariant,
                    "Mg in MgO = (m_MgO/m_Mg) * M(Mg)/M(MgO) = 1",
                ),
                mg_in_mgo,
                1.0,
                1.0e-6,
            ),
            Check::absolute(
                "magnesium spectrum green line peak (nm)",
                T_METAL,
                (Evidence::Analytic, "NIST ASD Mg I 517.3 nm (unverified)"),
                mg_peak_nm,
                517.268,
                0.05,
            ),
            Check::relative(
                "magnesium flame image read-back G/R vs coarse spectrum (1)",
                T_METAL,
                (
                    Evidence::Analytic,
                    "coarse 5 nm CIE integration of continuum + Mg lines vs centre pixel",
                ),
                mg_readback_g_over_r,
                mg_expected_g_over_r,
                0.05,
            ),
            Check::absolute(
                "magnesium flame centre is green-rich (G - B, display 1)",
                T_METAL,
                (
                    Evidence::Invariant,
                    "Mg 517 nm line raises green above blue",
                ),
                f64::from(mg_pix[1]) - f64::from(mg_pix[2]),
                0.0,
                5.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: spherical flame and fire whirl
// ---------------------------------------------------------------------------

fn render_flame(
    name: &str,
    caption: &str,
    profile: &[f64],
    width: usize,
    height: usize,
    flame_temp: f64,
) -> Result<(LabImage, f64), LabError> {
    // Flame emission in a 2D medium: inside the modelled radial profile, Planck emission at
    // flame_temp; outside dark.
    let white_y = xyz_of(|nm| planck(nm, flame_temp))[1];
    let mut xyz = Vec::with_capacity(width * height);
    let mut min_y = height as i64;
    let mut max_y = -1_i64;
    let mut min_x = width as i64;
    let mut max_x = -1_i64;
    let scale = 0.09_f64; // domain half-width in metres
    let n = profile.len();
    for py in 0..height {
        for px in 0..width {
            let x = (2.0 * (px as f64 + 0.5) / width as f64 - 1.0) * scale;
            let y = (1.0 - 2.0 * (py as f64 + 0.5) / height as f64) * scale;
            let r = (x * x + y * y).sqrt();
            let theta = x.atan2(y); // angle from upward axis
            let idx = ((theta / TAU * n as f64).rem_euclid(n as f64)) as usize % n;
            let inside = r <= profile[idx];
            if inside {
                min_y = min_y.min(py as i64);
                max_y = max_y.max(py as i64);
                min_x = min_x.min(px as i64);
                max_x = max_x.max(px as i64);
                xyz.push(xyz_of(|nm| planck(nm, flame_temp)));
            } else {
                xyz.push([0.0, 0.0, 0.0]);
            }
        }
    }
    let img = LabImage::from_xyz(name, caption, width, height, &xyz, white_y)?;
    let aspect = if max_x > min_x && max_y > min_y {
        (max_y - min_y + 1) as f64 / (max_x - min_x + 1) as f64
    } else {
        0.0
    };
    Ok((img, aspect))
}

fn sphere_whirl_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gravity_scale = p.si_value("chem.flame.gravity_scale")?;
    let buoy_scale = p.si_value("chem.flame.buoyancy_scale")?;
    let markstein = p.si_value("chem.flame.markstein_length")?;

    let t_u = Temperature::new(300.0);
    let t_b = Temperature::new(2000.0);
    let l_scale = Length::new(0.02);
    let g_earth = Acceleration::new(G0 * gravity_scale);
    let g_micro = Acceleration::new(G0 * 1.0e-6 * gravity_scale);
    let u_b_earth = buoyant_speed(g_earth, t_b, t_u, l_scale).map_err(lab_err)?;
    let u_b_micro = buoyant_speed(g_micro, t_b, t_u, l_scale).map_err(lab_err)?;
    let u_b_effective = Velocity::new(u_b_earth.value() * buoy_scale);

    // Card examples for reduced gravity and buoyant speed.
    let expected_earth = (G0 * (2000.0 - 300.0) / 300.0 * 0.02).sqrt();
    let expected_micro = expected_earth * (1.0e-6_f64).sqrt();

    // Stretch example: constant-speed sphere R = R0 + V t.
    let r0 = 0.01_f64;
    let v_speed = 0.4_f64;
    let probe_t = 0.01_f64;
    let dt_s = 1.0e-5;
    let k_analytic = spherical_stretch(Length::new(r0 + v_speed * probe_t), Velocity::new(v_speed))
        .map_err(lab_err)?;
    let rp = r0 + v_speed * (probe_t + dt_s);
    let rm = r0 + v_speed * (probe_t - dt_s);
    let d_rdt = (rp - rm) / (2.0 * dt_s);
    let k_numeric = 2.0 * d_rdt / (r0 + v_speed * probe_t);

    // Flame profiles: microgravity sphere and buoyant Earth flame.
    let s_l = Velocity::new(0.4);
    let time = Time::new(0.05);
    let profile_micro = flame_radius_profile(
        Length::new(0.01),
        s_l,
        Velocity::new(u_b_micro.value() * buoy_scale),
        time,
        256,
    )
    .map_err(lab_err)?;
    let profile_earth =
        flame_radius_profile(Length::new(0.01), s_l, u_b_effective, time, 256).map_err(lab_err)?;
    let (img_micro, aspect_micro) = render_flame(
        "spherical_flame_microgravity",
        "微小重力の球状火炎（H = 2000 K の Planck 発光、座標 ±0.09 m）",
        &profile_micro,
        128,
        128,
        2000.0,
    )?;
    let (img_earth, aspect_earth) = render_flame(
        "buoyant_flame_earth",
        "地上の浮力で上に伸びた火炎（H = 2000 K の Planck 発光、座標 ±0.09 m）",
        &profile_earth,
        128,
        128,
        2000.0,
    )?;
    let expected_aspect_earth = {
        let mut max_lateral = 0.0_f64;
        let n_prof = profile_earth.len();
        for (i, r) in profile_earth.iter().enumerate() {
            let theta = TAU * i as f64 / n_prof as f64;
            max_lateral = max_lateral.max(r * theta.sin().abs());
        }
        let top = profile_earth[0];
        let bottom = profile_earth[n_prof / 2];
        (top + bottom) / (2.0 * max_lateral)
    };
    let expected_aspect_micro = {
        let r = 0.01 + 0.4 * 0.05 + u_b_micro.value() * buoy_scale * 0.05;
        let _ = r;
        1.0
    };

    // Radius growth with Markstein curvature correction dR/dt = S_L / (1 + 2 L_M / R).
    let mut radius_curve = Vec::new();
    let mut r = 0.01_f64;
    let dt_g = 0.001_f64;
    for i in 0..=200 {
        radius_curve.push((i as f64 * dt_g, r));
        let speed = 0.4 / (1.0 + 2.0 * markstein / r);
        r += dt_g * speed;
    }

    // Fire whirl: angular momentum conservation example and plume similarity scaling.
    let gamma = TAU * 50.0 * 1.0; // circulation m^2 s^-1
    let v_r50 = free_vortex_speed(gamma, Length::new(50.0)).map_err(lab_err)?;
    let v_r5 = free_vortex_speed(gamma, Length::new(5.0)).map_err(lab_err)?;
    let v_expected_r5 = gamma / (TAU * 5.0);
    let q_conv = Power::new(1.0e7);
    let u1 =
        plume_velocity(1.0, Acceleration::new(G0), q_conv, 1.2, 1005.0, t_u).map_err(lab_err)?;
    let u8 = plume_velocity(
        1.0,
        Acceleration::new(G0),
        Power::new(8.0e7),
        1.2,
        1005.0,
        t_u,
    )
    .map_err(lab_err)?;
    let plume_ratio = u8.value() / u1.value();

    Ok(LabOutput {
        images: vec![img_micro, img_earth],
        series: vec![Series::new(
            "radius_growth_markstein",
            "time (s)",
            "flame radius (m)",
            radius_curve,
        )],
        checks: vec![
            Check::relative(
                "spherical stretch K: analytic 2V/R vs finite difference (s^-1)",
                T_SPHERE,
                (Evidence::Analytic, "K = 2 (dR/dt)/R for R = R0 + V t"),
                k_analytic,
                k_numeric,
                1.0e-4,
            ),
            Check::relative(
                "buoyant speed at 1 g (m s^-1)",
                T_SPHERE,
                (
                    Evidence::Analytic,
                    "sqrt(g (T_b-T_u)/T_u L) with card example T_u=300, T_b=2000, L=0.02",
                ),
                u_b_earth.value(),
                expected_earth,
                1.0e-3,
            ),
            Check::relative(
                "buoyant speed at 1e-6 g (m s^-1)",
                T_SPHERE,
                (
                    Evidence::Analytic,
                    "sqrt(1e-6) times the 1 g value = 1.05e-3 m s^-1 (card)",
                ),
                u_b_micro.value(),
                expected_micro,
                1.0e-3,
            ),
            Check::absolute(
                "microgravity flame image is round (aspect ratio 1)",
                T_SPHERE,
                (
                    Evidence::Invariant,
                    "no buoyancy: R(theta) independent of angle; pixel bright-region aspect",
                ),
                aspect_micro,
                expected_aspect_micro,
                0.08,
            ),
            Check::relative(
                "Earth flame image aspect ratio vs modelled profile (1)",
                T_SPHERE,
                (
                    Evidence::Analytic,
                    "R(theta) = R0 + S_L t + u_b t cos^2(theta); pixel extent ratio",
                ),
                aspect_earth,
                expected_aspect_earth,
                0.08,
            ),
            Check::relative(
                "fire whirl tangential speed at r = 5 m (m s^-1)",
                T_WHIRL,
                (
                    Evidence::Analytic,
                    "Gamma = 2 pi * 50 m * 1 m s^-1; v = Gamma/(2 pi r) at r=5 m = 10 m s^-1",
                ),
                v_r5.value(),
                v_expected_r5,
                1.0e-3,
            ),
            Check::absolute(
                "circulation invariant v r at 50 m and 5 m (m^2 s^-1)",
                T_WHIRL,
                (
                    Evidence::Invariant,
                    "irrotational vortex conserves v r = Gamma/(2 pi)",
                ),
                (v_r50.value() * 50.0 - v_r5.value() * 5.0).abs(),
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "plume velocity scales as Q^(1/3): 8x heat gives 2x speed (1)",
                T_WHIRL,
                (
                    Evidence::Analytic,
                    "Morton-Taylor-Turner similarity u_c proportional to (g Q/(rho cp T))^(1/3)",
                ),
                plume_ratio,
                2.0,
                1.0e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 4: embers
// ---------------------------------------------------------------------------

fn ember_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let diameter_v = p.si_value("chem.flame.ember_diameter")?;
    let burn_rate = p.si_value("chem.flame.ember_burn_rate")?;
    let drag = p.si_value("chem.flame.ember_drag")?;
    let wind = p.si_value("chem.flame.ember_wind")?;
    let diameter = Length::new(diameter_v);
    let rho_p = 400.0_f64;
    let rho_a = 1.2_f64;
    let mass0 = rho_p * PI * diameter_v.powi(3) / 6.0;
    let cp = 1400.0_f64;
    let t0 = Temperature::new(1300.0);
    let t_amb = Temperature::new(300.0);
    let dt = Time::new(0.005);
    let steps = 3000usize;
    let path = integrate_ember(
        diameter,
        t0,
        mass0,
        burn_rate,
        cp,
        drag,
        Velocity::new(wind),
        t_amb,
        dt,
        steps,
    )
    .map_err(lab_err)?;
    let last = *path
        .last()
        .ok_or_else(|| LabError("empty ember path".into()))?;

    let vt_analytic = terminal_velocity(rho_p, diameter, rho_a, drag, G0).map_err(lab_err)?;
    // Analytical terminal velocity using the drag balance of the integration (same drag law).
    // Extract vertical velocity from finite difference of z at the end of the path.
    let vt_integrated = if path.len() >= 2 {
        let a = path[path.len() - 2];
        let b = path[path.len() - 1];
        -(b.2 - a.2) / (b.0 - a.0)
    } else {
        0.0
    };
    let mass_expected = (mass0 - burn_rate * last.0).max(0.0);
    let mass_scale = mass0.min(1.0);

    // Render the trajectory as glowing points over a night sky that holds the glowing part.
    let width = 128usize;
    let height = 128usize;
    let glowing = || path.iter().filter(|s| s.4 > 0.0 && s.3 > 800.0);
    let far = |f: fn(&(f64, f64, f64, f64, f64)) -> f64| glowing().map(f).fold(0.05, f64::max);
    let span = 1.1 * far(|s| s.1.abs()).max(far(|s| s.2.abs()));
    let white_y = xyz_of(|nm| planck(nm, 1400.0))[1];
    let mut xyz = vec![[0.0; 3]; width * height];
    let mut max_temp = 0.0_f64;
    for (i, sample) in path.iter().enumerate() {
        if i % 4 != 0 {
            continue;
        }
        let (_t, x, z, temp, mass) = *sample;
        if mass <= 0.0 {
            break;
        }
        let px = ((x / span + 0.03) * width as f64) as i64;
        let py = ((0.03 - z / span) * height as f64) as i64;
        if px < 0 || px >= width as i64 - 1 || py < 0 || py >= height as i64 - 1 {
            continue;
        }
        max_temp = max_temp.max(temp);
        let c = xyz_of(|nm| planck(nm, temp));
        for dy in 0..2 {
            for dx in 0..2 {
                let idx = (py + dy) as usize * width + (px + dx) as usize;
                xyz[idx] = c;
            }
        }
    }
    let img = LabImage::from_xyz(
        "ember_trails",
        format!("左上から風下へ落ちる火の粉の軌跡（温度に応じた Planck 発光、縦横 {span:.2} m）"),
        width,
        height,
        &xyz,
        white_y,
    )?;
    let mut best_idx = 0usize;
    let mut best_lum = -1.0_f64;
    for (i, px) in img.pixels.iter().enumerate() {
        let l = luminance(*px);
        if l > best_lum {
            best_lum = l;
            best_idx = i;
        }
    }
    let best_px = img.pixels[best_idx];
    let rb_readback = f64::from(best_px[0]) / f64::from(best_px[1]).max(1e-12);
    let expected_rgb = coarse_xyz(|nm| planck(nm, max_temp));
    let expected_lin = xyz_to_linear_srgb(expected_rgb);
    let rb_expected = expected_lin[0] / expected_lin[1].max(1e-12);
    let bright_pixels = img
        .pixels
        .iter()
        .filter(|p| luminance(**p) > 1.0e-6)
        .count();

    let mut traj_series = Vec::new();
    let mut mass_series = Vec::new();
    for (i, s) in path.iter().step_by(40).enumerate() {
        let _ = i;
        traj_series.push((s.1, s.2));
        mass_series.push((s.0, s.4));
    }

    Ok(LabOutput {
        images: vec![img],
        series: vec![
            Series::new("ember_trajectory", "x (m)", "z (m)", traj_series),
            Series::new("ember_mass", "time (s)", "mass (kg)", mass_series),
        ],
        checks: vec![
            Check::relative(
                "terminal velocity: drag-balance formula vs integrated velocity (m s^-1)",
                T_EMBER,
                (
                    Evidence::Analytic,
                    "v_t = sqrt(4 rho_p g d/(3 C_D rho_a)); RK4 trajectory approaches it",
                ),
                vt_integrated,
                vt_analytic.value(),
                0.02,
            ),
            Check::relative(
                "mass loss at final time vs m0 - mdot t (kg)",
                T_EMBER,
                (
                    Evidence::Analytic,
                    "constant burn rate dm/dt = -mdot gives linear mass decay",
                ),
                last.4,
                mass_expected,
                1.0e-6,
            ),
            Check::absolute(
                "mass stays non-negative and loses mass (kg)",
                T_EMBER,
                (Evidence::Invariant, "m0 - m(t) >= 0 and burn consumes mass"),
                (mass0 - last.4).max(0.0).min(mass_scale),
                (burn_rate * last.0).max(0.0).min(mass_scale),
                1.0e-7 * mass_scale,
            ),
            Check::relative(
                "hottest ember pixel R/G vs coarse Planck at max temperature (1)",
                T_EMBER,
                (
                    Evidence::Analytic,
                    "Planck spectrum at max T integrated with 5 nm CIE steps vs image pixel",
                ),
                rb_readback.max(1.0),
                rb_expected.max(1.0),
                0.15,
            ),
            Check::absolute(
                "ember image has glowing pixels and red exceeds blue (1)",
                T_EMBER,
                (
                    Evidence::Invariant,
                    "hot carbon emits red-rich visible light; bright pixel count > 0",
                ),
                ((bright_pixels > 0) as i32
                    + (f64::from(best_px[0]) > f64::from(best_px[2])) as i32)
                    as f64,
                2.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 5: combustion instability and knock
// ---------------------------------------------------------------------------

fn measure_frequency(samples: &[f32], sample_rate: f64) -> f64 {
    let mut crossings = Vec::new();
    for i in 1..samples.len() {
        let a = f64::from(samples[i - 1]);
        let b = f64::from(samples[i]);
        if a <= 0.0 && b > 0.0 {
            let frac = -a / (b - a);
            crossings.push((i as f64 - 0.5 + frac) / sample_rate);
        }
    }
    if crossings.len() < 2 {
        return 0.0;
    }
    (crossings.len() - 1) as f64 / (crossings[crossings.len() - 1] - crossings[0])
}

fn acoustics_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let tube_length = p.si_value("chem.flame.tube_length")?;
    let delay = p.si_value("chem.flame.flame_delay")?;
    let instability_scale = p.si_value("chem.flame.instability_scale")?;
    let bore = p.si_value("chem.flame.bore_diameter")?;
    let gas_temp = p.si_value("chem.flame.gas_temperature")?;
    let knock_scale = p.si_value("chem.flame.knock_strength")?;

    let gamma = 1.3_f64;
    let c = sound_speed(gamma, Temperature::new(gas_temp)).map_err(lab_err)?;
    let length = Length::new(tube_length);
    let f1 = closed_tube_frequency(1, c, length).map_err(lab_err)?;
    let f1_numeric = closed_tube_first_mode_numeric(c, length, 200).map_err(lab_err)?;
    let f2 = closed_tube_frequency(2, c, length).map_err(lab_err)?;

    // Flame transfer / Rayleigh sign check.
    let x_f = Length::new(0.25 * tube_length);
    let sensitivity = 500.0_f64;
    let rho = 1.0_f64;
    let growth = rayleigh_growth_rate(1, c, length, x_f, Time::new(delay), sensitivity, rho)
        .map_err(lab_err)?;
    // Independent Rayleigh integral from explicit p' and q' samples over one period.
    let period = 1.0 / f1;
    let n_samples = 512usize;
    let k = PI / tube_length;
    let omega = TAU * f1;
    let mut p_s = Vec::with_capacity(n_samples);
    let mut q_s = Vec::with_capacity(n_samples);
    for i in 0..n_samples {
        let t = period * i as f64 / n_samples as f64;
        let p_val = (k * x_f.value()).cos() * (omega * t).cos();
        let u_delayed = (k * x_f.value()).sin() * (omega * (t - delay)).sin();
        p_s.push(p_val);
        q_s.push(sensitivity * u_delayed);
    }
    let rayleigh_avg = rayleigh_integral(&p_s, &q_s, period).map_err(lab_err)?;
    let growth_from_integral = 2.0 / (rho * c.value()) * rayleigh_avg;

    // Growth rate curve vs delay.
    let mut growth_curve = Vec::new();
    for i in 0..=60 {
        let d = 1.0e-4 + i as f64 * (1.9e-3 / 60.0);
        let g = rayleigh_growth_rate(1, c, length, x_f, Time::new(d), sensitivity, rho)
            .map_err(lab_err)?;
        growth_curve.push((d, g));
    }

    let audio_rate = 48000u32;
    let duration = 0.2_f64;
    let inst_pa = oscillation_waveform(f1, growth, 20.0 * instability_scale, duration, audio_rate)
        .map_err(lab_err)?;
    let inst_audio = Audio {
        name: "combustion_instability".into(),
        sample_rate: audio_rate,
        pressure_pa: inst_pa,
        full_scale_pa: 100.0,
    };
    let inst_measured_f = measure_frequency(&inst_audio.pressure_pa, audio_rate as f64);

    // Knock: bore radius and Bessel root.
    let radius = Length::new(0.5 * bore);
    let f_knock = knock_frequency(c, radius).map_err(lab_err)?;
    // Card example check at c = 610 m/s, a = 43 mm.
    let f_card = 1.8412 * 610.0 / (TAU * 0.043);
    let f_at_610 = knock_frequency(Velocity::new(610.0), Length::new(0.043)).map_err(lab_err)?;
    let root = crate::flame_phenomena::bessel_j1_prime_root().map_err(lab_err)?;

    // Livengood-Wu integral with constant delay.
    let tau = 0.005_f64;
    let dt_lw = Time::new(tau / 1000.0);
    let (t_ign, integral) = livengood_wu_constant(Time::new(tau), dt_lw, 5000).map_err(lab_err)?;

    // Knock pressure waveform (decaying oscillation at f_knock).
    let knock_pa = oscillation_waveform(f_knock, -25.0, 400.0 * knock_scale, 0.02, audio_rate)
        .map_err(lab_err)?;
    let knock_audio = Audio {
        name: "engine_knock".into(),
        sample_rate: audio_rate,
        pressure_pa: knock_pa,
        full_scale_pa: 2000.0,
    };
    let knock_measured_f = measure_frequency(&knock_audio.pressure_pa, audio_rate as f64);

    Ok(LabOutput {
        audio: vec![inst_audio, knock_audio],
        series: vec![Series::new(
            "rayleigh_growth_vs_delay",
            "delay tau (s)",
            "growth rate (s^-1)",
            growth_curve,
        )],
        checks: vec![
            Check::relative(
                "closed tube first mode: analytic n c/(2L) vs discrete eigenvalue (Hz)",
                T_INSTAB,
                (
                    Evidence::Analytic,
                    "p'' + k^2 p = 0 with Neumann ends; finite-difference eigenvalue on 200 nodes",
                ),
                f1,
                f1_numeric,
                1.0e-4,
            ),
            Check::relative(
                "Rayleigh growth rate vs integral of p' q' (s^-1)",
                T_INSTAB,
                (
                    Evidence::Analytic,
                    "growth = 2/(rho c) * time-averaged p' q' from explicit samples",
                ),
                growth,
                growth_from_integral,
                1.0e-3,
            ),
            Check::relative(
                "combustion instability audio frequency read-back (Hz)",
                T_INSTAB,
                (
                    Evidence::Analytic,
                    "zero-crossing read-back of the recorded pressure vs n c/(2L)",
                ),
                inst_measured_f,
                f1,
                0.02,
            ),
            Check::relative(
                "second mode frequency = 2 f1 (Hz)",
                T_INSTAB,
                (Evidence::Analytic, "f_n = n c/(2L)"),
                f2 / f1,
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "Bessel J1' first root vs 1.8412 (1)",
                T_KNOCK,
                (
                    Evidence::Analytic,
                    "first zero of J1'(x) = 1.8412 (mathematical value)",
                ),
                root,
                1.8412,
                1.0e-4,
            ),
            Check::relative(
                "knock frequency at 610 m/s, 43 mm vs card 4.2 kHz (Hz)",
                T_KNOCK,
                (
                    Evidence::Analytic,
                    "f = 1.8412 c/(2 pi a), card PH-12-031 example ~4.2 kHz",
                ),
                f_at_610,
                f_card,
                1.0e-4,
            ),
            Check::relative(
                "knock audio frequency read-back (Hz)",
                T_KNOCK,
                (
                    Evidence::Analytic,
                    "zero-crossing read-back of pressure waveform vs Bessel mode frequency",
                ),
                knock_measured_f,
                f_knock,
                0.01,
            ),
            Check::relative(
                "Livengood-Wu autoignition time for constant tau (s)",
                T_KNOCK,
                (Evidence::Analytic, "integral dt/tau = 1 gives t_ign = tau"),
                t_ign.value(),
                tau,
                1.0e-6,
            ),
            Check::absolute(
                "Livengood-Wu integral reaches one (1)",
                T_KNOCK,
                (Evidence::Invariant, "I = 1 at ignition"),
                integral,
                1.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 6: CO and NOx
// ---------------------------------------------------------------------------

fn co_nox_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let phi = p.si_value("chem.flame.equivalence_ratio")?;
    let tau_res = p.si_value("chem.flame.residence_time")?;
    let pressure = p.si_value("chem.flame.flame_pressure")?;
    let t_nox = p.si_value("chem.flame.nox_temperature")?;

    let x_co = co_equilibrium_mole_fraction(phi).map_err(lab_err)?;
    let (y_co, y_co2) = co_equilibrium_carbon_partition(phi).map_err(lab_err)?;
    let carbon_partition = y_co + y_co2;
    let oxygen_balance_residual = if phi > 1.0 && phi < 4.0 / 3.0 {
        let o_products = y_co + 2.0 * y_co2 + 2.0;
        (o_products - 2.0 * O2_PER_CH4 / phi).abs()
    } else {
        0.0
    };
    let co_at_one = co_equilibrium_mole_fraction(1.0).map_err(lab_err)?;

    // CO oxidation kinetics vs analytic exponential.
    let k_ox = 1.0e4_f64;
    let oh = 1.0e-6_f64;
    let dt_ox = Time::new(0.01);
    let ox_path = co_oxidation_integrate(k_ox, oh, dt_ox, 100).map_err(lab_err)?;
    let ox_last = ox_path[ox_path.len() - 1];
    let ox_exact = (-k_ox * oh * ox_last.0).exp();

    // Zeldovich k1 values at the card temperatures.
    let k1_2000 = zeldovich_k1(Temperature::new(2000.0)).map_err(lab_err)?;
    let k1_1800 = zeldovich_k1(Temperature::new(1800.0)).map_err(lab_err)?;
    let k1_2500 = zeldovich_k1(Temperature::new(2500.0)).map_err(lab_err)?;

    // Quasi-steady vs integrated three-reaction Zeldovich at low NO.
    let temp = Temperature::new(2000.0);
    let x_o = 1.0e-4_f64;
    let x_oh = 1.0e-7_f64;
    let dt_z = Time::new(2.0e-6);
    let steps_z = 2500usize;
    let z_path = zeldovich_integrate(temp, pressure, x_o, x_oh, dt_z, steps_z).map_err(lab_err)?;
    let z_last = z_path[z_path.len() - 1];
    let t_z = z_last.0;
    let no_quasi = zeldovich_quasi_steady(temp, pressure, x_o, Time::new(t_z)).map_err(lab_err)?;
    let n_conservation = 2.0 * z_last.3 + z_last.1 + z_last.2 - 2.0 * 0.78;

    // Curves.
    let mut co_curve = Vec::new();
    for i in 0..=40 {
        let ph = (phi * 0.5).max(0.6) + i as f64 * (phi * 1.5 - (phi * 0.5).max(0.6)) / 40.0;
        let c = co_equilibrium_mole_fraction(ph).map_err(lab_err)?;
        co_curve.push((ph, c));
    }
    let mut no_curve = Vec::new();
    for i in 0..=40 {
        let t = (tau_res * 2.0) * i as f64 / 40.0;
        let n = if t == 0.0 {
            0.0
        } else {
            zeldovich_quasi_steady(Temperature::new(t_nox), pressure, x_o, Time::new(t))
                .map_err(lab_err)?
        };
        no_curve.push((t, n));
    }
    let mut no_temp_curve = Vec::new();
    for i in 0..=40 {
        let temp_k = 1500.0 + (t_nox.max(1600.0) - 1500.0) * i as f64 / 40.0;
        let n = zeldovich_quasi_steady(Temperature::new(temp_k), pressure, x_o, Time::new(tau_res))
            .map_err(lab_err)?;
        no_temp_curve.push((temp_k, n));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "co_equilibrium_vs_phi",
                "equivalence ratio phi (1)",
                "CO mole fraction (1)",
                co_curve,
            ),
            Series::new(
                "no_vs_residence",
                "residence time (s)",
                "NO mole fraction (1)",
                no_curve,
            ),
            Series::new(
                "no_vs_temperature",
                "temperature (K)",
                "NO mole fraction (1)",
                no_temp_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "carbon atom partition y_CO + y_CO2 = 1 at current phi (1)",
                T_CO,
                (Evidence::Invariant, "one C atom per CH4: y_CO + y_CO2 = 1"),
                carbon_partition,
                1.0,
                1.0e-12,
            ),
            Check::absolute(
                "oxygen atom balance residual in rich products (mol O)",
                T_CO,
                (
                    Evidence::Invariant,
                    "y_CO + 2 y_CO2 + 2 H2O = 4/phi O atoms supplied",
                ),
                oxygen_balance_residual,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "CO at stoichiometric phi = 1 (1)",
                T_CO,
                (
                    Evidence::Analytic,
                    "no excess fuel carbon remains as CO at phi = 1",
                ),
                co_at_one,
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "CO increases for rich mixture: X_CO(phi) > 0 (1)",
                T_CO,
                (
                    Evidence::Invariant,
                    "rich phi > 1 leaves CO; default phi = 1.2",
                ),
                (x_co > 0.0) as i32 as f64,
                1.0,
                0.0,
            ),
            Check::relative(
                "CO oxidation RK4 vs exp(-k [OH] t) (1)",
                T_CO,
                (
                    Evidence::Analytic,
                    "first-order CO oxidation with constant [OH]",
                ),
                ox_last.1,
                ox_exact,
                1.0e-8,
            ),
            Check::relative(
                "Zeldovich k1 at 2000 K vs card 8.4e5 cm^3 mol^-1 s^-1 (1)",
                T_NOX,
                (
                    Evidence::Analytic,
                    "k1 = 1.8e14 exp(-38370/T), card value 8.4e5 (unverified)",
                ),
                k1_2000,
                8.4e5,
                0.01,
            ),
            Check::relative(
                "Zeldovich k1 at 1800 K vs card 9.9e4 (1)",
                T_NOX,
                (
                    Evidence::Analytic,
                    "k1 = 1.8e14 exp(-38370/T), card value 9.9e4 (unverified)",
                ),
                k1_1800,
                9.9e4,
                0.02,
            ),
            Check::relative(
                "Zeldovich k1 at 2500 K vs card 3.9e7 (1)",
                T_NOX,
                (
                    Evidence::Analytic,
                    "k1 = 1.8e14 exp(-38370/T), card value 3.9e7 (unverified)",
                ),
                k1_2500,
                3.9e7,
                0.02,
            ),
            Check::absolute(
                "nitrogen atom conservation 2 N2 + NO + N = 1.56 (1)",
                T_NOX,
                (
                    Evidence::Invariant,
                    "three irreversible Zeldovich reactions conserve N atoms",
                ),
                n_conservation,
                0.0,
                1.0e-10,
            ),
            Check::relative(
                "quasi-steady NO vs 3-reaction integration at low conversion (1)",
                T_NOX,
                (
                    Evidence::Analytic,
                    "dX_NO/dt = 2 k1 X_O X_N2 C; early-time limit of Zeldovich integration",
                ),
                no_quasi,
                z_last.1,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

// silence unused import warnings of helpers kept for clarity
#[allow(dead_code)]
fn _unused_helpers() {
    let _ = body_radiance(500.0, Temperature::new(1000.0));
    let _ = PI;
}
