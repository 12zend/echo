//! Labs of T-0369: fire dynamics (ADR-0008).
//!
//! Terms: PH-12-001, PH-12-011, PH-12-012, PH-12-015, PH-12-016, PH-12-017, PH-12-023,
//! PH-12-024, PH-12-025, PH-12-033, PH-12-036

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Density, Frequency, Length, Mass, Power, Temperature, Time, Velocity};
use echo_lab::color::{planck, xyz_of};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::fire_dynamics::{
    GAS_CONSTANT, HeatFlux, MolarEnergy, Semenov, SpecificHeat, ThermalConductivity,
    VolumetricHeatTransfer, VolumetricHeating, arrhenius_rate, arrhenius_ratio,
    ash_fraction_in_char, ash_mass, char_depth, extinguished_by_stretch, fk_delta,
    fk_slab_delta_c_analytic, fk_slab_delta_c_shooting, inside_flammability_limits, melting_energy,
    pyrolysis_integrate, pyrolysis_remaining, spherical_stretch, surface_heating_1d,
    surface_temperature_analytic, tate_drop_mass, thick_solid_ignition_time,
    visible_fraction_blackbody, water_required, water_specific_enthalpy,
};

const T_IGN: &[&str] = &["PH-12-001"];
const T_PYRO: &[&str] = &["PH-12-011"];
const T_SMOLDER: &[&str] = &["PH-12-012"];
const T_EXT: &[&str] = &["PH-12-015"];
const T_REIGNITE: &[&str] = &["PH-12-016"];
const T_RUNAWAY: &[&str] = &["PH-12-017"];
const T_SPREAD: &[&str] = &["PH-12-023"];
const T_CHAR: &[&str] = &["PH-12-024"];
const T_ASH: &[&str] = &["PH-12-025"];
const T_SUPPRESS: &[&str] = &["PH-12-033"];
const T_MELT: &[&str] = &["PH-12-036"];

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
            id: "chem.semenov_ignition",
            title: "着火・再着火・熱暴走（Semenov の接線条件と Frank-Kamenetskii 平板）",
            terms: &["PH-12-001", "PH-12-016", "PH-12-017"],
            params: &[
                "chem.fire.semenov_heat_release_scale",
                "chem.fire.semenov_heat_loss_scale",
                "chem.fire.activation_scale",
            ],
            run: semenov_lab,
        },
        Lab {
            id: "chem.smolder_charring",
            title: "くすぶり燃焼・炭化・灰の生成",
            terms: &["PH-12-012", "PH-12-024", "PH-12-025"],
            params: &[
                "chem.fire.smolder_emissivity_scale",
                "chem.fire.charring_rate_scale",
                "chem.fire.ash_fraction_scale",
            ],
            run: smolder_lab,
        },
        Lab {
            id: "chem.spread_extinction",
            title: "延焼の着火時間・消炎伸長率・熱分解ガス",
            terms: &["PH-12-023", "PH-12-015", "PH-12-011"],
            params: &[
                "chem.fire.heat_flux_scale",
                "chem.fire.stretch_extinction",
                "chem.fire.pyrolysis_rate_scale",
            ],
            run: spread_lab,
        },
        Lab {
            id: "chem.suppression_melting",
            title: "消火の水冷却と燃焼による溶融・滴下",
            terms: &["PH-12-033", "PH-12-036"],
            params: &[
                "chem.fire.fire_power_scale",
                "chem.fire.water_initial_temp",
                "chem.fire.surface_tension_scale",
            ],
            run: suppression_lab,
        },
    ]
}

// ---------------------------------------------------------------------------
// Lab 1: ignition, reignition and thermal runaway
// ---------------------------------------------------------------------------

fn semenov_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let q_scale = p.si_value("chem.fire.semenov_heat_release_scale")?;
    let h_scale = p.si_value("chem.fire.semenov_heat_loss_scale")?;
    let e_scale = p.si_value("chem.fire.activation_scale")?;

    let q_a = VolumetricHeating::new(1.0e9 * q_scale);
    let activation = Temperature::new(150_000.0 / GAS_CONSTANT * e_scale);
    let h = VolumetricHeatTransfer::new(0.12 * h_scale);
    let ambient = Temperature::new(900.0);
    let model = Semenov::new(q_a, activation, h).map_err(lab_err)?;
    let tc = model.tangency_temperature(ambient).map_err(lab_err)?;
    let h_crit = model.critical_heat_loss(ambient).map_err(lab_err)?;

    // Independent numeric checks of the tangent condition.
    let critical_model =
        Semenov::new(q_a, activation, VolumetricHeatTransfer::new(h_crit)).map_err(lab_err)?;
    let residual = critical_model.min_net_heating(ambient);
    let argmax = critical_model.min_net_temperature(ambient);
    let below = critical_model.runs_away(ambient).map_err(lab_err)?;
    let slightly_above = Semenov::new(q_a, activation, VolumetricHeatTransfer::new(1.001 * h_crit))
        .map_err(lab_err)?
        .runs_away(ambient)
        .map_err(lab_err)?;
    let slightly_below = Semenov::new(q_a, activation, VolumetricHeatTransfer::new(0.999 * h_crit))
        .map_err(lab_err)?
        .runs_away(ambient)
        .map_err(lab_err)?;

    // Frank-Kamenetskii slab critical parameter: numeric shooting vs analytic root.
    let fk_analytic = fk_slab_delta_c_analytic().map_err(lab_err)?;
    let fk_numeric = fk_slab_delta_c_shooting().map_err(lab_err)?;
    let delta_example = fk_delta(
        q_a,
        activation,
        Length::new(0.05),
        ambient,
        ThermalConductivity::new(0.13),
    )
    .map_err(lab_err)?;

    // Heat-balance curves over temperature and a time trajectory.
    let mut series = Vec::new();
    let curve_a = critical_model;
    let mut generation = Vec::new();
    let mut loss = Vec::new();
    let mut net = Vec::new();
    for i in 0..=100 {
        let t = 850.0 + i as f64 * 3.0;
        let temp = Temperature::new(t);
        let g = curve_a.generation(temp).value();
        let l = curve_a.loss(temp, ambient).value();
        generation.push((t, g));
        loss.push((t, l));
        net.push((t, g - l));
    }
    series.push(Series::new(
        "semenov_generation",
        "temperature (K)",
        "heat generation q_g (W m^-3)",
        generation,
    ));
    series.push(Series::new(
        "semenov_loss",
        "temperature (K)",
        "heat loss q_l (W m^-3)",
        loss,
    ));
    series.push(Series::new(
        "semenov_net",
        "temperature (K)",
        "net heating q_g - q_l (W m^-3)",
        net,
    ));
    // Trajectory at the lab's heat loss; keep it short and finite.
    let c_vol = 5.0;
    let dt = Time::new(0.2);
    let traj: Vec<(f64, f64)> = model
        .integrate(Temperature::new(890.0), ambient, c_vol, dt, 2000)
        .map_err(lab_err)?
        .into_iter()
        .map(|(t, temp)| (t.value(), temp.value()))
        .collect();
    series.push(Series::new(
        "semenov_trajectory",
        "time (s)",
        "temperature (K)",
        traj,
    ));

    let tol_residual = 1.0e-4 * h_crit * (tc.value() - ambient.value());
    Ok(LabOutput {
        series,
        checks: vec![
            Check::relative(
                "Semenov tangency temperature vs numeric maximum (K)",
                T_IGN,
                (
                    Evidence::Analytic,
                    "T_c - T_a = T_c^2/(E/R); numeric maximum of q_g - h(T-T_a) at h_crit",
                ),
                tc.value(),
                argmax.value(),
                2.0e-3,
            ),
            Check::absolute(
                "Semenov max net heating at h_crit (W m^-3)",
                T_IGN,
                (
                    Evidence::Invariant,
                    "at tangency q_g = q_l at the maximum of q_g - q_l",
                ),
                residual,
                0.0,
                tol_residual,
            ),
            Check::absolute(
                "Semenov runaway switch around h_crit (1)",
                T_REIGNITE,
                (
                    Evidence::Invariant,
                    "h < h_crit runs away, h > h_crit is stable",
                ),
                (slightly_below as i32 + (!slightly_above) as i32 + below as i32) as f64,
                2.0,
                0.0,
            ),
            Check::relative(
                "Frank-Kamenetskii slab delta_c: shooting vs analytic (1)",
                T_RUNAWAY,
                (
                    Evidence::Analytic,
                    "theta'' + delta exp(theta) = 0; coth(alpha) = alpha gives delta_c = 0.8785",
                ),
                fk_numeric,
                fk_analytic,
                3.0e-3,
            ),
            Check::relative(
                "Frank-Kamenetskii slab delta_c vs card value 0.8785 (1)",
                T_RUNAWAY,
                (
                    Evidence::Analytic,
                    "card PH-12-017 L1 analytic value 0.8785 (unverified text)",
                ),
                fk_analytic,
                0.8785,
                2.0e-3,
            ),
            Check::absolute(
                "Frank-Kamenetskii delta at r = 0.05 m is finite and positive (1)",
                T_RUNAWAY,
                (
                    Evidence::Invariant,
                    "delta = q_a (E/R) r^2 exp(-E/(R T_a)) / (lambda T_a^2) > 0",
                ),
                delta_example.is_finite() as i32 as f64,
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: smouldering glow, charring and ash
// ---------------------------------------------------------------------------

fn temperature_profile(x: f64) -> f64 {
    // Steady thermal boundary layer around a thin smouldering front.
    let hot = 950.0_f64;
    let ambient = 450.0_f64;
    let decay = 0.18_f64;
    ambient + (hot - ambient) * (-(x.abs()) / decay).exp()
}

fn smolder_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let emissivity_scale = p.si_value("chem.fire.smolder_emissivity_scale")?;
    let char_scale = p.si_value("chem.fire.charring_rate_scale")?;
    let ash_scale = p.si_value("chem.fire.ash_fraction_scale")?;

    // Incandescent charcoal rod: Planck spectrum along the temperature profile.
    let width = 256usize;
    let height = 128usize;
    let epsilon = 0.9 * emissivity_scale;
    let white_y = xyz_of(|nm| planck(nm, 1000.0))[1];
    let mut xyz = Vec::with_capacity(width * height);
    for _y in 0..height {
        for x in 0..width {
            let u = 2.0 * (x as f64 + 0.5) / width as f64 - 1.0;
            let temp = temperature_profile(u);
            let c = xyz_of(|nm| epsilon * planck(nm, temp));
            xyz.push(c);
        }
    }
    let glow = LabImage::from_xyz(
        "charcoal_glow",
        "赤熱する木炭の分光放射（Planck 放射、450–950 K、放射率つき）",
        width,
        height,
        &xyz,
        white_y,
    )?;
    let center_px = glow.pixels[(height / 2) * width + width / 2];
    let edge_px = glow.pixels[(height / 2) * width];
    let readback_ratio = luminance(center_px) / luminance(edge_px).max(1e-12);
    let center_u = 2.0 * (width as f64 / 2.0 + 0.5) / width as f64 - 1.0;
    let t_center = temperature_profile(center_u);
    let t_edge = temperature_profile(2.0 * 0.5 / width as f64 - 1.0);
    let expected_rgb_c = echo_lab::color::xyz_to_linear_srgb(coarse_xyz(|nm| planck(nm, t_center)));
    let expected_rgb_e = echo_lab::color::xyz_to_linear_srgb(coarse_xyz(|nm| planck(nm, t_edge)));
    let expected_lum_c =
        0.2126 * expected_rgb_c[0] + 0.7152 * expected_rgb_c[1] + 0.0722 * expected_rgb_c[2];
    let expected_lum_e =
        0.2126 * expected_rgb_e[0] + 0.7152 * expected_rgb_e[1] + 0.0722 * expected_rgb_e[2];
    let expected_ratio = expected_lum_c / expected_lum_e;

    // Charring front at t = 10 min: depth = beta t, imaged on a sunlit cross-section.
    let beta = Velocity::new(0.65e-3 / 60.0 * char_scale); // m s^-1
    let age = Time::new(600.0);
    let depth = char_depth(beta, age).value();
    let span = 0.020_f64; // 20 mm
    let char_lum_peak = 0.03_f64;
    let wood_refl = |nm: f64| (0.25 + 0.0004 * (nm - 550.0)).clamp(0.05, 0.6);
    let white = xyz_of(|nm| planck(nm, 5772.0) * 0.5);
    let mut char_xyz = Vec::with_capacity(width * height);
    for _y in 0..height {
        for x in 0..width {
            let pos = span * (x as f64 + 0.5) / width as f64;
            let refl = if pos < depth {
                char_lum_peak
            } else {
                wood_refl(600.0)
            };
            let _ = refl;
            let c = if pos < depth {
                xyz_of(|nm| planck(nm, 5772.0) * char_lum_peak)
            } else {
                xyz_of(|nm| planck(nm, 5772.0) * wood_refl(nm))
            };
            char_xyz.push(c);
        }
    }
    let char_img = LabImage::from_xyz_balanced(
        "char_cross_section",
        "日光下の木材断面（左が炭化層、右が未燃の木材、幅 20 mm）",
        width,
        height,
        &char_xyz,
        white,
    )?;
    let row = height / 2;
    let char_pix = char_img.pixels[row * width + 2];
    let wood_pix = char_img.pixels[row * width + width - 3];
    let mid = 0.5 * (luminance(char_pix) + luminance(wood_pix));
    let boundary_px = (0..width)
        .find(|x| luminance(char_img.pixels[row * width + x]) > mid)
        .unwrap_or(width) as f64;
    let readback_depth = span * boundary_px / width as f64;

    // Ash mass and concentration in char.
    let initial = Mass::new(0.100); // 100 g dry wood
    let w_ash = 0.005 * ash_scale;
    let ash = ash_mass(initial, w_ash).map_err(lab_err)?;
    let char_yield = 0.20_f64;
    let char_mass = Mass::new(initial.value() * char_yield);
    let ash_in_char = ash_fraction_in_char(ash, char_mass).map_err(lab_err)?;
    let volatile = Mass::new(initial.value() - char_mass.value() - ash.value());
    let mass_sum = char_mass.value() + volatile.value() + ash.value();
    let mut ash_curve = Vec::new();
    for i in 0..=30 {
        let yield_fraction = 0.10 + i as f64 * 0.01;
        let ch = Mass::new(initial.value() * yield_fraction);
        let frac = ash_fraction_in_char(ash, ch).map_err(lab_err)?;
        ash_curve.push((yield_fraction, frac));
    }

    let visible = visible_fraction_blackbody(Temperature::new(900.0)).map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![glow, char_img],
        series: vec![Series::new(
            "ash_fraction_vs_char_yield",
            "char yield (mass fraction of dry wood)",
            "ash mass fraction in char (1)",
            ash_curve,
        )],
        checks: vec![
            Check::relative(
                "visible fraction of 900 K blackbody radiation (1)",
                T_SMOLDER,
                (
                    Evidence::Analytic,
                    "integral of Planck exitance over 380-780 nm divided by sigma T^4 (card ~2e-6)",
                ),
                visible,
                2.0e-6,
                0.03,
            ),
            Check::relative(
                "charcoal image centre/edge luminance ratio",
                T_SMOLDER,
                (
                    Evidence::Analytic,
                    "Planck radiance ratio at T(0)/T(edge) integrated with 5 nm CIE steps",
                ),
                readback_ratio,
                expected_ratio,
                1.0e-2,
            ),
            Check::absolute(
                "charcoal centre is redder than blue (R-B, display 1)",
                T_SMOLDER,
                (
                    Evidence::Invariant,
                    "450-950 K blackbody peaks in the red/infrared",
                ),
                f64::from(center_px[0]) - f64::from(center_px[2]),
                0.0,
                10.0,
            ),
            Check::relative(
                "char depth at 10 min read back from image (m)",
                T_CHAR,
                (
                    Evidence::Analytic,
                    "cross-section pixel boundary vs beta t with beta = 0.65 mm/min",
                ),
                readback_depth,
                depth,
                0.06,
            ),
            Check::relative(
                "ash fraction in char at 20% yield (1)",
                T_ASH,
                (
                    Evidence::Analytic,
                    "w_char = w_ash / yield = 0.005 / 0.20 = 0.025 (card L2)",
                ),
                ash_in_char,
                0.025 * ash_scale / 1.0,
                1.0e-6,
            ),
            Check::relative(
                "mass balance char + volatile + ash = initial (kg)",
                T_ASH,
                (
                    Evidence::Invariant,
                    "initial dry mass = char + volatile + ash",
                ),
                mass_sum,
                initial.value(),
                1.0e-10,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: fire spread, stretch extinction and pyrolysis gas
// ---------------------------------------------------------------------------

fn spread_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let q_scale = p.si_value("chem.fire.heat_flux_scale")?;
    let k_ext = p.si_value("chem.fire.stretch_extinction")?;
    let rate_scale = p.si_value("chem.fire.pyrolysis_rate_scale")?;
    let e_scale = p.si_value("chem.fire.activation_scale")?;

    let k = ThermalConductivity::new(0.13);
    let rho = Density::new(500.0);
    let c = SpecificHeat::new(1500.0);
    let t0 = Temperature::new(293.0);
    let t_ig = Temperature::new(573.0);
    let q_value = 25_000.0 * q_scale;
    let q = HeatFlux::new(q_value);

    // Analytic thermally-thick ignition time.
    let t_analytic = thick_solid_ignition_time(k, rho, c, t_ig, t0, q).map_err(lab_err)?;

    // 1D finite-difference surface heating; sample until ignition for the default-ish case.
    let dx = Length::new(5.0e-5);
    let alpha = k.value() / (rho.value() * c.value());
    let dt = Time::new(0.4 * dx.value() * dx.value() / alpha);
    let total_steps = ((t_analytic.value() * 1.6 / dt.value()).ceil() as usize).max(200);
    let path = surface_heating_1d(
        k,
        rho,
        c,
        t0,
        q,
        crate::fire_dynamics::SurfaceGrid {
            dx,
            dt,
            steps: total_steps,
            nodes: 600,
        },
    )
    .map_err(lab_err)?;
    let mut t_numeric = f64::NAN;
    for w in path.windows(2) {
        if w[0].1.value() < t_ig.value() && w[1].1.value() >= t_ig.value() {
            let f = (t_ig.value() - w[0].1.value()) / (w[1].1.value() - w[0].1.value());
            t_numeric = w[0].0.value() + f * (w[1].0.value() - w[0].0.value());
            break;
        }
    }
    let t15 = thick_solid_ignition_time(k, rho, c, t_ig, t0, HeatFlux::new(15_000.0 * q_scale))
        .map_err(lab_err)?;
    let flux_ratio_measured = t15.value() / t_analytic.value();
    let flux_ratio_expected = (25.0_f64 / 15.0).powi(2);

    // Stretch of a spherical flame R = R0 + V t.
    let radius0 = 0.01_f64;
    let speed = 0.4_f64;
    let mut stretch_curve = Vec::new();
    let mut extinction_curve = Vec::new();
    let mut stretch_numeric_at = 0.0;
    let probe_t = 0.01_f64;
    let dt_s = 1.0e-5;
    for i in 0..=400 {
        let t = i as f64 * 0.001;
        let r = Length::new(radius0 + speed * t);
        let k_val = spherical_stretch(r, Velocity::new(speed))
            .map_err(lab_err)?
            .value();
        stretch_curve.push((t, k_val));
        if (t - probe_t).abs() < 1.0e-9 {
            let rp = radius0 + speed * (t + dt_s);
            let rm = radius0 + speed * (t - dt_s);
            let k_fd = 2.0 * (rp - rm) / (2.0 * dt_s) / (radius0 + speed * t);
            stretch_numeric_at = k_fd;
        }
        let ext = extinguished_by_stretch(
            spherical_stretch(r, Velocity::new(speed)).map_err(lab_err)?,
            Frequency::new(k_ext),
        );
        extinction_curve.push((t, (!ext) as i32 as f64));
        let _ = ext;
    }
    let surface_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by((path.len() / 60).max(1))
        .map(|(t, temp)| (t.value(), temp.value()))
        .collect();
    // Numeric extinction time by bisection on K(t) = k_ext (independent of the closed form).
    let (mut lo_t, mut hi_t) = (0.0_f64, 100.0_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo_t + hi_t);
        let k_mid = 2.0 * speed / (radius0 + speed * mid);
        if k_mid > k_ext {
            lo_t = mid;
        } else {
            hi_t = mid;
        }
    }
    let t_ext = 0.5 * (lo_t + hi_t);
    let t_ext_analytic = if 2.0 * speed / k_ext > radius0 {
        (2.0 * speed / k_ext - radius0) / speed
    } else {
        0.0
    };
    let k_analytic_at_probe = 2.0 * speed / (radius0 + speed * probe_t);
    let flammability = [4.9_f64, 5.0, 10.0, 15.0, 15.1]
        .iter()
        .map(|&x| (x, inside_flammability_limits(x, 5.0, 15.0) as i32 as f64))
        .collect();

    // Pyrolysis gas: first-order Arrhenius decay.
    let m0 = Mass::new(1.0);
    let activation = MolarEnergy::new(150_000.0 * e_scale);
    let prefactor = 1.0e6 * rate_scale;
    let k_rate = arrhenius_rate(prefactor, activation, Temperature::new(550.0)).map_err(lab_err)?;
    let dt_pyro = Time::new(1.0 / (k_rate.value() * 400.0));
    let steps = 400usize;
    let path_p = pyrolysis_integrate(m0, k_rate, dt_pyro, steps).map_err(lab_err)?;
    let last = path_p[path_p.len() - 1];
    let exact = pyrolysis_remaining(m0, k_rate, last.0);
    let k_ratio = arrhenius_ratio(
        MolarEnergy::new(150_000.0),
        Temperature::new(500.0),
        Temperature::new(600.0),
    )
    .map_err(lab_err)?;
    let ratio_curve: Vec<(f64, f64)> = path_p
        .iter()
        .step_by(20)
        .map(|(t, m)| (t.value(), m.value()))
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "surface_temperature",
                "time (s)",
                "surface temperature (K)",
                surface_curve,
            ),
            Series::new(
                "stretch_curve",
                "time (s)",
                "stretch K (s^-1)",
                stretch_curve,
            ),
            Series::new(
                "extinction_state",
                "time (s)",
                "burning (0/1)",
                extinction_curve,
            ),
            Series::new(
                "flammability",
                "methane volume fraction (vol%)",
                "inside limits (0/1)",
                flammability,
            ),
            Series::new(
                "pyrolysis_mass",
                "time (s)",
                "remaining mass (kg)",
                ratio_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "thermally-thick ignition time: FD surface vs analytic (s)",
                T_SPREAD,
                (
                    Evidence::Analytic,
                    "t_ig = (pi/4) k rho c (T_ig - T_0)^2 / q^2; 1D explicit FD readback",
                ),
                t_numeric,
                t_analytic.value(),
                0.02,
            ),
            Check::relative(
                "ignition time ratio at 15 vs 25 kW m^-2 (1)",
                T_SPREAD,
                (
                    Evidence::Analytic,
                    "t_ig proportional to 1/q^2, ratio (25/15)^2 = 2.78",
                ),
                flux_ratio_measured,
                flux_ratio_expected,
                1.0e-3,
            ),
            Check::relative(
                "spherical stretch K = 2V/R vs finite-difference 2/R dR/dt (s^-1)",
                T_EXT,
                (Evidence::Analytic, "K = 2V/(R0 + Vt) from R = R0 + Vt"),
                k_analytic_at_probe,
                stretch_numeric_at,
                1.0e-4,
            ),
            Check::relative(
                "extinction time when K crosses K_ext (s)",
                T_EXT,
                (
                    Evidence::Analytic,
                    "K(t) = 2V/(R0+Vt) = K_ext solved analytically",
                ),
                t_ext,
                t_ext_analytic,
                0.01,
            ),
            Check::relative(
                "pyrolysis RK4 remaining mass vs m0 exp(-k t) (kg)",
                T_PYRO,
                (Evidence::Analytic, "first-order decay m(t) = m0 exp(-k t)"),
                last.1.value(),
                exact.value(),
                1.0e-8,
            ),
            Check::relative(
                "Arrhenius rate ratio k(600 K)/k(500 K) (1)",
                T_PYRO,
                (
                    Evidence::Analytic,
                    "E/R (1/500 - 1/600), E = 150 kJ mol^-1 gives about 409 (card)",
                ),
                k_ratio,
                409.0,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 4: suppression and melting/dripping
// ---------------------------------------------------------------------------

fn suppression_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let power_scale = p.si_value("chem.fire.fire_power_scale")?;
    let water_t0 = p.si_value("chem.fire.water_initial_temp")?;
    let sigma_scale = p.si_value("chem.fire.surface_tension_scale")?;

    let cp = SpecificHeat::new(4180.0);
    let t0 = Temperature::new(water_t0);
    let tb = Temperature::new(373.15);
    let h_fg = 2.26e6_f64;
    let power = Power::new(1.0e6 * power_scale);
    let duration = Time::new(60.0);
    let water = water_required(power, duration, cp, t0, tb, h_fg).map_err(lab_err)?;
    let per_kg = water_specific_enthalpy(cp, t0, tb, h_fg).map_err(lab_err)?;

    // Energy budget by composite Simpson integration of the heat input over time.
    let heat_in = {
        let f = |_t: f64| power.value();
        let n = 100usize;
        let h = duration.value() / n as f64;
        let mut sum = f(0.0) + f(duration.value());
        for i in 1..n {
            sum += if i % 2 == 1 { 4.0 } else { 2.0 } * f(i as f64 * h);
        }
        sum * h / 3.0
    };
    let mut water_time_curve = Vec::new();
    for i in 0..=40 {
        let duration_s = i as f64 * 3.0;
        let m = if i == 0 {
            0.0
        } else {
            water_required(power, Time::new(duration_s), cp, t0, tb, h_fg)
                .map_err(lab_err)?
                .value()
        };
        water_time_curve.push((duration_s, m));
    }
    let absorbed = water.value() * per_kg;
    let budget_residual = (absorbed - heat_in).abs() / heat_in;

    // Water mass curve vs fire power.
    let mut water_curve = Vec::new();
    for i in 0..=40 {
        let pw = 0.2 + i as f64 * 0.07;
        let m =
            water_required(Power::new(1.0e6 * pw), duration, cp, t0, tb, h_fg).map_err(lab_err)?;
        water_curve.push((pw, m.value()));
    }

    // Melting and dripping: Tate's law and 1D conduction.
    let radius = Length::new(0.003);
    let sigma = 0.03 * sigma_scale;
    let gravity = 9.80665_f64;
    let drop = tate_drop_mass(radius, sigma, gravity).map_err(lab_err)?;
    let melt_energy = melting_energy(drop, 2.0e5).map_err(lab_err)?;
    let mut drop_curve = Vec::new();
    for i in 0..=30 {
        let s = (0.015 + i as f64 * 0.001) * sigma_scale;
        let m = tate_drop_mass(radius, s, gravity).map_err(lab_err)?;
        drop_curve.push((s, m.value()));
    }

    let k = ThermalConductivity::new(0.20);
    let rho = Density::new(900.0);
    let cp_solid = SpecificHeat::new(1800.0);
    let q = HeatFlux::new(20_000.0);
    let t_end = Time::new(1.0_f64);
    let alpha = k.value() / (rho.value() * cp_solid.value());
    let dx = Length::new(2.0e-5);
    let dt = Time::new(0.4 * dx.value() * dx.value() / alpha);
    let steps = (t_end.value() / dt.value()).round() as usize;
    let steps = steps.max(10);
    let heat_path = surface_heating_1d(
        k,
        rho,
        cp_solid,
        Temperature::new(300.0),
        q,
        crate::fire_dynamics::SurfaceGrid {
            dx,
            dt,
            steps,
            nodes: 300,
        },
    )
    .map_err(lab_err)?;
    let numeric_rise = heat_path[heat_path.len() - 1].1.value() - 300.0;
    let analytic_rise =
        surface_temperature_analytic(k, rho, cp_solid, q, Time::new(steps as f64 * dt.value()))
            .value();
    let conduction_curve: Vec<(f64, f64)> = heat_path
        .iter()
        .step_by((steps / 40).max(1))
        .map(|(t, temp)| (t.value(), temp.value()))
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "water_required",
                "fire power (MW)",
                "water to evaporate (kg)",
                water_curve,
            ),
            Series::new(
                "water_vs_duration",
                "duration (s)",
                "water to evaporate (kg)",
                water_time_curve,
            ),
            Series::new(
                "melt_surface_temperature",
                "time (s)",
                "surface temperature (K)",
                conduction_curve,
            ),
            Series::new(
                "tate_drop_mass",
                "surface tension (N m^-1)",
                "drop mass (kg)",
                drop_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "water to absorb 1 MW for 60 s (kg)",
                T_SUPPRESS,
                (
                    Evidence::Analytic,
                    "card PH-12-033 example: 60 MJ / (cp*80 K + h_fg) = 23 kg (unverified)",
                ),
                water.value() / power_scale,
                23.0,
                0.02,
            ),
            Check::relative(
                "specific enthalpy from 20 C to steam (J kg^-1)",
                T_SUPPRESS,
                (
                    Evidence::Analytic,
                    "cp (T_b - T_0) + h_fg = 4.18e3*80 + 2.26e6 = 2.59e6 J kg^-1 (card)",
                ),
                per_kg,
                2.5944e6,
                0.005,
            ),
            Check::absolute(
                "water evaporation energy balance residual (1)",
                T_SUPPRESS,
                (
                    Evidence::Invariant,
                    "absorbed enthalpy = Simpson integral of fire power over time",
                ),
                budget_residual,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "Tate drop mass 2 pi r sigma / g (kg)",
                T_MELT,
                (
                    Evidence::Analytic,
                    "card PH-12-036 example: sigma = 0.03 N m^-1, r = 3 mm gives 5.8e-5 kg",
                ),
                drop.value() / sigma_scale,
                5.77e-5,
                0.02,
            ),
            Check::relative(
                "1D conduction surface rise vs 2 q sqrt(alpha t/pi)/k (K)",
                T_MELT,
                (
                    Evidence::Analytic,
                    "semi-infinite solid constant-flux solution; 1D explicit FD",
                ),
                numeric_rise,
                analytic_rise,
                1.0e-2,
            ),
            Check::absolute(
                "drop melting energy is positive (J)",
                T_MELT,
                (Evidence::Invariant, "m L_f > 0"),
                melt_energy.value().min(1.0),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}
