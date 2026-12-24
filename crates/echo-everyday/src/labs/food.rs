//! Phenomenon labs of T-0410: starch gelatinization/retrogradation, enzymatic browning,
//! dough proofing, freeze-thaw drip and chocolate polymorphism (ADR-0008).
//!
//! Terms: PH-27-002, PH-27-003, PH-27-006, PH-27-008, PH-27-010, PH-27-011

#![allow(clippy::needless_range_loop)] // pixel columns index several arrays

use core::f64::consts::LN_2;

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, Pressure, Temperature, Time, Volume};
use echo_lab::color::{planck, white_balance, xyz_of, xyz_to_linear_srgb};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::cooking::GAS_CONSTANT;
use crate::food::{
    AvramiKinetics, BrowningParams, CHOCOLATE_MELTING_TEMPERATURES, ChocolateKinetics,
    ChocolateState, DoughProof, PlankShape, avrami_degree, avrami_half_time, browning_history,
    chocolate_step, enzyme_activity, freeze_slab_numerical, ice_mass_fraction, ideal_gas_volume,
    integrate_avrami_ode, integrate_browning, integrate_cell_damage,
    laplace_pressure_double_interface, michaelis_menten, plank_freezing_time, retrograde_degree,
    retrograde_two_component, sphere_uptake_numerical, sphere_uptake_series,
};

fn luminance(rgb: [f32; 3]) -> f64 {
    0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])
}

fn daylight_xyz() -> [f64; 3] {
    xyz_of(|nm| planck(nm, 5772.0))
}

/// Coarse (5 nm) CIE integration through the daylight illuminant, white-balanced to the
/// scene white, for independent pixel readback of camera images.
fn coarse_daylight_rgb(reflectance: impl Fn(f64) -> f64) -> [f64; 3] {
    let white = daylight_xyz();
    let mut xyz = [0.0_f64; 3];
    for (nm, cmf) in cie1931_2deg().rows().step_by(5) {
        let s = planck(nm, 5772.0) * reflectance(nm);
        for (acc, c) in xyz.iter_mut().zip(cmf) {
            *acc += 5.0 * s * c;
        }
    }
    let balanced = white_balance(xyz, white);
    xyz_to_linear_srgb(balanced)
}

// ---------------------------------------------------------------------------
// Lab 1: starch gelatinization and retrogradation (PH-27-002, PH-27-003)
// ---------------------------------------------------------------------------

fn starch_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gel_rate_scale = p.si_value("everyday.food.gelatinization_rate_scale")?;
    let gel_temp_shift = p.si_value("everyday.food.gelatinization_temperature_shift")?;
    let retro_rate_scale = p.si_value("everyday.food.retrogradation_rate_scale")?;
    let retro_temp_shift = p.si_value("everyday.food.retrogradation_temperature_shift")?;

    // Gelatinization kinetics: k(353.15 K) = 1e-4 s^-2, Ea = 150 kJ mol^-1 (unverified model).
    let ea = 150_000.0_f64;
    let k0 = 1.0e-4 * gel_rate_scale * (ea / (GAS_CONSTANT * 353.15)).exp();
    let kinetics = AvramiKinetics::new(k0, ea, 2.0).map_err(lab_err)?;
    let gel_temp = Temperature::new(353.15 + gel_temp_shift);
    let k_gel = kinetics.rate_at(gel_temp).map_err(lab_err)?;
    let x_gel = avrami_degree(k_gel, 2.0, Time::new(300.0)).map_err(lab_err)?;
    let x_ode = integrate_avrami_ode(k_gel, 2.0, Time::new(300.0), 4000).map_err(lab_err)?;

    // Sphere diffusion check data (D = 1e-10 m^2 s^-1, a = 0.25 mm, tau = 0.64).
    let d_sphere = 1.0e-10_f64;
    let a_sphere = 0.25e-3_f64;
    let t_sphere = 400.0_f64;
    let series = sphere_uptake_series(d_sphere, Length::new(a_sphere), Time::new(t_sphere), 200)
        .map_err(lab_err)?;
    let numerical = sphere_uptake_numerical(
        d_sphere,
        Length::new(a_sphere),
        Time::new(t_sphere),
        60,
        8000,
    )
    .map_err(lab_err)?;

    // Retrogradation: two components, rates at the 4 degC optimum.
    let t_opt = 277.15_f64;
    let storage_temp = 277.15 + retro_temp_shift;
    let sigma_t = 12.0_f64;
    let temp_factor = (-0.5 * ((storage_temp - t_opt) / sigma_t).powi(2)).exp();
    let n1 = 1.5_f64;
    let n2 = 1.0_f64;
    let w1 = 0.4_f64;
    let k1_opt = LN_2 / 3600.0_f64.powf(n1);
    let k2_opt = LN_2 / 72_000.0_f64;
    let k1 = k1_opt * temp_factor * retro_rate_scale;
    let k2 = k2_opt * temp_factor * retro_rate_scale;
    let retro_limit =
        retrograde_two_component(w1, k1, n1, k2, n2, Time::new(1.0e13)).map_err(lab_err)?;
    let limit_single = retrograde_degree(k1, n1, Time::new(400.0)).map_err(lab_err)?;
    let two_w2_zero =
        retrograde_two_component(1.0, k1, n1, k2, n2, Time::new(400.0)).map_err(lab_err)?;

    // Camera image: white starch suspension scatters; gelatinization lowers scattering
    // (translucent); retrogradation raises it again (cloudy).
    let white = daylight_xyz();
    let base_tau = 0.06_f64;
    let tau_scale = 1.4_f64;
    let width = 128usize;
    let height = 128usize;
    let mut xyz_pixels = Vec::with_capacity(width * height);
    let mut column_state = vec![(0.0_f64, 0.0_f64, 0.0_f64); width];
    for col in 0..width {
        let (x, r) = if col < 64 {
            let t = 300.0 * col as f64 / 63.0;
            let x = avrami_degree(k_gel, 2.0, Time::new(t))
                .map_err(lab_err)?
                .value();
            (x, 0.0)
        } else {
            let t = 48.0 * 3600.0 * (col - 64) as f64 / 63.0;
            let r = retrograde_two_component(w1, k1, n1, k2, n2, Time::new(t))
                .map_err(lab_err)?
                .value();
            (1.0, r)
        };
        column_state[col] = (x, r, 0.0);
        let tau = base_tau + tau_scale * ((1.0 - x) + r);
        let f = 1.0 - (-tau).exp();
        xyz_pixels.push(white.map(|v| v * f));
    }
    // Store expected reflectance for readback columns.
    let col_start = 2usize;
    let col_gel = 60usize;
    let col_retro = 126usize;
    for (col, state) in column_state.iter_mut().enumerate() {
        let (x, r, _) = *state;
        let tau = base_tau + tau_scale * ((1.0 - x) + r);
        state.2 = 1.0 - (-tau).exp();
        let _ = col;
    }
    // Every row shows the same time axis.
    let xyz_pixels = xyz_pixels.repeat(height);
    let image = LabImage::from_xyz_balanced(
        "starch_opacity",
        "デンプン懸濁の散乱光（白・相対輝度 0..1）; 横は左 64 列が 80 °C 加熱 0..300 s、右 64 列が 4 °C 保存 0..48 h",
        width,
        height,
        &xyz_pixels,
        white,
    )?;
    let lum_start = luminance(image.pixels[(height / 2) * width + col_start]);
    let lum_gel = luminance(image.pixels[(height / 2) * width + col_gel]);
    let lum_retro = luminance(image.pixels[(height / 2) * width + col_retro]);
    let f_start = column_state[col_start].2;
    let f_gel = column_state[col_gel].2;
    let f_retro = column_state[col_retro].2;

    let gel_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let t = 300.0 * i as f64 / 60.0;
            (
                t,
                avrami_degree(k_gel, 2.0, Time::new(t))
                    .map(|v| v.value())
                    .unwrap_or(0.0),
            )
        })
        .collect();
    let retro_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let t = 48.0 * 3600.0 * i as f64 / 60.0;
            (
                t / 3600.0,
                retrograde_two_component(w1, k1, n1, k2, n2, Time::new(t))
                    .map(|v| v.value())
                    .unwrap_or(0.0),
            )
        })
        .collect();

    let half_card = avrami_half_time(1.0e-4, 2.0).map_err(lab_err)?.value();
    let retro_half = avrami_half_time(1.0e-10, 2.0).map_err(lab_err)?.value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "gelatinization",
                "time (s)",
                "gelatinized fraction X (1)",
                gel_curve,
            ),
            Series::new(
                "retrogradation",
                "storage time (h)",
                "retrograded fraction R (1)",
                retro_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Avrami ODE (RK4) vs closed form at 300 s (1)",
                &["PH-27-002"],
                (
                    Evidence::Analytic,
                    "RK4 of dX/dt = n k t^{n-1}(1-X) vs X = 1 - exp(-k t^n)",
                ),
                x_ode.value(),
                x_gel.value(),
                1.0e-6,
            ),
            Check::relative(
                "gelatinization half time at 80 C (s)",
                &["PH-27-002"],
                (
                    Evidence::Analytic,
                    "PH-27-002 §10 numeric example: n=2, k=1e-4 s^-2 gives t_1/2 = 83.3 s",
                ),
                half_card,
                83.3,
                1.0e-2,
            ),
            Check::absolute(
                "sphere water uptake: finite volume vs Crank series (1)",
                &["PH-27-002"],
                (
                    Evidence::Convergence,
                    "Crank (1975) spherical series (200 terms) vs explicit finite volumes (60 cells)",
                ),
                numerical.value(),
                series.value(),
                2.0e-3,
            ),
            Check::absolute(
                "gelatinized starch brightness read from image pixel (1)",
                &["PH-27-002"],
                (
                    Evidence::Convergence,
                    "pixel luminance = 1 - exp(-(tau_base + tau_gel (1-X))) at 300 s, white-balanced daylight",
                ),
                lum_gel,
                f_gel,
                5.0e-3,
            ),
            Check::absolute(
                "raw starch brightness read from image pixel (1)",
                &["PH-27-002"],
                (
                    Evidence::Convergence,
                    "pixel luminance = 1 - exp(-(tau_base + tau_gel)) at t = 0",
                ),
                lum_start,
                f_start,
                5.0e-3,
            ),
            Check::relative(
                "retrogradation half time n=2, k=1e-10 s^-2 (s)",
                &["PH-27-003"],
                (
                    Evidence::Analytic,
                    "PH-27-003 §10 numeric example: t_1/2 = (ln 2 / k)^(1/2) = 8.3e4 s",
                ),
                retro_half,
                83_000.0,
                4.0e-3,
            ),
            Check::absolute(
                "two-component model w2=0 limit equals single-stage (1)",
                &["PH-27-003"],
                (
                    Evidence::Analytic,
                    "R = w1 R1 + (1-w1) R2 with w1=1 reduces to R1",
                ),
                two_w2_zero.value(),
                limit_single.value(),
                1.0e-12,
            ),
            Check::relative(
                "two-component weights sum to 1 at long time (1)",
                &["PH-27-003"],
                (
                    Evidence::Invariant,
                    "each Avrami stage tends to 1 as t -> infinity; w1 + (1-w1) = 1",
                ),
                retro_limit.value(),
                1.0,
                1.0e-9,
            ),
            Check::absolute(
                "retrograded starch cloudiness read from image pixel (1)",
                &["PH-27-003"],
                (
                    Evidence::Convergence,
                    "pixel luminance = 1 - exp(-(tau_base + tau_gel R)) after 48 h storage",
                ),
                lum_retro,
                f_retro,
                5.0e-3,
            ),
        ],
        warnings: vec![
            "糊化・老化の速度定数と活性化エネルギーは PH-27-002/003 カードで要確認のため、実験室の模型値（未照合）".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: enzymatic browning (PH-27-006)
// ---------------------------------------------------------------------------

fn browning_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let rate_scale = p.si_value("everyday.food.browning_rate_scale")?;
    let inact_scale = p.si_value("everyday.food.browning_inactivation_scale")?;
    let diff_scale = p.si_value("everyday.food.browning_oxygen_diffusivity_scale")?;

    let params = BrowningParams {
        oxygen_diffusivity: 2.0e-9 * diff_scale,
        depth: Length::new(2.0e-3),
        oxygen_surface: 0.26,
        substrate_initial: 20.0,
        km_oxygen: 0.05,
        enzyme_rate: 5.0e-3 * rate_scale,
        inactivation_rate: 1.0e-4 * inact_scale,
    };
    let duration = 1200.0_f64;
    let steps = 4000usize;
    let times: Vec<f64> = (0..128).map(|i| duration * i as f64 / 127.0).collect();
    let history = browning_history(&params, Time::new(duration), steps, &times).map_err(lab_err)?;
    let final_profile = &history[history.len() - 1].1;

    // Diagnostic colour model of browning: melanin-like absorption rising at shorter wavelengths.
    let kappa = |nm: f64| 1.5 * (450.0 / nm).powf(2.0);
    let b_max = 1.0_f64;
    let table_n = 64usize;
    let white = daylight_xyz();
    let mut xyz_table = Vec::with_capacity(table_n + 1);
    for i in 0..=table_n {
        let b = b_max * i as f64 / table_n as f64;
        xyz_table.push(xyz_of(|nm| {
            planck(nm, 5772.0) * 10.0_f64.powf(-b * kappa(nm))
        }));
    }
    let width = 128usize;
    let height = 128usize;
    let depth_m = params.depth.value();
    let mut xyz_pixels = Vec::with_capacity(width * height);
    for row in 0..height {
        let depth = (row as f64 + 0.5) / height as f64 * depth_m;
        for col in 0..width {
            let profile = &history[col].1;
            // Linear interpolation of B between the 48 cell centres.
            let cells = profile.browning.len();
            let dx = depth_m / cells as f64;
            let pos = (depth / dx - 0.5).clamp(0.0, (cells - 1) as f64);
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(cells - 1);
            let frac = pos - i0 as f64;
            let b = profile.browning[i0] * (1.0 - frac) + profile.browning[i1] * frac;
            let u = (b / b_max).clamp(0.0, 1.0) * table_n as f64;
            let j = (u.floor() as usize).min(table_n - 1);
            let w = u - j as f64;
            let c: [f64; 3] =
                core::array::from_fn(|k| xyz_table[j][k] * (1.0 - w) + xyz_table[j + 1][k] * w);
            xyz_pixels.push(c);
        }
    }
    let image = LabImage::from_xyz_balanced(
        "apple_browning",
        "リンゴ切り口の褐色（相対輝度 0..1、黒→褐）; 横は時間 0..1200 s、縦は切断面からの深さ 0..2 mm",
        width,
        height,
        &xyz_pixels,
        white,
    )?;
    let read_col = 100usize;
    let read_px = image.pixels[read_col];
    let profile_read = &history[read_col].1;
    let b_surface = profile_read.browning[0];
    let expected_rgb = coarse_daylight_rgb(|nm| 10.0_f64.powf(-b_surface * kappa(nm)));
    let chroma_px = (f64::from(read_px[0]) - f64::from(read_px[2]))
        / (f64::from(read_px[0]) + f64::from(read_px[2]) + 1e-12);
    let chroma_expected = (expected_rgb[0] - expected_rgb[2]) / (expected_rgb[0] + expected_rgb[2]);

    // Pure diffusion vs erfc with the same solver (enzyme_rate = 0).
    let diff_params = BrowningParams {
        oxygen_diffusivity: 2.0e-9,
        depth: Length::new(1.0e-3),
        oxygen_surface: 0.26,
        substrate_initial: 20.0,
        km_oxygen: 0.05,
        enzyme_rate: 0.0,
        inactivation_rate: 0.0,
    };
    let diff_profile = integrate_browning(&diff_params, Time::new(20.0), 400).map_err(lab_err)?;
    let idx = 18usize;
    let x = diff_profile.depth[idx];
    let ratio = diff_profile.oxygen[idx] / diff_params.oxygen_surface;
    let z = x / (2.0 * (diff_params.oxygen_diffusivity * 20.0).sqrt());
    // Abramowitz-Stegun 7.1.26 approximation of erfc is not accurate enough; use the
    // series/continued-fraction via a fine numerical integral of exp(-u^2).
    let erfc = {
        // erfc(z) = 2/sqrt(pi) * integral_0^z exp(-u^2) du (difference from 1).
        let n = 2000usize;
        let h = z / n as f64;
        let mut s = 1.0 + (-z * z).exp();
        for i in 1..n {
            let u = i as f64 * h;
            s += if i % 2 == 1 {
                4.0 * (-u * u).exp()
            } else {
                2.0 * (-u * u).exp()
            };
        }
        let integral = s * h / 3.0;
        1.0 - 2.0 / core::f64::consts::PI.sqrt() * integral
    };

    let surface_curve: Vec<(f64, f64)> = history
        .iter()
        .map(|(t, prof)| (*t, prof.browning[0]))
        .collect();
    let depth_curve: Vec<(f64, f64)> = final_profile
        .depth
        .iter()
        .map(|d| d * 1.0e3)
        .zip(final_profile.browning.iter().copied())
        .collect();

    let storage: f64 = final_profile.oxygen.iter().sum::<f64>() * (params.depth.value() / 48.0);
    let balance = storage + final_profile.oxygen_consumed - final_profile.surface_uptake;
    let km = params.km_oxygen;
    let high = michaelis_menten(1.0e6 * km, km).map_err(lab_err)?;
    let low = michaelis_menten(1.0e-6 * km, km).map_err(lab_err)?;
    let kd = params.inactivation_rate;
    let activity = enzyme_activity(kd, Time::new(300.0)).map_err(lab_err)?;
    let activity_expected = (-kd * 300.0).exp();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "surface_browning",
                "time (s)",
                "browning degree B at cut surface (1)",
                surface_curve,
            ),
            Series::new(
                "depth_profile",
                "depth (mm)",
                "browning degree B at 1200 s (1)",
                depth_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "oxygen mass balance drift (mol m^-2)",
                &["PH-27-006"],
                (
                    Evidence::Invariant,
                    "stored oxygen + oxygen consumed - oxygen entering the cut surface = 0",
                ),
                balance,
                0.0,
                1.0e-10,
            ),
            Check::absolute(
                "pure diffusion C/C_s vs erfc(x / 2 sqrt(D t)) (1)",
                &["PH-27-006"],
                (
                    Evidence::Analytic,
                    "semi-infinite slab solution of dC/dt = D d2C/dx2, C(0,t)=C_s, C(x,0)=0",
                ),
                ratio,
                erfc,
                1.5e-2,
            ),
            Check::absolute(
                "Michaelis-Menten factor in the high-O2 limit (1)",
                &["PH-27-006"],
                (Evidence::Analytic, "C >> K: C/(K+C) -> 1"),
                high.value(),
                1.0,
                2.0e-6,
            ),
            Check::relative(
                "Michaelis-Menten factor in the low-O2 limit (1)",
                &["PH-27-006"],
                (Evidence::Analytic, "C << K: C/(K+C) -> C/K"),
                low.value(),
                1.0e-6,
                1.0e-6,
            ),
            Check::relative(
                "enzyme activity after 300 s vs exp(-k_d t) (1)",
                &["PH-27-006"],
                (
                    Evidence::Analytic,
                    "first-order thermal inactivation E(t)=exp(-k_d t)",
                ),
                activity.value(),
                activity_expected,
                1.0e-12,
            ),
            Check::absolute(
                "browning chroma read from image pixel (1)",
                &["PH-27-006"],
                (
                    Evidence::Convergence,
                    "coarse 5 nm CIE integration of 10^(-B kappa(lambda)) under daylight vs pixel (r-b)/(r+b)",
                ),
                chroma_px,
                chroma_expected,
                3.0e-2,
            ),
        ],
        warnings: vec![
            "ブラウニングの速度定数・拡散係数・吸収スペクトルは実験室の模型値（未照合）".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: dough proofing (PH-27-008)
// ---------------------------------------------------------------------------

fn dough_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gas_rate = p.si_value("everyday.food.proof_gas_rate")?;
    let surface_tension = p.si_value("everyday.food.proof_surface_tension")?;
    let temp_k = p.si_value("everyday.food.proof_temperature")?;
    let dissolved_fraction = p.si_value("everyday.food.proof_dissolved_fraction")?;
    let temperature = Temperature::new(temp_k);
    let pressure = Pressure::new(101_325.0);
    let dough_volume = 1.0e-3_f64;
    let initial_gas_fraction = 0.05_f64;
    let initial_moles =
        initial_gas_fraction * dough_volume * pressure.value() / (GAS_CONSTANT * temp_k);
    let proof = DoughProof {
        dough_volume: Volume::new(dough_volume),
        initial_gas_fraction,
        initial_gas_moles: initial_moles,
        gas_rate,
        dissolved_fraction,
        bubble_count: 1.0e6,
        temperature,
        pressure,
        surface_tension,
    };

    let duration = 3600.0_f64;
    let mut fraction_curve = Vec::with_capacity(91);
    for i in 0..=90 {
        let t = duration * i as f64 / 90.0;
        let st = proof.state_at(Time::new(t)).map_err(lab_err)?;
        fraction_curve.push((t, st.gas_fraction));
    }
    let end_state = proof.state_at(Time::new(duration)).map_err(lab_err)?;

    // Camera image: bread crumb brightness from gas bubble scattering over proofing time.
    let white = daylight_xyz();
    let layer = 1.0e-4_f64; // scattering surface layer, m
    let width = 128usize;
    let height = 128usize;
    let mut xyz_pixels = Vec::with_capacity(width * height);
    let mut lum_expected = vec![0.0_f64; width];
    for col in 0..width {
        let t = duration * col as f64 / (width - 1) as f64;
        let st = proof.state_at(Time::new(t)).map_err(lab_err)?;
        let r = st.bubble_radius.value();
        let mu_s = if r > 0.0 {
            3.0 * st.gas_fraction / (2.0 * r)
        } else {
            0.0
        };
        let tau = mu_s * layer;
        let f = 1.0 - (-tau).exp();
        lum_expected[col] = f;
        xyz_pixels.push(white.map(|v| v * f));
    }
    // Every row shows the same time axis.
    let xyz_pixels = xyz_pixels.repeat(height);
    let image = LabImage::from_xyz_balanced(
        "crumb_proofing",
        "パン生地の気泡散乱による相対輝度（白、0..1）; 横は発酵時間 0..3600 s",
        width,
        height,
        &xyz_pixels,
        white,
    )?;
    let read_col = 100usize;
    let lum_read = luminance(image.pixels[(height / 2) * width + read_col]);

    let v1 = ideal_gas_volume(1.0, Temperature::new(298.15), pressure).map_err(lab_err)?;
    let v2 = ideal_gas_volume(1.0, Temperature::new(373.15), pressure).map_err(lab_err)?;
    let ratio = v2.value() / v1.value();
    let laplace = laplace_pressure_double_interface(0.05, Length::new(1.0e-4)).map_err(lab_err)?;
    let n_actual = end_state.free_moles;
    let internal_p = n_actual * GAS_CONSTANT * temp_k / end_state.gas_volume.value();
    let external_p = pressure.value() + 4.0 * surface_tension / end_state.bubble_radius.value();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "gas_fraction",
            "proofing time (s)",
            "gas volume fraction (1)",
            fraction_curve,
        )],
        checks: vec![
            Check::relative(
                "ideal gas V(373.15 K)/V(298.15 K) (1)",
                &["PH-27-008"],
                (
                    Evidence::Analytic,
                    "V = n R T / p gives V2/V1 = T2/T1 = 373.15/298.15 = 1.2516 (PH-27-008 §10)",
                ),
                ratio,
                373.15 / 298.15,
                1.0e-12,
            ),
            Check::relative(
                "Laplace pressure 4 gamma / r at r=100 um, gamma=0.05 (Pa)",
                &["PH-27-008"],
                (
                    Evidence::Analytic,
                    "PH-27-008 §10 numeric example: double interface dP = 4 gamma / r = 2000 Pa",
                ),
                laplace.value(),
                2000.0,
                1.0e-12,
            ),
            Check::relative(
                "bubble pressure balance n R T / V vs p_ext + 4 gamma / r (Pa)",
                &["PH-27-008"],
                (
                    Evidence::Invariant,
                    "mechanical equilibrium of the bubble: internal pressure equals ambient + Laplace",
                ),
                internal_p,
                external_p,
                1.0e-9,
            ),
            Check::relative(
                "gas amount conservation n_free + n_dissolved = n_total (mol)",
                &["PH-27-008"],
                (
                    Evidence::Invariant,
                    "dissolved and free gas partition the generated CO2",
                ),
                end_state.free_moles + end_state.dissolved_moles,
                end_state.total_moles,
                1.0e-12,
            ),
            Check::absolute(
                "crumb brightness read from image pixel (1)",
                &["PH-27-008"],
                (
                    Evidence::Convergence,
                    "pixel luminance = 1 - exp(-3 phi L / (2 r)) for the model state at that time",
                ),
                lum_read,
                lum_expected[read_col],
                5.0e-3,
            ),
        ],
        warnings: vec![
            "発酵速度・表面張力・溶存ガス割合は実験室の模型値（カードで要確認、未照合）".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 4: freeze-thaw drip (PH-27-010)
// ---------------------------------------------------------------------------

fn freeze_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let water_fraction = p.si_value("everyday.food.freeze_water_fraction")?;
    let damage_scale = p.si_value("everyday.food.freeze_damage_scale")?;
    let ambient = p.si_value("everyday.food.freeze_ambient_temperature")?;
    let tau = p.si_value("everyday.food.freeze_time_constant")?;

    let t_f = 273.15_f64;
    let latent = 333_550.0_f64;

    let k0 = 5.0e5 * damage_scale; // about 1e-4 s^-1 at -5 C, lab model value
    let ea_dmg = 50_000.0_f64;
    let initial_t = 293.15_f64;
    let duration = 7200.0_f64;
    let samples = 120usize;
    // Ice crystals and the concentrated sap hurt the cells only once freezing has begun.
    let history_for = |tau_s: f64, ambient_k: f64| -> Vec<(f64, f64)> {
        let onset = tau_s * ((initial_t - ambient_k) / (t_f - ambient_k)).ln();
        let onset = onset.min(duration);
        (0..=samples)
            .map(|i| {
                let t = onset + (duration - onset) * i as f64 / samples as f64;
                let temp = ambient_k + (initial_t - ambient_k) * (-t / tau_s).exp();
                (t, temp)
            })
            .collect()
    };
    // Drip after thawing: the damaged share of the cells releases a fixed part of its water.
    let drip_coeff = 0.08_f64;
    let hist = history_for(tau, ambient);
    let drip_curve = (2..=samples)
        .step_by(4)
        .map(|n| {
            let d = integrate_cell_damage(k0, ea_dmg, &hist[..n]).map_err(lab_err)?;
            Ok((hist[n - 1].0, d.value() * drip_coeff * water_fraction))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    // Diagnostic map: damage over cooling time constant and ambient temperature.
    let width = 128usize;
    let height = 128usize;
    let tau_lo = 300.0_f64;
    let tau_hi = 6000.0_f64;
    let temp_lo = 238.0_f64;
    let temp_hi = 268.0_f64;
    let mut field = Vec::with_capacity(width * height);
    for row in 0..height {
        // Row 0 at the top: high ambient temperature (warm end).
        let ta = temp_hi + (temp_lo - temp_hi) * (row as f64 + 0.5) / height as f64;
        for col in 0..width {
            let frac = (col as f64 + 0.5) / width as f64;
            let tau_x = tau_lo * (tau_hi / tau_lo).powf(frac);
            let hx = history_for(tau_x, ta);
            let d = integrate_cell_damage(k0, ea_dmg, &hx).map_err(lab_err)?;
            field.push(d.value());
        }
    }
    let image = LabImage::false_color(
        "freeze_damage_map",
        "細胞損傷 D（無次元、0..1、暗青=0 → 黄=1）; 横は冷却時定数 300..6000 s（対数）、縦は周囲温度 268..238 K",
        width,
        height,
        &field,
        (0.0, 1.0),
    )?;
    // Grey readback map is not linear in false colour; use a second diagnostic with linear grey
    // for a direct readback check of the field at a pixel.
    let grey_pixels: Vec<[f32; 3]> = field
        .iter()
        .map(|&v| {
            let g = v.clamp(0.0, 1.0) as f32;
            [g, g, g]
        })
        .collect();
    let grey_image = LabImage {
        name: "freeze_damage_grey".into(),
        caption: "細胞損傷 D（無次元、0..1、輝度そのまま）; 横は冷却時定数 300..6000 s（対数）、縦は周囲温度 268..238 K".into(),
        kind: echo_lab::ImageKind::Diagnostic,
        width,
        height,
        pixels: grey_pixels,
    };
    let read_col = 80usize;
    let read_row = 64usize;
    let pixel_damage = f64::from(grey_image.pixels[read_row * width + read_col][0]);
    let read_tau = tau_lo * (tau_hi / tau_lo).powf((read_col as f64 + 0.5) / width as f64);
    let read_ta = temp_hi + (temp_lo - temp_hi) * ((read_row as f64 + 0.5) / height as f64);
    let expected_damage = integrate_cell_damage(k0, ea_dmg, &history_for(read_tau, read_ta))
        .map_err(lab_err)?
        .value();

    // Plank vs numerical 1D enthalpy solver at a small Stefan number (Ste = 0.0168).
    let w_check = 0.75_f64;
    let t_f_check = 273.15_f64;
    let t_a_check = 271.15_f64;
    let d_check = 0.01_f64;
    let plank_check = plank_freezing_time(
        917.0,
        w_check,
        latent,
        Temperature::new(t_f_check),
        Temperature::new(t_a_check),
        Length::new(d_check),
        1.0e9,
        2.2,
        PlankShape::Slab,
    )
    .map_err(lab_err)?;
    let numerical_freeze = freeze_slab_numerical(
        917.0,
        w_check,
        latent,
        Temperature::new(t_f_check),
        Temperature::new(t_a_check),
        Length::new(d_check),
        2.2,
        64,
        Time::new(0.006),
    )
    .map_err(lab_err)?;

    // Constant-temperature damage integral vs analytic exponential.
    let t_const = 263.15_f64;
    let hist_const = vec![(0.0, t_const), (1000.0, t_const)];
    let damage_const = integrate_cell_damage(5.0e5, ea_dmg, &hist_const).map_err(lab_err)?;
    let k_d = 5.0e5 * (-ea_dmg / (GAS_CONSTANT * t_const)).exp();
    let damage_expected = 1.0 - (-k_d * 1000.0).exp();

    let f_zero = ice_mass_fraction(
        Temperature::new(t_f),
        Temperature::new(t_f),
        Temperature::new(233.15),
        0.1,
    )
    .map_err(lab_err)?;
    let f_full = ice_mass_fraction(
        Temperature::new(230.0),
        Temperature::new(t_f),
        Temperature::new(233.15),
        0.1,
    )
    .map_err(lab_err)?;

    let total_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let t = duration * i as f64 / 60.0;
            let temp = ambient + (initial_t - ambient) * (-t / tau).exp();
            let ice = ice_mass_fraction(
                Temperature::new(temp),
                Temperature::new(t_f),
                Temperature::new(233.15),
                0.1,
            )
            .map(|v| v.value())
            .unwrap_or(0.0);
            (t, ice)
        })
        .collect();

    let latent_card = 0.75 * latent;
    Ok(LabOutput {
        images: vec![image, grey_image],
        series: vec![
            Series::new(
                "ice_fraction_cooling",
                "time (s)",
                "ice mass fraction (1)",
                total_curve,
            ),
            Series::new(
                "drip_fraction",
                "time spent cooling before thawing (s)",
                "drip mass over initial mass (1)",
                drip_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "ice mass fraction at the freezing point (1)",
                &["PH-27-010"],
                (
                    Evidence::Analytic,
                    "f_ice(T_f) = 0 from the definition of the freezing point",
                ),
                f_zero.value(),
                0.0,
                0.0,
            ),
            Check::relative(
                "ice mass fraction at the fully frozen limit (1)",
                &["PH-27-010"],
                (
                    Evidence::Analytic,
                    "T <= T_end: f_ice -> (1 - bound water) = 0.9",
                ),
                f_full.value(),
                0.9,
                1.0e-12,
            ),
            Check::relative(
                "Plank freezing time vs 1D enthalpy solution (s)",
                &["PH-27-010"],
                (
                    Evidence::Convergence,
                    "Plank (1913) quasi-steady formula vs finite-volume enthalpy solver at Ste = 0.017 (dT = 2 K)",
                ),
                plank_check.value(),
                numerical_freeze.value(),
                2.5e-2,
            ),
            Check::relative(
                "cell damage at constant 263.15 K over 1000 s (1)",
                &["PH-27-010"],
                (
                    Evidence::Analytic,
                    "D = 1 - exp(-k_d(T) t), k_d = k_0 exp(-E_a / (R T))",
                ),
                damage_const.value(),
                damage_expected,
                1.0e-10,
            ),
            Check::relative(
                "latent heat of 0.75 kg water (J)",
                &["PH-27-010"],
                (
                    Evidence::Analytic,
                    "PH-27-010 §10 numeric example: 0.75 kg x 333.55 kJ kg^-1 ≈ 250 kJ",
                ),
                latent_card,
                250_000.0,
                5.0e-3,
            ),
            Check::absolute(
                "thaw damage read from diagnostic grey pixel (1)",
                &["PH-27-010"],
                (
                    Evidence::Convergence,
                    "grey value equals the trapezoidal damage integral at the pixel (tau, T_a)",
                ),
                pixel_damage,
                expected_damage,
                2.0e-2,
            ),
        ],
        warnings: vec![
            "凍結速度・細胞損傷速度・冷却時定数は実験室の模型値（カードで要確認、未照合）".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 5: chocolate polymorphism (PH-27-011)
// ---------------------------------------------------------------------------

fn chocolate_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let crystal_scale = p.si_value("everyday.food.chocolate_crystal_rate_scale")?;
    let trans_scale = p.si_value("everyday.food.chocolate_transition_rate_scale")?;
    let storage_temp = p.si_value("everyday.food.chocolate_storage_temperature")?;
    let storage_days = p.si_value("everyday.food.chocolate_storage_days")? / 86_400.0;

    let kinetics = ChocolateKinetics {
        crystal_rate: 5.0e-4 * crystal_scale,
        melt_rate: 2.0e-3,
        transition_rate: 1.0e-5 * trans_scale,
        window_width: 4.0,
    };

    // Standard tempering: 45 C hold, cool to 27 C, warm to 32 C, cool to 20 C.
    let prep_schedule = [
        (318.15_f64, 300.0_f64),
        (300.15, 600.0),
        (305.15, 300.0),
        (293.15, 600.0),
    ];
    let mut state = ChocolateState::liquid();
    for &(temp_k, dur) in &prep_schedule {
        let steps = ((dur / 300.0).ceil() as usize).max(1);
        let dt = Time::new(dur / steps as f64);
        for _ in 0..steps {
            state =
                chocolate_step(&state, Temperature::new(temp_k), dt, &kinetics).map_err(lab_err)?;
        }
    }

    // Storage: 128 columns over the storage time.
    let storage_seconds = storage_days * 86_400.0;
    let width = 128usize;
    let sub_steps = 4usize;
    let col_dt = storage_seconds / (width - 1) as f64;
    let mut bloom = Vec::with_capacity(width);
    let mut v_curve = Vec::with_capacity(width);
    let mut vi_curve = Vec::with_capacity(width);
    let mut col = 0usize;
    while col < width {
        let t_days = col as f64 * col_dt / 86_400.0;
        bloom.push(state.forms[5]);
        v_curve.push((t_days, state.forms[4]));
        vi_curve.push((t_days, state.forms[5]));
        if col == width - 1 {
            break;
        }
        for _ in 0..sub_steps {
            state = chocolate_step(
                &state,
                Temperature::new(storage_temp),
                Time::new(col_dt / sub_steps as f64),
                &kinetics,
            )
            .map_err(lab_err)?;
        }
        col += 1;
    }
    let final_state = state;

    // Camera image of the chocolate surface: brown base blended with white Form VI bloom.
    let white = daylight_xyz();
    let base_reflectance =
        |nm: f64| -> f64 { 0.18 * (1.0 - 0.45 * (450.0 / nm).powf(1.5)).max(0.05) };
    let width_img = 128usize;
    let height_img = 128usize;
    let mut xyz_pixels = Vec::with_capacity(width_img * height_img);
    for col in 0..width_img {
        let b = bloom[col].clamp(0.0, 1.0);
        let refl = |nm: f64| base_reflectance(nm) * (1.0 - b) + 0.75 * b;
        let c = xyz_of(|nm| planck(nm, 5772.0) * refl(nm));
        xyz_pixels.push(c);
    }
    // Every row shows the same time axis.
    let xyz_pixels = xyz_pixels.repeat(height_img);
    let image = LabImage::from_xyz_balanced(
        "chocolate_bloom",
        "チョコレート表面の相対輝度（0..1、褐色→白いブルーム）; 横は保管 0..指定日数",
        width_img,
        height_img,
        &xyz_pixels,
        white,
    )?;
    let read_col = 110usize;
    let px_lum = luminance(image.pixels[(height_img / 2) * width_img + read_col]);
    let b_read = bloom[read_col].clamp(0.0, 1.0);
    let expected_rgb =
        coarse_daylight_rgb(|nm| base_reflectance(nm) * (1.0 - b_read) + 0.75 * b_read);
    let expected_lum =
        0.2126 * expected_rgb[0] + 0.7152 * expected_rgb[1] + 0.0722 * expected_rgb[2];

    // Pure form-I melting against first-order decay (transition rate = 0).
    let no_trans = ChocolateKinetics {
        transition_rate: 0.0,
        ..kinetics
    };
    let mut pure = ChocolateState {
        liquid: 0.0,
        forms: [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    };
    let melt_t = Temperature::new(295.15);
    let step_dt = Time::new(5.0);
    let n_steps = 200usize;
    for _ in 0..n_steps {
        pure = chocolate_step(&pure, melt_t, step_dt, &no_trans).map_err(lab_err)?;
    }
    let k_melt = kinetics.melt_rate * ((295.15 - CHOCOLATE_MELTING_TEMPERATURES[0]) / 10.0).powi(2);
    let pure_expected = (-k_melt * 1000.0).exp();

    let half_avrami = avrami_half_time(1.0e-4, 2.0).map_err(lab_err)?;
    let half_expected = (LN_2 / 1.0e-4_f64).sqrt();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "form_v_fraction",
                "storage time (days)",
                "Form V mass fraction (1)",
                v_curve,
            ),
            Series::new(
                "form_vi_bloom",
                "storage time (days)",
                "Form VI mass fraction (1)",
                vi_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "sum of chocolate form fractions = 1 (1)",
                &["PH-27-011"],
                (
                    Evidence::Invariant,
                    "the six crystal forms plus liquid partition the mass; renormalised sum",
                ),
                final_state.total(),
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "Avrami half time n=2, k=1e-4 s^-2 (s)",
                &["PH-27-011"],
                (Evidence::Analytic, "t_1/2 = (ln 2 / k)^(1/n)"),
                half_avrami.value(),
                half_expected,
                1.0e-12,
            ),
            Check::relative(
                "single-form melting follows exp(-k t) (1)",
                &["PH-27-011"],
                (
                    Evidence::Analytic,
                    "dX/dt = -k X with constant k above T_m, 200 steps over 1000 s",
                ),
                pure.forms[0],
                pure_expected,
                1.0e-10,
            ),
            Check::absolute(
                "chocolate bloom luminance read from image pixel (1)",
                &["PH-27-011"],
                (
                    Evidence::Convergence,
                    "coarse 5 nm CIE integration of brown base blended with white Form VI bloom",
                ),
                px_lum,
                expected_lum,
                3.0e-2,
            ),
        ],
        warnings: vec![
            "チョコレートの型と速度係数は Wille & Lutton (1966) の値の未照合と現象論の模型に基づく。温度履歴（テンパリング）は実験室の設定".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "everyday.food.starch",
            title: "デンプンの糊化と老化",
            terms: &["PH-27-002", "PH-27-003"],
            params: &[
                "everyday.food.gelatinization_rate_scale",
                "everyday.food.gelatinization_temperature_shift",
                "everyday.food.retrogradation_rate_scale",
                "everyday.food.retrogradation_temperature_shift",
            ],
            run: starch_lab,
        },
        Lab {
            id: "everyday.food.enzymatic_browning",
            title: "リンゴ切り口の酵素的褐変",
            terms: &["PH-27-006"],
            params: &[
                "everyday.food.browning_rate_scale",
                "everyday.food.browning_inactivation_scale",
                "everyday.food.browning_oxygen_diffusivity_scale",
            ],
            run: browning_lab,
        },
        Lab {
            id: "everyday.food.dough_proofing",
            title: "パン生地の発酵膨張と気泡散乱",
            terms: &["PH-27-008"],
            params: &[
                "everyday.food.proof_gas_rate",
                "everyday.food.proof_surface_tension",
                "everyday.food.proof_temperature",
                "everyday.food.proof_dissolved_fraction",
            ],
            run: dough_lab,
        },
        Lab {
            id: "everyday.food.freeze_thaw_drip",
            title: "凍結速度と細胞損傷・解凍ドリップ",
            terms: &["PH-27-010"],
            params: &[
                "everyday.food.freeze_water_fraction",
                "everyday.food.freeze_damage_scale",
                "everyday.food.freeze_ambient_temperature",
                "everyday.food.freeze_time_constant",
            ],
            run: freeze_lab,
        },
        Lab {
            id: "everyday.food.chocolate_bloom",
            title: "チョコレートのテンパリングとブルーム",
            terms: &["PH-27-011"],
            params: &[
                "everyday.food.chocolate_crystal_rate_scale",
                "everyday.food.chocolate_transition_rate_scale",
                "everyday.food.chocolate_storage_temperature",
                "everyday.food.chocolate_storage_days",
            ],
            run: chocolate_lab,
        },
    ]
}
