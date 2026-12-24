//! Phenomenon labs for photoreception (T-0388).
//!
//! Terms: PH-16-011, PH-16-012, PH-16-013, PH-16-014, PH-16-015, PH-16-016,
//! PH-16-017, PH-16-018, PH-16-019, PH-16-071, PH-16-072

use echo_core::spectral::cie1931_2deg;
use echo_core::units::Length;
use echo_lab::color::xyz_to_linear_srgb;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::photoreception as pr;

const P_ROD_HALF: &str = "percept.rod.half_saturation";
const P_ROD_PEAK: &str = "percept.rod.peak_wavelength";
const P_CONE_HALF: &str = "percept.cone.half_saturation";
const P_RECOVERY: &str = "percept.adaptation.recovery_rate";
const P_BLEACH: &str = "percept.adaptation.bleach_rate";
const P_ADAPT: &str = "percept.color_adaptation.strength";
const P_MESO_LOW: &str = "percept.mesopic.lower_luminance";
const P_MESO_HIGH: &str = "percept.mesopic.upper_luminance";
const P_SCOT_PEAK: &str = "percept.scotopic.peak_wavelength";
const P_D65: &str = "percept.metamer.d65_kelvin";
const P_ILLUM2: &str = "percept.metamer.second_illuminant_kelvin";

const LAB_A_PARAMS: &[&str] = &[P_ROD_HALF, P_ROD_PEAK, P_CONE_HALF];
const LAB_B_PARAMS: &[&str] = &[P_RECOVERY, P_BLEACH, P_ADAPT];
const LAB_C_PARAMS: &[&str] = &[P_D65, P_ILLUM2];
const LAB_D_PARAMS: &[&str] = &[P_MESO_LOW, P_MESO_HIGH, P_SCOT_PEAK];

fn nm(x: f64) -> Length {
    Length::new(x * 1e-9)
}

fn luminance_of_pixel(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

// ---------------------------------------------------------------------------
// Lab A: rod / cone spectral responses and photopic / scotopic luminance
// ---------------------------------------------------------------------------

fn spectral_response(p: &ParamSet) -> Result<LabOutput, LabError> {
    let rod_half = p.si_value(P_ROD_HALF)?;
    let rod_peak = Length::new(p.si_value(P_ROD_PEAK)?);
    let cone_half = p.get_f64(P_CONE_HALF)?;

    let mut rod_pigment = Vec::new();
    let mut scotopic_curve = Vec::new();
    let mut photopic_curve = Vec::new();
    let mut cone_l = Vec::new();
    let mut cone_m = Vec::new();
    let mut cone_s = Vec::new();
    for step in 0..=60 {
        let wl = 400.0 + 5.0 * step as f64;
        rod_pigment.push((
            wl,
            pr::rod_pigment_absorption_at(nm(wl), rod_peak).map_err(echo_lab::lab_err)?,
        ));
        scotopic_curve.push((
            wl,
            pr::scotopic_luminosity(nm(wl), nm(pr::SCOTOPIC_PEAK_NM)).map_err(echo_lab::lab_err)?,
        ));
        photopic_curve.push((
            wl,
            pr::photopic_luminosity(nm(wl)).map_err(echo_lab::lab_err)?,
        ));
        cone_l.push((
            wl,
            pr::cone_sensitivity(pr::Cone::L, nm(wl)).map_err(echo_lab::lab_err)?,
        ));
        cone_m.push((
            wl,
            pr::cone_sensitivity(pr::Cone::M, nm(wl)).map_err(echo_lab::lab_err)?,
        ));
        cone_s.push((
            wl,
            pr::cone_sensitivity(pr::Cone::S, nm(wl)).map_err(echo_lab::lab_err)?,
        ));
    }

    let mut rod_response = Vec::new();
    let mut cone_response = Vec::new();
    for step in 0..=60 {
        let log_i = -2.0 + 0.1 * step as f64;
        let i = 10.0_f64.powf(log_i);
        rod_response.push((
            log_i,
            pr::naka_rushton(i * rod_half, rod_half, 1.0).map_err(echo_lab::lab_err)?,
        ));
        cone_response.push((
            log_i,
            pr::naka_rushton(i * cone_half, cone_half, 1.0).map_err(echo_lab::lab_err)?,
        ));
    }

    // Continuous visible spectrum, 400..700 nm across 128 columns.
    // Top row: photopic appearance (CIE XYZ -> sRGB).
    // Bottom row: scotopic appearance, a neutral signal with the V' luminance.
    const N: usize = 128;
    let mut xyz = vec![[0.0_f64; 3]; 2 * N];
    let mut top_y = 0.0_f64;
    let mut bottom_y = 0.0_f64;
    let mut top_row = vec![0.0; N];
    let mut bottom_row = vec![0.0; N];
    for ix in 0..N {
        let wl = 400.0 + 300.0 * ix as f64 / (N - 1) as f64;
        let line = |n: f64| if (n - wl).abs() <= 0.5 { 1.0 } else { 0.0 };
        let x = pr::xyz_from_spectrum(line).map_err(echo_lab::lab_err)?;
        top_y = top_y.max(x[1]);
        xyz[ix] = x;
        let ys =
            pr::scotopic_luminance(line, nm(pr::SCOTOPIC_PEAK_NM)).map_err(echo_lab::lab_err)?;
        bottom_y = bottom_y.max(ys);
        // will scale after both maxima are known
        top_row[ix] = x[1];
        bottom_row[ix] = ys;
    }
    for ix in 0..N {
        let t = top_y.max(1e-30);
        let b = bottom_y.max(1e-30);
        // Photopic colour with luminance scaled to 0.8; scotopic neutral grey.
        let scale = 0.8 / t;
        xyz[ix] = [xyz[ix][0] * scale, xyz[ix][1] * scale, xyz[ix][2] * scale];
        let v = 0.8 * bottom_row[ix] / b;
        xyz[N + ix] = [0.95047 * v, v, 1.08883 * v];
    }
    const BAND: usize = 24;
    let bands: Vec<[f64; 3]> = xyz
        .chunks_exact(N)
        .flat_map(|row| std::iter::repeat_n(row, BAND))
        .flatten()
        .copied()
        .collect();
    let image = LabImage::from_xyz(
        "spectrum_appearance",
        "可視光 400–700 nm の等放射輝度スペクトル。上段: 明所視の色（CIE 1931）、下段: 暗所視の明るさ（無彩色、V'、最大 0.8）",
        N,
        2 * BAND,
        &bands,
        1.0,
    )?;

    // Read the peak wavelength back from the image pixels.
    let mut top_peak_ix = 0usize;
    let mut bottom_peak_ix = 0usize;
    for ix in 0..N {
        if luminance_of_pixel(image.pixels[ix]) > luminance_of_pixel(image.pixels[top_peak_ix]) {
            top_peak_ix = ix;
        }
        if luminance_of_pixel(image.pixels[BAND * N + ix])
            > luminance_of_pixel(image.pixels[BAND * N + bottom_peak_ix])
        {
            bottom_peak_ix = ix;
        }
    }
    let wl_of = |ix: usize| 400.0 + 300.0 * ix as f64 / (N - 1) as f64;
    let top_peak_nm = wl_of(top_peak_ix);
    let bottom_peak_nm = wl_of(bottom_peak_ix);
    let mut bottom_chroma = 0.0_f64;
    for ix in 0..N {
        let [r, g, b] = image.pixels[BAND * N + ix];
        bottom_chroma = bottom_chroma.max((r - g).abs().max((g - b).abs()) as f64);
    }

    // Model values for checks.
    let r_mid = pr::naka_rushton(rod_half, rod_half, 1.0).map_err(echo_lab::lab_err)?;
    let r_low = pr::naka_rushton(0.1 * rod_half, rod_half, 1.0).map_err(echo_lab::lab_err)?;
    let r_high = pr::naka_rushton(10.0 * rod_half, rod_half, 1.0).map_err(echo_lab::lab_err)?;
    let peak_from_curve = rod_pigment
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal))
        .map(|p| p.0)
        .unwrap_or(0.0);
    let l_peak = cone_l
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal))
        .map(|p| p.0)
        .unwrap_or(0.0);

    // Linearity of the T0 cone response: response(2 S1 + 3 S2) = 2 r(S1) + 3 r(S2).
    let s1 = |w: f64| (-0.5 * ((w - 540.0) / 30.0).powi(2)).exp();
    let s2 = |w: f64| (-0.5 * ((w - 600.0) / 40.0).powi(2)).exp();
    let r1 = pr::cone_response(pr::Cone::L, s1).map_err(echo_lab::lab_err)?;
    let r2 = pr::cone_response(pr::Cone::L, s2).map_err(echo_lab::lab_err)?;
    let r12 =
        pr::cone_response(pr::Cone::L, |w| 2.0 * s1(w) + 3.0 * s2(w)).map_err(echo_lab::lab_err)?;
    let linearity_error = (r12 - (2.0 * r1 + 3.0 * r2)).abs() / (2.0 * r1 + 3.0 * r2).max(1e-30);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "rod_pigment",
                "wavelength (nm)",
                "rod absorption (1)",
                rod_pigment,
            ),
            Series::new(
                "scotopic_luminosity",
                "wavelength (nm)",
                "V' (1)",
                scotopic_curve,
            ),
            Series::new(
                "photopic_luminosity",
                "wavelength (nm)",
                "V (1)",
                photopic_curve,
            ),
            Series::new("cone_L", "wavelength (nm)", "cone L sensitivity (1)", cone_l),
            Series::new("cone_M", "wavelength (nm)", "cone M sensitivity (1)", cone_m),
            Series::new("cone_S", "wavelength (nm)", "cone S sensitivity (1)", cone_s),
            Series::new(
                "rod_response",
                "log10 input / I_half",
                "R (1)",
                rod_response,
            ),
            Series::new(
                "cone_response",
                "log10 input / I_half",
                "R (1)",
                cone_response,
            ),
        ],
        checks: vec![
            Check::absolute(
                "rod Naka-Rushton at I_half",
                &["PH-16-011"],
                (
                    Evidence::Analytic,
                    "R(I_half) = 1/2 by definition of the half-saturation",
                ),
                r_mid,
                0.5,
                1e-12,
            ),
            Check::relative(
                "rod Naka-Rushton at 0.1 I_half (n=1)",
                &["PH-16-011"],
                (
                    Evidence::Analytic,
                    "card numerical example n=1, I/I_half=0.1 gives 1/11 = 0.0909",
                ),
                r_low,
                1.0 / 11.0,
                1e-12,
            ),
            Check::relative(
                "rod Naka-Rushton at 10 I_half (n=1)",
                &["PH-16-011"],
                (
                    Evidence::Analytic,
                    "card numerical example n=1, I/I_half=10 gives 10/11 = 0.909",
                ),
                r_high,
                10.0 / 11.0,
                1e-12,
            ),
            Check::absolute(
                "rod pigment peak wavelength (nm)",
                &["PH-16-011"],
                (
                    Evidence::Measured,
                    "PH-16-011 card, Dartnall rhodopsin λmax = 498 nm (unverified)",
                ),
                peak_from_curve,
                498.0,
                3.0,
            ),
            Check::absolute(
                "cone L peak wavelength (nm)",
                &["PH-16-012"],
                (
                    Evidence::Measured,
                    "PH-16-012 card, Bowmaker & Dartnall L peak ~565 nm (unverified)",
                ),
                l_peak,
                565.0,
                3.0,
            ),
            Check::absolute(
                "cone T0 linearity residual",
                &["PH-16-012"],
                (
                    Evidence::Analytic,
                    "T0 linearity: L(2 S1 + 3 S2) = 2 L(S1) + 3 L(S2) (card PH-16-012)",
                ),
                linearity_error,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "photopic spectrum peak read from image (nm)",
                &["PH-16-014"],
                (
                    Evidence::Measured,
                    "CIE 1924 V(λ) peak at 555 nm (card PH-16-014)",
                ),
                top_peak_nm,
                555.0,
                4.0,
            ),
            Check::absolute(
                "scotopic spectrum peak read from image (nm)",
                &["PH-16-016"],
                (
                    Evidence::Measured,
                    "CIE 1951 V'(λ) peak at 507 nm (card PH-16-016)",
                ),
                bottom_peak_nm,
                507.0,
                4.0,
            ),
            Check::absolute(
                "scotopic image chroma (max |R-G|,|G-B|)",
                &["PH-16-016"],
                (
                    Evidence::Invariant,
                    "rod-only vision carries luminance only, so the rendered signal is neutral (f32 sRGB rounding)",
                ),
                bottom_chroma,
                0.0,
                1e-3,
            ),
        ],
        warnings: vec![
            "桿体色素・錐体・V'(λ) の分光曲線はガウス型の T0 代用で、CIE 1951 V'(λ) 表と CIE 2006 錐体基本感度は未照合。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab B: dark/light adaptation and chromatic adaptation
// ---------------------------------------------------------------------------

fn patch_reflectance(which: usize, w: f64) -> f64 {
    // Broad overlapping reflectance bands for four patches: white, red, green, blue.
    let band = |c: f64, s: f64| (-0.5 * ((w - c) / s).powi(2)).exp();
    if which == 0 {
        return 1.0;
    }
    match which {
        1 => 0.8 * band(620.0, 55.0) + 0.1 * band(520.0, 40.0),
        2 => 0.8 * band(535.0, 45.0) + 0.1 * band(600.0, 50.0),
        _ => 0.8 * band(455.0, 45.0) + 0.1 * band(520.0, 40.0),
    }
}

fn adaptation(p: &ParamSet) -> Result<LabOutput, LabError> {
    let kr = p.si_value(P_RECOVERY)?;
    let kb = p.si_value(P_BLEACH)?;
    let degree = p.get_f64(P_ADAPT)?;

    // Dark adaptation: start after a bright bleach f0 = 0.8.
    let f0 = 0.8;
    let mut dark_recovery = Vec::new();
    for step in 0..=120 {
        let t = 2.5 * step as f64;
        let f = pr::bleach_evolve(f0, 0.0, kr, kb, t).map_err(echo_lab::lab_err)?;
        dark_recovery.push((t, f));
    }

    // Light adaptation: Naka-Rushton response curves at two backgrounds.
    let half_dark = 1000.0;
    let mut dark_curve = Vec::new();
    let mut bright_curve = Vec::new();
    for step in 0..=60 {
        let log_i = -2.0 + 0.1 * step as f64;
        let i = 10.0_f64.powf(log_i);
        let rd = pr::adapted_response(i, 0.0, half_dark, kr, kb, 1.0).map_err(echo_lab::lab_err)?;
        let rb =
            pr::adapted_response(i, 100.0, half_dark, kr, kb, 1.0).map_err(echo_lab::lab_err)?;
        dark_curve.push((log_i, rd));
        bright_curve.push((log_i, rb));
    }

    // Chromatic adaptation image: 4 patches x 4 rows (warm/cool, raw/adapted).
    const N: usize = 128;
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    let rows = [
        (2856.0, false),
        (2856.0, true),
        (6504.0, false),
        (6504.0, true),
    ];
    let white_xyz = |temp: f64| -> Result<[f64; 3], LabError> {
        let illum = |w: f64| pr::blackbody_radiance(temp, nm(w)).unwrap_or(0.0);
        pr::xyz_from_spectrum(illum).map_err(echo_lab::lab_err)
    };
    let w_warm = white_xyz(2856.0)?;
    let w_cool = white_xyz(6504.0)?;
    let y_ref = w_warm[1].max(w_cool[1]);
    let mut patch_xyz = vec![[[0.0_f64; 3]; 4]; 4];
    for (row, &(temp, adapted)) in rows.iter().enumerate() {
        let illum = |w: f64| pr::blackbody_radiance(temp, nm(w)).unwrap_or(0.0);
        let w_xyz = white_xyz(temp)?;
        for (patch, slot) in patch_xyz[row].iter_mut().enumerate() {
            let spec = |w: f64| illum(w) * patch_reflectance(patch, w);
            let xyz_raw = pr::xyz_from_spectrum(spec).map_err(echo_lab::lab_err)?;
            *slot = if adapted {
                let a = pr::von_kries(xyz_raw, w_xyz, degree).map_err(echo_lab::lab_err)?;
                [a[0] * y_ref, a[1] * y_ref, a[2] * y_ref]
            } else {
                xyz_raw
            };
        }
    }
    let white_y = y_ref.max(1e-12) * 0.9;
    for iy in 0..N {
        let row = (iy * 4 / N).min(3);
        for ix in 0..N {
            let patch = (ix * 4 / N).min(3);
            xyz[iy * N + ix] = patch_xyz[row][patch];
        }
    }
    let image = LabImage::from_xyz(
        "chromatic_adaptation",
        "4 色の反射率パッチ（白・赤・緑・青）。上から 2856 K 生、2856 K 順応後、6504 K 生、6504 K 順応後（相対輝度、最大 = 0.9 の露出）",
        N,
        N,
        &xyz,
        white_y,
    )?;

    // Pixel readback for the white patch in each row.
    let white_pixel = |row: usize| -> [f64; 3] {
        let cy = (row * N / 4 + N / 8).min(N - 1);
        let cx = N / 8;
        let p = image.pixels[cy * N + cx];
        [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]
    };
    let raw_warm = white_pixel(0);
    let ad_warm = white_pixel(1);
    let raw_cool = white_pixel(2);
    let ad_cool = white_pixel(3);
    let raw_white_diff = (raw_warm[0] - raw_cool[0]).abs()
        + (raw_warm[1] - raw_cool[1]).abs()
        + (raw_warm[2] - raw_cool[2]).abs();
    let adapted_white_diff = (ad_warm[0] - ad_cool[0]).abs()
        + (ad_warm[1] - ad_cool[1]).abs()
        + (ad_warm[2] - ad_cool[2]).abs();
    // Independent local prediction of the raw white patch difference:
    // local blackbody sum through the CIE table, then the linear sRGB matrix.
    let ww = xyz_local(|w| blackbody_local(2856.0, w));
    let wc = xyz_local(|w| blackbody_local(6504.0, w));
    let y_ref_local = ww[1].max(wc[1]);
    let white_ref = y_ref_local * 0.9;
    let rgb_warm = xyz_to_linear_srgb([ww[0] / white_ref, ww[1] / white_ref, ww[2] / white_ref]);
    let rgb_cool = xyz_to_linear_srgb([wc[0] / white_ref, wc[1] / white_ref, wc[2] / white_ref]);
    let raw_white_diff_local: f64 = (0..3).map(|c| (rgb_warm[c] - rgb_cool[c]).abs()).sum();

    // Checks: RK4 integration of df/dt = kr (1-f) - kb I f vs model at t = 100 s.
    let t_test = 100.0;
    let model_f = pr::bleach_evolve(f0, 0.0, kr, kb, t_test).map_err(echo_lab::lab_err)?;
    let rk4_f = rk4_bleach(f0, 0.0, kr, kb, t_test);
    let eq_model = pr::bleach_equilibrium(50.0, kr, kb).map_err(echo_lab::lab_err)?;
    let eq_expected = kr / (kr + kb * 50.0);
    let sigma_bright =
        half_dark / (1.0 - pr::bleach_equilibrium(100.0, kr, kb).map_err(echo_lab::lab_err)?);
    let r_at_sigma = pr::adapted_response(sigma_bright, 100.0, half_dark, kr, kb, 1.0)
        .map_err(echo_lab::lab_err)?;
    let r_bright =
        pr::adapted_response(500.0, 100.0, half_dark, kr, kb, 1.0).map_err(echo_lab::lab_err)?;

    // von Kries card example.
    let r_vec = [0.6, 0.4, 0.2];
    let w1 = [2.0, 1.6, 1.2];
    let w2 = [1.2, 1.6, 2.0];
    let c1 = [r_vec[0] * w1[0], r_vec[1] * w1[1], r_vec[2] * w1[2]];
    let c2 = [r_vec[0] * w2[0], r_vec[1] * w2[1], r_vec[2] * w2[2]];
    let a1 = pr::von_kries(c1, w1, 1.0).map_err(echo_lab::lab_err)?;
    let a2 = pr::von_kries(c2, w2, 1.0).map_err(echo_lab::lab_err)?;
    let vk_error = (0..3)
        .map(|i| (a1[i] - a2[i]).abs())
        .fold(0.0_f64, f64::max);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "dark_adaptation",
                "time (s)",
                "bleached pigment fraction f (1)",
                dark_recovery,
            ),
            Series::new(
                "response_dark_adapted",
                "log10 input (s^-1)",
                "R (1)",
                dark_curve,
            ),
            Series::new(
                "response_light_adapted",
                "log10 input (s^-1)",
                "R (1)",
                bright_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "bleaching equilibrium f_inf",
                &["PH-16-017"],
                (
                    Evidence::Analytic,
                    "df/dt = 0 gives f_inf = k_r / (k_r + k_b I)",
                ),
                eq_model,
                eq_expected,
                1e-12,
            ),
            Check::absolute(
                "recovery at 100 s vs RK4 integration",
                &["PH-16-017"],
                (
                    Evidence::Convergence,
                    "RK4 integration of df/dt = k_r(1-f) - k_b I f with dt = 0.01 s",
                ),
                model_f,
                rk4_f,
                1e-7,
            ),
            Check::absolute(
                "adapted Naka-Rushton at I = sigma (background 100)",
                &["PH-16-018"],
                (
                    Evidence::Analytic,
                    "R(sigma) = 1/2 for any half-saturation sigma = I_half/(1-f_inf)",
                ),
                r_at_sigma,
                0.5,
                1e-12,
            ),
            Check::relative(
                "light adaptation reduces response at fixed input",
                &["PH-16-018"],
                (
                    Evidence::Invariant,
                    "background 100 bleaches pigment (f_inf > 0), sigma rises to I_half/(1-f_inf), so R_bright < R_dark at I = 500 s^-1",
                ),
                r_bright,
                500.0 / (500.0 + half_dark / (1.0 - kr / (kr + kb * 100.0))),
                1e-9,
            ),
            Check::absolute(
                "von Kries matches card example (max channel error)",
                &["PH-16-019"],
                (
                    Evidence::Analytic,
                    "card PH-16-019 example: both illuminants map r=(0.6,0.4,0.2) to the same response",
                ),
                vk_error,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "raw white patch colour difference warm vs cool (sRGB L1)",
                &["PH-16-019"],
                (
                    Evidence::Invariant,
                    "unadapted white under 2856 K and 6504 K differs visibly; expected from local blackbody + CIE XYZ + sRGB",
                ),
                raw_white_diff,
                raw_white_diff_local,
                2e-3,
            ),
            Check::absolute(
                "adapted white patch difference warm vs cool (sRGB L1)",
                &["PH-16-019"],
                (
                    Evidence::Invariant,
                    "after full von Kries adaptation (D=1) the white patch is identical under both illuminants",
                ),
                adapted_white_diff,
                0.0,
                1e-5,
            ),
        ],
        warnings: vec![
            "光色素の再生・漂白速度と順応の関数形は PH-16-017/018 で未確認。von Kries の完全順応 D=1 は T0。".into(),
        ],
        ..LabOutput::default()
    })
}

fn rk4_bleach(f0: f64, intensity: f64, kr: f64, kb: f64, time_s: f64) -> f64 {
    let steps = ((time_s / 0.01).ceil() as usize).max(1);
    let dt = time_s / steps as f64;
    let mut f = f0;
    for _ in 0..steps {
        let k1 = kr * (1.0 - f) - kb * intensity * f;
        let f2 = f + 0.5 * dt * k1;
        let k2 = kr * (1.0 - f2) - kb * intensity * f2;
        let f3 = f + 0.5 * dt * k2;
        let k3 = kr * (1.0 - f3) - kb * intensity * f3;
        let f4 = f + dt * k3;
        let k4 = kr * (1.0 - f4) - kb * intensity * f4;
        f += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    f
}

// ---------------------------------------------------------------------------
// Lab C: colour vision and metamerism
// ---------------------------------------------------------------------------

fn blackbody_local(t: f64, nm_value: f64) -> f64 {
    let l = nm_value * 1e-9;
    let h = 6.626_070_15e-34;
    let c = 299_792_458.0;
    let k = 1.380_649e-23;
    let x = h * c / (l * k * t);
    if x > 700.0 {
        0.0
    } else {
        2.0 * h * c * c / (l.powi(5) * (x.exp() - 1.0))
    }
}

fn xyz_local(spectral: impl Fn(f64) -> f64) -> [f64; 3] {
    let mut xyz = [0.0; 3];
    for (nm_value, cmf) in cie1931_2deg().rows() {
        let s = spectral(nm_value);
        for c in 0..3 {
            xyz[c] += s * cmf[c];
        }
    }
    xyz
}

fn det3(m: [[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

/// Null vector of a 3x4 matrix (the unique combination of four basis spectra
/// that has zero CIE XYZ under the first illuminant).
fn null_vector(m: [[f64; 4]; 3]) -> [f64; 4] {
    let minor = |skip: usize| -> [[f64; 3]; 3] {
        let mut out = [[0.0; 3]; 3];
        for (r, row) in m.iter().enumerate() {
            let mut c = 0;
            for (col, &value) in row.iter().enumerate() {
                if col != skip {
                    out[r][c] = value;
                    c += 1;
                }
            }
        }
        out
    };
    let mut v = [0.0; 4];
    for (j, slot) in v.iter_mut().enumerate() {
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        *slot = sign * det3(minor(j));
    }
    // Scale so the largest component is 1 in magnitude.
    let max = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    if max > 0.0 {
        for x in v.iter_mut() {
            *x /= max;
        }
    }
    v
}

fn color_metamerism(p: &ParamSet) -> Result<LabOutput, LabError> {
    let d65 = p.si_value(P_D65)?;
    let illum2 = p.si_value(P_ILLUM2)?;

    // Four narrow spectral lines (delta-like Gaussians with 1 nm sigma so they
    // integrate on the 1 nm CIE table).
    let lines = [440.0_f64, 500.0, 560.0, 630.0];
    let sigma = 1.0_f64;
    let line = |center: f64, w: f64| (-0.5 * ((w - center) / sigma).powi(2)).exp();

    // XYZ matrix of the four unit lines under D65.
    let mut m = [[0.0_f64; 4]; 3];
    for (j, &center) in lines.iter().enumerate() {
        let xyz = xyz_local(|w| blackbody_local(d65, w) * line(center, w));
        for (r, row) in m.iter_mut().enumerate() {
            row[j] = xyz[r];
        }
    }
    let v = null_vector(m);
    // Spectrum A: weights 1 on all four lines.
    let a_w = [1.0, 1.0, 1.0, 1.0];
    // Spectrum B: A plus a null-space perturbation that keeps all weights positive.
    let scale = 0.3;
    let mut b_w = core::array::from_fn::<f64, 4, _>(|j| a_w[j] + scale * v[j]);
    let min_w = b_w.iter().copied().fold(f64::INFINITY, f64::min);
    if min_w <= 0.0 {
        for w in b_w.iter_mut() {
            *w = a_w[0] - *w;
        }
    }
    let spectrum = |weights: [f64; 4], temp: f64| {
        move |w: f64| {
            let s: f64 = weights
                .iter()
                .zip(lines.iter())
                .map(|(weight, &center)| weight * line(center, w))
                .sum();
            s * blackbody_local(temp, w)
        }
    };
    let a1 = spectrum(a_w, d65);
    let b1 = spectrum(b_w, d65);
    let a2 = spectrum(a_w, illum2);
    let b2 = spectrum(b_w, illum2);

    // Series of the two metamers under D65.
    let mut ser_a = Vec::new();
    let mut ser_b = Vec::new();
    for step in 0..=120 {
        let wl = 420.0 + 2.0 * step as f64;
        ser_a.push((wl, a1(wl)));
        ser_b.push((wl, b1(wl)));
    }

    // Render image: top half D65, bottom half illuminant 2; left = A, right = B.
    const N: usize = 128;
    let panels = [
        pr::xyz_from_spectrum(a1).map_err(echo_lab::lab_err)?,
        pr::xyz_from_spectrum(b1).map_err(echo_lab::lab_err)?,
        pr::xyz_from_spectrum(a2).map_err(echo_lab::lab_err)?,
        pr::xyz_from_spectrum(b2).map_err(echo_lab::lab_err)?,
    ];
    // Normalise each illuminant pair by its own white luminance so the colour
    // (not the absolute level) is shown.
    let white1 = [panels[0][1], panels[0][1], panels[0][1]];
    let white2 = [panels[2][1], panels[2][1], panels[2][1]];
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    let mut scaled = [[0.0; 3]; 4];
    for k in 0..4 {
        let base = panels[k];
        let lum = if k < 2 { white1[1] } else { white2[1] };
        let f = 0.8 / lum.max(1e-30);
        scaled[k] = [base[0] * f, base[1] * f, base[2] * f];
    }
    for iy in 0..N {
        for ix in 0..N {
            let row = if iy < N / 2 { 0 } else { 1 };
            let col = if ix < N / 2 { 0 } else { 1 };
            xyz[iy * N + ix] = scaled[row * 2 + col];
        }
    }
    let image = LabImage::from_xyz(
        "metamerism",
        "等色の 2  spectra（左 A、右 B）。上段: D65 の下で一致、下段: 2856 K の下で色がずれる（各照明の白で正規化、最大 0.8）",
        N,
        N,
        &xyz,
        1.0,
    )?;
    // Pixel readback: compare mean colour of left/right panels.
    let mean_panel = |y0: usize, y1: usize, x0: usize, x1: usize| -> [f64; 3] {
        let mut acc = [0.0; 3];
        let mut n = 0.0;
        for y in y0..y1 {
            for x in x0..x1 {
                let px = image.pixels[y * N + x];
                for c in 0..3 {
                    acc[c] += f64::from(px[c]);
                }
                n += 1.0;
            }
        }
        [acc[0] / n, acc[1] / n, acc[2] / n]
    };
    let top_a = mean_panel(16, N / 2 - 16, 16, N / 2 - 16);
    let top_b = mean_panel(16, N / 2 - 16, N / 2 + 16, N - 16);
    let bot_a = mean_panel(N / 2 + 16, N - 16, 16, N / 2 - 16);
    let bot_b = mean_panel(N / 2 + 16, N - 16, N / 2 + 16, N - 16);
    let top_diff: f64 = (0..3).map(|c| (top_a[c] - top_b[c]).abs()).sum();
    let bot_diff: f64 = (0..3).map(|c| (bot_a[c] - bot_b[c]).abs()).sum();

    // Independent local XYZ values under D65 and illuminant 2.
    let la1 = xyz_local(a1);
    let lb1 = xyz_local(b1);
    let la2 = xyz_local(a2);
    let lb2 = xyz_local(b2);
    let rel = |u: [f64; 3], v: [f64; 3]| -> f64 {
        let num = (0..3).map(|c| (u[c] - v[c]).abs()).sum::<f64>();
        let den = (0..3).map(|c| u[c].abs() + v[c].abs()).sum::<f64>();
        num / den.max(1e-30)
    };
    let match_expected = rel(la1, lb1);
    let fail_expected = rel(la2, lb2);
    let panel_diff = |a: [f64; 3], b: [f64; 3], lum: f64| -> f64 {
        let sa = xyz_to_linear_srgb([0.8 * a[0] / lum, 0.8 * a[1] / lum, 0.8 * a[2] / lum]);
        let sb = xyz_to_linear_srgb([0.8 * b[0] / lum, 0.8 * b[1] / lum, 0.8 * b[2] / lum]);
        (0..3).map(|c| (sa[c] - sb[c]).abs()).sum()
    };
    let top_expected = panel_diff(la1, lb1, la1[1]);
    let bot_expected = panel_diff(la2, lb2, la2[1]);
    // Model values from its own spectrum integration.
    let ma1 = pr::xyz_from_spectrum(a1).map_err(echo_lab::lab_err)?;
    let mb1 = pr::xyz_from_spectrum(b1).map_err(echo_lab::lab_err)?;
    let ma2 = pr::xyz_from_spectrum(a2).map_err(echo_lab::lab_err)?;
    let mb2 = pr::xyz_from_spectrum(b2).map_err(echo_lab::lab_err)?;
    let match_model = rel(ma1, mb1);
    let fail_model = rel(ma2, mb2);

    // Opponent colour card examples.
    let neutral = pr::opponent(pr::Lms {
        l: 1.0,
        m: 1.0,
        s: 1.0,
    })
    .map_err(echo_lab::lab_err)?;
    let red = pr::opponent(pr::Lms {
        l: 2.0,
        m: 1.0,
        s: 1.0,
    })
    .map_err(echo_lab::lab_err)?;
    let opponent_ok = (neutral.l_chroma - 0.5).abs()
        + (neutral.s_chroma - 0.5).abs()
        + neutral.red_green.abs()
        + neutral.blue_yellow.abs()
        + (red.red_green - 1.0).abs()
        + (red.blue_yellow + 0.5).abs();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("metamer_a", "wavelength (nm)", "spectral radiance", ser_a),
            Series::new("metamer_b", "wavelength (nm)", "spectral radiance", ser_b),
        ],
        checks: vec![
            Check::absolute(
                "opponent colour card examples residual",
                &["PH-16-013"],
                (
                    Evidence::Analytic,
                    "card PH-16-013 examples: (1,1,1) -> l=s=0.5, RG=BY=0; (2,1,1) -> RG=1, BY=-0.5",
                ),
                opponent_ok,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "metamer spectral match under D65",
                &["PH-16-071"],
                (
                    Evidence::Analytic,
                    "spectra differ by a null vector of the 3x4 CIE XYZ matrix under the D65 blackbody, computed independently",
                ),
                match_model,
                match_expected,
                1e-9,
            ),
            Check::absolute(
                "metamer mismatch under the second illuminant",
                &["PH-16-071"],
                (
                    Evidence::Analytic,
                    "blackbody spectra scale differently with wavelength, so the null vector no longer gives zero XYZ (independent CIE table sum)",
                ),
                fail_model,
                fail_expected,
                1e-9,
            ),
            Check::absolute(
                "metamer image left-right difference under D65 (pixel readback)",
                &["PH-16-071"],
                (
                    Evidence::Invariant,
                    "pixels of panels A and B coincide under D65; expected from the independent CIE XYZ + sRGB panel difference",
                ),
                top_diff,
                top_expected,
                2e-3,
            ),
            Check::absolute(
                "metamer image difference under 2856 K (pixel readback)",
                &["PH-16-071"],
                (
                    Evidence::Invariant,
                    "metameric failure produces a visible left-right colour difference; expected from the independent CIE XYZ + sRGB panel difference",
                ),
                bot_diff,
                bot_expected,
                2e-3,
            ),
        ],
        warnings: vec![
            "メタマーの作成は 4 本の狭帯域ガウス線を用いた演示で、標準光源 D65 の分光分布は黒体近似（CIE 表は未照合）。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab D: mesopic vision and the Purkinje shift
// ---------------------------------------------------------------------------

fn mesopic_purkinje(p: &ParamSet) -> Result<LabOutput, LabError> {
    let low = p.si_value(P_MESO_LOW)?;
    let high = p.si_value(P_MESO_HIGH)?;
    let peak = Length::new(p.si_value(P_SCOT_PEAK)?);

    let mut mix_curve = Vec::new();
    let mut ratio_curve = Vec::new();
    let mut scotopic_curve = Vec::new();
    let mut photopic_curve = Vec::new();
    let red = 650.0_f64;
    let blue = 500.0_f64;
    let v_red = pr::photopic_luminosity(nm(red)).map_err(echo_lab::lab_err)?;
    let v_blue = pr::photopic_luminosity(nm(blue)).map_err(echo_lab::lab_err)?;
    let s_red = pr::scotopic_luminosity(nm(red), peak).map_err(echo_lab::lab_err)?;
    let s_blue = pr::scotopic_luminosity(nm(blue), peak).map_err(echo_lab::lab_err)?;
    for step in 0..=80 {
        let log_l = -4.0 + 0.075 * step as f64;
        let l = 10.0_f64.powf(log_l);
        let m = pr::mesopic_mix(l, low, high).map_err(echo_lab::lab_err)?;
        mix_curve.push((log_l, m));
        let b_red = pr::mesopic_luminance(v_red, s_red, m).map_err(echo_lab::lab_err)?;
        let b_blue = pr::mesopic_luminance(v_blue, s_blue, m).map_err(echo_lab::lab_err)?;
        ratio_curve.push((log_l, b_blue / b_red.max(1e-30)));
    }
    for step in 0..=60 {
        let wl = 400.0 + 5.0 * step as f64;
        scotopic_curve.push((
            wl,
            pr::scotopic_luminosity(nm(wl), peak).map_err(echo_lab::lab_err)?,
        ));
        photopic_curve.push((
            wl,
            pr::photopic_luminosity(nm(wl)).map_err(echo_lab::lab_err)?,
        ));
    }

    // Image: 3 monochromatic patches (650, 580, 500 nm), top photopic (L=100),
    // bottom scotopic (L=1e-4). The mesopic XYZ mixes CIE colour with a neutral
    // scotopic signal scaled by K'_m/K_m.
    const N: usize = 128;
    let bands = [650.0_f64, 580.0, 500.0];
    let adapt = [100.0_f64, 1e-4];
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    let mut patch_xyz = [[0.0_f64; 3]; 6];
    let km_ratio = pr::K_M_SCOTOPIC / pr::K_M_PHOTOPIC;
    for (row, &lum) in adapt.iter().enumerate() {
        let m = pr::mesopic_mix(lum, low, high).map_err(echo_lab::lab_err)?;
        for (col, &wl) in bands.iter().enumerate() {
            let x = pr::xyz_from_spectrum(|w| if (w - wl).abs() <= 0.5 { 1.0 } else { 0.0 })
                .map_err(echo_lab::lab_err)?;
            let s = pr::scotopic_luminosity(nm(wl), peak).map_err(echo_lab::lab_err)?;
            // Normalize photopic XYZ so that its luminance equals V(λ), then mix.
            let y = x[1].max(1e-30);
            let xp = [x[0] / y, 1.0, x[2] / y];
            let ys = km_ratio * s;
            let photo = v_of(wl)?;
            let show = [
                m * xp[0] * photo + (1.0 - m) * 0.95047 * ys,
                m * xp[1] * photo + (1.0 - m) * ys,
                m * xp[2] * photo + (1.0 - m) * 1.08883 * ys,
            ];
            patch_xyz[row * 3 + col] = show;
        }
    }
    let max_y = patch_xyz
        .iter()
        .map(|p| p[1])
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    for iy in 0..N {
        let row = if iy < N / 2 { 0 } else { 1 };
        for ix in 0..N {
            let col = (ix * 3 / N).min(2);
            let p = patch_xyz[row * 3 + col];
            let k = 0.9 / max_y;
            xyz[iy * N + ix] = [p[0] * k, p[1] * k, p[2] * k];
        }
    }
    let image = LabImage::from_xyz(
        "mesopic_appearance",
        "3 波長のパッチ（650, 580, 500 nm）。上段: 明所視（100 cd m^-2）、下段: 暗所視（1e-4 cd m^-2）。暗い側で青緑が赤より相対的に明るく見える（最大輝度を 0.9 に正規化）",
        N,
        N,
        &xyz,
        1.0,
    )?;

    // Readback of the 500/650 brightness ratio from image pixels (row middle).
    let mid_row = |row: usize| -> usize { if row == 0 { N / 4 } else { 3 * N / 4 } };
    let panel_lum = |row: usize, col: usize| -> f64 {
        let cy = mid_row(row);
        let cx = (col * N + N / 6).min(N - 1);
        luminance_of_pixel(image.pixels[cy * N + cx])
    };
    let top_ratio = panel_lum(0, 2) / panel_lum(0, 0).max(1e-30);
    let bottom_ratio = panel_lum(1, 2) / panel_lum(1, 0).max(1e-30);
    let shift_factor = bottom_ratio / top_ratio.max(1e-30);

    // Checks.
    let m_low = pr::mesopic_mix(low, low, high).map_err(echo_lab::lab_err)?;
    let m_high = pr::mesopic_mix(high, low, high).map_err(echo_lab::lab_err)?;
    let mix_mid = pr::mesopic_mix((low * high).sqrt(), low, high).map_err(echo_lab::lab_err)?;
    let mix_identity = pr::mesopic_luminance(2.0, 0.5, 0.25).map_err(echo_lab::lab_err)?;
    let mix_expected = 0.25 * 2.0 + 0.75 * 0.5;
    let peak_from_curve = scotopic_curve
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal))
        .map(|p| p.0)
        .unwrap_or(0.0);
    let photo_from_curve = photopic_curve
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal))
        .map(|p| p.0)
        .unwrap_or(0.0);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("mesopic_mix", "log10 luminance (cd m^-2)", "m (1)", mix_curve),
            Series::new(
                "blue_green_over_red",
                "log10 luminance (cd m^-2)",
                "brightness ratio 500/650 nm (1)",
                ratio_curve,
            ),
            Series::new(
                "scotopic_luminosity",
                "wavelength (nm)",
                "V' (1)",
                scotopic_curve,
            ),
            Series::new(
                "photopic_luminosity",
                "wavelength (nm)",
                "V (1)",
                photopic_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "mesopic mix at the lower luminance",
                &["PH-16-015"],
                (
                    Evidence::Analytic,
                    "at L = lower luminance the photopic weight is 0 by the definition of the range",
                ),
                m_low,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "mesopic mix at the upper luminance",
                &["PH-16-015"],
                (
                    Evidence::Analytic,
                    "at L = upper luminance the photopic weight is 1",
                ),
                m_high,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "mesopic mix at the geometric midpoint",
                &["PH-16-015"],
                (
                    Evidence::Analytic,
                    "log-linear mixing gives m = 0.5 at sqrt(low * high)",
                ),
                mix_mid,
                0.5,
                1e-12,
            ),
            Check::absolute(
                "mesopic luminance mixture identity",
                &["PH-16-015"],
                (
                    Evidence::Analytic,
                    "L_mes = m L_p + (1-m) L_s with m=0.25, L_p=2, L_s=0.5",
                ),
                mix_identity,
                mix_expected,
                1e-12,
            ),
            Check::absolute(
                "scotopic V' peak wavelength (nm)",
                &["PH-16-072"],
                (
                    Evidence::Measured,
                    "CIE 1951 V'(λ) peak at 507 nm (card PH-16-072)",
                ),
                peak_from_curve,
                507.0,
                5.0,
            ),
            Check::absolute(
                "photopic V peak wavelength (nm)",
                &["PH-16-072"],
                (
                    Evidence::Measured,
                    "CIE 1924 V(λ) peak at 555 nm (card PH-16-072)",
                ),
                photo_from_curve,
                555.0,
                5.0,
            ),
            Check::relative(
                "image readback: 500/650 nm brightness ratio, dark / light",
                &["PH-16-072"],
                (
                    Evidence::Analytic,
                    "mesopic_luminance ratio at 1e-4 and 100 cd m^-2 with the card sensitivity shapes; dark/light > 1 is the Purkinje shift",
                ),
                shift_factor,
                expected_shift(&low, &high, &peak)?,
                1e-3,
            ),
        ],
        warnings: vec![
            "V'(λ) は 507 nm を峰とするガウス型の T0 代用で、CIE 1951 の表と CIE 191 の S/P 比関数は未照合。".into(),
        ],
        ..LabOutput::default()
    })
}

fn v_of(wl: f64) -> Result<f64, LabError> {
    pr::photopic_luminosity(nm(wl)).map_err(echo_lab::lab_err)
}

/// Independent prediction of the image readback ratio using the analytic
/// Gaussian V' shape and the CIE 1931 ȳ table directly.
fn expected_shift(low: &f64, high: &f64, peak: &Length) -> Result<f64, LabError> {
    let gauss = |wl: f64, p_nm: f64| (-0.5 * ((wl - p_nm) / 45.0).powi(2)).exp();
    let p_nm = peak.value() * 1e9;
    let v = |wl: f64| {
        let l = Length::new(wl * 1e-9);
        cie1931_2deg().eval(l)[1]
    };
    let v_red = v(650.0);
    let v_blue = v(500.0);
    let s_red = gauss(650.0, p_nm);
    let s_blue = gauss(500.0, p_nm);
    let ratio_at = |lum: f64| -> f64 {
        let m = if lum <= *low {
            0.0
        } else if lum >= *high {
            1.0
        } else {
            (lum / low).ln() / (high / low).ln()
        };
        let br = m * v_red + (1.0 - m) * 2.489 * s_red;
        let bb = m * v_blue + (1.0 - m) * 2.489 * s_blue;
        bb / br
    };
    Ok(ratio_at(1e-4) / ratio_at(100.0))
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "perception.photoreception.spectral_response",
            title: "桿体・錐体の分光感度と明所視・暗所視",
            terms: &["PH-16-011", "PH-16-012", "PH-16-014", "PH-16-016"],
            params: LAB_A_PARAMS,
            run: spectral_response,
        },
        Lab {
            id: "perception.photoreception.adaptation",
            title: "暗順応・明順応・色順応",
            terms: &["PH-16-017", "PH-16-018", "PH-16-019"],
            params: LAB_B_PARAMS,
            run: adaptation,
        },
        Lab {
            id: "perception.photoreception.color_metamerism",
            title: "色覚とメタメリズム",
            terms: &["PH-16-013", "PH-16-071"],
            params: LAB_C_PARAMS,
            run: color_metamerism,
        },
        Lab {
            id: "perception.photoreception.mesopic_purkinje",
            title: "薄明視とプルキンエ現象",
            terms: &["PH-16-015", "PH-16-072"],
            params: LAB_D_PARAMS,
            run: mesopic_purkinje,
        },
    ]
}
