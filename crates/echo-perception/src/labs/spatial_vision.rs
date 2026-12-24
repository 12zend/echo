//! Phenomenon labs for spatial vision (T-0389).
//!
//! Terms: PH-16-020, PH-16-021, PH-16-025, PH-16-026, PH-16-027, PH-16-034,
//! PH-16-036, PH-16-037, PH-16-066, PH-16-067, PH-16-068, PH-16-069, PH-16-070

use core::f64::consts::PI;

use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::spatial_vision as sv;

const P_K: &str = "percept.contrast.inhibition_gain";
const P_SIGMA: &str = "percept.contrast.surround_sigma_deg";
const P_NASAL: &str = "percept.field.nasal_deg";
const P_TEMPORAL: &str = "percept.field.temporal_deg";
const P_E2: &str = "percept.field.e2_deg";
const P_BLUR0: &str = "percept.field.blur_sigma_deg";
const P_WEBER: &str = "percept.weber.k";
const P_GABOR_SIGMA: &str = "percept.cortex.gabor_sigma_deg";
const P_CORTEX_N: &str = "percept.cortex.contrast_exponent";
const P_CORTEX_SIGMA: &str = "percept.cortex.half_saturation_contrast";
const P_BOUMA: &str = "percept.crowding.bouma_b";
const P_MASK_T0: &str = "percept.masking.threshold_t0";
const P_MASK_WINDOW: &str = "percept.masking.backward_window";
const P_RETINEX_SIGMA: &str = "percept.constancy.surround_sigma_deg";
const P_ILLUSION_GAIN: &str = "percept.illusion.depth_gain";
const P_ILLUSION_ANGLE: &str = "percept.illusion.wing_angle_deg";
const P_BLIND_CX: &str = "percept.blindspot.center_deg";
const P_BLIND_W: &str = "percept.blindspot.width_deg";
const P_BLIND_H: &str = "percept.blindspot.height_deg";

const LAB_A_PARAMS: &[&str] = &[P_K, P_SIGMA];
const LAB_B_PARAMS: &[&str] = &[P_NASAL, P_TEMPORAL, P_E2, P_BLUR0, P_WEBER];
const LAB_C_PARAMS: &[&str] = &[
    P_GABOR_SIGMA,
    P_CORTEX_N,
    P_CORTEX_SIGMA,
    P_BOUMA,
    P_MASK_T0,
    P_MASK_WINDOW,
];
const LAB_D_PARAMS: &[&str] = &[
    P_RETINEX_SIGMA,
    P_ILLUSION_GAIN,
    P_ILLUSION_ANGLE,
    P_BLIND_CX,
    P_BLIND_W,
    P_BLIND_H,
];

fn luminance_of_pixel(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

fn gray_xyz(v: f64) -> [f64; 3] {
    [0.95047 * v, v, 1.08883 * v]
}

/// Standard normal CDF by Simpson integration (independent of model code).
fn normal_cdf(z: f64) -> f64 {
    if z.abs() > 9.0 {
        return if z > 0.0 { 1.0 } else { 0.0 };
    }
    let n = 2000usize;
    let h = z.abs() / n as f64;
    let density = |t: f64| (-0.5 * t * t).exp() / (2.0 * PI).sqrt();
    let mut acc = density(0.0) + density(z.abs());
    for i in 1..n {
        let t = i as f64 * h;
        acc += if i % 2 == 0 { 2.0 } else { 4.0 } * density(t);
    }
    let integral = acc * h / 3.0;
    if z >= 0.0 {
        0.5 + integral
    } else {
        0.5 - integral
    }
}

// ---------------------------------------------------------------------------
// Lab A: simultaneous contrast and Mach bands
// ---------------------------------------------------------------------------

fn contrast_mach(p: &ParamSet) -> Result<LabOutput, LabError> {
    let k = p.get_f64(P_K)?;
    let sigma_deg = p.get_f64(P_SIGMA)?;

    const N: usize = 128;
    let half_width_deg = 16.0;
    let deg_per_px = 2.0 * half_width_deg / N as f64;
    let sigma_px = sigma_deg / deg_per_px;

    // Scene: top half has two backgrounds (0.2 left, 0.8 right) with a 0.5
    // square in each; bottom half is a single 0.2 -> 0.8 luminance step.
    let mut scene = vec![0.0_f64; N * N];
    for y in 0..N {
        for x in 0..N {
            let lum = if y < N / 2 {
                let bg = if x < N / 2 { 0.2 } else { 0.8 };
                let in_patch = (24..40).contains(&x) || (88..104).contains(&x);
                if in_patch && (20..44).contains(&y) {
                    0.5
                } else {
                    bg
                }
            } else if x < N / 2 {
                0.2
            } else {
                0.8
            };
            scene[y * N + x] = lum;
        }
    }
    let log_scene: Vec<f64> = scene.iter().map(|v| v.ln()).collect();
    let perceived_log =
        sv::lateral_inhibition_2d(&log_scene, N, N, k, sigma_px).map_err(echo_lab::lab_err)?;
    let perceived: Vec<f64> = perceived_log.iter().map(|v| v.exp()).collect();
    let max_lum = perceived.iter().copied().fold(0.0_f64, f64::max).max(1e-12);
    let white_y = max_lum / 0.9;
    let xyz: Vec<[f64; 3]> = perceived.iter().map(|&v| gray_xyz(v)).collect();
    let image = LabImage::from_xyz(
        "contrast_mach",
        "上段: 暗い背景 (0.2, 左) と明るい背景 (0.8, 右) の上の同じ灰色 (0.5) の同時対比。下段: 0.2→0.8 の輝度階段のマッハバンド（知覚輝度、最大 0.9）",
        N,
        N,
        &xyz,
        white_y,
    )?;

    // Series: input step and Mach-band response.
    let step_in: Vec<f64> = (0..N).map(|x| if x < N / 2 { 0.2 } else { 0.8 }).collect();
    let mach =
        sv::mach_band_response(&step_in, k, 0.5 * sigma_px, sigma_px).map_err(echo_lab::lab_err)?;
    let step_series: Vec<(f64, f64)> = step_in
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64, v))
        .collect();
    let mach_series: Vec<(f64, f64)> = mach
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64, v))
        .collect();

    // Independent continuous convolution of a step with Gc - k Gs:
    // overshoot relative to far bright = (Ihi - Ilo) [k (1 - Phi_s) - (1 - Phi_c)].
    let i_lo = 0.2;
    let i_hi = 0.8;
    let expected_overshoot = |x: f64| -> f64 {
        let phi_c = normal_cdf(x / (0.5 * sigma_px));
        let phi_s = normal_cdf(x / sigma_px);
        (i_hi - i_lo) * (k * (1.0 - phi_s) - (1.0 - phi_c))
    };
    let idx = 65usize;
    let far = N - 10;
    let model_overshoot = mach[idx] - mach[far];
    let expected_over = expected_overshoot(idx as f64 - (N / 2 - 1) as f64);

    // Pixel readback of the Mach band in the perceived image (bottom row).
    let row = 96usize;
    let near_lum = luminance_of_pixel(image.pixels[row * N + 65]);
    let far_lum = luminance_of_pixel(image.pixels[row * N + far]);
    let image_ratio = near_lum / far_lum.max(1e-30);
    // In log-luminance lateral inhibition the log overshoot is
    // (k/(1-k)) ln(4) (1 - Phi_s(x/sigma)); read x = 65.5 - 63.5 = 2 px.
    let x_dist = 1.5;
    let log_over = (k / (1.0 - k)) * (i_hi / i_lo).ln() * (1.0 - normal_cdf(x_dist / sigma_px));
    let expected_image_ratio = log_over.exp();

    // Checks.
    let uniform = vec![0.5_f64.ln(); 64];
    let uniform_out = sv::lateral_inhibition(&uniform, k, sigma_px).map_err(echo_lab::lab_err)?;
    let uniform_err = uniform_out
        .iter()
        .map(|&v| (v - 0.5_f64.ln()).abs())
        .fold(0.0_f64, f64::max);
    let mach_uniform = sv::mach_band_response(&[0.5; 32], k, 0.5 * sigma_px, sigma_px)
        .map_err(echo_lab::lab_err)?;
    let far_ratio = mach_uniform[16] / (0.5 * (1.0 - k));

    let c_dark = sv::weber_contrast(0.5, 0.2).map_err(echo_lab::lab_err)?;
    let c_bright = sv::weber_contrast(0.5, 0.8).map_err(echo_lab::lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("luminance_step", "x (pixel)", "input luminance (1)", step_series),
            Series::new(
                "mach_response",
                "x (pixel)",
                "Mach response (luminance)",
                mach_series,
            ),
        ],
        checks: vec![
            Check::absolute(
                "Weber contrast C = (0.5-0.2)/0.2",
                &["PH-16-020", "PH-16-021"],
                (
                    Evidence::Analytic,
                    "card PH-16-020 numerical example: L_t=0.5, L_b=0.2 gives +1.50",
                ),
                c_dark,
                1.5,
                1e-12,
            ),
            Check::absolute(
                "Weber contrast C = (0.5-0.8)/0.8",
                &["PH-16-020", "PH-16-021"],
                (
                    Evidence::Analytic,
                    "card PH-16-020 numerical example: L_t=0.5, L_b=0.8 gives -0.375",
                ),
                c_bright,
                -0.375,
                1e-12,
            ),
            Check::absolute(
                "lateral inhibition leaves a uniform field unchanged",
                &["PH-16-020", "PH-16-021"],
                (
                    Evidence::Invariant,
                    "normalised DoG: R=(L-k G*L)/(1-k) and G has unit sum, so uniform L maps to L",
                ),
                uniform_err,
                0.0,
                1e-12,
            ),
            Check::relative(
                "Mach response on a uniform field equals (1-k) I",
                &["PH-16-067"],
                (
                    Evidence::Invariant,
                    "kernel Gc - k Gs has total weight 1-k",
                ),
                far_ratio,
                1.0,
                1e-9,
            ),
            Check::absolute(
                "Mach overshoot on bright side of step",
                &["PH-16-067"],
                (
                    Evidence::Convergence,
                    "continuous convolution of a step with Gc - k Gs evaluated by Simpson normal CDF, versus discrete convolution",
                ),
                model_overshoot,
                expected_over,
                0.01,
            ),
            Check::relative(
                "Mach band read from image pixels (bottom row near/far bright)",
                &["PH-16-067"],
                (
                    Evidence::Analytic,
                    "log-luminance response overshoot (k/(1-k)) ln(4) (1 - Phi_s(2 px / sigma)) gives the pixel luminance ratio",
                ),
                image_ratio,
                expected_image_ratio,
                0.03,
            ),
        ],
        warnings: vec![
            "側抑制の幅と強さはカードで未確認の代表値。同時対比は輝度のみの DoG で、色対比は含まない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab B: visual field, central/peripheral acuity and Weber-Fechner
// ---------------------------------------------------------------------------

fn visual_field_weber(p: &ParamSet) -> Result<LabOutput, LabError> {
    let nasal = p.get_f64(P_NASAL)?;
    let temporal = p.get_f64(P_TEMPORAL)?;
    let e2 = p.get_f64(P_E2)?;
    let blur0 = p.get_f64(P_BLUR0)?;
    let kw = p.get_f64(P_WEBER)?;

    // Field profile: number of eyes seeing each azimuth in degrees.
    let mut field_points = Vec::new();
    for step in 0..=120 {
        let az = -120.0 + 2.0 * step as f64;
        let left = (-temporal..=nasal).contains(&az);
        let right = (-nasal..=temporal).contains(&az);
        field_points.push((az, (left as i32 + right as i32) as f64));
    }
    let geom = sv::visual_field(nasal, temporal, nasal, temporal).map_err(echo_lab::lab_err)?;
    let geom_asym = sv::visual_field(55.0, 95.0, 60.0, 100.0).map_err(echo_lab::lab_err)?;

    let mut acuity_points = Vec::new();
    let mut blur_points = Vec::new();
    for step in 0..=60 {
        let ecc = step as f64;
        acuity_points.push((
            ecc,
            sv::relative_acuity(ecc, e2).map_err(echo_lab::lab_err)?,
        ));
        blur_points.push((
            ecc,
            sv::blur_sigma_deg(ecc, blur0, e2).map_err(echo_lab::lab_err)?,
        ));
    }

    let mut weber_points = Vec::new();
    for step in 0..=80 {
        let log_ratio = -2.0 + 0.05 * step as f64;
        let i = 10.0_f64.powf(log_ratio);
        weber_points.push((
            log_ratio,
            sv::weber_fechner(i, 1.0, kw).map_err(echo_lab::lab_err)?,
        ));
    }

    // Acuity image: central 10 deg x 10 deg checkerboard with eccentricity-
    // dependent blur. Pixels blend sharp and maximally blurred by E/(E+E2).
    const N: usize = 128;
    let half_field = 5.0_f64;
    let deg_per_px = 2.0 * half_field / N as f64;
    let max_ecc = (2.0 * half_field * half_field).sqrt();
    let sigma_max_deg = sv::blur_sigma_deg(max_ecc, blur0, e2).map_err(echo_lab::lab_err)?;
    let sigma_max_px = sigma_max_deg / deg_per_px;
    let period_deg = 0.5;
    let period_px = period_deg / deg_per_px;
    let mut sharp = vec![0.0_f64; N * N];
    for y in 0..N {
        for x in 0..N {
            let az = (2.0 * (x as f64 + 0.5) / N as f64 - 1.0) * half_field;
            let el = (2.0 * (y as f64 + 0.5) / N as f64 - 1.0) * half_field;
            let v = 0.5
                + 0.25 * (2.0 * PI * az / period_deg).cos() * (2.0 * PI * el / period_deg).cos();
            sharp[y * N + x] = v;
        }
    }
    let blurred = sv::gaussian_blur_2d(&sharp, N, N, sigma_max_px).map_err(echo_lab::lab_err)?;
    let mut displayed = vec![0.0_f64; N * N];
    for y in 0..N {
        for x in 0..N {
            let az = (2.0 * (x as f64 + 0.5) / N as f64 - 1.0) * half_field;
            let el = (2.0 * (y as f64 + 0.5) / N as f64 - 1.0) * half_field;
            let ecc = (az * az + el * el).sqrt();
            let alpha = ecc / (ecc + e2);
            displayed[y * N + x] = (1.0 - alpha) * sharp[y * N + x] + alpha * blurred[y * N + x];
        }
    }
    let xyz: Vec<[f64; 3]> = displayed.iter().map(|&v| gray_xyz(v)).collect();
    let image = LabImage::from_xyz(
        "acuity_field",
        "中心 10° 四方の視力テスト格子（周期 0.5°）。離心率 E に応じたぼけ σ(E)=σ0(1+E/E2) を明所視の輝度として表示（0–0.75）",
        N,
        N,
        &xyz,
        1.0,
    )?;

    let block_contrast = |image: &LabImage, cx: usize, cy: usize, half: usize| -> (f64, f64) {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        let mut ecc_sum = 0.0;
        let mut n = 0.0;
        for y in cy - half..cy + half {
            for x in cx - half..cx + half {
                let v = luminance_of_pixel(image.pixels[y * N + x]);
                lo = lo.min(v);
                hi = hi.max(v);
                let az = (2.0 * (x as f64 + 0.5) / N as f64 - 1.0) * half_field;
                let el = (2.0 * (y as f64 + 0.5) / N as f64 - 1.0) * half_field;
                ecc_sum += (az * az + el * el).sqrt();
                n += 1.0;
            }
        }
        (hi - lo, ecc_sum / n)
    };
    let (center_contrast, center_ecc) = block_contrast(&image, N / 2, N / 2, 12);
    let (periph_contrast, periph_ecc) = block_contrast(&image, N - 26, N - 26, 12);
    // Independent attenuation of the cosine checker by a Gaussian of width
    // sigma: exp(-4 pi^2 sigma^2 / T^2), blended with the sharp pattern.
    let expected_contrast = |ecc: f64| -> Result<f64, LabError> {
        let alpha = ecc / (ecc + e2);
        let sigma_px = sv::blur_sigma_deg(ecc, blur0, e2).map_err(echo_lab::lab_err)? / deg_per_px;
        let atten = (-4.0 * PI * PI * sigma_px * sigma_px / (period_px * period_px)).exp();
        Ok(0.5 * ((1.0 - alpha) + alpha * atten))
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "binocular_field_profile",
                "azimuth (deg)",
                "number of seeing eyes (1)",
                field_points,
            ),
            Series::new(
                "relative_acuity",
                "eccentricity (deg)",
                "A(E)/A(0) (1)",
                acuity_points,
            ),
            Series::new(
                "blur_sigma",
                "eccentricity (deg)",
                "blur sigma (deg)",
                blur_points,
            ),
            Series::new(
                "weber_fechner",
                "log10(I/I0)",
                "sensation (JND)",
                weber_points,
            ),
        ],
        checks: vec![
            Check::absolute(
                "monocular field width (deg)",
                &["PH-16-025"],
                (
                    Evidence::Analytic,
                    "theta_n + theta_t from the interval geometry",
                ),
                geom.left_width_deg,
                nasal + temporal,
                1e-12,
            ),
            Check::absolute(
                "binocular union width (deg)",
                &["PH-16-025"],
                (
                    Evidence::Analytic,
                    "symmetric field union = 2 max(theta_n, theta_t) = 2 theta_t",
                ),
                geom.union_width_deg,
                2.0 * nasal.max(temporal),
                1e-12,
            ),
            Check::absolute(
                "binocular overlap width (deg)",
                &["PH-16-025"],
                (
                    Evidence::Analytic,
                    "symmetric overlap = 2 min(theta_n, theta_t) = 2 theta_n",
                ),
                geom.overlap_width_deg,
                2.0 * nasal.min(temporal),
                1e-12,
            ),
            Check::absolute(
                "asymmetric binocular union width (deg)",
                &["PH-16-025"],
                (
                    Evidence::Analytic,
                    "card PH-16-025: union = max(nL,tR)+max(tL,nR) for (55,95) and (60,100)",
                ),
                geom_asym.union_width_deg,
                100.0 + 95.0,
                1e-12,
            ),
            Check::absolute(
                "relative acuity at E = E2",
                &["PH-16-026", "PH-16-027"],
                (
                    Evidence::Analytic,
                    "A(E2)/A(0) = 1/(1+1) = 0.5",
                ),
                sv::relative_acuity(e2, e2).map_err(echo_lab::lab_err)?,
                0.5,
                1e-12,
            ),
            Check::absolute(
                "peripheral blur at E = E2 (deg)",
                &["PH-16-026", "PH-16-027"],
                (
                    Evidence::Analytic,
                    "sigma(E2) = sigma_0 (1 + 1) = 2 sigma_0",
                ),
                sv::blur_sigma_deg(e2, blur0, e2).map_err(echo_lab::lab_err)?,
                2.0 * blur0,
                1e-12,
            ),
            Check::absolute(
                "Weber-Fechner step of one Weber ratio (JND)",
                &["PH-16-070"],
                (
                    Evidence::Analytic,
                    "S(I(1+k_w)) - S(I) = ln(1+k_w)/ln(1+k_w) = 1 JND",
                ),
                sv::weber_fechner(1.0 + kw, 1.0, kw).map_err(echo_lab::lab_err)?
                    - sv::weber_fechner(1.0, 1.0, kw).map_err(echo_lab::lab_err)?,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "image readback: central block contrast",
                &["PH-16-026"],
                (
                    Evidence::Analytic,
                    "Gaussian attenuation exp(-4 pi^2 sigma^2 / T^2) of the 0.5 deg checker, blended by E/(E+E2) at the block's mean eccentricity",
                ),
                center_contrast,
                expected_contrast(center_ecc)?,
                0.12,
            ),
            Check::absolute(
                "image readback: peripheral block contrast",
                &["PH-16-027"],
                (
                    Evidence::Analytic,
                    "same attenuation at the peripheral block's mean eccentricity; lower than the fovea",
                ),
                periph_contrast,
                expected_contrast(periph_ecc)?,
                0.12,
            ),
        ],
        warnings: vec![
            "E2 と中心窩のぼけはカードで未確認の目安。中心 10° の画像は視野全体 (約 200°) を示さない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab C: cortical orientation/contrast, crowding and masking
// ---------------------------------------------------------------------------

fn cortex_masking_crowding(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gabor_sigma_deg = p.get_f64(P_GABOR_SIGMA)?;
    let n = p.get_f64(P_CORTEX_N)?;
    let sig_c = p.get_f64(P_CORTEX_SIGMA)?;
    let b = p.get_f64(P_BOUMA)?;
    let t0 = p.get_f64(P_MASK_T0)?;
    let window = p.si_value(P_MASK_WINDOW)?;

    // Grating stimulus (48x48) oriented at 45 deg, period 8 px.
    const G: usize = 48;
    let stim_deg_per_px = 0.2;
    let gabor_sigma_px = gabor_sigma_deg / stim_deg_per_px;
    let lambda_px = 8.0_f64;
    let stim_theta = PI / 4.0;
    let mut grating = vec![0.0_f64; G * G];
    let c = (G - 1) as f64 / 2.0;
    for y in 0..G {
        for x in 0..G {
            let (s, co) = stim_theta.sin_cos();
            let along = (x as f64 - c) * co + (y as f64 - c) * s;
            let r2 = (x as f64 - c).powi(2) + (y as f64 - c).powi(2);
            let env = (-0.5 * r2 / 100.0).exp();
            grating[y * G + x] = 0.5 + 0.5 * env * (2.0 * PI * along / lambda_px).cos();
        }
    }
    let mut tuning = Vec::new();
    for step in 0..12 {
        let theta_deg = 15.0 * step as f64;
        let energy = sv::gabor_orientation_energy(
            &grating,
            G,
            G,
            theta_deg.to_radians(),
            lambda_px,
            gabor_sigma_px,
        )
        .map_err(echo_lab::lab_err)?;
        tuning.push((theta_deg, energy));
    }
    let peak_theta = tuning
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal))
        .map(|p| p.0)
        .unwrap_or(0.0);

    let mut contrast_curve = Vec::new();
    for step in 0..=50 {
        let c_val = step as f64 / 50.0;
        contrast_curve.push((
            c_val,
            sv::contrast_normalization(c_val, sig_c, n).map_err(echo_lab::lab_err)?,
        ));
    }

    let mut crowd_curve = Vec::new();
    for step in 0..=40 {
        let spacing = 0.25 * step as f64;
        crowd_curve.push((
            spacing,
            sv::crowding_index(spacing, 10.0, b).map_err(echo_lab::lab_err)?,
        ));
    }

    let mut mask_curve = Vec::new();
    for step in 0..=60 {
        let cm = 10.0_f64.powf(-3.0 + 0.05 * step as f64);
        mask_curve.push((
            cm.log10(),
            sv::masking_threshold(cm, t0, 0.1, 1.0).map_err(echo_lab::lab_err)?,
        ));
    }
    let mut window_curve = Vec::new();
    for step in 0..=60 {
        let dt = 0.01 * step as f64;
        window_curve.push((
            dt,
            sv::backward_mask_window(dt, window).map_err(echo_lab::lab_err)?,
        ));
    }

    // Image: 2x2 quadrants of target contrast.
    // TL unmasked target, TR contrast-masked target (same c_t, c_m=0.4).
    // BL uncrowded target (spacing 2 s_c), BR crowded (spacing 0.3 s_c).
    const N: usize = 128;
    let c_t = 0.2_f64;
    let c_m = 0.4_f64;
    let r_unmasked = sv::divisive_response(c_t, 0.0, sig_c, n, 1.0).map_err(echo_lab::lab_err)?;
    let r_masked = sv::divisive_response(c_t, c_m, sig_c, n, 1.0).map_err(echo_lab::lab_err)?;
    let vis_uncrowded = 1.0_f64;
    let vis_crowded = 0.3_f64;
    let quad = [
        [r_unmasked.min(1.0), r_masked.min(1.0)],
        [0.5 * vis_uncrowded, 0.5 * vis_crowded],
    ];
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    for y in 0..N {
        let row = if y < N / 2 { 0 } else { 1 };
        for x in 0..N {
            let col = if x < N / 2 { 0 } else { 1 };
            let lx = x % (N / 2);
            let ly = y % (N / 2);
            let in_target = (24..40).contains(&lx) && (24..40).contains(&ly);
            let lum = if in_target { quad[row][col] } else { 0.02 };
            xyz[y * N + x] = gray_xyz(lum);
        }
    }
    let image = LabImage::from_xyz(
        "masking_crowding",
        "2x2 のターゲット輝度。左上: マスクなし、右上: コントラストマスク (c_m=0.4)、左下: 非混雑、右下: 混雑 (間隔 0.3 s_c)。背景 0.02、白 = 1",
        N,
        N,
        &xyz,
        1.0,
    )?;
    let pixel_lum = |qx: usize, qy: usize| -> f64 {
        let cx = qx * (N / 2) + 32;
        let cy = qy * (N / 2) + 32;
        luminance_of_pixel(image.pixels[cy * N + cx])
    };
    let mask_ratio = pixel_lum(1, 0) / pixel_lum(0, 0).max(1e-30);
    let crowd_ratio = pixel_lum(1, 1) / pixel_lum(0, 1).max(1e-30);

    // Independent checks.
    let card_contrast = sv::contrast_normalization(0.2, 0.1, 2.0).map_err(echo_lab::lab_err)?;
    let sc = sv::crowding_critical_spacing(10.0, b).map_err(echo_lab::lab_err)?;
    let q = sv::crowding_index(0.3 * sc, 10.0, b).map_err(echo_lab::lab_err)?;
    let th0 = sv::masking_threshold(0.0, t0, 0.1, 1.0).map_err(echo_lab::lab_err)?;
    let th_step = sv::masking_threshold(0.4, t0, 0.1, 1.0).map_err(echo_lab::lab_err)? - th0;
    let bw = sv::backward_mask_window(window, window).map_err(echo_lab::lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "orientation_tuning",
                "filter orientation (deg)",
                "Gabor energy (1)",
                tuning,
            ),
            Series::new(
                "contrast_response",
                "contrast (1)",
                "normalised response (1)",
                contrast_curve,
            ),
            Series::new(
                "crowding_curve",
                "target spacing (deg)",
                "crowding index s/s_c (1)",
                crowd_curve,
            ),
            Series::new(
                "masking_threshold",
                "log10 mask contrast",
                "threshold contrast (1)",
                mask_curve,
            ),
            Series::new(
                "backward_window",
                "SOA (s)",
                "mask weight (1)",
                window_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "Gabor orientation peak (deg) for a 45 deg grating",
                &["PH-16-034"],
                (
                    Evidence::Analytic,
                    "orientation energy of a quadrature Gabor pair peaks at the stimulus orientation",
                ),
                peak_theta,
                45.0,
                10.0,
            ),
            Check::absolute(
                "contrast normalisation card example n=2, sigma=0.1, C=0.2",
                &["PH-16-034"],
                (
                    Evidence::Analytic,
                    "card PH-16-034: 0.04/(0.04+0.01) = 0.80",
                ),
                card_contrast,
                0.8,
                1e-12,
            ),
            Check::absolute(
                "Bouma critical spacing at e=10 deg (deg)",
                &["PH-16-068"],
                (
                    Evidence::Analytic,
                    "s_c = b e from the card PH-16-068 relation",
                ),
                sc,
                b * 10.0,
                1e-12,
            ),
            Check::absolute(
                "crowding index at spacing 0.3 s_c",
                &["PH-16-068"],
                (
                    Evidence::Analytic,
                    "q = s/s_c = 0.3",
                ),
                q,
                0.3,
                1e-12,
            ),
            Check::absolute(
                "unmasked threshold T(0) = T0",
                &["PH-16-069"],
                (
                    Evidence::Analytic,
                    "definition of the T0 threshold: no mask leaves T0",
                ),
                th0,
                t0,
                1e-12,
            ),
            Check::absolute(
                "threshold rise at c_m=0.4",
                &["PH-16-069"],
                (
                    Evidence::Analytic,
                    "T(0.4)-T(0) = T0 (0.4/0.1)^1 = 4 T0",
                ),
                th_step,
                4.0 * t0,
                1e-12,
            ),
            Check::absolute(
                "backward masking window at SOA = window",
                &["PH-16-069"],
                (
                    Evidence::Analytic,
                    "exp(-(dt/window)^2) at dt=window is exp(-1)",
                ),
                bw,
                (-1.0_f64).exp(),
                1e-12,
            ),
            Check::absolute(
                "image readback: masked/unmasked target ratio",
                &["PH-16-069"],
                (
                    Evidence::Analytic,
                    "ratio of divisive responses = sigma^q/(sigma^q+c_m^q) = 0.1/0.5 = 0.2",
                ),
                mask_ratio,
                sig_c / (sig_c + c_m),
                0.01,
            ),
            Check::absolute(
                "image readback: crowded/uncrowded target ratio",
                &["PH-16-068"],
                (
                    Evidence::Analytic,
                    "T0 visibility = min(1, s/s_c); spacing ratio 0.3 gives 0.3",
                ),
                crowd_ratio,
                0.3,
                0.01,
            ),
        ],
        warnings: vec![
            "ガボール受容野と割り算正規化の指数・飽和は単純な T0/T1 模型。クラウディングの画像は T0 の可視度 min(1,q) による演示。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab D: lightness constancy, Müller-Lyer illusion and blind-spot filling
// ---------------------------------------------------------------------------

fn constancy_illusion_blindspot(p: &ParamSet) -> Result<LabOutput, LabError> {
    let retinex_sigma_deg = p.get_f64(P_RETINEX_SIGMA)?;
    let illus_gain = p.get_f64(P_ILLUSION_GAIN)?;
    let illus_angle_deg = p.get_f64(P_ILLUSION_ANGLE)?;
    let blind_cx = p.get_f64(P_BLIND_CX)?;
    let blind_w = p.get_f64(P_BLIND_W)?;
    let blind_h = p.get_f64(P_BLIND_H)?;

    // Constancy scene: 128x128 image, top row raw luminance under an
    // exponential illumination gradient (1..10), bottom row Retinex lightness.
    const N: usize = 128;
    let field_half = 20.0_f64;
    let deg_per_px = 2.0 * field_half / N as f64;
    let retinex_sigma_px = retinex_sigma_deg / deg_per_px;
    let mut raw = vec![0.0_f64; N * N];
    for y in 0..N {
        for x in 0..N {
            let refl = if x < N / 2 { 0.8 } else { 0.2 };
            let illum = 10.0_f64.powf(x as f64 / (N - 1) as f64);
            raw[y * N + x] = refl * illum;
        }
    }
    let retinex = sv::retinex_lightness(&raw, N, N, retinex_sigma_px).map_err(echo_lab::lab_err)?;
    let raw_max = raw.iter().copied().fold(0.0_f64, f64::max).max(1e-12);
    // Display retinex as exp(L) normalised by its max.
    let r_exp: Vec<f64> = retinex.iter().map(|v| v.exp()).collect();
    let r_max = r_exp.iter().copied().fold(0.0_f64, f64::max).max(1e-12);
    // Build a single 128x128 image: top half raw, bottom half Retinex.
    let mut constancy_img_xyz = vec![[0.0; 3]; N * N];
    for y in 0..N {
        for x in 0..N {
            let v = if y < N / 2 {
                0.9 * raw[y * N + x] / raw_max
            } else {
                0.9 * r_exp[(y - N / 2) * N + x] / r_max
            };
            constancy_img_xyz[y * N + x] = gray_xyz(v);
        }
    }
    let constancy_image = LabImage::from_xyz(
        "lightness_constancy",
        "上段: 照度勾配 1–10 の下の反射率 0.8 (左) と 0.2 (右) の網膜像。下段: 単一スケール Retinex の明るさ（相対輝度、最大 0.9）",
        N,
        N,
        &constancy_img_xyz,
        1.0,
    )?;

    // Pixel readback across the reflectance edge in the Retinex row (x=63|64):
    // the illumination changes smoothly there while the reflectance steps 4x.
    let bottom_left = luminance_of_pixel(constancy_image.pixels[(3 * N / 4) * N + (N / 2 - 1)]);
    let bottom_right = luminance_of_pixel(constancy_image.pixels[(3 * N / 4) * N + (N / 2)]);
    let bottom_ratio = bottom_left / bottom_right.max(1e-30);

    // Retinex illumination invariance: L(I) - L(10 I) = 0 exactly.
    let scaled: Vec<f64> = raw.iter().map(|v| v * 10.0).collect();
    let retinex_scaled =
        sv::retinex_lightness(&scaled, N, N, retinex_sigma_px).map_err(echo_lab::lab_err)?;
    let invariance_err = retinex
        .iter()
        .zip(retinex_scaled.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    // Illusion curves.
    let mut illusion_curve = Vec::new();
    for step in 0..=32 {
        let angle = 10.0 + 5.0 * step as f64;
        let q = sv::mueller_lyer_perceived_length(10.0, angle.to_radians(), illus_gain)
            .map_err(echo_lab::lab_err)?;
        let a = sv::illusion_amount(q, 10.0).map_err(echo_lab::lab_err)?;
        illusion_curve.push((angle, a));
    }
    let q_cfg = sv::mueller_lyer_perceived_length(10.0, illus_angle_deg.to_radians(), illus_gain)
        .map_err(echo_lab::lab_err)?;
    let q_opp =
        sv::mueller_lyer_perceived_length(10.0, PI - illus_angle_deg.to_radians(), illus_gain)
            .map_err(echo_lab::lab_err)?;
    let configured_series = vec![(0.0, q_cfg), (1.0, q_opp)];

    // Blind-spot image: top half physical mask, bottom half filled perception.
    let mut blind_xyz = vec![[0.0_f64; 3]; N * N];
    let hw = 25.0_f64;
    let hh = 12.0_f64;
    let bg = 0.8_f64;
    let scene = vec![bg; N * (N / 2)];
    let filled = sv::fill_blind_spot(
        &scene,
        N,
        N / 2,
        blind_cx,
        0.0,
        0.5 * blind_w,
        0.5 * blind_h,
        0.5,
        hw,
        hh,
    )
    .map_err(echo_lab::lab_err)?;
    for y in 0..(N / 2) {
        for x in 0..N {
            let x_deg = (2.0 * (x as f64 + 0.5) / N as f64 - 1.0) * hw;
            let y_deg = (2.0 * (y as f64 + 0.5) / (N / 2) as f64 - 1.0) * hh;
            let w = sv::blind_spot_weight(
                x_deg,
                y_deg,
                blind_cx,
                0.0,
                0.5 * blind_w,
                0.5 * blind_h,
                0.5,
            )
            .map_err(echo_lab::lab_err)?;
            let top = bg * (1.0 - w);
            blind_xyz[y * N + x] = gray_xyz(top);
            let bottom = filled[y * N + x];
            blind_xyz[(y + N / 2) * N + x] = gray_xyz(bottom);
        }
    }
    let blind_image = LabImage::from_xyz(
        "blind_spot",
        "上段: 盲点の物理マスク（楕円の中心 = 耳側 15°、背景輝度 0.8）。下段: 周囲の平均による補完後の知覚（同じく最大 0.8）",
        N,
        N,
        &blind_xyz,
        1.0,
    )?;
    let blind_col = |x_deg: f64| -> usize {
        (((x_deg / hw + 1.0) * 0.5 * N as f64).floor() as isize).clamp(0, N as isize - 1) as usize
    };
    let bx = blind_col(blind_cx);
    let by_top = N / 4;
    let by_bottom = 3 * N / 4;
    let phys_center = luminance_of_pixel(blind_image.pixels[by_top * N + bx]);
    let filled_center = luminance_of_pixel(blind_image.pixels[by_bottom * N + bx]);

    let w_center = sv::blind_spot_weight(
        blind_cx,
        0.0,
        blind_cx,
        0.0,
        0.5 * blind_w,
        0.5 * blind_h,
        0.5,
    )
    .map_err(echo_lab::lab_err)?;
    let w_outside = sv::blind_spot_weight(
        blind_cx + blind_w,
        0.0,
        blind_cx,
        0.0,
        0.5 * blind_w,
        0.5 * blind_h,
        0.5,
    )
    .map_err(echo_lab::lab_err)?;

    let card_illusion = sv::illusion_amount(12.0, 10.0).map_err(echo_lab::lab_err)?;
    let opposite_sum = (q_cfg - 10.0) / 10.0 + (q_opp - 10.0) / 10.0;

    Ok(LabOutput {
        images: vec![constancy_image, blind_image],
        series: vec![
            Series::new(
                "illusion_curve",
                "wing angle (deg)",
                "illusion amount A (1)",
                illusion_curve,
            ),
            Series::new(
                "illusion_configured",
                "pair (0=configured, 1=opposite)",
                "perceived length (cm)",
                configured_series,
            ),
        ],
        checks: vec![
            Check::absolute(
                "Retinex invariance under 10x illumination",
                &["PH-16-036"],
                (
                    Evidence::Analytic,
                    "L=log I - log(G*I) is unchanged when I is multiplied by a constant 10 (log 10 cancels)",
                ),
                invariance_err,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "illusion amount A = (12-10)/10",
                &["PH-16-037"],
                (
                    Evidence::Analytic,
                    "card PH-16-037 definition example A = (Q-P)/P",
                ),
                card_illusion,
                0.2,
                1e-12,
            ),
            Check::absolute(
                "Müller-Lyer symmetry A(alpha) + A(pi-alpha) = 0",
                &["PH-16-037"],
                (
                    Evidence::Invariant,
                    "cos(pi-alpha) = -cos(alpha), so the depth-cue model gives opposite signed errors",
                ),
                opposite_sum,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "blind-spot centre weight",
                &["PH-16-066"],
                (
                    Evidence::Analytic,
                    "T0 mask has weight 1 at the centre of the blind spot",
                ),
                w_center,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "blind-spot weight outside the ellipse",
                &["PH-16-066"],
                (
                    Evidence::Analytic,
                    "T0 mask is 0 outside the blind spot (at one half-width from the centre)",
                ),
                w_outside,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "image readback: physical blind-spot centre is dark",
                &["PH-16-066"],
                (
                    Evidence::Invariant,
                    "physical mask sets the blind-spot interior to 0",
                ),
                phys_center,
                0.0,
                1e-4,
            ),
            Check::absolute(
                "image readback: filled blind-spot centre equals the background 0.8",
                &["PH-16-066"],
                (
                    Evidence::Analytic,
                    "ring average of the constant 0.8 surround fills the blind spot",
                ),
                filled_center,
                bg,
                0.02,
            ),
            Check::absolute(
                "image readback: Retinex ratio across the reflectance edge (x=63|64)",
                &["PH-16-036"],
                (
                    Evidence::Analytic,
                    "adjacent pixels share nearly the same surround average, so Retinex keeps the local luminance ratio (0.8/0.2) * 10^(-1/127) = 3.93",
                ),
                bottom_ratio,
                4.0 * 10.0_f64.powf(-1.0 / (N - 1) as f64),
                0.25,
            ),
        ],
        warnings: vec![
            "Retinex は単一スケールの T1 近似、照明勾配と反射率の分離は完全ではない。錯視は T1 奥行き手がかりの現象論。".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "perception.spatial_vision.contrast_mach",
            title: "同時対比とマッハバンド",
            terms: &["PH-16-020", "PH-16-021", "PH-16-067"],
            params: LAB_A_PARAMS,
            run: contrast_mach,
        },
        Lab {
            id: "perception.spatial_vision.visual_field_weber",
            title: "視野・中心視・周辺視・ウェーバー則",
            terms: &["PH-16-025", "PH-16-026", "PH-16-027", "PH-16-070"],
            params: LAB_B_PARAMS,
            run: visual_field_weber,
        },
        Lab {
            id: "perception.spatial_vision.cortex_masking_crowding",
            title: "視覚野処理・クラウディング・マスキング",
            terms: &["PH-16-034", "PH-16-068", "PH-16-069"],
            params: LAB_C_PARAMS,
            run: cortex_masking_crowding,
        },
        Lab {
            id: "perception.spatial_vision.constancy_illusion_blindspot",
            title: "明るさの恒常性・錯視・盲点の補完",
            terms: &["PH-16-036", "PH-16-037", "PH-16-066"],
            params: LAB_D_PARAMS,
            run: constancy_illusion_blindspot,
        },
    ]
}
