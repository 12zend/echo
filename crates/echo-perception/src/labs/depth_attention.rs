//! Phenomenon labs for depth, attention and multisensory perception (T-0391).
//!
//! Terms: PH-16-028, PH-16-029, PH-16-030, PH-16-035, PH-16-063, PH-16-064,
//! PH-16-058, PH-16-059, PH-16-076, PH-16-077

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_lab::{Check, Evidence, ImageKind, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::depth_attention as da;

const P_IPD: &str = "percept.depth.ipd";
const P_DISPARITY_MIN: &str = "percept.depth.disparity_min";
const P_PARALLAX_GAIN: &str = "percept.motion_parallax.gain.scale";
const P_STEREO_RELIABILITY: &str = "percept.depth.stereo_reliability.scale";
const P_ATTENTION_GAIN: &str = "percept.attention.gain.scale";
const P_ATTENTION_CAPACITY: &str = "percept.attention.capacity.scale";
const P_ATTENTION_LOAD: &str = "percept.attention.load.scale";
const P_VISUAL_SIGMA: &str = "percept.multisensory.visual_sigma.scale";
const P_VISUAL_INFLUENCE: &str = "percept.multisensory.visual_influence.scale";
const P_SYNESTHESIA_MODE: &str = "percept.synesthesia.mode";

const DEPTH_PARAMS: &[&str] = &[
    P_IPD,
    P_DISPARITY_MIN,
    P_PARALLAX_GAIN,
    P_STEREO_RELIABILITY,
];
const ATTENTION_PARAMS: &[&str] = &[P_ATTENTION_GAIN, P_ATTENTION_CAPACITY, P_ATTENTION_LOAD];
const MULTISENSORY_PARAMS: &[&str] = &[P_VISUAL_SIGMA, P_VISUAL_INFLUENCE];
const SYNAESTHESIA_PARAMS: &[&str] = &[P_SYNESTHESIA_MODE];

fn m(value: f64) -> Length {
    Length::new(value)
}

fn luminance(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

/// Standard normal sample from two uniforms (Box-Muller).
fn gaussian(rng: &Rng, pixel: u32, index: u32) -> f64 {
    let u1 = rng.uniform_f64(pixel, index, 0).max(1e-300);
    let u2 = rng.uniform_f64(pixel, index, 1);
    (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
}

// ---------------------------------------------------------------------------
// Lab 1: binocular stereopsis, motion parallax and cue integration
// ---------------------------------------------------------------------------

fn disparity_scene(width: usize, height: usize, ipd: Length) -> Result<Vec<f64>, LabError> {
    let fixation = m(5.0);
    let mut field = vec![0.0; width * height];
    for y in 0..height {
        for x in 0..width {
            let depth = if (20..50).contains(&x) && (20..50).contains(&y) {
                1.5
            } else if (80..110).contains(&x) && (80..110).contains(&y) {
                4.0
            } else {
                2.5
            };
            let eta = da::binocular_disparity(fixation, m(depth), ipd)?;
            field[y * width + x] = eta.abs() * da::ARCSEC_PER_RAD / 60.0;
        }
    }
    Ok(field)
}

fn depth_cues(p: &ParamSet) -> Result<LabOutput, LabError> {
    let ipd = m(p.si_value(P_IPD)?);
    let eta_min = p.si_value(P_DISPARITY_MIN)?;
    let gain = p.get_f64(P_PARALLAX_GAIN)?;
    let reliability = p.get_f64(P_STEREO_RELIABILITY)?;

    // Series: disparity and threshold against target distance.
    let fixation = m(1.0);
    let mut disparity_curve = Vec::new();
    let mut threshold_curve = Vec::new();
    let mut parallax_curve = Vec::new();
    let mut integrated_curve = Vec::new();
    for step in 0..=60 {
        let distance = 0.2 + 0.08 * step as f64;
        let eta = da::binocular_disparity(fixation, m(distance), ipd)?;
        disparity_curve.push((distance, eta * da::ARCSEC_PER_RAD / 60.0));
        let threshold = da::depth_threshold(m(distance), ipd, eta_min)?;
        threshold_curve.push((distance, threshold.value() * 1e3));
        let shear = gain * da::motion_parallax_exact(m(0.01), m(distance), m(1.0))?;
        parallax_curve.push((distance, shear));
        let stereo_sigma = 0.05 * distance / reliability.max(1e-12);
        let stereo = da::Cue {
            value: distance,
            sigma: stereo_sigma,
        };
        let motion = da::Cue {
            value: 1.03 * distance,
            sigma: 0.10 * distance,
        };
        let (estimate, _) = da::integrate_cues(&[stereo, motion])?;
        integrated_curve.push((distance, estimate));
    }

    // Diagnostic image of a synthetic scene's binocular disparity (arcmin).
    const N: usize = 128;
    let field = disparity_scene(N, N, ipd)?;
    let image = LabImage::false_color(
        "disparity_map",
        "両眼視差の大きさ（arcmin、0–150。中央上寄りの近景と右下の遠景、背景は 2.5 m、注視点 5 m）",
        N,
        N,
        &field,
        (0.0, 150.0),
    )?;
    let region_mean = |x0: usize, x1: usize, y0: usize, y1: usize| -> f64 {
        let mut acc = 0.0;
        let mut count = 0.0;
        for y in y0..y1 {
            for x in x0..x1 {
                acc += luminance(image.pixels[y * N + x]);
                count += 1.0;
            }
        }
        acc / count
    };
    let near_lum = region_mean(26, 44, 26, 44);
    let far_lum = region_mean(86, 104, 86, 104);

    // Card PH-16-028 numerical example: I = 0.065 m, d = 1.01 m, D = 1 m.
    let ipd_card = m(0.065);
    let exact_card = da::binocular_disparity(m(1.0), m(1.01), ipd_card)? * da::ARCSEC_PER_RAD;
    let small_card = da::binocular_disparity_small(m(1.0), m(1.01), ipd_card)?;
    let near = da::binocular_disparity(m(1.0), m(0.99), ipd_card)?;
    let far = da::binocular_disparity(m(1.0), m(1.01), ipd_card)?;
    let sign_flip = if near < 0.0 && far > 0.0 { 1.0 } else { 0.0 };

    // Card PH-16-028 depth threshold examples at eta_min = 10 arcsec.
    let eta10 = 10.0 / da::ARCSEC_PER_RAD;
    let threshold_1m = da::depth_threshold(m(1.0), ipd_card, eta10)?.value();
    let threshold_2m = da::depth_threshold(m(2.0), ipd_card, eta10)?.value();
    let threshold_4m = da::depth_threshold(m(4.0), ipd_card, eta10)?.value();
    let scaling_ratio = threshold_2m / threshold_1m;

    // Card PH-16-029 numerical example: dx = 1 cm, d = 2 m, D = 1 m.
    let parallax_card = da::motion_parallax_exact(m(0.01), m(2.0), m(1.0))?;
    let parallax_small = da::motion_parallax_small(m(0.01), m(2.0), m(1.0))?;
    let fixation_zero = da::motion_parallax_exact(m(0.01), m(1.0), m(1.0))?;
    let near_shear = da::motion_parallax_exact(m(0.01), m(0.5), m(1.0))?;
    let far_shear = da::motion_parallax_exact(m(0.01), m(2.0), m(1.0))?;
    let near_faster = if near_shear > far_shear { 1.0 } else { 0.0 };

    // Card PH-16-030 numerical example: sigma_1 = 1 cm, sigma_2 = 2 cm.
    let (mean_card, sigma_card) = da::integrate_cues(&[
        da::Cue {
            value: 1.0,
            sigma: 0.01,
        },
        da::Cue {
            value: 2.0,
            sigma: 0.02,
        },
    ])?;
    let w1 = (mean_card - 2.0) / (1.0 - 2.0);
    let sigma_below_single = if sigma_card < 0.01 { 1.0 } else { 0.0 };
    // Disabling the stereo cue leaves the monocular estimate.
    let (mono_mean, _) = da::integrate_cues(&[
        da::stereo_cue(0.0, 0.01, 0.0)?,
        da::Cue {
            value: 2.0,
            sigma: 0.02,
        },
    ])?;

    // Independent Monte Carlo check of the integrated variance (50k draws).
    let rng = Rng::new(17, 0);
    const N_MC: u32 = 50_000;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for i in 0..N_MC {
        let s1 = 1.0 + 0.01 * gaussian(&rng, i, 2);
        let s2 = 2.0 + 0.02 * gaussian(&rng, i, 3);
        let (s, _) = da::integrate_cues(&[
            da::Cue {
                value: s1,
                sigma: 0.01,
            },
            da::Cue {
                value: s2,
                sigma: 0.02,
            },
        ])?;
        sum += s;
        sum_sq += s * s;
    }
    let n = f64::from(N_MC);
    let mc_mean = sum / n;
    let mc_var = (sum_sq / n - mc_mean * mc_mean).max(0.0);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "disparity_vs_distance",
                "target distance (m)",
                "disparity (arcmin)",
                disparity_curve,
            ),
            Series::new(
                "depth_threshold_vs_distance",
                "target distance (m)",
                "threshold (mm)",
                threshold_curve,
            ),
            Series::new(
                "motion_parallax_vs_distance",
                "target distance (m)",
                "observed shear (rad)",
                parallax_curve,
            ),
            Series::new(
                "integrated_depth",
                "target distance (m)",
                "integrated estimate (m)",
                integrated_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "exact disparity at d=1.01 m, D=1 m (arcsec)",
                &["PH-16-028"],
                (
                    Evidence::Analytic,
                    "card PH-16-028 numerical example: exact eta = alpha(1)-alpha(1.01) = 132.6 arcsec",
                ),
                exact_card,
                132.6,
                1.4,
            ),
            Check::relative(
                "small-angle disparity at d=1.01 m, D=1 m (rad)",
                &["PH-16-028"],
                (
                    Evidence::Analytic,
                    "card PH-16-028 numerical example: I*Delta d/d^2 = 6.50e-4 rad",
                ),
                small_card,
                6.50e-4,
                0.01,
            ),
            Check::absolute(
                "disparity sign flips across the fixation plane",
                &["PH-16-028"],
                (
                    Evidence::Analytic,
                    "card PH-16-028: eta = alpha(D)-alpha(d) is negative for a nearer target (crossed) and positive beyond fixation",
                ),
                sign_flip,
                1.0,
                0.0,
            ),
            Check::absolute(
                "depth threshold at 1 m, eta_min=10 arcsec (mm)",
                &["PH-16-028"],
                (
                    Evidence::Measured,
                    "card PH-16-028 numerical example: 0.75 mm (unverified card calculation)",
                ),
                threshold_1m * 1e3,
                0.75,
                0.01,
            ),
            Check::absolute(
                "depth threshold at 2 m, eta_min=10 arcsec (mm)",
                &["PH-16-028"],
                (
                    Evidence::Measured,
                    "card PH-16-028 numerical example: 2.98 mm (unverified card calculation)",
                ),
                threshold_2m * 1e3,
                2.98,
                0.03,
            ),
            Check::absolute(
                "depth threshold at 4 m, eta_min=10 arcsec (mm)",
                &["PH-16-028"],
                (
                    Evidence::Measured,
                    "card PH-16-028 numerical example: 11.9 mm (unverified card calculation)",
                ),
                threshold_4m * 1e3,
                11.9,
                0.12,
            ),
            Check::relative(
                "depth threshold scales as d^2 (ratio at 2 m / 1 m)",
                &["PH-16-028"],
                (
                    Evidence::Invariant,
                    "T1 relation Delta d_min = eta_min d^2 / I gives a factor 4",
                ),
                scaling_ratio,
                4.0,
                1e-12,
            ),
            Check::relative(
                "motion parallax at dx=1 cm, d=2 m, D=1 m (rad)",
                &["PH-16-029"],
                (
                    Evidence::Analytic,
                    "card PH-16-029 numerical example: |Delta theta| = 0.2865 deg = 0.005000 rad",
                ),
                parallax_card.abs(),
                0.2865_f64.to_radians(),
                0.01,
            ),
            Check::relative(
                "small-translation parallax matches the exact shear",
                &["PH-16-029"],
                (
                    Evidence::Convergence,
                    "small-angle approximation error is O((dx/d)^2); at dx/d=0.005 relative error < 1e-4",
                ),
                parallax_small,
                parallax_card,
                1e-3,
            ),
            Check::absolute(
                "motion parallax of the fixation point is zero",
                &["PH-16-029"],
                (
                    Evidence::Analytic,
                    "when d = D the two arctan terms cancel exactly",
                ),
                fixation_zero,
                0.0,
                1e-15,
            ),
            Check::absolute(
                "nearer targets flow faster than farther targets",
                &["PH-16-029"],
                (
                    Evidence::Invariant,
                    "d(atan(1/d))/dd decreases with d for positive lateral translation",
                ),
                near_faster,
                1.0,
                0.0,
            ),
            Check::absolute(
                "combined variance is below every single cue variance",
                &["PH-16-030"],
                (
                    Evidence::Invariant,
                    "1/sigma^2 = sum 1/sigma_i^2 > max(1/sigma_i^2)",
                ),
                sigma_below_single,
                1.0,
                0.0,
            ),
            Check::relative(
                "cue weight w1 for sigma 1 cm and 2 cm",
                &["PH-16-030"],
                (
                    Evidence::Analytic,
                    "card PH-16-030 numerical example: w1 = (1/1^2)/(1/1^2+1/2^2) = 0.8",
                ),
                w1,
                0.8,
                1e-12,
            ),
            Check::relative(
                "integrated cue standard deviation (m)",
                &["PH-16-030"],
                (
                    Evidence::Analytic,
                    "card PH-16-030 numerical example: sqrt(0.8) cm = 0.00894427191 m",
                ),
                sigma_card,
                0.008_944_271_909_999_16,
                1e-9,
            ),
            Check::absolute(
                "disabled stereo cue falls back to monocular estimate",
                &["PH-16-030"],
                (
                    Evidence::Invariant,
                    "a cue with infinite sigma has zero precision, leaving the finite cue",
                ),
                mono_mean,
                2.0,
                1e-12,
            ),
            Check::relative(
                "Monte Carlo integrated mean vs analytic (50k draws)",
                &["PH-16-030"],
                (
                    Evidence::Convergence,
                    "independent Box-Muller draws of the two cues; analytic mean 1.2",
                ),
                mc_mean,
                1.2,
                2e-4,
            ),
            Check::relative(
                "Monte Carlo integrated variance vs analytic",
                &["PH-16-030"],
                (
                    Evidence::Convergence,
                    "sample variance of 50k integrated draws vs 1/(10000+2500) = 8e-5 m^2",
                ),
                mc_var,
                8e-5,
                0.03,
            ),
            Check::absolute(
                "disparity image readback: near patch brighter than far patch",
                &["PH-16-028"],
                (
                    Evidence::Invariant,
                    "diagnostic false-colour lightness increases with disparity; near patch must be brighter than far patch",
                ),
                if near_lum > far_lum { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
        ],
        warnings: vec![
            "視覚的奥行きの手掛かりの分散と運動視差の利得は T0 の仮定値で、心理物理の測定値とは未照合。".into(),
            "false_color 画像は両眼視差の診断表示で、物理の色ではない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: saliency, change blindness and inattentional blindness
// ---------------------------------------------------------------------------

const SCENE_SIZE: usize = 128;
const TARGET_X: usize = 30;
const TARGET_Y: usize = 40;
const DISTRACTOR_X: usize = 95;
const DISTRACTOR_Y: usize = 92;

fn feature_scene() -> Vec<f64> {
    // Dark background with an isolated bright point and a dimmer spot.
    let mut map = vec![0.15; SCENE_SIZE * SCENE_SIZE];
    map[TARGET_Y * SCENE_SIZE + TARGET_X] = 1.0;
    map[DISTRACTOR_Y * SCENE_SIZE + DISTRACTOR_X] = 0.45;
    map
}

fn attention_awareness(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gain_scale = p.get_f64(P_ATTENTION_GAIN)?;
    let capacity_scale = p.get_f64(P_ATTENTION_CAPACITY)?;
    let load_scale = p.get_f64(P_ATTENTION_LOAD)?;

    // Saliency of the synthetic scene.
    const SIGMA_C: f64 = 1.2;
    const SIGMA_S: f64 = 4.5;
    let feature = feature_scene();
    let center_surround = da::center_surround(&feature, SCENE_SIZE, SCENE_SIZE, SIGMA_C, SIGMA_S)?;
    let saliency = da::saliency_sum(&[center_surround.clone(), center_surround], &[0.5, 0.5])?;
    let gain_map = da::attention_gain(&saliency, gain_scale)?;

    // Profile along the target row.
    let profile: Vec<(f64, f64)> = (0..SCENE_SIZE)
        .map(|x| (x as f64, saliency[TARGET_Y * SCENE_SIZE + x]))
        .collect();
    let feature_profile: Vec<(f64, f64)> = (0..SCENE_SIZE)
        .map(|x| (x as f64, feature[TARGET_Y * SCENE_SIZE + x]))
        .collect();

    // Diagnostic attention-gain image (1..=3).
    let image = LabImage::false_color(
        "attention_gain",
        "注意の利得 G = 1 + scale * S（無次元、1.0–3.0。明るい点が顕著性のピーク）",
        SCENE_SIZE,
        SCENE_SIZE,
        &gain_map,
        (1.0, 3.0),
    )?;
    // Read back the brightest pixel of the rendered gain image.
    let mut peak_ix = 0usize;
    let mut peak_lum = -1.0;
    for (ix, px) in image.pixels.iter().enumerate() {
        let lum = luminance(*px);
        if lum > peak_lum {
            peak_lum = lum;
            peak_ix = ix;
        }
    }
    let peak_x = peak_ix % SCENE_SIZE;
    let peak_y = peak_ix / SCENE_SIZE;
    let peak_error = ((peak_x as f64 - TARGET_X as f64).powi(2)
        + (peak_y as f64 - TARGET_Y as f64).powi(2))
    .sqrt();

    let s_max = saliency.iter().copied().fold(0.0_f64, f64::max);
    let s_min = saliency.iter().copied().fold(f64::INFINITY, f64::min);
    let s_target = saliency[TARGET_Y * SCENE_SIZE + TARGET_X];
    let s_corner = saliency[0];
    let target_dominates = if s_target > 5.0 * s_corner.max(1e-12) {
        1.0
    } else {
        0.0
    };
    // A uniform feature map must produce zero saliency.
    let flat = vec![0.5; 32 * 32];
    let flat_cs = da::center_surround(&flat, 32, 32, 1.2, 4.5)?;
    let flat_max = flat_cs.iter().copied().fold(0.0_f64, f64::max);

    // Change blindness (PH-16-063).
    let capacity = 4.0 * capacity_scale;
    let p_n4 = da::change_detection_probability(4, capacity, 0.5)?;
    let p_n8 = da::change_detection_probability(8, capacity, 0.5)?;
    let p_n16 = da::change_detection_probability(16, capacity, 0.5)?;
    let monotonic_n = if p_n4 >= p_n8 && p_n8 >= p_n16 {
        1.0
    } else {
        0.0
    };
    let p_full = da::change_detection_probability(3, 3.0, 0.0)?;
    let p_zero = da::change_detection_probability(8, 0.0, 0.5)?;
    let p_delta_small = da::change_detection_probability(8, capacity, 0.1)?;
    let p_delta_large = da::change_detection_probability(8, capacity, 1.0)?;
    let monotonic_delta = if p_delta_large > p_delta_small {
        1.0
    } else {
        0.0
    };
    let p_limit = da::change_detection_probability(8, capacity, 100.0)?;
    let limit_expected = capacity / 8.0;
    let p_small_ratio =
        da::change_detection_probability(8, capacity, 1e-4)? / (capacity / 8.0 * 1e-4 / 0.2);

    let mut change_curve = Vec::new();
    for n in 1..=16 {
        change_curve.push((
            n as f64,
            da::change_detection_probability(n, capacity, 0.5)?,
        ));
    }

    // Inattentional blindness (PH-16-064).
    const P_ATTENDED: f64 = 0.95;
    const P_UNATTENDED0: f64 = 0.50;
    const BETA_BASE: f64 = 0.2;
    let beta = BETA_BASE * load_scale;
    let attended =
        da::inattentional_detection_probability(true, 5.0, P_ATTENDED, P_UNATTENDED0, beta)?;
    let unattended_l0 =
        da::inattentional_detection_probability(false, 0.0, P_ATTENDED, P_UNATTENDED0, beta)?;
    let unattended_l1 =
        da::inattentional_detection_probability(false, 1.0, P_ATTENDED, P_UNATTENDED0, beta)?;
    let unattended_l5 =
        da::inattentional_detection_probability(false, 5.0, P_ATTENDED, P_UNATTENDED0, beta)?;
    let load_decreases = if unattended_l5 < unattended_l1 {
        1.0
    } else {
        0.0
    };
    let load_ratio = unattended_l5 / unattended_l1.max(1e-30);
    let load_ratio_expected = (-beta * 4.0).exp();
    let mut load_curve = Vec::new();
    for step in 0..=40 {
        let load = 5.0 * step as f64 / 40.0;
        load_curve.push((
            load,
            da::inattentional_detection_probability(false, load, P_ATTENDED, P_UNATTENDED0, beta)?,
        ));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "saliency_profile",
                "x (pixel)",
                "saliency (1)",
                profile,
            ),
            Series::new(
                "feature_profile",
                "x (pixel)",
                "luminance feature (1)",
                feature_profile,
            ),
            Series::new(
                "change_detection_vs_objects",
                "number of objects N",
                "detection probability (1)",
                change_curve,
            ),
            Series::new(
                "inattentional_detection_vs_load",
                "task load L",
                "detection probability (1)",
                load_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "normalised saliency maximum",
                &["PH-16-035"],
                (
                    Evidence::Analytic,
                    "sum of normalised feature maps is normalised so max S = 1",
                ),
                s_max,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "saliency is non-negative",
                &["PH-16-035"],
                (
                    Evidence::Invariant,
                    "rectified center-surround and non-negative weights give min S >= 0",
                ),
                if s_min >= 0.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::absolute(
                "isolated bright target has higher saliency than background",
                &["PH-16-035"],
                (
                    Evidence::Invariant,
                    "center-surround of an isolated point rises above the uniform background response",
                ),
                target_dominates,
                1.0,
                0.0,
            ),
            Check::absolute(
                "uniform feature map produces zero saliency",
                &["PH-16-035"],
                (
                    Evidence::Analytic,
                    "blur of a constant map equals the constant, so its difference is identically zero",
                ),
                flat_max,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "image readback: attention peak pixel matches the bright target",
                &["PH-16-035"],
                (
                    Evidence::Invariant,
                    "pixel (TARGET_X, TARGET_Y) is the maximum of the rendered gain map; distance in pixels should be 0",
                ),
                peak_error,
                0.0,
                1.5,
            ),
            Check::absolute(
                "capacity covers the scene: all changes detected",
                &["PH-16-063"],
                (
                    Evidence::Analytic,
                    "card PH-16-063 L0: k >= N gives p = 1 even at Delta = 0",
                ),
                p_full,
                1.0,
                0.0,
            ),
            Check::absolute(
                "zero attention capacity detects nothing",
                &["PH-16-063"],
                (
                    Evidence::Analytic,
                    "card PH-16-063 L0: k = 0 gives p = 0",
                ),
                p_zero,
                0.0,
                0.0,
            ),
            Check::absolute(
                "detection probability decreases with the number of objects",
                &["PH-16-063"],
                (
                    Evidence::Invariant,
                    "card PH-16-063 L1: p proportional to k/N for N > k",
                ),
                monotonic_n,
                1.0,
                0.0,
            ),
            Check::absolute(
                "detection probability increases with the change magnitude",
                &["PH-16-063"],
                (
                    Evidence::Invariant,
                    "p0(Delta) = 1 - exp(-Delta/0.2) is increasing in Delta",
                ),
                monotonic_delta,
                1.0,
                0.0,
            ),
            Check::relative(
                "large-change detection limit equals attention fraction k/N",
                &["PH-16-063"],
                (
                    Evidence::Analytic,
                    "as Delta -> infinity, 1-exp(-Delta/0.2) -> 1, so p -> k/N = 0.5",
                ),
                p_limit,
                limit_expected,
                1e-9,
            ),
            Check::relative(
                "small-change detection is linear in Delta with slope k/(N*0.2)",
                &["PH-16-063"],
                (
                    Evidence::Convergence,
                    "exp(-x) = 1 - x + O(x^2); at Delta=1e-4 relative deviation is ~2.5e-4",
                ),
                p_small_ratio,
                1.0,
                1e-3,
            ),
            Check::absolute(
                "attended target is detected with probability p_a",
                &["PH-16-064"],
                (
                    Evidence::Analytic,
                    "card PH-16-064 L0: in the attention set p = p_a = 0.95 independent of load",
                ),
                attended,
                0.95,
                1e-12,
            ),
            Check::absolute(
                "unattended target at zero load has probability p_u0",
                &["PH-16-064"],
                (
                    Evidence::Analytic,
                    "card PH-16-064 L0-T1: p_u(0) = p_u0 = 0.50",
                ),
                unattended_l0,
                0.50,
                1e-12,
            ),
            Check::absolute(
                "detection probability decreases with task load",
                &["PH-16-064"],
                (
                    Evidence::Invariant,
                    "card PH-16-064 L1: p_u = p_u0 exp(-beta L) is decreasing in L",
                ),
                load_decreases,
                1.0,
                0.0,
            ),
            Check::relative(
                "load ratio p_u(5)/p_u(1) equals exp(-4 beta)",
                &["PH-16-064"],
                (
                    Evidence::Analytic,
                    "exponential property of p_u = p_u0 exp(-beta L)",
                ),
                load_ratio,
                load_ratio_expected,
                1e-12,
            ),
        ],
        warnings: vec![
            "注意容量 k の基準値 4、p_a=0.95、p_u0=0.50、beta=0.2、変化の尺度 0.2 は T0 の仮定値で、心理物理の測定値とは未照合。".into(),
            "saliency は中心—周辺のガウス差分（輝度 1 特徴）の模型で、Itti らの多特徴モデルの完全な再現ではない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: multisensory integration and the McGurk effect
// ---------------------------------------------------------------------------

const PHONEMES: usize = 3;
const AUDIO_EVIDENCE: [f64; PHONEMES] = [0.70, 0.28, 0.02]; // ba, da, ga
const VIDEO_EVIDENCE: [f64; PHONEMES] = [0.05, 0.35, 0.60]; // ga mouth

fn multisensory_mcgurk(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sigma_scale = p.get_f64(P_VISUAL_SIGMA)?;
    let influence_scale = p.get_f64(P_VISUAL_INFLUENCE)?;

    // MLE weights as the visual sigma varies.
    let mut weight_curve = Vec::new();
    for step in 0..=60 {
        let factor = 0.25 * 1.06_f64.powi(step);
        let sigma_v = 0.002 * sigma_scale * factor;
        let sigma_h = 0.001;
        // Cue values 0 (visual) and 1 (haptic) let us read the haptic weight.
        let (mean, _) = da::integrate_cues(&[
            da::Cue {
                value: 0.0,
                sigma: sigma_v,
            },
            da::Cue {
                value: 1.0,
                sigma: sigma_h,
            },
        ])?;
        weight_curve.push((factor, 1.0 - mean));
    }

    let lambda = influence_scale;
    let posterior = da::mcgurk_posterior(&AUDIO_EVIDENCE, &VIDEO_EVIDENCE, lambda)?;
    let audio_norm_sum: f64 = AUDIO_EVIDENCE.iter().sum();
    let audio_only: Vec<f64> = AUDIO_EVIDENCE.iter().map(|a| a / audio_norm_sum).collect();
    let mut posterior_curve = Vec::new();
    let mut audio_curve = Vec::new();
    for i in 0..PHONEMES {
        posterior_curve.push((i as f64, posterior[i]));
        audio_curve.push((i as f64, audio_only[i]));
    }

    // Diagnostic bar image: left = audio only, right = audiovisual posterior.
    const N: usize = 128;
    let mut pixels = vec![[0.0_f32; 3]; N * N];
    // Fill bars directly from (x, y) ranges.
    let fill_bars = |pixels: &mut Vec<[f32; 3]>, x_offset: usize, probs: &[f64]| {
        let width = (N / 2 - 8) / PHONEMES;
        for (k, &prob) in probs.iter().enumerate() {
            let height = (prob.clamp(0.0, 1.0) * 0.9 * (N as f64 - 16.0)).round() as usize;
            let x0 = x_offset + 4 + k * width;
            let x1 = (x0 + width - 4).min(N);
            let y_top = (N - 8).saturating_sub(height);
            let y_bottom = N - 8;
            for y in y_top..y_bottom {
                for x in x0..x1 {
                    let level = (prob.clamp(0.0, 1.0) * 0.8 + 0.15) as f32;
                    pixels[y * N + x] = [level, level * 0.85, level * 0.55];
                }
            }
        }
    };
    fill_bars(&mut pixels, 0, &audio_only);
    fill_bars(&mut pixels, N / 2, &posterior);
    let image = LabImage {
        name: "phoneme_posterior".into(),
        caption: "音素の事後確率（無次元 0–1）。左: 音声のみ、右: 視覚「ga」と統合。棒の高さが確率"
            .into(),
        kind: ImageKind::Diagnostic,
        width: N,
        height: N,
        pixels,
    };
    // Pixel readback: the highest bar in the right half corresponds to index 2 ("ga")
    // only at strong visual influence; at default lambda=1 the dominant bar is "da" (index 1).
    let top_bar = |x_offset: usize| -> usize {
        let width = (N / 2 - 8) / PHONEMES;
        let mut best = 0usize;
        let mut best_height = 0usize;
        for k in 0..PHONEMES {
            let x = (x_offset + 4 + k * width + 1).min(N - 1);
            let mut height = 0usize;
            for y in 0..N {
                if luminance(image.pixels[y * N + x]) > 0.01 {
                    height += 1;
                }
            }
            if height > best_height {
                best_height = height;
                best = k;
            }
        }
        best
    };
    let top_right = top_bar(N / 2);
    let top_left = top_bar(0);

    // Card PH-16-058 numerical example: sigma_v = 2 mm, sigma_h = 1 mm.
    let (mle_example, mle_sigma) = da::integrate_cues(&[
        da::Cue {
            value: 0.0,
            sigma: 0.002,
        },
        da::Cue {
            value: 1.0,
            sigma: 0.001,
        },
    ])?;
    // Reliability weighting: a noisier visual cue shifts weight towards touch.
    let (mean_noisy_visual, _) = da::integrate_cues(&[
        da::Cue {
            value: 0.0,
            sigma: 0.006,
        },
        da::Cue {
            value: 1.0,
            sigma: 0.001,
        },
    ])?;
    let (mean_clean_visual, _) = da::integrate_cues(&[
        da::Cue {
            value: 0.0,
            sigma: 0.0006,
        },
        da::Cue {
            value: 1.0,
            sigma: 0.001,
        },
    ])?;
    let reliability_direction = if mean_noisy_visual > mean_clean_visual {
        1.0
    } else {
        0.0
    };

    // Independent Monte Carlo sample variance of the MLE estimate.
    let rng = Rng::new(23, 1);
    const N_MC: u32 = 40_000;
    let mut sum = 0.0;
    let mut sum_sq = 0.0;
    for i in 0..N_MC {
        let xv = 0.002 * gaussian(&rng, i, 0);
        let xh = 1.0 + 0.001 * gaussian(&rng, i, 1);
        let (est, _) = da::integrate_cues(&[
            da::Cue {
                value: xv,
                sigma: 0.002,
            },
            da::Cue {
                value: xh,
                sigma: 0.001,
            },
        ])?;
        sum += est;
        sum_sq += est * est;
    }
    let n = f64::from(N_MC);
    let mc_mean = sum / n;
    let mc_var = (sum_sq / n - mc_mean * mc_mean).max(0.0);

    // McGurk checks.
    let post_lam0 = da::mcgurk_posterior(&AUDIO_EVIDENCE, &VIDEO_EVIDENCE, 0.0)?;
    let audio_only_diff = post_lam0
        .iter()
        .zip(audio_only.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let one_hot = [1.0, 0.0, 0.0];
    let matched = da::mcgurk_posterior(&one_hot, &one_hot, 1.5)?;
    let matched_diff = matched
        .iter()
        .zip(one_hot.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    let post_low = da::mcgurk_posterior(&AUDIO_EVIDENCE, &VIDEO_EVIDENCE, 0.2)?;
    let da_increases = if posterior[1] > post_low[1] { 1.0 } else { 0.0 };
    // Ratio property P(da)/P(ba) = (A_da/A_ba) * (V_da/V_ba)^lambda.
    let ratio = posterior[1] / posterior[0];
    let ratio_expected = (AUDIO_EVIDENCE[1] / AUDIO_EVIDENCE[0])
        * (VIDEO_EVIDENCE[1] / VIDEO_EVIDENCE[0]).powf(lambda);
    let post_strong = da::mcgurk_posterior(&AUDIO_EVIDENCE, &VIDEO_EVIDENCE, 10.0)?;
    let strong_concentrates = if post_strong[2] > post_strong[1] && post_strong[2] > post_strong[0]
    {
        1.0
    } else {
        0.0
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "visual_weight_vs_sigma",
                "visual sigma factor (1)",
                "haptic weight w_h (1)",
                weight_curve,
            ),
            Series::new(
                "mcgurk_posterior",
                "phoneme index (0=ba, 1=da, 2=ga)",
                "probability (1)",
                posterior_curve,
            ),
            Series::new(
                "audio_only_posterior",
                "phoneme index (0=ba, 1=da, 2=ga)",
                "probability (1)",
                audio_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "MLE integrated estimate for sigma 2 mm and 1 mm (haptic value 1 m)",
                &["PH-16-058"],
                (
                    Evidence::Analytic,
                    "card PH-16-058 L0 example: w_h = 0.8, so the integrated estimate of 0 and 1 is 0.8",
                ),
                mle_example,
                0.8,
                1e-12,
            ),
            Check::relative(
                "MLE integrated standard deviation for sigma 2 mm and 1 mm (m)",
                &["PH-16-058"],
                (
                    Evidence::Analytic,
                    "card PH-16-058 L0 example: sqrt(0.8) mm = 0.00089442719 m",
                ),
                mle_sigma,
                0.000_894_427_190_999_916,
                1e-9,
            ),
            Check::absolute(
                "noisier visual cue shifts the weight towards touch",
                &["PH-16-058"],
                (
                    Evidence::Invariant,
                    "w_i proportional to 1/sigma_i^2; the touch estimate (1) gains weight as the visual sigma rises",
                ),
                reliability_direction,
                1.0,
                0.0,
            ),
            Check::relative(
                "Monte Carlo integrated mean vs analytic (m)",
                &["PH-16-058"],
                (
                    Evidence::Convergence,
                    "independent Box-Muller draws with sigma 2 mm and 1 mm; analytic mean 0.8",
                ),
                mc_mean,
                0.8,
                3e-4,
            ),
            Check::relative(
                "Monte Carlo integrated variance vs analytic",
                &["PH-16-058"],
                (
                    Evidence::Convergence,
                    "sample variance of 40k estimates vs 1/(1/0.002^2+1/0.001^2) = 8e-7 m^2",
                ),
                mc_var,
                8e-7,
                0.03,
            ),
            Check::absolute(
                "McGurk posterior with zero visual influence equals the audio evidence",
                &["PH-16-059"],
                (
                    Evidence::Analytic,
                    "P(c|A,V) with lambda=0 reduces to the normalised audio distribution",
                ),
                audio_only_diff,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "matching audio and visual evidence is invariant to visual influence",
                &["PH-16-059"],
                (
                    Evidence::Analytic,
                    "when P(c|V) is proportional to P(c|A), the posterior is the shared distribution for every lambda",
                ),
                matched_diff,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "the multimodal 'da' percept increases with visual influence",
                &["PH-16-059"],
                (
                    Evidence::Invariant,
                    "card PH-16-059 L1: visual mouth 'ga' with audio 'ba' raises the 'da' share as lambda rises from 0.2 to 1",
                ),
                da_increases,
                1.0,
                0.0,
            ),
            Check::relative(
                "posterior odds P(da)/P(ba) follow (A_da/A_ba)(V_da/V_ba)^lambda",
                &["PH-16-059"],
                (
                    Evidence::Analytic,
                    "log-linear property of the card T0 product rule with lambda = visual influence scale",
                ),
                ratio,
                ratio_expected,
                1e-9,
            ),
            Check::absolute(
                "strong visual influence concentrates on the video-dominant phoneme",
                &["PH-16-059"],
                (
                    Evidence::Analytic,
                    "as lambda grows, P(c|V)^lambda selects the video maximum 'ga' among audio-supported candidates",
                ),
                strong_concentrates,
                1.0,
                0.0,
            ),
            Check::absolute(
                "image readback: left panel peak is the audio-dominant phoneme (ba)",
                &["PH-16-059"],
                (
                    Evidence::Invariant,
                    "left half draws the audio-only posterior whose maximum is index 0 ('ba')",
                ),
                if top_left == 0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::absolute(
                "image readback: right panel peak is 'da' at default visual influence",
                &["PH-16-059"],
                (
                    Evidence::Invariant,
                    "at lambda=1 the audiovisual posterior maximum is index 1 ('da')",
                ),
                if top_right == 1 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
        ],
        warnings: vec![
            "多感覚の MLE は独立ガウス誤差を仮定する T0。実際の手掛かり間の相関と因果推論（T1）は未実装。".into(),
            "マガーク効果の音素事前分布は説明用の T0 値で、Massaro (1987) の測定値とは未照合。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 4: predictive coding and synaesthesia
// ---------------------------------------------------------------------------

const GLYPH: [[u8; 5]; 8] = [
    [0b11110, 0b10010, 0b10010, 0b10010, 0b11110],
    [0b00100, 0b01100, 0b00100, 0b00100, 0b01110],
    [0b11110, 0b00010, 0b11110, 0b10000, 0b11110],
    [0b11110, 0b00010, 0b01110, 0b00010, 0b11110],
    [0b10010, 0b10010, 0b11110, 0b00010, 0b00010],
    [0b11110, 0b10000, 0b11110, 0b00010, 0b11110],
    [0b11110, 0b10000, 0b11110, 0b10010, 0b11110],
    [0b11110, 0b00010, 0b00100, 0b00100, 0b00100],
];

fn synesthesia_strip(mode: f64, seed: u64) -> Result<LabImage, LabError> {
    const N: usize = 128;
    let palette = da::grapheme_palette(seed);
    let mut pixels = vec![[0.02_f32; 3]; N * N];
    let enabled = mode > 0.0;
    for cell in 0..8usize {
        let col = cell % 4;
        let row = cell / 4;
        let x0 = col * 32;
        let y0 = row * 64;
        let color = if enabled {
            let p = palette[cell];
            [p[0] as f32, p[1] as f32, p[2] as f32]
        } else {
            [0.8, 0.8, 0.8]
        };
        let glyph = GLYPH[cell];
        for (gy, bits) in glyph.iter().enumerate() {
            for gx in 0..5 {
                let on = (bits >> (4 - gx)) & 1 == 1;
                if !on {
                    continue;
                }
                for dy in 0..6 {
                    for dx in 0..5 {
                        let x = x0 + 6 + gx * 4 + dx;
                        let y = y0 + 14 + gy * 5 + dy;
                        if x < N && y < N {
                            pixels[y * N + x] = color;
                        }
                    }
                }
            }
        }
    }
    Ok(LabImage {
        name: "synesthesia_strip".into(),
        caption:
            "文字—色の対応（観測者の診断出力。mode=0 は無彩色、mode>0 はシードから生成した色）"
                .into(),
        kind: ImageKind::Diagnostic,
        width: N,
        height: N,
        pixels,
    })
}

fn predictive_synesthesia(p: &ParamSet) -> Result<LabOutput, LabError> {
    let mode = p.get_f64(P_SYNESTHESIA_MODE)?;
    const SEED: u64 = 1;

    // Posterior mean/std as a function of the sensory input x.
    let mut mean_curve = Vec::new();
    let mut std_curve = Vec::new();
    for step in 0..=60 {
        let x = -3.0 + 0.1 * step as f64;
        let post = da::posterior_gaussian(0.0, 1.0, x, 0.5)?;
        mean_curve.push((x, post.mean));
        std_curve.push((x, post.std_dev()));
    }

    let image = synesthesia_strip(mode, SEED)?;
    // Pixel readback: mean chroma over bright strokes.
    let mut chroma_sum = 0.0;
    let mut bright_count: f64 = 0.0;
    for px in &image.pixels {
        let lum = luminance(*px);
        if lum > 0.05 {
            let hi = px.iter().copied().fold(f32::MIN, f32::max);
            let lo = px.iter().copied().fold(f32::MAX, f32::min);
            chroma_sum += f64::from(hi - lo);
            bright_count += 1.0;
        }
    }
    let mean_chroma = chroma_sum / bright_count.max(1.0);

    // Card PH-16-076 numerical example.
    let post_card = da::posterior_gaussian(0.0, 1.0, 1.0, 0.5)?;
    // Independent numerical integration of prior * likelihood on a fine grid.
    const GRID: usize = 4001;
    let (mut z, mut z2) = (0.0, 0.0);
    let mut wsum = 0.0;
    for i in 0..GRID {
        let t = -10.0 + 20.0 * i as f64 / (GRID - 1) as f64;
        let prior = (-0.5 * t * t).exp() / (2.0 * core::f64::consts::PI).sqrt();
        let likelihood = (-0.5 * ((t - 1.0) / 0.5).powi(2)).exp();
        let w = prior * likelihood;
        z += w * t;
        z2 += w * t * t;
        wsum += w;
    }
    let grid_mean = z / wsum;
    let grid_var = z2 / wsum - grid_mean * grid_mean;
    let grid_mean_rel = (grid_mean - post_card.mean).abs() / post_card.mean.abs();

    // Limits: K -> 0 prior dominates, K -> 1 input dominates.
    let prior_only = da::posterior_gaussian(0.0, 1.0, 1.0, 1e6)?;
    let input_only = da::posterior_gaussian(0.0, 1.0, 1.0, 1e-6)?;
    let k_limits = if prior_only.mean.abs() < 1e-9 && (input_only.mean - 1.0).abs() < 1e-9 {
        1.0
    } else {
        0.0
    };
    // Zero prediction error keeps the prior mean.
    let zero_error = da::posterior_gaussian(0.3, 1.0, 0.3, 0.5)?;
    let prior_mean_error = (zero_error.mean - 0.3).abs();

    // Synaesthesia checks: deterministic mapping, distinct colours, seed changes it.
    let palette_a = da::grapheme_palette(SEED);
    let palette_b = da::grapheme_palette(SEED);
    let determinism_diff = palette_a
        .iter()
        .zip(palette_b.iter())
        .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f64, f64::max);
    let mut distinct = 0usize;
    for i in 0..palette_a.len() {
        let unique = (0..i).all(|j| {
            let d: f64 = (0..3)
                .map(|c| (palette_a[i][c] - palette_a[j][c]).abs())
                .sum();
            d > 1e-9
        });
        if unique {
            distinct += 1;
        }
    }
    let palette_other = da::grapheme_palette(SEED + 1);
    let seed_diff = palette_a
        .iter()
        .zip(palette_other.iter())
        .flat_map(|(a, b)| a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()))
        .fold(0.0_f64, f64::max);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "posterior_mean_vs_input",
                "sensory input x (1)",
                "posterior mean (1)",
                mean_curve,
            ),
            Series::new(
                "posterior_std_vs_input",
                "sensory input x (1)",
                "posterior standard deviation (1)",
                std_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "posterior mean for mu0=0, sigma0=1, x=1, sigma_s=0.5",
                &["PH-16-076"],
                (
                    Evidence::Analytic,
                    "card PH-16-076 numerical example: K = 1/(1+0.25) = 0.8, mu_post = 0.8",
                ),
                post_card.mean,
                0.8,
                1e-12,
            ),
            Check::relative(
                "posterior variance for mu0=0, sigma0=1, x=1, sigma_s=0.5",
                &["PH-16-076"],
                (
                    Evidence::Analytic,
                    "card PH-16-076 numerical example: sigma_post^2 = 0.2",
                ),
                post_card.variance,
                0.2,
                1e-12,
            ),
            Check::relative(
                "posterior standard deviation for the card example",
                &["PH-16-076"],
                (
                    Evidence::Analytic,
                    "card PH-16-076 numerical example: sigma_post = sqrt(0.2) = 0.4472",
                ),
                post_card.std_dev(),
                0.447_213_595_499_957_9,
                1e-12,
            ),
            Check::absolute(
                "analytic posterior mean vs numerical grid integration (relative error)",
                &["PH-16-076"],
                (
                    Evidence::Convergence,
                    "independent product prior*likelihood integrated over [-10,10] on 4001 points",
                ),
                grid_mean_rel,
                0.0,
                1e-6,
            ),
            Check::absolute(
                "analytic posterior variance vs numerical grid integration (relative error)",
                &["PH-16-076"],
                (
                    Evidence::Convergence,
                    "second moment of the numerically integrated posterior minus mean squared",
                ),
                (grid_var - post_card.variance).abs() / post_card.variance,
                0.0,
                1e-5,
            ),
            Check::absolute(
                "K limits: sigma_s huge keeps prior, sigma_s tiny follows input",
                &["PH-16-076"],
                (
                    Evidence::Analytic,
                    "K = sigma0^2/(sigma0^2+sigma_s^2) -> 0 as sigma_s -> inf and -> 1 as sigma_s -> 0",
                ),
                k_limits,
                1.0,
                0.0,
            ),
            Check::absolute(
                "zero prediction error keeps the prior mean",
                &["PH-16-076"],
                (
                    Evidence::Analytic,
                    "mu_post = mu0 + K(x-mu0) = mu0 when x = mu0",
                ),
                prior_mean_error,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "synaesthesia mode none renders an achromatic image",
                &["PH-16-077"],
                (
                    Evidence::Analytic,
                    "card PH-16-077: default none adds no colour; the rendered glyphs are neutral grey so pixel chroma is 0",
                ),
                mean_chroma,
                0.0,
                1e-6,
            ),
            Check::absolute(
                "same seed reproduces the same grapheme-colour mapping",
                &["PH-16-077"],
                (
                    Evidence::Invariant,
                    "card PH-16-077 L1 determinism: two calls with the same seed differ by 0",
                ),
                determinism_diff,
                0.0,
                0.0,
            ),
            Check::absolute(
                "grapheme colours are distinct (bijective over 26 letters)",
                &["PH-16-077"],
                (
                    Evidence::Invariant,
                    "card PH-16-077 L1 injectivity: 26 distinct linear RGB triples",
                ),
                distinct as f64,
                26.0,
                0.0,
            ),
            Check::absolute(
                "a different seed changes the mapping",
                &["PH-16-077"],
                (
                    Evidence::Invariant,
                    "the card T0 map is generated from the observer seed; another seed gives different colours",
                ),
                if seed_diff > 0.05 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
        ],
        warnings: vec![
            "予測符号化はガウス・線形の T0 のみ。事前分布の幅はカードどおり既定値を持たず、実験ごとに与える。".into(),
            "共感覚の写像はシードから生成した T0 の仮説で、実在の観測者の対応や有病率とは未照合。mode=0 が既定（共感覚なし）。".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "perception.depth_attention.depth_cues",
            title: "両眼視差・運動視差・奥行きの統合",
            terms: &["PH-16-028", "PH-16-029", "PH-16-030"],
            params: DEPTH_PARAMS,
            run: depth_cues,
        },
        Lab {
            id: "perception.depth_attention.attention_awareness",
            title: "顕著性・変化盲・非注意盲",
            terms: &["PH-16-035", "PH-16-063", "PH-16-064"],
            params: ATTENTION_PARAMS,
            run: attention_awareness,
        },
        Lab {
            id: "perception.depth_attention.multisensory_mcgurk",
            title: "多感覚統合とマガーク効果",
            terms: &["PH-16-058", "PH-16-059"],
            params: MULTISENSORY_PARAMS,
            run: multisensory_mcgurk,
        },
        Lab {
            id: "perception.depth_attention.predictive_synesthesia",
            title: "予測符号化と共感覚",
            terms: &["PH-16-076", "PH-16-077"],
            params: SYNAESTHESIA_PARAMS,
            run: predictive_synesthesia,
        },
    ]
}
