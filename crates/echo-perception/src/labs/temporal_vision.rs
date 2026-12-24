//! Phenomenon labs for temporal vision (T-0390).
//!
//! Terms: PH-16-006, PH-16-007, PH-16-008, PH-16-022, PH-16-023, PH-16-024,
//! PH-16-060, PH-16-061, PH-16-062, PH-16-065, PH-16-074

use core::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Time;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::temporal_vision as tv;

const P_SAC_OFFSET: &str = "percept.saccade.duration_offset";
const P_SAC_SLOPE: &str = "percept.saccade.duration_slope";
const P_PUR_LAT: &str = "percept.pursuit.latency";
const P_PUR_GAIN: &str = "percept.pursuit.gain_scale";
const P_PUR_BREAK: &str = "percept.pursuit.break_speed";
const P_SUPP_DEPTH: &str = "percept.suppression.depth";
const P_SUPP_REF: &str = "percept.suppression.omega_ref";
const P_AFTER_TAU: &str = "percept.afterimage.tau";
const P_FLICKER_A: &str = "percept.flicker.a";
const P_FLICKER_B: &str = "percept.flicker.b";
const P_INTEG_TAU: &str = "percept.integration.tau";
const P_VEC_GAIN: &str = "percept.vection.gain";
const P_MOTION_SIZE: &str = "percept.motion.blob_size_deg";
const P_STROBE_N: &str = "percept.strobe.n_spokes";
const P_STROBE_FS: &str = "percept.strobe.sample_rate";
const P_STROBE_EXP: &str = "percept.strobe.exposure";
const P_TIME_CV: &str = "percept.time.cv";

const LAB_A_PARAMS: &[&str] = &[
    P_SAC_OFFSET,
    P_SAC_SLOPE,
    P_PUR_LAT,
    P_PUR_GAIN,
    P_PUR_BREAK,
    P_SUPP_DEPTH,
    P_SUPP_REF,
];
const LAB_B_PARAMS: &[&str] = &[P_AFTER_TAU, P_FLICKER_A, P_FLICKER_B, P_INTEG_TAU];
const LAB_C_PARAMS: &[&str] = &[
    P_VEC_GAIN,
    P_MOTION_SIZE,
    P_STROBE_N,
    P_STROBE_FS,
    P_STROBE_EXP,
];
const LAB_D_PARAMS: &[&str] = &[P_TIME_CV];

fn luminance_of_pixel(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

fn gray_xyz(v: f64) -> [f64; 3] {
    [0.95047 * v, v, 1.08883 * v]
}

// ---------------------------------------------------------------------------
// Lab A: eye movements and saccadic suppression
// ---------------------------------------------------------------------------

fn eye_movements(p: &ParamSet) -> Result<LabOutput, LabError> {
    let offset_s = p.si_value(P_SAC_OFFSET)?;
    let slope_s = p.si_value(P_SAC_SLOPE)?;
    let latency = p.si_value(P_PUR_LAT)?;
    let max_gain = p.get_f64(P_PUR_GAIN)?;
    let break_speed = p.si_value(P_PUR_BREAK)?;
    let depth = p.get_f64(P_SUPP_DEPTH)?;
    let omega_ref = p.si_value(P_SUPP_REF)?;

    let amplitude = 10.0_f64;
    let duration = tv::saccade_duration(amplitude, offset_s * 1e3, slope_s * 1e3)
        .map_err(echo_lab::lab_err)?;
    let d = duration.value();

    let mut pos_series = Vec::new();
    let mut vel_series = Vec::new();
    let mut supp_series = Vec::new();
    let steps = 60usize;
    for i in 0..=steps {
        let t = d * i as f64 / steps as f64;
        let pos = tv::saccade_position(amplitude, d, t).map_err(echo_lab::lab_err)?;
        let vel = tv::saccade_velocity(amplitude, d, t).map_err(echo_lab::lab_err)?;
        let sens = tv::saccadic_suppression(vel, omega_ref, depth).map_err(echo_lab::lab_err)?;
        pos_series.push((t * 1e3, pos));
        vel_series.push((t * 1e3, vel));
        supp_series.push((t * 1e3, sens));
    }

    let target_speed = 20.0_f64;
    let mut pursuit_series = Vec::new();
    for step in 0..=50 {
        let t = 0.01 * step as f64;
        let eye = if t >= latency {
            tv::pursuit_eye_speed(target_speed, max_gain, break_speed).map_err(echo_lab::lab_err)?
        } else {
            0.0
        };
        pursuit_series.push((t, eye));
    }

    // Image: fixation (top) vs saccade peak suppression (bottom) checker.
    const N: usize = 128;
    let peak_speed = 1.875 * amplitude / d;
    let s_peak =
        tv::saccadic_suppression(peak_speed, omega_ref, depth).map_err(echo_lab::lab_err)?;
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    for y in 0..N {
        let row = if y < N / 2 { 0 } else { 1 };
        let ly = (y % (N / 2)) as f64;
        let sens = if row == 0 { 1.0 } else { s_peak };
        for x in 0..N {
            let pattern = (2.0 * PI * x as f64 / 8.0).cos() * (2.0 * PI * ly / 8.0).cos();
            let lum = 0.5 + 0.25 * sens * pattern;
            xyz[y * N + x] = gray_xyz(lum);
        }
    }
    let image = LabImage::from_xyz(
        "saccadic_suppression",
        "上段: 固視中の輝度格子（コントラスト 0.5）。下段: サッカード速度のピークでの感度低下 S を掛けた格子（平均 0.5、白 = 1）",
        N,
        N,
        &xyz,
        1.0,
    )?;
    let row_contrast = |y0: usize, y1: usize| -> f64 {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for y in y0..y1 {
            for x in 0..N {
                let v = luminance_of_pixel(image.pixels[y * N + x]);
                lo = lo.min(v);
                hi = hi.max(v);
            }
        }
        hi - lo
    };
    let top_contrast = row_contrast(0, N / 2);
    let bottom_contrast = row_contrast(N / 2, N);

    // Independent checks.
    let pre_latency_max = pursuit_series
        .iter()
        .filter(|(t, _)| *t < latency)
        .map(|(_, v)| v.abs())
        .fold(0.0_f64, f64::max);
    let card_duration_ms = tv::saccade_duration(10.0, 21.0, 2.2)
        .map_err(echo_lab::lab_err)?
        .value()
        * 1e3;
    let pos_end = tv::saccade_position(amplitude, d, d).map_err(echo_lab::lab_err)?;
    let eye_final =
        tv::pursuit_eye_speed(target_speed, max_gain, break_speed).map_err(echo_lab::lab_err)?;
    let expected_gain = max_gain / (1.0 + (target_speed / break_speed).powi(2));
    let expected_peak_speed = 1.875 * amplitude / d;
    let expected_s_peak = 1.0 - depth * (expected_peak_speed / omega_ref).min(1.0);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("saccade_position", "time (ms)", "gaze position (deg)", pos_series),
            Series::new("saccade_velocity", "time (ms)", "gaze speed (deg s^-1)", vel_series),
            Series::new("saccade_suppression", "time (ms)", "sensitivity S (1)", supp_series),
            Series::new("pursuit_speed", "time (s)", "eye speed (deg s^-1)", pursuit_series),
        ],
        checks: vec![
            Check::absolute(
                "saccade duration for A=10 deg with card 21+2.2A ms",
                &["PH-16-007"],
                (
                    Evidence::Analytic,
                    "card PH-16-007: D = 21 + 2.2 A ms gives 43 ms for A = 10 deg",
                ),
                card_duration_ms,
                43.0,
                1e-9,
            ),
            Check::absolute(
                "saccade ends at the commanded amplitude (deg)",
                &["PH-16-007"],
                (
                    Evidence::Invariant,
                    "position is the analytic integral of the velocity profile, so position(D) = A",
                ),
                pos_end,
                amplitude,
                1e-12,
            ),
            Check::absolute(
                "pursuit eye speed before latency (deg s^-1)",
                &["PH-16-006", "PH-16-008"],
                (
                    Evidence::Invariant,
                    "pursuit response starts only after the latency, so it is zero for t < latency",
                ),
                pre_latency_max,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "pursuit eye speed after latency (deg s^-1)",
                &["PH-16-008"],
                (
                    Evidence::Analytic,
                    "g = g_max / (1 + (v/v_break)^2) at v = 20 deg s^-1",
                ),
                eye_final,
                target_speed * expected_gain,
                1e-12,
            ),
            Check::relative(
                "retinal slip during steady pursuit (deg s^-1)",
                &["PH-16-006", "PH-16-008"],
                (
                    Evidence::Analytic,
                    "s = v_target - v_eye = v (1 - g)",
                ),
                tv::retinal_slip(target_speed, eye_final),
                target_speed * (1.0 - expected_gain),
                1e-12,
            ),
            Check::absolute(
                "saccadic suppression at rest equals 1",
                &["PH-16-065"],
                (
                    Evidence::Invariant,
                    "S = 1 when eye speed is zero",
                ),
                tv::saccadic_suppression(0.0, omega_ref, depth).map_err(echo_lab::lab_err)?,
                1.0,
                1e-12,
            ),
            Check::absolute(
                "image readback: saccade-row contrast ratio equals peak suppression S",
                &["PH-16-065"],
                (
                    Evidence::Analytic,
                    "the pattern contrast is multiplied by S = 1 - d min(1, v_max/omega_ref) with the analytic peak v_max = 1.875 A / D",
                ),
                bottom_contrast / top_contrast.max(1e-30),
                expected_s_peak,
                5e-3,
            ),
            Check::absolute(
                "saccade peak suppression value",
                &["PH-16-065"],
                (
                    Evidence::Analytic,
                    "S = 1 - d min(1, v_max/omega_ref) with v_max = 1.875 A / D",
                ),
                s_peak,
                expected_s_peak,
                1e-12,
            ),
        ],
        warnings: vec![
            "サッカードの速度形状は最小ジャーク型の T0 代用で、主系列の個人差と追従の非線形は単純化。抑制の深さ d は未照合。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab B: afterimage, flicker fusion and temporal integration
// ---------------------------------------------------------------------------

fn persistence_flicker(p: &ParamSet) -> Result<LabOutput, LabError> {
    let tau_after = p.si_value(P_AFTER_TAU)?;
    let flick_a = p.si_value(P_FLICKER_A)?;
    let flick_b = p.si_value(P_FLICKER_B)?;
    let tau_integ = p.si_value(P_INTEG_TAU)?;

    let mut after_points = Vec::new();
    for step in 0..=50 {
        let t = 0.01 * step as f64;
        after_points.push((
            t,
            tv::afterimage_response(1.0, t, tau_after).map_err(echo_lab::lab_err)?,
        ));
    }
    let mut cff_points = Vec::new();
    for step in 0..=50 {
        let log_l = -3.0 + 0.1 * step as f64;
        let l = 10.0_f64.powf(log_l);
        cff_points.push((
            log_l,
            tv::cff_ferry_porter(l, flick_a, flick_b).map_err(echo_lab::lab_err)?,
        ));
    }
    let mut flicker_points = Vec::new();
    for step in 0..=60 {
        let f = step as f64;
        flicker_points.push((
            f,
            tv::flicker_amplitude(1.0, 1.0, f, tau_integ).map_err(echo_lab::lab_err)?,
        ));
    }
    let mut pulse_points = Vec::new();
    for step in 0..=60 {
        let t = 0.005 * step as f64;
        pulse_points.push((
            t,
            tv::leaky_integrator_pulse(1.0, 0.05, t, tau_integ).map_err(echo_lab::lab_err)?,
        ));
    }

    // Image: bright bar (top) and its positive afterimage at t = 0.1 s (bottom).
    const N: usize = 128;
    let t_img = 0.1_f64;
    let decay = tv::afterimage_response(1.0, t_img, tau_after).map_err(echo_lab::lab_err)?;
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    for y in 0..N {
        let bottom = y >= N / 2;
        for x in 0..N {
            let in_bar = (52..76).contains(&x);
            let lum = if in_bar {
                if bottom { 0.9 * decay } else { 0.9 }
            } else {
                0.02
            };
            xyz[y * N + x] = gray_xyz(lum);
        }
    }
    let image = LabImage::from_xyz(
        "afterimage",
        "上段: 明るい縦棒（輝度 0.9）。下段: 刺激を消した 0.1 s 後の陽性残像、R(0.1)=exp(-0.1/tau) 倍（背景 0.02）",
        N,
        N,
        &xyz,
        1.0,
    )?;
    let bar_top = luminance_of_pixel(image.pixels[32 * N + 64]);
    let bar_bottom = luminance_of_pixel(image.pixels[96 * N + 64]);
    let image_decay = (bar_bottom / bar_top.max(1e-30)).max(0.0);

    // Checks.
    let decay_tau =
        tv::afterimage_response(1.0, tau_after, tau_after).map_err(echo_lab::lab_err)?;
    let decay_2tau =
        tv::afterimage_response(1.0, 2.0 * tau_after, tau_after).map_err(echo_lab::lab_err)?;
    let cff_step = tv::cff_ferry_porter(10.0, flick_a, flick_b).map_err(echo_lab::lab_err)?
        - tv::cff_ferry_porter(1.0, flick_a, flick_b).map_err(echo_lab::lab_err)?;
    let r10 = tv::leaky_integrator_step(1.0, 0.010, 0.05).map_err(echo_lab::lab_err)?;
    let r40 = tv::leaky_integrator_step(1.0, 0.040, 0.05).map_err(echo_lab::lab_err)?;
    let f10 = tv::flicker_amplitude(1.0, 1.0, 10.0, tau_integ).map_err(echo_lab::lab_err)?;
    let f10_expected = 1.0 / (1.0 + (2.0 * PI * 10.0 * tau_integ).powi(2)).sqrt();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("afterimage_decay", "time (s)", "relative response (1)", after_points),
            Series::new("cff_vs_luminance", "log10 luminance (cd m^-2)", "CFF (Hz)", cff_points),
            Series::new(
                "flicker_filter_amplitude",
                "frequency (Hz)",
                "response amplitude (1)",
                flicker_points,
            ),
            Series::new(
                "integrator_pulse_response",
                "time (s)",
                "response R (1)",
                pulse_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "afterimage at t = tau",
                &["PH-16-022"],
                (
                    Evidence::Analytic,
                    "card PH-16-022: R(tau) = R0 exp(-1) = 0.3679 R0",
                ),
                decay_tau,
                (-1.0_f64).exp(),
                1e-12,
            ),
            Check::relative(
                "afterimage at t = 2 tau",
                &["PH-16-022"],
                (
                    Evidence::Analytic,
                    "card PH-16-022: R(2 tau) = R0 exp(-2) = 0.1353 R0",
                ),
                decay_2tau,
                (-2.0_f64).exp(),
                1e-12,
            ),
            Check::absolute(
                "CFF increases by a when luminance increases 10x (Hz)",
                &["PH-16-023"],
                (
                    Evidence::Analytic,
                    "card PH-16-023: log10(10 L) - log10(L) = 1, so CFF changes by a",
                ),
                cff_step,
                flick_a,
                1e-12,
            ),
            Check::relative(
                "leaky integrator response at 10 ms (tau = 50 ms)",
                &["PH-16-024"],
                (
                    Evidence::Analytic,
                    "card PH-16-024 numerical example: 1 - exp(-0.2) = 0.1813",
                ),
                r10,
                0.1813,
                1e-3,
            ),
            Check::relative(
                "intensity ratio for equal response at 10 ms vs 40 ms",
                &["PH-16-024"],
                (
                    Evidence::Analytic,
                    "card PH-16-024: 1 - exp(-0.2) and 1 - exp(-0.8) give ratio 3.04",
                ),
                r40 / r10,
                3.04,
                2e-3,
            ),
            Check::relative(
                "temporal filter amplitude at 10 Hz",
                &["PH-16-023", "PH-16-024"],
                (
                    Evidence::Analytic,
                    "first-order low-pass transfer |1/(1 + i 2 pi f tau)|",
                ),
                f10,
                f10_expected,
                1e-12,
            ),
            Check::absolute(
                "image readback: afterimage decay at t = 0.1 s",
                &["PH-16-022"],
                (
                    Evidence::Analytic,
                    "bar brightness ratio bottom/top equals exp(-0.1/tau)",
                ),
                image_decay,
                (-0.1 / tau_after).exp(),
                2e-3,
            ),
        ],
        warnings: vec![
            "残像の時定数と Ferry-Porter の係数はカードで未確認。残像は陽性の指数減衰のみで、陰性残像と色の反転は含まない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab C: vection, apparent motion and stroboscopic aliasing
// ---------------------------------------------------------------------------

fn wheel_profile(
    image: &LabImage,
    center_x: f64,
    center_y: f64,
    radius: f64,
    samples: usize,
) -> Vec<f64> {
    let mut profile = Vec::with_capacity(samples);
    for i in 0..samples {
        let angle = 2.0 * PI * i as f64 / samples as f64;
        let x = (center_x + radius * angle.cos()).round() as isize;
        let y = (center_y + radius * angle.sin()).round() as isize;
        let x = x.clamp(0, image.width as isize - 1) as usize;
        let y = y.clamp(0, image.height as isize - 1) as usize;
        profile.push(luminance_of_pixel(image.pixels[y * image.width + x]));
    }
    profile
}

fn sample_periodic(profile: &[f64], angle_index: f64) -> f64 {
    let n = profile.len() as f64;
    let wrapped = angle_index.rem_euclid(n);
    let i0 = wrapped.floor() as usize % profile.len();
    let i1 = (i0 + 1) % profile.len();
    let f = wrapped - wrapped.floor();
    profile[i0] * (1.0 - f) + profile[i1] * f
}

fn motion_vection_strobe(p: &ParamSet) -> Result<LabOutput, LabError> {
    let vection_gain = p.get_f64(P_VEC_GAIN)?;
    let blob_size = p.get_f64(P_MOTION_SIZE)?;
    let n_spokes = p.get_f64(P_STROBE_N)?;
    let sample_hz = p.si_value(P_STROBE_FS)?;
    let exposure = p.si_value(P_STROBE_EXP)?;

    let mut vection_points = Vec::new();
    for step in 0..=45 {
        let theta_deg = 2.0 * step as f64;
        let omega = tv::vection_angular_velocity(1.5, 5.0, theta_deg.to_radians())
            .map_err(echo_lab::lab_err)?;
        let strength = tv::vection_strength(vection_gain, 1.0, omega).map_err(echo_lab::lab_err)?;
        vection_points.push((theta_deg, strength));
    }

    let dx = 2.0_f64;
    let soa = 0.1_f64;
    let mut motion_points = Vec::new();
    for step in 0..=40 {
        let v = -10.0 + step as f64;
        let e = tv::motion_energy(dx, soa, v, blob_size).map_err(echo_lab::lab_err)?;
        motion_points.push((v, e));
    }
    let peak_v = motion_points
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(core::cmp::Ordering::Equal))
        .map(|p| p.0)
        .unwrap_or(0.0);

    let rotation_demo = 3.5_f64;
    let mut alias_points = Vec::new();
    let mut atten_points = Vec::new();
    for step in 0..=80 {
        let fr = 0.1 * step as f64;
        let r = tv::stroboscopic(n_spokes, fr, sample_hz, exposure).map_err(echo_lab::lab_err)?;
        alias_points.push((fr, r.apparent_rev_hz));
        atten_points.push((fr, r.attenuation));
    }

    // Wheel image: top frame at pattern phase 0, bottom frame shifted by the
    // stroboscopic apparent step.
    const N: usize = 128;
    let demo = tv::stroboscopic(n_spokes, rotation_demo, sample_hz, exposure)
        .map_err(echo_lab::lab_err)?;
    let step_angle = demo.apparent_step_rad;
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    for y in 0..N {
        let bottom = y >= N / 2;
        let cy = if bottom { 96.0 } else { 32.0 };
        for x in 0..N {
            let dxp = x as f64 - 64.0;
            let dyp = y as f64 - cy;
            let r = (dxp * dxp + dyp * dyp).sqrt();
            if (10.0..=27.0).contains(&r) {
                let angle = dyp.atan2(dxp);
                let offset = if bottom { step_angle } else { 0.0 };
                let spoke = (n_spokes * (angle - offset)).cos() > 0.4;
                let lum = if spoke { 0.9 } else { 0.05 };
                xyz[y * N + x] = gray_xyz(lum);
            } else {
                xyz[y * N + x] = gray_xyz(0.02);
            }
        }
    }
    let image = LabImage::from_xyz(
        "stroboscopic_wheel",
        "上段: 回転 3.5 回/s の N 枚スポーク車輪の標本化フレーム 0。下段: 標本化周波数での 1 フレーム後の見かけの回転（ストロボのエイリアシング）",
        N,
        N,
        &xyz,
        1.0,
    )?;

    // Read the apparent angular shift from the wheel image by correlation.
    let samples = 240usize;
    let top_prof = wheel_profile(&image, 64.0, 32.0, 19.0, samples);
    let bot_prof = wheel_profile(&image, 64.0, 96.0, 19.0, samples);
    let nf = n_spokes * rotation_demo;
    let k_alias = (nf / sample_hz).round();
    let residual = nf - k_alias * sample_hz;
    let expected_step = 2.0 * PI * residual / (n_spokes * sample_hz);
    let period = 2.0 * PI / n_spokes;
    let mut best_shift = 0.0_f64;
    let mut best_corr = -1.0_f64;
    for j in -60..=60 {
        let shift = period * 0.5 * j as f64 / 60.0;
        let idx_shift = shift / (2.0 * PI) * samples as f64;
        let mut corr = 0.0;
        for (i, &v) in top_prof.iter().enumerate() {
            corr += v * sample_periodic(&bot_prof, i as f64 + idx_shift);
        }
        if corr > best_corr {
            best_corr = corr;
            best_shift = shift;
        }
    }

    // Checks.
    let omega_90 = tv::vection_angular_velocity(1.5, 5.0, PI / 2.0).map_err(echo_lab::lab_err)?;
    let vection_linear = tv::vection_strength(1.0, 0.5, 0.3).map_err(echo_lab::lab_err)?;
    let v_app = tv::apparent_speed(dx, soa).map_err(echo_lab::lab_err)?;
    let leftover_3 = tv::stroboscopic(8.0, 3.0, 24.0, 0.0).map_err(echo_lab::lab_err)?;
    let alias_31 = tv::stroboscopic(8.0, 3.1, 24.0, 0.0).map_err(echo_lab::lab_err)?;
    let atten = tv::stroboscopic(8.0, 3.0, 24.0, 1.0 / 24.0)
        .map_err(echo_lab::lab_err)?
        .attenuation;
    let atten_quarter = tv::stroboscopic(8.0, 3.0, 24.0, 1.0 / 48.0)
        .map_err(echo_lab::lab_err)?
        .attenuation;
    let attenuation_sinc = {
        let x = PI * (8.0 * 3.0) * (1.0 / 48.0);
        (x.sin() / x).abs()
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "vection_strength",
                "optic flow angle (deg)",
                "perceived self-motion (relative)",
                vection_points,
            ),
            Series::new(
                "motion_energy",
                "candidate speed (deg s^-1)",
                "motion energy (1)",
                motion_points,
            ),
            Series::new(
                "strobe_alias",
                "wheel rotation (rev s^-1)",
                "apparent rotation (rev s^-1)",
                alias_points,
            ),
            Series::new(
                "strobe_attenuation",
                "wheel rotation (rev s^-1)",
                "exposure attenuation (1)",
                atten_points,
            ),
        ],
        checks: vec![
            Check::absolute(
                "vection optic flow at theta=90 deg (rad s^-1)",
                &["PH-16-060"],
                (
                    Evidence::Analytic,
                    "card PH-16-060: omega(90 deg) = v / r = 1.5 / 5 = 0.3 rad s^-1",
                ),
                omega_90,
                0.3,
                1e-12,
            ),
            Check::absolute(
                "vection perceived strength linear in F and omega",
                &["PH-16-060"],
                (
                    Evidence::Analytic,
                    "T1: strength = g_v F omega = 1 * 0.5 * 0.3 = 0.15",
                ),
                vection_linear,
                0.15,
                1e-12,
            ),
            Check::absolute(
                "apparent speed v_app = dx / SOA (deg s^-1)",
                &["PH-16-061"],
                (
                    Evidence::Analytic,
                    "card PH-16-061: v_app = dx / SOA = 2 / 0.1 = 20 deg s^-1",
                ),
                v_app,
                20.0,
                1e-12,
            ),
            Check::absolute(
                "apparent motion energy peak speed (deg s^-1)",
                &["PH-16-061"],
                (
                    Evidence::Analytic,
                    "Gaussian-overlap energy peaks at v = dx / SOA = 20 deg s^-1",
                ),
                peak_v,
                20.0,
                1.5,
            ),
            Check::absolute(
                "stroboscopic alias at N=8, f_r=3, f_s=24 (rev s^-1)",
                &["PH-16-062"],
                (
                    Evidence::Analytic,
                    "8 * 3 = 24 = f_s, so the wheel appears stationary",
                ),
                leftover_3.apparent_rev_hz,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "stroboscopic alias at N=8, f_r=3.1, f_s=24 (rev s^-1)",
                &["PH-16-062"],
                (
                    Evidence::Analytic,
                    "8 * 3.1 = 24.8, residual 0.8 / 8 = +0.1 rev s^-1",
                ),
                alias_31.apparent_rev_hz,
                0.1,
                1e-12,
            ),
            Check::absolute(
                "exposure attenuation |sinc(pi N f_r T_e)| at N f_r T_e = 1",
                &["PH-16-062"],
                (
                    Evidence::Analytic,
                    "sinc(pi) = 0",
                ),
                atten,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "exposure attenuation at N f_r T_e = 1/2",
                &["PH-16-062"],
                (
                    Evidence::Analytic,
                    "|sinc(pi/2)| = 2/pi = 0.6366",
                ),
                atten_quarter,
                attenuation_sinc,
                1e-12,
            ),
            Check::absolute(
                "image readback: apparent spoke shift (rad)",
                &["PH-16-062"],
                (
                    Evidence::Analytic,
                    "angular correlation peak of top/bottom spoke profiles equals 2 pi residual / (N f_s)",
                ),
                best_shift,
                expected_step,
                0.09,
            ),
        ],
        warnings: vec![
            "仮現運動のエネルギーは 2 フレームのガウス輝点の重なりによる T1 近似。ベクションのゲインは定義上の既定。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab D: time perception (scalar expectancy)
// ---------------------------------------------------------------------------

fn time_perception(p: &ParamSet) -> Result<LabOutput, LabError> {
    let cv = p.get_f64(P_TIME_CV)?;
    let durations = [0.3_f64, 0.6, 1.2, 2.4];
    let n = 512u32;
    let mut sd_points = Vec::new();
    let mut mean_points = Vec::new();
    let mut stats: Vec<(f64, f64, f64)> = Vec::new();
    for (di, &dur) in durations.iter().enumerate() {
        let rng = Rng::new(0x5eed_1234, di as u32 + 1);
        let mut sum = 0.0;
        let mut sum_sq = 0.0;
        for i in 0..n {
            let t = tv::perceived_duration(Time::new(dur), cv, rng, i)
                .map_err(echo_lab::lab_err)?
                .value();
            sum += t;
            sum_sq += t * t;
        }
        let mean = sum / f64::from(n);
        let var = (sum_sq / f64::from(n) - mean * mean).max(0.0) * f64::from(n) / f64::from(n - 1);
        let sd = var.sqrt();
        sd_points.push((dur, sd));
        mean_points.push((dur, mean));
        stats.push((dur, mean, sd));
    }

    let sd_short = stats[2].2;
    let sd_long = stats[3].2;
    let sd_ratio = sd_long / sd_short.max(1e-30);
    let mean_12 = stats[2].1;
    let cv_12 = sd_short / mean_12.max(1e-30);

    Ok(LabOutput {
        series: vec![
            Series::new(
                "perceived_sd",
                "physical duration (s)",
                "perceived SD (s)",
                sd_points,
            ),
            Series::new(
                "perceived_mean",
                "physical duration (s)",
                "mean perceived duration (s)",
                mean_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "scalar property: SD(2.4 s) / SD(1.2 s) = 2",
                &["PH-16-074"],
                (
                    Evidence::Invariant,
                    "Scalar Expectancy Theory: SD(T) = c T, so doubling T doubles SD (sample estimate over 512 trials per stream)",
                ),
                sd_ratio,
                2.0,
                0.25,
            ),
            Check::relative(
                "mean perceived duration at 1.2 s",
                &["PH-16-074"],
                (
                    Evidence::Invariant,
                    "unbiased internal clock: E[T_hat] = T",
                ),
                mean_12,
                1.2,
                0.05,
            ),
            Check::relative(
                "measured coefficient of variation at 1.2 s",
                &["PH-16-074"],
                (
                    Evidence::Invariant,
                    "card PH-16-074: scalar timing gives CV = SD/T = c",
                ),
                cv_12,
                cv,
                0.15,
            ),
        ],
        warnings: vec![
            "変動係数 c = 0.1 は代表値（未照合）。短い時間のスカラー性からのずれと記憶の効果は含まない。".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "perception.temporal_vision.eye_movements",
            title: "眼球運動・サッカード・追従・サッカード抑制",
            terms: &["PH-16-006", "PH-16-007", "PH-16-008", "PH-16-065"],
            params: LAB_A_PARAMS,
            run: eye_movements,
        },
        Lab {
            id: "perception.temporal_vision.persistence_flicker",
            title: "残像・フリッカー融合・視覚時間積分",
            terms: &["PH-16-022", "PH-16-023", "PH-16-024"],
            params: LAB_B_PARAMS,
            run: persistence_flicker,
        },
        Lab {
            id: "perception.temporal_vision.motion_vection_strobe",
            title: "ベクション・仮現運動・ストロボ効果",
            terms: &["PH-16-060", "PH-16-061", "PH-16-062"],
            params: LAB_C_PARAMS,
            run: motion_vection_strobe,
        },
        Lab {
            id: "perception.temporal_vision.time_perception",
            title: "時間知覚のスカラー性",
            terms: &["PH-16-074"],
            params: LAB_D_PARAMS,
            run: time_perception,
        },
    ]
}
