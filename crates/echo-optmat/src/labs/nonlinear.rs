//! Phenomenon labs of nonlinear optics, radiation pressure, optical tweezers
//! and near-field optics (T-0355, ADR-0008).
//!
//! Terms: PH-08-004, PH-08-066, PH-08-067, PH-08-068, PH-08-069, PH-08-070,
//! PH-08-071, PH-08-072, PH-08-096, PH-08-073, PH-08-074, PH-08-075, PH-08-076

use std::f64::consts::{LN_2, PI};

use echo_core::math::complex::Complex64;
use echo_core::rng::Rng;
use echo_core::units::{InverseLength, Length, Time, Velocity};
use echo_lab::color::{xyz_of, xyz_to_linear_srgb};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::nonlinear::{
    NonlinearError, cherenkov, gain, kerr,
    laser::{self, RateParameters},
    nearfield, quantum, radiation, shg, spm, tweezers, two_photon,
};

fn ne<T>(r: Result<T, NonlinearError>) -> Result<T, LabError> {
    r.map_err(lab_err)
}

/// Finds a root of `f` on `[lo, hi]` by bisection; `f(lo)` and `f(hi)` must have opposite signs.
fn bisect(mut lo: f64, mut hi: f64, f: impl Fn(f64) -> f64) -> Result<f64, LabError> {
    let mut flo = f(lo);
    let fhi = f(hi);
    if flo == 0.0 {
        return Ok(lo);
    }
    if fhi == 0.0 {
        return Ok(hi);
    }
    if flo.signum() == fhi.signum() || !flo.is_finite() || !fhi.is_finite() {
        return Err(LabError("bisection bracket does not bracket a root".into()));
    }
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm == 0.0 || (hi - lo).abs() < 1e-15 * mid.abs().max(1.0) {
            return Ok(mid);
        }
        if flo.signum() == fm.signum() {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Inverts `echo_lab::color::false_color` (piecewise-linear sRGB anchors) from a
/// linear-RGB pixel to `t` in `[0, 1]`.
fn invert_false_color(px: [f32; 3]) -> f64 {
    const ANCHORS: [[f64; 3]; 5] = [
        [0.27, 0.00, 0.33],
        [0.23, 0.32, 0.55],
        [0.13, 0.57, 0.55],
        [0.37, 0.79, 0.38],
        [0.99, 0.91, 0.14],
    ];
    fn encode(v: f64) -> f64 {
        let x = v.clamp(0.0, 1.0);
        if x <= 0.003_130_8 {
            12.92 * x
        } else {
            1.055 * x.powf(1.0 / 2.4) - 0.055
        }
    }
    let enc = [
        encode(f64::from(px[0])),
        encode(f64::from(px[1])),
        encode(f64::from(px[2])),
    ];
    let mut best_err = f64::INFINITY;
    let mut best_t = 0.0;
    for i in 0..4 {
        let a = ANCHORS[i];
        let b = ANCHORS[i + 1];
        let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let p = [enc[0] - a[0], enc[1] - a[1], enc[2] - a[2]];
        let denom = d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
        if denom <= 0.0 {
            continue;
        }
        let f = ((p[0] * d[0] + p[1] * d[1] + p[2] * d[2]) / denom).clamp(0.0, 1.0);
        let err = (a[0] + f * d[0] - enc[0]).powi(2)
            + (a[1] + f * d[1] - enc[1]).powi(2)
            + (a[2] + f * d[2] - enc[2]).powi(2);
        if err < best_err {
            best_err = err;
            best_t = (i as f64 + f) / 4.0;
        }
    }
    best_t
}

/// Full width at half maximum of a 1D peak sampled at unit spacing, by linear
/// interpolation on both sides. Returns `(peak_index, left, right)` in sample units.
fn fwhm_samples(values: &[f64]) -> Option<(usize, f64, f64)> {
    let (imax, &peak) = values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))?;
    if !(peak.is_finite() && peak > 0.0) {
        return None;
    }
    let half = 0.5 * peak;
    let mut left = None;
    for i in (1..=imax).rev() {
        if values[i - 1] <= half && values[i] > half {
            let t = (half - values[i - 1]) / (values[i] - values[i - 1]);
            left = Some((i - 1) as f64 + t);
            break;
        }
    }
    let mut right = None;
    for i in imax..values.len() - 1 {
        if values[i] > half && values[i + 1] <= half {
            let t = (half - values[i]) / (values[i + 1] - values[i]);
            right = Some(i as f64 + t);
            break;
        }
    }
    Some((imax, left?, right?))
}

fn run_photon_stats(p: &ParamSet) -> Result<LabOutput, LabError> {
    let mean = p.si_value("optmat.nonlinear.quantum_mean_photons")?;
    let eta = p.si_value("optmat.nonlinear.quantum_efficiency")?;
    let mean_det = mean * eta;
    let rng = Rng::new(0x00C0_FFEE, 0x17);
    const W: usize = 128;
    const H: usize = 128;
    let unit_xyz = xyz_of(|nm| {
        if (380.0..=780.0).contains(&nm) {
            1.0
        } else {
            0.0
        }
    });
    let unit_y = unit_xyz[1];
    if !unit_y.is_finite() || unit_y <= 0.0 {
        return Err(LabError("flat spectrum has zero Y".into()));
    }
    let unit_rgb = xyz_to_linear_srgb(unit_xyz);
    let g_per_count = unit_rgb[1] * 0.01 / unit_y;
    if !g_per_count.is_finite() || g_per_count <= 0.0 {
        return Err(LabError("flat spectrum has no green channel".into()));
    }
    let mut xyz = Vec::with_capacity(W * H);
    for row in 0..H {
        for col in 0..W {
            let pixel = (row * W + col) as u32;
            let n = ne(quantum::poisson_sample(mean_det, &rng, pixel, 0))?;
            let scale = f64::from(n) * 0.01 / unit_y;
            xyz.push([
                unit_xyz[0] * scale,
                unit_xyz[1] * scale,
                unit_xyz[2] * scale,
            ]);
        }
    }
    let image = LabImage::from_xyz(
        "quantum_shot_noise",
        format!(
            "camera image of a dim flat field: Poisson shot noise, mean input {mean:.1} photons, QE {eta:.2}; linear sRGB, display scale 0.01 per photon"
        ),
        W,
        H,
        &xyz,
        1.0,
    )?;
    // Read counts back from the rendered linear green channel.
    let reads: Vec<f64> = image
        .pixels
        .iter()
        .map(|px| f64::from(px[1]) / g_per_count)
        .collect();
    let n = reads.len() as f64;
    let mean_read = reads.iter().sum::<f64>() / n;
    let var_read = reads.iter().map(|v| (v - mean_read).powi(2)).sum::<f64>() / n;
    let fano_read = if mean_read > 0.0 {
        var_read / mean_read
    } else {
        f64::NAN
    };
    let mut pmf = Vec::new();
    let max_n = (mean_det * 2.5).ceil().clamp(10.0, 80.0) as u32;
    for k in 0..=max_n {
        pmf.push((f64::from(k), ne(quantum::poisson_pmf(mean_det, k))?));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "poisson_pmf",
            "detected photons n",
            "P(n)",
            pmf,
        )],
        checks: vec![
            Check::relative(
                "image mean detected photons per pixel (1)",
                &["PH-08-004"],
                (
                    Evidence::Analytic,
                    "read back from the linear green channel; expected eta * <n_in>",
                ),
                mean_read,
                mean_det,
                0.02,
            ),
            Check::absolute(
                "image Fano factor Var/Mean (1)",
                &["PH-08-004"],
                (
                    Evidence::Invariant,
                    "Poisson process: Var(N) = Mean(N), 5-sigma band over 16384 image pixels",
                ),
                fano_read,
                1.0,
                0.08,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_cherenkov(p: &ParamSet) -> Result<LabOutput, LabError> {
    let n = p.si_value("optmat.nonlinear.cherenkov_refractive_index")?;
    let beta = p.si_value("optmat.nonlinear.cherenkov_beta")?;
    let alpha = p.si_value("const.alpha")?;
    let theta = ne(cherenkov::cherenkov_angle(beta, n))?;
    let theta_root = bisect(0.0, PI / 2.0, |t| n * beta * t.cos() - 1.0)?;
    let lam_min = Length::new(400.0e-9);
    let lam_max = Length::new(700.0e-9);
    let gamma = 1.0 - 1.0 / (beta * beta * n * n);
    let photons = ne(cherenkov::photons_per_length(
        beta, n, alpha, lam_min, lam_max, 400,
    ))?;
    let photons_expected =
        2.0 * PI * alpha * gamma * (1.0 / lam_min.value() - 1.0 / lam_max.value());
    let below = ne(cherenkov::photons_per_length(
        1.0 / n,
        n,
        alpha,
        lam_min,
        lam_max,
        100,
    ))?;

    // Image: Cherenkov cone on a screen viewed along the beam axis.
    const W: usize = 128;
    const H: usize = 128;
    let theta_max = PI / 3.0;
    let radius_max = 60.0_f64;
    let spectrum_xyz = xyz_of(|nm| {
        if (400.0..=700.0).contains(&nm) {
            let lambda = nm * 1.0e-9;
            1.0 / (lambda * lambda)
        } else {
            0.0
        }
    });
    let spectrum_rgb = xyz_to_linear_srgb(spectrum_xyz);
    let white = spectrum_xyz[1];
    let mut xyz = Vec::with_capacity(W * H);
    let width = 1.6_f64.to_radians();
    for row in 0..H {
        for col in 0..W {
            let dx = col as f64 - 63.5;
            let dy = row as f64 - 63.5;
            let r = (dx * dx + dy * dy).sqrt();
            let angle = r / radius_max * theta_max;
            let profile = (-((angle - theta) / width).powi(2)).exp();
            xyz.push([
                spectrum_xyz[0] * profile,
                spectrum_xyz[1] * profile,
                spectrum_xyz[2] * profile,
            ]);
        }
    }
    let image = LabImage::from_xyz(
        "cherenkov_cone",
        format!(
            "Cherenkov cone seen on a screen along the particle direction: emission angle {:.1} deg, 1/lambda^2 spectrum; camera linear sRGB, white = spectrum Y",
            theta.to_degrees()
        ),
        W,
        H,
        &xyz,
        white.max(1e-30),
    )?;
    let mut lum_sum = 0.0;
    let mut r_sum = 0.0;
    let means = |img: &LabImage| {
        let mut sums = [0.0_f64; 3];
        for px in &img.pixels {
            for i in 0..3 {
                sums[i] += f64::from(px[i]);
            }
        }
        sums
    };
    let sums = means(&image);
    for row in 0..H {
        for col in 0..W {
            let px = image.pixels[row * W + col];
            let lum =
                0.2126 * f64::from(px[0]) + 0.7152 * f64::from(px[1]) + 0.0722 * f64::from(px[2]);
            let dx = col as f64 - 63.5;
            let dy = row as f64 - 63.5;
            let r = (dx * dx + dy * dy).sqrt();
            lum_sum += lum * r;
            r_sum += lum;
        }
    }
    if !r_sum.is_finite() || r_sum <= 0.0 {
        return Err(LabError("Cherenkov image has no light".into()));
    }
    let radius_read = lum_sum / r_sum;
    let angle_read = radius_read / radius_max * theta_max;
    for s in &sums {
        if !s.is_finite() || *s <= 0.0 {
            return Err(LabError("Cherenkov image has a zero colour channel".into()));
        }
    }
    let red_to_blue = (sums[2] / sums[0]).ln();

    let mut spectrum = Vec::new();
    for k in 0..=150 {
        let lambda = 400.0e-9 + 300.0e-9 * k as f64 / 150.0;
        let d = ne(cherenkov::frank_tamm_density(
            beta,
            n,
            alpha,
            Length::new(lambda),
        ))?;
        spectrum.push((lambda * 1.0e9, d));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "frank_tamm_spectrum",
            "wavelength (nm)",
            "d^2N/(dx dlambda) (m^-2)",
            spectrum,
        )],
        checks: vec![
            Check::absolute(
                "Cherenkov angle from phase matching (rad)",
                &["PH-08-066"],
                (
                    Evidence::Analytic,
                    "n beta cos(theta) = 1 solved by bisection (independent of acos)",
                ),
                theta,
                theta_root,
                1e-12,
            ),
            Check::relative(
                "photons per length over 400-700 nm (m^-1)",
                &["PH-08-066"],
                (
                    Evidence::Analytic,
                    "Simpson integral of Frank-Tamm equals 2 pi alpha (1 - 1/(beta^2 n^2)) (1/lambda_min - 1/lambda_max)",
                ),
                photons,
                photons_expected,
                1e-6,
            ),
            Check::absolute(
                "photons at threshold beta = 1/n (m^-1)",
                &["PH-08-066"],
                (
                    Evidence::Invariant,
                    "no radiation at the threshold beta n = 1",
                ),
                below,
                0.0,
                0.0,
            ),
            Check::absolute(
                "cone angle read back from image radius (rad)",
                &["PH-08-066"],
                (
                    Evidence::Analytic,
                    "luminance centroid radius mapped by the caption angular scale equals the emission angle",
                ),
                angle_read,
                theta_root,
                0.02,
            ),
            Check::absolute(
                "ln(blue/red) colour ratio of the cone image (1)",
                &["PH-08-066"],
                (
                    Evidence::Analytic,
                    "CIE 1931 linear sRGB of the 1/lambda^2 spectrum; pixel colour ratio read back from the image",
                ),
                red_to_blue,
                (spectrum_rgb[2] / spectrum_rgb[0]).ln(),
                1e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_gain(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g0 = p.si_value("optmat.nonlinear.gain_small_signal")?;
    let i_sat = p.si_value("optmat.nonlinear.gain_saturation_intensity")?;
    let length = Length::new(1.0);
    let i_in = 0.01 * i_sat;
    let profile = ne(gain::saturated_profile(i_in, g0, i_sat, length, 400))?;
    let final_i = profile
        .last()
        .map(|p| p.1)
        .ok_or_else(|| LabError("empty gain profile".into()))?;
    // Independent exact implicit solution of dI/dz = g0 I / (1 + I/I_sat), in x = I/I_sat.
    let x0 = i_in / i_sat;
    let rhs = x0.ln() + x0 + g0 * length.value();
    let x_exact = bisect(x0, x0 * (g0 * length.value()).exp(), |x| x.ln() + x - rhs)?;
    let exact = x_exact * i_sat;
    // Small-signal limit.
    let tiny = 1.0e-8 * i_sat;
    let small_out = ne(gain::propagate_saturated(tiny, g0, i_sat, length, 2000))?;
    let small_expected = tiny * (g0 * length.value()).exp();
    let g = ne(gain::gain_coefficient(1e-20, 2.0e24, 0.5e24, 1.0))?;
    let _ = g;
    Ok(LabOutput {
        series: vec![Series::new(
            "saturated_gain",
            "z (m)",
            "intensity (W m^-2)",
            profile,
        )],
        checks: vec![
            Check::relative(
                "saturated output intensity (W m^-2)",
                &["PH-08-067"],
                (
                    Evidence::Analytic,
                    "exact integral ln I + I/I_sat = ln I0 + I0/I_sat + g0 L solved by bisection; model uses RK4",
                ),
                final_i,
                exact,
                1e-7,
            ),
            Check::relative(
                "small-signal output intensity (W m^-2)",
                &["PH-08-067"],
                (
                    Evidence::Analytic,
                    "I << I_sat limit of dI/dz = g0 I / (1 + I/I_sat): I_out = I_in exp(g0 L)",
                ),
                small_out,
                small_expected,
                1e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_laser(p: &ParamSet) -> Result<LabOutput, LabError> {
    let pump_scale = p.si_value("optmat.nonlinear.laser_pump_scale")?;
    let r2 = p.si_value("optmat.nonlinear.laser_mirror_reflectivity")?;
    let alpha = p.si_value("optmat.nonlinear.laser_loss_coefficient")?;
    let r1 = 0.99;
    let length = Length::new(0.1);
    let g_th = ne(laser::threshold_gain(
        InverseLength::new(alpha),
        r1,
        r2,
        length,
    ))?;
    let g_root = bisect(alpha, alpha + 20.0, |g| {
        r1 * r2 * (2.0 * (g - alpha) * length.value()).exp() - 1.0
    })?;
    let sigma = 1.0e-20;
    let v = 2.0e8;
    let tau = 1.0e-4;
    let n_th = g_th / sigma;
    let tau_c = 1.0 / (v * g_th);
    let pump_th = n_th / tau;
    let rp = pump_scale * pump_th;
    let make = |pump_rate: f64| RateParameters {
        pump_rate,
        upper_lifetime: tau,
        cross_section: sigma,
        light_speed: v,
        photon_lifetime: tau_c,
        initial_inversion: n_th,
        initial_photons: 1.0e12,
    };
    let params = make(rp);
    let (n_ss, phi_ss) = ne(laser::steady_state(&params))?;
    let expected_phi = if rp <= pump_th {
        0.0
    } else {
        (rp - n_th / tau) / (sigma * v * n_th)
    };
    let expected_n = if rp <= pump_th { rp * tau } else { n_th };
    let traj = ne(laser::integrate_rates(&params, tau_c / 10.0, 2000))?;

    let mut sweep = Vec::with_capacity(61);
    for k in 0..=60 {
        let s = 3.0 * k as f64 / 60.0; // pump in units of threshold
        let sp = make(s * pump_th);
        let (_, phi) = ne(laser::steady_state(&sp))?;
        sweep.push((s, phi));
    }
    let traj_series: Vec<(f64, f64)> = traj.iter().map(|&(t, _, phi)| (t, phi)).collect();
    Ok(LabOutput {
        series: vec![
            Series::new(
                "laser_output_vs_pump",
                "pump / threshold pump (1)",
                "steady photon density (m^-3)",
                sweep,
            ),
            Series::new(
                "laser_turn_on",
                "time (s)",
                "photon density (m^-3)",
                traj_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "threshold gain g_th (m^-1)",
                &["PH-08-068"],
                (
                    Evidence::Analytic,
                    "round-trip condition R1 R2 exp(2(g - alpha_loss)L) = 1 solved by bisection",
                ),
                g_th,
                g_root,
                1e-10,
            ),
            Check::relative(
                "steady-state photon density (m^-3)",
                &["PH-08-068"],
                (
                    Evidence::Analytic,
                    "dphi/dt = 0 gives N = 1/(sigma v tau_c) and phi = (R_p - N/tau)/(sigma v N) above threshold",
                ),
                phi_ss,
                expected_phi,
                1e-6,
            ),
            Check::relative(
                "steady-state inversion N (m^-3)",
                &["PH-08-068"],
                (
                    Evidence::Analytic,
                    "dN/dt = dphi/dt = 0; above threshold N is clamped at 1/(sigma v tau_c)",
                ),
                n_ss,
                expected_n,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_kerr(p: &ParamSet) -> Result<LabOutput, LabError> {
    let n2 = p.si_value("optmat.nonlinear.kerr_n2")?;
    let intensity = p.si_value("optmat.nonlinear.kerr_intensity")?;
    let length = Length::new(p.si_value("optmat.nonlinear.kerr_length")?);
    let wavelength = Length::new(p.si_value("optmat.nonlinear.kerr_wavelength")?);
    let k_const = p.si_value("optmat.nonlinear.kerr_birefringence_constant")?;
    let n0 = 1.45;
    let profile = ne(kerr::integrate_phase(
        n0, n2, intensity, length, wavelength, 200,
    ))?;
    let total = profile.last().map(|p| p.1).unwrap_or(0.0);
    let k0 = 2.0 * PI / wavelength.value();
    let nonlinear = total - k0 * n0 * length.value();
    let nonlinear_expected = k0 * n2 * intensity * length.value();
    let retardance = ne(kerr::kerr_retardance(
        wavelength, k_const, intensity, length,
    ))?;
    let retardance_expected = 2.0 * PI * k_const * intensity * length.value();
    let delta_n_1 = ne(kerr::kerr_birefringence(wavelength, k_const, intensity))?;
    let delta_n_2 = ne(kerr::kerr_birefringence(
        Length::new(2.0 * wavelength.value()),
        k_const,
        intensity,
    ))?;
    let mut retardance_curve = Vec::with_capacity(41);
    for k in 0..=40 {
        let i = intensity * k as f64 / 40.0;
        let d = ne(kerr::kerr_retardance(wavelength, k_const, i, length))?;
        retardance_curve.push((i, d));
    }
    Ok(LabOutput {
        series: vec![
            Series::new("kerr_phase", "z (m)", "phase (rad)", profile),
            Series::new(
                "kerr_retardance",
                "intensity (W m^-2)",
                "retardance (rad)",
                retardance_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "nonlinear phase shift (rad)",
                &["PH-08-069"],
                (
                    Evidence::Analytic,
                    "integral of k0 (n0 + n2 I) dz minus k0 n0 L equals k0 n2 I L",
                ),
                nonlinear,
                nonlinear_expected,
                1e-6,
            ),
            Check::relative(
                "Kerr-induced retardance (rad)",
                &["PH-08-072"],
                (
                    Evidence::Analytic,
                    "delta = 2 pi L (lambda K I) / lambda = 2 pi K I L",
                ),
                retardance,
                retardance_expected,
                1e-12,
            ),
            Check::relative(
                "birefringence at 2 lambda divided by at lambda (1)",
                &["PH-08-072"],
                (
                    Evidence::Analytic,
                    "the constitutive law Delta n = lambda K I scales linearly with wavelength",
                ),
                delta_n_2 / delta_n_1,
                2.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_spm(p: &ParamSet) -> Result<LabOutput, LabError> {
    let n2 = p.si_value("optmat.nonlinear.spm_n2")?;
    let i_peak = p.si_value("optmat.nonlinear.spm_intensity_peak")?;
    let pulse = Time::new(p.si_value("optmat.nonlinear.spm_pulse_width")?);
    let length = Length::new(p.si_value("optmat.nonlinear.spm_length")?);
    let wavelength = Length::new(p.si_value("optmat.nonlinear.spm_wavelength")?);
    const SAMPLES: usize = 1024;
    let spectrum = ne(spm::spm_spectrum(
        i_peak, pulse, n2, length, wavelength, SAMPLES,
    ))?;
    let window = 16.0 * pulse.value();
    let df = 1.0 / window;
    let mut m0 = 0.0;
    let mut m1 = 0.0;
    let mut m2 = 0.0;
    for &(f, s) in &spectrum {
        let w = s * df;
        m0 += w;
        m1 += w * f;
        m2 += w * f * f;
    }
    let mean_f = m1 / m0;
    let var_f = m2 / m0 - mean_f * mean_f;
    let expected_energy = i_peak * pulse.value() * PI.sqrt();
    let b = ne(kerr::nonlinear_phase_shift(n2, i_peak, length, wavelength))?;
    let expected_var = 1.0 / (8.0 * PI * PI * pulse.value().powi(2))
        * (1.0 + 4.0 * b * b / (3.0_f64 * 3.0_f64.sqrt()));

    let linear = ne(spm::spm_spectrum(
        i_peak, pulse, 0.0, length, wavelength, SAMPLES,
    ))?;
    let linear_fwhm = ne(spm::spectral_fwhm(&linear))?;
    let linear_expected = LN_2.sqrt() / (PI * pulse.value());

    let mut series = Vec::new();
    let step = 4;
    for chunk in spectrum.chunks(step) {
        if let Some(&(f, s)) = chunk.first() {
            series.push((f * 1e-12, s));
        }
    }
    Ok(LabOutput {
        series: vec![Series::new(
            "spm_spectrum",
            "frequency offset (THz)",
            "spectral fluence density (J m^-2 Hz^-1)",
            series,
        )],
        checks: vec![
            Check::relative(
                "spectral energy integral (J m^-2)",
                &["PH-08-071"],
                (
                    Evidence::Invariant,
                    "Parseval: integral |E(f)|^2 df equals the pulse fluence I0 tau sqrt(pi)",
                ),
                m0,
                expected_energy,
                1e-5,
            ),
            Check::relative(
                "linear-limit spectral FWHM (Hz)",
                &["PH-08-071"],
                (
                    Evidence::Analytic,
                    "Fourier transform of a Gaussian with I(t)=I0 exp(-t^2/tau^2) has FWHM sqrt(ln 2)/(pi tau)",
                ),
                linear_fwhm,
                linear_expected,
                2e-2,
            ),
            Check::relative(
                "spectral variance <f^2> (Hz^2)",
                &["PH-08-071"],
                (
                    Evidence::Analytic,
                    "phase-modulated Gaussian: Var(f) = 1/(8 pi^2 tau^2) (1 + 4 B^2 / 3^(3/2)), B = k0 n2 I L",
                ),
                var_f,
                expected_var,
                1e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_shg(p: &ParamSet) -> Result<LabOutput, LabError> {
    let d_eff = p.si_value("optmat.nonlinear.shg_d_eff")?;
    let length = Length::new(p.si_value("optmat.nonlinear.shg_length")?);
    let intensity = p.si_value("optmat.nonlinear.shg_intensity")?;
    let delta_k = p.si_value("optmat.nonlinear.shg_phase_mismatch")?;
    let wavelength = Length::new(p.si_value("optmat.nonlinear.shg_wavelength")?);
    let c = Velocity::new(p.si_value("const.c")?);
    let eps0 = p.si_value("const.epsilon_0")?;
    let n_index = 1.65;
    let kappa = ne(shg::coupling_with_speed(d_eff, wavelength, n_index, c))?;
    let e0 = (2.0 * intensity / (n_index * eps0 * c.value())).sqrt();
    const STEPS: usize = 600;
    let path = ne(shg::solve(
        Complex64::real(e0),
        Complex64::ZERO,
        kappa,
        delta_k,
        length,
        STEPS,
    ))?;
    let last = path
        .last()
        .ok_or_else(|| LabError("empty SHG path".into()))?;
    // Analytic phase-matched solution.
    let arg = kappa * e0 * length.value() / 2.0_f64.sqrt();
    let analytic_conversion = arg.tanh().powi(2);
    let flux = e0 * e0;
    let drift = path
        .iter()
        .map(|s| ((s.a1.norm_sqr() + 2.0 * s.a2.norm_sqr() - flux) / flux).abs())
        .fold(0.0_f64, f64::max);
    // Low-conversion phase-mismatch check: ratio = sinc^2(delta_k L / 2).
    let kappa_small = 1.0e-3 * kappa;
    let zero = ne(shg::solve(
        Complex64::real(e0),
        Complex64::ZERO,
        kappa_small,
        0.0,
        length,
        400,
    ))?;
    let dk_test = PI / length.value();
    let mismatched = ne(shg::solve(
        Complex64::real(e0),
        Complex64::ZERO,
        kappa_small,
        dk_test,
        length,
        400,
    ))?;
    let c0 = zero.last().map(|s| s.conversion).unwrap_or(0.0);
    let cd = mismatched.last().map(|s| s.conversion).unwrap_or(0.0);
    let ratio = cd / c0;
    let x = dk_test * length.value() / 2.0;
    let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
    let sinc_sq = sinc * sinc;

    // Camera image: SHG beam spot at half the fundamental wavelength.
    const W: usize = 128;
    const H: usize = 128;
    let out_nm = (wavelength.value() * 0.5) * 1.0e9;
    let color_xyz = xyz_of(|nm| {
        let d = (nm - out_nm) / 3.0;
        (-0.5 * d * d).exp()
    });
    let color_rgb = xyz_to_linear_srgb(color_xyz);
    // Conversion versus local intensity on 24 radius bins.
    let mut bins: Vec<(f64, f64)> = Vec::new();
    let w_px = 26.0_f64;
    for k in 0..=24 {
        let r = k as f64 * 3.0 / 24.0; // radius in units of waist
        let local_i = intensity * (-2.0 * r * r).exp();
        let step_path = ne(shg::solve(
            Complex64::real((2.0 * local_i / (n_index * eps0 * c.value())).sqrt()),
            Complex64::ZERO,
            kappa,
            delta_k,
            length,
            160,
        ))?;
        let conv = step_path.last().map(|s| s.conversion).unwrap_or(0.0);
        bins.push((r, conv));
    }
    let conv_at = |r_over_w: f64| -> f64 {
        let u = (r_over_w * 24.0 / 3.0).clamp(0.0, 24.0);
        let i = (u.floor() as usize).min(23);
        let f = u - i as f64;
        bins[i].1 * (1.0 - f) + bins[i + 1].1 * f
    };
    let mut xyz = Vec::with_capacity(W * H);
    for row in 0..H {
        for col in 0..W {
            let dx = (col as f64 - 63.5) / w_px;
            let dy = (row as f64 - 63.5) / w_px;
            let r = (dx * dx + dy * dy).sqrt();
            let local_i = intensity * (-2.0 * r * r).exp();
            let conv = conv_at(r);
            let sh_i = conv * local_i;
            let scale = sh_i / intensity;
            xyz.push([
                color_xyz[0] * scale,
                color_xyz[1] * scale,
                color_xyz[2] * scale,
            ]);
        }
    }
    let image = LabImage::from_xyz(
        "shg_spot",
        format!(
            "second-harmonic beam spot at {out_nm:.0} nm; linear sRGB, white = intensity {intensity:.2e} W m^-2; conversion {:.3} at peak",
            last.conversion
        ),
        W,
        H,
        &xyz,
        color_xyz[1].max(1e-30),
    )?;
    let mut r_mean = 0.0;
    let mut g_mean = 0.0;
    let mut b_mean = 0.0;
    for px in &image.pixels {
        r_mean += f64::from(px[0]);
        g_mean += f64::from(px[1]);
        b_mean += f64::from(px[2]);
    }
    let green_fraction = g_mean / (r_mean + g_mean + b_mean).max(1e-300);
    let expected_green_fraction =
        color_rgb[1] / (color_rgb[0] + color_rgb[1] + color_rgb[2]).max(1e-300);

    let series: Vec<(f64, f64)> = path
        .iter()
        .step_by(6)
        .map(|s| (s.z, s.conversion))
        .collect();
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "shg_conversion",
            "z (m)",
            "energy conversion to 2 omega (1)",
            series,
        )],
        checks: vec![
            Check::relative(
                "phase-matched conversion at output (1)",
                &["PH-08-070"],
                (
                    Evidence::Analytic,
                    "sech/tanh solution: conversion = tanh^2(kappa A0 L / sqrt(2))",
                ),
                last.conversion,
                analytic_conversion,
                1e-6,
            ),
            Check::absolute(
                "Manley-Rowe invariant drift |A1|^2+2|A2|^2 (1)",
                &["PH-08-070"],
                (
                    Evidence::Invariant,
                    "photon number conservation: |A1(0)|^2 = |A1(z)|^2 + 2 |A2(z)|^2",
                ),
                drift,
                0.0,
                1e-8,
            ),
            Check::relative(
                "low-conversion phase-mismatch factor (1)",
                &["PH-08-070"],
                (
                    Evidence::Analytic,
                    "undepleted SHG gives |A2(L)|^2 / |A2(L, dk=0)|^2 = sinc^2(dk L / 2)",
                ),
                ratio,
                sinc_sq,
                5e-3,
            ),
            Check::relative(
                "image green channel fraction (1)",
                &["PH-08-070"],
                (
                    Evidence::Analytic,
                    "every pixel is monochromatic at half the fundamental wavelength; read back G/(R+G+B) of the CIE linear-sRGB pixels",
                ),
                green_fraction,
                expected_green_fraction,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_two_photon(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sigma2 = p.si_value("optmat.nonlinear.two_photon_cross_section")?;
    let density = p.si_value("optmat.nonlinear.two_photon_number_density")?;
    let intensity = p.si_value("optmat.nonlinear.two_photon_intensity")?;
    let length = Length::new(p.si_value("optmat.nonlinear.two_photon_length")?);
    let wavelength = Length::new(p.si_value("optmat.nonlinear.two_photon_wavelength")?);
    let waist = Length::new(p.si_value("optmat.nonlinear.two_photon_waist")?);
    let h = p.si_value("const.h")?;
    let c = p.si_value("const.c")?;
    let photon_energy = h * c / wavelength.value();
    let beta = ne(two_photon::beta_from_sigma2(sigma2, density, photon_energy))?;
    let profile = ne(two_photon::profile_rk4(intensity, beta, length, 400))?;
    let final_i = profile.last().map(|p| p.1).unwrap_or(0.0);
    let analytic = intensity / (1.0 + beta * intensity * length.value());
    let rate = ne(two_photon::excitation_rate(
        sigma2,
        density,
        intensity,
        photon_energy,
    ))?;
    let energy_absorbed = 2.0 * photon_energy * rate;
    let expected_absorbed = sigma2 * density * intensity * intensity / photon_energy;

    const W: usize = 128;
    const H: usize = 128;
    const R_MAX: f64 = 3.0e-6;
    let color_xyz = xyz_of(|nm| (-0.5 * ((nm - 520.0) / 18.0).powi(2)).exp());
    let mut xyz = Vec::with_capacity(W * H);
    let scale = 1.0e11;
    for row in 0..H {
        for col in 0..W {
            let dx = (col as f64 - 63.5) * (R_MAX / 64.0);
            let dy = (row as f64 - 63.5) * (R_MAX / 64.0);
            let r2 = dx * dx + dy * dy;
            let local_i = intensity * (-2.0 * r2 / (waist.value() * waist.value())).exp();
            let signal = beta * local_i * local_i * length.value() / scale;
            xyz.push([
                color_xyz[0] * signal,
                color_xyz[1] * signal,
                color_xyz[2] * signal,
            ]);
        }
    }
    let image = LabImage::from_xyz(
        "two_photon_fluorescence",
        format!(
            "two-photon fluorescence image (520 nm, linear sRGB) of a Gaussian focus, I^2 profile; waist {:.2} um, peak intensity {:.2e} W m^-2",
            waist.value() * 1e6,
            intensity
        ),
        W,
        H,
        &xyz,
        color_xyz[1].max(1e-30),
    )?;
    let row = H / 2;
    let values: Vec<f64> = (0..W)
        .map(|col| {
            let px = image.pixels[row * W + col];
            f64::from(px[0]) + f64::from(px[1]) + f64::from(px[2])
        })
        .collect();
    let (_, left, right) =
        fwhm_samples(&values).ok_or_else(|| LabError("two-photon image has no peak".into()))?;
    let pixel_size = R_MAX / 64.0;
    let fwhm_read = (right - left) * pixel_size;
    let fwhm_expected = waist.value() * LN_2.sqrt();

    let mut series_spectrum = Vec::new();
    for k in 0..=80 {
        let lam = 450.0e-9 + 350.0e-9 * k as f64 / 80.0;
        let e = h * c / lam;
        let b = ne(two_photon::beta_from_sigma2(sigma2, density, e))?;
        series_spectrum.push((lam * 1e9, b));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "two_photon_attenuation",
                "z (m)",
                "intensity (W m^-2)",
                profile,
            ),
            Series::new(
                "two_photon_beta",
                "wavelength (nm)",
                "beta (m W^-1)",
                series_spectrum,
            ),
        ],
        checks: vec![
            Check::relative(
                "absorbed power density 2 h nu * excitation rate (W m^-3)",
                &["PH-08-096"],
                (
                    Evidence::Analytic,
                    "two photons per event: 2 h nu * (1/2) sigma_2 N (I/h nu)^2 = sigma_2 N I^2 / (h nu)",
                ),
                energy_absorbed,
                expected_absorbed,
                1e-12,
            ),
            Check::relative(
                "transmitted intensity after RK4 (W m^-2)",
                &["PH-08-096"],
                (
                    Evidence::Analytic,
                    "solution of dI/dz = -beta I^2: I(L) = I0 / (1 + beta I0 L)",
                ),
                final_i,
                analytic,
                1e-7,
            ),
            Check::relative(
                "fluorescence image FWHM (m)",
                &["PH-08-096"],
                (
                    Evidence::Analytic,
                    "I^2 fluorescence of a Gaussian I = I0 exp(-2r^2/w^2) has FWHM w sqrt(ln 2); read from image pixels",
                ),
                fwhm_read,
                fwhm_expected,
                0.06,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_radiation(p: &ParamSet) -> Result<LabOutput, LabError> {
    let irradiance = p.si_value("optmat.nonlinear.radiation_irradiance")?;
    let reflectance = p.si_value("optmat.nonlinear.radiation_reflectance")?;
    let c = Velocity::new(p.si_value("const.c")?);
    let h = p.si_value("const.h")?;
    let pressure = ne(radiation::radiation_pressure(irradiance, reflectance, c))?;
    let lambda_ref = 500.0e-9;
    let photon_energy = h * c.value() / lambda_ref;
    let photon_flux = irradiance / photon_energy;
    let photon_pressure = photon_flux * (1.0 + reflectance) * (photon_energy / c.value());

    // Broadband: two spectral bands with different reflectances.
    let bands = [
        (Length::new(500.0e-9), 0.55 * irradiance, reflectance),
        (Length::new(1000.0e-9), 0.45 * irradiance, reflectance * 0.5),
    ];
    let broadband = ne(radiation::broadband_radiation_pressure(&bands, c))?;
    let mut expected_broadband = 0.0;
    for &(lambda, power, r) in &bands {
        let e = h * c.value() / lambda.value();
        let flux = power / e;
        expected_broadband += flux * (h / lambda.value()) * (1.0 + r);
    }

    let mut curve = Vec::with_capacity(51);
    for k in 0..=50 {
        let i = 2.0 * irradiance * k as f64 / 50.0;
        let val = ne(radiation::radiation_pressure(i, reflectance, c))?;
        curve.push((i, val.value() * 1e6));
    }
    Ok(LabOutput {
        series: vec![Series::new(
            "radiation_pressure_vs_irradiance",
            "irradiance (W m^-2)",
            "pressure (uPa)",
            curve,
        )],
        checks: vec![
            Check::relative(
                "radiation pressure by photon momentum (Pa)",
                &["PH-08-073"],
                (
                    Evidence::Analytic,
                    "photon flux I/(h nu) times momentum h/lambda times (1 + R); h nu / lambda = h c / lambda^2 gives I(1+R)/c",
                ),
                pressure.value(),
                photon_pressure,
                1e-10,
            ),
            Check::relative(
                "broadband radiation pressure (Pa)",
                &["PH-08-074"],
                (
                    Evidence::Analytic,
                    "sum over spectral bands of photon momentum flux (1+R_i) I_i / c",
                ),
                broadband.value(),
                expected_broadband,
                1e-10,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_tweezers(p: &ParamSet) -> Result<LabOutput, LabError> {
    let power = p.si_value("optmat.nonlinear.tweezers_power")?;
    let na = p.si_value("optmat.nonlinear.tweezers_na")?;
    let radius = Length::new(p.si_value("optmat.nonlinear.tweezers_particle_radius")?);
    let c = Velocity::new(p.si_value("const.c")?);
    let eps0 = p.si_value("const.epsilon_0")?;
    let h = p.si_value("const.h")?;
    let lambda = Length::new(1064.0e-9);
    let n_particle = 1.45;
    let n_medium = 1.333;
    let eta = 1.0e-3;
    let waist = ne(tweezers::gaussian_waist(lambda, na))?;
    let alpha = ne(tweezers::polarizability(radius, n_particle, n_medium, eps0))?;
    let i0 = ne(tweezers::gaussian_peak_intensity(power, waist))?;
    let sigma = ne(tweezers::scattering_cross_section(
        radius, lambda, n_particle, n_medium,
    ))?;
    let f_sca = ne(tweezers::scattering_force(sigma, i0, n_medium, c))?;
    let k_trap = ne(tweezers::trap_stiffness(
        alpha, power, waist, n_medium, c, eps0,
    ))?;

    let r_check = Length::new(0.2 * waist.value());
    let f_grad = ne(tweezers::gradient_force(
        alpha,
        ne(tweezers::gaussian_gradient(power, waist, r_check))?,
        n_medium,
        c,
        eps0,
    ))?;
    let eps_r = 1.0e-4 * waist.value();
    let u_plus = ne(tweezers::dipole_potential(
        alpha,
        ne(tweezers::gaussian_intensity(
            power,
            waist,
            Length::new(r_check.value() + eps_r),
        ))?,
        n_medium,
        c,
        eps0,
    ))?;
    let u_minus = ne(tweezers::dipole_potential(
        alpha,
        ne(tweezers::gaussian_intensity(
            power,
            waist,
            Length::new(r_check.value() - eps_r),
        ))?,
        n_medium,
        c,
        eps0,
    ))?;
    let grad_expected = -(u_plus.value() - u_minus.value()) / (2.0 * eps_r);

    let photon_energy = h * c.value() / lambda.value();
    let photon_flux = i0 / photon_energy;
    let momentum_flux = photon_flux * (h / lambda.value());
    let f_sca_expected = n_medium * sigma.value() * momentum_flux;

    // Overdamped motion in an effective 1D Gaussian focus; equilibrium force balance.
    let gamma = 6.0 * PI * eta * radius.value();
    let force = |z: f64| -> Result<f64, LabError> {
        let grad = ne(tweezers::gradient_force(
            alpha,
            ne(tweezers::gaussian_gradient(power, waist, Length::new(z)))?,
            n_medium,
            c,
            eps0,
        ))?;
        Ok(grad.value() + f_sca.value())
    };
    let mut z = 0.0;
    let tau_p = gamma / k_trap;
    let dt = tau_p / 20.0;
    for _ in 0..400 {
        let k1 = force(z)? / gamma;
        let k2 = force(z + 0.5 * dt * k1)? / gamma;
        let k3 = force(z + 0.5 * dt * k2)? / gamma;
        let k4 = force(z + dt * k3)? / gamma;
        z += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let z_root = bisect(0.0, waist.value(), |zz| force(zz).unwrap_or(f64::NAN))?;

    let mut force_curve = Vec::with_capacity(81);
    for k in 0..=80 {
        let r = -2.0 * waist.value() + 4.0 * waist.value() * k as f64 / 80.0;
        let fg = ne(tweezers::gradient_force(
            alpha,
            ne(tweezers::gaussian_gradient(power, waist, Length::new(r)))?,
            n_medium,
            c,
            eps0,
        ))?;
        force_curve.push((r * 1e9, fg.value() * 1e15));
    }
    let mut potential_curve = Vec::with_capacity(81);
    for k in 0..=80 {
        let r = -2.0 * waist.value() + 4.0 * waist.value() * k as f64 / 80.0;
        let u = ne(tweezers::dipole_potential(
            alpha,
            ne(tweezers::gaussian_intensity(power, waist, Length::new(r)))?,
            n_medium,
            c,
            eps0,
        ))?;
        potential_curve.push((r * 1e9, u.value() * 1e21));
    }
    let _ = (f_grad, k_trap);
    Ok(LabOutput {
        series: vec![
            Series::new(
                "tweezers_gradient_force",
                "displacement (nm)",
                "F_grad (fN)",
                force_curve,
            ),
            Series::new(
                "tweezers_potential",
                "displacement (nm)",
                "U (zJ)",
                potential_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "gradient force vs -dU/dr (N)",
                &["PH-08-075"],
                (
                    Evidence::Analytic,
                    "central difference of the dipole potential U = -alpha I / (2 n_m c eps0) with step 1e-4 w",
                ),
                f_grad.value(),
                grad_expected,
                1e-6,
            ),
            Check::relative(
                "scattering force vs photon momentum flux (N)",
                &["PH-08-075"],
                (
                    Evidence::Analytic,
                    "photon flux I/(h nu) times momentum h/lambda times n_m sigma_sca",
                ),
                f_sca.value(),
                f_sca_expected,
                1e-10,
            ),
            Check::relative(
                "overdamped equilibrium displacement (m)",
                &["PH-08-075"],
                (
                    Evidence::Analytic,
                    "dz/dt = (F_grad + F_sca)/(6 pi eta a) integrated to z = 0.99 nm; force-balance root found by bisection",
                ),
                z,
                z_root,
                1e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

fn run_nearfield(p: &ParamSet) -> Result<LabOutput, LabError> {
    let tip_radius = p.si_value("optmat.nonlinear.nearfield_tip_radius")?;
    let height = p.si_value("optmat.nonlinear.nearfield_tip_height")?;
    let period = Length::new(200.0e-9);
    let wavelength = Length::new(500.0e-9);
    let n_sub = 1.0;
    let kx = 2.0 * PI / period.value();
    let decay = ne(nearfield::decay_length_from_kx(kx, wavelength, n_sub))?;
    let k0 = 2.0 * PI / wavelength.value();
    let kz_root = bisect(0.0, kx, |kz| kx * kx - kz * kz - n_sub * n_sub * k0 * k0)?;
    let decay_expected = 1.0 / kz_root;
    let transfer = ne(nearfield::tip_transfer(kx, tip_radius))?;
    // Independent 2D disk average of cos(kx rho cos phi).
    let rings = 200usize;
    let spokes = 240usize;
    let mut sum = 0.0;
    let mut weight = 0.0;
    for i in 0..rings {
        let rho = tip_radius * (i as f64 + 0.5) / rings as f64;
        for j in 0..spokes {
            let phi = 2.0 * PI * (j as f64 + 0.5) / spokes as f64;
            sum += (kx * rho * phi.cos()).cos() * rho;
            weight += rho;
        }
    }
    let transfer_expected = sum / weight;

    let contrast = ne(nearfield::near_field_contrast(
        period,
        Length::new(tip_radius),
        Length::new(height),
        decay,
    ))?;
    let contrast_expected = (-height / decay_expected).exp() * transfer_expected;

    const W: usize = 128;
    const H: usize = 128;
    let mut field = Vec::with_capacity(W * H);
    let mut surface = Vec::with_capacity(W * H);
    for row in 0..H {
        for col in 0..W {
            let x = 2.0 * period.value() * col as f64 / (W - 1) as f64;
            let y = 2.0 * period.value() * row as f64 / (H - 1) as f64;
            let s = (kx * x).cos() * (kx * y).cos();
            surface.push(s);
            field.push(contrast * s);
        }
    }
    let image = LabImage::false_color(
        "near_field_scan",
        format!(
            "near-field scanning image of cos(kx x)cos(kx y), period 200 nm, tip radius {:.0} nm, height {:.0} nm; false colour of measured harmonic field in -1..1 (dimensionless)",
            tip_radius * 1e9,
            height * 1e9
        ),
        W,
        H,
        &field,
        (-1.0, 1.0),
    )?;
    let mut sum_field_sq = 0.0;
    let mut sum_surface_sq = 0.0;
    for (px, &s) in image.pixels.iter().zip(surface.iter()) {
        let t = invert_false_color(*px);
        let measured = 2.0 * t - 1.0;
        sum_field_sq += measured * measured;
        sum_surface_sq += s * s;
    }
    let contrast_read = ((sum_field_sq / sum_surface_sq).max(0.0)).sqrt();

    let mut height_curve = Vec::with_capacity(61);
    for k in 0..=60 {
        let h = 150.0e-9 * k as f64 / 60.0;
        let c = ne(nearfield::near_field_contrast(
            period,
            Length::new(tip_radius),
            Length::new(h),
            decay,
        ))?;
        height_curve.push((h * 1e9, c));
    }
    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "nearfield_contrast_vs_height",
            "height (nm)",
            "contrast (1)",
            height_curve,
        )],
        checks: vec![
            Check::relative(
                "evanescent decay length (m)",
                &["PH-08-076"],
                (
                    Evidence::Analytic,
                    "kz solved from kx^2 - kz^2 = n2^2 k0^2 by bisection; d = 1/kz",
                ),
                decay.value(),
                decay_expected,
                1e-10,
            ),
            Check::relative(
                "tip transfer 2 J1(k a)/(k a) (1)",
                &["PH-08-076"],
                (
                    Evidence::Analytic,
                    "area average of cos(kx rho cos phi) over a disk of radius a by midpoint quadrature",
                ),
                transfer,
                transfer_expected,
                1e-3,
            ),
            Check::relative(
                "contrast read back from false-colour image (1)",
                &["PH-08-076"],
                (
                    Evidence::Analytic,
                    "RMS of the decoded near-field image divided by RMS of the sampled surface harmonic equals exp(-h/d) * tip transfer",
                ),
                contrast_read,
                contrast_expected,
                2e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

/// All labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "optmat.nonlinear_photon_stats",
            title: "弱い光の光子統計（ショットノイズ）",
            terms: &["PH-08-004"],
            params: &[
                "optmat.nonlinear.quantum_mean_photons",
                "optmat.nonlinear.quantum_efficiency",
            ],
            run: run_photon_stats,
        },
        Lab {
            id: "optmat.nonlinear_cherenkov",
            title: "チェレンコフ円錐と 1/lambda^2 スペクトル",
            terms: &["PH-08-066"],
            params: &[
                "optmat.nonlinear.cherenkov_refractive_index",
                "optmat.nonlinear.cherenkov_beta",
            ],
            run: run_cherenkov,
        },
        Lab {
            id: "optmat.nonlinear_gain",
            title: "誘導放出による飽和増幅",
            terms: &["PH-08-067"],
            params: &[
                "optmat.nonlinear.gain_small_signal",
                "optmat.nonlinear.gain_saturation_intensity",
            ],
            run: run_gain,
        },
        Lab {
            id: "optmat.nonlinear_laser",
            title: "レーザー発振のしきい値と定常出力",
            terms: &["PH-08-068"],
            params: &[
                "optmat.nonlinear.laser_pump_scale",
                "optmat.nonlinear.laser_mirror_reflectivity",
                "optmat.nonlinear.laser_loss_coefficient",
            ],
            run: run_laser,
        },
        Lab {
            id: "optmat.nonlinear_kerr",
            title: "光カー効果と誘起複屈折",
            terms: &["PH-08-069", "PH-08-072"],
            params: &[
                "optmat.nonlinear.kerr_n2",
                "optmat.nonlinear.kerr_intensity",
                "optmat.nonlinear.kerr_length",
                "optmat.nonlinear.kerr_wavelength",
                "optmat.nonlinear.kerr_birefringence_constant",
            ],
            run: run_kerr,
        },
        Lab {
            id: "optmat.nonlinear_spm",
            title: "自己位相変調によるスペクトル広がり",
            terms: &["PH-08-071"],
            params: &[
                "optmat.nonlinear.spm_n2",
                "optmat.nonlinear.spm_intensity_peak",
                "optmat.nonlinear.spm_pulse_width",
                "optmat.nonlinear.spm_length",
                "optmat.nonlinear.spm_wavelength",
            ],
            run: run_spm,
        },
        Lab {
            id: "optmat.nonlinear_shg",
            title: "第二高調波発生と位相整合",
            terms: &["PH-08-070"],
            params: &[
                "optmat.nonlinear.shg_d_eff",
                "optmat.nonlinear.shg_length",
                "optmat.nonlinear.shg_intensity",
                "optmat.nonlinear.shg_phase_mismatch",
                "optmat.nonlinear.shg_wavelength",
            ],
            run: run_shg,
        },
        Lab {
            id: "optmat.nonlinear_two_photon",
            title: "二光子吸収と焦点蛍光",
            terms: &["PH-08-096"],
            params: &[
                "optmat.nonlinear.two_photon_cross_section",
                "optmat.nonlinear.two_photon_number_density",
                "optmat.nonlinear.two_photon_intensity",
                "optmat.nonlinear.two_photon_length",
                "optmat.nonlinear.two_photon_wavelength",
                "optmat.nonlinear.two_photon_waist",
            ],
            run: run_two_photon,
        },
        Lab {
            id: "optmat.nonlinear_radiation",
            title: "光圧と放射圧",
            terms: &["PH-08-073", "PH-08-074"],
            params: &[
                "optmat.nonlinear.radiation_irradiance",
                "optmat.nonlinear.radiation_reflectance",
            ],
            run: run_radiation,
        },
        Lab {
            id: "optmat.nonlinear_tweezers",
            title: "レイリー領域の光ピンセット",
            terms: &["PH-08-075"],
            params: &[
                "optmat.nonlinear.tweezers_power",
                "optmat.nonlinear.tweezers_na",
                "optmat.nonlinear.tweezers_particle_radius",
            ],
            run: run_tweezers,
        },
        Lab {
            id: "optmat.nonlinear_nearfield",
            title: "近接場のエバネッセント減衰と探針分解能",
            terms: &["PH-08-076"],
            params: &[
                "optmat.nonlinear.nearfield_tip_radius",
                "optmat.nonlinear.nearfield_tip_height",
            ],
            run: run_nearfield,
        },
    ]
}
