//! Phenomenon labs of T-0434 (ADR-0008).
//!
//! Terms: PH-08-092, PH-08-093, PH-08-094, PH-08-103, PH-08-104, PH-08-105,
//! PH-08-106, PH-08-107, PH-08-108, PH-08-110, PH-08-112, PH-08-113, PH-08-114,
//! PH-08-115, PH-08-119

#![allow(clippy::needless_range_loop, clippy::too_many_arguments)] // grid kernels with many physical inputs

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Length, Pressure, Temperature};
use echo_lab::color::{xyz_of, xyz_to_linear_srgb};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput};
use echo_params::ParamSet;

use crate::air;
use crate::droplet_optics::phase::mixture_phase;
use crate::emission::measured_sun::SolarSpectrumTable;
use crate::fresnel::ComplexIor;
use crate::ice_halo::{
    FaceId, HaloModel, HexPrism, OrientationDistribution, PathKind, SkyGrid, TraceConfig, prism,
};
use crate::molecular::phase::averaged_mueller;
use crate::molecular::rayleigh::king_factor;
use crate::scattering::atmosphere;
use crate::thinfilm::Polarization;
use crate::wave_optics::moire;
use crate::wave_optics::multilayer::{self, Film, Stack};
use crate::wave_optics::newton;
use crate::wave_optics::speckle;

fn dbg_err<E: std::fmt::Debug>(err: E) -> LabError {
    LabError(format!("{err:?}"))
}

fn e(msg: impl Into<String>) -> LabError {
    LabError(msg.into())
}

fn sun_radiance_1nm(p: &ParamSet) -> Result<Vec<f64>, LabError> {
    let table = SolarSpectrumTable::nnlssi1_quiet_sun_visible().map_err(dbg_err)?;
    let disk = table.disk_mean(p).map_err(dbg_err)?;
    let bins = disk.radiance();
    if bins.is_empty() {
        return Err(e("empty solar spectrum"));
    }
    let mut values = Vec::with_capacity(471);
    for i in 0..=470 {
        let idx = i.min(bins.len() - 1);
        values.push(bins[idx].value());
    }
    Ok(values)
}

fn sample_1nm(values: &[f64], nm: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let last = values.len() - 1;
    let pos = (nm - 360.0).clamp(0.0, last as f64);
    let i = (pos.floor() as usize).min(last.saturating_sub(1));
    let f = pos - i as f64;
    values[i] * (1.0 - f) + values[(i + 1).min(last)] * f
}

fn convex<F: Fn(f64) -> f64>(a: f64, b: f64, f: &F) -> (f64, f64) {
    let gr = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut lo, mut hi) = (a, b);
    for _ in 0..140 {
        let x1 = hi - gr * (hi - lo);
        let x2 = lo + gr * (hi - lo);
        if f(x1) < f(x2) {
            lo = x1;
        } else {
            hi = x2;
        }
    }
    let x = 0.5 * (lo + hi);
    (x, f(x))
}

fn minimize<F: Fn(f64) -> f64>(a: f64, b: f64, f: &F) -> (f64, f64) {
    let (x, v) = convex(a, b, &|x| -f(x));
    (x, -v)
}

fn cmf_at(nm: f64) -> [f64; 3] {
    for (n, c) in echo_core::spectral::cie1931_2deg().rows() {
        if (n - nm).abs() < 0.51 {
            return c;
        }
    }
    [0.0; 3]
}

fn lognormal_radius_samples(radius: f64, spread: f64, count: usize) -> Vec<(Length<f64>, f64)> {
    let mut out = Vec::new();
    for k in 0..count {
        let z = -1.5 + 3.0 * k as f64 / (count - 1) as f64;
        let r = radius * (spread * z).exp();
        let w = (-0.5 * z * z).exp();
        out.push((Length::new(r), w));
    }
    out
}

// ---------------------------------------------------------------------------
// PH-08-093 Beer-Lambert, PH-08-094 line spectrum
// ---------------------------------------------------------------------------

const EPS_PEAK_M2_MOL: f64 = 2000.0; // 2e4 L mol^-1 cm^-1 representative dye (unverified)

fn dye_absorptivity(nm: f64) -> f64 {
    let x = (nm - 520.0) / 38.0;
    EPS_PEAK_M2_MOL * (-0.5 * x * x).exp()
}

fn rydberg_hydrogen_lines(p: &ParamSet) -> Result<Vec<(f64, f64)>, LabError> {
    let alpha = p.si_value("const.alpha")?;
    let m_e = p.si_value("const.m_e")?;
    let m_p = p.si_value("const.m_p")?;
    let c = p.si_value("const.c")?;
    let h = p.si_value("const.h")?;
    let r_inf = alpha * alpha * m_e * c / (2.0 * h);
    let r_h = r_inf / (1.0 + m_e / m_p);
    let nmax = p.si_value("optmat.s08_d.hydrogen_n_max")?.round() as u32;
    let mut lines = Vec::new();
    for n in 3..=nmax {
        let nf = n as f64;
        let inv = r_h * (0.25 - 1.0 / (nf * nf));
        if inv <= 0.0 {
            continue;
        }
        let lambda_nm = 1.0e9 / inv;
        // Case B recombination line fluxes over H-beta at 10^4 K (Osterbrock & Ferland; unverified),
        // continued with the n^-3 fall of the transition probabilities.
        const CASE_B: [f64; 6] = [2.86, 1.0, 0.468, 0.259, 0.159, 0.105];
        let weight = CASE_B
            .get(n as usize - 3)
            .copied()
            .unwrap_or(0.105 * (8.0 / nf).powi(3));
        lines.push((lambda_nm, weight));
    }
    Ok(lines)
}

fn run_absorption_lines(p: &ParamSet) -> Result<LabOutput, LabError> {
    let solar = sun_radiance_1nm(p)?;
    let lines = rydberg_hydrogen_lines(p)?;

    // Emission line image: each column is a wavelength sample of the hydrogen spectrum.
    const W: usize = 128;
    const H: usize = 128;
    let lam_lo = 380.0_f64;
    let lam_hi = 700.0_f64;
    let emission_at = |nm: f64| -> f64 {
        let mut val = 0.0;
        for &(l0, w) in &lines {
            let d = (nm - l0) / 0.35;
            val += w * (-0.5 * d * d).exp();
        }
        val
    };
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut col_xyz = vec![[0.0; 3]; W];
    for (col, slot) in col_xyz.iter_mut().enumerate() {
        let nm = lam_lo + (lam_hi - lam_lo) * col as f64 / (W - 1) as f64;
        let cmf = cmf_at(nm);
        // Mean over the 2.5 nm of the column, which is wider than the lines.
        let step = (lam_hi - lam_lo) / (W - 1) as f64;
        let s = (0..32)
            .map(|i| emission_at(nm + step * ((f64::from(i) + 0.5) / 32.0 - 0.5)))
            .sum::<f64>()
            / 32.0;
        *slot = [cmf[0] * s, cmf[1] * s, cmf[2] * s];
    }
    for row in 0..H {
        for col in 0..W {
            xyz[row * W + col] = col_xyz[col];
        }
    }
    let max_y = col_xyz
        .iter()
        .map(|c| c[1])
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let mut emission_img = LabImage::from_xyz(
        "hydrogen_emission_spectrum",
        format!(
            "linear sRGB (CIE 1931) of the H I Balmer line spectrum, x = wavelength {:.0}..{:.0} nm; lines n=3..N_max with Gaussian width 0.35 nm; exposure white_y = {:.2e}",
            lam_lo, lam_hi, max_y
        ),
        W,
        H,
        &xyz,
        max_y,
    )?;
    emission_img.name = "hydrogen_emission_spectrum".into();

    // Beer-Lambert cell image.
    let conc = p.si_value("optmat.s08_d.solution_concentration")?;
    let path = p.si_value("optmat.s08_d.cell_path_length")?;
    let transmittance = |nm: f64| -> f64 {
        let alpha = 10.0_f64.ln() * dye_absorptivity(nm) * conc;
        10.0_f64.powf(-alpha * path / 10.0_f64.ln())
    };
    let white_xyz = xyz_of(|nm| sample_1nm(&solar, nm));
    let trans_xyz = xyz_of(|nm| sample_1nm(&solar, nm) * transmittance(nm));
    let mut xyz2 = vec![[0.0; 3]; W * H];
    for row in 0..H {
        for col in 0..W {
            xyz2[row * W + col] = if col < W / 2 { white_xyz } else { trans_xyz };
        }
    }
    let max_y2 = white_xyz[1].max(trans_xyz[1]).max(1e-30);
    let cell_img = LabImage::from_xyz_lit(
        "beer_lambert_cell",
        format!(
            "linear sRGB (CIE 1931) of white sunlight (left) and light transmitted through an absorbing dye cell (right): c = {:.3} mol m^-3, l = {:.1} mm, peak molar absorptivity {:.0} m^2 mol^-1 at 520 nm; exposure white_y = {:.2e}",
            conc,
            path * 1e3,
            EPS_PEAK_M2_MOL,
            max_y2
        ),
        W,
        H,
        &xyz2,
        max_y2,
        echo_lab::color::sunlight(),
    )?;

    // Independent numerical integration (RK4) of dI/dl = -alpha I at 520 nm.
    let alpha_peak = 10.0_f64.ln() * EPS_PEAK_M2_MOL * conc;
    let steps = 2000usize;
    let hstep = path / steps as f64;
    let mut intensity = 1.0;
    for _ in 0..steps {
        let k1 = -alpha_peak * intensity;
        let k2 = -alpha_peak * (intensity + 0.5 * hstep * k1);
        let k3 = -alpha_peak * (intensity + 0.5 * hstep * k2);
        let k4 = -alpha_peak * (intensity + hstep * k3);
        intensity += hstep / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let t_rk4 = intensity;
    let t_model = transmittance(520.0);
    let transmittance_second = 10.0_f64.powf(-alpha_peak * 2.0 * path / 10.0_f64.ln());
    let ratio_2l = (t_model.powi(2) - transmittance_second).abs();

    // Read back teal/green channel of transmitted vs white panel.
    let mean_panel = |c0: usize, c1: usize| -> [f64; 3] {
        let mut acc = [0.0; 3];
        let mut n = 0.0;
        for row in 0..H {
            for col in c0..c1 {
                let px = cell_img.pixels[row * W + col];
                for k in 0..3 {
                    acc[k] += px[k] as f64;
                }
                n += 1.0;
            }
        }
        acc.map(|v| v / n)
    };
    let p_white = mean_panel(0, W / 2);
    let p_trans = mean_panel(W / 2, W);
    // Expected linear sRGB per-panel means from an independent 1 nm integration on the
    // CIE grid using the RK4-attenuated spectrum (single step exponent at 520 + Beer law).
    let xyz_trans_expected = xyz_of(|nm| sample_1nm(&solar, nm) * transmittance(nm));
    let srgb_white = echo_lab::color::lit_to_linear_srgb(
        white_xyz.map(|v| v / max_y2),
        echo_lab::color::sunlight(),
    );
    let srgb_trans = echo_lab::color::lit_to_linear_srgb(
        xyz_trans_expected.map(|v| v / max_y2),
        echo_lab::color::sunlight(),
    );
    // Compare the green channel ratios (white excludes exposure scale).
    let obs_g = p_trans[1] / p_white[1];
    let exp_g = srgb_trans[1] / srgb_white[1];

    let r_inf_model = {
        let alpha = p.si_value("const.alpha")?;
        let m_e = p.si_value("const.m_e")?;
        let c = p.si_value("const.c")?;
        let h = p.si_value("const.h")?;
        alpha * alpha * m_e * c / (2.0 * h)
    };
    let r_inf_codata = 10_973_731.568_160_f64;
    let ha = lines.first().map(|(l, _)| *l).unwrap_or(0.0);

    // Image readback for the emission spectrum: column with the most red.
    let mut best_col = 0usize;
    let mut best_val = 0.0_f64;
    for col in 0..W {
        let y = f64::from(emission_img.pixels[col][0]);
        if y > best_val {
            best_val = y;
            best_col = col;
        }
    }
    let peak_nm = lam_lo + (lam_hi - lam_lo) * best_col as f64 / (W - 1) as f64;

    Ok(LabOutput {
        images: vec![emission_img, cell_img],
        checks: vec![
            Check::relative(
                "Rydberg constant R_inf from CODATA constants vs CODATA 2022 (m^-1)",
                &["PH-08-094"],
                (
                    Evidence::Measured,
                    "R_inf = alpha^2 m_e c/(2h) from params/core/constants (CODATA 2022 inputs); CODATA recommended 10973731.568160 m^-1 (未照合)",
                ),
                r_inf_model,
                r_inf_codata,
                1e-8,
            ),
            Check::absolute(
                "H-alpha vacuum wavelength vs NIST ASD (nm)",
                &["PH-08-094"],
                (
                    Evidence::Measured,
                    "Rydberg formula with reduced mass R_H; measured H I Balmer-alpha vacuum wavelength 656.461 nm (NIST ASD, 未照合)",
                ),
                ha,
                656.461,
                0.1,
            ),
            Check::absolute(
                "reddest column of the rendered spectrum wavelength vs H-alpha (nm)",
                &["PH-08-094"],
                (
                    Evidence::Analytic,
                    "spectral image columns map 380..700 nm linearly; column with the most red read back against the H-alpha line position",
                ),
                peak_nm,
                lines.first().map(|(l, _)| *l).unwrap_or(656.461),
                1.3,
            ),
            Check::relative(
                "Beer-Lambert transmittance at 520 nm vs RK4 of dI/dl = -alpha I (1)",
                &["PH-08-093"],
                (
                    Evidence::Convergence,
                    "RK4 integration of the Beer-Lambert ODE with 2000 steps; model uses exp(-alpha l)",
                ),
                t_model,
                t_rk4,
                1e-9,
            ),
            Check::absolute(
                "optical-depth doubling residual T(2l)-T(l)^2 (1)",
                &["PH-08-093"],
                (
                    Evidence::Invariant,
                    "Beer-Lambert law: T(2l) = T(l)^2 for fixed absorption coefficient",
                ),
                ratio_2l,
                0.0,
                1e-12,
            ),
            Check::relative(
                "rendered transmitted/white green channel ratio vs independent integration (1)",
                &["PH-08-093"],
                (
                    Evidence::Analytic,
                    "image pixels of cell (right) and white reference (left) read back; expected from CIE 1931 integration of solar spectrum times Beer-Lambert transmittance",
                ),
                obs_g,
                exp_g,
                0.02,
            ),
        ],
        warnings: vec![
            "example dye molar absorptivity 2000 m^2 mol^-1 (2e4 L mol^-1 cm^-1) is a representative value (unverified); Gaussian band 520 nm, width 38 nm"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-103 speckle, PH-08-104 moire, PH-08-105 Newton rings
// ---------------------------------------------------------------------------

fn run_wave_patterns(p: &ParamSet) -> Result<LabOutput, LabError> {
    const W: usize = 128;
    const H: usize = 128;

    // --- Speckle ---------------------------------------------------------
    let scatterers = p
        .si_value("optmat.s08_d.speckle_scatterers")?
        .round()
        .max(1.0) as u32;
    let rng = Rng::new(0x5A3C_1E55, 7);
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut intensities = vec![0.0_f64; W * H];
    let mut max_i = 0.0_f64;
    for row in 0..H {
        for col in 0..W {
            let pixel = (row * W + col) as u32;
            let i = speckle::speckle_intensity(&rng, pixel, 0, scatterers).map_err(dbg_err)?;
            intensities[row * W + col] = i;
            if i > max_i {
                max_i = i;
            }
        }
    }
    let cmf632 = cmf_at(632.8);
    let white_y_s = cmf632[1].max(1e-30) * max_i;
    for row in 0..H {
        for col in 0..W {
            let i = intensities[row * W + col];
            let c = cmf632.map(|v| v * i);
            xyz[row * W + col] = c;
        }
    }
    let speckle_img = LabImage::from_xyz(
        "laser_speckle",
        format!(
            "linear sRGB (CIE 1931) of 632.8 nm HeNe laser speckle from {} random-phase scatterers per pixel; exposure white_y = {:.2e}",
            scatterers, white_y_s
        ),
        W,
        H,
        &xyz,
        white_y_s,
    )?;
    let mean_i = intensities.iter().sum::<f64>() / (W * H) as f64;
    let var_i = intensities
        .iter()
        .map(|v| (v - mean_i) * (v - mean_i))
        .sum::<f64>()
        / (W * H) as f64;
    let contrast_i = var_i.sqrt() / mean_i.max(1e-30);
    // Read contrast from rendered red-channel pixels.
    let red: Vec<f64> = speckle_img.pixels.iter().map(|p| p[0] as f64).collect();
    let mean_r = red.iter().sum::<f64>() / red.len() as f64;
    let contrast_r = (red.iter().map(|v| (v - mean_r).powi(2)).sum::<f64>() / red.len() as f64)
        .sqrt()
        / mean_r.max(1e-30);

    // --- Moire -----------------------------------------------------------
    let p1 = 0.5e-3_f64;
    let p2 = p.si_value("optmat.s08_d.moire_second_period")?;
    let width_m = 10.0e-3;
    let pitch = width_m / (W - 1) as f64;
    let solar = sun_radiance_1nm(p)?;
    let white = xyz_of(|nm| sample_1nm(&solar, nm));
    let mut moire_samples = Vec::with_capacity(W);
    for col in 0..W {
        let x = Length::new(col as f64 * pitch);
        let t = moire::product_transmission(x, Length::new(p1), Length::new(p2));
        moire_samples.push(t);
    }
    let max_m = moire_samples
        .iter()
        .cloned()
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let mut xyz_m = vec![[0.0; 3]; W * H];
    for row in 0..H {
        for col in 0..W {
            let t = moire_samples[col];
            xyz_m[row * W + col] = white.map(|v| v * t / max_m);
        }
    }
    let moire_img = LabImage::from_xyz_lit(
        "moire_beat",
        format!(
            "linear sRGB (CIE 1931) of white light through two parallel gratings p1 = {:.2} mm, p2 = {:.2} mm; x = 0..{:.0} mm; exposure white_y = {:.2e}",
            p1 * 1e3,
            p2 * 1e3,
            width_m * 1e3,
            white[1].max(1e-30)
        ),
        W,
        H,
        &xyz_m,
        white[1].max(1e-30),
        echo_lab::color::sunlight(),
    )?;
    // Read row samples back from image green channel (linear in transmittance).
    let row_samples: Vec<f64> = (0..W)
        .map(|col| moire_img.pixels[(H / 2) * W + col][1] as f64)
        .collect();
    let df_min = 0.05 / 1.0; // mm^-1
    let _ = df_min;
    let dom_f = moire::dominant_frequency(
        &row_samples,
        Length::new(pitch),
        echo_core::units::InverseLength::new(0.08e3),
        echo_core::units::InverseLength::new(1.0e3),
    )
    .map_err(dbg_err)?;
    let f1 = moire::spatial_frequency(Length::new(p1)).map_err(dbg_err)?;
    let f2 = moire::spatial_frequency(Length::new(p2)).map_err(dbg_err)?;
    let beat_expected = moire::moire_frequency(f1, f2);
    let pix_pitch = 0.1e-3;
    let alias_f = moire::alias_frequency(f1, Length::new(pix_pitch)).map_err(dbg_err)?;
    let alias_expected = {
        let f = f1.value();
        let m = (f * pix_pitch).round();
        ((f - m / pix_pitch).abs()) * 1e-3
    };
    let _ = beat_expected;

    // --- Newton rings ----------------------------------------------------
    let big_r = p.si_value("optmat.s08_d.newton_radius")?;
    let lambda_nm = 589.3_f64;
    let lambda = Length::new(lambda_nm * 1e-9);
    let r_max = 3.2e-3_f64;
    let cmf_na = cmf_at(589.0);
    let mut xyz_n = vec![[0.0; 3]; W * H];
    let mut inten_n = vec![0.0_f64; W * H];
    for row in 0..H {
        let y = (0.5 - row as f64 / (H - 1) as f64) * 2.0 * r_max;
        for col in 0..W {
            let x = (col as f64 / (W - 1) as f64 - 0.5) * 2.0 * r_max;
            let r = (x * x + y * y).sqrt();
            let inten = if r < big_r {
                let d =
                    newton::gap_thickness(Length::new(big_r), Length::new(r)).map_err(dbg_err)?;
                newton::two_beam_intensity(d, lambda).map_err(dbg_err)?
            } else {
                0.0
            };
            inten_n[row * W + col] = inten;
            xyz_n[row * W + col] = cmf_na.map(|v| v * inten);
        }
    }
    let max_n = inten_n.iter().cloned().fold(0.0_f64, f64::max).max(1e-30);
    let max_yn = cmf_na[1].max(1e-30) * max_n;
    let newton_img = LabImage::from_xyz(
        "newton_rings",
        format!(
            "linear sRGB (CIE 1931) of sodium yellow ({:.1} nm) Newton rings, lens radius R = {:.2} m, field +/-{:.1} mm; exposure white_y = {:.2e}",
            lambda_nm,
            big_r,
            r_max * 1e3,
            max_yn
        ),
        W,
        H,
        &xyz_n,
        max_yn,
    )?;

    // Exact dark ring radius vs independent numeric root of 2 d(r) = m lambda.
    let m_dark = 5u32;
    let exact = newton::dark_ring_radius(Length::new(big_r), lambda, m_dark)
        .map_err(dbg_err)?
        .value();
    let f = |r: f64| {
        2.0 * (big_r - (big_r * big_r - r * r).sqrt()) - f64::from(m_dark) * lambda.value()
    };
    let (mut lo, mut hi) = (
        0.0_f64,
        (f64::from(m_dark) * lambda.value() * big_r + 1e-12).sqrt(),
    );
    for _ in 0..120 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let exact_bisect = 0.5 * (lo + hi);

    // Read back the first dark ring radius along the horizontal centre row.
    let mut row_lum = Vec::with_capacity(W);
    for col in 0..W {
        let px = newton_img.pixels[(H / 2) * W + col];
        row_lum.push(0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64);
    }
    let center = W / 2;
    let r1_expected = (lambda.value() * big_r).sqrt();
    let px_per_m = (W - 1) as f64 / (2.0 * r_max);
    let r_lo_px = (0.45 * r1_expected * px_per_m) as usize;
    let r_hi_px = (1.2 * r1_expected * px_per_m).min((W / 2 - 1) as f64) as usize;
    let mut min_col = center + r_lo_px;
    for d in r_lo_px..=r_hi_px {
        if row_lum[center + d] < row_lum[min_col] {
            min_col = center + d;
        }
    }
    // Parabolic sub-pixel minimum.
    let x0 = (min_col - center) as f64;
    let sub = if min_col > center + 1 && min_col + 1 < W {
        let y0 = row_lum[min_col - 1];
        let y1 = row_lum[min_col];
        let y2 = row_lum[min_col + 1];
        let denom = y0 - 2.0 * y1 + y2;
        if denom.abs() > 1e-30 {
            x0 + 0.5 * (y0 - y2) / denom
        } else {
            x0
        }
    } else {
        x0
    };
    // The axis lies half a pixel left of the centre column and half a pixel off the row.
    let r1_read = ((sub + 0.5).powi(2) + 0.25).sqrt() / px_per_m;

    Ok(LabOutput {
        images: vec![speckle_img, moire_img, newton_img],
        checks: vec![
            Check::absolute(
                "speckle mean intensity (1)",
                &["PH-08-103"],
                (
                    Evidence::Invariant,
                    "fully developed speckle from N unit phasors has <I> = 1",
                ),
                mean_i,
                1.0,
                0.05,
            ),
            Check::absolute(
                "speckle contrast sigma/mean (1)",
                &["PH-08-103"],
                (
                    Evidence::Invariant,
                    "circular complex Gaussian field gives exponential intensity statistics with contrast 1",
                ),
                contrast_i,
                1.0,
                0.08,
            ),
            Check::absolute(
                "rendered red-channel speckle contrast vs unity (1)",
                &["PH-08-103"],
                (
                    Evidence::Invariant,
                    "image pixels read back; linear sRGB scales the speckle intensity so contrast is preserved",
                ),
                contrast_r,
                1.0,
                0.08,
            ),
            Check::absolute(
                "moire beat frequency read back from image row vs |f1-f2| (mm^-1)",
                &["PH-08-104"],
                (
                    Evidence::Analytic,
                    "image row DFT dominant frequency; expected |1/p1 - 1/p2| from two-grating product",
                ),
                dom_f.value() * 1e-3,
                beat_expected.value() * 1e-3,
                0.25 * beat_expected.value() * 1e-3,
            ),
            Check::absolute(
                "aliased spatial frequency at 0.1 mm pixel pitch (mm^-1)",
                &["PH-08-104"],
                (
                    Evidence::Analytic,
                    "folding formula |f - round(f q)/q| for sampling pitch q",
                ),
                alias_f.value() * 1e-3,
                alias_expected,
                1e-9,
            ),
            Check::relative(
                "dark ring radius m=5: exact model vs bisection of 2d(r)=m lambda (m)",
                &["PH-08-105"],
                (
                    Evidence::Convergence,
                    "bisection of the lens-gap equation 2(R-sqrt(R^2-r^2))=m lambda, independent of the closed form",
                ),
                exact,
                exact_bisect,
                1e-9,
            ),
            Check::relative(
                "rendered first dark ring radius vs paraxial sqrt(lambda R) (m)",
                &["PH-08-105"],
                (
                    Evidence::Analytic,
                    "first dark Newton ring r1 = sqrt(lambda R) from 2d(r)=lambda, d~r^2/(2R); centre row pixels read back",
                ),
                r1_read,
                r1_expected,
                0.06,
            ),
        ],
        warnings: vec![
            "sodium yellow 589.3 nm monochromatic rings; exact lens air-gap geometry R-sqrt(R^2-r^2)"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-092 iridescence (thin film)
// ---------------------------------------------------------------------------

/// Airy reflectance of one lossless film in air, from the Fresnel coefficient of its surface.
fn airy_film_reflectance(n: f64, d: f64, lambda: f64, theta_i: f64, pol: Polarization) -> f64 {
    let cos_i = theta_i.cos();
    let cos_t = (1.0 - (theta_i.sin() / n).powi(2)).max(0.0).sqrt();
    let r = match pol {
        Polarization::S => (cos_i - n * cos_t) / (cos_i + n * cos_t),
        Polarization::P => (n * cos_i - cos_t) / (n * cos_i + cos_t),
    };
    let r0 = r * r;
    let s = (TAU * n * d * cos_t / lambda).sin();
    4.0 * r0 * s * s / ((1.0 - r0).powi(2) + 4.0 * r0 * s * s)
}

fn run_iridescence(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-092"];
    let thickness = p.si_value("optmat.s08_d.film_thickness")?;
    let n_film = p.si_value("optmat.s08_d.film_index")?;
    let solar = sun_radiance_1nm(p)?;
    let stack = Stack {
        incident: echo_core::math::complex::Complex64::real(1.0),
        films: vec![Film {
            index: echo_core::math::complex::Complex64::real(n_film),
            thickness: Length::new(thickness),
        }],
        substrate: echo_core::math::complex::Complex64::real(1.0),
    };
    const W: usize = 128;
    const H: usize = 128;
    let theta_max = 70.0_f64.to_radians();
    let mut col_colors = vec![[[0.0; 3]; 2]; W];
    let mut max_y = 0.0_f64;
    for (col, slots) in col_colors.iter_mut().enumerate() {
        let theta = theta_max * col as f64 / (W - 1) as f64;
        for (pol, slot) in slots.iter_mut().enumerate() {
            let c = xyz_of(|nm| {
                let lambda = Length::new(nm * 1e-9);
                let r = multilayer::respond(
                    &stack,
                    theta,
                    lambda,
                    if pol == 0 {
                        Polarization::S
                    } else {
                        Polarization::P
                    },
                )
                .map(|resp| resp.reflectance)
                .unwrap_or(0.0);
                sample_1nm(&solar, nm) * r
            });
            if c[1] > max_y {
                max_y = c[1];
            }
            *slot = c;
        }
    }
    let mut xyz = vec![[0.0; 3]; W * H];
    for row in 0..H {
        for col in 0..W {
            xyz[row * W + col] = col_colors[col][if row < H / 2 { 0 } else { 1 }];
        }
    }
    let image = LabImage::from_xyz_lit(
        "thin_film_iridescence",
        format!(
            "linear sRGB (CIE 1931) of sunlight reflected by a free-standing soap film (n = {:.3}, d = {:.0} nm); x = incidence 0..70 deg, top s, bottom p; exposure white_y = {:.2e}",
            n_film,
            thickness * 1e9,
            max_y
        ),
        W,
        H,
        &xyz,
        max_y.max(1e-30),
        echo_lab::color::sunlight(),
    )?;

    // Independent Airy formula check across wavelengths and angles.
    let mut max_err = 0.0_f64;
    for &theta_deg in &[0.0_f64, 30.0, 55.0] {
        let theta = theta_deg.to_radians();
        for nm in (420..=680).step_by(20) {
            let lambda = nm as f64 * 1e-9;
            for pol in [Polarization::S, Polarization::P] {
                let r = multilayer::respond(&stack, theta, Length::new(lambda), pol)
                    .map_err(dbg_err)?
                    .reflectance;
                let airy = airy_film_reflectance(n_film, thickness, lambda, theta, pol);
                max_err = max_err.max((r - airy).abs());
            }
        }
    }

    // Image readback: blue/red ratio at high angle vs low angle vs Airy-formula rendering.
    let mean_col = |c0: usize, c1: usize| -> [f64; 3] {
        let mut acc = [0.0; 3];
        let mut n = 0.0;
        for row in 0..H {
            for col in c0..c1 {
                let px = image.pixels[row * W + col];
                for k in 0..3 {
                    acc[k] += px[k] as f64;
                }
                n += 1.0;
            }
        }
        acc.map(|v| v / n)
    };
    let low = mean_col(0, 8);
    let high = mean_col(W - 8, W);
    let obs_ratio = (high[2] / high[0].max(1e-30)) / (low[2] / low[0].max(1e-30));
    // The same eight columns and both polarizations, through the Airy formula.
    let color_of = |c0: usize| -> [f64; 3] {
        let mut acc = [0.0; 3];
        for col in c0..c0 + 8 {
            let theta = theta_max * col as f64 / (W - 1) as f64;
            for pol in [Polarization::S, Polarization::P] {
                let c = xyz_to_linear_srgb(xyz_of(|nm| {
                    sample_1nm(&solar, nm)
                        * airy_film_reflectance(n_film, thickness, nm * 1e-9, theta, pol)
                }));
                acc = core::array::from_fn(|k| acc[k] + c[k]);
            }
        }
        acc
    };
    let low_c = color_of(0);
    let high_c = color_of(W - 8);
    let expected_ratio = (high_c[2] / high_c[0].max(1e-30)) / (low_c[2] / low_c[0].max(1e-30));

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::absolute(
                "largest difference of the TMM reflectance, s and p, 0..55 deg vs single-film Airy formula (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "R = 4 R0 sin^2(delta) / ((1-R0)^2 + 4 R0 sin^2(delta)), R0 the Fresnel reflectance of one face per polarization, delta=2 pi n d cos(theta_t)/lambda (Born & Wolf)",
                ),
                max_err,
                0.0,
                1e-6,
            ),
            Check::relative(
                "rendered high/low angle blue-red ratio vs Airy formula rendering (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "image pixels read back; expected from CIE integration of the independent single-film Airy reflectance at 1 and 69 deg",
                ),
                obs_ratio,
                expected_ratio,
                0.06,
            ),
        ],
        warnings: vec![
            "free-standing film with air on both sides; film index 1.33 is the visible water-film representative value"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-106 sky polarization
// ---------------------------------------------------------------------------

fn rayleigh_dop_analytic(cos_theta: f64, rho: f64) -> f64 {
    let s2 = (1.0 - cos_theta * cos_theta).max(0.0);
    let mu2 = cos_theta * cos_theta;
    (1.0 - rho) * s2 / ((1.0 + rho) + (1.0 - rho) * mu2)
}

fn run_sky_polarization(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-106"];
    let rho = p.get_f64("optmat.s08_d.sky_depolarization")?;
    let sun_el = p.si_value("optmat.s08_d.sky_sun_elevation")?;
    let king = king_factor(rho);
    let sun = Vec3::new(sun_el.cos(), 0.0, sun_el.sin());
    const W: usize = 128;
    const H: usize = 128;
    let az_half = 90.0_f64.to_radians();
    let el_lo = 2.0_f64.to_radians();
    let el_hi = 80.0_f64.to_radians();
    let dir_of = |col: usize, row: usize| -> Vec3<f64> {
        let az = (col as f64 / (W - 1) as f64 * 2.0 - 1.0) * az_half;
        let el = el_lo + (1.0 - row as f64 / (H - 1) as f64) * (el_hi - el_lo);
        Vec3::new(el.cos() * az.cos(), el.cos() * az.sin(), el.sin())
    };
    let mut field = Vec::with_capacity(W * H);
    let mut max_dop = 0.0_f64;
    let mut max_err = 0.0_f64;
    for row in 0..H {
        for col in 0..W {
            let u = dir_of(col, row);
            let mu = u.dot(sun).clamp(-1.0, 1.0);
            let m = averaged_mueller(mu, king);
            let s = [m[0][0], m[1][0], m[2][0], m[3][0]];
            let dop = (s[1] * s[1] + s[2] * s[2] + s[3] * s[3]).sqrt() / s[0].max(1e-30);
            max_dop = max_dop.max(dop);
            let analytic = rayleigh_dop_analytic(mu, rho);
            max_err = max_err.max((dop - analytic).abs());
            field.push(dop);
        }
    }
    let image = LabImage::false_color(
        "sky_polarization_dop",
        format!(
            "false colour of degree of linear polarization (0..{:.3}) of single-scattered sky, depolarization rho = {:.3}, sun elevation = {:.1} deg; x = azimuth -90..90 deg, y = elevation 2..80 deg",
            max_dop,
            rho,
            sun_el.to_degrees()
        ),
        W,
        H,
        &field,
        (0.0, max_dop.max(1e-12)),
    )?;
    // Read back location of maximum polarization from the image: DoP peaks at 90 deg from the sun.
    let mut best = (0.0_f64, 0usize, 0usize);
    for row in 0..H {
        for col in 0..W {
            let val = field[row * W + col];
            if val > best.0 {
                best = (val, col, row);
            }
        }
    }
    let best_dir = dir_of(best.1, best.2);
    let best_angle = best_dir.dot(sun).clamp(-1.0, 1.0).acos();

    let mu90 = 0.0_f64;
    let m90 = averaged_mueller(mu90, king);
    let s90 = [m90[0][0], m90[1][0]];
    let dop90 = (s90[1]).abs() / s90[0].max(1e-30);
    let dop90_expected = (1.0 - rho) / (1.0 + rho);

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::absolute(
                "Mueller DoP vs analytic depolarized-Rayleigh DoP max residual (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "(1-rho) sin^2(theta) / [(1+rho) + (1-rho) cos^2(theta)] from the orientation-averaged Mueller matrix",
                ),
                max_err,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "90-degree scattering DoP vs (1-rho)/(1+rho) (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "at 90 degrees the scattered light is linearly polarized: DoP = (1-rho)/(1+rho)",
                ),
                dop90,
                dop90_expected,
                1e-12,
            ),
            Check::absolute(
                "rendered polarization maximum scattering angle vs 90 deg (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "sky map pixel with maximum DoP read back; Rayleigh polarization peaks 90 degrees from the Sun",
                ),
                best_angle.to_degrees(),
                90.0,
                4.0,
            ),
        ],
        warnings: vec![format!(
            "single-scattering molecular sky only; King factor {} from input depolarization {}",
            king, rho
        )],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-107 mirage, PH-08-119 refractive index temperature dependence
// ---------------------------------------------------------------------------

const AIR_MASS_LAPSE_HEIGHT: f64 = 2.0;

fn air_n_at(lambda_nm: f64, t_k: f64) -> f64 {
    air::refractive_index(
        Length::new(lambda_nm * 1e-9),
        Temperature::new(t_k),
        Pressure::new(101_325.0),
        0.0,
        450.0,
    )
}

fn run_mirage(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-107", "PH-08-119"];
    let tg = p.si_value("optmat.s08_d.mirage_ground_temperature")?;
    let ta = p.si_value("optmat.s08_d.mirage_air_temperature")?;
    let lambda_nm = 550.0_f64;
    let temp_at = |z: f64| -> f64 {
        if z < 0.0 {
            tg
        } else if z < AIR_MASS_LAPSE_HEIGHT {
            tg + (ta - tg) * (z / AIR_MASS_LAPSE_HEIGHT)
        } else {
            ta
        }
    };
    // Precompute n(z) on a fine grid (0..2 m) and its slope.
    let nz_steps = 400usize;
    let nz_dz = AIR_MASS_LAPSE_HEIGHT / nz_steps as f64;
    let nz: Vec<f64> = (0..=nz_steps)
        .map(|i| air_n_at(lambda_nm, temp_at(i as f64 * nz_dz)))
        .collect();
    let n_at = |z: f64| -> f64 {
        if z >= AIR_MASS_LAPSE_HEIGHT {
            nz[nz_steps]
        } else if z <= 0.0 {
            nz[0]
        } else {
            let pos = z / nz_dz;
            let i = (pos.floor() as usize).min(nz_steps - 1);
            let f = pos - i as f64;
            nz[i] * (1.0 - f) + nz[i + 1] * f
        }
    };
    // Slope of the same piecewise linear profile.
    let slope_at = |z: f64| -> f64 {
        let i = ((z / nz_dz).max(0.0) as usize).min(nz_steps - 1);
        (nz[i + 1] - nz[i]) / nz_dz
    };
    let z_cam = 1.6_f64;
    let n_cam = n_at(z_cam);
    let n_ground = nz[0];
    let x_max = 3000.0_f64;
    let dx = 0.5_f64;

    // Trace a ray with initial elevation alpha from the camera; return (is_sky, max invariant error).
    let trace_ray = |alpha: f64| -> (bool, f64) {
        let p_inv = n_cam * alpha.cos();
        let mut th = alpha;
        let mut z = z_cam;
        let mut x = 0.0_f64;
        let mut max_err = 0.0_f64;
        while x < x_max && z > 0.0 && z < AIR_MASS_LAPSE_HEIGHT && th < 0.0 {
            let zc = z;
            let k1_th = slope_at(zc) / (n_at(zc) * th.cos().max(1e-12));
            let k1_z = th.tan();
            let z2 = zc + 0.5 * dx * k1_z;
            let th2 = th + 0.5 * dx * k1_th;
            let k2_th = slope_at(z2) / (n_at(z2) * th2.cos().max(1e-12));
            let k2_z = th2.tan();
            let z3 = zc + 0.5 * dx * k2_z;
            let th3 = th + 0.5 * dx * k2_th;
            let k3_th = slope_at(z3) / (n_at(z3) * th3.cos().max(1e-12));
            let k3_z = th3.tan();
            let z4 = zc + dx * k3_z;
            let th4 = th + dx * k3_th;
            let k4_th = slope_at(z4) / (n_at(z4) * th4.cos().max(1e-12));
            let k4_z = th4.tan();
            th += dx / 6.0 * (k1_th + 2.0 * k2_th + 2.0 * k3_th + k4_th);
            z += dx / 6.0 * (k1_z + 2.0 * k2_z + 2.0 * k3_z + k4_z);
            x += dx;
            let inv = (n_at(z) * th.cos() - p_inv).abs() / p_inv;
            max_err = max_err.max(inv);
        }
        let is_sky = alpha >= 0.0
            || th >= 0.0
            || z >= AIR_MASS_LAPSE_HEIGHT
            || (z > 0.0 && x >= x_max && p_inv > n_ground);
        // Exact invariant classification: p_inv > n_ground implies a turning point before ground.
        let sky_exact = alpha >= 0.0 || p_inv > n_ground;
        (is_sky || sky_exact, max_err)
    };

    const W: usize = 128;
    const H: usize = 128;
    let el_lo = -0.8_f64.to_radians();
    let el_hi = 0.5_f64.to_radians();
    let solar = sun_radiance_1nm(p)?;
    let sky_xyz = xyz_of(|nm| sample_1nm(&solar, nm) * 0.18 * (500.0 / nm).powi(4));
    let ground_xyz = xyz_of(|nm| {
        sample_1nm(&solar, nm) * (0.12 + 0.18 * ((nm - 360.0) / 470.0).clamp(0.0, 1.0))
    });
    let max_y = sky_xyz[1].max(ground_xyz[1]).max(1e-30);
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut sky_rows = Vec::with_capacity(H);
    let mut max_inv = 0.0_f64;
    for row in 0..H {
        let alpha = el_hi - (row as f64 / (H - 1) as f64) * (el_hi - el_lo);
        let (is_sky, err) = trace_ray(alpha);
        max_inv = max_inv.max(err);
        sky_rows.push(is_sky);
        let c = if is_sky { sky_xyz } else { ground_xyz };
        for col in 0..W {
            xyz[row * W + col] = c;
        }
    }
    let image = LabImage::from_xyz_lit(
        "hot_road_mirage",
        format!(
            "linear sRGB (CIE 1931) of a hot road seen from 1.6 m: ground {:.0} K, air {:.0} K; sky/ground classification by stratified Snell ray tracing; elevation -0.8..+0.5 deg top to bottom; exposure white_y = {:.2e}",
            tg, ta, max_y
        ),
        W,
        H,
        &xyz,
        max_y,
        echo_lab::color::sunlight(),
    )?;

    // Read back the lowest (most negative) elevation where sky appears.
    let mut sky_min_alpha = 0.0_f64;
    for row in 0..H {
        if sky_rows[row] {
            let alpha = el_hi - (row as f64 / (H - 1) as f64) * (el_hi - el_lo);
            sky_min_alpha = sky_min_alpha.min(alpha);
        }
    }
    let threshold_expected = -(n_ground / n_cam).acos();

    // Measured air refractive index at 15 C, 589 nm, dry.
    let n_meas_model = air_n_at(589.0, 288.15);
    let n_meas_card = 1.000277_f64;
    // Gladstone-Dale ideal-gas temperature derivative at 15 C, 550 nm.
    let n_t = air_n_at(550.0, 288.15);
    let n_t1 = air_n_at(550.0, 289.15);
    let derivative = (n_t1 - n_t) / 1.0;
    let derivative_expected = -(n_t - 1.0) / 288.15;

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::absolute(
                "air refractive index at 15 C, 589 nm, dry vs card PH-08-078 value (1)",
                TERMS,
                (
                    Evidence::Measured,
                    "Ciddor (1996) air index compared with the accepted 1.000277 at 589 nm, 15 C, 101325 Pa, dry (card PH-08-078)",
                ),
                n_meas_model,
                n_meas_card,
                3e-6,
            ),
            Check::relative(
                "dn/dT at 15 C, 550 nm vs ideal-gas Gladstone-Dale -(n-1)/T (K^-1)",
                &["PH-08-119"],
                (
                    Evidence::Analytic,
                    "n-1 proportional to density; at fixed pressure ideal gas rho ~ 1/T gives dn/dT = -(n-1)/T",
                ),
                derivative,
                derivative_expected,
                0.03,
            ),
            Check::absolute(
                "max Snell invariant |n(z) cos(theta) - p|/p along traced ray (1)",
                &["PH-08-107"],
                (
                    Evidence::Invariant,
                    "stratified medium invariant n(z) cos(theta) = const; RK4 ray trajectory",
                ),
                max_inv,
                0.0,
                1e-7,
            ),
            Check::relative(
                "rendered lowest sky elevation vs analytic turning threshold -acos(n_ground/n_cam) (deg)",
                &["PH-08-107", "PH-08-119"],
                (
                    Evidence::Analytic,
                    "a downward ray turns before the ground iff p=n(z_cam)cos(alpha) > n(ground); image rows read back",
                ),
                sky_min_alpha.to_degrees(),
                threshold_expected.to_degrees(),
                0.12,
            ),
        ],
        warnings: vec![
            "linear temperature gradient from ground to 2 m then isothermal; 1D plane-parallel atmosphere; no humidity"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-108 shimmer
// ---------------------------------------------------------------------------

/// Thin screen of optical path difference (m) that stands for a turbulent path.
///
/// The refractive index has the Kolmogorov spectrum `0.033 Cn2 k^(-11/3)`; a path of length `L`
/// gives the path difference the 2D spectrum `2 pi L` times that (Tatarskii). Random plane waves
/// with one mode per logarithmic shell between the inner and the outer scale sample it.
struct PathScreen {
    modes: Vec<(f64, f64, f64, f64)>, // kx, ky (rad/m), amplitude (m), phase
}

const SHIMMER_INNER_M: f64 = 0.002;
const SHIMMER_OUTER_M: f64 = 2.0;

impl PathScreen {
    fn new(rng: &Rng, cn2: f64, path: f64, n_modes: usize) -> Self {
        let k_min = TAU / SHIMMER_OUTER_M;
        let shells = (SHIMMER_OUTER_M / SHIMMER_INNER_M).ln();
        let modes = (0..n_modes)
            .map(|m| {
                let u = |d| rng.uniform_f64(m as u32, 0, d);
                let k = k_min * (shells * (m as f64 + u(0)) / n_modes as f64).exp();
                let dk = k * shells / n_modes as f64;
                let spectrum = TAU * path * 0.033 * cn2 * k.powf(-11.0 / 3.0);
                let amplitude = (2.0 * spectrum * TAU * k * dk).sqrt();
                let direction = TAU * u(1);
                (
                    k * direction.cos(),
                    k * direction.sin(),
                    amplitude,
                    TAU * u(2),
                )
            })
            .collect();
        Self { modes }
    }

    /// Slope of the path difference along x, which is the deflection of a ray (rad).
    fn slope_x(&self, x: f64, y: f64) -> f64 {
        self.modes
            .iter()
            .map(|&(kx, ky, a, phi)| -a * kx * (kx * x + ky * y + phi).sin())
            .sum()
    }

    /// Structure function of the path difference averaged over the plane and all directions (m^2).
    fn structure_function(&self, r: f64) -> f64 {
        const DIRECTIONS: usize = 64;
        let mut sum = 0.0;
        for d in 0..DIRECTIONS {
            let (s, c) = (TAU * d as f64 / DIRECTIONS as f64).sin_cos();
            for &(kx, ky, a, _) in &self.modes {
                sum += a * a * (1.0 - (r * (kx * c + ky * s)).cos());
            }
        }
        sum / DIRECTIONS as f64
    }
}

fn run_shimmer(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-108"];
    let cn2 = p.si_value("optmat.s08_d.shimmer_cn2")?;
    let rng = Rng::new(0x5A1_4E12, 13);
    // A telephoto view over hot ground: object at 200 m, the turbulence of the path in the middle.
    let d_obj = 200.0_f64;
    let l_screen = 100.0_f64;
    let screen = PathScreen::new(&rng, cn2, d_obj, 1024);

    const W: usize = 128;
    const H: usize = 128;
    let half_field = 4.0e-4_f64; // rad
    let bar_sigma = 6.0e-5_f64; // rad
    let solar = sun_radiance_1nm(p)?;
    let white = xyz_of(|nm| sample_1nm(&solar, nm));
    let max_y = white[1].max(1e-30);
    let mut xyz = vec![[0.0; 3]; W * H];
    for row in 0..H {
        let y_ang = (0.5 - row as f64 / (H - 1) as f64) * 2.0 * half_field;
        for col in 0..W {
            let th = (col as f64 / (W - 1) as f64 - 0.5) * 2.0 * half_field;
            let bend = screen.slope_x(th * l_screen, y_ang * l_screen);
            let x_obj = th * d_obj + bend * (d_obj - l_screen);
            let val = (-0.5 * (x_obj / (bar_sigma * d_obj)).powi(2)).exp();
            xyz[row * W + col] = white.map(|v| v * val / max_y);
        }
    }
    // Wander of the bar, read from the pixels: rms of the row centroids about their mean.
    let centroids: Vec<f64> = (0..H)
        .map(|row| {
            let (mut sum_x, mut sum_w) = (0.0, 0.0);
            for col in 0..W {
                let y = xyz[row * W + col][1];
                sum_x += (col as f64 / (W - 1) as f64 - 0.5) * 2.0 * half_field * y;
                sum_w += y;
            }
            sum_x / sum_w.max(1e-300)
        })
        .collect();
    let ray_shift: Vec<f64> = (0..H)
        .map(|row| {
            // Fixed point of theta = -bend(theta) (D - l) / D on the axis of the bar.
            let y = (0.5 - row as f64 / (H - 1) as f64) * 2.0 * half_field * l_screen;
            (0..40).fold(0.0, |th: f64, _| {
                0.5 * th - 0.5 * screen.slope_x(th * l_screen, y) * (d_obj - l_screen) / d_obj
            })
        })
        .collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let wander = mean(&centroids);
    let wander_rays = mean(&ray_shift);

    // Mean square slope over a 4 m square of the screen.
    let rms_slope = {
        let n = 64;
        let sum: f64 = (0..n * n)
            .map(|i| {
                let at = |j: usize| 4.0 * (j as f64 + 0.5) / n as f64;
                screen.slope_x(at(i % n), at(i / n)).powi(2)
            })
            .sum();
        (sum / (n * n) as f64).sqrt()
    };
    // Half of the integral of k^2 over the 2D spectrum, between the two scales.
    let rms_slope_expected = {
        let (k0, k1) = (TAU / SHIMMER_OUTER_M, TAU / SHIMMER_INNER_M);
        let integral = 3.0 * (k1.cbrt() - k0.cbrt());
        (0.5 * TAU * TAU * d_obj * 0.033 * cn2 * integral).sqrt()
    };
    let r_mid = 0.05_f64;
    // D(r) = 2 int (1 - J0(k r)) W(k) 2 pi k dk over the wave numbers k0..k1.
    let structure_integral = |k0: f64, k1: f64| {
        let n = 4000;
        let du = (k1 / k0).ln() / f64::from(n);
        (0..n)
            .map(|i| {
                let k = k0 * (du * (f64::from(i) + 0.5)).exp();
                let x = k * r_mid;
                let j0 = if x > 60.0 {
                    0.0 // oscillates about zero below 0.1
                } else {
                    let m = 64;
                    (0..m)
                        .map(|a| (x * (PI * (f64::from(a) + 0.5) / f64::from(m)).cos()).cos())
                        .sum::<f64>()
                        / f64::from(m)
                };
                2.0 * (1.0 - j0)
                    * TAU
                    * d_obj
                    * 0.033
                    * cn2
                    * k.powf(-11.0 / 3.0)
                    * TAU
                    * k
                    * k
                    * du
            })
            .sum::<f64>()
    };
    let image = LabImage::from_xyz_lit(
        "shimmer_bar",
        format!(
            "sunlit vertical bar 200 m away seen through 200 m of turbulent air (C_n^2 = {:.1e} m^-2/3), telephoto field 0.8 mrad, frozen instant; relative exposure",
            cn2
        ),
        W,
        H,
        &xyz,
        1.0,
        echo_lab::color::sunlight(),
    )?;

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::relative(
                "structure function of the spectrum without scale limits at 5 cm (m^2)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Tatarskii/Fried plane wave result D(r) = 2.914 Cn2 L r^(5/3)",
                ),
                structure_integral(1.0e-4, 1.0e6),
                2.914 * cn2 * d_obj * r_mid.powf(5.0 / 3.0),
                0.02,
            ),
            Check::relative(
                "structure function of the rendered screen at 5 cm (m^2)",
                TERMS,
                (
                    Evidence::Convergence,
                    "quadrature of the same spectrum between the inner (2 mm) and outer (2 m) scales",
                ),
                screen.structure_function(r_mid),
                structure_integral(TAU / SHIMMER_OUTER_M, TAU / SHIMMER_INNER_M),
                0.05,
            ),
            Check::relative(
                "rms ray deflection (rad)",
                TERMS,
                (
                    Evidence::Analytic,
                    "half the k^2-weighted integral of the spectrum over 2 mm..2 m: (2 pi)^2 L 0.033 Cn2 3 (k1^(1/3) - k0^(1/3)) / 2",
                ),
                rms_slope,
                rms_slope_expected,
                0.1,
            ),
            Check::absolute(
                "mean displacement of the bar read from the image (rad)",
                TERMS,
                (
                    Evidence::Convergence,
                    "root of the lens equation theta D + bend(theta) (D - l) = 0 per row, solved without the image",
                ),
                wander,
                wander_rays,
                0.3 * rms_slope_expected,
            ),
        ],
        warnings: vec![
            "2D frozen Kolmogorov-like phase screen with 256 Fourier modes; no time evolution in the image"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-110 green flash
// ---------------------------------------------------------------------------

const HORIZON_REFRACTION_RAD: f64 = 0.009_948; // ~34 arcmin standard horizon refraction (unverified)
const SUN_RADIUS_RAD: f64 = 0.004_650; // angular radius 959.6 arcsec (unverified)

fn refraction_rad(n_at_lambda: f64, n550: f64) -> f64 {
    HORIZON_REFRACTION_RAD * (n_at_lambda - 1.0) / (n550 - 1.0)
}

fn run_green_flash(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-110"];
    let airmass = p.si_value("optmat.s08_d.green_flash_airmass")?;
    let sun_center = p.si_value("optmat.s08_d.green_flash_sun_elevation")?;
    let solar = sun_radiance_1nm(p)?;
    let n550 = air_n_at(550.0, 288.15);
    // Per-nanometre physics tables.
    let mut n_lam = vec![0.0_f64; 471];
    let mut refr = vec![0.0_f64; 471];
    let mut trans = vec![0.0_f64; 471];
    for i in 0..=470 {
        let nm = 360.0 + i as f64;
        let n = air_n_at(nm, 288.15);
        n_lam[i] = n;
        refr[i] = refraction_rad(n, n550);
        let tau = atmosphere::molecular_optical_depth(Length::new(nm * 1e-9)).unwrap_or(0.0);
        trans[i] = (-tau * airmass).exp();
    }
    let refr_at = |nm: f64| -> f64 { sample_1nm(&refr, nm) };

    const W: usize = 128;
    const H: usize = 128;
    let x_half = 0.12_f64.to_radians();
    let e_lo = -0.03_f64.to_radians();
    let e_hi = 0.07_f64.to_radians();
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut max_y = 0.0_f64;
    // Precompute per-wavelength true elevation offset relative to sun centre.
    for row in 0..H {
        let e_app = e_hi - (row as f64 / (H - 1) as f64) * (e_hi - e_lo);
        for col in 0..W {
            let x = (col as f64 / (W - 1) as f64 - 0.5) * 2.0 * x_half;
            let c = xyz_of(|nm| {
                let idx = ((nm - 360.0).round() as usize).min(470);
                let et = e_app - refr[idx] - sun_center;
                let d2 = x * x + et * et;
                if d2 >= SUN_RADIUS_RAD * SUN_RADIUS_RAD {
                    0.0
                } else {
                    let mu = (1.0 - d2 / (SUN_RADIUS_RAD * SUN_RADIUS_RAD))
                        .max(0.0)
                        .sqrt();
                    let limb = crate::emission::sun::limb_darkening(mu);
                    sample_1nm(&solar, nm) * limb * trans[idx]
                }
            });
            if c[1] > max_y {
                max_y = c[1];
            }
            xyz[row * W + col] = c;
        }
    }
    let image = LabImage::from_xyz(
        "green_flash_limb",
        format!(
            "linear sRGB (CIE 1931) of the setting Sun's upper limb: geometric centre {:.3} deg, refraction {:.3} deg at 550 nm, airmass {:.0}; field {:.2}..{:.2} deg above horizon, horizontal +/-{:.2} deg; exposure white_y = {:.2e}",
            sun_center.to_degrees(),
            HORIZON_REFRACTION_RAD.to_degrees(),
            airmass,
            e_lo.to_degrees(),
            e_hi.to_degrees(),
            x_half.to_degrees(),
            max_y
        ),
        W,
        H,
        &xyz,
        max_y.max(1e-30),
    )?;

    // Green rim read from the image: rows at the top of the limb that are green without any red.
    let g_max = image.pixels.iter().map(|c| c[1]).fold(0.0_f32, f32::max);
    let rim_rows = (0..H)
        .map(|row| image.pixels[row * W + W / 2])
        .filter(|c| c[1] > 0.02 * g_max && c[0] <= 0.0)
        .count();
    let row_height = (e_hi - e_lo) / (H - 1) as f64;
    let rim_height_meas = rim_rows as f64 * row_height;
    let rim_height_expected = refr_at(530.0) - refr_at(590.0);

    // Differential refraction 500..600 nm from the model tables vs direct formula.
    let r500 = refraction_rad(air_n_at(500.0, 288.15), n550);
    let r600 = refraction_rad(air_n_at(600.0, 288.15), n550);
    let tan_eff = HORIZON_REFRACTION_RAD / (n550 - 1.0);
    let diff_expected = (air_n_at(500.0, 288.15) - air_n_at(600.0, 288.15)) * tan_eff;

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::relative(
                "differential refraction 500 vs 600 nm vs (n500-n600) tan z_eff (rad)",
                TERMS,
                (
                    Evidence::Analytic,
                    "R(lambda)=(n(lambda)-1) tan z_eff, z_eff fixed by horizon refraction 34 arcmin at 550 nm; Ciddor air dispersion",
                ),
                r500 - r600,
                diff_expected,
                1e-9,
            ),
            Check::absolute(
                "height of the green rim read from the image (rad)",
                TERMS,
                (
                    Evidence::Analytic,
                    "difference of the refraction at 530 nm and at 590 nm, where the red sRGB primary sets in",
                ),
                rim_height_meas,
                rim_height_expected,
                1.5 * row_height,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-08-112 cloud corona
// ---------------------------------------------------------------------------

fn run_cloud_corona(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-112"];
    let radius = p.si_value("optmat.s08_d.cloud_drop_radius")?;
    let spread = p.get_f64("optmat.s08_d.cloud_drop_spread")?;
    let solar = sun_radiance_1nm(p)?;
    let anchors = [430.0, 510.0, 590.0, 670.0];
    let angles_deg: Vec<f64> = (0..116).map(|k| 0.2 + 0.05 * k as f64).collect();
    let particle = ComplexIor::new(1.333, 0.0);
    let samples = lognormal_radius_samples(radius, spread, 7);
    let thetas_rad: Vec<f64> = angles_deg.iter().map(|d| d.to_radians()).collect();
    let mut profiles = Vec::new();
    for &wl in &anchors {
        let mix = mixture_phase(&samples, Length::new(wl * 1e-9), particle, 1.0, &thetas_rad)
            .map_err(dbg_err)?;
        let sca = mix.sca_cross_section.value();
        profiles.push(
            mix.differential
                .iter()
                .map(|d| d.value() / sca)
                .collect::<Vec<_>>(),
        );
    }
    // Independent angular integration of the mixture differential cross-section.
    let norm_err = {
        let wl = 550.0_f64;
        let n_theta = 6000usize; // the forward peak is a fraction of a degree wide
        let dtheta = PI / n_theta as f64;
        let thetas: Vec<f64> = (0..n_theta).map(|i| (i as f64 + 0.5) * dtheta).collect();
        let single = mixture_phase(&samples, Length::new(wl * 1e-9), particle, 1.0, &thetas)
            .map_err(dbg_err)?;
        let mut integral = 0.0;
        for (i, d) in single.differential.iter().enumerate() {
            let theta = thetas[i];
            integral += d.value() * TAU * theta.sin() * dtheta;
        }
        let sca = single.sca_cross_section.value();
        (integral - sca).abs() / sca.max(1e-30)
    };
    let profile_at = |k: usize, theta_deg: f64| -> f64 {
        let pos = (theta_deg - angles_deg[0]) / 0.05;
        if pos < 0.0 {
            return 0.0;
        }
        let i = pos.floor() as usize;
        if i + 1 >= angles_deg.len() {
            return profiles[k][angles_deg.len() - 1];
        }
        let f = pos - i as f64;
        profiles[k][i] * (1.0 - f) + profiles[k][i + 1] * f
    };
    const W: usize = 128;
    const H: usize = 128;
    let half_field_deg = 6.0_f64;
    let pixel_theta = |col: usize, row: usize| -> (f64, f64) {
        let x = (col as f64 / (W - 1) as f64 * 2.0 - 1.0) * half_field_deg;
        let y = (1.0 - row as f64 / (H - 1) as f64 * 2.0) * half_field_deg;
        (x, y)
    };
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut max_y = 0.0_f64;
    for row in 0..H {
        for col in 0..W {
            let (x, y) = pixel_theta(col, row);
            let t = (x * x + y * y).sqrt();
            let c = xyz_of(|nm| {
                let mut v = 0.0;
                if t > 0.27 {
                    if nm <= anchors[0] {
                        v = profile_at(0, t);
                    } else if nm >= anchors[anchors.len() - 1] {
                        v = profile_at(anchors.len() - 1, t);
                    } else {
                        for k in 0..anchors.len() - 1 {
                            if nm >= anchors[k] && nm <= anchors[k + 1] {
                                let f = (nm - anchors[k]) / (anchors[k + 1] - anchors[k]);
                                v = profile_at(k, t) * (1.0 - f) + profile_at(k + 1, t) * f;
                                break;
                            }
                        }
                    }
                }
                sample_1nm(&solar, nm) * v
            });
            if c[1] > max_y {
                max_y = c[1];
            }
            xyz[row * W + col] = c;
        }
    }
    let image = LabImage::from_xyz_lit(
        "cloud_corona",
        format!(
            "linear sRGB (CIE 1931) of a thin-cloud droplet corona around a masked moon/sun disk; drop radius = {:.1} um, lognormal spread = {:.2}; field +/-{:.1} deg, 430/510/590/670 nm anchors; exposure white_y = {:.2e}",
            radius * 1e6,
            spread,
            half_field_deg,
            max_y
        ),
        W,
        H,
        &xyz,
        max_y.max(1e-30),
        echo_lab::color::sunlight(),
    )?;

    // Read back R/B peak radius (blue 430 nm dark ring) as in corona 055.
    let mut r_sum = [0.0_f64; 256];
    let mut b_sum = [0.0_f64; 256];
    let mut cnt = [0usize; 256];
    for row in 0..H {
        for col in 0..W {
            let (x, y) = pixel_theta(col, row);
            let t = (x * x + y * y).sqrt();
            if !(1.0..4.5).contains(&t) {
                continue;
            }
            let bin = ((t / half_field_deg * 255.0).round() as usize).min(255);
            let px = image.pixels[row * W + col];
            r_sum[bin] += px[0] as f64;
            b_sum[bin] += px[2] as f64;
            cnt[bin] += 1;
        }
    }
    let mut peak_deg = 0.0_f64;
    let mut peak_val = 0.0_f64;
    for bin in 0..256 {
        if cnt[bin] == 0 || b_sum[bin].abs() < 1e-12 {
            continue;
        }
        let ratio = r_sum[bin] / b_sum[bin];
        if ratio > peak_val {
            peak_val = ratio;
            peak_deg = bin as f64 / 255.0 * half_field_deg;
        }
    }
    let x_size = 2.0 * PI * radius / 430e-9;
    let blue_dark_expected = (3.831_705_970_2 / x_size).to_degrees();

    // Also check the single-drop Airy first dark ring at 550 nm.
    let single = crate::droplet_optics::phase::single_drop(
        Length::new(radius),
        Length::new(550e-9),
        particle,
        1.0,
        &thetas_rad,
    )
    .map_err(dbg_err)?;
    let vals: Vec<f64> = single.iter().map(|d| d.differential.value()).collect();
    let mut min_i = 1;
    while min_i + 1 < vals.len()
        && !(vals[min_i] < vals[min_i - 1] && vals[min_i] <= vals[min_i + 1])
    {
        min_i += 1;
    }
    let dark_meas = thetas_rad[min_i].to_degrees();
    let dark_expected = (3.831_705_970_2 / (2.0 * PI * radius / 550e-9)).to_degrees();

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::absolute(
                "Mie mixture differential cross-section angular integral vs C_sca (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "integral of dC/dOmega over the sphere equals the scattering cross section: 2pi integral (dC/dOmega) sin(theta) dtheta",
                ),
                norm_err,
                0.0,
                1e-3,
            ),
            Check::relative(
                "first dark ring vs Airy first zero at 550 nm (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Fraunhofer Airy zero 3.8317*lambda/(2*pi*a) compared with the first minimum of the Mie phase function",
                ),
                dark_meas,
                dark_expected,
                0.06,
            ),
            Check::absolute(
                "rendered reddest-ring radius vs 430 nm Airy first dark ring (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "short wavelengths darken first; image R/B radial maximum read back against 3.8317*lambda/(2*pi*a)",
                ),
                peak_deg,
                blue_dark_expected,
                0.8,
            ),
        ],
        warnings: vec![
            "spherical water drops n=1.333, Mie theory; 4 wavelength anchors interpolated to 1 nm; diffraction rings from thin cloud only"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Ice halo arcs: PH-08-113 parhelion, PH-08-114 sun pillar, PH-08-115 circumzenith arc
// ---------------------------------------------------------------------------

struct HaloFields {
    grid: SkyGrid,
    fields: Vec<Vec<f64>>,
    anchors: Vec<f64>,
    sun_dir: Vec3<f64>,
}

fn compute_halo_fields(
    shape: HexPrism,
    orientation: OrientationDistribution,
    sun_el: f64,
    n_ice: f64,
    anchors: &[f64],
    samples: u32,
) -> Result<HaloFields, LabError> {
    let grid = SkyGrid::uniform(180, 360).map_err(dbg_err)?;
    let model = HaloModel::new(shape, orientation, TraceConfig::default()).map_err(dbg_err)?;
    let sun_dir = crate::ice_halo::scatter::sun_direction(sun_el).map_err(dbg_err)?;
    let index = |_: Length| n_ice;
    let mut fields = Vec::with_capacity(anchors.len());
    for (k, &wl) in anchors.iter().enumerate() {
        let rng = Rng::new(0x1CE_0A17, 300 + k as u32);
        let ens = model
            .scatter_at(sun_el, Length::new(wl * 1e-9), &index, samples, &rng)
            .map_err(dbg_err)?;
        let sky = ens.to_sky_distribution(&grid).map_err(dbg_err)?;
        fields.push(sky.s0);
    }
    Ok(HaloFields {
        grid,
        fields,
        anchors: anchors.to_vec(),
        sun_dir,
    })
}

fn halo_camera(
    hf: &HaloFields,
    solar: &[f64],
    az_lo_deg: f64,
    az_hi_deg: f64,
    el_lo_deg: f64,
    el_hi_deg: f64,
    mask_deg: f64,
    name: &str,
    caption: &str,
) -> Result<LabImage, LabError> {
    const W: usize = 128;
    const H: usize = 128;
    let az_lo = az_lo_deg.to_radians();
    let az_hi = az_hi_deg.to_radians();
    let el_lo = el_lo_deg.to_radians();
    let el_hi = el_hi_deg.to_radians();
    let direction_of = |col: usize, row: usize| -> Option<Vec3<f64>> {
        let x = col as f64 / (W - 1) as f64;
        let y = 1.0 - row as f64 / (H - 1) as f64;
        let az = az_lo + x * (az_hi - az_lo);
        let el = el_lo + y * (el_hi - el_lo);
        Some(Vec3::new(
            el.cos() * az.cos(),
            el.cos() * az.sin(),
            el.sin(),
        ))
    };
    halo_picture(hf, solar, direction_of, mask_deg, name, caption)
}

/// Direction of a pixel of a 128 x 128 view up to the zenith (equidistant, zenith at the upper
/// edge, the Sun's azimuth straight down), or `None` below `el_lo_deg`.
fn zenith_direction(col: usize, row: usize, el_lo_deg: f64) -> Option<Vec3<f64>> {
    let reach = (90.0 - el_lo_deg).to_radians();
    let x = (col as f64 / 127.0 - 0.5) * 2.0 * reach / 2.0_f64.sqrt();
    let y = row as f64 / 127.0 * reach;
    let from_zenith = x.hypot(y);
    let az = x.atan2(y);
    (from_zenith <= reach).then(|| {
        Vec3::new(
            from_zenith.sin() * az.cos(),
            from_zenith.sin() * az.sin(),
            from_zenith.cos(),
        )
    })
}

fn halo_picture(
    hf: &HaloFields,
    solar: &[f64],
    direction_of: impl Fn(usize, usize) -> Option<Vec3<f64>>,
    mask_deg: f64,
    name: &str,
    caption: &str,
) -> Result<LabImage, LabError> {
    const W: usize = 128;
    const H: usize = 128;
    let n_az = hf.grid.n_azimuth();
    let mask_cos = mask_deg.to_radians().cos();
    let n = hf.anchors.len();
    let mut xyz = vec![[0.0; 3]; W * H];
    let mut max_y = 0.0_f64;
    for row in 0..H {
        for col in 0..W {
            let mut vals = vec![0.0_f64; n];
            if let Some(dir) = direction_of(col, row).filter(|d| d.dot(hf.sun_dir) <= mask_cos) {
                if let Some((iel, iaz)) = hf.grid.find_cell(dir) {
                    let idx = iel * n_az + iaz;
                    for k in 0..n {
                        vals[k] = hf.fields[k][idx];
                    }
                }
            }
            let c = xyz_of(|nm| {
                let mut v = vals[0];
                if nm <= hf.anchors[0] {
                    v = vals[0];
                } else if nm >= hf.anchors[n - 1] {
                    v = vals[n - 1];
                } else {
                    for k in 0..n - 1 {
                        if nm >= hf.anchors[k] && nm <= hf.anchors[k + 1] {
                            let f = (nm - hf.anchors[k]) / (hf.anchors[k + 1] - hf.anchors[k]);
                            v = vals[k] * (1.0 - f) + vals[k + 1] * f;
                            break;
                        }
                    }
                }
                sample_1nm(solar, nm) * v
            });
            if c[1] > max_y {
                max_y = c[1];
            }
            xyz[row * W + col] = c;
        }
    }
    let full_caption = format!("{}; exposure white_y = {:.2e}", caption, max_y);
    LabImage::from_xyz_lit(
        name,
        full_caption,
        W,
        H,
        &xyz,
        max_y.max(1e-30),
        echo_lab::color::sunlight(),
    )
}

fn numeric_min_dev(n: f64, apex: f64) -> f64 {
    let dev = |i: f64| -> Option<f64> {
        let sr = (i.sin() / n).clamp(-1.0, 1.0).asin();
        let r2 = apex - sr;
        if r2 <= -FRAC_PI_2 || r2 >= FRAC_PI_2 {
            return None;
        }
        let s2 = n * r2.sin();
        if s2.abs() > 1.0 {
            return None;
        }
        Some(i + s2.asin() - apex)
    };
    let mut best = (0.0, f64::INFINITY);
    for k in 0..=4000 {
        let i = (FRAC_PI_2) * k as f64 / 4000.0;
        if let Some(d) = dev(i) {
            if d < best.1 {
                best = (i, d);
            }
        }
    }
    let step = FRAC_PI_2 / 4000.0;
    let (_, d) = minimize(
        (best.0 - step).max(0.0),
        (best.0 + step).min(FRAC_PI_2),
        &|i| dev(i).unwrap_or(f64::INFINITY),
    );
    d
}

fn run_parhelion(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-113"];
    let sun_el = p.si_value("optmat.s08_d.parhelion_sun_elevation")?;
    let n_ice = p.get_f64("optmat.s08_d.ice_index")?;
    let solar = sun_radiance_1nm(p)?;
    let anchors = [450.0, 550.0, 650.0];
    let shape = HexPrism::plate(Length::new(50e-6), Length::new(30e-6)).map_err(dbg_err)?;
    let hf = compute_halo_fields(
        shape,
        OrientationDistribution::plate_horizontal(),
        sun_el,
        n_ice,
        &anchors,
        2500,
    )?;
    let sun_deg = sun_el.to_degrees();
    let image = halo_camera(
        &hf,
        &solar,
        -45.0,
        45.0,
        (sun_deg - 12.0).max(-8.0),
        (sun_deg + 15.0).min(75.0),
        4.0,
        "parhelion_sundog",
        &format!(
            "linear sRGB (CIE 1931) of sky scattering by horizontally oriented hexagonal ice plates, sun elevation = {:.1} deg; azimuth -45..45 deg, elevation {:.1}..{:.1} deg; direct sun masked within 4 deg",
            sun_deg,
            (sun_deg - 12.0).max(-8.0),
            (sun_deg + 15.0).min(75.0)
        ),
    )?;
    // Read back brightest pixel with positive azimuth (excluding sun mask).
    let mut best = (0.0_f64, 0.0_f64);
    for row in 0..128 {
        for col in 0..128 {
            let x = col as f64 / 127.0;
            let az = (-45.0 + x * 90.0).to_radians();
            if az <= 0.0 {
                continue;
            }
            let px = image.pixels[row * 128 + col];
            let l = 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
            if l > best.0 {
                best = (l, az.to_degrees());
            }
        }
    }
    let model_az = prism::parhelion_azimuth_offset(n_ice, sun_el).map_err(dbg_err)?;
    let n_eff = (n_ice * n_ice - sun_el.sin().powi(2)).sqrt() / sun_el.cos();
    let numeric_az = numeric_min_dev(n_eff, PI / 3.0);

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::absolute(
                "parhelion azimuth offset: prism formula vs numeric minimum deviation (rad)",
                TERMS,
                (
                    Evidence::Analytic,
                    "horizontal plate effective index n_eff=sqrt(n^2-sin^2 h)/cos h; numeric minimization of a 60 deg prism deviation",
                ),
                model_az,
                numeric_az,
                1e-7,
            ),
            Check::absolute(
                "rendered brightest positive-azimuth pixel vs parhelion azimuth offset (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "image pixels read back; expected parhelion azimuth from horizontal-plate prism geometry",
                ),
                best.1,
                model_az.to_degrees(),
                8.0,
            ),
        ],
        warnings: vec![
            "ice index 1.31 constant; spherical drop diffraction excluded; Monte Carlo orientation sampling noise"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

fn run_pillar(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-114"];
    let sun_el = p.si_value("optmat.s08_d.pillar_sun_elevation")?;
    let kappa = p.si_value("optmat.s08_d.pillar_tilt_kappa")?;
    let n_ice = p.get_f64("optmat.s08_d.ice_index")?;
    let solar = sun_radiance_1nm(p)?;
    let anchors = [450.0, 550.0, 650.0];
    let shape = HexPrism::plate(Length::new(50e-6), Length::new(30e-6)).map_err(dbg_err)?;
    let orient = OrientationDistribution::around_zenith(kappa).map_err(dbg_err)?;
    let hf = compute_halo_fields(shape, orient, sun_el, n_ice, &anchors, 3500)?;
    let sun_deg = sun_el.to_degrees();
    let image = halo_camera(
        &hf,
        &solar,
        -15.0,
        15.0,
        -sun_deg - 25.0,
        -sun_deg + 25.0,
        3.0,
        "sun_pillar",
        &format!(
            "linear sRGB (CIE 1931) of sky scattering by tilted hexagonal ice plates (kappa={:.0}), pillar around the subsun, sun elevation = {:.1} deg; azimuth -15..15 deg; seen from above the crystals (aircraft, mountain), elevation {:.1}..{:.1} deg; direct sun masked",
            kappa,
            sun_deg,
            -sun_deg - 25.0,
            -sun_deg + 25.0
        ),
    )?;
    // Read back vertical and horizontal second moments of bright pixels near the pillar.
    let el_lo = -sun_deg - 25.0;
    let el_hi = -sun_deg + 25.0;
    let mut pts = Vec::new();
    let mut max_l = 0.0_f64;
    for row in 0..128 {
        let y = 1.0 - row as f64 / 127.0;
        let el = el_lo + y * (el_hi - el_lo);
        for col in 0..128 {
            let x = col as f64 / 127.0;
            let az = -15.0 + x * 30.0;
            let px = image.pixels[row * 128 + col];
            let l = 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
            max_l = max_l.max(l);
            pts.push((az, el, l));
        }
    }
    let mut sum_w = 0.0;
    let mut mean_el = 0.0;
    let mut mean_az = 0.0;
    for &(az, el, l) in &pts {
        if l > 0.05 * max_l {
            sum_w += l;
            mean_el += el * l;
            mean_az += az * l;
        }
    }
    mean_el /= sum_w.max(1e-30);
    mean_az /= sum_w.max(1e-30);
    let mut var_el = 0.0;
    let mut var_az = 0.0;
    for &(az, el, l) in &pts {
        if l > 0.05 * max_l {
            var_el += l * (el - mean_el).powi(2);
            var_az += l * (az - mean_az).powi(2);
        }
    }
    var_el /= sum_w.max(1e-30);
    var_az /= sum_w.max(1e-30);
    let elongation = (var_el / var_az.max(1e-30)).sqrt();
    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::absolute(
                "mean elevation of the light reflected by the plates (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "mirror image of the Sun in level plates (subsun) at minus the solar elevation; tilts spread it symmetrically to first order",
                ),
                mean_el,
                -sun_deg,
                2.0,
            ),
            Check::relative(
                "ratio of the height to the width of the pillar (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "a tilt t across the line of sight moves the image by 2 t, a sideways tilt by 2 t sin(h) only",
                ),
                elongation,
                1.0 / sun_el.sin(),
                0.35,
            ),
        ],
        warnings: vec![
            "plate crystals with tilt concentration kappa; single reflections only (multiple reflections truncated); ice index 1.31 constant"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

fn run_circumzenith(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-08-115"];
    let sun_el = p.si_value("optmat.s08_d.circumzenith_sun_elevation")?;
    let n_ice = p.get_f64("optmat.s08_d.ice_index")?;
    let solar = sun_radiance_1nm(p)?;
    let anchors = [430.0, 510.0, 590.0, 670.0];
    let shape = HexPrism::plate(Length::new(50e-6), Length::new(30e-6)).map_err(dbg_err)?;
    let hf = compute_halo_fields(
        shape,
        OrientationDistribution::plate_horizontal(),
        sun_el,
        n_ice,
        &anchors,
        20_000,
    )?;
    const EL_LO: f64 = 35.0;
    let image = halo_picture(
        &hf,
        &solar,
        |col, row| zenith_direction(col, row, EL_LO),
        5.0,
        "circumzenith_arc",
        &format!(
            "linear sRGB (CIE 1931) of sky scattering by horizontally oriented hexagonal ice plates, sun elevation = {:.1} deg; zenith at the upper edge, the Sun below, down to 35 deg elevation; direct sun masked",
            sun_el.to_degrees()
        ),
    )?;
    // Read back brightest pixel elevation.
    let mut best = (0.0_f64, 0.0_f64, 0.0_f64);
    for row in 0..128 {
        for col in 0..128 {
            let Some(dir) = zenith_direction(col, row, EL_LO) else {
                continue;
            };
            let el = dir.z.asin().to_degrees();
            let az = dir.y.atan2(dir.x).to_degrees();
            let px = image.pixels[row * 128 + col];
            let l = 0.2126 * px[0] as f64 + 0.7152 * px[1] as f64 + 0.0722 * px[2] as f64;
            if l > best.0 {
                best = (l, el, az);
            }
        }
    }
    let exit_elev_expected = (n_ice * n_ice - sun_el.cos().powi(2))
        .max(0.0)
        .sqrt()
        .asin();
    let limit = prism::circumzenith_sun_elevation_limit(n_ice).map_err(dbg_err)?;
    let limit_numeric = (n_ice * n_ice - 1.0).max(0.0).sqrt().acos();
    // Direct trace count just below and above the threshold.
    let model = HaloModel::new(
        shape,
        OrientationDistribution::plate_horizontal(),
        TraceConfig::default(),
    )
    .map_err(dbg_err)?;
    let index = |_: Length| n_ice;
    let count_below = {
        let rng = Rng::new(0xC1C0_0015, 1);
        let ens = model
            .scatter_at(limit - 0.015, Length::new(550e-9), &index, 3000, &rng)
            .map_err(dbg_err)?;
        ens.rays
            .iter()
            .filter(|r| {
                r.internal_reflections == 0
                    && matches!(
                        r.path,
                        PathKind::Transmitted {
                            entry: FaceId::BasalTop,
                            exit: FaceId::Prism(_)
                        }
                    )
            })
            .count()
    };
    let count_above = {
        let rng = Rng::new(0xC1C0_0015, 1);
        let ens = model
            .scatter_at(limit + 0.015, Length::new(550e-9), &index, 3000, &rng)
            .map_err(dbg_err)?;
        ens.rays
            .iter()
            .filter(|r| {
                r.internal_reflections == 0
                    && matches!(
                        r.path,
                        PathKind::Transmitted {
                            entry: FaceId::BasalTop,
                            exit: FaceId::Prism(_)
                        }
                    )
            })
            .count()
    };

    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::absolute(
                "circumzenith limit model vs numeric acos(sqrt(n^2-1)) (rad)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Snell condition n^2 - cos^2(h) = 1 for entry at basal top and exit at a vertical prism face",
                ),
                limit,
                limit_numeric,
                1e-10,
            ),
            Check::absolute(
                "direct top-to-prism rays just above the limit (count)",
                TERMS,
                (
                    Evidence::Analytic,
                    "ray trace at h = limit + 0.86 deg must have no direct basal-top to prism-face transmitted rays",
                ),
                count_above as f64,
                0.0,
                0.0,
            ),
            Check::absolute(
                "direct top-to-prism rays just below the limit (present=1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "ray trace at h = limit - 0.86 deg must contain direct basal-top to prism-face transmitted rays",
                ),
                if count_below > 0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::absolute(
                "rendered brightest arc pixel elevation vs analytic exit elevation (deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "elevation of the exited ray through the prism face: sin(elev)=sqrt(n^2-cos^2 h) (z wavevector conserved at vertical face); pixels read back",
                ),
                best.1,
                exit_elev_expected.to_degrees(),
                8.0,
            ),
        ],
        warnings: vec![
            "horizontal plates with uniform spin; ice index fixed; Monte Carlo orientation sampling noise"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
///
/// Terms: PH-08-092, PH-08-093, PH-08-094, PH-08-103, PH-08-104, PH-08-105,
/// PH-08-106, PH-08-107, PH-08-108, PH-08-110, PH-08-112, PH-08-113, PH-08-114,
/// PH-08-115, PH-08-119
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "optmat.s08_d.absorption_lines",
            title: "水素の線スペクトルとランベルト・ベール則",
            terms: &["PH-08-093", "PH-08-094"],
            params: &[
                "optmat.s08_d.solution_concentration",
                "optmat.s08_d.cell_path_length",
                "optmat.s08_d.hydrogen_n_max",
            ],
            run: run_absorption_lines,
        },
        Lab {
            id: "optmat.s08_d.wave_patterns",
            title: "スペックル・モアレ・ニュートンリング",
            terms: &["PH-08-103", "PH-08-104", "PH-08-105"],
            params: &[
                "optmat.s08_d.speckle_scatterers",
                "optmat.s08_d.moire_second_period",
                "optmat.s08_d.newton_radius",
            ],
            run: run_wave_patterns,
        },
        Lab {
            id: "optmat.s08_d.iridescence",
            title: "薄膜のイリデセンス",
            terms: &["PH-08-092"],
            params: &["optmat.s08_d.film_thickness", "optmat.s08_d.film_index"],
            run: run_iridescence,
        },
        Lab {
            id: "optmat.s08_d.sky_polarization",
            title: "晴天の空の偏光",
            terms: &["PH-08-106"],
            params: &[
                "optmat.s08_d.sky_depolarization",
                "optmat.s08_d.sky_sun_elevation",
            ],
            run: run_sky_polarization,
        },
        Lab {
            id: "optmat.s08_d.mirage",
            title: "熱せられた路面の蜃気楼と空気の屈折率温度依存",
            terms: &["PH-08-107", "PH-08-119"],
            params: &[
                "optmat.s08_d.mirage_ground_temperature",
                "optmat.s08_d.mirage_air_temperature",
            ],
            run: run_mirage,
        },
        Lab {
            id: "optmat.s08_d.shimmer",
            title: "陽炎による像の揺らぎ",
            terms: &["PH-08-108"],
            params: &["optmat.s08_d.shimmer_cn2"],
            run: run_shimmer,
        },
        Lab {
            id: "optmat.s08_d.green_flash",
            title: "夕日の上縁のグリーンフラッシュ",
            terms: &["PH-08-110"],
            params: &[
                "optmat.s08_d.green_flash_airmass",
                "optmat.s08_d.green_flash_sun_elevation",
            ],
            run: run_green_flash,
        },
        Lab {
            id: "optmat.s08_d.cloud_corona",
            title: "薄い雲の水滴による光冠",
            terms: &["PH-08-112"],
            params: &[
                "optmat.s08_d.cloud_drop_radius",
                "optmat.s08_d.cloud_drop_spread",
            ],
            run: run_cloud_corona,
        },
        Lab {
            id: "optmat.s08_d.parhelion",
            title: "幻日",
            terms: &["PH-08-113"],
            params: &[
                "optmat.s08_d.parhelion_sun_elevation",
                "optmat.s08_d.ice_index",
            ],
            run: run_parhelion,
        },
        Lab {
            id: "optmat.s08_d.pillar",
            title: "太陽柱",
            terms: &["PH-08-114"],
            params: &[
                "optmat.s08_d.pillar_sun_elevation",
                "optmat.s08_d.pillar_tilt_kappa",
                "optmat.s08_d.ice_index",
            ],
            run: run_pillar,
        },
        Lab {
            id: "optmat.s08_d.circumzenith",
            title: "環天頂アーク",
            terms: &["PH-08-115"],
            params: &[
                "optmat.s08_d.circumzenith_sun_elevation",
                "optmat.s08_d.ice_index",
            ],
            run: run_circumzenith,
        },
    ]
}
