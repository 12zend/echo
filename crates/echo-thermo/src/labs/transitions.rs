//! Labs of T-0348: phase transitions and ordering.
//!
//! Terms: PH-06-027, PH-06-028, PH-06-029, PH-06-030, PH-06-031, PH-06-032,
//! PH-06-046, PH-06-047, PH-06-050, PH-06-053

use std::sync::OnceLock;

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{
    Dimensionless, ElectricCharge, Energy, Length, Mass, Pressure, Temperature, Time,
};
use echo_lab::color::false_color;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::phase_field::cahn_hilliard::{CahnHilliard, CahnHilliardParams};
use crate::transitions::{
    adsorption, bec, diffusion, eutectic, glass, liquid_crystal, magnetic, superconducting,
    superfluid,
};

const N_PIX: usize = 128;

fn f64_of(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

fn lbl(p: &ParamSet, id: &str) -> Result<Temperature, LabError> {
    Ok(Temperature::new(p.si_value(id)?))
}

/// Inverse of the diagnostic false-colour map by nearest LUT entry.
fn decode_false_color(rgb: [f32; 3]) -> f64 {
    static LUT: OnceLock<Vec<[f32; 3]>> = OnceLock::new();
    let lut = LUT.get_or_init(|| (0..=4096).map(|i| false_color(i as f64 / 4096.0)).collect());
    let mut best = 0usize;
    let mut best_d = f64::INFINITY;
    for (i, c) in lut.iter().enumerate() {
        let d = (0..3)
            .map(|k| {
                let diff = rgb[k] as f64 - c[k] as f64;
                diff * diff
            })
            .sum::<f64>();
        if d < best_d {
            best_d = d;
            best = i;
        }
    }
    best as f64 / 4096.0
}

fn false_image(
    name: &str,
    caption: &str,
    field: Vec<f64>,
    range: (f64, f64),
) -> Result<LabImage, LabError> {
    LabImage::false_color(name, caption, N_PIX, N_PIX, &field, range)
}

fn decode_pixel(image: &LabImage, ix: usize, iy: usize) -> f64 {
    decode_false_color(image.pixels[iy * image.width + ix])
}

fn decode_bilinear(image: &LabImage, fx: f64, fy: f64) -> f64 {
    let x = fx.clamp(0.0, 1.0) * (image.width - 1) as f64;
    let y = fy.clamp(0.0, 1.0) * (image.height - 1) as f64;
    let x0 = (x.floor() as usize).min(image.width - 2);
    let y0 = (y.floor() as usize).min(image.height - 2);
    let tx = x - x0 as f64;
    let ty = y - y0 as f64;
    let v00 = decode_pixel(image, x0, y0);
    let v10 = decode_pixel(image, x0 + 1, y0);
    let v01 = decode_pixel(image, x0, y0 + 1);
    let v11 = decode_pixel(image, x0 + 1, y0 + 1);
    (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
}

// ---------------------------------------------------------------------------
// PH-06-027 glass transition
// ---------------------------------------------------------------------------

fn glass_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-06-027"];
    let a = f64_of(p, "thermo.glass.a")?;
    let b = lbl(p, "thermo.glass.b")?;
    let t0 = lbl(p, "thermo.glass.t0")?;
    let relax_scale = f64_of(p, "thermo.glass.relaxation_scale")?;
    let cool_rate = f64_of(p, "thermo.glass.cooling_rate")?;
    let t_start = lbl(p, "thermo.glass.initial_temperature")?;

    let mut visc = Vec::new();
    let t_lo = 610.0_f64;
    let t_hi = 1500.0_f64;
    for i in 0..=80 {
        let t = t_lo + (t_hi - t_lo) * i as f64 / 80.0;
        let v =
            glass::vft_log10_viscosity(a, b, t0, Temperature::new(t)).map_err(echo_lab::lab_err)?;
        visc.push((t, v));
    }

    let tau0 = Time::new(1.0e-13 * relax_scale);
    let t_end = t0.value() + 100.0;
    let path = glass::cool_with_relaxation(
        t_start,
        Temperature::new(t_end),
        cool_rate,
        tau0,
        b,
        t0,
        Time::new(0.2),
    )
    .map_err(echo_lab::lab_err)?;
    let stride = (path.len() / 160).max(1);
    let fictive: Vec<(f64, f64)> = path
        .iter()
        .step_by(stride)
        .map(|&(tb, tf)| (tb.value(), tf.value()))
        .collect();

    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let t = t_lo + (t_hi - t_lo) * ix as f64 / (N_PIX - 1) as f64;
            let v = glass::vft_log10_viscosity(a, b, t0, Temperature::new(t))
                .map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = v.clamp(0.0, 24.0);
        }
    }
    let image = false_image(
        "vft_viscosity",
        "VFT 粘度 log10(η/(Pa s)) の温度依存（横軸 T 610..1500 K、縦腹は同値、範囲 0..24、暗→明）",
        field,
        (0.0, 24.0),
    )?;

    // Independent check: integrate d log10(eta)/dT = -B/(T-T0)^2 by RK4 and
    // compare with the closed-form difference.
    let ta = Temperature::new((t0.value() + 150.0).max(700.0));
    let tb = Temperature::new(ta.value() + 200.0);
    let n_steps = 400;
    let h = (tb.value() - ta.value()) / n_steps as f64;
    let deriv = |t: f64| -> f64 {
        let d = t - t0.value();
        -b.value() / (d * d)
    };
    let mut integrated = 0.0_f64;
    let mut t_cur = ta.value();
    for _ in 0..n_steps {
        let k1 = deriv(t_cur);
        let k2 = deriv(t_cur + 0.5 * h);
        let k3 = deriv(t_cur + 0.5 * h);
        let k4 = deriv(t_cur + h);
        integrated += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
        t_cur += h;
    }
    let closed = glass::vft_log10_viscosity(a, b, t0, tb).map_err(echo_lab::lab_err)?
        - glass::vft_log10_viscosity(a, b, t0, ta).map_err(echo_lab::lab_err)?;

    // Pixel read-back of the VFT curve: where does the decoded field first
    // reach log10(eta) = 12? Compare with the analytic Tg.
    let tg_expected = t0.value() + b.value() / (12.0 - a);
    let target = 12.0 / 24.0;
    let mut tg_pixel = t_hi;
    for ix in 1..N_PIX {
        let v0 = decode_false_color(image.pixels[(N_PIX / 2) * N_PIX + ix - 1]);
        let v1 = decode_false_color(image.pixels[(N_PIX / 2) * N_PIX + ix]);
        if v0 >= target && v1 < target {
            let frac = (v0 - target) / (v0 - v1);
            let col = ix as f64 - 1.0 + frac.clamp(0.0, 1.0);
            tg_pixel = t_lo + (t_hi - t_lo) * col / (N_PIX - 1) as f64;
            break;
        }
    }

    let tf_end = path.last().map(|s| s.1.value()).unwrap_or(0.0);
    let tf_start = path.first().map(|s| s.1.value()).unwrap_or(0.0);
    let eta_at_tg =
        glass::vft_viscosity(a, b, t0, Temperature::new(tg_expected)).map_err(echo_lab::lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "vft_log_viscosity",
                "temperature (K)",
                "log10(viscosity / Pa s)",
                visc,
            ),
            Series::new(
                "fictive_temperature",
                "bath temperature (K)",
                "fictive temperature (K)",
                fictive,
            ),
        ],
        checks: vec![
            Check::relative(
                "VFT slope integral over 200 K",
                TERM,
                (
                    Evidence::Convergence,
                    "RK4 integration of d log10(eta)/dT = -B/(T-T0)^2",
                ),
                closed,
                integrated,
                1.0e-7,
            ),
            Check::relative(
                "Tg from decoded image (log10 eta = 12) vs analytic (K)",
                TERM,
                (Evidence::Analytic, "T_g = T0 + B/(12 - A)"),
                tg_pixel,
                tg_expected,
                0.02,
            ),
            Check::relative(
                "forward VFT viscosity at analytic Tg (Pa s)",
                TERM,
                (
                    Evidence::Analytic,
                    "log10(eta / Pa s) = A + B/(Tg - T0) = 12",
                ),
                eta_at_tg.value(),
                1.0e12,
                1.0e-9,
            ),
        ],
        ..LabOutput::default()
    })
    .and_then(|mut out| {
        // Reject a trajectory that did not preserve the expected monotonicity.
        if tf_end <= t_end + 10.0 || tf_end >= tf_start {
            return Err(LabError(format!(
                "glass fictive trajectory did not freeze: start {tf_start}, end {tf_end}"
            )));
        }
        out.warnings
            .push("VFT A, B, T0 は代表値（原典未照合）".into());
        Ok(out)
    })
}

// ---------------------------------------------------------------------------
// PH-06-028 diffusion-controlled transition
// ---------------------------------------------------------------------------

fn diffusion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-06-028"];
    let jk = f64_of(p, "thermo.diffusion.jmak_k")?;
    let jn = f64_of(p, "thermo.diffusion.jmak_n")?;
    let lsw_k = f64_of(p, "thermo.diffusion.lsw_rate")?;
    let r0 = f64_of(p, "thermo.diffusion.initial_radius")?;
    let iface_scale = f64_of(p, "thermo.diffusion.interface_scale")?;

    let mut jmak = Vec::new();
    for i in 0..=64 {
        let t = 25.0 * i as f64 / 64.0;
        let x = diffusion::jmak_fraction(jk, jn, Time::new(t)).map_err(echo_lab::lab_err)?;
        jmak.push((t, x));
    }
    let mut lsw = Vec::new();
    for i in 0..=64 {
        let t = 1.0e4 * i as f64 / 64.0;
        let r = diffusion::lsw_mean_radius(Length::new(r0), lsw_k, Time::new(t))
            .map_err(echo_lab::lab_err)?;
        lsw.push((t, r.value() * 1.0e9));
    }

    // Cahn–Hilliard single-mode experiment on a 64-cell 1D periodic grid.
    let n = 64usize;
    let dx = 2.0 * std::f64::consts::PI / n as f64;
    let kappa = 0.03125 * iface_scale; // fastest mode k = 4 for h = 1
    let ch_params = CahnHilliardParams {
        dx: Length::new(dx),
        mobility: Dimensionless::new(1.0),
        kappa: Dimensionless::new(kappa),
        barrier_height: Dimensionless::new(1.0),
    };
    let initial: Vec<f64> = (0..n).map(|i| 0.02 * (4.0 * i as f64 * dx).cos()).collect();
    let mut ch = CahnHilliard::new(n, 1, ch_params, initial)
        .map_err(|e| LabError(format!("Cahn-Hilliard: {e:?}")))?;
    for _ in 0..5 {
        ch.step_semi_implicit(Time::new(0.01), 2.0)
            .map_err(|e| LabError(format!("Cahn-Hilliard: {e:?}")))?;
    }
    let comp = ch.composition();
    let cmax = comp.iter().fold(0.0_f64, |m, v| m.max(v.abs())).max(1.0e-6);
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let ci = ix * n / N_PIX;
            field[iy * N_PIX + ix] = comp[ci];
        }
    }
    let image = false_image(
        "cahn_hilliard_mode",
        "Cahn–Hilliard 組成場 c（青=低、黄=高、範囲 ±max|c|）の 1 次元周期パターンを 2 次元に複製した診断図",
        field,
        (-cmax, cmax),
    )?;

    // Independent check: RK4 integration of dX/dt = k n t^(n-1) exp(-k t^n)
    // is not independent of the derivative; instead use dX/dt = k n t^(n-1)(1-X)
    // and compare with the closed-form JMAK at X = 0.5.
    let t_half = (2.0_f64.ln() / jk).powf(1.0 / jn);
    let steps = 4000;
    let h = t_half / steps as f64;
    let mut x = 0.0_f64;
    let rate = |t: f64, xv: f64| jk * jn * t.powf(jn - 1.0) * (1.0 - xv);
    for i in 0..steps {
        let t = i as f64 * h;
        let k1 = rate(t, x);
        let k2 = rate(t + 0.5 * h, x + 0.5 * h * k1);
        let k3 = rate(t + 0.5 * h, x + 0.5 * h * k2);
        let k4 = rate(t + h, x + h * k3);
        x += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    let x_closed =
        diffusion::jmak_fraction(jk, jn, Time::new(t_half)).map_err(echo_lab::lab_err)?;

    // LSW: integrate dr/dt = K/(3 r^2) by RK4 and compare with closed form.
    let t_lsw = 1.0e4;
    let steps_lsw = 2000;
    let h_lsw = t_lsw / steps_lsw as f64;
    let mut r = r0;
    for _ in 0..steps_lsw {
        let f = |rv: f64| lsw_k / (3.0 * rv * rv);
        let k1 = f(r);
        let k2 = f(r + 0.5 * h_lsw * k1);
        let k3 = f(r + 0.5 * h_lsw * k2);
        let k4 = f(r + h_lsw * k3);
        r += h_lsw * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    let r_closed = diffusion::lsw_mean_radius(Length::new(r0), lsw_k, Time::new(t_lsw))
        .map_err(echo_lab::lab_err)?
        .value();

    // Pixel read-back: count positive lobes along a row of the CH image and
    // infer the wavelength; the fastest mode is k_max = sqrt(h/(2 kappa)).
    let row = N_PIX / 2;
    let mut prev_pos = decode_pixel(&image, N_PIX - 1, row) > 0.5;
    let mut lobes = 0usize;
    for ix in 0..N_PIX {
        let pos = decode_pixel(&image, ix, row) > 0.5;
        if pos && !prev_pos {
            lobes += 1;
        }
        prev_pos = pos;
    }
    let lambda_pixel = if lobes > 0 {
        2.0 * std::f64::consts::PI / lobes as f64
    } else {
        0.0
    };
    let lambda_expected = 2.0 * std::f64::consts::PI * (2.0 * kappa).sqrt();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("jmak_fraction", "time (s)", "transformed fraction", jmak),
            Series::new("lsw_radius", "time (s)", "mean radius (nm)", lsw),
        ],
        checks: vec![
            Check::relative(
                "JMAK X(t_half) from RK4 ODE vs closed form",
                TERM,
                (
                    Evidence::Convergence,
                    "RK4 of dX/dt = k n t^(n-1)(1-X) compared with 1-exp(-k t^n), where t_half has k t^n = ln 2",
                ),
                x,
                x_closed,
                1.0e-7,
            ),
            Check::absolute(
                "JMAK fraction at t_half",
                TERM,
                (Evidence::Analytic, "X = 1 - exp(-ln 2) = 1/2"),
                x,
                0.5,
                1.0e-6,
            ),
            Check::relative(
                "LSW radius from RK4 of dr/dt = K/(3r^2) vs closed form",
                TERM,
                (
                    Evidence::Convergence,
                    "RK4 of dr/dt = K/(3r^2) compared with (r0^3 + K t)^(1/3)",
                ),
                r,
                r_closed,
                1.0e-7,
            ),
            Check::relative(
                "CH pattern wavelength read from image pixels",
                TERM,
                (
                    Evidence::Analytic,
                    "fastest mode k_max = sqrt(h/(2 kappa)), lambda = 2 pi / k_max; counted lobes in pixels",
                ),
                lambda_pixel,
                lambda_expected,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-029 magnetic transition
// ---------------------------------------------------------------------------

fn magnetic_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-06-029"];
    let z = f64_of(p, "thermo.magnetic.coordination")?;
    let exchange = f64_of(p, "thermo.magnetic.exchange")?;
    let scale = f64_of(p, "thermo.magnetic.tc_scale")?;
    let kb = f64_of(p, "const.k_B")?;

    let tc0 =
        magnetic::curie_temperature(z, Energy::new(exchange), kb).map_err(echo_lab::lab_err)?;
    let tc = Temperature::new(tc0.value() * scale);

    let mut m_curve = Vec::new();
    let mut chi_curve = Vec::new();
    for i in 0..=80 {
        let t = 0.1 * tc.value() + (1.2 - 0.1) * tc.value() * i as f64 / 80.0;
        let m = magnetic::mean_field_magnetization(Temperature::new(t), tc)
            .map_err(echo_lab::lab_err)?;
        let chi =
            magnetic::reduced_susceptibility(Temperature::new(t), tc).map_err(echo_lab::lab_err)?;
        m_curve.push((t, m));
        chi_curve.push((t, chi));
    }

    let t_lo = 0.2 * tc.value();
    let t_hi = 1.5 * tc.value();
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let t = t_lo + (t_hi - t_lo) * ix as f64 / (N_PIX - 1) as f64;
            let m = magnetic::mean_field_magnetization(Temperature::new(t), tc)
                .map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = m;
        }
    }
    let image = false_image(
        "magnetization_map",
        "平均場磁化 m(T)（横軸 T 0.2..1.5 T_C、縦腹は同値、範囲 0..1、暗→明）",
        field,
        (0.0, 1.0),
    )?;

    // Pixel read-back: transition boundary where m first becomes zero.
    let row = N_PIX / 2;
    let mut t_boundary = t_hi;
    let mut prev = decode_pixel(&image, 0, row);
    for ix in 1..N_PIX {
        let cur = decode_pixel(&image, ix, row);
        if prev > 0.002 && cur <= 0.002 {
            let frac = (prev - 0.002) / (prev - cur).max(1.0e-12);
            let col = ix as f64 - 1.0 + frac.clamp(0.0, 1.0);
            t_boundary = t_lo + (t_hi - t_lo) * col / (N_PIX - 1) as f64;
            break;
        }
        prev = cur;
    }

    // Pixel read-back of m at T = 0.8 Tc against an independent bisection of
    // m = tanh(m / 0.8).
    let t_probe = 0.8 * tc.value();
    let fx = (t_probe - t_lo) / (t_hi - t_lo);
    let m_pixel = decode_bilinear(&image, fx, 0.5);
    let ratio = tc.value() / t_probe;
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if ratio * mid - mid.atanh() > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let m_expected = 0.5 * (lo + hi);

    // Critical amplitude below Tc: m ≈ sqrt(3 (1 - T/Tc)).
    let t_crit = Temperature::new(0.998 * tc.value());
    let m_crit = magnetic::mean_field_magnetization(t_crit, tc).map_err(echo_lab::lab_err)?;
    let amp = magnetic::mean_field_critical_amplitude(t_crit, tc).map_err(echo_lab::lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "magnetization",
                "temperature (K)",
                "magnetization m",
                m_curve,
            ),
            Series::new(
                "susceptibility",
                "temperature (K)",
                "reduced susceptibility",
                chi_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "critical magnetization vs sqrt(3(1-T/Tc))",
                TERM,
                (
                    Evidence::Analytic,
                    "m = tanh((Tc/T)m) expansion near Tc gives sqrt(3 eps)",
                ),
                m_crit,
                amp,
                0.05,
            ),
            Check::relative(
                "Tc read from decoded image boundary (K)",
                TERM,
                (
                    Evidence::Analytic,
                    "T_C = z J / k_B; boundary of m(T) in decoded pixels",
                ),
                t_boundary,
                tc.value(),
                0.03,
            ),
            Check::absolute(
                "m at 0.8 Tc read from decoded image",
                TERM,
                (
                    Evidence::Convergence,
                    "independent bisection of m = tanh((Tc/T)m) at T/Tc = 0.8",
                ),
                m_pixel,
                m_expected,
                0.02,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-030 superconductivity
// ---------------------------------------------------------------------------

fn superconducting_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-06-030"];
    let tc = lbl(p, "thermo.superconducting.tc")?;
    let lambda0 = Length::new(f64_of(p, "thermo.superconducting.penetration_depth")?);
    let ns = f64_of(p, "thermo.superconducting.carrier_density")?;
    let b0 = f64_of(p, "thermo.superconducting.b0")?;
    let mu0 = f64_of(p, "const.mu_0")?;
    let me = f64_of(p, "const.m_e")?;
    let e = f64_of(p, "const.e")?;

    let lambda_london = superconducting::london_penetration_depth(
        Mass::new(2.0 * me),
        ns,
        ElectricCharge::new(2.0 * e),
        mu0,
    )
    .map_err(echo_lab::lab_err)?;

    let mut lam_curve = Vec::new();
    let mut bc_curve = Vec::new();
    for i in 0..=80 {
        let r = 0.05 + 0.94 * i as f64 / 80.0;
        let t = Temperature::new(tc.value() * r);
        let lam = superconducting::two_fluid_penetration_depth(t, tc, lambda0)
            .map_err(echo_lab::lab_err)?;
        let bc = superconducting::critical_field(t, tc, b0).map_err(echo_lab::lab_err)?;
        lam_curve.push((t.value(), lam.value() * 1.0e9));
        bc_curve.push((t.value(), bc));
    }

    let mut zero_t_profile = Vec::new();
    for i in 0..=60 {
        let x = 5.0 * lambda_london.value() * i as f64 / 60.0;
        let b = superconducting::london_field_profile(Length::new(x), 1.0, lambda_london)
            .map_err(echo_lab::lab_err)?;
        zero_t_profile.push((x * 1.0e9, b));
    }

    let t_img = Temperature::new(0.5 * tc.value());
    let lam_img = superconducting::two_fluid_penetration_depth(t_img, tc, lambda0)
        .map_err(echo_lab::lab_err)?;
    let depth_max = 5.0 * lam_img.value();
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let x = depth_max * ix as f64 / (N_PIX - 1) as f64;
            let b = superconducting::london_field_profile(Length::new(x), 1.0, lam_img)
                .map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = b;
        }
    }
    let image = false_image(
        "field_exclusion",
        "超伝導体表面からの磁場 B/B0（横軸深さ 0..5λ(T)、縦腹は同値、範囲 0..1、暗→明）",
        field,
        (0.0, 1.0),
    )?;

    let b_at_lambda = decode_bilinear(&image, 0.2, 0.5);

    // Independent two-fluid analytic identity at T = Tc/2.
    let half = Temperature::new(0.5 * tc.value());
    let lam_half = superconducting::two_fluid_penetration_depth(half, tc, lambda0)
        .map_err(echo_lab::lab_err)?;
    let expected_half = lambda0.value() * (16.0_f64 / 15.0).sqrt();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "penetration_depth",
                "temperature (K)",
                "penetration depth (nm)",
                lam_curve,
            ),
            Series::new("critical_field", "temperature (K)", "B_c (T)", bc_curve),
            Series::new(
                "london_profile_zero_t",
                "depth (nm)",
                "B / B0",
                zero_t_profile,
            ),
        ],
        checks: vec![
            Check::relative(
                "two-fluid penetration depth at Tc/2",
                TERM,
                (
                    Evidence::Analytic,
                    "lambda(T) = lambda0 / sqrt(1 - (T/Tc)^4) gives lambda0 * sqrt(16/15)",
                ),
                lam_half.value(),
                expected_half,
                1.0e-12,
            ),
            Check::relative(
                "decoded field at depth lambda(T) vs 1/e",
                TERM,
                (
                    Evidence::Analytic,
                    "London profile exp(-x/lambda); x = 0.2 of the 5-lambda image width",
                ),
                b_at_lambda,
                (-1.0_f64).exp(),
                0.04,
            ),
            Check::relative(
                "London penetration depth from carrier density (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "lambda_L = sqrt(m* / (mu0 n_s q*^2)) with m* = 2 m_e, q* = 2 e",
                ),
                lambda_london.value(),
                (2.0 * me / (mu0 * ns * (2.0 * e) * (2.0 * e))).sqrt(),
                1.0e-12,
            ),
        ],
        warnings: vec!["臨界温度・侵入深さ・臨界磁場は文献代表値（原典未照合）".into()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-031 superfluidity
// ---------------------------------------------------------------------------

fn superfluid_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-06-031"];
    let tl = lbl(p, "thermo.superfluid.lambda_temperature")?;
    let molar = f64_of(p, "thermo.superfluid.molar_mass")?;
    let exponent = f64_of(p, "thermo.superfluid.exponent")?;
    let h = f64_of(p, "const.h")?;
    let na = f64_of(p, "const.N_A")?;
    let mass = Mass::new(molar / na);
    let kappa = superfluid::circulation_quantum(h, mass).map_err(echo_lab::lab_err)?;

    let mut fraction = Vec::new();
    for i in 0..=80 {
        let t = 1.05 * tl.value() * i as f64 / 80.0;
        let s = superfluid::superfluid_fraction(Temperature::new(t), tl, exponent)
            .map_err(echo_lab::lab_err)?;
        fraction.push((t / tl.value(), s));
    }
    let mut vortex = Vec::new();
    for i in 0..=60 {
        let r = 1.0e-9 * 10.0_f64.powf(4.0 * i as f64 / 60.0);
        let v =
            superfluid::quantized_vortex_speed(kappa, Length::new(r)).map_err(echo_lab::lab_err)?;
        vortex.push((r * 1.0e6, v));
    }

    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let t = tl.value() * ix as f64 / (N_PIX - 1) as f64;
            let s = superfluid::superfluid_fraction(Temperature::new(t), tl, exponent)
                .map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = s;
        }
    }
    let image = false_image(
        "superfluid_fraction",
        "He-4 の超流動分率 ρ_s/ρ（横軸 T 0..T_λ、縦腹は同値、範囲 0..1、暗→明）",
        field,
        (0.0, 1.0),
    )?;

    let frac_half = decode_bilinear(&image, 0.5, 0.5);
    let expected_half = 1.0 - 0.5_f64.powf(exponent);

    // Independent loop integral of the vortex field around a circle.
    let radius = 2.0e-6;
    let segments = 512;
    let speed = superfluid::quantized_vortex_speed(kappa, Length::new(radius))
        .map_err(echo_lab::lab_err)?;
    let dl = 2.0 * std::f64::consts::PI * radius / segments as f64;
    let circulation = speed * dl * segments as f64;
    let expected_circulation = h * na / molar;

    let s_half = superfluid::superfluid_fraction(Temperature::new(0.5 * tl.value()), tl, exponent)
        .map_err(echo_lab::lab_err)?;
    let n_half = superfluid::normal_fraction(Temperature::new(0.5 * tl.value()), tl, exponent)
        .map_err(echo_lab::lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "superfluid_fraction",
                "T / T_lambda",
                "rho_s / rho",
                fraction,
            ),
            Series::new("vortex_speed", "radius (um)", "v_s (m s^-1)", vortex),
        ],
        checks: vec![
            Check::relative(
                "loop integral of quantized vortex speed vs h/m",
                TERM,
                (
                    Evidence::Analytic,
                    "sum of v_s * dl around a circle of radius 2 um equals h/m_He4",
                ),
                circulation,
                expected_circulation,
                1.0e-12,
            ),
            Check::absolute(
                "superfluid fraction at T_lambda/2 decoded from image",
                TERM,
                (
                    Evidence::Analytic,
                    "1 - (1/2)^p with p = two-fluid exponent",
                ),
                frac_half,
                expected_half,
                0.01,
            ),
            Check::absolute(
                "normal + superfluid fraction sum",
                TERM,
                (Evidence::Invariant, "two-fluid model rho = rho_s + rho_n"),
                s_half + n_half,
                1.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-032 Bose-Einstein condensation
// ---------------------------------------------------------------------------

fn bec_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-06-032"];
    let n = f64_of(p, "thermo.bec.number_density")?;
    let molar = f64_of(p, "thermo.bec.molar_mass")?;
    let a_s = f64_of(p, "thermo.bec.scattering_length")?;
    let freq = f64_of(p, "thermo.bec.trap_frequency")?;
    let atoms = f64_of(p, "thermo.bec.atom_number")?;
    let hbar = f64_of(p, "const.hbar")?;
    let kb = f64_of(p, "const.k_B")?;
    let na = f64_of(p, "const.N_A")?;
    let mass_value = molar / na;
    let mass = Mass::new(mass_value);

    let tc = bec::critical_temperature(n, mass, hbar, kb).map_err(echo_lab::lab_err)?;
    let omega = 2.0 * std::f64::consts::PI * freq;

    let mut frac = Vec::new();
    for i in 0..=80 {
        let ratio = 1.2 * i as f64 / 80.0;
        let t = Temperature::new(ratio * tc.value());
        let f = bec::condensate_fraction(t, tc).map_err(echo_lab::lab_err)?;
        frac.push((ratio, f));
    }
    let r_tf = bec::thomas_fermi_radius(atoms, Length::new(a_s), mass, omega, hbar)
        .map_err(echo_lab::lab_err)?;
    let mut profile = Vec::new();
    for i in 0..=80 {
        let r = 1.2 * i as f64 / 80.0;
        let dens = bec::thomas_fermi_density(Length::new(r * r_tf.value()), r_tf, 1.0)
            .map_err(echo_lab::lab_err)?;
        profile.push((r, dens));
    }

    let half_extent = 1.2 * r_tf.value();
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let x = -half_extent + 2.0 * half_extent * (ix as f64 + 0.5) / N_PIX as f64;
            let y = -half_extent + 2.0 * half_extent * (iy as f64 + 0.5) / N_PIX as f64;
            let r = (x * x + y * y).sqrt();
            let dens =
                bec::thomas_fermi_density(Length::new(r), r_tf, 1.0).map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = dens;
        }
    }
    let image = false_image(
        "thomas_fermi_cloud",
        "Thomas–Fermi 凝縮体の規格化密度 n(r)/n0（±1.2 R_TF 四方、範囲 0..1、暗→明）",
        field,
        (0.0, 1.0),
    )?;

    // Pixel read-back: radius where the decoded cloud falls below 0.004.
    let row = N_PIX / 2;
    let mut r_pixel = half_extent;
    for ix in (N_PIX / 2 + 1)..N_PIX {
        let v = decode_pixel(&image, ix, row);
        if v <= 0.004 {
            r_pixel = -half_extent + 2.0 * half_extent * (ix as f64 + 0.5) / N_PIX as f64;
            break;
        }
    }

    // Independent check of zeta(3/2) by Simpson on the Bose integral with x=t^2.
    let steps = 4000;
    let tmax = 8.0_f64;
    let dt = tmax / steps as f64;
    let bg = |t: f64| -> f64 {
        let x = t * t;
        if x < 1.0e-12 {
            2.0
        } else {
            2.0 * t * t / (x.exp() - 1.0)
        }
    };
    let mut integral = bg(0.0) + bg(tmax);
    for i in 1..steps {
        let t = i as f64 * dt;
        integral += if i % 2 == 0 { 2.0 } else { 4.0 } * bg(t);
    }
    integral *= dt / 3.0;
    let zeta_num = integral * 2.0 / std::f64::consts::PI.sqrt();

    // Independent Thomas-Fermi radius arithmetic.
    let a_ho = (hbar / (mass_value * omega)).sqrt();
    let r_expected = a_ho * (15.0 * atoms * a_s / a_ho).powf(0.2);
    let r_threshold_expected = r_expected * (1.0 - 0.004_f64.sqrt()).sqrt();
    let frac_half = bec::condensate_fraction(Temperature::new(0.5 * tc.value()), tc)
        .map_err(echo_lab::lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("condensate_fraction", "T / T_c", "N0 / N", frac),
            Series::new("density_profile", "r / R_TF", "n / n0", profile),
        ],
        checks: vec![
            Check::relative(
                "zeta(3/2) by Simpson Bose integral",
                TERM,
                (
                    Evidence::Convergence,
                    "Simpson integration of int_0^inf sqrt(x)/(e^x-1) dx = (sqrt(pi)/2) zeta(3/2)",
                ),
                zeta_num,
                bec::ZETA_THREE_HALVES,
                1.0e-5,
            ),
            Check::relative(
                "critical temperature from model vs zeta-integral formula (K)",
                TERM,
                (
                    Evidence::Analytic,
                    "T_c = (2 pi hbar^2/(m k_B))(n/zeta)^(2/3) using zeta from numerical integral",
                ),
                tc.value(),
                (2.0 * std::f64::consts::PI * hbar * hbar / (mass_value * kb))
                    * (n / zeta_num).powf(2.0 / 3.0),
                1.0e-5,
            ),
            Check::absolute(
                "condensate fraction at T = Tc/2",
                TERM,
                (Evidence::Analytic, "1 - (1/2)^(3/2) = 0.6464466"),
                frac_half,
                0.646_446_609_5,
                1.0e-6,
            ),
            Check::relative(
                "Thomas-Fermi threshold radius read from decoded image (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "R_TF = a_ho (15 N a_s / a_ho)^(1/5), radius where n/n0 = 0.004",
                ),
                r_pixel,
                r_threshold_expected,
                0.025,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-046 adsorption / PH-06-047 desorption
// ---------------------------------------------------------------------------

fn adsorption_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temp = lbl(p, "thermo.adsorption.temperature")?;
    let k0 = f64_of(p, "thermo.adsorption.langmuir_k0")?;
    let heat = f64_of(p, "thermo.adsorption.heat")?;
    let monolayer = f64_of(p, "thermo.adsorption.monolayer")?;
    let ed = f64_of(p, "thermo.adsorption.desorption_energy")?;
    let nu = f64_of(p, "thermo.adsorption.frequency_factor")?;
    let order = f64_of(p, "thermo.adsorption.order")?;

    let k = adsorption::langmuir_k_from_heat(k0, heat, temp).map_err(echo_lab::lab_err)?;
    let p_max = 5.0 / k;
    let mut langmuir = Vec::new();
    for i in 0..=80 {
        let pressure = Pressure::new(p_max * i as f64 / 80.0);
        let theta = adsorption::langmuir_coverage(k, pressure).map_err(echo_lab::lab_err)?;
        langmuir.push((pressure.value(), theta));
    }
    let mut bet = Vec::new();
    for i in 1..=95 {
        let x = i as f64 / 100.0;
        let amount = adsorption::bet_amount(monolayer, 100.0, x).map_err(echo_lab::lab_err)?;
        bet.push((x, amount * 1.0e6));
    }

    let r_gas = adsorption::GAS_CONSTANT;
    let k_des = nu * (-ed / (r_gas * temp.value())).exp();
    let t_max = 5.0 / k_des;
    let mut desorb = Vec::new();
    for i in 0..=60 {
        let t = t_max * i as f64 / 60.0;
        let theta = adsorption::desorb_rk4(1.0, nu, order, ed, temp, Time::new(t), 120)
            .map_err(echo_lab::lab_err)?;
        desorb.push((t, theta));
    }

    // Diagnostic map theta(log P, T).
    let log_p_min = -1.0_f64;
    let log_p_max = 3.0_f64;
    let t_min = 270.0_f64;
    let t_max_img = 350.0_f64;
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        let t = t_min + (t_max_img - t_min) * iy as f64 / (N_PIX - 1) as f64;
        let kt = adsorption::langmuir_k_from_heat(k0, heat, Temperature::new(t))
            .map_err(echo_lab::lab_err)?;
        for ix in 0..N_PIX {
            let logp = log_p_min + (log_p_max - log_p_min) * ix as f64 / (N_PIX - 1) as f64;
            let theta = adsorption::langmuir_coverage(kt, Pressure::new(10.0_f64.powf(logp)))
                .map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = theta;
        }
    }
    let image = false_image(
        "langmuir_map",
        "Langmuir 被覆率 θ(P, T)（横軸 log10 P 1e-1..1e3 Pa、縦軸 T 270..350 K、範囲 0..1、暗→明）",
        field,
        (0.0, 1.0),
    )?;

    // Pixel read-back at P = 1/K(T_test), where the analytic coverage is 1/2.
    let t_test = temp.value().clamp(t_min, t_max_img);
    let k_test = adsorption::langmuir_k_from_heat(k0, heat, Temperature::new(t_test))
        .map_err(echo_lab::lab_err)?;
    let p_test = 1.0 / k_test;
    let fx = (p_test.log10() - log_p_min) / (log_p_max - log_p_min);
    let fy = (t_test - t_min) / (t_max_img - t_min);
    let theta_pixel = decode_bilinear(&image, fx, fy);

    // Independent detailed-balance ODE: dtheta/dt = K P (1-theta) - theta.
    let p_ode = 1.0 / k;
    let theta_eq =
        adsorption::langmuir_coverage(k, Pressure::new(p_ode)).map_err(echo_lab::lab_err)?;
    let mut th = 0.0_f64;
    let n_steps = 4000;
    let dt = 20.0 / n_steps as f64;
    for _ in 0..n_steps {
        let f = |x: f64| k * p_ode * (1.0 - x) - x;
        let k1 = f(th);
        let k2 = f(th + 0.5 * dt * k1);
        let k3 = f(th + 0.5 * dt * k2);
        let k4 = f(th + dt * k3);
        th += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }

    // Independent first-order decay check for Polanyi-Wigner.
    let theta_after = adsorption::desorb_rk4(0.8, nu, 1.0, ed, temp, Time::new(2.0 / k_des), 200)
        .map_err(echo_lab::lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "langmuir_isotherm",
                "pressure (Pa)",
                "coverage theta",
                langmuir,
            ),
            Series::new(
                "bet_isotherm",
                "relative pressure",
                "adsorbed amount (umol m^-2)",
                bet,
            ),
            Series::new("desorption_curve", "time (s)", "coverage theta", desorb),
        ],
        checks: vec![
            Check::absolute(
                "Langmuir coverage from steady-state detailed-balance ODE",
                &["PH-06-046"],
                (
                    Evidence::Convergence,
                    "RK4 steady state of dtheta/dt = K P (1-theta) - theta compared with K P/(1+K P)",
                ),
                th,
                theta_eq,
                1.0e-6,
            ),
            Check::absolute(
                "Langmuir coverage at P = 1/K read from decoded image",
                &["PH-06-046"],
                (Evidence::Analytic, "theta = K P/(1+K P) = 1/2 at P = 1/K"),
                theta_pixel,
                0.5,
                0.02,
            ),
            Check::relative(
                "first-order Polanyi-Wigner desorption vs exp(-k t)",
                &["PH-06-047"],
                (
                    Evidence::Analytic,
                    "theta(t) = 0.8 exp(-2) for n = 1 and t = 2/k_des",
                ),
                theta_after,
                0.8 * (-2.0_f64).exp(),
                1.0e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-050 eutectic solidification
// ---------------------------------------------------------------------------

fn eutectic_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-06-050"];
    let c_e = f64_of(p, "thermo.eutectic.eutectic_composition")?;
    let c_a = f64_of(p, "thermo.eutectic.alpha_composition")?;
    let c_b = f64_of(p, "thermo.eutectic.beta_composition")?;
    let c0 = f64_of(p, "thermo.eutectic.composition")?;
    let vel = f64_of(p, "thermo.eutectic.growth_velocity")?;
    let k_jh = f64_of(p, "thermo.eutectic.jackson_hunt_k")?;
    let spacing_scale = f64_of(p, "thermo.eutectic.spacing_scale")?;

    let mut lever = Vec::new();
    for i in 0..=80 {
        let c = c_a + (c_b - c_a) * i as f64 / 80.0;
        let (_fa, fb) = eutectic::lever_rule_fractions(c, c_a, c_b).map_err(echo_lab::lab_err)?;
        lever.push((c, fb));
    }
    let (_fa0, fb0) = eutectic::lever_rule_fractions(c0, c_a, c_b).map_err(echo_lab::lab_err)?;
    lever.push((c0, fb0));
    lever.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(core::cmp::Ordering::Equal));
    let mut spacing = Vec::new();
    for i in 0..=60 {
        let v = 1.0e-6 * 100.0_f64.powf(i as f64 / 60.0);
        let lam = eutectic::lamellar_spacing(v, k_jh).map_err(echo_lab::lab_err)?;
        spacing.push((v, lam.value() * spacing_scale * 1.0e6));
    }

    let lambda = eutectic::lamellar_spacing(vel, k_jh).map_err(echo_lab::lab_err)?;
    let lambda_eff = Length::new(lambda.value() * spacing_scale);
    const WIDTH: f64 = 40.0e-6;
    let width = WIDTH;
    let mut field = vec![0.0; N_PIX * N_PIX];
    for iy in 0..N_PIX {
        for ix in 0..N_PIX {
            let x = width * ix as f64 / N_PIX as f64;
            let c = eutectic::lamellar_composition(x, lambda_eff, c_e, 0.1)
                .map_err(echo_lab::lab_err)?;
            field[iy * N_PIX + ix] = c;
        }
    }
    let image = false_image(
        "lamellar_pattern",
        "共晶の層状組成場 c(x)（幅 40 µm、範囲 0..1、暗→明）",
        field,
        (0.0, 1.0),
    )?;

    // Pixel read-back: count local maxima along the centre row.
    let row = N_PIX / 2;
    let mut peaks = 0usize;
    for ix in 0..N_PIX {
        let left = decode_pixel(&image, (ix + N_PIX - 1) % N_PIX, row);
        let c = decode_pixel(&image, ix, row);
        let right = decode_pixel(&image, (ix + 1) % N_PIX, row);
        if c > left && c >= right {
            peaks += 1;
        }
    }
    let lam_pixel = if peaks > 0 { width / peaks as f64 } else { 0.0 };
    let lam_expected = k_jh.sqrt() / vel.sqrt() * spacing_scale;

    let (fa_e, fb_e) = eutectic::lever_rule_fractions(c_e, c_a, c_b).map_err(echo_lab::lab_err)?;
    let mass_balance = fa_e * c_a + fb_e * c_b;
    let (f_primary, f_liq) =
        eutectic::primary_eutectic_fractions(c0, c_e, c_a).map_err(echo_lab::lab_err)?;
    let primary_balance = f_primary * c_a + f_liq * c_e;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("lever_rule", "composition C", "beta phase fraction", lever),
            Series::new(
                "spacing_vs_velocity",
                "growth velocity (m s^-1)",
                "lamellar spacing (um)",
                spacing,
            ),
        ],
        checks: vec![
            Check::relative(
                "eutectic tie-line mass balance",
                TERM,
                (
                    Evidence::Invariant,
                    "f_alpha C_alpha + f_beta C_beta = C_E from lever rule",
                ),
                mass_balance,
                c_e,
                1.0e-12,
            ),
            Check::relative(
                "primary alpha + eutectic liquid balance",
                TERM,
                (Evidence::Invariant, "f_primary C_alpha + f_liq C_E = C0"),
                primary_balance,
                c0,
                1.0e-12,
            ),
            Check::relative(
                "lamellar spacing read from decoded image pixels (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "lambda = sqrt(K_eff / V) with K_eff = spacing_scale^2 K; count peaks in the 40 um strip",
                ),
                lam_pixel,
                lam_expected,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-06-053 liquid-crystal transition
// ---------------------------------------------------------------------------

fn liquid_crystal_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-06-053"];
    let t_ni = lbl(p, "thermo.lc.transition_temperature")?;
    let temp = lbl(p, "thermo.lc.temperature")?;
    let delta_n_max = f64_of(p, "thermo.lc.delta_n_max")?;
    let thickness = Length::new(f64_of(p, "thermo.lc.cell_thickness")?);

    let mut s_curve = Vec::new();
    let mut dn_curve = Vec::new();
    for i in 0..=32 {
        let t = t_ni.value() * (0.9 + 0.2 * i as f64 / 32.0);
        let s = liquid_crystal::maier_saupe_order(Temperature::new(t), t_ni)
            .map_err(echo_lab::lab_err)?;
        let dn = liquid_crystal::birefringence(delta_n_max, s).map_err(echo_lab::lab_err)?;
        s_curve.push((t, s));
        dn_curve.push((t, dn));
    }

    let s_now = liquid_crystal::maier_saupe_order(temp, t_ni).map_err(echo_lab::lab_err)?;
    let dn_now = liquid_crystal::birefringence(delta_n_max, s_now).map_err(echo_lab::lab_err)?;
    let lambda_light = 550.0e-9_f64;
    let cmf = cie1931_2deg().eval(Length::new(lambda_light));

    let mut xyz = vec![[0.0; 3]; N_PIX * N_PIX];
    for ix in 0..N_PIX {
        let xf = ix as f64 / (N_PIX - 1) as f64;
        let d = thickness.value() * (0.1 + 1.5 * xf);
        let phase = std::f64::consts::PI * dn_now * d / lambda_light;
        let intensity = phase.sin().powi(2);
        let color = [intensity * cmf[0], intensity * cmf[1], intensity * cmf[2]];
        for iy in 0..N_PIX {
            xyz[iy * N_PIX + ix] = color;
        }
    }
    let white_y = cmf[1].max(1.0e-12) / 0.9;
    let image = LabImage::from_xyz(
        "crossed_polarizers",
        "直交偏光板の間の液晶セル（楔形厚さ 0.1..1.6 d、550 nm 単色、透過率 sin²(π Δn d/λ)）",
        N_PIX,
        N_PIX,
        &xyz,
        white_y,
    )?;

    // Pixel read-back: first transmission maximum along the wedge.
    let row = N_PIX / 2;
    let green: Vec<f64> = image.pixels[row * N_PIX..(row + 1) * N_PIX]
        .iter()
        .map(|p| p[1] as f64)
        .collect();
    let max_g = green.iter().fold(0.0_f64, |m, v| m.max(*v));
    let mut first_max_col = None;
    for ix in 1..(N_PIX - 1) {
        if green[ix] >= green[ix - 1] && green[ix] > green[ix + 1] && green[ix] > 0.2 * max_g {
            first_max_col = Some(ix);
            break;
        }
    }
    let d_pixel = match first_max_col {
        Some(ix) => thickness.value() * (0.1 + 1.5 * (ix as f64 / (N_PIX - 1) as f64)),
        None => 0.0,
    };
    let d_expected = lambda_light / (2.0 * dn_now);

    // Order jump at the transition, and isotropic above it.
    let s_below = liquid_crystal::maier_saupe_order(Temperature::new(0.999 * t_ni.value()), t_ni)
        .map_err(echo_lab::lab_err)?;
    let s_above = liquid_crystal::maier_saupe_order(Temperature::new(1.001 * t_ni.value()), t_ni)
        .map_err(echo_lab::lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("order_parameter", "temperature (K)", "S", s_curve),
            Series::new("birefringence", "temperature (K)", "Delta n", dn_curve),
        ],
        checks: vec![
            Check::relative(
                "Maier-Saupe order just below T_NI vs S_c",
                TERM,
                (
                    Evidence::Analytic,
                    "Maier-Saupe self-consistency has S_c ~ 0.429 at U/(k_B T_NI) = 4.541",
                ),
                s_below,
                liquid_crystal::S_CRITICAL,
                0.05,
            ),
            Check::absolute(
                "order parameter just above T_NI is isotropic",
                TERM,
                (Evidence::Analytic, "S = 0 for T > T_NI"),
                s_above,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "first bright fringe thickness read from pixels (m)",
                TERM,
                (Evidence::Analytic, "maximum at Delta n d = lambda / 2"),
                d_pixel,
                d_expected,
                0.05,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "thermo.glass_transition",
            title: "ガラス転移と VFT 構造緩和",
            terms: &["PH-06-027"],
            params: &[
                "thermo.glass.a",
                "thermo.glass.b",
                "thermo.glass.t0",
                "thermo.glass.relaxation_scale",
                "thermo.glass.cooling_rate",
                "thermo.glass.initial_temperature",
            ],
            run: glass_lab,
        },
        Lab {
            id: "thermo.diffusion_transition",
            title: "拡散相転移：JMAK・LSW・Cahn–Hilliard",
            terms: &["PH-06-028"],
            params: &[
                "thermo.diffusion.jmak_k",
                "thermo.diffusion.jmak_n",
                "thermo.diffusion.lsw_rate",
                "thermo.diffusion.initial_radius",
                "thermo.diffusion.interface_scale",
            ],
            run: diffusion_lab,
        },
        Lab {
            id: "thermo.magnetic_transition",
            title: "磁気相転移と平均場磁化",
            terms: &["PH-06-029"],
            params: &[
                "thermo.magnetic.coordination",
                "thermo.magnetic.exchange",
                "thermo.magnetic.tc_scale",
            ],
            run: magnetic_lab,
        },
        Lab {
            id: "thermo.superconducting_transition",
            title: "超伝導への転移と磁場排除",
            terms: &["PH-06-030"],
            params: &[
                "thermo.superconducting.tc",
                "thermo.superconducting.penetration_depth",
                "thermo.superconducting.carrier_density",
                "thermo.superconducting.b0",
            ],
            run: superconducting_lab,
        },
        Lab {
            id: "thermo.superfluid_transition",
            title: "He-4 の超流動転移と循環量子",
            terms: &["PH-06-031"],
            params: &[
                "thermo.superfluid.lambda_temperature",
                "thermo.superfluid.molar_mass",
                "thermo.superfluid.exponent",
            ],
            run: superfluid_lab,
        },
        Lab {
            id: "thermo.bec_transition",
            title: "ボース・アインシュタイン凝縮",
            terms: &["PH-06-032"],
            params: &[
                "thermo.bec.number_density",
                "thermo.bec.molar_mass",
                "thermo.bec.scattering_length",
                "thermo.bec.trap_frequency",
                "thermo.bec.atom_number",
            ],
            run: bec_lab,
        },
        Lab {
            id: "thermo.adsorption_desorption",
            title: "吸着等温線と脱着速度",
            terms: &["PH-06-046", "PH-06-047"],
            params: &[
                "thermo.adsorption.temperature",
                "thermo.adsorption.langmuir_k0",
                "thermo.adsorption.heat",
                "thermo.adsorption.monolayer",
                "thermo.adsorption.desorption_energy",
                "thermo.adsorption.frequency_factor",
                "thermo.adsorption.order",
            ],
            run: adsorption_lab,
        },
        Lab {
            id: "thermo.eutectic_transition",
            title: "共晶凝固と層状組織",
            terms: &["PH-06-050"],
            params: &[
                "thermo.eutectic.eutectic_composition",
                "thermo.eutectic.alpha_composition",
                "thermo.eutectic.beta_composition",
                "thermo.eutectic.composition",
                "thermo.eutectic.growth_velocity",
                "thermo.eutectic.jackson_hunt_k",
                "thermo.eutectic.spacing_scale",
            ],
            run: eutectic_lab,
        },
        Lab {
            id: "thermo.liquid_crystal_transition",
            title: "液晶のネマチック–等方転移",
            terms: &["PH-06-053"],
            params: &[
                "thermo.lc.transition_temperature",
                "thermo.lc.temperature",
                "thermo.lc.delta_n_max",
                "thermo.lc.cell_thickness",
            ],
            run: liquid_crystal_lab,
        },
    ]
}
