//! Phenomenon labs of T-0350: gas discharges and electron emission.
//!
//! Terms: PH-07-048, PH-07-049, PH-07-050, PH-07-051, PH-07-052, PH-07-053,
//! PH-07-054, PH-07-055

use echo_core::units::{Energy, Length, Pressure, Temperature};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::discharges::arc::solve_arc_column;
use crate::discharges::breakdown::{
    ambipolar_diffusion_mode, paschen_minimum_numeric, paschen_voltage, spark_rlc_discharge,
    townsend_breakdown_voltage, weibull_probability,
};
use crate::discharges::corona::{
    peek_onset_field, slender_wire_surface_field, space_charge_limited_current_numeric,
};
use crate::discharges::emission::{
    fn_t, fn_v, fowler_nordheim_current_density, fowler_nordheim_exponent, richardson_constant,
    secondary_yield, thermionic_current_density,
};
use crate::discharges::spark::{rasterise_branches, spark_branches};
use crate::discharges::spectra::{
    AIR_SPARK, ARC_GLOW, ARGON_GLOW, CORONA_AIR, Line, NEON_GLOW, blackbody_visible, line_spectrum,
};
use crate::discharges::{
    Capacitance, Conductivity, ElectricField, Inductance, Mobility, RadiationCoefficient,
    Resistance, ThermalConductivity, Voltage,
};
use crate::plasma::constants::{BOLTZMANN, ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, PLANCK};

const HBAR: f64 = PLANCK / (2.0 * core::f64::consts::PI);

fn map_err(e: crate::discharges::DischargeError) -> LabError {
    echo_lab::lab_err(e)
}

fn camera_image(
    name: &str,
    caption: &str,
    width: usize,
    height: usize,
    intensity: &[f64],
    lines: &[Line],
    sigma_nm: f64,
) -> Result<LabImage, LabError> {
    let unit = xyz_of(|nm| line_spectrum(lines, sigma_nm, nm));
    let xyz: Vec<[f64; 3]> = intensity
        .iter()
        .map(|&v| [unit[0] * v, unit[1] * v, unit[2] * v])
        .collect();
    let max_y = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
    let white_y = if max_y > 0.0 { max_y } else { 1.0 };
    LabImage::from_xyz(name, caption, width, height, &xyz, white_y)
}

fn camera_blackbody(
    name: &str,
    caption: &str,
    width: usize,
    height: usize,
    intensity: &[f64],
    temperature_k: f64,
) -> Result<LabImage, LabError> {
    let unit = xyz_of(|nm| blackbody_visible(nm, temperature_k));
    let xyz: Vec<[f64; 3]> = intensity
        .iter()
        .map(|&v| [unit[0] * v, unit[1] * v, unit[2] * v])
        .collect();
    let max_y = xyz.iter().map(|c| c[1]).fold(0.0_f64, f64::max);
    let white_y = if max_y > 0.0 { max_y } else { 1.0 };
    LabImage::from_xyz(name, caption, width, height, &xyz, white_y)
}

fn simpson<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let x = a + i as f64 * h;
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * f(x);
    }
    sum * h / 3.0
}

fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0_f64;
    let mut term = 1.0_f64;
    for k in 1..80 {
        let factor = x / (2.0 * k as f64);
        term *= factor * factor;
        sum += term;
        if term.abs() < 1e-18 * sum.abs() {
            break;
        }
    }
    sum
}

fn interpolate(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    if xs.len() < 2 {
        return ys.first().copied().unwrap_or(0.0);
    }
    if x <= xs[0] {
        return ys[0];
    }
    if x >= xs[xs.len() - 1] {
        return ys[ys.len() - 1];
    }
    let mut lo = 0usize;
    let mut hi = xs.len() - 1;
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if xs[mid] <= x {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t = (x - xs[lo]) / (xs[hi] - xs[lo]);
    ys[lo] * (1.0 - t) + ys[hi] * t
}

// ---------------------------------------------------------------------------
// Breakdown, spark and glow lab: PH-07-048, PH-07-051, PH-07-052
// ---------------------------------------------------------------------------

fn paschen_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-07-048", "PH-07-051", "PH-07-052"];
    let p0 = p.si_value("em.discharges.air_pressure")?;
    let gap = p.si_value("em.discharges.gap")?;
    let a = p.si_value("em.discharges.air_a")?;
    let b = p.si_value("em.discharges.air_b")?;
    let gamma = p.si_value("em.discharges.secondary_coefficient")?;
    let e0 = p.si_value("em.discharges.weibull_e0")?;
    let beta = p.si_value("em.discharges.weibull_beta")?;
    let v0 = p.si_value("em.discharges.spark_voltage")?;
    let cap = p.si_value("em.discharges.spark_capacitance")?;
    let res = p.si_value("em.discharges.spark_resistance")?;
    let ind = p.si_value("em.discharges.spark_inductance")?;
    let glow_r = p.si_value("em.discharges.glow_radius")?;
    let glow_d = p.si_value("em.discharges.glow_diffusion")?;

    let d_len = Length::new(gap);

    // Paschen curve V_b(p) around the ambient pressure.
    let mut paschen_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let frac = i as f64 / 80.0;
        let pressure = p0 * 0.2 * 10.0_f64.powf(frac);
        let vb = paschen_voltage(Pressure::new(pressure), d_len, a, b, gamma).map_err(map_err)?;
        paschen_points.push((pressure, vb.value()));
    }

    // Weibull probability curve.
    let mut weibull_points = Vec::with_capacity(81);
    let e0_field = ElectricField::new(e0);
    for i in 0..=80 {
        let ratio = 0.2 + 1.3 * i as f64 / 80.0;
        let e = ElectricField::new(ratio * e0);
        let pf = weibull_probability(e, e0_field, beta).map_err(map_err)?;
        weibull_points.push((ratio * e0 / 1.0e6, pf));
    }

    // Spark RLC waveform.
    let trace = spark_rlc_discharge(
        Voltage::new(v0),
        Capacitance::new(cap),
        Resistance::new(res),
        Inductance::new(ind),
        300,
        4,
    )
    .map_err(map_err)?;
    let spark_points: Vec<(f64, f64)> = trace
        .time
        .iter()
        .zip(trace.current.iter())
        .map(|(t, i)| (t.value() * 1.0e9, i.value()))
        .collect();

    // Glow ambipolar mode.
    let glow_cells = 400usize;
    let glow =
        ambipolar_diffusion_mode(glow_d, Length::new(glow_r), glow_cells).map_err(map_err)?;
    let glow_points: Vec<(f64, f64)> = glow
        .radius
        .iter()
        .zip(glow.density.iter())
        .map(|(r, n)| (r.value(), glow.ionization_rate * n))
        .collect();

    // Glow tube images for neon and argon.
    let (gw, gh) = (256usize, 128usize);
    let mut glow_intensity = vec![0.0_f64; gw * gh];
    let radius_f = |x: f64| -> f64 {
        // Smooth axial structure: cathode dark space, negative glow, positive column.
        if x < 0.06 {
            0.02 * (x / 0.06)
        } else if x < 0.30 {
            let u = (x - 0.17) / 0.075;
            0.15 + 0.85 * (-0.5 * u * u).exp()
        } else {
            0.42 + 0.10 * (-(x - 0.30) / 0.25).exp()
        }
    };
    let r_nodes: Vec<f64> = glow.radius.iter().map(|r| r.value()).collect();
    let n_nodes = &glow.density;
    for j in 0..gh {
        let v = if gh > 1 {
            (j as f64 / (gh as f64 - 1.0) - 0.5) * 2.0
        } else {
            0.0
        };
        let r = v.abs() * glow_r;
        let radial = interpolate(&r_nodes, n_nodes, r).max(0.0);
        for i in 0..gw {
            let x = i as f64 / (gw as f64 - 1.0);
            glow_intensity[j * gw + i] = radial * radius_f(x);
        }
    }
    let neon = camera_image(
        "neon_glow",
        "ネオン放電管の発光（代表的なネオン輝線スペクトルから CIE 1931 で色を計算、露出は最大輝度で正規化）",
        gw,
        gh,
        &glow_intensity,
        NEON_GLOW,
        2.0,
    )?;
    let argon = camera_image(
        "argon_glow",
        "アルゴン放電管の発光（代表的なアルゴン輝線スペクトルから CIE 1931 で色を計算、露出は最大輝度で正規化）",
        gw,
        gh,
        &glow_intensity,
        ARGON_GLOW,
        2.0,
    )?;

    // Stochastic spark branching image.
    let (sw, sh) = (192usize, 128usize);
    let branches = spark_branches(0x5a17_0350, 4, 75);
    let spark_field = rasterise_branches(&branches, sw, sh, 1.15);
    let spark = camera_image(
        "spark_branches",
        "火花放電の枝（空気の代表的な N2/N2+ 輝線スペクトルから CIE 1931 で色を計算、露出は最大輝度で正規化）",
        sw,
        sh,
        &spark_field,
        AIR_SPARK,
        2.0,
    )?;

    // Independent Weibull check: integrate the density from 0 to 0.8 E0.
    let e_check = 0.8 * e0;
    let p_weibull = weibull_probability(ElectricField::new(e_check), ElectricField::new(e0), beta)
        .map_err(map_err)?;
    let dens = |ev: f64| -> f64 {
        let x = ev / e0;
        if x <= 0.0 {
            return 0.0;
        }
        (beta / e0) * x.powf(beta - 1.0) * (-x.powf(beta)).exp()
    };
    let p_integral = simpson(dens, 0.0, e_check, 2000);

    // Independent Paschen minimum from the analytic stationary point.
    let k = (1.0 + 1.0 / gamma).ln();
    let pd_expected = core::f64::consts::E * k / a;
    let v_expected = core::f64::consts::E * b * k / a;
    let (pd_num, v_num) = paschen_minimum_numeric(a, b, gamma).map_err(map_err)?;

    // Townsend root vs the closed-form Paschen formula evaluated independently here.
    let pd0 = p0 * gap;
    let denom_formula = (a * pd0).ln() - k.ln();
    let v_formula = b * pd0 / denom_formula;
    let v_townsend =
        townsend_breakdown_voltage(Pressure::new(p0), d_len, a, b, gamma).map_err(map_err)?;

    // Spark energy conservation.
    let energy_total = trace.final_energy.value() + trace.dissipated_energy.value();
    let energy_initial = trace.initial_energy.value();

    // Glow eigenvalue vs the continuous analytic value.
    let lambda_expected = glow_d * (core::f64::consts::PI / (2.0 * glow_r)).powi(2);

    let checks = vec![
        Check::relative(
            "Weibull P_f at 0.8 E0",
            &["PH-07-048"],
            (
                Evidence::Analytic,
                "numerical integral of f(E) = (beta/E0)(E/E0)^(beta-1) exp[-(E/E0)^beta] over 0..0.8 E0 (Simpson)",
            ),
            p_weibull,
            p_integral,
            1e-8,
        ),
        Check::relative(
            "Weibull P_f at E0",
            &["PH-07-048"],
            (Evidence::Analytic, "P_f(E0) = 1 - exp(-1)"),
            weibull_probability(ElectricField::new(e0), ElectricField::new(e0), beta)
                .map_err(map_err)?,
            1.0 - (-1.0_f64).exp(),
            1e-12,
        ),
        Check::relative(
            "Paschen minimum p d (Pa m)",
            TERMS,
            (
                Evidence::Analytic,
                "stationary point of V_b(pd): pd_c = e ln(1 + 1/gamma) / A",
            ),
            pd_num,
            pd_expected,
            1e-6,
        ),
        Check::relative(
            "Paschen minimum voltage (V)",
            TERMS,
            (
                Evidence::Analytic,
                "stationary value V_min = e B ln(1 + 1/gamma) / A",
            ),
            v_num.value(),
            v_expected,
            1e-6,
        ),
        Check::relative(
            "Townsend root vs Paschen voltage (V)",
            &["PH-07-048", "PH-07-051"],
            (
                Evidence::Convergence,
                "bisection root of gamma (exp(alpha(E) d) - 1) = 1; closed-form Paschen formula evaluated in the lab",
            ),
            v_townsend.value(),
            v_formula,
            1e-8,
        ),
        Check::relative(
            "spark energy balance (J)",
            &["PH-07-051"],
            (
                Evidence::Invariant,
                "final stored energy + integrated R I^2 equals initial 1/2 C V0^2",
            ),
            energy_total,
            energy_initial,
            1e-6,
        ),
        Check::relative(
            "ambipolar diffusion eigenvalue (s^-1)",
            &["PH-07-052"],
            (
                Evidence::Analytic,
                "continuous lowest mode D (pi / 2R)^2 vs discrete finite-difference eigenvalue",
            ),
            glow.ionization_rate,
            lambda_expected,
            2e-5,
        ),
    ];
    Ok(LabOutput {
        images: vec![spark, neon, argon],
        series: vec![
            Series::new(
                "paschen_curve",
                "pressure (Pa)",
                "breakdown voltage (V)",
                paschen_points,
            ),
            Series::new(
                "weibull_probability",
                "electric field (MV m^-1)",
                "breakdown probability (1)",
                weibull_points,
            ),
            Series::new("spark_current", "time (ns)", "current (A)", spark_points),
            Series::new(
                "glow_profile",
                "radius (m)",
                "local ionization rate (s^-1)",
                glow_points,
            ),
        ],
        checks,
        warnings: vec![
            "空気の A, B, γ と Weibull の E0, β はカードの検証用の例値（未照合）".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Corona lab: PH-07-049
// ---------------------------------------------------------------------------

fn corona_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let radius = p.si_value("em.discharges.corona_radius")?;
    let delta = p.si_value("em.discharges.corona_air_density")?;
    let mu = p.si_value("em.discharges.corona_mobility")?;
    let voltage = p.si_value("em.discharges.corona_voltage")?;
    let gap = p.si_value("em.discharges.corona_gap")?;

    let ec = peek_onset_field(Length::new(radius), delta).map_err(map_err)?;
    let ec1 = peeking_scaled(radius, delta)?;
    let ec2 = peeking_scaled(radius * 100.0, delta)?;
    let slope = ((ec2 - 1.0) / (ec1 - 1.0)).ln() / 100.0_f64.ln();

    let mut onset_points = Vec::with_capacity(60);
    for i in 0..60 {
        let f = 0.5 * 10.0_f64.powf((i as f64 / 59.0) * 1.0);
        let r = radius * f;
        let e = peek_onset_field(Length::new(r), delta).map_err(map_err)?;
        onset_points.push((r, e.value()));
    }

    let field_surface =
        slender_wire_surface_field(Voltage::new(voltage), Length::new(radius), Length::new(gap))
            .map_err(map_err)?;

    let solution = space_charge_limited_current_numeric(
        Voltage::new(voltage),
        Length::new(gap),
        Mobility::new(mu),
        EPSILON_0,
    )
    .map_err(map_err)?;

    let mut field_points = Vec::with_capacity(80);
    for i in 0..80 {
        let t = i as f64 / 79.0;
        let r = radius * (1.0 + 15.0 * t);
        if r >= gap {
            break;
        }
        let e = field_surface.value() * radius / r;
        field_points.push((r, e));
    }

    let j = solution.current_density.value();
    let q_points: Vec<(f64, f64)> = solution
        .field_profile
        .iter()
        .map(|&(s, y)| {
            let e_local = y * voltage / gap;
            let rho = if e_local > 0.0 {
                j / (mu * e_local)
            } else {
                0.0
            };
            (s, rho)
        })
        .collect();

    // Camera image of the corona glow around a thin wire cross-section.
    let (w, h) = (192usize, 192usize);
    let mut intensity = vec![0.0_f64; w * h];
    let half_view = 3.0 * radius;
    for jy in 0..h {
        for ix in 0..w {
            let x = (ix as f64 + 0.5) / w as f64 * 2.0 - 1.0;
            let y = (jy as f64 + 0.5) / h as f64 * 2.0 - 1.0;
            let r = (x * x + y * y).sqrt() * half_view;
            if r <= radius {
                continue;
            }
            let e = field_surface.value() * radius / r;
            let ratio = e / ec.value();
            if ratio > 1.0 {
                let excess = ratio - 1.0;
                intensity[jy * w + ix] = excess * excess * (radius / r);
            }
        }
    }
    let glow = camera_image(
        "corona_glow",
        "細線電極まわりのコロナ発光（空気の代表的な N2+ 輝線スペクトルから CIE 1931 で色を計算、露出は最大輝度で正規化）",
        w,
        h,
        &intensity,
        CORONA_AIR,
        2.5,
    )?;

    let j_expected = 9.0 * EPSILON_0 * mu * voltage * voltage / (8.0 * gap * gap * gap);

    Ok(LabOutput {
        images: vec![glow],
        series: vec![
            Series::new(
                "peek_onset",
                "conductor radius (m)",
                "onset field (V m^-1)",
                onset_points,
            ),
            Series::new(
                "radial_field",
                "radius (m)",
                "electric field (V m^-1)",
                field_points,
            ),
            Series::new(
                "space_charge_density",
                "normalised position x/d (1)",
                "charge density (C m^-3)",
                q_points,
            ),
        ],
        checks: vec![
            Check::absolute(
                "Peek scaling exponent",
                &["PH-07-049"],
                (
                    Evidence::Analytic,
                    "E_c / (31 delta) - 1 = 0.308 / sqrt(delta r) scales as r^-1/2; numeric log ratio at r and 100 r",
                ),
                slope,
                -0.5,
                1e-9,
            ),
            Check::relative(
                "space-charge-limited current density (A m^-2)",
                &["PH-07-049"],
                (
                    Evidence::Convergence,
                    "Mott-Gurney 9 eps0 mu V^2 / (8 d^3) vs RK4 shooting of dE/dx = J/(eps0 mu E) with y0 = 0.01",
                ),
                solution.current_density.value(),
                j_expected,
                1e-3,
            ),
        ],
        warnings: vec![
            "Mott-Gurney の数値計算は原点の特異性を y0 = 0.01 で正則化している（約 1e-4 のずれ）"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

fn peeking_scaled(radius_m: f64, delta: f64) -> Result<f64, LabError> {
    let e = peek_onset_field(Length::new(radius_m), delta).map_err(map_err)?;
    Ok(e.value() / (31.0 * delta * 1.0e5))
}

// ---------------------------------------------------------------------------
// Arc lab: PH-07-050
// ---------------------------------------------------------------------------

fn arc_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sigma = p.si_value("em.discharges.arc_conductivity")?;
    let e_field = p.si_value("em.discharges.arc_field")?;
    let kappa = p.si_value("em.discharges.arc_kappa")?;
    let radius = p.si_value("em.discharges.arc_radius")?;
    let tw = p.si_value("em.discharges.arc_wall_temperature")?;
    let g_coeff = p.si_value("em.discharges.arc_radiation_coefficient")?;
    let g_scale = p.si_value("em.discharges.arc_radiation_scale")?;
    let g = g_coeff * g_scale;

    let cells = 400usize;
    let sol = solve_arc_column(
        Conductivity::new(sigma),
        ElectricField::new(e_field),
        ThermalConductivity::new(kappa),
        RadiationCoefficient::new(g),
        Temperature::new(tw),
        Length::new(radius),
        cells,
    )
    .map_err(map_err)?;

    let temp: Vec<f64> = sol.temperature.iter().map(|t| t.value()).collect();
    let r_nodes: Vec<f64> = sol.radius.iter().map(|r| r.value()).collect();

    let series_points: Vec<(f64, f64)> = r_nodes
        .iter()
        .zip(temp.iter())
        .map(|(&r, &t)| (r, t))
        .collect();

    // Analytic solution with linear radiation loss: T = Tw + q/g [1 - I0(r/L)/I0(R/L)].
    let q = sigma * e_field * e_field;
    let length = (kappa / g).sqrt();
    let delta_t_exact = q / g * (1.0 - 1.0 / bessel_i0(radius / length));
    let delta_t_num = temp[0] - tw;

    // Discrete energy balance: boundary conduction flux + integrated net source = 0.
    let h = radius / cells as f64;
    let mut integral = 0.0_f64;
    for i in 0..cells {
        let r0 = i as f64 * h;
        let r1 = (i + 1) as f64 * h;
        let q0 = q - g * (temp[i] - tw);
        let q1 = q - g * (temp[i + 1] - tw);
        integral += 0.5 * (q0 * r0 + q1 * r1) * h * core::f64::consts::TAU;
    }
    let dtdr_r = (3.0 * temp[cells] - 4.0 * temp[cells - 1] + temp[cells - 2]) / (2.0 * h);
    let flux_boundary = core::f64::consts::TAU * radius * kappa * dtdr_r;
    let balance = (integral + flux_boundary) / (q * core::f64::consts::PI * radius * radius);

    // Camera image of a horizontal arc column.
    let (w, h_px) = (192usize, 128usize);
    let max_delta = (temp[0] - tw).max(1.0);
    let mut intensity = vec![0.0_f64; w * h_px];
    for j in 0..h_px {
        let v = if h_px > 1 {
            (j as f64 / (h_px as f64 - 1.0) - 0.5) * 2.0
        } else {
            0.0
        };
        let r = v.abs() * radius;
        // Nodes are uniform from 0 to R.
        let idx = (r / h).min((cells - 1) as f64) as usize;
        let frac = (r / h - idx as f64).clamp(0.0, 1.0);
        let t_local = temp[idx] * (1.0 - frac) + temp[idx + 1] * frac;
        let t_norm = (t_local - tw) / max_delta;
        for i in 0..w {
            let x = i as f64 / (w as f64 - 1.0);
            let electrode = if x < 0.07 || x > 0.93 { 0.05 } else { 1.0 };
            intensity[j * w + i] = t_norm.max(0.0) * electrode;
        }
    }
    let arc_image = camera_image(
        "arc_column",
        "アーク柱の発光（代表的なアルゴン輝線スペクトルから CIE 1931 で色を計算、露出は最大輝度で正規化）",
        w,
        h_px,
        &intensity,
        ARC_GLOW,
        1.8,
    )?;

    Ok(LabOutput {
        images: vec![arc_image],
        series: vec![Series::new(
            "temperature_profile",
            "radius (m)",
            "temperature (K)",
            series_points,
        )],
        checks: vec![
            Check::relative(
                "centre temperature rise (K)",
                &["PH-07-050"],
                (
                    Evidence::Analytic,
                    "Bessel I0 series solution q/g [1 - I0(R/L)/I0(0)] with L = sqrt(kappa/g)",
                ),
                delta_t_num,
                delta_t_exact,
                2e-6,
            ),
            Check::absolute(
                "energy balance residual / (pi sigma E^2 R^2)",
                &["PH-07-050"],
                (
                    Evidence::Invariant,
                    "boundary conduction flux plus integral of (sigma E^2 - g(T - Tw)) 2 pi r dr is zero",
                ),
                balance,
                0.0,
                1e-4,
            ),
        ],
        warnings: vec!["放射損失は P_rad(T) を g (T - T_w) と線形化した T1 閉包".to_string()],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Emission lab: PH-07-053, PH-07-054, PH-07-055
// ---------------------------------------------------------------------------

fn maxwell_flux_quadrature(temperature: f64, work_function_j: f64) -> f64 {
    let kt = BOLTZMANN * temperature;
    let p0 = (2.0 * ELECTRON_MASS * kt).sqrt();
    let u_max = 8.0_f64;
    let n = 2000usize;
    let ix = simpson(|u| u * (-u * u).exp(), 0.0, u_max, n);
    let iy = simpson(|u| (-u * u).exp(), -u_max, u_max, n);
    let prefactor =
        2.0 * ELEMENTARY_CHARGE * p0.powi(4) / (PLANCK * PLANCK * PLANCK * ELECTRON_MASS);
    prefactor * ix * iy * iy * (-work_function_j / kt).exp()
}

fn wkb_sn_exponent(phi_ev: f64, field: f64) -> Result<f64, LabError> {
    let image_c = ELEMENTARY_CHARGE / (16.0 * core::f64::consts::PI * EPSILON_0);
    let disc = phi_ev * phi_ev - 4.0 * field * image_c;
    if !disc.is_finite() || disc <= 0.0 {
        return Err(LabError("no real Schottky-Nordheim turning points".into()));
    }
    let root = disc.sqrt();
    let x_m = (phi_ev - root) / (2.0 * field);
    let x_p = (phi_ev + root) / (2.0 * field);
    let width = x_p - x_m;
    let n = 2000usize;
    let integral = simpson(
        |theta| {
            let (s, c) = (0.5 * theta).sin_cos();
            let x = x_m + width * s * s;
            let dx_dtheta = width * s * c;
            let barrier = (phi_ev - field * x - image_c / x).max(0.0);
            barrier.sqrt() * dx_dtheta
        },
        0.0,
        core::f64::consts::PI,
        n,
    );
    Ok((2.0 / HBAR) * (2.0 * ELECTRON_MASS * ELEMENTARY_CHARGE).sqrt() * integral)
}

fn emission_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let w_base = p.si_value("em.discharges.emission_work_function")?;
    let temp_k = p.si_value("em.discharges.emission_temperature")?;
    let therm_scale = p.si_value("em.discharges.thermionic_work_function_scale")?;
    let field = p.si_value("em.discharges.emission_field")?;
    let field_scale = p.si_value("em.discharges.field_work_function_scale")?;
    let delta_max_base = p.si_value("em.discharges.secondary_max_yield")?;
    let e_max = p.si_value("em.discharges.secondary_e_max")?;
    let delta_scale = p.si_value("em.discharges.secondary_max_yield_scale")?;

    let w_therm = w_base * therm_scale;
    let w_field = w_base * field_scale;

    // Richardson curve J(T).
    let mut richardson_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let t = 1500.0 + (3000.0 - 1500.0) * i as f64 / 80.0;
        let j = thermionic_current_density(Temperature::new(t), Energy::new(w_therm))
            .map_err(map_err)?;
        richardson_points.push((t, j.value()));
    }

    // Fowler-Nordheim curve ln(J/F^2) vs 1/F.
    let mut fn_points = Vec::with_capacity(61);
    for i in 0..=60 {
        let frac = i as f64 / 60.0;
        let f = field * 0.5 * 3.0_f64.powf(frac);
        let j = fowler_nordheim_current_density(ElectricField::new(f), Energy::new(w_field))
            .map_err(map_err)?;
        fn_points.push((1.0 / f, (j.value() / (f * f)).ln()));
    }

    // Secondary yield curve delta(E).
    let delta_max = delta_max_base * delta_scale;
    let mut secondary_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let s = 0.05 + 3.95 * i as f64 / 80.0;
        let e = Energy::new(s * e_max);
        let d = secondary_yield(e, Energy::new(e_max), delta_max).map_err(map_err)?;
        secondary_points.push((e.value() / ELEMENTARY_CHARGE, d));
    }

    // Filament thermal glow image.
    let (w, h) = (288usize, 144usize);
    let mut intensity = vec![0.0_f64; w * h];
    for j in 0..h {
        let y = (j as f64 + 0.5) / h as f64 - 0.5;
        let band = (-0.5 * (y / 0.10) * (y / 0.10)).exp();
        for i in 0..w {
            let x = (i as f64 + 0.5) / w as f64;
            let end_taper = if x < 0.06 || x > 0.94 { 0.35 } else { 1.0 };
            intensity[j * w + i] = band * end_taper;
        }
    }
    let filament = camera_blackbody(
        "filament_glow",
        "熱電子放出陰極の白熱（黒体放射スペクトルから CIE 1931 で色を計算、露出は最大輝度で正規化）",
        w,
        h,
        &intensity,
        temp_k,
    )?;

    // Checks.
    let t_cur = Temperature::new(temp_k);
    let j_therm = thermionic_current_density(t_cur, Energy::new(w_therm)).map_err(map_err)?;
    let j_quad = maxwell_flux_quadrature(temp_k, w_therm);
    let ag_cm = richardson_constant() / 1.0e4;

    let field_unit = ElectricField::new(field);
    let wf_unit = Energy::new(w_field);
    let g_model = fowler_nordheim_exponent(field_unit, wf_unit).map_err(map_err)?;
    let g_wkb = wkb_sn_exponent(w_field / ELEMENTARY_CHARGE, field)?;

    let f_small = 1e-12_f64;
    let v_small = fn_v(f_small).map_err(map_err)?;
    let t_small = fn_t(f_small).map_err(map_err)?;

    // Secondary peak by independent golden-section maximisation of delta(s).
    let mut lo = 0.05_f64;
    let mut hi = 5.0_f64;
    let invphi = (5.0_f64.sqrt() - 1.0) / 2.0;
    let mut c = hi - invphi * (hi - lo);
    let mut d = lo + invphi * (hi - lo);
    let eval = |s: f64| -> Result<f64, LabError> {
        secondary_yield(Energy::new(s * e_max), Energy::new(e_max), delta_max).map_err(map_err)
    };
    let mut fc = eval(c)?;
    let mut fd = eval(d)?;
    for _ in 0..120 {
        if fc > fd {
            hi = d;
            d = c;
            fd = fc;
            c = hi - invphi * (hi - lo);
            fc = eval(c)?;
        } else {
            lo = c;
            c = d;
            fc = fd;
            d = lo + invphi * (hi - lo);
            fd = eval(d)?;
        }
    }
    let s_peak = 0.5 * (lo + hi);
    let delta_at_peak = eval(1.0)?;
    let s_tiny = 1e-6_f64;
    let linear_limit = eval(s_tiny)? / s_tiny;
    let linear_expected = delta_max * core::f64::consts::E;

    Ok(LabOutput {
        images: vec![filament],
        series: vec![
            Series::new(
                "richardson_curve",
                "temperature (K)",
                "thermionic current density (A m^-2)",
                richardson_points,
            ),
            Series::new(
                "fowler_nordheim_plot",
                "1/F (m V^-1)",
                "ln(J/F^2) (ln A m^-2 V^-2)",
                fn_points,
            ),
            Series::new(
                "secondary_yield",
                "incident energy (eV)",
                "secondary yield (1)",
                secondary_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Richardson-Dushman J vs Maxwell flux quadrature (A m^-2)",
                &["PH-07-053"],
                (
                    Evidence::Analytic,
                    "Simpson quadrature of f(p) v_x over the escaping half-space (prefactor 2e/h^3)",
                ),
                j_therm.value(),
                j_quad,
                1e-7,
            ),
            Check::relative(
                "Richardson constant A_G (A cm^-2 K^-2)",
                &["PH-07-053"],
                (
                    Evidence::Analytic,
                    "CODATA theoretical value from 4 pi m_e e k_B^2 / h^3 is about 120.2 A cm^-2 K^-2 (card §4)",
                ),
                ag_cm,
                120.2,
                1e-3,
            ),
            Check::relative(
                "Fowler-Nordheim exponent vs WKB integral (1)",
                &["PH-07-054"],
                (
                    Evidence::Convergence,
                    "numeric WKB integral of the Schottky-Nordheim barrier (theta substitution, Simpson) vs b v(f) phi^(3/2)/F",
                ),
                g_model,
                g_wkb,
                0.01,
            ),
            Check::relative(
                "v(f) as f -> 0 (1)",
                &["PH-07-054"],
                (Evidence::Analytic, "v(f) = 1 - f + f ln f / 6 -> 1"),
                v_small,
                1.0,
                1e-9,
            ),
            Check::relative(
                "t(f) as f -> 0 (1)",
                &["PH-07-054"],
                (Evidence::Analytic, "t(f) = 1 + f/9 - f ln f / 18 -> 1"),
                t_small,
                1.0,
                1e-9,
            ),
            Check::absolute(
                "secondary yield peak energy s = E/E_max",
                &["PH-07-055"],
                (
                    Evidence::Analytic,
                    "golden-section maximum of delta(s) = delta_max s exp(1 - s) (peak at s = 1)",
                ),
                s_peak,
                1.0,
                1e-6,
            ),
            Check::relative(
                "secondary yield at peak",
                &["PH-07-055"],
                (Evidence::Analytic, "delta(1) = delta_max"),
                delta_at_peak,
                delta_max,
                1e-10,
            ),
            Check::relative(
                "secondary yield small-s slope delta/s",
                &["PH-07-055"],
                (
                    Evidence::Analytic,
                    "lim_{s->0} delta(s)/s = delta_max e (evaluated at s = 1e-6)",
                ),
                linear_limit,
                linear_expected,
                2e-5,
            ),
        ],
        warnings: vec!["仕事関数と E_max の一部はカードの検証用の例値または未照合の値".to_string()],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "em.discharges.breakdown",
            title: "気体・固体の絶縁破壊と火花・グロー放電",
            terms: &["PH-07-048", "PH-07-051", "PH-07-052"],
            params: &[
                "em.discharges.air_pressure",
                "em.discharges.gap",
                "em.discharges.air_a",
                "em.discharges.air_b",
                "em.discharges.secondary_coefficient",
                "em.discharges.weibull_e0",
                "em.discharges.weibull_beta",
                "em.discharges.spark_voltage",
                "em.discharges.spark_capacitance",
                "em.discharges.spark_resistance",
                "em.discharges.spark_inductance",
                "em.discharges.glow_radius",
                "em.discharges.glow_diffusion",
            ],
            run: paschen_lab,
        },
        Lab {
            id: "em.discharges.corona",
            title: "コロナ放電：開始電場とイオン空間電荷電流",
            terms: &["PH-07-049"],
            params: &[
                "em.discharges.corona_radius",
                "em.discharges.corona_air_density",
                "em.discharges.corona_mobility",
                "em.discharges.corona_voltage",
                "em.discharges.corona_gap",
            ],
            run: corona_lab,
        },
        Lab {
            id: "em.discharges.arc",
            title: "アーク柱：Elenbaas-Heller の径方向温度分布",
            terms: &["PH-07-050"],
            params: &[
                "em.discharges.arc_conductivity",
                "em.discharges.arc_field",
                "em.discharges.arc_kappa",
                "em.discharges.arc_radius",
                "em.discharges.arc_wall_temperature",
                "em.discharges.arc_radiation_coefficient",
                "em.discharges.arc_radiation_scale",
            ],
            run: arc_lab,
        },
        Lab {
            id: "em.discharges.emission",
            title: "電子放出：熱電子・電界・二次電子",
            terms: &["PH-07-053", "PH-07-054", "PH-07-055"],
            params: &[
                "em.discharges.emission_work_function",
                "em.discharges.emission_temperature",
                "em.discharges.thermionic_work_function_scale",
                "em.discharges.emission_field",
                "em.discharges.field_work_function_scale",
                "em.discharges.secondary_max_yield",
                "em.discharges.secondary_e_max",
                "em.discharges.secondary_max_yield_scale",
            ],
            run: emission_lab,
        },
    ]
}
