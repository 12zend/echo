//! Labs of T-0341: sintering, consolidation, drying cracks, hygroscopic
//! deformation, hydration hardening and gel swelling.
//!
//! Terms: PH-04-054, PH-04-055, PH-04-065, PH-04-066, PH-04-067, PH-04-068

use std::f64::consts::PI;

use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::elastic::{Stiffness, Strain};
use crate::porous_drying as pd;

const SINTERING_PARAMS: &[&str] = &[
    "continuum.sintering.viscosity.scale",
    "continuum.sintering.surface_energy.scale",
];
const CONSOLIDATION_PARAMS: &[&str] = &[
    "continuum.consolidation.permeability.scale",
    "continuum.consolidation.compressibility.scale",
];
const DRYING_PARAMS: &[&str] = &[
    "continuum.drying.shrinkage.scale",
    "continuum.drying.toughness.scale",
];
const HYGRO_PARAMS: &[&str] = &[
    "continuum.hygroscopic.expansion.scale",
    "continuum.hygroscopic.diffusivity.scale",
];
const HYDRATION_PARAMS: &[&str] = &[
    "continuum.hydration.time_constant.scale",
    "continuum.hydration.heat.scale",
];
const GEL_PARAMS: &[&str] = &[
    "continuum.gel.crosslink.scale",
    "continuum.gel.friction.scale",
];

fn luminance(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

/// White luminance of the flat spectrum 1 used by `LabImage::from_xyz`.
fn white_y() -> f64 {
    xyz_of(|_| 1.0)[1]
}

// ---------------------------------------------------------------------------
// PH-04-054 sintering
// ---------------------------------------------------------------------------

/// Independent implicit-first-step RK4 integration of `dx/dt = K / x`,
/// `K = 3 gamma a / (4 eta)`, from `x(0) = 0`.
fn sintering_ode_neck(gamma: f64, a: f64, eta: f64, t_end: f64) -> f64 {
    let k = 3.0 * gamma * a / (4.0 * eta);
    let n = 8000usize;
    let dt = t_end / n as f64;
    // Backward-Euler first step: x1 / dt = K / x1 -> x1 = sqrt(K dt).
    let mut x = (k * dt).sqrt();
    let f = |v: f64| k / v;
    for _ in 1..n {
        let k1 = f(x);
        let k2 = f(x + 0.5 * dt * k1);
        let k3 = f(x + 0.5 * dt * k2);
        let k4 = f(x + dt * k3);
        x += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    x
}

fn sintering_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-054"];
    let visc_scale = p.si_value("continuum.sintering.viscosity.scale")?;
    let surf_scale = p.si_value("continuum.sintering.surface_energy.scale")?;
    let a = 2.0e-5;
    let gamma = 0.3 * surf_scale;
    let eta = 1.0e4 * visc_scale;
    let model = pd::SinteringViscous::new(gamma, Length::new(a), eta).map_err(lab_err)?;
    let t_end = 0.03;
    let x_model = model
        .neck_radius(Time::new(t_end))
        .map_err(lab_err)?
        .value();
    let x_ode = sintering_ode_neck(gamma, a, eta, t_end);

    let mut points = Vec::with_capacity(81);
    for i in 0..=80 {
        let t = t_end * i as f64 / 80.0;
        let x = model.neck_radius(Time::new(t)).map_err(lab_err)?.value();
        points.push((t, x));
    }
    let series = Series::new("neck_growth", "time (s)", "neck radius (m)", points);

    // Diagnostic cross-section of two touching spheres and the neck at t_end.
    let width = 161usize;
    let height = 120usize;
    let x_range = 2.0 * a;
    let y_range = 1.5 * a;
    let dx = 2.0 * x_range / width as f64;
    let dy = 2.0 * y_range / height as f64;
    let mut field = vec![0.0_f64; width * height];
    for row in 0..height {
        let y = -y_range + (row as f64 + 0.5) * dy;
        for col in 0..width {
            let x = -x_range + (col as f64 + 0.5) * dx;
            let in_left = (x + a) * (x + a) + y * y < a * a;
            let in_right = (x - a) * (x - a) + y * y < a * a;
            let in_neck = x.abs() < 0.5 * x_model && y.abs() < x_model;
            if in_left || in_right || in_neck {
                field[row * width + col] = 1.0;
            }
        }
    }
    let image = LabImage::false_color(
        "sintering_neck",
        "断面の粒子（粒子半径 a = 20 µm）とネック。黄 = 粒子（1）、青 = 空隙（0）",
        width,
        height,
        &field,
        (0.0, 1.0),
    )?;
    // Read the neck half-width back from the rendered pixels at the contact column.
    let center_col = width / 2;
    let mut occupied = 0usize;
    for row in 0..height {
        if luminance(image.pixels[row * width + center_col]) > 0.5 {
            occupied += 1;
        }
    }
    let measured_half = 0.5 * occupied as f64 * dy;

    Ok(LabOutput {
        images: vec![image],
        series: vec![series],
        checks: vec![
            Check::relative(
                "neck radius at t_end (m)",
                TERM,
                (
                    Evidence::Convergence,
                    "RK4 integration of the neck-growth ODE dx/dt = 3 gamma a / (4 eta x) from an implicit first step",
                ),
                x_model,
                x_ode,
                2.0e-4,
            ),
            Check::absolute(
                "neck half-width from image pixels (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "geometric width of the rendered neck equals the independent ODE neck radius",
                ),
                measured_half,
                x_ode,
                1.5 * dy,
            ),
            Check::relative(
                "x^2 / t at t_end (m^2 s^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "the ODE dx/dt = 3 gamma a / (4 eta x) has d(x^2)/dt = 3 gamma a / (2 eta)",
                ),
                x_model * x_model / t_end,
                3.0 * gamma * a / (2.0 * eta),
                1.0e-10,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-055 consolidation
// ---------------------------------------------------------------------------

/// Crank-Nicolson solver for one-dimensional consolidation on z in [0, 1],
/// drained at z = 0 and impermeable at z = 1, uniform initial excess pressure 1.
/// Returns the average degree of consolidation `U = 1 - mean(u)`.
fn cn_consolidation(tv: f64, nodes: usize, steps: usize) -> Result<f64, LabError> {
    let n = nodes;
    let dz = 1.0 / (n - 1) as f64;
    let dt = tv / steps as f64;
    let r = dt / (2.0 * dz * dz);
    let mut u = vec![1.0_f64; n];
    u[0] = 0.0;
    let mut next = u.clone();
    for _ in 0..steps {
        next[0] = 0.0;
        // Unknowns are indices 1..=n-1. Thomas algorithm on a tridiagonal matrix.
        let m = n - 1;
        let mut lower = vec![0.0_f64; m];
        let mut diag = vec![0.0_f64; m];
        let mut upper = vec![0.0_f64; m];
        let mut rhs = vec![0.0_f64; m];
        for k in 0..m {
            let i = k + 1;
            if i < n - 1 {
                lower[k] = -r;
                diag[k] = 1.0 + 2.0 * r;
                upper[k] = -r;
                rhs[k] = (1.0 - 2.0 * r) * u[i] + r * (u[i - 1] + u[i + 1]);
            } else {
                // Impermeable bottom: ghost u_{n} = u_{n-2}.
                lower[k] = -2.0 * r;
                diag[k] = 1.0 + 2.0 * r;
                upper[k] = 0.0;
                rhs[k] = (1.0 - 2.0 * r) * u[i] + 2.0 * r * u[i - 1];
            }
        }
        for k in 1..m {
            let w = lower[k] / diag[k - 1];
            diag[k] -= w * upper[k - 1];
            rhs[k] -= w * rhs[k - 1];
        }
        next[m] = rhs[m - 1] / diag[m - 1];
        for k in (0..m - 1).rev() {
            next[k + 1] = (rhs[k] - upper[k] * next[k + 2]) / diag[k];
        }
        u.copy_from_slice(&next);
    }
    let mut sum = 0.5 * (u[0] + u[n - 1]);
    for value in &u[1..n - 1] {
        sum += value;
    }
    let mean = sum / (n - 1) as f64;
    Ok(1.0 - mean)
}

fn consolidation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-055"];
    let k_scale = p.si_value("continuum.consolidation.permeability.scale")?;
    let e_scale = p.si_value("continuum.consolidation.compressibility.scale")?;
    let permeability = 1.0e-9 * k_scale;
    let e_oed = 2.0e6 * e_scale;
    let gamma_w = 9810.0;
    let h = 5.0;
    let layer = pd::TerzaghiLayer::new(permeability, Pressure::new(e_oed), gamma_w, Length::new(h))
        .map_err(lab_err)?;
    let cv = layer.coefficient_of_consolidation();
    let t_char = h * h / cv;
    let t_end = 1.5 * t_char;

    let mut points = Vec::with_capacity(91);
    for i in 0..=90 {
        let t = t_end * i as f64 / 90.0;
        let tv = layer.time_factor(Time::new(t)).map_err(lab_err)?;
        let u = pd::average_consolidation(tv).map_err(lab_err)?;
        points.push((t, u.value()));
    }
    let series = Series::new(
        "consolidation_curve",
        "time (s)",
        "average degree of consolidation (1)",
        points,
    );

    let tv_test = 0.5;
    let u_model = pd::average_consolidation(Dimensionless::new(tv_test))
        .map_err(lab_err)?
        .value();
    let u_cn = cn_consolidation(tv_test, 401, 2000)?;
    let small_model = pd::average_consolidation(Dimensionless::new(0.001))
        .map_err(lab_err)?
        .value();
    let small_asym = pd::average_consolidation_small_time(Dimensionless::new(0.001)).value();
    let u_50 = pd::average_consolidation(Dimensionless::new(0.197))
        .map_err(lab_err)?
        .value();

    let thickness = Length::new(h);
    let cc = 0.25;
    let e0 = 1.0;
    let s0 = Pressure::new(50.0e3);
    let ds = Pressure::new(50.0e3);
    let s_model = pd::final_settlement(thickness, cc, e0, s0, ds)
        .map_err(lab_err)?
        .value();
    let s_ref = cc * h / (1.0 + e0) * ((s0.value() + ds.value()) / s0.value()).log10();

    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::relative(
                "degree of consolidation at Tv = 0.5",
                TERM,
                (
                    Evidence::Convergence,
                    "Crank-Nicolson finite-difference solution of d u/dt = c_v d^2 u/dz^2 on 101 nodes",
                ),
                u_model,
                u_cn,
                1.0e-4,
            ),
            Check::relative(
                "small-time consolidation U(0.001)",
                TERM,
                (
                    Evidence::Analytic,
                    "semi-infinite diffusion short-time limit U -> 2 sqrt(T_v / pi)",
                ),
                small_model,
                small_asym,
                1.0e-3,
            ),
            Check::relative(
                "U at Tv = 0.197",
                TERM,
                (Evidence::Analytic, "card L1: T_v = 0.197 gives U = 0.50"),
                u_50,
                0.5,
                1.0e-2,
            ),
            Check::relative(
                "final settlement S (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "definition S = C_c H / (1 + e_0) log10((sigma0 + dsig)/sigma0) evaluated from the void-ratio change",
                ),
                s_model,
                s_ref,
                1.0e-10,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-065 drying shrinkage cracks
// ---------------------------------------------------------------------------

fn drying_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-065"];
    let shrink_scale = p.si_value("continuum.drying.shrinkage.scale")?;
    let tough_scale = p.si_value("continuum.drying.toughness.scale")?;
    let e = 5.0e6;
    let nu = 0.3;
    let eps_s = 0.0065 * shrink_scale;
    let gamma_c = 5.0 * tough_scale;
    let z_geo = 1.0;
    let h = 0.012;
    let stress = pd::constrained_film_stress(
        Pressure::new(e),
        Dimensionless::new(nu),
        Dimensionless::new(eps_s),
    )
    .map_err(lab_err)?;
    let hc = pd::critical_thickness(
        gamma_c,
        stress,
        Pressure::new(e),
        Dimensionless::new(nu),
        z_geo,
    )
    .map_err(lab_err)?
    .value();

    // Independent plane-stress stress from the full 3D stiffness tensor.
    let stiff = Stiffness::isotropic(Pressure::new(e), nu).map_err(lab_err)?;
    let eps_zz = -2.0 * nu / (1.0 - nu) * eps_s;
    let strain = Strain::new(eps_s, eps_s, eps_zz, 0.0, 0.0, 0.0);
    let sigma_ref = stiff.stress(&strain).xx.value();
    let e_prime = e / (1.0 - nu * nu);
    let g_of_h = |hh: f64| z_geo * sigma_ref * sigma_ref * hh / e_prime;
    let mut lo = 1.0e-6_f64;
    let mut hi = 1.0_f64;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if g_of_h(mid) < gamma_c {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let hc_root = 0.5 * (lo + hi);

    let eps_c = pd::critical_drying_strain(
        gamma_c,
        Pressure::new(e),
        Dimensionless::new(nu),
        Length::new(h),
        z_geo,
    )
    .map_err(lab_err)?
    .value();
    let net = pd::spring_network_cracks(
        16,
        12,
        Length::new(0.16),
        Length::new(0.12),
        Pressure::new(e),
        Length::new(h),
        Dimensionless::new(eps_s),
        Dimensionless::new(eps_c),
        0.02,
        0.07,
        0.85,
        42,
    )
    .map_err(lab_err)?;

    // Threshold test below and above the critical thickness.
    let run_threshold = |thickness: f64| -> Result<usize, LabError> {
        let ec = pd::critical_drying_strain(
            gamma_c,
            Pressure::new(e),
            Dimensionless::new(nu),
            Length::new(thickness),
            z_geo,
        )
        .map_err(lab_err)?
        .value();
        let r = pd::spring_network_cracks(
            8,
            6,
            Length::new(0.08),
            Length::new(0.06),
            Pressure::new(e),
            Length::new(thickness),
            Dimensionless::new(eps_s),
            Dimensionless::new(ec),
            0.02,
            0.07,
            0.85,
            43,
        )
        .map_err(lab_err)?;
        Ok(r.broken_count)
    };
    let below = run_threshold(0.4 * hc)?;
    let above = run_threshold(1.6 * hc)?;

    let mut ratio_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let eps_line = eps_s * i as f64 / 40.0;
        let s_line = e * eps_line / (1.0 - nu);
        let g = z_geo * s_line * s_line * h / e_prime;
        ratio_points.push((eps_line, g / gamma_c));
    }
    let series = Series::new(
        "energy_release_ratio",
        "drying strain (1)",
        "G / Gamma_c (1)",
        ratio_points,
    );

    // Camera image: brown mud with dark cracks.
    let width = 160usize;
    let height = 120usize;
    let mut crack = vec![false; width * height];
    for j in 0..=12 {
        for i in 0..16 {
            if net.broken_h[j * 16 + i] {
                let row = (j * 10).min(height - 1);
                for col in i * 10..(i + 1) * 10 {
                    crack[row * width + col] = true;
                }
            }
        }
    }
    for j in 0..12 {
        for i in 0..=16 {
            if net.broken_v[j * 17 + i] {
                let col = (i * 10).min(width - 1);
                for row in j * 10..(j + 1) * 10 {
                    crack[row * width + col] = true;
                }
            }
        }
    }
    let mud_xyz = xyz_of(|nm| 0.25 * (1.0 + 0.5 * (nm - 550.0) / 300.0));
    let white = white_y();
    let mut xyz = Vec::with_capacity(width * height);
    let mut expected_dark = 0usize;
    for row in 0..height {
        for col in 0..width {
            let is_crack = crack[row * width + col];
            if is_crack {
                expected_dark += 1;
            }
            let factor = if is_crack { 0.3 } else { 1.0 };
            xyz.push([
                mud_xyz[0] * factor / white,
                mud_xyz[1] * factor / white,
                mud_xyz[2] * factor / white,
            ]);
        }
    }
    let image = LabImage::from_xyz(
        "drying_cracks",
        "乾燥した泥の表面（褐色の反射スペクトル、ひびは反射率 0.3 倍で暗い）",
        width,
        height,
        &xyz,
        1.0,
    )?;
    let mut dark_pixels = 0usize;
    let mut dark_sum = 0.0;
    let mut bright_sum = 0.0;
    let mut bright_pixels = 0usize;
    let bright_level = image
        .pixels
        .iter()
        .map(|px| luminance(*px))
        .fold(0.0_f64, f64::max)
        .max(1e-12);
    let threshold = 0.5 * bright_level;
    for px in &image.pixels {
        let l = luminance(*px);
        if l < threshold {
            dark_pixels += 1;
            dark_sum += l;
        } else {
            bright_pixels += 1;
            bright_sum += l;
        }
    }
    let measured_fraction = dark_pixels as f64 / (width * height) as f64;
    let expected_fraction = expected_dark as f64 / (width * height) as f64;
    let contrast =
        (dark_sum / dark_pixels.max(1) as f64) / (bright_sum / bright_pixels.max(1) as f64);

    Ok(LabOutput {
        images: vec![image],
        series: vec![series],
        checks: vec![
            Check::relative(
                "constrained film stress sigma (Pa)",
                TERM,
                (
                    Evidence::Analytic,
                    "plane-stress equibiaxial strain solved through the 3D isotropic stiffness tensor",
                ),
                stress.value(),
                sigma_ref,
                1.0e-9,
            ),
            Check::relative(
                "critical thickness h_c (m)",
                TERM,
                (
                    Evidence::Convergence,
                    "bisection root of G(h) = Gamma_c with G evaluated from the independent stiffness stress",
                ),
                hc,
                hc_root,
                1.0e-6,
            ),
            Check::absolute(
                "broken bonds below h_c (count)",
                TERM,
                (
                    Evidence::Invariant,
                    "G = Z sigma^2 h / E' < Gamma_c below the critical thickness, so no bond fails",
                ),
                below as f64,
                0.0,
                0.0,
            ),
            Check::absolute(
                "cracks present above h_c (1 = yes)",
                TERM,
                (
                    Evidence::Invariant,
                    "G > Gamma_c above the critical thickness, so the spring network forms cracks",
                ),
                if above > 0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::relative(
                "dark crack pixel fraction",
                TERM,
                (
                    Evidence::Analytic,
                    "pixels classified from the rendered image match the crack mask drawn from the spring network",
                ),
                measured_fraction,
                expected_fraction,
                1.0e-12,
            ),
            Check::relative(
                "rendered crack/bright luminance ratio",
                TERM,
                (
                    Evidence::Analytic,
                    "camera linear reflectance ratio 0.3 between crack and mud spectra",
                ),
                contrast,
                0.3,
                1.0e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-066 hygroscopic deformation
// ---------------------------------------------------------------------------

/// Explicit finite-difference slab diffusion on a normalized grid [0, 1] with
/// r = 1 at both ends and r = 0 initially. Returns `(average, profile)`.
fn fd_moisture(
    diffusivity: f64,
    half_thickness: f64,
    t_end: f64,
    nodes: usize,
) -> Result<(f64, Vec<f64>), LabError> {
    let width = 2.0 * half_thickness;
    let dx = width / (nodes - 1) as f64;
    let dt_max = 0.4 * dx * dx / diffusivity;
    let steps = ((t_end / dt_max).ceil() as usize).max(1);
    let dt = t_end / steps as f64;
    let r = diffusivity * dt / (dx * dx);
    let mut c = vec![0.0_f64; nodes];
    c[0] = 1.0;
    c[nodes - 1] = 1.0;
    let mut next = c.clone();
    for _ in 0..steps {
        next[0] = 1.0;
        next[nodes - 1] = 1.0;
        for i in 1..nodes - 1 {
            next[i] = c[i] + r * (c[i - 1] - 2.0 * c[i] + c[i + 1]);
        }
        c.copy_from_slice(&next);
    }
    let mean = c.iter().sum::<f64>() / nodes as f64;
    Ok((mean, c))
}

fn hygroscopic_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-066"];
    let beta_scale = p.si_value("continuum.hygroscopic.expansion.scale")?;
    let d_scale = p.si_value("continuum.hygroscopic.diffusivity.scale")?;
    let l = 3.0e-3;
    let diffusivity = 2.0e-10 * d_scale;
    let beta = 0.3 * beta_scale;
    let delta_c = 0.1;
    let slab = pd::MoistureSlab::new(Length::new(l), diffusivity).map_err(lab_err)?;
    let t_end = 2.0 * l * l / diffusivity;

    let mut ratio_points = Vec::with_capacity(81);
    let mut strain_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let t = t_end * i as f64 / 80.0;
        let ratio = slab
            .average_moisture_ratio(Time::new(t))
            .map_err(lab_err)?
            .value();
        ratio_points.push((t, ratio));
        let strain = pd::hygroscopic_strain(beta, Dimensionless::new(delta_c * ratio))
            .map_err(lab_err)?
            .value();
        strain_points.push((t, strain));
    }
    let ratio_series = Series::new(
        "moisture_ratio",
        "time (s)",
        "M_t / M_inf (1)",
        ratio_points,
    );
    let strain_series = Series::new(
        "hygroscopic_strain",
        "time (s)",
        "mean swelling strain (1)",
        strain_points,
    );

    let model_ratio = slab
        .average_moisture_ratio(Time::new(t_end))
        .map_err(lab_err)?
        .value();
    let (fd_ratio, fd_profile) = fd_moisture(diffusivity, l, t_end, 121)?;
    let model_profile = slab
        .moisture_profile(Time::new(t_end), 121)
        .map_err(lab_err)?;
    let max_profile_err = model_profile
        .iter()
        .zip(&fd_profile)
        .map(|((_, a), b)| (a - b).abs())
        .fold(0.0_f64, f64::max);

    let full_strain = pd::hygroscopic_strain(beta, Dimensionless::new(delta_c))
        .map_err(lab_err)?
        .value();

    Ok(LabOutput {
        series: vec![ratio_series, strain_series],
        checks: vec![
            Check::relative(
                "slab moisture ratio at t_end",
                TERM,
                (
                    Evidence::Convergence,
                    "explicit finite-difference solution of d r/dt = D d^2 r/dx^2 on 121 nodes",
                ),
                model_ratio,
                fd_ratio,
                3.0e-3,
            ),
            Check::absolute(
                "largest moisture profile difference",
                TERM,
                (
                    Evidence::Convergence,
                    "Fourier-series profile compared with the explicit finite-difference profile",
                ),
                max_profile_err,
                0.0,
                3.0e-3,
            ),
            Check::relative(
                "full moisture-change strain beta * delta_c",
                TERM,
                (
                    Evidence::Analytic,
                    "linear swelling strain definition eps = beta (c - c0)",
                ),
                full_strain,
                beta * delta_c,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-067 hydration hardening
// ---------------------------------------------------------------------------

/// Independent RK4 integration of the Avrami ODE
/// `d alpha/dt = (n / tau) (1 - alpha) (-ln(1 - alpha))^(1 - 1/n)`.
fn avrami_rk4(t_end: f64, tau: f64, n: f64) -> Result<f64, LabError> {
    let steps = 15_000usize;
    let dt = t_end / steps as f64;
    let t_seed = dt;
    let mut a = (t_seed / tau).powf(n);
    let f = |alpha: f64| -> f64 {
        let one_minus = (1.0 - alpha).max(1e-300);
        (n / tau) * one_minus * (-one_minus.ln()).powf(1.0 - 1.0 / n)
    };
    for _ in 1..steps {
        let k1 = f(a);
        let k2 = f(a + 0.5 * dt * k1);
        let k3 = f(a + 0.5 * dt * k2);
        let k4 = f(a + dt * k3);
        a += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    Ok(a.clamp(0.0, 1.0))
}

fn hydration_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-067"];
    let tau_scale = p.si_value("continuum.hydration.time_constant.scale")?;
    let heat_scale = p.si_value("continuum.hydration.heat.scale")?;
    let n_a = p.si_value("const.N_A")?;
    let k_b = p.si_value("const.k_B")?;
    let r_gas = n_a * k_b;
    let tau0 = 28_800.0 * tau_scale;
    let kin = pd::HydrationKinetics::new(Time::new(tau0), 2.0, 40_000.0, Temperature::new(293.15))
        .map_err(lab_err)?;
    let t_case = Temperature::new(303.15);
    let tau = kin.time_constant(t_case, r_gas).map_err(lab_err)?;
    let t_end = 1.5 * tau.value();
    let reference_tau = kin
        .time_constant(Temperature::new(293.15), r_gas)
        .map_err(lab_err)?;

    let h_inf = 4.5e5 * heat_scale;
    let w_c = 0.12;
    let c_p = 1000.0;

    let mut alpha_points = Vec::with_capacity(81);
    let mut temp_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let t = t_end * i as f64 / 80.0;
        let alpha = kin
            .degree_of_hydration(Time::new(t), tau)
            .map_err(lab_err)?;
        alpha_points.push((t, alpha.value()));
        let dt_k = pd::adiabatic_temperature_rise(alpha, h_inf, w_c, c_p)
            .map_err(lab_err)?
            .value();
        temp_points.push((t, dt_k));
    }
    let alpha_series = Series::new(
        "hydration_degree",
        "time (s)",
        "degree of hydration alpha (1)",
        alpha_points,
    );
    let temp_series = Series::new(
        "adiabatic_temperature_rise",
        "time (s)",
        "temperature rise (K)",
        temp_points,
    );

    let alpha_model = kin
        .degree_of_hydration(Time::new(t_end), tau)
        .map_err(lab_err)?
        .value();
    let alpha_rk = avrami_rk4(t_end, tau.value(), 2.0)?;

    let tau_lo = kin
        .time_constant(Temperature::new(293.15), r_gas)
        .map_err(lab_err)?
        .value();
    let tau_hi = kin
        .time_constant(Temperature::new(313.15), r_gas)
        .map_err(lab_err)?
        .value();
    let e_a_recovered = r_gas * (tau_lo / tau_hi).ln() / (1.0 / 293.15 - 1.0 / 313.15);

    // Total heat integral: Simpson integral of H_inf * w_c * d alpha/dt from the
    // finite-difference derivative of alpha over 0..t_end.
    let nseg = 400usize;
    let hstep = t_end / nseg as f64;
    let a_at = |t: f64| -> f64 {
        kin.degree_of_hydration(Time::new(t), tau)
            .map_or(0.0, |d| d.value())
    };
    let mut heat_integral = 0.0;
    for i in 0..=nseg {
        let t = i as f64 * hstep;
        let dadt = if i == 0 {
            (a_at(hstep) - a_at(0.0)) / hstep
        } else if i == nseg {
            (a_at(t_end) - a_at(t_end - hstep)) / hstep
        } else {
            (a_at(t + hstep) - a_at(t - hstep)) / (2.0 * hstep)
        };
        let weight = if i == 0 || i == nseg {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        heat_integral += weight * dadt;
    }
    heat_integral *= hstep / 3.0 * h_inf * w_c;
    let heat_expected = h_inf * w_c * alpha_model;

    // Camera time strip: wet dark surface -> dry light grey as alpha rises.
    let width = 160usize;
    let height = 120usize;
    let white = white_y();
    let wet_r = 0.22_f64;
    let dry_r = 0.65_f64;
    let mut xyz = Vec::with_capacity(width * height);
    for _row in 0..height {
        for col in 0..width {
            let t = 1.2 * tau.value() * col as f64 / (width - 1) as f64;
            let alpha = kin
                .degree_of_hydration(Time::new(t), tau)
                .map_err(lab_err)?
                .value();
            let refl = wet_r + (dry_r - wet_r) * alpha;
            let x = xyz_of(|_| refl);
            xyz.push([x[0] / white, x[1] / white, x[2] / white]);
        }
    }
    let image = LabImage::from_xyz(
        "hydration_surface",
        "セメント表面の色（左：打設直後の湿った暗い表面、右：水和が進んだ淡い灰色）",
        width,
        height,
        &xyz,
        1.0,
    )?;
    let first_luma = luminance(image.pixels[(height / 2) * width]);
    let last_luma = luminance(image.pixels[(height / 2) * width + width - 1]);
    let alpha_end = kin
        .degree_of_hydration(Time::new(1.2 * tau.value()), tau)
        .map_err(lab_err)?
        .value();
    let refl_end = wet_r + (dry_r - wet_r) * alpha_end;
    let pixel_ratio = last_luma / first_luma;

    Ok(LabOutput {
        images: vec![image],
        series: vec![alpha_series, temp_series],
        checks: vec![
            Check::relative(
                "hydration degree at t_end",
                TERM,
                (
                    Evidence::Convergence,
                    "RK4 integration of the Avrami ODE d alpha/dt = (n/tau)(1-alpha)(-ln(1-alpha))^(1-1/n)",
                ),
                alpha_model,
                alpha_rk,
                1.0e-4,
            ),
            Check::relative(
                "recovered activation energy E_a (J mol^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "Arrhenius linearisation E_a = R ln(tau1/tau2) / (1/T1 - 1/T2)",
                ),
                e_a_recovered,
                40_000.0,
                1.0e-9,
            ),
            Check::relative(
                "integrated heat / (H_inf w_c alpha)",
                TERM,
                (
                    Evidence::Invariant,
                    "Simpson integral of H_inf w_c d alpha/dt balances the heat released up to alpha",
                ),
                heat_integral,
                heat_expected,
                1.0e-3,
            ),
            Check::relative(
                "image brightness ratio dry-end / wet-start",
                TERM,
                (
                    Evidence::Analytic,
                    "linear camera response ratio of the reflectance r(alpha_end)/r(0)",
                ),
                pixel_ratio,
                refl_end / wet_r,
                1.0e-3,
            ),
            Check::relative(
                "reference time constant at T0 (s)",
                TERM,
                (Evidence::Analytic, "tau(T0) = tau_0 by definition"),
                reference_tau.value(),
                tau0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-068 gel swelling
// ---------------------------------------------------------------------------

/// Independent Newton iteration on the Flory–Rehner equation.
fn flory_newton(p: &pd::GelParameters) -> Result<f64, LabError> {
    let elastic = p.solvent_molar_volume * p.crosslink_density;
    let f = |phi: f64| -> f64 {
        (1.0 - phi).ln() + phi + p.chi * phi * phi + elastic * (phi.cbrt() - 0.5 * phi)
    };
    let df = |phi: f64| -> f64 {
        -1.0 / (1.0 - phi) + 1.0 + 2.0 * p.chi * phi + elastic * (phi.cbrt() / (3.0 * phi) - 0.5)
    };
    let mut phi = 0.5_f64;
    for _ in 0..80 {
        let step = f(phi) / df(phi);
        phi = (phi - step).clamp(1e-12, 1.0 - 1e-12);
        if step.abs() < 1e-14 {
            break;
        }
    }
    Ok(phi)
}

/// Analytic average theta over a slab of width W with fixed surfaces:
/// `mean(theta) = Σ 8 / ((2n+1)^2 pi^2) exp(-D (2n+1)^2 pi^2 t / W^2)`.
fn slab_theta_average(diffusivity: f64, width: f64, t: f64) -> f64 {
    let mut sum = 0.0;
    for n in 0..5000u32 {
        let k = 2.0 * f64::from(n) + 1.0;
        let term =
            8.0 / (k * k * PI * PI) * (-diffusivity * k * k * PI * PI * t / (width * width)).exp();
        sum += term;
        if term < 1e-18 {
            break;
        }
    }
    sum
}

fn gel_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-068"];
    let cross_scale = p.si_value("continuum.gel.crosslink.scale")?;
    let friction_scale = p.si_value("continuum.gel.friction.scale")?;
    let gel = pd::GelParameters::new(
        0.5,
        1.8e-5,
        1.0e4 * cross_scale,
        Pressure::new(1.0e5),
        1.0e13 * friction_scale,
    )
    .map_err(lab_err)?;
    let phi_eq = pd::flory_rehner_equilibrium(&gel).map_err(lab_err)?;
    let phi_newton = flory_newton(&gel)?;
    let residual = pd::flory_rehner_residual(phi_eq, &gel).map_err(lab_err)?;

    let width = 1.0e-3;
    let phi_initial = Dimensionless::new(0.9);
    let dc = gel.cooperative_diffusivity();
    let t_end = 10.0;
    let profile = pd::swell_slab(
        &gel,
        Length::new(width),
        phi_initial,
        phi_eq,
        Time::new(t_end),
        81,
        400,
    )
    .map_err(lab_err)?;

    let theta_avg = slab_theta_average(dc, width, t_end);
    let phi_expected = phi_eq.value() + (phi_initial.value() - phi_eq.value()) * theta_avg;
    let mut phi_points = Vec::with_capacity(profile.positions.len());
    for (x, phi) in profile.positions.iter().zip(&profile.phi) {
        phi_points.push((*x, *phi));
    }
    let profile_series = Series::new(
        "polymer_fraction_profile",
        "position across slab (m)",
        "polymer volume fraction phi (1)",
        phi_points,
    );

    let mut ratio_points = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = t_end * i as f64 / 60.0;
        let theta = slab_theta_average(dc, width, t);
        let phi_avg = phi_eq.value() + (phi_initial.value() - phi_eq.value()) * theta;
        ratio_points.push((t, 1.0 / phi_avg));
    }
    let ratio_series = Series::new(
        "swelling_ratio",
        "time (s)",
        "mean volume ratio V/V_dry (1)",
        ratio_points,
    );

    // Camera image of the gel slab in water.
    let img_w = 160usize;
    let img_h = 120usize;
    let white = white_y();
    let water_xyz = xyz_of(|nm| 0.06 + 0.35 * (-((nm - 460.0) / 80.0).powi(2)).exp());
    let gel_xyz = xyz_of(|nm| 0.45 * (1.0 + 0.7 * (nm - 550.0) / 300.0));
    let linear_stretch = (phi_initial.value() / profile.mean_phi).cbrt();
    let gel_width_px = 50.0 * linear_stretch;
    let gel_height_px = 70.0 * linear_stretch;
    let mut xyz = Vec::with_capacity(img_w * img_h);
    let cx = img_w as f64 * 0.5;
    let cy = img_h as f64 * 0.5;
    for row in 0..img_h {
        for col in 0..img_w {
            let inside = (col as f64 + 0.5 - cx).abs() < 0.5 * gel_width_px
                && (row as f64 + 0.5 - cy).abs() < 0.5 * gel_height_px;
            let s = if inside { &gel_xyz } else { &water_xyz };
            xyz.push([s[0] / white, s[1] / white, s[2] / white]);
        }
    }
    let image = LabImage::from_xyz(
        "gel_swelling",
        "水に浸したゲルの断面（水 = 青、ゲル = 暖色、幅は平均膨潤から）",
        img_w,
        img_h,
        &xyz,
        1.0,
    )?;
    let center_row = img_h / 2;
    let mut gel_pixels = 0usize;
    for col in 0..img_w {
        let px = image.pixels[center_row * img_w + col];
        if px[0] > px[2] {
            gel_pixels += 1;
        }
    }
    let expected_width_px = 50.0 * (phi_initial.value() / phi_expected).cbrt();

    Ok(LabOutput {
        images: vec![image],
        series: vec![profile_series, ratio_series],
        checks: vec![
            Check::relative(
                "equilibrium polymer fraction phi (Newton)",
                TERM,
                (
                    Evidence::Convergence,
                    "independent Newton iteration of the Flory-Rehner residual from phi = 0.5",
                ),
                phi_eq.value(),
                phi_newton,
                1.0e-9,
            ),
            Check::absolute(
                "Flory-Rehner residual at equilibrium",
                TERM,
                (Evidence::Invariant, "equilibrium satisfies F(phi) = 0"),
                residual.abs(),
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "mean polymer fraction after swell_slab",
                TERM,
                (
                    Evidence::Analytic,
                    "Fourier-series solution of d phi/dt = D_c d^2 phi/dx^2 with fixed boundary phi_eq",
                ),
                profile.mean_phi,
                phi_expected,
                3.0e-3,
            ),
            Check::absolute(
                "gel width from image pixels (px)",
                TERM,
                (
                    Evidence::Analytic,
                    "analytic slab profile gives the mean volume ratio and linear stretch (V/V0)^(1/3)",
                ),
                gel_pixels as f64,
                expected_width_px,
                1.5,
            ),
            Check::relative(
                "cooperative diffusion time L^2 / D_c (s)",
                TERM,
                (Evidence::Analytic, "D_c = K / f and t = L^2 / D_c"),
                gel.swelling_time(Length::new(width))
                    .map_err(lab_err)?
                    .value(),
                width * width / (gel.bulk_modulus.value() / gel.friction_coefficient),
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// All labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "continuum.sintering_powder",
            title: "ガラス粉末の粘性焼結（Frenkel のネック成長）",
            terms: &["PH-04-054"],
            params: SINTERING_PARAMS,
            run: sintering_lab,
        },
        Lab {
            id: "continuum.consolidation_layer",
            title: "粘土層の一次元圧密（Terzaghi）",
            terms: &["PH-04-055"],
            params: CONSOLIDATION_PARAMS,
            run: consolidation_lab,
        },
        Lab {
            id: "continuum.drying_cracks",
            title: "泥層の乾燥収縮ひび割れ（ばね網目）",
            terms: &["PH-04-065"],
            params: DRYING_PARAMS,
            run: drying_lab,
        },
        Lab {
            id: "continuum.hygroscopic_board",
            title: "木材の吸湿膨張（一次元水分拡散）",
            terms: &["PH-04-066"],
            params: HYGRO_PARAMS,
            run: hygroscopic_lab,
        },
        Lab {
            id: "continuum.hydration_hardening",
            title: "セメントの水和硬化と発熱",
            terms: &["PH-04-067"],
            params: HYDRATION_PARAMS,
            run: hydration_lab,
        },
        Lab {
            id: "continuum.gel_swelling",
            title: "高分子ゲルの膨潤（Flory–Rehner と協同拡散）",
            terms: &["PH-04-068"],
            params: GEL_PARAMS,
            run: gel_lab,
        },
    ]
}
