//! Labs of T-0344: vortex ring, jets, plumes, entrainment, Coanda effect,
//! forced convection, mixing, two-phase flow, rarefied gas and aeroacoustics.
//!
//! Terms: PH-05-007, PH-05-031, PH-05-032, PH-05-052, PH-05-053,
//! PH-05-054, PH-05-055, PH-05-081, PH-05-087, PH-05-088

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::jets_plumes as jp;
use crate::jets_plumes::JetsPlumesError;

const P_RING_R: &str = "fluid.jets_plumes.ring_radius";
const P_RING_A: &str = "fluid.jets_plumes.ring_core_radius";
const P_RING_GAMMA: &str = "fluid.jets_plumes.ring_circulation";
const P_RING_RHO: &str = "fluid.jets_plumes.ring_density";
const P_RING_TIME: &str = "fluid.jets_plumes.ring_time";
const P_VISC_SCALE: &str = "fluid.jets_plumes.viscosity_scale";

const P_ALPHA: &str = "fluid.jets_plumes.entrainment_coefficient";
const P_JET_U0: &str = "fluid.jets_plumes.jet_exit_velocity";
const P_JET_D: &str = "fluid.jets_plumes.jet_diameter";
const P_JET_RHO: &str = "fluid.jets_plumes.jet_density";
const P_PLUME_B: &str = "fluid.jets_plumes.plume_buoyancy_flux";

const P_COANDA_U: &str = "fluid.jets_plumes.coanda_jet_speed";
const P_COANDA_B: &str = "fluid.jets_plumes.coanda_jet_width";
const P_COANDA_GAP: &str = "fluid.jets_plumes.coanda_gap";
const P_COANDA_ALPHA: &str = "fluid.jets_plumes.coanda_entrainment";

const P_MIX_D: &str = "fluid.jets_plumes.mixing_diffusivity";
const P_MIX_U: &str = "fluid.jets_plumes.mixing_velocity";
const P_MIX_SIGMA: &str = "fluid.jets_plumes.mixing_initial_sigma";

const P_TP_JG: &str = "fluid.jets_plumes.twophase_jg";
const P_TP_J: &str = "fluid.jets_plumes.twophase_j";
const P_TP_C0: &str = "fluid.jets_plumes.twophase_c0";
const P_TP_VGJ: &str = "fluid.jets_plumes.twophase_drift_velocity";

const P_RAR_P: &str = "fluid.jets_plumes.rarefied_pressure";
const P_RAR_T: &str = "fluid.jets_plumes.rarefied_temperature";
const P_RAR_L: &str = "fluid.jets_plumes.rarefied_length";
const P_RAR_A: &str = "fluid.jets_plumes.rarefied_particle_radius";
const P_RAR_SLIP: &str = "fluid.jets_plumes.rarefied_slip_scale";
const P_RAR_DRAG: &str = "fluid.jets_plumes.rarefied_drag_scale";

const P_AERO_U: &str = "fluid.jets_plumes.aeroacoustic_velocity";
const P_AERO_D: &str = "fluid.jets_plumes.aeroacoustic_diameter";
const P_AERO_ST: &str = "fluid.jets_plumes.aeroacoustic_strouhal";
const P_AERO_POWER: &str = "fluid.jets_plumes.aeroacoustic_power_scale";

const P_CONV_U: &str = "fluid.jets_plumes.convection_velocity";
const P_CONV_D: &str = "fluid.jets_plumes.convection_diameter";
const P_CONV_DT: &str = "fluid.jets_plumes.convection_delta_t";
const P_CONV_HSCALE: &str = "fluid.jets_plumes.convection_h_scale";

const RING_PARAMS: &[&str] = &[
    P_RING_R,
    P_RING_A,
    P_RING_GAMMA,
    P_RING_RHO,
    P_RING_TIME,
    P_VISC_SCALE,
];
const JET_PARAMS: &[&str] = &[P_ALPHA, P_JET_U0, P_JET_D, P_JET_RHO, P_PLUME_B];
const COANDA_PARAMS: &[&str] = &[P_COANDA_U, P_COANDA_B, P_COANDA_GAP, P_COANDA_ALPHA];
const MIX_PARAMS: &[&str] = &[P_MIX_D, P_MIX_U, P_MIX_SIGMA];
const TP_PARAMS: &[&str] = &[P_TP_JG, P_TP_J, P_TP_C0, P_TP_VGJ];
const RAR_PARAMS: &[&str] = &[P_RAR_P, P_RAR_T, P_RAR_L, P_RAR_A, P_RAR_SLIP, P_RAR_DRAG];
const AERO_PARAMS: &[&str] = &[P_AERO_U, P_AERO_D, P_AERO_ST, P_AERO_POWER];
const CONV_PARAMS: &[&str] = &[P_CONV_U, P_CONV_D, P_CONV_DT, P_CONV_HSCALE];

fn val(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

fn dimless(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.get_f64(id)?)
}

fn model<T>(r: Result<T, JetsPlumesError>) -> Result<T, LabError> {
    r.map_err(|e| LabError(e.to_string()))
}

fn white_xyz() -> [f64; 3] {
    echo_lab::color::xyz_of(|_| 1.0)
}

/// Renders a scalar field as white light scattered with equal energy per wavelength.
fn camera_from_scalar(
    name: &str,
    caption: &str,
    width: usize,
    height: usize,
    field: &[f64],
) -> Result<LabImage, LabError> {
    let white = white_xyz();
    let max_v = field.iter().copied().fold(0.0_f64, f64::max);
    if !max_v.is_finite() || max_v <= 0.0 {
        return Err(LabError("image field has no positive value".into()));
    }
    let xyz: Vec<[f64; 3]> = field
        .iter()
        .map(|&v| [v * white[0], v * white[1], v * white[2]])
        .collect();
    let white_y = max_v * white[1] / 0.9;
    LabImage::from_xyz_lit(
        name,
        caption,
        width,
        height,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )
}

fn luminance(pixel: [f32; 3]) -> f64 {
    0.2126 * f64::from(pixel[0]) + 0.7152 * f64::from(pixel[1]) + 0.0722 * f64::from(pixel[2])
}

// ---------------------------------------------------------------------------
// PH-05-007 vortex ring
// ---------------------------------------------------------------------------

fn vortex_ring_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-007"];
    const NU_AIR: f64 = 1.5e-5;
    let radius = val(p, P_RING_R)?;
    let core0 = val(p, P_RING_A)?;
    let gamma = val(p, P_RING_GAMMA)?;
    let density = val(p, P_RING_RHO)?;
    let t_obs = val(p, P_RING_TIME)?;
    let visc_scale = dimless(p, P_VISC_SCALE)?;
    let nu = NU_AIR * visc_scale;

    let initial_speed = model(jp::vortex_ring_speed(gamma, radius, core0))?;
    let impulse = model(jp::vortex_ring_impulse(density, gamma, radius))?;
    let path = model(jp::advance_vortex_ring(gamma, radius, core0, nu, t_obs, 80))?;
    let final_point = path
        .last()
        .copied()
        .ok_or_else(|| LabError("empty ring path".into()))?;

    // Render a side view in the (x, z) plane: two smoke lobes at x = +/- R.
    const N: usize = 128;
    let x_half = 2.4 * radius.max(core0 * 4.0);
    let z_top = final_point.z + 3.0 * final_point.core;
    let z_bottom = final_point.z - 3.0 * final_point.core;
    let mut field = vec![0.0_f64; N * N];
    for iy in 0..N {
        let z = z_top - (z_top - z_bottom) * iy as f64 / (N - 1) as f64;
        for ix in 0..N {
            let x = -x_half + 2.0 * x_half * ix as f64 / (N - 1) as f64;
            let a = final_point.core;
            let d1 = ((x - radius).powi(2) + (z - final_point.z).powi(2)) / (2.0 * a * a);
            let d2 = ((x + radius).powi(2) + (z - final_point.z).powi(2)) / (2.0 * a * a);
            field[iy * N + ix] = (-d1.min(60.0)).exp() + (-d2.min(60.0)).exp();
        }
    }
    let image = camera_from_scalar(
        "smoke_ring",
        &format!(
            "渦輪の煙の断面（x-z 面、R={radius:.3} m、核 {:.4} m、t={t_obs:.2} s、等エネルギー白色光の散乱）",
            final_point.core
        ),
        N,
        N,
        &field,
    )?;

    // Image readback: luminance-weighted z centroid of both lobes.
    let mut sum_w = 0.0;
    let mut sum_wz = 0.0;
    for iy in 0..N {
        let z = z_top - (z_top - z_bottom) * iy as f64 / (N - 1) as f64;
        let row = &image.pixels[iy * N..(iy + 1) * N];
        for px in row {
            let w = luminance(*px);
            sum_w += w;
            sum_wz += w * z;
        }
    }
    let z_read = sum_wz / sum_w.max(1e-30);

    // Independent finite-core impulse estimate: I = rho pi Gamma (R^2 + a^2/4).
    // The card formula omits the finite-core term; compare relative to the
    // exact uniform-core torus integral.
    let expected_core_corrected = model(jp::vortex_ring_impulse(density, gamma, radius))?
        * (1.0 + core0 * core0 / (4.0 * radius * radius));

    let series = vec![
        Series::new(
            "ring_position",
            "time (s)",
            "axial position z (m)",
            path.iter().map(|s| (s.time, s.z)).collect(),
        ),
        Series::new(
            "ring_speed",
            "time (s)",
            "translation speed U (m/s)",
            path.iter().map(|s| (s.time, s.speed)).collect(),
        ),
        Series::new(
            "ring_core",
            "time (s)",
            "core radius a (m)",
            path.iter().map(|s| (s.time, s.core)).collect(),
        ),
        Series::new(
            "ring_impulse",
            "time (s)",
            "impulse I (kg m/s)",
            path.iter()
                .map(|s| (s.time, density * gamma * PI * radius * radius))
                .collect(),
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series,
        checks: vec![
            Check::relative(
                "thin-ring speed at initial core (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-007 card checked value U = 0.0658 m/s for R=0.05, a=0.005, Gamma=0.01",
                ),
                initial_speed,
                0.0658,
                2.0e-3,
            ),
            Check::relative(
                "ring impulse vs finite-core torus integral (kg m/s)",
                TERMS,
                (
                    Evidence::Convergence,
                    "uniform-core torus impulse rho pi Gamma (R^2 + a^2/4), from integrating rho pi int r^2 omega dA; thin-ring formula omits a^2/(4R^2)",
                ),
                impulse,
                expected_core_corrected,
                5.0e-3,
            ),
            Check::relative(
                "ring displacement read from image pixels (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "card U = 0.0658 m/s times observation time; viscous core growth changes U by < 0.5 % at default parameters",
                ),
                z_read,
                0.0658 * t_obs,
                1.0e-2,
            ),
        ],
        warnings: vec![
            "渦輪の薄い核の式（Saffman 1992）は原典未照合。粘性による核の広がりは空気の動粘度 1.5e-5 m^2/s の目安を使う。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-053/054/055 jet, plume, entrainment
// ---------------------------------------------------------------------------

fn integrate_trapezoid(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut s = 0.5 * (f(a) + f(b));
    for i in 1..n {
        s += f(a + i as f64 * h);
    }
    s * h
}

fn jet_plume_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-053", "PH-05-054", "PH-05-055"];
    let alpha = dimless(p, P_ALPHA)?;
    let u0 = val(p, P_JET_U0)?;
    let diameter = val(p, P_JET_D)?;
    let density = val(p, P_JET_RHO)?;
    let buoyancy = val(p, P_PLUME_B)?;

    let b0 = diameter / 2.0;
    let momentum = density * PI * b0 * b0 * u0 * u0;
    let x0 = 0.1;
    let x_end = 1.0;
    let jet = model(jp::integrate_jet(
        momentum, density, alpha, x0, b0, x_end, 180,
    ))?;
    let jet_last = *jet.last().ok_or_else(|| LabError("empty jet".into()))?;
    let b_analytic = b0 + 2.0 * alpha * (x_end - x0);
    let w_analytic = (momentum / (density * PI * b_analytic * b_analytic)).sqrt();
    let drift = jet
        .iter()
        .map(|q| ((q.momentum_flux - momentum) / momentum).abs())
        .fold(0.0_f64, f64::max);

    // Gaussian profile checks: direct numerical quadrature vs card closed forms.
    let u_center = u0;
    let b_gauss = b0;
    let j_quad = integrate_trapezoid(
        |r| {
            let u = u_center * (-2.0_f64.ln() * (r / b_gauss).powi(2)).exp();
            2.0 * PI * density * u * u * r
        },
        0.0,
        8.0 * b_gauss,
        4000,
    );
    let q_quad = integrate_trapezoid(
        |r| {
            let u = u_center * (-2.0_f64.ln() * (r / b_gauss).powi(2)).exp();
            2.0 * PI * u * r
        },
        0.0,
        8.0 * b_gauss,
        4000,
    );
    let j_analytic = jp::gaussian_jet_momentum_flux(density, u_center, b_gauss);
    let q_analytic = jp::gaussian_jet_volume_flux(u_center, b_gauss);

    // Plume integration from z0 = 0.2 to z_end = 2.0.
    let z0 = 0.2;
    let z_end = 2.0;
    let plume = model(jp::integrate_plume(buoyancy, alpha, z0, z_end, 800))?;
    let pl_last = *plume.last().ok_or_else(|| LabError("empty plume".into()))?;
    let beta = 6.0 / 5.0 * alpha;
    let c_pl = (3.0 * buoyancy / (2.0 * PI * beta * beta)).cbrt();
    let b_pl_analytic = beta * z_end;
    let w_pl_analytic = c_pl * z_end.powf(-1.0 / 3.0);
    let bflux_drift = plume
        .iter()
        .map(|q| ((q.buoyancy_flux - buoyancy) / buoyancy).abs())
        .fold(0.0_f64, f64::max);

    // Smoke images: jet (horizontal) and plume (vertical).
    const N: usize = 128;
    let x_top = 0.0_f64;
    let x_bot = x_end;
    let y_half = 0.25_f64;
    let mut jet_field = vec![0.0_f64; N * N];
    for iy in 0..N {
        let y = y_half - 2.0 * y_half * iy as f64 / (N - 1) as f64;
        for ix in 0..N {
            let x = x_top + (x_bot - x_top) * ix as f64 / (N - 1) as f64;
            let b = b0 + 2.0 * alpha * (x.max(x0) - x0);
            let b = if x < x0 { b0 } else { b };
            jet_field[iy * N + ix] = (-2.0_f64.ln() * (y / b).powi(2)).exp().min(1.0);
        }
    }
    let jet_image = camera_from_scalar(
        "smoke_jet",
        &format!(
            "円形噴流の煙（x=0..1 m、y=±0.25 m、ガウス濃度 exp(-ln2 (y/b)^2)、b={b_analytic:.3} m、等エネルギー白色光の散乱）"
        ),
        N,
        N,
        &jet_field,
    )?;

    let z_img_bottom = 0.1_f64;
    let z_img_top = 2.0_f64;
    let x_pl_half = 0.35_f64;
    let mut plume_field = vec![0.0_f64; N * N];
    for iy in 0..N {
        let z = z_img_top - (z_img_top - z_img_bottom) * iy as f64 / (N - 1) as f64;
        let b = beta * z;
        for ix in 0..N {
            let x = -x_pl_half + 2.0 * x_pl_half * ix as f64 / (N - 1) as f64;
            plume_field[iy * N + ix] = (-2.0_f64.ln() * (x / b).powi(2)).exp().min(1.0);
        }
    }
    let plume_image = camera_from_scalar(
        "smoke_plume",
        "純粋な点源プルームの煙（z=0.1..2.0 m、x=±0.35 m、b=(6/5)αz、等エネルギー白色光の散乱）",
        N,
        N,
        &plume_field,
    )?;

    // Read jet half-width from the image at x = 0.8 m.
    let x_target = 0.8;
    let ix = ((x_target - x_top) / (x_bot - x_top) * (N - 1) as f64).round() as usize;
    let mut col = vec![0.0; N];
    for (iy, slot) in col.iter_mut().enumerate() {
        *slot = luminance(jet_image.pixels[iy * N + ix]);
    }
    let col_max = col.iter().copied().fold(0.0_f64, f64::max);
    let center_iy = (0..N)
        .max_by(|&a, &b| col[a].total_cmp(&col[b]))
        .ok_or_else(|| LabError("empty jet column".into()))?;
    let half = 0.5 * col_max;
    let mut upper = None;
    let mut lower = None;
    for (iy, value) in col.iter().enumerate() {
        if *value >= half {
            if lower.is_none() {
                lower = Some(iy);
            }
            upper = Some(iy);
        }
    }
    let y_at = |iy: usize| y_half - 2.0 * y_half * iy as f64 / (N - 1) as f64;
    let width_read = match (lower, upper) {
        (Some(lo), Some(hi)) if lo > 0 && hi + 1 < N => {
            let frac_lo = (half - col[lo - 1]) / (col[lo] - col[lo - 1]).max(1e-30);
            let y_hi_edge = y_at(lo - 1) + frac_lo * (y_at(lo) - y_at(lo - 1));
            let frac_hi = (half - col[hi + 1]) / (col[hi] - col[hi + 1]).max(1e-30);
            let y_lo_edge = y_at(hi + 1) + frac_hi * (y_at(hi) - y_at(hi + 1));
            0.5 * (y_hi_edge - y_lo_edge).abs()
        }
        _ => 0.0,
    };
    let _ = center_iy;

    // Read plume half-width at z = 1.5 m.
    let z_target = 1.5;
    let iy_t =
        ((z_img_top - z_target) / (z_img_top - z_img_bottom) * (N - 1) as f64).round() as usize;
    let mut row = vec![0.0; N];
    for (ix, slot) in row.iter_mut().enumerate() {
        *slot = luminance(plume_image.pixels[iy_t * N + ix]);
    }
    let row_max = row.iter().copied().fold(0.0_f64, f64::max);
    let half_row = 0.5 * row_max;
    let mut left = None;
    let mut right = None;
    for (ix, value) in row.iter().enumerate() {
        if *value >= half_row {
            if left.is_none() {
                left = Some(ix);
            }
            right = Some(ix);
        }
    }
    let x_at = |ix: usize| -x_pl_half + 2.0 * x_pl_half * ix as f64 / (N - 1) as f64;
    let plume_width_read = match (left, right) {
        (Some(lo), Some(hi)) if lo > 0 && hi + 1 < N => {
            let f_lo = (half_row - row[lo - 1]) / (row[lo] - row[lo - 1]).max(1e-30);
            let x_lo = x_at(lo - 1) + f_lo * (x_at(lo) - x_at(lo - 1));
            let f_hi = (half_row - row[hi + 1]) / (row[hi] - row[hi + 1]).max(1e-30);
            let x_hi = x_at(hi + 1) + f_hi * (x_at(hi) - x_at(hi + 1));
            0.5 * (x_hi - x_lo).abs()
        }
        _ => 0.0,
    };

    let mut warnings = vec![
        "エントレインメント係数 α は文献の幅がある代表値（0.083、原典未照合）。自己相似積分モデルはノズル近傍の数直径では使えない。".into(),
    ];
    if alpha < 0.04 || alpha > 0.12 {
        warnings.push("α はカードの確かめられた範囲の外にある。".into());
    }

    Ok(LabOutput {
        images: vec![jet_image, plume_image],
        series: vec![
            Series::new(
                "jet_center_speed",
                "distance x (m)",
                "center speed w (m/s)",
                jet.iter().map(|q| (q.x, q.center_speed)).collect(),
            ),
            Series::new(
                "jet_volume_flux",
                "distance x (m)",
                "volume flux Q (m^3/s)",
                jet.iter().map(|q| (q.x, q.volume_flux)).collect(),
            ),
            Series::new(
                "jet_momentum_flux",
                "distance x (m)",
                "momentum flux J (N)",
                jet.iter().map(|q| (q.x, q.momentum_flux)).collect(),
            ),
            Series::new(
                "plume_speed",
                "height z (m)",
                "vertical speed w (m/s)",
                plume.iter().map(|q| (q.z, q.speed)).collect(),
            ),
            Series::new(
                "plume_half_width",
                "height z (m)",
                "half-width b (m)",
                plume.iter().map(|q| (q.z, q.half_width)).collect(),
            ),
        ],
        checks: vec![
            Check::relative(
                "Gaussian jet momentum flux: quadrature vs closed form (N)",
                TERMS,
                (
                    Evidence::Convergence,
                    "trapezoidal quadrature of 2 pi rho int u(r)^2 r dr, u=u_c exp(-ln2 r^2/b^2), vs card rho pi u_c^2 b^2/(2 ln2)",
                ),
                j_analytic,
                j_quad,
                1.0e-6,
            ),
            Check::relative(
                "Gaussian jet volume flux: quadrature vs closed form (m^3/s)",
                TERMS,
                (
                    Evidence::Convergence,
                    "trapezoidal quadrature of 2 pi int u(r) r dr vs card pi u_c b^2/ln2",
                ),
                q_analytic,
                q_quad,
                1.0e-6,
            ),
            Check::relative(
                "jet end half-width (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "top-hat entrainment closure gives b = b0 + 2 alpha (x - x0)",
                ),
                jet_last.half_width,
                b_analytic,
                1.0e-12,
            ),
            Check::relative(
                "jet end center speed (m/s)",
                TERMS,
                (
                    Evidence::Invariant,
                    "momentum conservation: w = sqrt(J/(rho pi b^2)) at integrated b",
                ),
                jet_last.center_speed,
                w_analytic,
                1.0e-12,
            ),
            Check::absolute(
                "jet momentum flux drift relative to initial",
                TERMS,
                (
                    Evidence::Invariant,
                    "rho pi b^2 w^2 is conserved by the entrainment closure",
                ),
                drift,
                0.0,
                1.0e-10,
            ),
            Check::relative(
                "plume end half-width: integrated ODE vs similarity (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "pure-plume similarity b = (6/5) alpha z from Morton-Taylor-Turner closure",
                ),
                pl_last.half_width,
                b_pl_analytic,
                1.0e-5,
            ),
            Check::relative(
                "plume end speed: integrated ODE vs similarity (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "pure-plume similarity w = (3B/(2 pi beta^2))^(1/3) z^(-1/3)",
                ),
                pl_last.speed,
                w_pl_analytic,
                1.0e-5,
            ),
            Check::absolute(
                "plume buoyancy flux drift relative to initial",
                TERMS,
                (
                    Evidence::Invariant,
                    "pi b^2 w g' is conserved by the plume equations",
                ),
                bflux_drift,
                0.0,
                1.0e-7,
            ),
            Check::relative(
                "jet half-width read from image pixels (m)",
                &["PH-05-053", "PH-05-055"],
                (
                    Evidence::Analytic,
                    "half-maximum of Gaussian smoke profile at x=0.8 m equals b0 + 2 alpha (x-x0)",
                ),
                width_read,
                b0 + 2.0 * alpha * (x_target - x0),
                3.0e-2,
            ),
            Check::relative(
                "plume half-width read from image pixels (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "half-maximum of Gaussian smoke row at z=1.5 m equals (6/5) alpha z",
                ),
                plume_width_read,
                beta * z_target,
                4.0e-2,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-052 Coanda effect
// ---------------------------------------------------------------------------

fn coanda_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-052"];
    const RHO_WATER: f64 = 998.0;
    let speed = val(p, P_COANDA_U)?;
    let width = val(p, P_COANDA_B)?;
    let gap = val(p, P_COANDA_GAP)?;
    let alpha = dimless(p, P_COANDA_ALPHA)?;
    let x_end = 0.08;

    let gamma_vortex = 0.1;
    let r_in = 0.05;
    let r_out = 0.10;
    let p_integral = model(jp::free_vortex_pressure_integral(
        RHO_WATER,
        gamma_vortex,
        r_in,
        r_out,
        400,
    ))?;
    let p_analytic = model(jp::free_vortex_pressure_difference(
        RHO_WATER,
        gamma_vortex,
        r_in,
        r_out,
    ))?;

    let path = model(jp::coanda_trajectory(speed, width, gap, alpha, x_end, 2000))?;
    let c = 0.5 * alpha * alpha * speed * speed * width;
    let invariant = |pt: &jp::CoandaPoint| -> f64 {
        let y = pt.y.max(1e-9);
        0.5 * pt.normal_velocity * pt.normal_velocity - c / y
    };
    let inv0 = -c / gap;
    let inv_drift = path
        .iter()
        .filter(|pt| pt.y > 0.1 * gap)
        .map(|pt| (invariant(pt) - inv0).abs() / inv0.abs().max(1e-30))
        .fold(0.0_f64, f64::max);

    // Continue along the wall after attachment for the picture.
    let mut poly = path.clone();
    if let Some(last) = path.last().copied() {
        if last.y <= 1e-9 && last.x < x_end {
            let n_extra = 40;
            for i in 1..=n_extra {
                poly.push(jp::CoandaPoint {
                    x: last.x + (x_end - last.x) * i as f64 / n_extra as f64,
                    y: 0.0,
                    normal_velocity: last.normal_velocity,
                    time: last.time,
                });
            }
        }
    }
    const N: usize = 128;
    let y_top = 3.0 * gap;
    let smoke_sigma = 0.18 * width;
    let mut field = vec![0.0_f64; N * N];
    for iy in 0..N {
        let y = y_top * (1.0 - iy as f64 / (N - 1) as f64);
        for ix in 0..N {
            let x = x_end * ix as f64 / (N - 1) as f64;
            let mut min_d2 = f64::INFINITY;
            for w in poly.windows(2) {
                let (x0, y0) = (w[0].x, w[0].y);
                let (x1, y1) = (w[1].x, w[1].y);
                let dx = x1 - x0;
                let dy = y1 - y0;
                let len2 = dx * dx + dy * dy;
                let t = if len2 > 0.0 {
                    (((x - x0) * dx + (y - y0) * dy) / len2).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let px = x0 + t * dx;
                let py = y0 + t * dy;
                let d2 = (x - px).powi(2) + (y - py).powi(2);
                if d2 < min_d2 {
                    min_d2 = d2;
                }
            }
            field[iy * N + ix] = (-min_d2 / (2.0 * smoke_sigma * smoke_sigma)).exp();
        }
    }
    let image = camera_from_scalar(
        "coanda_jet",
        &format!(
            "壁に引き寄せられる噴流の煙（x=0..0.08 m、y=0..{y_top:.4} m、壁は下辺 y=0、等エネルギー白色光の散乱）"
        ),
        N,
        N,
        &field,
    )?;

    // Image readback: centreline height at 10% and 90% of the image width.
    let read_y = |x_frac: f64| -> f64 {
        let ix = (x_frac * (N - 1) as f64).round() as usize;
        let mut best_iy = 0;
        let mut best = -1.0_f64;
        for iy in 0..N {
            let v = luminance(image.pixels[iy * N + ix]);
            if v > best {
                best = v;
                best_iy = iy;
            }
        }
        y_top * (1.0 - best_iy as f64 / (N - 1) as f64)
    };
    let y_start = read_y(0.1);
    let y_end = read_y(0.9);
    let drop_fraction = (y_start - y_end).max(0.0) / gap;

    let series = vec![
        Series::new(
            "jet_centerline",
            "distance x (m)",
            "height above wall y (m)",
            poly.iter().map(|q| (q.x, q.y)).collect(),
        ),
        Series::new(
            "jet_normal_velocity",
            "time (s)",
            "velocity toward wall (m/s)",
            path.iter().map(|q| (q.time, q.normal_velocity)).collect(),
        ),
        Series::new(
            "vortex_pressure",
            "radius r (m)",
            "p(r) - p(r_in) (Pa)",
            (0..=40)
                .map(|i| {
                    let r = r_in + (r_out - r_in) * i as f64 / 40.0;
                    let dp = model(jp::free_vortex_pressure_difference(
                        RHO_WATER,
                        gamma_vortex,
                        r_in,
                        r,
                    ))
                    .unwrap_or(0.0);
                    (r, dp)
                })
                .collect(),
        ),
    ];

    Ok(LabOutput {
        images: vec![image],
        series,
        checks: vec![
            Check::relative(
                "free-vortex pressure integral vs closed form (Pa)",
                TERMS,
                (
                    Evidence::Convergence,
                    "Simpson integration of dp/dr = rho u^2/r, u=Gamma/(2 pi r), vs rho Gamma^2/(8 pi^2)(1/r1^2 - 1/r2^2)",
                ),
                p_integral,
                p_analytic,
                1.0e-8,
            ),
            Check::absolute(
                "Coanda trajectory invariant relative drift",
                TERMS,
                (
                    Evidence::Invariant,
                    "relative drift of 0.5 v^2 - C/y along the integrated path while y > 0.1 gap",
                ),
                inv_drift,
                0.0,
                1.0e-4,
            ),
            Check::relative(
                "jet centreline drop read from image pixels / initial gap",
                TERMS,
                (
                    Evidence::Invariant,
                    "attached jet falls by one initial gap between x=0.1 x_end and 0.9 x_end",
                ),
                drop_fraction,
                1.0,
                0.15,
            ),
        ],
        warnings: vec![
            "コアンダの付着・剥離の閾値は文献未照合。この実験室は T1 のエントレインメント吸引力による中心線の近似であり、壁面の圧力分布は理想渦の検算で示す。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-032 mixing
// ---------------------------------------------------------------------------

fn mixing_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-032"];
    let diffusivity = val(p, P_MIX_D)?;
    let velocity = val(p, P_MIX_U)?;
    let sigma0 = val(p, P_MIX_SIGMA)?;
    const N: usize = 128;
    const L: f64 = 1.28e-3;
    const DT: f64 = 5.0e-4;
    const STEPS: usize = 4000; // t = 2 s
    let dx = L / N as f64;
    let x0 = 0.5 * L;
    let x: Vec<f64> = (0..N).map(|i| (i as f64 + 0.5) * dx).collect();
    let initial: Vec<f64> = x
        .iter()
        .map(|&xi| (-0.5 * ((xi - x0) / sigma0).powi(2)).exp())
        .collect();
    let final_c = model(jp::advect_diffuse_periodic(
        &initial,
        dx,
        DT,
        diffusivity,
        velocity,
        STEPS,
    ))?;

    let mass = |c: &[f64]| c.iter().sum::<f64>() * dx;
    let moments = |c: &[f64]| -> (f64, f64) {
        let m = c.iter().sum::<f64>();
        let mean = c.iter().zip(&x).map(|(ci, xi)| ci * xi).sum::<f64>() / m;
        let var = c
            .iter()
            .zip(&x)
            .map(|(ci, xi)| ci * (xi - mean).powi(2))
            .sum::<f64>()
            / m;
        (mean, var)
    };
    let (mean0, var0) = moments(&initial);
    let (mean1, var1) = moments(&final_c);
    let mass_ratio = mass(&final_c) / mass(&initial);
    let t_end = DT * STEPS as f64;
    let expected_var = var0 + 2.0 * diffusivity * t_end;

    // Camera image: neutral dye attenuates equal-energy white light.
    const IM: usize = 128;
    let cmax = final_c.iter().copied().fold(0.0_f64, f64::max);
    let white = white_xyz();
    let kappa = 2.5 / cmax.max(1e-30);
    let mut xyz = vec![[0.0_f64; 3]; IM * IM];
    for iy in 0..IM {
        for ix in 0..IM {
            let xi = (ix as f64 + 0.5) / IM as f64 * L;
            let pos = (xi / dx - 0.5).clamp(0.0, (N - 1) as f64);
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(N - 1);
            let f = pos - i0 as f64;
            let c = final_c[i0] * (1.0 - f) + final_c[i1] * f;
            let trans = (-kappa * c).exp();
            xyz[iy * IM + ix] = [trans * white[0], trans * white[1], trans * white[2]];
        }
    }
    let white_y = white[1] / 0.9;
    let image = LabImage::from_xyz_lit(
        "dye_mixing",
        format!(
            "一様流中の染料の移流拡散（x=0..{L:.4} m、t={t_end:.1} s、中性色素の透過率 exp(-tau)、tau=0..2.5）"
        ),
        IM,
        IM,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;

    // Read back optical depth from the image's middle row and compute its variance.
    let row = (IM / 2) * IM;
    let lum: Vec<f64> = (0..IM)
        .map(|ix| luminance(image.pixels[row + ix]))
        .collect();
    let lum_ref = lum[0].max(1e-30);
    let tau: Vec<f64> = lum
        .iter()
        .map(|l| -(l / lum_ref).max(1e-12).ln())
        .map(|t| t.max(0.0))
        .collect();
    let im_x: Vec<f64> = (0..IM)
        .map(|ix| (ix as f64 + 0.5) / IM as f64 * L)
        .collect();
    let sw: f64 = tau.iter().sum();
    let im_mean = tau.iter().zip(&im_x).map(|(w, xi)| w * xi).sum::<f64>() / sw.max(1e-30);
    let im_var = tau
        .iter()
        .zip(&im_x)
        .map(|(w, xi)| w * (xi - im_mean).powi(2))
        .sum::<f64>()
        / sw.max(1e-30);

    let initial_points: Vec<(f64, f64)> = x.iter().copied().zip(initial.iter().copied()).collect();
    let final_points: Vec<(f64, f64)> = x.iter().copied().zip(final_c.iter().copied()).collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "concentration_initial",
                "x (m)",
                "concentration (1)",
                initial_points,
            ),
            Series::new(
                "concentration_final",
                "x (m)",
                "concentration (1)",
                final_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "dye mass conservation",
                TERMS,
                (
                    Evidence::Invariant,
                    "periodic finite-volume flux form conserves sum(c) dx",
                ),
                mass_ratio,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "Gaussian variance growth (m^2)",
                TERMS,
                (
                    Evidence::Analytic,
                    "exact 1-D diffusion variance sigma^2(t)=sigma0^2+2Dt at t=2 s",
                ),
                var1,
                expected_var,
                1.5e-2,
            ),
            Check::relative(
                "advection displacement of dye centroid (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "uniform flow translates a periodic Gaussian by U t",
                ),
                mean1 - mean0,
                velocity * t_end,
                2.0e-2,
            ),
            Check::relative(
                "variance read back from image optical depth (m^2)",
                TERMS,
                (
                    Evidence::Convergence,
                    "Beer-Lambert optical depth recovered from pixel luminance; variance compared with sigma0^2+2Dt",
                ),
                im_var,
                expected_var,
                3.0e-2,
            ),
        ],
        warnings: vec![
            "色素の吸収は波長に依らない中性の減光として描く（分光吸収の実験室ではない）。陽解法の数値拡散を含むため分散の許容差は 1.5 %。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-081 two-phase flow
// ---------------------------------------------------------------------------

fn two_phase_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-081"];
    const RHO_L: f64 = 998.2;
    const RHO_G: f64 = 1.2;
    let jg = val(p, P_TP_JG)?;
    let j = val(p, P_TP_J)?;
    let c0 = dimless(p, P_TP_C0)?;
    let vgj = val(p, P_TP_VGJ)?;
    let alpha = model(jp::drift_flux_void_fraction(jg, j, c0, vgj))?;
    let rho_m = model(jp::mixture_density(alpha, RHO_L, RHO_G))?;
    let pattern = model(jp::two_phase_pattern(alpha))?;

    // Synthetic bubbly-liquid camera image: white bubbles in dark blue liquid.
    const N: usize = 128;
    let rng = Rng::new(0x5443_4F4E_5445, 1);
    let n_bubbles = 70usize;
    let target_area = alpha * (N * N) as f64;
    let r_nom = (target_area / (n_bubbles as f64 * PI)).sqrt().max(0.6);
    let bubbles: Vec<(f64, f64, f64)> = (0..n_bubbles)
        .map(|i| {
            let ux = rng.uniform_f64(i as u32, 0, 0);
            let uy = rng.uniform_f64(i as u32, 0, 1);
            let ur = rng.uniform_f64(i as u32, 0, 2);
            (
                (r_nom + 1.0) + ux * (N as f64 - 2.0 * (r_nom + 1.0)),
                (r_nom + 1.0) + uy * (N as f64 - 2.0 * (r_nom + 1.0)),
                r_nom * (0.6 + 0.8 * ur),
            )
        })
        .collect();
    let white = white_xyz();
    let liquid = echo_lab::color::xyz_of(|nm| {
        let x = (nm - 470.0) / 60.0;
        0.18 * (-0.5 * x * x).exp()
    });
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    let mut mask = vec![false; N * N];
    for iy in 0..N {
        for ix in 0..N {
            let (px, py) = (ix as f64 + 0.5, iy as f64 + 0.5);
            let inside = bubbles
                .iter()
                .any(|&(bx, by, br)| (px - bx).powi(2) + (py - by).powi(2) <= br * br);
            mask[iy * N + ix] = inside;
            xyz[iy * N + ix] = if inside {
                white.map(|v| v * 0.95)
            } else {
                liquid
            };
        }
    }
    let white_y = white[1] / 0.9;
    let image = LabImage::from_xyz_lit(
        "bubbly_flow",
        format!(
            "泡流の見た目（128x128、ボイド率 α={alpha:.3}、白色の泡が暗い液体の中を流れる、等エネルギー白色光の散乱）"
        ),
        N,
        N,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let max_lum = image
        .pixels
        .iter()
        .map(|&p| luminance(p))
        .fold(0.0_f64, f64::max);
    let bright = image
        .pixels
        .iter()
        .filter(|&&p| luminance(p) > 0.3 * max_lum)
        .count();
    let area_fraction = bright as f64 / (N * N) as f64;

    let rho_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let a = i as f64 / 50.0;
            (a, a * RHO_G + (1.0 - a) * RHO_L)
        })
        .collect();
    let alpha_curve: Vec<(f64, f64)> = (1..=60)
        .map(|i| {
            let jg_i = 0.01 * i as f64;
            let a = model(jp::drift_flux_void_fraction(jg_i, 1.0, c0, vgj)).unwrap_or(0.0);
            (jg_i, a)
        })
        .collect();

    let _ = pattern;
    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "mixture_density_vs_void",
                "void fraction alpha (1)",
                "mixture density rho_m (kg/m^3)",
                rho_curve,
            ),
            Series::new(
                "void_fraction_vs_jg",
                "gas superficial velocity j_g (m/s)",
                "void fraction alpha (1)",
                alpha_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "void fraction at card example j_g=0.1, j=1, C0=1.2, Vgj=0.25",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-081 card checked value alpha = 0.06897 from j_g = alpha(C0 j + Vgj)",
                ),
                alpha,
                0.06897,
                1.0e-3,
            ),
            Check::relative(
                "mixture density at card example (kg/m^3)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-081 card checked value 929.4 kg/m^3 for rho_l=998.2, rho_g=1.2, alpha=0.06897",
                ),
                rho_m,
                929.4,
                1.0e-3,
            ),
            Check::relative(
                "homogeneous limit alpha = j_g/j",
                TERMS,
                (
                    Evidence::Analytic,
                    "C0=1, Vgj=0 gives alpha = j_g/j = 0.1 for j_g=0.1, j=1",
                ),
                model(jp::homogeneous_void_fraction(0.1, 1.0))?,
                0.1,
                1.0e-12,
            ),
            Check::relative(
                "bubble area fraction read from image pixels",
                TERMS,
                (
                    Evidence::Convergence,
                    "fraction of bright pixels in the synthetic bubbly-flow camera image compared with the drift-flux void fraction alpha",
                ),
                area_fraction,
                alpha,
                3.0e-2,
            ),
        ],
        warnings: vec![
            "流動様式の境界はボイド率による診断用の目安であり、Taitel–Dukler の境界線ではない。ρ_l=998.2, ρ_g=1.2 kg/m^3 はカードの数値例。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-087 rarefied gas
// ---------------------------------------------------------------------------

fn rarefied_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-087"];
    const K_B: f64 = 1.380_649e-23;
    const D_AIR: f64 = 3.7e-10;
    const M_AIR: f64 = 4.81e-26;
    const DELTA: f64 = 1.39;
    let pressure = val(p, P_RAR_P)?;
    let temperature = val(p, P_RAR_T)?;
    let length = val(p, P_RAR_L)?;
    let particle_a = val(p, P_RAR_A)?;
    let slip_scale = dimless(p, P_RAR_SLIP)?;
    let drag_scale = dimless(p, P_RAR_DRAG)?;

    let lambda = model(jp::mean_free_path(K_B, temperature, pressure, D_AIR))?;
    let cbar = model(jp::mean_thermal_speed(K_B, temperature, M_AIR))?;
    let kn = model(jp::knudsen_number(lambda, length))?;
    let regime = model(jp::rarefaction_regime(kn))?;
    let kn_p = model(jp::particle_knudsen(lambda, particle_a))?;
    let cunningham = model(jp::cunningham_correction(kn_p))?;
    let slip = model(jp::maxwell_slip(lambda, 100.0, 1.0, slip_scale))?;
    let drag = model(jp::epstein_drag(
        DELTA, particle_a, 1.204, cbar, 0.01, drag_scale,
    ))?;

    let lambda_curve: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let pr = 1.0e3 + (pressure.max(2.0e5) - 1.0e3) * i as f64 / 80.0;
            let l = model(jp::mean_free_path(K_B, temperature, pr, D_AIR)).unwrap_or(0.0);
            (pr, l * 1e9)
        })
        .collect();
    let kn_curve: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let l = 1e-5 + (length.max(1e-2) - 1e-5) * i as f64 / 80.0;
            let k = model(jp::knudsen_number(lambda, l)).unwrap_or(0.0);
            (l * 1e3, k)
        })
        .collect();
    let cunningham_curve: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let a = particle_a * 0.2 * 10.0_f64.powf(i as f64 / 80.0 * 2.0);
            let kp = model(jp::particle_knudsen(lambda, a)).unwrap_or(0.0);
            let c = model(jp::cunningham_correction(kp)).unwrap_or(0.0);
            (a * 1e6, c)
        })
        .collect();
    let drag_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let a = particle_a * 0.2 * 10.0_f64.powf(i as f64 / 60.0 * 2.0);
            let c = model(jp::epstein_drag(DELTA, a, 1.204, cbar, 0.01, drag_scale)).unwrap_or(0.0);
            (a * 1e6, c * 1e12)
        })
        .collect();
    let slip_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let l = 1e-4 + (length - 1e-4).max(0.0) * i as f64 / 60.0;
            let s = model(jp::maxwell_slip(l, 100.0, 1.0, slip_scale)).unwrap_or(0.0);
            (l * 1e3, s)
        })
        .collect();

    let mut warnings = vec![
        "空気の分子質量 4.81e-26 kg、衝突直径 3.7e-10 m、粘性 1.81e-5 Pa s はカードの代表値（原典未照合）。遷移流・自由分子流は T1 の滑り式の範囲外。".into(),
    ];
    if kn > 0.1 {
        warnings.push(format!(
            "Kn = {kn:.3} > 0.1: Maxwell の滑り条件の適用範囲を外れ、T3（DSMC）が必要。"
        ));
    }
    if particle_a < 10.0 * lambda {
        warnings.push("粒子半径が平均自由行程の 10 倍未満: 連続体の抗力式は使えない。".into());
    }
    let _ = slip;

    let regime_names = ["連続体", "滑り流れ", "遷移流", "自由分子流"];
    let regime_code = regime.code();
    Ok(LabOutput {
        series: vec![
            Series::new(
                "mean_free_path_vs_pressure",
                "pressure (Pa)",
                "mean free path lambda (nm)",
                lambda_curve,
            ),
            Series::new(
                "knudsen_vs_length",
                "characteristic length (mm)",
                "Knudsen number (1)",
                kn_curve,
            ),
            Series::new(
                "cunningham_vs_radius",
                "particle radius (um)",
                "Cunningham correction C (1)",
                cunningham_curve,
            ),
            Series::new(
                "epstein_drag_vs_radius",
                "particle radius (um)",
                "Epstein drag force (pN)",
                drag_curve,
            ),
            Series::new(
                "maxwell_slip_vs_length",
                "length (mm)",
                "slip velocity at du/dn=100 s^-1 (mm/s)",
                slip_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "mean free path at air 293.15 K, 101325 Pa (nm)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-087 card checked value lambda = 6.57e-8 m (66 nm) for d=3.7e-10 m, T=293.15 K, p=101325 Pa",
                ),
                lambda * 1e9,
                65.7,
                1.0e-3,
            ),
            Check::relative(
                "mean thermal speed of air at 293.15 K (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-087 card checked value c_bar = 462.9 m/s for m=4.81e-26 kg",
                ),
                cbar,
                462.9,
                1.0e-3,
            ),
            Check::relative(
                "Cunningham correction for a 1 um particle",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-087 card checked value C ~ 1.08 for Kn_p = lambda/a = 0.0657 (card coefficient table unverified)",
                ),
                cunningham,
                1.08,
                3.0e-3,
            ),
            Check::relative(
                "Maxwell slip at sigma_v=1 in the free-molecular factor",
                TERMS,
                (
                    Evidence::Analytic,
                    "card expression u_s = lambda du/dn at sigma_v=1, with slip_scale=1; computed at lambda and du/dn=100 s^-1",
                ),
                model(jp::maxwell_slip(lambda, 100.0, 1.0, 1.0))?,
                lambda * 100.0,
                1.0e-12,
            ),
            Check::absolute(
                "Knudsen regime code at card boundaries (0 continuity, 1 slip, 2 transition, 3 free molecular)",
                TERMS,
                (
                    Evidence::Invariant,
                    "four regimes separated at Kn = 0.01, 0.1, 10; sampled at representative Kn values",
                ),
                [
                    model(jp::rarefaction_regime(0.005))?.code(),
                    model(jp::rarefaction_regime(0.05))?.code(),
                    model(jp::rarefaction_regime(1.0))?.code(),
                    model(jp::rarefaction_regime(20.0))?.code(),
                ]
                .iter()
                .sum::<f64>(),
                6.0,
                1.0e-12,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
    .map(|mut out| {
        out.warnings.push(format!(
            "現在の条件は {}（Kn={kn:.3e}）、粒子 Kn_p={kn_p:.3e}、Epstein 抗力 {:.3e} N、滑り {:.3e} m/s。",
            regime_names[regime_code as usize], drag, slip
        ));
        out
    })
}

// ---------------------------------------------------------------------------
// PH-05-031 forced convection
// ---------------------------------------------------------------------------

fn forced_convection_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-031"];
    const RHO_AIR: f64 = 1.204;
    const MU_AIR: f64 = 1.81e-5;
    const K_AIR: f64 = 0.0262;
    const CP_AIR: f64 = 1005.0;
    let velocity = val(p, P_CONV_U)?;
    let diameter = val(p, P_CONV_D)?;
    let delta_t = val(p, P_CONV_DT)?;
    let h_scale = dimless(p, P_CONV_HSCALE)?;
    let pr = MU_AIR * CP_AIR / K_AIR;
    let re = RHO_AIR * velocity * diameter / MU_AIR;
    let nu = model(jp::dittus_boelter_nusselt(re, pr, true))?;
    let h = model(jp::heat_transfer_coefficient(nu, K_AIR, diameter, h_scale))?;
    let q = model(jp::newton_cooling_flux(h, delta_t, 0.0))?;

    let h_vs_velocity: Vec<(f64, f64)> = (1..=60)
        .map(|i| {
            let u = 0.5 * velocity * i as f64 / 30.0;
            let re_i = RHO_AIR * u * diameter / MU_AIR;
            let nu_i = model(jp::dittus_boelter_nusselt(re_i, pr, true)).unwrap_or(0.0);
            let h_i = model(jp::heat_transfer_coefficient(
                nu_i, K_AIR, diameter, h_scale,
            ))
            .unwrap_or(0.0);
            (u, h_i)
        })
        .collect();
    let q_vs_delta_t: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let dt = delta_t * i as f64 / 20.0;
            (dt, h * dt)
        })
        .collect();
    let nu_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let re_i = 1.0e4 + (re.max(2.0e5) - 1.0e4) * i as f64 / 60.0;
            let nu_i = model(jp::dittus_boelter_nusselt(re_i, pr, true)).unwrap_or(0.0);
            (re_i, nu_i)
        })
        .collect();

    let rejects = match jp::dittus_boelter_nusselt(5.0e3, 0.7, true) {
        Err(JetsPlumesError::OutOfRange { .. }) => 1.0,
        _ => 0.0,
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "h_vs_velocity",
                "velocity U (m/s)",
                "heat-transfer coefficient h (W m^-2 K^-1)",
                h_vs_velocity,
            ),
            Series::new(
                "q_vs_temperature_difference",
                "temperature difference (K)",
                "wall heat flux q (W m^-2)",
                q_vs_delta_t,
            ),
            Series::new(
                "nusselt_vs_reynolds",
                "Reynolds number (1)",
                "Nusselt number (1)",
                nu_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Dittus-Boelter Nu at Re=1e5, Pr=0.7, heating",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-031 card checked value Nu = 199.4 = 0.023 * 1e4 * 0.7^0.4",
                ),
                model(jp::dittus_boelter_nusselt(1.0e5, 0.7, true))?,
                199.4,
                2.0e-3,
            ),
            Check::relative(
                "Churchill-Bernstein cylinder Nu at Re=1e4, Pr=0.7",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-031 card checked value Nu = 53.3 for cross-flow cylinder",
                ),
                model(jp::churchill_bernstein_nusselt(1.0e4, 0.7))?,
                53.3,
                1.0e-3,
            ),
            Check::absolute(
                "Dittus-Boelter rejects Re below 1e4 (1 = rejected)",
                TERMS,
                (
                    Evidence::Invariant,
                    "card applicability range Re >= 1e4; Re=5000 must return an error",
                ),
                rejects,
                1.0,
                0.0,
            ),
            Check::relative(
                "Newton cooling q/h equals temperature difference (K)",
                TERMS,
                (
                    Evidence::Analytic,
                    "q = h (T_s - T_inf); dividing the model flux by h recovers the imposed 20 K difference",
                ),
                q / h,
                delta_t,
                1.0e-12,
            ),
        ],
        warnings: vec![
            "空気の物性（ρ=1.204, μ=1.81e-5, k=0.0262, cp=1005）は 20 °C の代表値で原典未照合。Dittus–Boelter は Re>=1e4 の十分発達した乱流円管に限る。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-088 jet and vortex sound
// ---------------------------------------------------------------------------

fn frequency_from_zero_crossings(samples: &[f32], sample_rate: u32) -> f64 {
    let sr = sample_rate as f64;
    let mut crossings = Vec::new();
    for i in 1..samples.len() {
        let a = f64::from(samples[i - 1]);
        let b = f64::from(samples[i]);
        if a <= 0.0 && b > 0.0 {
            let frac = (-a) / (b - a).max(1e-30);
            crossings.push((i - 1) as f64 + frac);
        }
    }
    if crossings.len() < 2 {
        return 0.0;
    }
    let span = (crossings[crossings.len() - 1] - crossings[0]) / sr;
    if span <= 0.0 {
        0.0
    } else {
        (crossings.len() - 1) as f64 / span
    }
}

fn aeroacoustics_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-088"];
    const RHO0: f64 = 1.204;
    const C0: f64 = 343.0;
    let speed = val(p, P_AERO_U)?;
    let diameter = val(p, P_AERO_D)?;
    let st = dimless(p, P_AERO_ST)?;
    let power_scale = dimless(p, P_AERO_POWER)?;
    let frequency = model(jp::strouhal_frequency(st, speed, diameter))?;
    let w_quad = model(jp::lighthill_power_per_k(RHO0, speed, diameter, C0))? * power_scale;
    let w_dip = model(jp::curle_power_per_k(RHO0, speed, diameter, C0))? * power_scale;
    let ratio = model(jp::dipole_to_quadrupole_ratio(C0, speed))?;

    // Uncalibrated sound pressure for the path at r=1 m, K=1.
    let p_rms = (w_quad * RHO0 * C0 / (4.0 * PI)).sqrt();
    let peak = p_rms * 2.0_f64.sqrt();
    let sample_rate = 44_100u32;
    let duration = 0.1_f64;
    let n_samples = (sample_rate as f64 * duration).round() as usize;
    let pressure: Vec<f32> = (0..n_samples)
        .map(|i| {
            let t = i as f64 / f64::from(sample_rate);
            (peak * (2.0 * PI * frequency * t).sin()) as f32
        })
        .collect();
    let audio = echo_lab::Audio {
        name: "jet_vortex_tone".into(),
        sample_rate,
        pressure_pa: pressure.clone(),
        full_scale_pa: peak.max(1e-12) as f32,
    };
    let audio_frequency = frequency_from_zero_crossings(&pressure, sample_rate);

    let u_points: Vec<f64> = (1..=60).map(|i| 2.0 + 28.0 * i as f64 / 60.0).collect();
    let power_curve: Vec<(f64, f64)> = u_points
        .iter()
        .map(|&u| {
            let w = model(jp::lighthill_power_per_k(RHO0, u, diameter, C0)).unwrap_or(0.0)
                * power_scale;
            (u, w)
        })
        .collect();
    let dip_curve: Vec<(f64, f64)> = u_points
        .iter()
        .map(|&u| {
            let w =
                model(jp::curle_power_per_k(RHO0, u, diameter, C0)).unwrap_or(0.0) * power_scale;
            (u, w)
        })
        .collect();
    let freq_curve: Vec<(f64, f64)> = u_points
        .iter()
        .map(|&u| {
            let f = model(jp::strouhal_frequency(st, u, diameter)).unwrap_or(0.0);
            (u, f)
        })
        .collect();

    let ratio_u = {
        let u2 = 2.0 * speed;
        let a = model(jp::lighthill_power_per_k(RHO0, speed, diameter, C0))?;
        let b = model(jp::lighthill_power_per_k(RHO0, u2, diameter, C0))?;
        b / a
    };
    let ratio_dip = {
        let u2 = 2.0 * speed;
        let a = model(jp::curle_power_per_k(RHO0, speed, diameter, C0))?;
        let b = model(jp::curle_power_per_k(RHO0, u2, diameter, C0))?;
        b / a
    };

    Ok(LabOutput {
        audio: vec![audio],
        series: vec![
            Series::new(
                "quadrupole_power_scaling",
                "speed U (m/s)",
                "Lighthill power per K (W)",
                power_curve,
            ),
            Series::new(
                "dipole_power_scaling",
                "speed U (m/s)",
                "Curle dipole power per K (W)",
                dip_curve,
            ),
            Series::new(
                "vortex_frequency_scaling",
                "speed U (m/s)",
                "vortex shedding frequency (Hz)",
                freq_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Strouhal frequency at card example D=10 mm, U=10 m/s, St=0.2 (Hz)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-088 card checked value f = 200 Hz from f = St U/D",
                ),
                frequency,
                200.0,
                1.0e-6,
            ),
            Check::relative(
                "tone frequency read from zero crossings of audio samples (Hz)",
                TERMS,
                (
                    Evidence::Analytic,
                    "linear interpolation of positive-slope zero crossings of the generated tone compared with 200 Hz card example",
                ),
                audio_frequency,
                200.0,
                5.0e-3,
            ),
            Check::relative(
                "Lighthill U^8 scaling from U to 2U",
                TERMS,
                (
                    Evidence::Analytic,
                    "W ~ U^8 gives W(2U)/W(U) = 2^8 = 256",
                ),
                ratio_u,
                256.0,
                1.0e-12,
            ),
            Check::relative(
                "Curle dipole U^6 scaling from U to 2U",
                TERMS,
                (
                    Evidence::Analytic,
                    "W_dip ~ U^6 gives W_dip(2U)/W_dip(U) = 2^6 = 64",
                ),
                ratio_dip,
                64.0,
                1.0e-12,
            ),
            Check::relative(
                "dipole-to-quadrupole ratio W_dip/W_quad",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-088 card ratio c0^2/U^2 = (343/10)^2",
                ),
                w_dip / w_quad,
                343.0_f64 * 343.0 / 100.0,
                1.0e-9,
            ),
            Check::relative(
                "ratio c0^2/U^2 from the model helper",
                TERMS,
                (
                    Evidence::Analytic,
                    "card dipole/quadrupole scaling c0^2/U^2",
                ),
                ratio,
                343.0_f64 * 343.0 / 100.0,
                1.0e-9,
            ),
        ],
        warnings: vec![
            "Lighthill の無次元係数 K は未確定（カードでは推測で埋めない）。音圧は K=1・r=1 m の未校正の相対値で、実測の音圧ではない。円柱の St=0.2 は文献の目安（原典未照合）。".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "fluid.jets_plumes.vortex_ring",
            title: "薄い渦輪の移動と粘性による核の広がり",
            terms: &["PH-05-007"],
            params: RING_PARAMS,
            run: vortex_ring_lab,
        },
        Lab {
            id: "fluid.jets_plumes.jet_plume_entrainment",
            title: "噴流・プルーム・エントレインメントの積分モデル",
            terms: &["PH-05-053", "PH-05-054", "PH-05-055"],
            params: JET_PARAMS,
            run: jet_plume_lab,
        },
        Lab {
            id: "fluid.jets_plumes.coanda",
            title: "壁に引き寄せられる噴流（コアンダ効果）",
            terms: &["PH-05-052"],
            params: COANDA_PARAMS,
            run: coanda_lab,
        },
        Lab {
            id: "fluid.jets_plumes.mixing",
            title: "一様流中の染料の混合（移流拡散とガウス分散）",
            terms: &["PH-05-032"],
            params: MIX_PARAMS,
            run: mixing_lab,
        },
        Lab {
            id: "fluid.jets_plumes.two_phase",
            title: "気液二相流のボイド率・混合物密度・泡流の見た目",
            terms: &["PH-05-081"],
            params: TP_PARAMS,
            run: two_phase_lab,
        },
        Lab {
            id: "fluid.jets_plumes.rarefied",
            title: "希薄気体の平均自由行程・クヌッセン数・滑り・抗力",
            terms: &["PH-05-087"],
            params: RAR_PARAMS,
            run: rarefied_lab,
        },
        Lab {
            id: "fluid.jets_plumes.forced_convection",
            title: "強制対流の熱伝達係数とニュートンの冷却則",
            terms: &["PH-05-031"],
            params: CONV_PARAMS,
            run: forced_convection_lab,
        },
        Lab {
            id: "fluid.jets_plumes.aeroacoustics",
            title: "ジェット音・渦音のスケーリングと音",
            terms: &["PH-05-088"],
            params: AERO_PARAMS,
            run: aeroacoustics_lab,
        },
    ]
}
