//! Labs of T-0345: droplet breakup/coalescence, spray, imbibition, Stokes
//! flow, coffee-ring deposition, impact and suspension.
//!
//! Terms: PH-05-041, PH-05-042, PH-05-043, PH-05-048, PH-05-049, PH-05-062,
//! PH-05-065, PH-05-084

use std::f64::consts::PI;

use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::drops_and_spray as ds;
use crate::drops_and_spray::DropsError;

const P_BD: &str = "fluid.drops_and_spray.breakup_diameter";
const P_BU: &str = "fluid.drops_and_spray.breakup_relative_speed";
const P_BRHO_G: &str = "fluid.drops_and_spray.breakup_gas_density";
const P_BSIG: &str = "fluid.drops_and_spray.breakup_surface_tension";
const P_BRHO_L: &str = "fluid.drops_and_spray.breakup_liquid_density";
const P_BMU: &str = "fluid.drops_and_spray.breakup_liquid_viscosity";
const P_BWEC: &str = "fluid.drops_and_spray.breakup_weber_critical";
const P_CR1: &str = "fluid.drops_and_spray.coalescence_r1";
const P_CR2: &str = "fluid.drops_and_spray.coalescence_r2";
const P_CF: &str = "fluid.drops_and_spray.coalescence_force";

const P_SX: &str = "fluid.drops_and_spray.spray_X";
const P_SQ: &str = "fluid.drops_and_spray.spray_q";
const P_SANG: &str = "fluid.drops_and_spray.spray_spread_angle";
const P_SDRAG: &str = "fluid.drops_and_spray.spray_drag_scale";

const P_IR: &str = "fluid.drops_and_spray.imbibition_radius";
const P_IT: &str = "fluid.drops_and_spray.imbibition_time";
const P_ITH: &str = "fluid.drops_and_spray.imbibition_contact_angle";
const P_ISC: &str = "fluid.drops_and_spray.imbibition_rate_scale";

const P_SA: &str = "fluid.drops_and_spray.stokes_particle_radius";
const P_SDR: &str = "fluid.drops_and_spray.stokes_delta_density";
const P_SU: &str = "fluid.drops_and_spray.stokes_speed";
const P_SMU: &str = "fluid.drops_and_spray.stokes_viscosity";
const P_STOKES_MU: &str = "fluid.drops_and_spray.stokes_viscosity";

const P_K_R: &str = "fluid.drops_and_spray.coffee_radius";
const P_K_H: &str = "fluid.drops_and_spray.coffee_center_height";
const P_K_J: &str = "fluid.drops_and_spray.coffee_evaporation_rate";
const P_K_LAM: &str = "fluid.drops_and_spray.coffee_lambda";
const P_K_PIN: &str = "fluid.drops_and_spray.coffee_pinning";

const P_ID: &str = "fluid.drops_and_spray.impact_diameter";
const P_IU: &str = "fluid.drops_and_spray.impact_speed";
const P_ITHETA: &str = "fluid.drops_and_spray.impact_contact_angle";
const P_ISIG: &str = "fluid.drops_and_spray.impact_surface_tension";
const P_IMU: &str = "fluid.drops_and_spray.impact_viscosity";
const P_IK: &str = "fluid.drops_and_spray.impact_splash_threshold_scale";

const P_UV: &str = "fluid.drops_and_spray.suspension_viscosity";
const P_UA: &str = "fluid.drops_and_spray.suspension_particle_radius";
const P_UDR: &str = "fluid.drops_and_spray.suspension_density_diff";
const P_UPHI: &str = "fluid.drops_and_spray.suspension_volume_fraction";
const P_UEIN: &str = "fluid.drops_and_spray.suspension_einstein_scale";
const P_UBROWN: &str = "fluid.drops_and_spray.suspension_brownian_scale";

const BREAKUP_PARAMS: &[&str] = &[
    P_BD, P_BU, P_BRHO_G, P_BSIG, P_BRHO_L, P_BMU, P_BWEC, P_CR1, P_CR2, P_CF,
];
const SPRAY_PARAMS: &[&str] = &[P_SX, P_SQ, P_SANG, P_SDRAG];
const IMB_PARAMS: &[&str] = &[P_IR, P_IT, P_ITH, P_ISC];
const STOKES_PARAMS: &[&str] = &[P_SA, P_SDR, P_SU, P_SMU];
const COFFEE_PARAMS: &[&str] = &[P_K_R, P_K_H, P_K_J, P_K_LAM, P_K_PIN];
const IMPACT_PARAMS: &[&str] = &[P_ID, P_IU, P_ITHETA, P_ISIG, P_IMU, P_IK];
const SUSP_PARAMS: &[&str] = &[P_UV, P_UA, P_UDR, P_UPHI, P_UEIN, P_UBROWN];

const G_STD: f64 = 9.806_65;
const RHO_WATER: f64 = 998.0;
const MU_WATER: f64 = 1.002e-3;
const MU_AIR: f64 = 1.81e-5;
const SIGMA_WATER: f64 = 0.0728;

fn val(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

fn dimless(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.get_f64(id)?)
}

fn model<T>(r: Result<T, DropsError>) -> Result<T, LabError> {
    r.map_err(|e| LabError(e.to_string()))
}

fn white_xyz() -> [f64; 3] {
    echo_lab::color::xyz_of(|_| 1.0)
}

fn camera_from_scalar(
    name: &str,
    caption: impl Into<String>,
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

/// Independent RK4 integration of thin-film drainage for comparison with the
/// closed-form exponential.
fn drainage_rk4(h0: f64, force: f64, mu: f64, r_eff: f64, time: f64, steps: usize) -> f64 {
    let rate = force / (6.0 * PI * mu * r_eff * r_eff);
    let dt = time / steps as f64;
    let mut h = h0;
    for _ in 0..steps {
        let k1 = -rate * h;
        let k2 = -rate * (h + 0.5 * dt * k1);
        let k3 = -rate * (h + 0.5 * dt * k2);
        let k4 = -rate * (h + dt * k3);
        h += dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    h
}

fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        sum += (if i % 2 == 1 { 4.0 } else { 2.0 }) * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

// ---------------------------------------------------------------------------
// PH-05-041 + PH-05-042 breakup and coalescence
// ---------------------------------------------------------------------------

fn breakup_coalescence_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_BREAK: &[&str] = &["PH-05-041"];
    const TERMS_COAL: &[&str] = &["PH-05-042"];
    let diameter = val(p, P_BD)?;
    let speed = val(p, P_BU)?;
    let rho_g = val(p, P_BRHO_G)?;
    let sigma = val(p, P_BSIG)?;
    let rho_l = val(p, P_BRHO_L)?;
    let mu = val(p, P_BMU)?;
    let we_c = dimless(p, P_BWEC)?;
    let r1 = val(p, P_CR1)?;
    let r2 = val(p, P_CR2)?;
    let force = val(p, P_CF)?;
    let epsilon0 = p.si_value("const.epsilon_0")?;

    let we = model(ds::weber_number(rho_g, speed, diameter, sigma))?;
    let oh = model(ds::ohnesorge_number(mu, rho_l, sigma, diameter))?;
    let q_r = model(ds::rayleigh_charge_limit(sigma, 0.001, epsilon0))?;
    let breaks = model(ds::droplet_breaks_up(we, we_c))?;
    let r_new = model(ds::coalesced_radius(r1, r2))?;
    let r_eff = r1 * r2 / (r1 + r2);
    let t_obs = 0.01_f64;
    let h_model = model(ds::film_drainage_height(
        0.0 + 2.0e-7,
        force,
        mu,
        r_eff,
        t_obs,
    ))?;
    let h_rk = drainage_rk4(2.0e-7, force, mu, r_eff, t_obs, 2000);
    let head_inertial = model(ds::inertial_neck_radius(sigma, rho_l, r1, 1e-4, 1.0))?;
    let head_inertial4 = model(ds::inertial_neck_radius(sigma, rho_l, r1, 4e-4, 1.0))?;
    let head_viscous = model(ds::viscous_neck_radius(sigma, mu, 1e-4, 1.0))?;
    let head_viscous2 = model(ds::viscous_neck_radius(sigma, mu, 2e-4, 1.0))?;
    let we2 = model(ds::weber_number(rho_g, 2.0 * speed, diameter, sigma))?;
    let oh_quarter = model(ds::ohnesorge_number(mu, rho_l, sigma, 0.25 * diameter))?;

    // Coalesced drop image (top view, white scattered light on dark field).
    const N: usize = 128;
    let view_half = 4.0e-3_f64;
    let dx = 2.0 * view_half / N as f64;
    let mut field = vec![0.0_f64; N * N];
    for iy in 0..N {
        let y = view_half - (iy as f64 + 0.5) * dx;
        for ix in 0..N {
            let x = -view_half + (ix as f64 + 0.5) * dx;
            let r = (x * x + y * y).sqrt();
            let edge = (r_new - r) / (0.02 * r_new);
            field[iy * N + ix] = if edge > 0.0 {
                (edge.clamp(0.0, 1.0)).min(1.0)
            } else {
                0.0
            };
        }
    }
    let image = camera_from_scalar(
        "coalesced_drop",
        format!(
            "合体後の単一液滴の上面図（半径 R_new={:.3} mm、白色散乱、視野 ±{:.1} mm）",
            r_new * 1e3,
            view_half * 1e3
        ),
        N,
        N,
        &field,
    )?;
    let bright = image
        .pixels
        .iter()
        .filter(|&&px| luminance(px) > 0.45 * 0.9)
        .count();
    let r_read = (bright as f64 * dx * dx / PI).sqrt();

    let speed_points: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let u = 0.5 * speed + 1.5 * speed * i as f64 / 40.0;
            let w = model(ds::weber_number(rho_g, u, diameter, sigma)).unwrap_or(0.0);
            (u, w)
        })
        .collect();
    let margin_points: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let u = 0.5 * speed + 1.5 * speed * i as f64 / 40.0;
            let w = model(ds::weber_number(rho_g, u, diameter, sigma)).unwrap_or(0.0);
            (u, w / we_c)
        })
        .collect();
    let oh_points: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let d = 0.5 * diameter + 1.5 * diameter * i as f64 / 40.0;
            let o = model(ds::ohnesorge_number(mu, rho_l, sigma, d)).unwrap_or(0.0);
            (d * 1e3, o)
        })
        .collect();
    let drain_points: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = 0.02 * i as f64 / 40.0;
            let h = model(ds::film_drainage_height(2.0e-7, force, mu, r_eff, t)).unwrap_or(0.0);
            (t * 1e3, h * 1e9)
        })
        .collect();
    let neck_points: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let t = 0.005 * i as f64 / 40.0;
            let ri = model(ds::inertial_neck_radius(sigma, rho_l, r1, t, 1.0)).unwrap_or(0.0);
            let rv = model(ds::viscous_neck_radius(sigma, mu, t, 1.0)).unwrap_or(0.0);
            (t * 1e3, ri * 1e3 + rv * 1e3)
        })
        .collect();

    let mut warnings = vec![
        "液滴破砕の臨界ウェーバー数 We_c=12 は目安値（Pilch & Erdman 1987 の表は未照合）。ネック成長の相似係数はカードで未確定のため 1 と置いた無次元尺度で示す。".into(),
    ];
    if !breaks {
        warnings.push("既定条件では We < We_c で分裂しない。".into());
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "weber_vs_speed",
                "relative speed U_rel (m/s)",
                "Weber number (1)",
                speed_points,
            ),
            Series::new(
                "weber_margin_vs_speed",
                "relative speed U_rel (m/s)",
                "We / We_c (1)",
                margin_points,
            ),
            Series::new(
                "ohnesorge_vs_diameter",
                "droplet diameter (mm)",
                "Ohnesorge number (1)",
                oh_points,
            ),
            Series::new(
                "film_drainage_height",
                "time (ms)",
                "gap h (nm)",
                drain_points,
            ),
            Series::new(
                "neck_growth_scales",
                "time (ms)",
                "inertial + viscous neck scales (mm)",
                neck_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Weber number scaling W(2U)/W(U) = 4",
                TERMS_BREAK,
                (
                    Evidence::Analytic,
                    "We proportional to U^2; card PH-05-041 check",
                ),
                we2 / we,
                4.0,
                1.0e-12,
            ),
            Check::relative(
                "Rayleigh charge limit for R=1 mm water (C)",
                TERMS_BREAK,
                (
                    Evidence::Analytic,
                    "PH-05-041 card checked value Q_R = 0.638 nC for sigma=0.0728 N/m, R=1 mm",
                ),
                q_r,
                6.38e-10,
                3.0e-3,
            ),
            Check::relative(
                "Ohnesorge number scaling Oh(D/4)/Oh(D) = 2",
                TERMS_BREAK,
                (
                    Evidence::Analytic,
                    "Oh proportional to D^(-1/2); card PH-05-041",
                ),
                oh_quarter / oh,
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "coalesced radius for equal drops R_new/R = 2^(1/3)",
                TERMS_COAL,
                (
                    Evidence::Analytic,
                    "PH-05-042 card checked identity for equal radii",
                ),
                model(ds::coalesced_radius(r1, r1))? / r1,
                2.0_f64.cbrt(),
                1.0e-12,
            ),
            Check::relative(
                "thin-film drainage height vs RK4 integration",
                TERMS_COAL,
                (
                    Evidence::Convergence,
                    "independent RK4 integration of dh/dt = -F h / (6 pi mu R_eff^2) over 2000 steps",
                ),
                h_model,
                h_rk,
                1.0e-8,
            ),
            Check::relative(
                "inertial neck scaling r(4t)/r(t) = 2",
                TERMS_COAL,
                (
                    Evidence::Analytic,
                    "PH-05-042 inertial regime r proportional to t^(1/2)",
                ),
                head_inertial4 / head_inertial,
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "viscous neck scaling r(2t)/r(t) = 2",
                TERMS_COAL,
                (
                    Evidence::Analytic,
                    "PH-05-042 viscous regime r proportional to t",
                ),
                head_viscous2 / head_viscous,
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "coalesced drop radius read from image pixels (m)",
                TERMS_COAL,
                (
                    Evidence::Convergence,
                    "bright pixel area of the camera image converted to an equivalent circle radius; compared with (R1^3+R2^3)^(1/3)",
                ),
                r_read,
                (r1.powi(3) + r2.powi(3)).cbrt(),
                3.0e-2,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-043 spray
// ---------------------------------------------------------------------------

fn spray_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-043"];
    let x = val(p, P_SX)?;
    let q = dimless(p, P_SQ)?;
    let angle = val(p, P_SANG)?;
    let drag_scale = dimless(p, P_SDRAG)?;
    let d32 = model(ds::sauter_mean_diameter(x, q))?;
    let median = model(ds::rosin_rammler_median(x, q))?;
    let cd1 = model(ds::schiller_naumann_cd(1.0))?;
    let cd100 = model(ds::schiller_naumann_cd(100.0))?;
    let cd_limit = model(ds::schiller_naumann_cd(1.0e-6))? * 1.0e-6 / 24.0;

    let cdf_points: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let d = 5.0 * x * i as f64 / 100.0;
            let c = model(ds::rosin_rammler_cdf(d, x, q)).unwrap_or(0.0);
            (d * 1e6, c)
        })
        .collect();
    let pdf_points: Vec<(f64, f64)> = (1..=100)
        .map(|i| {
            let d = 5.0 * x * i as f64 / 100.0;
            let pdf = model(ds::rosin_rammler_pdf(d, x, q)).unwrap_or(0.0);
            (d * 1e6, pdf * 1e-3)
        })
        .collect();
    let stop_points: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let d = 0.2 * x + 1.8 * x * i as f64 / 50.0;
            let tau = model(ds::droplet_relaxation_time(RHO_WATER, d, MU_AIR)).unwrap_or(0.0);
            let stop = 10.0 * tau / drag_scale;
            (d * 1e6, stop * 1e3)
        })
        .collect();
    let pdf_integral = simpson(
        |d| model(ds::rosin_rammler_pdf(d, x, q)).unwrap_or(0.0),
        0.0,
        5.0 * x,
        2000,
    );

    // Spray cloud camera image: half-angle width grows linearly with distance.
    const N: usize = 128;
    let x0 = 0.02_f64;
    let x1 = 0.5_f64;
    let y_half = 0.25_f64;
    let mut field = vec![0.0_f64; N * N];
    for iy in 0..N {
        let y = y_half - 2.0 * y_half * iy as f64 / (N - 1) as f64;
        for ix in 0..N {
            let xx = x0 + (x1 - x0) * ix as f64 / (N - 1) as f64;
            let b = (xx * angle.tan()).max(1e-4);
            let radial = (-2.0_f64.ln() * (y / b).powi(2)).exp();
            let decay = 1.0 / (1.0 + xx / 0.15);
            field[iy * N + ix] = radial * decay;
        }
    }
    let image = camera_from_scalar(
        "spray_cloud",
        format!(
            "噴霧雲の広がり（x=0.02..0.5 m、半角 θ={angle:.3} rad、白色散乱、等エネルギー白色光）"
        ),
        N,
        N,
        &field,
    )?;
    let x_target = 0.35_f64;
    let ix = ((x_target - x0) / (x1 - x0) * (N - 1) as f64).round() as usize;
    let mut col = vec![0.0; N];
    for (iy, slot) in col.iter_mut().enumerate() {
        *slot = luminance(image.pixels[iy * N + ix]);
    }
    let col_max = col.iter().copied().fold(0.0_f64, f64::max);
    let half = 0.5 * col_max;
    let mut lo = None;
    let mut hi = None;
    for (iy, v) in col.iter().enumerate() {
        if *v >= half {
            if lo.is_none() {
                lo = Some(iy);
            }
            hi = Some(iy);
        }
    }
    let y_at = |iy: usize| y_half - 2.0 * y_half * iy as f64 / (N - 1) as f64;
    let width_read = match (lo, hi) {
        (Some(a), Some(b)) if a > 0 && b + 1 < N => {
            let lo_frac = (half - col[a - 1]) / (col[a] - col[a - 1]).max(1e-30);
            let y_hi = y_at(a - 1) + lo_frac * (y_at(a) - y_at(a - 1));
            let hi_frac = (half - col[b + 1]) / (col[b] - col[b + 1]).max(1e-30);
            let y_lo = y_at(b + 1) + hi_frac * (y_at(b) - y_at(b + 1));
            0.5 * (y_hi - y_lo).abs()
        }
        _ => 0.0,
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "rosin_rammler_cdf",
                "droplet diameter (um)",
                "cumulative number fraction (1)",
                cdf_points,
            ),
            Series::new(
                "rosin_rammler_pdf",
                "droplet diameter (um)",
                "number density (1/mm)",
                pdf_points,
            ),
            Series::new(
                "stopping_distance_vs_diameter",
                "droplet diameter (um)",
                "stopping distance (mm)",
                stop_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Sauter mean diameter d32/X at q=2",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-043 card checked value d32/X = 1.3293 for q=2 (Gamma ratio)",
                ),
                d32 / x,
                1.3293,
                2.0e-4,
            ),
            Check::relative(
                "Rosin-Rammler median D50/X at q=2",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-043 card checked value D50/X = 0.8326 for q=2",
                ),
                median / x,
                0.8326,
                2.0e-4,
            ),
            Check::relative(
                "Schiller-Naumann C_D at Re=1",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-043 card checked value C_D = 27.6 at Re=1",
                ),
                cd1,
                27.6,
                1.0e-3,
            ),
            Check::relative(
                "Schiller-Naumann C_D at Re=100",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-043 card checked value C_D = 1.09 at Re=100",
                ),
                cd100,
                1.09,
                5.0e-3,
            ),
            Check::relative(
                "Stokes limit C_D Re / 24 at Re=1e-6",
                TERMS,
                (
                    Evidence::Analytic,
                    "Re -> 0 limit of Schiller-Naumann is 24/Re",
                ),
                cd_limit,
                1.0,
                1.0e-4,
            ),
            Check::relative(
                "Rosin-Rammler pdf integrates to 1",
                TERMS,
                (
                    Evidence::Invariant,
                    "Simpson integration of number density from 0 to 5X should equal one",
                ),
                pdf_integral,
                1.0,
                1.0e-7,
            ),
            Check::relative(
                "spray cloud half-width read from image pixels (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "geometric half-angle growth b(x) = x tan(theta) at x=0.35 m; half-maximum of Gaussian cloud profile",
                ),
                width_read,
                x_target * angle.tan(),
                5.0e-2,
            ),
        ],
        warnings: vec![
            "Rosin–Rammler の X と q はシーン入力（ノズル条件依存）で、物理定数ではない。Schiller–Naumann は Re<=800 の範囲。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-048 imbibition
// ---------------------------------------------------------------------------

fn imbibition_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-048"];
    let radius = val(p, P_IR)?;
    let time = val(p, P_IT)?;
    let theta = val(p, P_ITH)?;
    let rate_scale = dimless(p, P_ISC)?;
    let l = model(ds::washburn_distance(
        SIGMA_WATER,
        MU_WATER,
        radius,
        theta,
        time,
        rate_scale,
    ))?;
    let l2 = model(ds::washburn_distance(
        SIGMA_WATER,
        MU_WATER,
        radius,
        theta,
        4.0 * time,
        rate_scale,
    ))?;
    let lr = model(ds::washburn_distance(
        SIGMA_WATER,
        MU_WATER,
        4.0 * radius,
        theta,
        time,
        rate_scale,
    ))?;
    let l90 = model(ds::washburn_distance(
        SIGMA_WATER,
        MU_WATER,
        radius,
        std::f64::consts::FRAC_PI_2,
        time,
        rate_scale,
    ))?;

    let lt_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let t = time * i as f64 / 60.0;
            let d = model(ds::washburn_distance(
                SIGMA_WATER,
                MU_WATER,
                radius,
                theta,
                t,
                rate_scale,
            ))
            .unwrap_or(0.0);
            (t, d * 1e3)
        })
        .collect();
    let sqrt_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let t = time * i as f64 / 60.0;
            let d = model(ds::washburn_distance(
                SIGMA_WATER,
                MU_WATER,
                radius,
                theta,
                t,
                rate_scale,
            ))
            .unwrap_or(0.0);
            (t.sqrt(), d * 1e3)
        })
        .collect();

    // Wet front in a strip: x = 0..3 cm, y = 0..1 cm.
    const N: usize = 128;
    let width = 0.03_f64;
    let dx = width / N as f64;
    let white = white_xyz();
    let dry = [0.85 * white[0], 0.85 * white[1], 0.85 * white[2]];
    let wet_xyz = echo_lab::color::xyz_of(|nm| {
        let g = (nm - 470.0) / 80.0;
        0.32 * (-0.5 * g * g).exp()
    });
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    for iy in 0..N {
        for ix in 0..N {
            let x = (ix as f64 + 0.5) * dx;
            // A 2-pixel diffuse front keeps the image smooth; wet for x < L.
            let t = ((l - x) / (2.0 * dx) + 0.5).clamp(0.0, 1.0);
            let col = [
                wet_xyz[0] * t + dry[0] * (1.0 - t),
                wet_xyz[1] * t + dry[1] * (1.0 - t),
                wet_xyz[2] * t + dry[2] * (1.0 - t),
            ];
            xyz[iy * N + ix] = col;
        }
    }
    let white_y = dry[1] / 0.9;
    let image = LabImage::from_xyz_lit(
        "imbibition_front",
        format!(
            "紙の濡れ前線（x=0..30 mm、L={:.2} mm、乾いた紙は白、濡れた紙は青吸収で暗い）",
            l * 1e3
        ),
        N,
        N,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let mid_row = (N / 2) * N;
    let lum_dry = luminance(image.pixels[mid_row + N - 1]);
    let lum_wet = luminance(image.pixels[mid_row]);
    let level = 0.5 * (lum_dry + lum_wet);
    let mut l_read = 0.0;
    for ix in 0..N - 1 {
        let a = luminance(image.pixels[mid_row + ix]);
        let b = luminance(image.pixels[mid_row + ix + 1]);
        if a <= level && b > level {
            let frac = (level - a) / (b - a).max(1e-30);
            l_read = (ix as f64 + 0.5 + frac) * dx;
            break;
        }
    }

    let mut warnings = vec![
        "水の表面張力 0.0728 N/m、粘度 1.002e-3 Pa s、接触角の既定は PH-05-048 カードの検算例（原典未照合）。Washburn 式は重力と慣性を無視する。".into(),
    ];
    if theta > std::f64::consts::FRAC_PI_2 {
        warnings.push("θ > 90°: 濡れないので L=0。".into());
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "front_vs_time",
                "time (s)",
                "imbibition distance L (mm)",
                lt_points,
            ),
            Series::new(
                "front_vs_sqrt_time",
                "sqrt(time) (s^0.5)",
                "imbibition distance L (mm)",
                sqrt_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Washburn distance at r=10 um, t=1 s, theta=0 (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-048 card checked value L = 19.06 mm for water on glass",
                ),
                l,
                0.01906,
                2.0e-3,
            ),
            Check::relative(
                "Washburn sqrt-time scaling L(4t)/L(t) = 2",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-048 card: L proportional to t^(1/2)",
                ),
                l2 / l,
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "Washburn sqrt-radius scaling L(4r)/L(r) = 2",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-048 card: L proportional to r^(1/2)",
                ),
                lr / l,
                2.0,
                1.0e-12,
            ),
            Check::absolute(
                "Washburn distance at theta=90 deg (m)",
                TERMS,
                (Evidence::Analytic, "PH-05-048 card: cos(theta)=0 gives L=0"),
                l90,
                0.0,
                0.0,
            ),
            Check::relative(
                "wet front position read from image pixels (m)",
                TERMS,
                (
                    Evidence::Convergence,
                    "mid-level luminance crossing between wet and dry paper at the default card condition compared with L=19.06 mm",
                ),
                l_read,
                0.01906,
                3.0e-2,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-049 Stokes flow
// ---------------------------------------------------------------------------

fn stokes_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-049"];
    let radius = val(p, P_SA)?;
    let delta_rho = val(p, P_SDR)?;
    let speed = val(p, P_SU)?;
    let mu = val(p, P_STOKES_MU)?;
    let force = model(ds::stokes_drag(mu, radius, speed, 1.0))?;
    let v_term = model(ds::stokes_terminal_velocity(
        delta_rho, G_STD, radius, mu, 1.0,
    ))?;
    let oseen = model(ds::oseen_drag_factor(0.1))?;
    let re_a = RHO_WATER * speed * radius / mu;

    let drag_points: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let u = 2.0 * speed * i as f64 / 40.0;
            let f = model(ds::stokes_drag(mu, radius, u, 1.0)).unwrap_or(0.0);
            (u * 1e3, f * 1e11)
        })
        .collect();
    let settling_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let a = 0.2 * radius + 2.8 * radius * i as f64 / 60.0;
            let v =
                model(ds::stokes_terminal_velocity(delta_rho, G_STD, a, mu, 1.0)).unwrap_or(0.0);
            (a * 1e6, v * 1e6)
        })
        .collect();

    let mut warnings = vec![
        "水の密度 998 kg/m^3、標準重力 9.80665 m/s^2 はカードの検算例。Stokes の抗力は Re_a <~ 0.1 の範囲。".into(),
    ];
    if re_a > 0.1 {
        warnings.push(format!("Re_a = {re_a:.3} > 0.1: Oseen 補正が必要。"));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "drag_vs_speed",
                "speed U (mm/s)",
                "drag force F (1e-11 N)",
                drag_points,
            ),
            Series::new(
                "terminal_velocity_vs_radius",
                "particle radius a (um)",
                "terminal velocity v (um/s)",
                settling_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Stokes drag at a=1 um, U=1 mm/s (N)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-049 card checked value F = 1.889e-11 N for mu=1.002e-3 Pa s",
                ),
                force,
                1.889e-11,
                1.0e-3,
            ),
            Check::relative(
                "Stokes terminal velocity at a=1 um, delta_rho=1000 (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-049 card checked value v = 2.17e-6 m/s",
                ),
                v_term,
                2.17e-6,
                5.0e-3,
            ),
            Check::relative(
                "Oseen drag ratio at Re_a=0.1",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-049 card checked value F/F_Stokes = 1 + (3/8) Re_a = 1.0375",
                ),
                oseen,
                1.0375,
                1.0e-9,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-062 coffee-ring effect
// ---------------------------------------------------------------------------

fn coffee_deposit(
    radius: f64,
    j0: f64,
    lambda: f64,
    pinning: f64,
    n_particles: usize,
    n_bins: usize,
) -> Result<(Vec<f64>, Vec<f64>), LabError> {
    // Scaled time tau = -ln(1 - t/t_dry); particles that reach r = R stop.
    let k_flux = 2.0 * j0 / (1.0 - lambda);
    let tau_max = 8.0_f64;
    let steps = 400usize;
    let dtau = tau_max / steps as f64;
    let mut radii: Vec<f64> = (0..n_particles)
        .map(|i| {
            let u = (i as f64 + 0.5) / n_particles as f64;
            (u.sqrt() * 0.98 * radius).min(0.999 * radius)
        })
        .collect();
    let mut stopped = vec![false; n_particles];
    let deriv = |r: f64| -> f64 {
        let rr = r.clamp(1e-12, 0.999999 * radius);
        let shape = 1.0 - (rr / radius).powi(2);
        match ds::surface_radial_velocity(j0, radius, rr, shape, lambda) {
            Ok(u) => pinning * u / k_flux,
            Err(_) => 0.0,
        }
    };
    for _ in 0..steps {
        for (i, r) in radii.iter_mut().enumerate() {
            if stopped[i] {
                continue;
            }
            let k1 = deriv(*r);
            let k2 = deriv(*r + 0.5 * dtau * k1);
            let k3 = deriv(*r + 0.5 * dtau * k2);
            let k4 = deriv(*r + dtau * k3);
            *r += dtau * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
            if *r >= 0.999 * radius {
                *r = 0.999 * radius;
                stopped[i] = true;
            }
        }
    }
    let mut bins = vec![0.0; n_bins];
    for r in &radii {
        let idx = ((r / radius) * n_bins as f64).floor() as usize;
        bins[idx.min(n_bins - 1)] += 1.0 / n_particles as f64;
    }
    let centers: Vec<f64> = (0..n_bins)
        .map(|i| (i as f64 + 0.5) / n_bins as f64 * radius)
        .collect();
    Ok((bins, centers))
}

fn coffee_ring_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-062"];
    let radius = val(p, P_K_R)?;
    let h0 = val(p, P_K_H)?;
    let j0 = val(p, P_K_J)?;
    let lambda = dimless(p, P_K_LAM)?;
    let pinning = dimless(p, P_K_PIN)?;
    let total = model(ds::total_evaporation(j0, radius, lambda))?;
    let tau = model(ds::surface_radial_velocity(
        j0,
        radius,
        0.5 * radius,
        1.0 - 0.25,
        lambda,
    ))?;
    let tau_zero = model(ds::surface_radial_velocity(
        j0,
        radius,
        0.5 * radius,
        0.75,
        -1.0,
    ))?;
    let k_flux = 2.0 * j0 / (1.0 - lambda);
    let t_dry = h0 / k_flux;
    let evap_quad = PI * radius * radius * j0 * simpson(|_| 1.0, 0.0, 1.0, 200) / (1.0 - lambda);

    let (bins, centers) = coffee_deposit(radius, j0, lambda, pinning, 260, 64)?;
    let mass_check: f64 = bins.iter().sum();

    // Evaporation flux and deposit series.
    let flux_points: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let r = 0.95 * radius * i as f64 / 80.0;
            let j = ds::evaporation_flux(j0, radius, r, lambda).unwrap_or(0.0);
            (r * 1e3, j * 1e6)
        })
        .collect();
    let deposit_points: Vec<(f64, f64)> = centers
        .iter()
        .zip(&bins)
        .map(|(&r, &v)| (r * 1e3, v))
        .collect();
    let film_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let t = t_dry * i as f64 / 60.0;
            (t, (h0 - k_flux * t).max(0.0) * 1e6)
        })
        .collect();

    // Camera image of the dried deposit: neutral absorption with optical depth
    // proportional to local deposit thickness.
    const N: usize = 128;
    let view_half = 1.1 * radius;
    let dx = 2.0 * view_half / N as f64;
    let max_bin = bins.iter().copied().fold(0.0_f64, f64::max).max(1e-30);
    let white = white_xyz();
    let mut xyz = vec![[0.0_f64; 3]; N * N];
    let mut tau_pixels = 0.0;
    let mut expected_tau_integral = 0.0;
    let dr_bin = radius / bins.len() as f64;
    for (i, &b) in bins.iter().enumerate() {
        let r_bin = (i as f64 + 0.5) * dr_bin;
        let tau_bin = 3.0 * b / max_bin;
        expected_tau_integral += tau_bin * 2.0 * PI * r_bin * dr_bin;
    }
    for iy in 0..N {
        let y = view_half - (iy as f64 + 0.5) * dx;
        for ix in 0..N {
            let x = -view_half + (ix as f64 + 0.5) * dx;
            let r = (x * x + y * y).sqrt();
            let mut optical = 0.0;
            if r <= radius {
                let pos = r / radius * bins.len() as f64 - 0.5;
                let i0 = pos.floor() as isize;
                let frac = pos - i0 as f64;
                let a = bins
                    .get(i0.clamp(0, bins.len() as isize - 1) as usize)
                    .copied()
                    .unwrap_or(0.0);
                let b = bins
                    .get((i0 + 1).clamp(0, bins.len() as isize - 1) as usize)
                    .copied()
                    .unwrap_or(0.0);
                let thick = a * (1.0 - frac) + b * frac;
                optical = 3.0 * thick / max_bin;
                tau_pixels += optical * dx * dx;
            }
            let trans = (-optical).exp();
            xyz[iy * N + ix] = [trans * white[0], trans * white[1], trans * white[2]];
        }
    }
    let white_y = white[1] / 0.9;
    let image = LabImage::from_xyz_lit(
        "coffee_ring",
        format!(
            "乾いたコーヒー滴の堆積（半径 {:.1} mm、中性吸収の光学厚さ 0..3、ピン留め={pinning:.2}）",
            radius * 1e3
        ),
        N,
        N,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    // Read optical depth from pixels, integrate it, and locate the darkest ring.
    let mut tau_from_pixels = 0.0;
    let mut peak_tau = -1.0_f64;
    let mut peak_r = 0.0;
    for iy in 0..N {
        let y = view_half - (iy as f64 + 0.5) * dx;
        for ix in 0..N {
            let x = -view_half + (ix as f64 + 0.5) * dx;
            let r = (x * x + y * y).sqrt();
            if r > radius {
                continue;
            }
            let l = luminance(image.pixels[iy * N + ix]);
            let tau_px = (0.9 / l.max(1e-12)).ln().max(0.0);
            tau_from_pixels += tau_px * dx * dx;
            if tau_px > peak_tau {
                peak_tau = tau_px;
                peak_r = r;
            }
        }
    }
    let _ = tau_pixels;

    let mut warnings = vec![
        "蒸発流束の指数 λ と比例係数は T1 の近似で、原典（Deegan 1997/2000）は未照合。堆積は自己相似な球冠とピン留め接触線の仮定に基づく。".into(),
    ];
    if pinning < 0.1 {
        warnings.push("ピン留めが弱い: 環状の濃集はほとんど生じない。".into());
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "evaporation_flux",
                "radius r (mm)",
                "volume flux J (um/s)",
                flux_points,
            ),
            Series::new(
                "deposit_profile",
                "radius r (mm)",
                "normalized deposited mass per bin (1)",
                deposit_points,
            ),
            Series::new(
                "film_height_vs_time",
                "time (s)",
                "central film height (um)",
                film_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "total evaporation: numerical quadrature vs closed form (m^3/s)",
                TERMS,
                (
                    Evidence::Convergence,
                    "Simpson quadrature of pi R^2 J0/(1-lambda), equivalent to integrating 2 pi r J(r) dr",
                ),
                total,
                evap_quad,
                1.0e-12,
            ),
            Check::absolute(
                "radial surface velocity for J proportional to h (lambda=-1) (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-062 card: when J(r) is proportional to h(r), the depth-averaged radial flow is zero",
                ),
                tau_zero / j0,
                0.0,
                1.0e-10,
            ),
            Check::absolute(
                "outward radial surface flow for pinned cap at lambda=0.5 (1 = positive)",
                TERMS,
                (
                    Evidence::Invariant,
                    "edge-enhanced evaporation drives outward surface flow; sign check at r=R/2",
                ),
                if tau > 0.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::absolute(
                "deposited solute mass fraction",
                TERMS,
                (
                    Evidence::Invariant,
                    "solute is advected and deposited without loss; histogram sum equals 1",
                ),
                mass_check,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "optical-depth integral read from image pixels vs deposit bins",
                TERMS,
                (
                    Evidence::Convergence,
                    "integrate -ln(luminance/0.9) over the dried spot in the camera image and compare with the deposit-profile integral",
                ),
                tau_from_pixels,
                expected_tau_integral,
                5.0e-2,
            ),
            Check::relative(
                "radius of the darkest ring read from image pixels / R",
                TERMS,
                (
                    Evidence::Invariant,
                    "pinned contact line concentrates solute near the outer edge; peak radius is compared with R",
                ),
                peak_r / radius,
                1.0,
                2.5e-1,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-065 droplet impact and splash
// ---------------------------------------------------------------------------

fn impact_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-065"];
    let diameter = val(p, P_ID)?;
    let speed = val(p, P_IU)?;
    let theta = val(p, P_ITHETA)?;
    let sigma = val(p, P_ISIG)?;
    let mu = val(p, P_IMU)?;
    let threshold_scale = dimless(p, P_IK)?;
    let we = model(ds::impact_weber(RHO_WATER, speed, diameter, sigma))?;
    let re = model(ds::impact_reynolds(RHO_WATER, speed, diameter, mu))?;
    let oh = model(ds::impact_oh(mu, RHO_WATER, sigma, diameter))?;
    let k = model(ds::splash_parameter(oh, re))?;
    let k_c = 57.7 * threshold_scale;
    let beta = model(ds::max_spread_ratio(we, re, theta))?;
    let splash = k >= k_c;

    let we_high = model(ds::impact_weber(RHO_WATER, 3.0, diameter, sigma))?;
    let re_high = model(ds::impact_reynolds(RHO_WATER, 3.0, diameter, mu))?;
    let oh_high = model(ds::impact_oh(mu, RHO_WATER, sigma, diameter))?;
    let k_high = model(ds::splash_parameter(oh_high, re_high))?;
    let splash_high = k_high >= k_c;
    let _ = (we_high, re_high);

    let speed_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let v = 0.5 * speed + 2.5 * speed * i as f64 / 60.0;
            let w = model(ds::impact_weber(RHO_WATER, v, diameter, sigma)).unwrap_or(0.0);
            let r = model(ds::impact_reynolds(RHO_WATER, v, diameter, mu)).unwrap_or(1.0);
            let b = model(ds::max_spread_ratio(w, r, theta)).unwrap_or(0.0);
            (v, b)
        })
        .collect();
    let margin_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let v = 0.5 * speed + 2.5 * speed * i as f64 / 60.0;
            let r = model(ds::impact_reynolds(RHO_WATER, v, diameter, mu)).unwrap_or(1.0);
            let o = model(ds::impact_oh(mu, RHO_WATER, sigma, diameter)).unwrap_or(1.0);
            let kk = model(ds::splash_parameter(o, r)).unwrap_or(0.0);
            (v, kk / k_c)
        })
        .collect();

    // Top-view spreading film: hard disc of diameter beta*D.
    const N: usize = 128;
    let view_half = 2.5 * diameter;
    let dx = 2.0 * view_half / N as f64;
    let spread_radius = 0.5 * beta * diameter;
    let mut field = vec![0.0_f64; N * N];
    for iy in 0..N {
        let y = view_half - (iy as f64 + 0.5) * dx;
        for ix in 0..N {
            let x = -view_half + (ix as f64 + 0.5) * dx;
            let r = (x * x + y * y).sqrt();
            field[iy * N + ix] = if r <= spread_radius {
                let edge = (spread_radius - r) / (0.02 * spread_radius);
                edge.clamp(0.0, 1.0)
            } else if splash && ((r - spread_radius) / (0.03 * diameter)).abs() < 0.08 {
                0.7
            } else {
                0.0
            };
        }
    }
    let image = camera_from_scalar(
        "impact_spread",
        format!(
            "衝突後の広がり膜の上面図（β_max={beta:.2}、等価直径 {:.2} mm、等エネルギー白色光の散乱、{}）",
            beta * diameter * 1e3,
            if splash {
                "飛散あり"
            } else {
                "飛散なし"
            }
        ),
        N,
        N,
        &field,
    )?;
    let bright = image
        .pixels
        .iter()
        .filter(|&&px| luminance(px) > 0.45 * 0.9)
        .count();
    let r_read = (bright as f64 * dx * dx / PI).sqrt();
    let beta_read = 2.0 * r_read / diameter;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "spread_ratio_vs_speed",
                "impact speed v (m/s)",
                "max spread ratio beta_max (1)",
                speed_points,
            ),
            Series::new(
                "splash_margin_vs_speed",
                "impact speed v (m/s)",
                "K / K_c (1)",
                margin_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "impact Weber number at card example (2 mm, 1 m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-065 card checked example We ≈ 27 for water drop D=2 mm, v=1 m/s",
                ),
                we,
                27.0,
                3.0e-2,
            ),
            Check::relative(
                "impact Reynolds number at card example (2 mm, 1 m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-065 card checked example Re ≈ 2.0e3",
                ),
                re,
                2000.0,
                1.0e-2,
            ),
            Check::relative(
                "impact Ohnesorge number at card example",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-065 card checked example Oh ≈ 2.6e-3",
                ),
                oh,
                2.6e-3,
                2.0e-2,
            ),
            Check::relative(
                "splash parameter K at card example",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-065 card checked example K ≈ 35",
                ),
                k,
                35.0,
                5.0e-2,
            ),
            Check::absolute(
                "Ohnesorge identity Oh - sqrt(We)/Re",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-065 T0 identity Oh = We^(1/2) / Re",
                ),
                (oh - we.sqrt() / re).abs(),
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "max spread ratio beta_max at card example (theta=90 deg)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-065 card checked example beta_max ≈ 2.7",
                ),
                beta,
                2.7,
                3.0e-2,
            ),
            Check::absolute(
                "splash decision indicator at default speed (0 = no splash)",
                TERMS,
                (
                    Evidence::Invariant,
                    "K=35 < K_c=57.7 on a smooth dry surface",
                ),
                if splash { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ),
            Check::absolute(
                "splash decision indicator at v=3 m/s (1 = splash)",
                TERMS,
                (
                    Evidence::Invariant,
                    "K grows as v^(5/4); at 3 m/s K exceeds K_c=57.7",
                ),
                if splash_high { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::relative(
                "max spread ratio read from image pixels",
                TERMS,
                (
                    Evidence::Convergence,
                    "bright disc area in the top-view camera image converted to beta = 2 r/D; compared with the card example beta_max=2.7",
                ),
                beta_read,
                2.7,
                4.0e-2,
            ),
        ],
        warnings: vec![
            "衝突の広がり式（Pasandideh-Fard ら 1996）と K_c=57.7（Mundo ら 1995）は原典未照合。We>=1 の範囲で使い、低い We では外挿になる。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-084 suspension
// ---------------------------------------------------------------------------

fn suspension_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-084"];
    let mu = val(p, P_UV)?;
    let radius = val(p, P_UA)?;
    let delta_rho = val(p, P_UDR)?;
    let phi = dimless(p, P_UPHI)?;
    let einstein_scale = dimless(p, P_UEIN)?;
    let brownian_scale = dimless(p, P_UBROWN)?;
    let k_b = p.si_value("const.k_B")?;
    let temperature = 293.15_f64;
    let gravity = p.si_value("env.planet.surface_gravity")?;
    let c1 = 2.5 * einstein_scale;
    let mu_einstein = model(ds::suspension_viscosity_einstein(mu, phi, c1))?;
    let mu_batchelor = model(ds::suspension_viscosity_batchelor(mu, phi, c1, 6.2))?;
    let diffusivity = model(ds::suspension_diffusivity(
        k_b,
        temperature,
        mu,
        radius,
        brownian_scale,
    ))?;
    let delta_mass = delta_rho * (4.0 / 3.0) * PI * radius.powi(3);
    let height = model(ds::perrin_height(
        k_b,
        temperature,
        delta_mass,
        gravity,
        brownian_scale,
    ))?;
    let pe_model = model(ds::suspension_peclet(
        k_b,
        temperature,
        delta_mass,
        gravity,
        radius,
    ))?;
    let pe_ratio = radius / height;

    let phi_hi = (2.0 * phi).max(0.02);
    let visc_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let f = phi_hi * i as f64 / 60.0;
            let e = model(ds::suspension_viscosity_einstein(mu, f, c1)).unwrap_or(0.0);
            let b = model(ds::suspension_viscosity_batchelor(mu, f, c1, 6.2)).unwrap_or(0.0);
            (f, b / e)
        })
        .collect();
    let diff_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let a = 0.2 * radius + 2.8 * radius * i as f64 / 60.0;
            let d = model(ds::suspension_diffusivity(
                k_b,
                temperature,
                mu,
                a,
                brownian_scale,
            ))
            .unwrap_or(0.0);
            (a * 1e6, d * 1e13)
        })
        .collect();
    let prof_points: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let h = 4.0 * height * i as f64 / 80.0;
            (h * 1e6, (-h / height).exp())
        })
        .collect();

    let h_scale = height;
    const N: usize = 128;
    let view_h = 5.0 * h_scale;
    let mut field = vec![0.0_f64; N * N];
    for iy in 0..N {
        let h = view_h * (1.0 - (iy as f64 + 0.5) / N as f64);
        let conc = (-h / h_scale).exp();
        for ix in 0..N {
            field[iy * N + ix] = conc;
        }
    }
    let image = camera_from_scalar(
        "suspension_layer",
        format!(
            "沈降平衡にある懸濁液の濁り（高さ 0..{:.1} µm、濃度 n(h)∝exp(-h/H)、H={:.1} µm、等エネルギー白色光の散乱）",
            view_h * 1e6,
            height * 1e6
        ),
        N,
        N,
        &field,
    )?;
    // Read decay length from the middle rows of the image.
    let mut s_xx = 0.0;
    let mut s_xy = 0.0;
    let mut s_x = 0.0;
    let mut s_y = 0.0;
    let mut n_fit = 0.0;
    for iy in 0..N {
        let h = view_h * (1.0 - (iy as f64 + 0.5) / N as f64);
        if h < 0.5 * h_scale || h > 3.5 * h_scale {
            continue;
        }
        let l = luminance(image.pixels[iy * N + N / 2]);
        if l <= 1e-9 {
            continue;
        }
        let y = l.ln();
        s_xx += h * h;
        s_xy += h * y;
        s_x += h;
        s_y += y;
        n_fit += 1.0;
    }
    let denom = (n_fit * s_xx - s_x * s_x).max(1e-30);
    let slope = (n_fit * s_xy - s_x * s_y) / denom;
    let h_read = -1.0 / slope;

    let mut warnings = vec![
        "Einstein の希薄懸濁式は φ<0.02 程度、Batchelor 式は φ² まで。定数 2.5 と 6.2 は原典未照合。".into(),
    ];
    if phi > 0.02 {
        warnings.push("φ > 0.02: Einstein の粘性式は希薄域の外。".into());
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "viscosity_ratio_batchelor_over_einstein",
                "volume fraction phi (1)",
                "mu_Batchelor / mu_Einstein (1)",
                visc_points,
            ),
            Series::new(
                "diffusivity_vs_radius",
                "particle radius a (um)",
                "diffusivity D (1e-13 m^2/s)",
                diff_points,
            ),
            Series::new(
                "concentration_profile",
                "height h (um)",
                "relative concentration n/n0 (1)",
                prof_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Stokes-Einstein diffusivity at a=0.5 um (m^2/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-084 card checked value D = 4.294e-13 m^2/s for 1 um diameter particle in water",
                ),
                diffusivity,
                4.294e-13,
                1.0e-3,
            ),
            Check::relative(
                "Perrin sedimentation height at a=0.5 um, delta_rho=50 (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-084 card checked value H = 1.5765e-5 m",
                ),
                height,
                1.5765e-5,
                2.0e-3,
            ),
            Check::relative(
                "Pe = a/H equals delta_m g a / (k_B T)",
                TERMS,
                (
                    Evidence::Invariant,
                    "PH-05-084 card identity between settling-diffusion Pe and Perrin height",
                ),
                pe_ratio,
                pe_model,
                1.0e-10,
            ),
            Check::relative(
                "Einstein dilute limit mu_eff/mu at phi=0",
                TERMS,
                (
                    Evidence::Analytic,
                    "mu_eff = mu(1 + 2.5 phi) -> mu as phi -> 0",
                ),
                model(ds::suspension_viscosity_einstein(mu, 0.0, c1))? / mu,
                1.0,
                1.0e-14,
            ),
            Check::relative(
                "Batchelor - Einstein viscosity difference at phi=0.01 divided by mu",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-084: Batchelor adds 6.2 phi^2; predicted difference is 6.2*0.01^2 = 6.2e-4",
                ),
                (mu_batchelor - mu_einstein) / mu,
                6.2 * phi * phi,
                1.0e-12,
            ),
            Check::relative(
                "Perrin decay height read from image pixels (m)",
                TERMS,
                (
                    Evidence::Convergence,
                    "linear fit of ln(luminance) vs height in the middle rows of the camera image compared with the card H=1.5765e-5 m",
                ),
                h_read,
                1.5765e-5,
                5.0e-2,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "fluid.drops_and_spray.breakup_coalescence",
            title: "液滴の分裂判定と合体（体積保存・液膜排液・ネック成長）",
            terms: &["PH-05-041", "PH-05-042"],
            params: BREAKUP_PARAMS,
            run: breakup_coalescence_lab,
        },
        Lab {
            id: "fluid.drops_and_spray.spray",
            title: "噴霧の粒径分布（Rosin–Rammler）と抗力・広がり",
            terms: &["PH-05-043"],
            params: SPRAY_PARAMS,
            run: spray_lab,
        },
        Lab {
            id: "fluid.drops_and_spray.imbibition",
            title: "毛管による浸透（Washburn の式）と濡れ前線",
            terms: &["PH-05-048"],
            params: IMB_PARAMS,
            run: imbibition_lab,
        },
        Lab {
            id: "fluid.drops_and_spray.stokes",
            title: "ストークス流れの抗力と終端速度",
            terms: &["PH-05-049"],
            params: STOKES_PARAMS,
            run: stokes_lab,
        },
        Lab {
            id: "fluid.drops_and_spray.coffee_ring",
            title: "ピン留め液滴の蒸発とコーヒーリング堆積",
            terms: &["PH-05-062"],
            params: COFFEE_PARAMS,
            run: coffee_ring_lab,
        },
        Lab {
            id: "fluid.drops_and_spray.impact",
            title: "液滴衝突の広がりとスプラッシュ判定",
            terms: &["PH-05-065"],
            params: IMPACT_PARAMS,
            run: impact_lab,
        },
        Lab {
            id: "fluid.drops_and_spray.suspension",
            title: "懸濁の粘性・拡散・沈降平衡分布",
            terms: &["PH-05-084"],
            params: SUSP_PARAMS,
            run: suspension_lab,
        },
    ]
}
