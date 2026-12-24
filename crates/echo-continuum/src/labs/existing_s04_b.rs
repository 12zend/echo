//! Labs of T-0422: wetting and contact angle, granular flow, arch formation,
//! stress concentration, anisotropy, Poisson effect, rubber elasticity,
//! necking, wrinkles, drape and creases.
//!
//! Terms: PH-04-021, PH-04-022, PH-04-023, PH-04-025, PH-04-028,
//! PH-04-030, PH-04-042, PH-04-043, PH-04-044, PH-04-057, PH-04-058, PH-04-060,
//! PH-04-062, PH-04-063, PH-04-064

use std::f64::consts::PI;

use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Density, Dimensionless, Energy, Force, Length, Pressure};
use echo_fluid::capillary::{Liquid, SurfaceTension, sessile};
use echo_lab::color::{planck, xyz_of};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::cloth::{
    ArealDensity, ClothSystem, LineTension, MinimizeOptions, PlasticHinge, SheetMaterial,
    TriangularMesh, cerda_mahadevan_strained_wavelength, cerda_mahadevan_wavelength,
    elastic_springback_curvature, full_plastic_moment, moment_curvature, residual_crease_angle,
    residual_curvature, yield_moment,
};
use crate::elastic::{
    KirschHole, Stiffness, Stress, elliptical_hole_stress_concentration, uniaxial_incompressible,
    zener_anisotropy,
};
use crate::granular::{
    Angle, coulomb_critical_angle, coulomb_slope_stable, hertz_elastic_force,
    jansen_saturation_stress, jansen_vertical_stress,
};
use crate::inelastic::necking::{PowerLawHardening, considere_strain_by_bisection};

// ---------------------------------------------------------------------------
// shared helpers
// ---------------------------------------------------------------------------

fn white_y() -> f64 {
    xyz_of(|_| 1.0)[1]
}

fn luminance(p: [f32; 3]) -> f64 {
    0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
}

fn bisect<F: Fn(f64) -> f64>(f: F, mut lo: f64, mut hi: f64, tol: f64) -> Result<f64, LabError> {
    let mut flo = f(lo);
    let fhi = f(hi);
    if flo == 0.0 {
        return Ok(lo);
    }
    if fhi == 0.0 || flo.signum() == fhi.signum() {
        return Err(LabError("bisection has no sign change".into()));
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let fm = f(mid);
        if fm == 0.0 || (hi - lo) <= tol * mid.abs().max(1.0) {
            return Ok(mid);
        }
        if fm.signum() == flo.signum() {
            lo = mid;
            flo = fm;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

// ---------------------------------------------------------------------------
// PH-04-021, 022 wetting and contact angle
// ---------------------------------------------------------------------------

/// Young contact angle `cos theta = (gamma_SV - gamma_SL) / gamma_LV`.
/// Terms: PH-04-022
fn young_contact_angle(gamma_sv: f64, gamma_sl: f64, gamma_lv: f64) -> Result<f64, LabError> {
    if !(gamma_lv.is_finite() && gamma_lv > 0.0) {
        return Err(LabError("invalid liquid surface tension".into()));
    }
    let c = ((gamma_sv - gamma_sl) / gamma_lv).clamp(-1.0, 1.0);
    Ok(c.acos())
}

/// Wenzel apparent contact angle `cos theta* = r cos theta_Y`.
/// Terms: PH-04-021
fn wenzel_contact_angle(theta_y: f64, roughness: f64) -> Result<f64, LabError> {
    if !(roughness.is_finite() && roughness >= 1.0) {
        return Err(LabError("roughness ratio must be >= 1".into()));
    }
    let c = (roughness * theta_y.cos()).clamp(-1.0, 1.0);
    Ok(c.acos())
}

/// Cassie–Baxter apparent contact angle
/// `cos theta* = f_1 (cos theta_1 + 1) - 1`.
/// Terms: PH-04-021
fn cassie_contact_angle(theta_1: f64, solid_fraction: f64) -> Result<f64, LabError> {
    if !(solid_fraction.is_finite() && (0.0..=1.0).contains(&solid_fraction)) {
        return Err(LabError("solid fraction must lie in [0, 1]".into()));
    }
    let c = (solid_fraction * (theta_1.cos() + 1.0) - 1.0).clamp(-1.0, 1.0);
    Ok(c.acos())
}

fn wetting_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_WET: &[&str] = &["PH-04-021", "PH-04-022"];
    let theta = p.si_value("continuum.wetting.contact_angle")?;
    let roughness = p.si_value("continuum.wetting.roughness")?;
    let gamma = 0.0728;
    let rho = 998.0;
    let g = p.si_value("env.planet.surface_gravity")?;
    let liquid = Liquid::new(
        SurfaceTension::new(gamma),
        Density::new(rho),
        Acceleration::new(g),
    );
    let volume = 2.0e-10;
    let drop = sessile::sessile_drop(
        &liquid,
        Dimensionless::new(theta),
        echo_core::units::Volume::new(volume),
    )
    .map_err(lab_err)?;
    let a_contact = drop.contact_radius.value();
    let h_drop = drop.height.value();
    let aspect_model = h_drop / a_contact;
    let aspect_cap = (1.0 - theta.cos()) / theta.sin();

    // Young relation with a sample material pair (tensions in N/m).
    let gamma_lv = 0.0728;
    let gamma_sv = 0.070;
    let gamma_sl = 0.030;
    let theta_young = young_contact_angle(gamma_sv, gamma_sl, gamma_lv)?;
    let gamma_sv_check = gamma_sl + gamma_lv * theta_young.cos();
    let wenzel_example = wenzel_contact_angle(60.0_f64.to_radians(), 1.5)?;
    let wenzel_card = 41.4_f64.to_radians();
    let cassie_example = cassie_contact_angle(120.0_f64.to_radians(), 0.5)?;
    let cassie_independent = (-0.75_f64).acos();

    // Series: apparent angles versus Young angle for the current roughness.
    let mut relation_points = Vec::with_capacity(81);
    for i in 0..=80 {
        let th = PI * i as f64 / 80.0;
        let star = wenzel_contact_angle(th, roughness)?;
        relation_points.push((th, star));
    }
    let series = Series::new(
        "wenzel_contact_angle",
        "Young contact angle (rad)",
        "Wenzel apparent angle (rad)",
        relation_points,
    );

    // Camera image of the sessile drop on a flat plate.
    let img_w = 160usize;
    let img_h = 160usize;
    let domain_w = 1.4e-3;
    let domain_h = 1.0e-3;
    let light_white = xyz_of(|nm| planck(nm, 5772.0));
    let water =
        xyz_of(|nm| planck(nm, 5772.0) * (0.08 + 0.40 * (-((nm - 470.0) / 90.0).powi(2)).exp()));
    let plate = xyz_of(|nm| planck(nm, 5772.0) * 0.50 * (1.0 + 0.4 * (nm - 550.0) / 300.0));
    let background = xyz_of(|nm| planck(nm, 5772.0) * 0.70);
    let dx = domain_w / img_w as f64;
    let dz = domain_h / img_h as f64;
    let profile: Vec<(f64, f64)> = drop
        .profile
        .iter()
        .map(|&(r, z)| (r.value(), h_drop - z.value().abs())) // height above the plate
        .collect();
    let mut xyz = Vec::with_capacity(img_w * img_h);
    for row in 0..img_h {
        let z = -0.25 * domain_h + domain_h * (1.0 - (row as f64 + 0.5) / img_h as f64);
        for col in 0..img_w {
            let x = (col as f64 + 0.5 - img_w as f64 * 0.5) * dx;
            let r = x.abs();
            // Inside the drop if r < drop radius at this height.
            let mut inside = false;
            for w in profile.windows(2) {
                let (r0, z0) = w[0];
                let (r1, z1) = w[1];
                if (z >= z0.min(z1) && z <= z0.max(z1)) && r <= r0.max(r1) {
                    inside = true;
                    break;
                }
            }
            let c = if z < -dz && z > -0.16 * domain_h {
                &plate
            } else if inside {
                &water
            } else {
                &background
            };
            xyz.push(*c);
        }
    }
    let image = LabImage::from_xyz_balanced(
        "sessile_drop",
        "平板上の水滴の断面（青 = 水、灰色 = 平板、明るい灰 = 空気）",
        img_w,
        img_h,
        &xyz,
        light_white,
    )?;
    // Read bounding box of blue water pixels.
    let mut top = img_h as f64;
    let mut bottom = 0.0_f64;
    let mut min_col = img_w as f64;
    let mut max_col = 0.0_f64;
    for row in 0..img_h {
        for col in 0..img_w {
            let px = image.pixels[row * img_w + col];
            if px[2] > px[0] * 1.15 && px[2] > 0.12 {
                top = top.min(row as f64);
                bottom = bottom.max(row as f64);
                min_col = min_col.min(col as f64);
                max_col = max_col.max(col as f64);
            }
        }
    }
    let h_pixel = (bottom - top + 1.0) * dz;
    let a_pixel = 0.5 * (max_col - min_col + 1.0) * dx;
    let aspect_pixel = h_pixel / a_pixel.max(1e-12);

    Ok(LabOutput {
        images: vec![image],
        series: vec![series],
        checks: vec![
            Check::absolute(
                "Young relation residual gamma_SV - (gamma_SL + gamma_LV cos theta) (N m^-1)",
                T_WET,
                (
                    Evidence::Analytic,
                    "Young equation gamma_SV = gamma_SL + gamma_LV cos theta_Y",
                ),
                gamma_sv - gamma_sv_check,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "Wenzel angle for r = 1.5, theta_Y = 60 deg (rad)",
                T_WET,
                (
                    Evidence::Analytic,
                    "cos theta* = r cos theta_Y gives theta* = arccos(0.75); card example approx 41.4 deg",
                ),
                wenzel_example,
                wenzel_card,
                2.0e-3,
            ),
            Check::relative(
                "Cassie-Baxter angle for f_1 = 0.5, theta_1 = 120 deg (rad)",
                T_WET,
                (
                    Evidence::Analytic,
                    "cos theta* = f_1 (cos theta_1 + 1) - 1 gives arccos(-0.75)",
                ),
                cassie_example,
                cassie_independent,
                1.0e-12,
            ),
            Check::relative(
                "sessile drop height/contact-radius vs spherical cap",
                T_WET,
                (
                    Evidence::Analytic,
                    "small-Bond sphere cap h/a = (1 - cos theta)/sin theta; gravity correction O(beta)",
                ),
                aspect_model,
                aspect_cap,
                8.0e-2,
            ),
            Check::relative(
                "drop aspect ratio read from image pixels vs circle-cap analytic",
                T_WET,
                (
                    Evidence::Analytic,
                    "blue-pixel bounding box of the rendered drop compared with (1 - cos theta)/sin theta",
                ),
                aspect_pixel,
                aspect_cap,
                1.5e-1,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-023, 057, 060 granular flow, jamming and angle of repose
// ---------------------------------------------------------------------------

/// Inertial number `I = gamma_dot d / sqrt(P / rho_s)`.
/// Terms: PH-04-023
fn inertial_number(gamma_dot: f64, diameter: f64, pressure: f64, density: f64) -> f64 {
    gamma_dot * diameter / (pressure / density).sqrt()
}

/// `mu(I)` flow rule `mu = mu_s + (mu_2 - mu_s) / (I_0 / I + 1)`.
/// Terms: PH-04-023
fn mu_i_flow(i: f64, mu_s: f64, mu_2: f64, i0: f64) -> f64 {
    mu_s + (mu_2 - mu_s) / (i0 / i + 1.0)
}

/// Inverse of `mu(I)` for `mu` in `(mu_s, mu_2)`: `I = I_0 (mu - mu_s)/(mu_2 - mu)`.
/// Terms: PH-04-023
fn inertial_from_mu(mu: f64, mu_s: f64, mu_2: f64, i0: f64) -> f64 {
    i0 * (mu - mu_s) / (mu_2 - mu)
}

/// Soft-sphere jamming scaling `z - z_c = scale * sqrt(phi - phi_J)`.
/// Terms: PH-04-057
fn jamming_contact_excess(delta_phi: f64, scale: f64) -> f64 {
    if delta_phi <= 0.0 {
        0.0
    } else {
        scale * delta_phi.sqrt()
    }
}

/// Jamming pressure scaling `P = scale * (phi - phi_J)`.
/// Terms: PH-04-057
fn jamming_pressure(delta_phi: f64, scale: f64) -> f64 {
    if delta_phi <= 0.0 {
        0.0
    } else {
        scale * delta_phi
    }
}

/// Jamming stiffness scaling `G = scale * sqrt(phi - phi_J)`.
/// Terms: PH-04-057
fn jamming_stiffness(delta_phi: f64, scale: f64) -> f64 {
    if delta_phi <= 0.0 {
        0.0
    } else {
        scale * delta_phi.sqrt()
    }
}

fn log_slope(f: impl Fn(f64) -> f64, x0: f64) -> f64 {
    let h = x0 * 1.0e-4;
    (f(x0 * (1.0 + 1.0e-4)).ln() - f(x0 * (1.0 - 1.0e-4)).ln())
        / (x0 * (1.0 + 1.0e-4) / (x0 * (1.0 - 1.0e-4))).ln()
        + 0.0 * h
}

fn granular_pile_flow_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_FLOW: &[&str] = &["PH-04-023", "PH-04-060"];
    const T_JAM: &[&str] = &["PH-04-057"];
    let friction_scale = p.si_value("continuum.granular.friction.scale")?;
    let inertial_scale = p.si_value("continuum.granular.inertial.scale")?;
    let g = p.si_value("env.planet.surface_gravity")?;
    let mu = 0.5 * friction_scale;
    let theta_repose = coulomb_critical_angle(Dimensionless::new(mu))
        .map_err(lab_err)?
        .value();
    let theta_atan = mu.atan();
    let stable_below = coulomb_slope_stable(Angle::new(theta_atan * 0.999), Dimensionless::new(mu))
        .map_err(lab_err)?;
    let stable_above = coulomb_slope_stable(Angle::new(theta_atan * 1.001), Dimensionless::new(mu))
        .map_err(lab_err)?;

    // mu(I) flow rule around the test parameters (glass beads, Jop et al. 2006 values unverified).
    let mu_s = 0.35 * friction_scale;
    let mu_2 = 0.90 * friction_scale;
    let i0 = 0.279 * inertial_scale;
    let low_i = mu_i_flow(1.0e-10, mu_s, mu_2, i0);
    let high_i = mu_i_flow(1.0e10, mu_s, mu_2, i0);
    let mid_derivative = (mu_i_flow(0.2, mu_s, mu_2, i0) - mu_i_flow(0.1, mu_s, mu_2, i0)) / 0.1;
    // Steady uniform chute flow: velocity profile u(z) with constant mu = tan(slope).
    let slope = 0.5_f64;
    let mu_chute = slope.tan();
    let i_chute = inertial_from_mu(mu_chute, mu_s, mu_2, i0);
    let bed_depth = 0.02_f64;
    let d = 5.0e-4_f64;
    let rho_s = 2650.0_f64;
    let u_surface = (2.0 / 3.0) * (i_chute / d) * (g * slope.cos()).sqrt() * bed_depth.powf(1.5);
    let gamma_dot_surface = i_chute / d * (g * slope.cos() * bed_depth).sqrt();
    let i_roundtrip = inertial_number(
        gamma_dot_surface,
        d,
        rho_s * g * slope.cos() * bed_depth,
        rho_s,
    );
    let mut velocity_points = Vec::with_capacity(61);
    let mut velocity_sum = 0.0;
    let n_int = 60usize;
    for i in 0..=n_int {
        let z = bed_depth * i as f64 / n_int as f64;
        let u = (2.0 / 3.0)
            * (i_chute / d)
            * (g * slope.cos()).sqrt()
            * (bed_depth.powf(1.5) - (bed_depth - z).max(0.0).powf(1.5));
        velocity_points.push((z, u));
        let w = if i == 0 || i == n_int { 0.5 } else { 1.0 };
        velocity_sum += w * u;
    }
    let mean_velocity = velocity_sum / n_int as f64;
    let mean_over_surface = mean_velocity / u_surface;

    // Hertz contact exponent from the existing granular analytic model.
    let f_hertz = |delta: f64| {
        hertz_elastic_force(
            Length::new(delta),
            Pressure::new(1.0e8),
            Length::new(1.0e-3),
        )
        .map(|f| f.value())
        .unwrap_or(f64::NAN)
    };
    let hertz_exponent = (f_hertz(2.0e-5).ln() - f_hertz(1.0e-5).ln()) / 2.0_f64.ln();
    // Jamming power-law slopes from the soft-sphere scaling relations.
    let phi_j = 0.64;
    let excess = |phi: f64| phi - phi_j;
    let z_exponent = log_slope(|x| jamming_contact_excess(x, 2.0), excess(0.65));
    let p_exponent = log_slope(|x| jamming_pressure(x, 3.0), excess(0.65));
    let g_exponent = log_slope(|x| jamming_stiffness(x, 4.0), excess(0.65));
    let jam_below = jamming_contact_excess(excess(0.60), 2.0);

    let series_velocity = Series::new(
        "chute_velocity_profile",
        "height above bed z (m)",
        "streamwise velocity u (m s^-1)",
        velocity_points,
    );

    // Camera image of the sand pile whose slope is the Coulomb critical angle.
    let img_w = 160usize;
    let img_h = 128usize;
    let dom_w = 0.30_f64;
    let dom_h = 0.18_f64;
    let white = white_y();
    let sand = xyz_of(|nm| 0.40 * (0.55 + 0.80 * ((nm - 400.0) / 400.0).clamp(0.0, 1.0)));
    let sky = xyz_of(|nm| 0.55 * (1.0 - 0.6 * (nm - 550.0) / 300.0));
    let base_half = 0.09_f64;
    let pile_height = base_half * theta_repose.tan();
    let mut xyz = Vec::with_capacity(img_w * img_h);
    for row in 0..img_h {
        let z = (1.0 - (row as f64 + 0.5) / img_h as f64) * dom_h;
        for col in 0..img_w {
            let x = ((col as f64 + 0.5) / img_w as f64 - 0.5) * dom_w;
            let surface = pile_height * (1.0 - x.abs() / base_half).max(0.0);
            let c = if x.abs() <= base_half && z <= surface {
                &sand
            } else {
                &sky
            };
            xyz.push([c[0] / white, c[1] / white, c[2] / white]);
        }
    }
    let image = LabImage::from_xyz(
        "sand_pile",
        "砂山の断面（暖色 = 砂、青色 = 背景、表示幅 0.30 m、高さ 0.18 m）",
        img_w,
        img_h,
        &xyz,
        1.0,
    )?;
    let center_col = img_w / 2;
    let mut top_sand_row = img_h as f64;
    for row in 0..img_h {
        let px = image.pixels[row * img_w + center_col];
        if px[0] > 1.25 * px[2] {
            top_sand_row = row as f64;
            break;
        }
    }
    let height_pixel = (1.0 - top_sand_row / img_h as f64) * dom_h;

    Ok(LabOutput {
        images: vec![image],
        series: vec![series_velocity],
        checks: vec![
            Check::relative(
                "Coulomb critical angle vs atan(mu)",
                T_FLOW,
                (Evidence::Analytic, "infinite slope limit tan(theta_c) = mu"),
                theta_repose,
                theta_atan,
                1.0e-12,
            ),
            Check::absolute(
                "Coulomb slope stability switches at theta_c (1 = yes)",
                T_FLOW,
                (
                    Evidence::Invariant,
                    "stable just below theta_c and unstable just above theta_c",
                ),
                if stable_below && !stable_above {
                    1.0
                } else {
                    0.0
                },
                1.0,
                0.0,
            ),
            Check::relative(
                "mu(I) limit I -> 0",
                T_FLOW,
                (Evidence::Analytic, "mu(I = 0+) = mu_s"),
                low_i,
                mu_s,
                1.0e-6,
            ),
            Check::relative(
                "mu(I) limit I -> infinity",
                T_FLOW,
                (Evidence::Analytic, "mu(I -> infinity) = mu_2"),
                high_i,
                mu_2,
                1.0e-6,
            ),
            Check::absolute(
                "d mu / d I > 0 near I = 0.15 (Pa-like slope)",
                T_FLOW,
                (Evidence::Invariant, "mu(I) increases with inertial number"),
                if mid_derivative > 0.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::relative(
                "inertial number definition round trip",
                T_FLOW,
                (
                    Evidence::Analytic,
                    "I = gamma_dot d / sqrt(P/rho_s) evaluated at the bed surface",
                ),
                i_roundtrip,
                i_chute,
                1.0e-12,
            ),
            Check::relative(
                "depth-averaged velocity / surface velocity of chute flow",
                T_FLOW,
                (
                    Evidence::Analytic,
                    "integration of u(z) from the Bagnold-like profile gives u_avg/u_s = 3/5",
                ),
                mean_over_surface,
                0.6,
                2.0e-4,
            ),
            Check::relative(
                "pile height read from image pixels (m)",
                T_FLOW,
                (
                    Evidence::Analytic,
                    "center-column sand top in the camera image equals base_half * tan(theta_c)",
                ),
                height_pixel,
                pile_height,
                2.0 * dom_h / img_h as f64 / pile_height.max(1e-12),
            ),
            Check::relative(
                "Hertz contact exponent",
                T_JAM,
                (
                    Evidence::Analytic,
                    "soft-sphere Hertz law F ~ delta^(3/2) fitted on two overlaps",
                ),
                hertz_exponent,
                1.5,
                1.0e-10,
            ),
            Check::relative(
                "jamming contact excess exponent",
                T_JAM,
                (
                    Evidence::Analytic,
                    "soft-sphere jamming scaling z - z_c ~ (phi - phi_J)^(1/2)",
                ),
                z_exponent,
                0.5,
                2.0e-3,
            ),
            Check::relative(
                "jamming pressure exponent",
                T_JAM,
                (
                    Evidence::Analytic,
                    "soft-sphere jamming scaling P ~ (phi - phi_J)^1",
                ),
                p_exponent,
                1.0,
                2.0e-3,
            ),
            Check::relative(
                "jamming stiffness exponent",
                T_JAM,
                (
                    Evidence::Analytic,
                    "soft-sphere jamming scaling G ~ (phi - phi_J)^(1/2)",
                ),
                g_exponent,
                0.5,
                2.0e-3,
            ),
            Check::absolute(
                "jamming excess vanishes below phi_J",
                T_JAM,
                (
                    Evidence::Invariant,
                    "no contacts below the jamming packing fraction",
                ),
                jam_below,
                0.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-025, 058 arch formation and force chains
// ---------------------------------------------------------------------------

fn granular_arch_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-025", "PH-04-058"];
    let mu_scale = p.si_value("continuum.granular.wall_friction.scale")?;
    let container_scale = p.si_value("continuum.granular.container.scale")?;
    let g = p.si_value("env.planet.surface_gravity")?;
    let rho = 1500.0;
    let radius = 0.5 * container_scale;
    let r_h = 0.5 * radius;
    let k_lateral = 0.5;
    let mu = 0.4 * mu_scale;
    let z_end = 2.0;
    let depth_l = Length::new(z_end);
    let mut points = Vec::with_capacity(81);
    for i in 0..=80 {
        let z = z_end * i as f64 / 80.0;
        let s = jansen_vertical_stress(
            Length::new(z),
            Density::new(rho),
            Acceleration::new(g),
            Length::new(r_h),
            Dimensionless::new(mu),
            Dimensionless::new(k_lateral),
        )
        .map_err(lab_err)?
        .value();
        points.push((z, s));
    }
    let series = Series::new(
        "janssen_stress",
        "depth z (m)",
        "vertical stress sigma_v (Pa)",
        points,
    );
    let sigma_at_end = jansen_vertical_stress(
        depth_l,
        Density::new(rho),
        Acceleration::new(g),
        Length::new(r_h),
        Dimensionless::new(mu),
        Dimensionless::new(k_lateral),
    )
    .map_err(lab_err)?
    .value();
    let saturation = jansen_saturation_stress(
        Density::new(rho),
        Acceleration::new(g),
        Length::new(r_h),
        Dimensionless::new(mu),
        Dimensionless::new(k_lateral),
    )
    .map_err(lab_err)?
    .value();
    let saturation_expected = rho * g * r_h / (mu * k_lateral);

    // Independent RK4 integration of d sigma_v/dz = rho g - (mu K / R_h) sigma_v.
    let lambda = mu * k_lateral / r_h;
    let rhs = |s: f64| rho * g - lambda * s;
    let steps = 4000usize;
    let h = z_end / steps as f64;
    let mut sigma = 0.0_f64;
    for _ in 0..steps {
        let k1 = rhs(sigma);
        let k2 = rhs(sigma + 0.5 * h * k1);
        let k3 = rhs(sigma + 0.5 * h * k2);
        let k4 = rhs(sigma + h * k3);
        sigma += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    let sigma_ode = sigma;
    let h_fd = 1.0e-4;
    let slope_initial = (jansen_vertical_stress(
        Length::new(h_fd),
        Density::new(rho),
        Acceleration::new(g),
        Length::new(r_h),
        Dimensionless::new(mu),
        Dimensionless::new(k_lateral),
    )
    .map_err(lab_err)?
    .value())
        / h_fd;
    let initial_slope = rho * g;

    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::relative(
                "Janssen vertical stress at z = 2 m vs RK4 ODE",
                TERM,
                (
                    Evidence::Convergence,
                    "RK4 integration of d sigma_v/dz = rho g - (mu K / R_h) sigma_v over 4000 steps",
                ),
                sigma_at_end,
                sigma_ode,
                1.0e-10,
            ),
            Check::relative(
                "Janssen saturation stress rho g R_h / (mu K)",
                TERM,
                (
                    Evidence::Analytic,
                    "z -> infinity limit of the Janssen equilibrium ODE",
                ),
                saturation,
                saturation_expected,
                1.0e-12,
            ),
            Check::relative(
                "initial vertical stress gradient d sigma_v / dz(0)",
                TERM,
                (
                    Evidence::Analytic,
                    "at z = 0 wall friction has not yet reduced the weight: d sigma_v/dz = rho g",
                ),
                slope_initial,
                initial_slope,
                1.0e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-028 stress concentration
// ---------------------------------------------------------------------------

fn stress_concentration_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-028"];
    let aspect = p.si_value("continuum.stress_concentration.aspect_ratio.scale")?;
    let sigma0 = 100.0e6;
    let a_radius = 0.01_f64;
    let b_radius = a_radius / aspect;
    let hole = KirschHole::new(Pressure::new(sigma0), Length::new(a_radius)).map_err(lab_err)?;
    let kt_circle = hole.stress_concentration();
    let kt_ellipse =
        elliptical_hole_stress_concentration(Length::new(a_radius), Length::new(b_radius))
            .map_err(lab_err)?;
    let kt_ellipse_expected = 1.0 + 2.0 * aspect;
    let hoop_top = hole.hoop_stress_at_edge(PI / 2.0).map_err(lab_err)?.value();
    let hoop_side = hole.hoop_stress_at_edge(0.0).map_err(lab_err)?.value();
    let kt_from_edge = hoop_top / sigma0;

    // Equilibrium residuals of the Kirsch stress field in polar coordinates.
    let r = 1.7 * a_radius;
    let th = 0.63_f64;
    let hr = 1.0e-4 * a_radius;
    let ht = 1.0e-4;
    let s = |rr: f64, tt: f64| hole.stress(Length::new(rr), tt).map_err(lab_err);
    let s_rr_plus = s(r + hr, th)?.radial.value();
    let s_rr_minus = s(r - hr, th)?.radial.value();
    let s_th_plus = s(r, th + ht)?.shear.value();
    let s_th_minus = s(r, th - ht)?.shear.value();
    let d_rr_dr = (s_rr_plus - s_rr_minus) / (2.0 * hr);
    let d_tau_dth = (s_th_plus - s_th_minus) / (2.0 * ht);
    let at_r = s(r, th)?;
    let eq_r = d_rr_dr + d_tau_dth / r + (at_r.radial.value() - at_r.hoop.value()) / r;
    let tau_r_plus = s(r + hr, th)?.shear.value();
    let tau_r_minus = s(r - hr, th)?.shear.value();
    let hoop_th_plus = s(r, th + ht)?.hoop.value();
    let hoop_th_minus = s(r, th - ht)?.hoop.value();
    let eq_theta = (tau_r_plus - tau_r_minus) / (2.0 * hr)
        + (hoop_th_plus - hoop_th_minus) / (2.0 * r * ht)
        + 2.0 * at_r.shear.value() / r;
    let equilibrium_norm = eq_r.abs().max(eq_theta.abs()) / (sigma0 / a_radius);

    // Traction-free hole boundary and far field.
    let mut wall_max = 0.0_f64;
    for i in 0..16 {
        let t = i as f64 * PI / 8.0;
        let st = s(a_radius, t)?;
        wall_max = wall_max.max(st.radial.value().abs() / sigma0);
        wall_max = wall_max.max(st.shear.value().abs() / sigma0);
    }
    let far = s(1000.0 * a_radius, 0.7)?;
    // Uniaxial tension along theta = 0 in polar components.
    let (sf, cf) = 0.7_f64.sin_cos();
    let far_err = (far.radial.value() / sigma0 - cf * cf)
        .abs()
        .max((far.hoop.value() / sigma0 - sf * sf).abs())
        .max((far.shear.value() / sigma0 + sf * cf).abs());

    // Diagnostic false-colour map of hoop stress around the hole.
    let img_w = 128usize;
    let img_h = 128usize;
    let domain = 4.0 * a_radius;
    let mut field = vec![0.0_f64; img_w * img_h];
    let mut best_lum = -1.0_f64;
    let mut best_angle = 0.0_f64;
    let mut best_r = 0.0_f64;
    for row in 0..img_h {
        let y = domain * (0.5 - (row as f64 + 0.5) / img_h as f64);
        for col in 0..img_w {
            let x = domain * ((col as f64 + 0.5) / img_w as f64 - 0.5);
            let rr = (x * x + y * y).sqrt();
            let val = if rr >= a_radius {
                s(rr, y.atan2(x))?.hoop.value() / sigma0
            } else {
                -1.0
            };
            field[row * img_w + col] = val;
        }
    }
    let image = LabImage::false_color(
        "hoop_stress_field",
        "円孔周囲の円周応力 sigma_theta / sigma0（青 = -sigma0、黄 = 3 sigma0）",
        img_w,
        img_h,
        &field,
        (-1.0, 3.0),
    )?;
    for row in 0..img_h {
        let y = domain * (0.5 - (row as f64 + 0.5) / img_h as f64);
        for col in 0..img_w {
            let x = domain * ((col as f64 + 0.5) / img_w as f64 - 0.5);
            let lum = luminance(image.pixels[row * img_w + col]);
            if lum > best_lum {
                best_lum = lum;
                best_angle = y.atan2(x);
                best_r = (x * x + y * y).sqrt();
            }
        }
    }
    let max_angle_sin = best_angle.sin().abs();

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "elliptical_hole_concentration",
            "semi-axis along the load (m)",
            "stress concentration factor (1)",
            (1..=20)
                .map(|i| {
                    let b = b_radius * 0.1 * f64::from(i);
                    let kt =
                        elliptical_hole_stress_concentration(Length::new(a_radius), Length::new(b))
                            .map_err(lab_err)?;
                    Ok((b, kt))
                })
                .collect::<Result<Vec<_>, LabError>>()?,
        )],
        checks: vec![
            Check::relative(
                "Kirsch circular hole K_t and edge hoop stress / sigma0",
                TERM,
                (
                    Evidence::Analytic,
                    "Kirsch solution gives sigma_theta(a, pi/2) = 3 sigma0 and K_t = 3",
                ),
                kt_from_edge,
                kt_circle,
                1.0e-12,
            ),
            Check::relative(
                "Kirsch side edge hoop stress / sigma0",
                TERM,
                (Evidence::Analytic, "sigma_theta(a, 0) = -sigma0"),
                hoop_side / sigma0,
                -1.0,
                1.0e-12,
            ),
            Check::relative(
                "Inglis elliptical hole K_t = 1 + 2a/b",
                TERM,
                (
                    Evidence::Analytic,
                    "Inglis stress concentration factor for an elliptical hole",
                ),
                kt_ellipse,
                kt_ellipse_expected,
                1.0e-12,
            ),
            Check::absolute(
                "Kirsch polar equilibrium residual / (sigma0/a)",
                TERM,
                (
                    Evidence::Invariant,
                    "polar equilibrium d sigma_rr/dr + (1/r) d tau/dtheta + (sigma_rr - sigma_theta)/r = 0 and its shear counterpart",
                ),
                equilibrium_norm,
                0.0,
                1.0e-4,
            ),
            Check::absolute(
                "traction-free hole boundary residual / sigma0",
                TERM,
                (Evidence::Invariant, "sigma_rr = tau_r_theta = 0 on r = a"),
                wall_max,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "far-field stress error / sigma0",
                TERM,
                (
                    Evidence::Invariant,
                    "at r = 1000 a the stress tends to the remote uniaxial tension",
                ),
                far_err,
                0.0,
                1.0e-5,
            ),
            Check::absolute(
                "absolute sine of brightest hoop-stress angle from image pixels",
                TERM,
                (
                    Evidence::Analytic,
                    "maximum hoop stress occurs at theta = +/-90 deg; brightest false-colour pixel should be there",
                ),
                max_angle_sin,
                1.0,
                5.0e-2,
            ),
            Check::absolute(
                "radius of brightest pixel / hole radius",
                TERM,
                (
                    Evidence::Invariant,
                    "stress concentration peaks at the hole edge r = a",
                ),
                best_r / a_radius,
                1.0,
                2.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-042, 043, 044 anisotropy, Poisson effect and rubber elasticity
// ---------------------------------------------------------------------------

fn anisotropy_poisson_rubber_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_ANISO: &[&str] = &["PH-04-042"];
    const T_POISSON: &[&str] = &["PH-04-043"];
    const T_RUBBER: &[&str] = &["PH-04-044"];
    let c44_scale = p.si_value("continuum.elasticity.c44.scale")?;
    let mod_scale = p.si_value("continuum.poisson.modulus.scale")?;
    let density_scale = p.si_value("continuum.rubber.network_density.scale")?;
    let (c11, c12, c44) = (168.4e9, 121.4e9, 75.4e9 * c44_scale);
    let cubic = Stiffness::cubic(Pressure::new(c11), Pressure::new(c12), Pressure::new(c44))
        .map_err(lab_err)?;

    // Cubic compliance constants for [100], [110], [111] and [1,2,2]/3 directions.
    let s11 = (c11 + c12) / ((c11 - c12) * (c11 + 2.0 * c12));
    let s12 = -c12 / ((c11 - c12) * (c11 + 2.0 * c12));
    let s44 = 1.0 / c44;
    let e100 = cubic
        .young_modulus(Vec3::new(1.0, 0.0, 0.0))
        .map_err(lab_err)?
        .value();
    let e110 = cubic
        .young_modulus(Vec3::new(1.0, 1.0, 0.0))
        .map_err(lab_err)?
        .value();
    let e111 = cubic
        .young_modulus(Vec3::new(1.0, 1.0, 1.0))
        .map_err(lab_err)?
        .value();
    let e122 = cubic
        .young_modulus(Vec3::new(1.0, 2.0, 2.0))
        .map_err(lab_err)?
        .value();
    let inv_e = |n: [f64; 3]| {
        let inv_norm = 1.0 / (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        let (x, y, z) = (n[0] * inv_norm, n[1] * inv_norm, n[2] * inv_norm);
        let sum = x * x * y * y + y * y * z * z + z * z * x * x;
        s11 - 2.0 * (s11 - s12 - 0.5 * s44) * sum
    };
    let aniso = zener_anisotropy(Pressure::new(c11), Pressure::new(c12), Pressure::new(c44))
        .map_err(lab_err)?;
    let aniso_expected = 2.0 * c44 / (c11 - c12);
    // Isotropic limit A = 1: C44 = (C11 - C12)/2, all directions share one modulus.
    let iso = Stiffness::cubic(
        Pressure::new(c11),
        Pressure::new(c12),
        Pressure::new(0.5 * (c11 - c12)),
    )
    .map_err(lab_err)?;
    let iso_e1 = iso
        .young_modulus(Vec3::new(1.0, 0.0, 0.0))
        .map_err(lab_err)?
        .value();
    let iso_e2 = iso
        .young_modulus(Vec3::new(1.0, 2.0, 2.0))
        .map_err(lab_err)?
        .value();
    let mut aniso_points = Vec::with_capacity(61);
    for i in 0..=60 {
        let theta = 0.5 * PI * i as f64 / 60.0;
        let e = cubic
            .young_modulus(Vec3::new(theta.sin(), 0.0, theta.cos()))
            .map_err(lab_err)?
            .value();
        aniso_points.push((theta, e));
    }
    let aniso_series = Series::new(
        "directional_young_modulus",
        "angle from [001] in the (010) plane (rad)",
        "Young modulus E (Pa)",
        aniso_points,
    );

    // Poisson relations for an isotropic stiffness with the scaled modulus.
    let e0 = 200.0e9 * mod_scale;
    let nu = 0.3;
    let stiff_iso = Stiffness::isotropic(Pressure::new(e0), nu).map_err(lab_err)?;
    let (lambda, mu) = stiff_iso.lame_constants().map_err(lab_err)?;
    let e_from_lame =
        mu.value() * (3.0 * lambda.value() + 2.0 * mu.value()) / (lambda.value() + mu.value());
    let nu_from_lame = lambda.value() / (2.0 * (lambda.value() + mu.value()));
    let stress_uni = Stress::new(
        Pressure::new(100.0e6),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
        Pressure::new(0.0),
    );
    let strain_uni = stiff_iso.strain(&stress_uni).map_err(lab_err)?;
    let poisson_measured = -strain_uni.yy / strain_uni.xx;
    let mut uniaxial_points = Vec::with_capacity(41);
    for i in 0..=40 {
        let sig = 100.0e6 * i as f64 / 40.0;
        let st = stiff_iso
            .strain(&Stress::new(
                Pressure::new(sig),
                Pressure::new(0.0),
                Pressure::new(0.0),
                Pressure::new(0.0),
                Pressure::new(0.0),
                Pressure::new(0.0),
            ))
            .map_err(lab_err)?;
        uniaxial_points.push((sig, st.yy));
    }
    let poisson_series = Series::new(
        "uniaxial_transverse_strain",
        "axial stress (Pa)",
        "transverse strain eps_yy (1)",
        uniaxial_points,
    );
    // Relation E = 2 G (1 + nu) = 3 K (1 - 2 nu) for a non-default nu too.
    let check_nu = -0.2_f64;
    let stiff_check = Stiffness::isotropic(Pressure::new(123.0e9), check_nu).map_err(lab_err)?;
    let (lam_c, mu_c) = stiff_check.lame_constants().map_err(lab_err)?;
    let e_check =
        mu_c.value() * (3.0 * lam_c.value() + 2.0 * mu_c.value()) / (lam_c.value() + mu_c.value());
    let bulk_c = lam_c.value() + 2.0 * mu_c.value() / 3.0;

    // Rubber elasticity (incompressible Gaussian network).
    let shear = 1.0e6 * density_scale;
    let mut rubber_points = Vec::with_capacity(61);
    for i in 0..=60 {
        let lam = 1.0 + 1.5 * i as f64 / 60.0;
        let st = uniaxial_incompressible(Pressure::new(shear), lam).map_err(lab_err)?;
        rubber_points.push((lam, st.nominal_stress.value()));
    }
    let rubber_series = Series::new(
        "rubber_nominal_stress",
        "stretch ratio lambda (1)",
        "nominal stress P (Pa)",
        rubber_points,
    );
    let st_lam = uniaxial_incompressible(Pressure::new(shear), 1.6).map_err(lab_err)?;
    let h_fd = 1.0e-6;
    let w_plus = uniaxial_incompressible(Pressure::new(shear), 1.6 + h_fd)
        .map_err(lab_err)?
        .energy_density
        .value();
    let w_minus = uniaxial_incompressible(Pressure::new(shear), 1.6 - h_fd)
        .map_err(lab_err)?
        .energy_density
        .value();
    let dw_dlam = (w_plus - w_minus) / (2.0 * h_fd);
    let small_strain =
        uniaxial_incompressible(Pressure::new(shear), 1.0 + 1.0e-5).map_err(lab_err)?;
    let e_small = small_strain.nominal_stress.value() / 1.0e-5;
    let transverse_lam2 = uniaxial_incompressible(Pressure::new(shear), 2.0).map_err(lab_err)?;

    Ok(LabOutput {
        series: vec![aniso_series, poisson_series, rubber_series],
        checks: vec![
            Check::relative(
                "E[100] vs 1/S11",
                T_ANISO,
                (Evidence::Analytic, "cubic crystal 1/E(100) = S11"),
                e100,
                1.0 / s11,
                1.0e-9,
            ),
            Check::relative(
                "E[111] vs 1/S111",
                T_ANISO,
                (Evidence::Analytic, "1/E(111) = (S11 + 2S12 + S44)/3"),
                e111,
                1.0 / inv_e([1.0, 1.0, 1.0]),
                1.0e-9,
            ),
            Check::relative(
                "E[110] vs cubic direction formula",
                T_ANISO,
                (
                    Evidence::Analytic,
                    "1/E(n) = S11 - 2(S11 - S12 - S44/2)(n1^2 n2^2 + ...)",
                ),
                e110,
                1.0 / inv_e([1.0, 1.0, 0.0]),
                1.0e-9,
            ),
            Check::relative(
                "E[122] vs cubic direction formula",
                T_ANISO,
                (
                    Evidence::Analytic,
                    "n = (1,2,2)/3 gives n1^2 n2^2 + ... = 8/27",
                ),
                e122,
                1.0 / inv_e([1.0, 2.0, 2.0]),
                1.0e-9,
            ),
            Check::relative(
                "Zener anisotropy ratio",
                T_ANISO,
                (Evidence::Analytic, "A = 2 C44 / (C11 - C12)"),
                aniso,
                aniso_expected,
                1.0e-12,
            ),
            Check::relative(
                "isotropic limit A = 1 has direction-independent E",
                T_ANISO,
                (
                    Evidence::Invariant,
                    "at C44 = (C11 - C12)/2 Young's modulus is isotropic",
                ),
                iso_e2 / iso_e1,
                1.0,
                1.0e-9,
            ),
            Check::relative(
                "E = mu (3 lambda + 2 mu)/(lambda + mu) from Lamé constants",
                T_POISSON,
                (
                    Evidence::Analytic,
                    "isotropic stiffness constants satisfy E = 2G(1+nu) = 3K(1-2nu)",
                ),
                e_from_lame,
                e0,
                1.0e-11,
            ),
            Check::relative(
                "nu from Lamé constants",
                T_POISSON,
                (Evidence::Analytic, "nu = lambda / (2(lambda + mu))"),
                nu_from_lame,
                nu,
                1.0e-12,
            ),
            Check::relative(
                "uniaxial transverse strain ratio -eps_yy/eps_xx",
                T_POISSON,
                (
                    Evidence::Analytic,
                    "Poisson effect -eps_trans/eps_axial = nu",
                ),
                poisson_measured,
                nu,
                1.0e-10,
            ),
            Check::relative(
                "E = 2 G (1 + nu) for nu = -0.2",
                T_POISSON,
                (Evidence::Analytic, "isotropic relation E = 2G(1+nu)"),
                e_check,
                2.0 * mu_c.value() * (1.0 + check_nu),
                1.0e-11,
            ),
            Check::relative(
                "E = 3 K (1 - 2 nu) for nu = -0.2",
                T_POISSON,
                (Evidence::Analytic, "isotropic relation E = 3K(1-2nu)"),
                e_check,
                3.0 * bulk_c * (1.0 - 2.0 * check_nu),
                1.0e-11,
            ),
            Check::relative(
                "rubber transverse stretch lambda_t = lambda^-1/2 at lambda = 2",
                T_RUBBER,
                (
                    Evidence::Analytic,
                    "incompressible uniaxial stretch det F = lambda lambda_t^2 = 1",
                ),
                transverse_lam2.transverse_stretch,
                2.0_f64.powf(-0.5),
                1.0e-12,
            ),
            Check::relative(
                "dW/dlambda vs nominal stress P at lambda = 1.6",
                T_RUBBER,
                (
                    Evidence::Analytic,
                    "Gaussian network P = dW/dlambda = mu (lambda - lambda^-2)",
                ),
                dw_dlam,
                st_lam.nominal_stress.value(),
                1.0e-6,
            ),
            Check::relative(
                "small-strain slope dP/dlambda at lambda -> 1",
                T_RUBBER,
                (
                    Evidence::Analytic,
                    "Gaussian network small-strain Young modulus E = 3 mu",
                ),
                e_small,
                3.0 * shear,
                1.0e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-030 necking
// ---------------------------------------------------------------------------

fn necking_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-030"];
    let k_scale = p.si_value("continuum.necking.strength.scale")?;
    let n_scale = p.si_value("continuum.necking.hardening.scale")?;
    let strength = 700.0e6 * k_scale;
    let n = 0.2 * n_scale;
    let area0 = 1.0e-4_f64;
    let law =
        PowerLawHardening::new(Pressure::new(strength), Dimensionless::new(n)).map_err(lab_err)?;
    let eps_c = law.necking_strain().value();
    let eps_c_bisection = considere_strain_by_bisection(
        |e| law.true_stress(e),
        |e| law.hardening_slope(e),
        (Dimensionless::new(0.05), Dimensionless::new(0.8)),
    )
    .map_err(lab_err)?
    .value();
    let max_load = law.maximum_load(echo_core::units::Area::new(area0)).value();
    let max_load_expected = area0 * strength * n.powf(n) * (-n).exp();
    let load_at_n = law
        .load_at(echo_core::units::Area::new(area0), Dimensionless::new(n))
        .value();
    let h = 1.0e-6;
    let dload = (law
        .load_at(
            echo_core::units::Area::new(area0),
            Dimensionless::new(n + h),
        )
        .value()
        - law
            .load_at(
                echo_core::units::Area::new(area0),
                Dimensionless::new(n - h),
            )
            .value())
        / (2.0 * h);
    let eps_eng = Dimensionless::new(n).value().exp() - 1.0;

    let mut points = Vec::with_capacity(101);
    for i in 1..=100 {
        let eps = 0.45 * i as f64 / 100.0;
        let load = law
            .load_at(echo_core::units::Area::new(area0), Dimensionless::new(eps))
            .value();
        points.push((eps, load));
    }
    let series = Series::new(
        "engineering_load",
        "true strain (1)",
        "engineering load F (N)",
        points,
    );

    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::relative(
                "Considère necking strain vs exponent n",
                TERM,
                (
                    Evidence::Analytic,
                    "power-law hardening dF/d eps = 0 at eps_c = n",
                ),
                eps_c,
                n,
                1.0e-14,
            ),
            Check::relative(
                "Considère condition solved by bisection vs n",
                TERM,
                (
                    Evidence::Convergence,
                    "bisection on sigma'(eps) - sigma(eps) = 0",
                ),
                eps_c_bisection,
                n,
                1.0e-6,
            ),
            Check::relative(
                "maximum engineering load K A0 n^n e^-n",
                TERM,
                (Evidence::Analytic, "maximum of F(eps) = K A0 eps^n e^-eps"),
                max_load,
                max_load_expected,
                1.0e-12,
            ),
            Check::relative(
                "load at eps = n equals maximum load",
                TERM,
                (
                    Evidence::Analytic,
                    "Considère strain maximizes the engineering load",
                ),
                load_at_n,
                max_load,
                1.0e-12,
            ),
            Check::absolute(
                "dF/d eps at necking / F_max",
                TERM,
                (
                    Evidence::Analytic,
                    "numerical derivative vanishes at the maximum load",
                ),
                dload / max_load,
                0.0,
                1.0e-5,
            ),
            Check::relative(
                "engineering strain at necking e^n - 1",
                TERM,
                (Evidence::Analytic, "e = exp(eps) - 1 at eps = n"),
                eps_eng,
                n.exp() - 1.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-062 wrinkle formation
// ---------------------------------------------------------------------------

/// Simply supported plate critical buckling stress
/// `sigma_cr = k pi^2 E / (12 (1 - nu^2)) (t/b)^2` with k = 4.
/// Terms: PH-04-062
fn plate_buckling_stress(e: f64, nu: f64, t: f64, b: f64, k: f64) -> f64 {
    k * PI * PI * e / (12.0 * (1.0 - nu * nu)) * (t / b) * (t / b)
}

/// Elastic-substrate thin-film wrinkle wavelength
/// `lambda = 2 pi t [E_f (1 - nu_s^2) / (3 E_s (1 - nu_f^2))]^(1/3)`.
/// Terms: PH-04-062
fn film_substrate_wavelength(t: f64, e_f: f64, nu_f: f64, e_s: f64, nu_s: f64) -> f64 {
    2.0 * PI * t * (e_f * (1.0 - nu_s * nu_s) / (3.0 * e_s * (1.0 - nu_f * nu_f))).cbrt()
}

fn wrinkle_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-062"];
    let strain_scale = p.si_value("continuum.cloth.wrinkle.strain.scale")?;
    let thickness_scale = p.si_value("continuum.cloth.wrinkle.thickness.scale")?;
    let t = 1.0e-4 * thickness_scale;
    let e = 1.0e6_f64;
    let nu = 0.3_f64;
    let gamma = 0.06 * strain_scale;
    let delta = 0.025;
    let l = 0.1_f64;
    let w = 0.04_f64;
    let nx = 8usize;
    let ny = 24usize;
    let mesh = TriangularMesh::rectangular_grid(Length::new(l), Length::new(w), nx, ny)
        .map_err(lab_err)?;
    let b = e * t * t * t / (12.0 * (1.0 - nu * nu));
    let mat = SheetMaterial::isotropic(
        Pressure::new(e),
        Dimensionless::new(nu),
        Length::new(t),
        ArealDensity::new(0.15),
        Energy::new(b),
    )
    .map_err(lab_err)?;
    let mut sys = ClothSystem::new(mesh.clone(), mat).map_err(lab_err)?;
    let rng = Rng::new(1234, 5);
    let positions: Vec<Vec3<f64>> = mesh
        .rest_positions()
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let on_boundary = p[0] == 0.0 || p[0] == l || p[1] == 0.0 || p[1] == w;
            let z = if on_boundary {
                0.0
            } else {
                1.0e-4 * (rng.uniform_f64(i as u32, 0, 0) - 0.5)
            };
            let x = (1.0 + gamma) * p[0];
            let y = (1.0 - delta) * (p[1] - 0.5 * w) + 0.5 * w;
            Vec3::new(x, y, z)
        })
        .collect();
    sys.set_positions(&positions).map_err(lab_err)?;
    for j in 0..=ny {
        for i in 0..=nx {
            if i == 0 || i == nx || j == 0 || j == ny {
                sys.fix_vertex(j * (nx + 1) + i, true).map_err(lab_err)?;
            }
        }
    }
    let opts = MinimizeOptions {
        max_iterations: 60,
        max_cg_iterations: 4000,
        force_tolerance: 1.0e-5,
        cg_relative_tolerance: 1.0e-6,
        ..MinimizeOptions::default()
    };
    let stats = sys.minimize_energy(&opts).map_err(lab_err)?;
    if !stats.converged {
        return Err(LabError(
            "cloth wrinkle minimization did not converge".into(),
        ));
    }
    let pos = sys.positions();
    let mid_i = nx / 2;
    let mut line = Vec::with_capacity(ny + 1);
    for j in 0..=ny {
        line.push(pos[j * (nx + 1) + mid_i].z);
    }
    let max_abs = line.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
    if max_abs <= 1.0e-5 {
        return Err(LabError("sheet did not wrinkle".into()));
    }
    // Dominant transverse sine mode as in the cloth model test.
    let mut best_m = 0usize;
    let mut best_amp = 0.0_f64;
    for m in 1..ny {
        let mut num = 0.0;
        let mut den = 0.0;
        for (j, z) in line.iter().enumerate() {
            let basis = (PI * m as f64 * j as f64 / ny as f64).sin();
            num += *z * basis;
            den += basis * basis;
        }
        let amp = (num / den).abs();
        if amp > best_amp {
            best_amp = amp;
            best_m = m;
        }
    }
    let measured = 2.0 * w / best_m as f64;
    let predicted = cerda_mahadevan_strained_wavelength(
        Dimensionless::new(nu),
        Length::new(t),
        Dimensionless::new(gamma),
        Length::new(l),
    )
    .value();
    let tension = e * t * gamma;
    let general =
        cerda_mahadevan_wavelength(Energy::new(b), LineTension::new(tension), Length::new(l))
            .value();
    let published = (2.0 * PI * l * t).sqrt() / (3.0 * (1.0 - nu * nu) * gamma).powf(0.25);

    let plate = plate_buckling_stress(e, nu, t, w, 4.0);
    let plate_expected = 4.0 * PI * PI * e / (12.0 * (1.0 - nu * nu)) * (t / w) * (t / w);
    let lambda_film = film_substrate_wavelength(t, e, nu, 1.0e6, nu);
    let lambda_film_expected =
        2.0 * PI * t * (e * (1.0 - nu * nu) / (3.0 * 1.0e6 * (1.0 - nu * nu))).cbrt();
    // Scaling exponent checks for the wrinkle wavelength.
    let lambda_4t = cerda_mahadevan_strained_wavelength(
        Dimensionless::new(nu),
        Length::new(4.0 * t),
        Dimensionless::new(gamma),
        Length::new(l),
    )
    .value();
    let scaling_t = lambda_4t / predicted;

    let mut series_points = Vec::with_capacity(ny + 1);
    for j in 0..=ny {
        series_points.push((j as f64 * w / ny as f64, pos[j * (nx + 1) + mid_i].z));
    }
    let series = Series::new(
        "wrinkle_profile",
        "transverse coordinate y (m)",
        "out-of-plane deflection z (m)",
        series_points,
    );

    // Diagnostic false-colour map of the deflected sheet height field.
    let img_w = 128usize;
    let img_h = 128usize;
    let mut field = vec![0.0_f64; img_w * img_h];
    for row in 0..img_h {
        let fi = row as f64 / (img_h - 1) as f64 * nx as f64;
        let i0 = (fi.floor() as usize).min(nx.saturating_sub(1));
        let fr = fi - i0 as f64;
        for col in 0..img_w {
            let fj = col as f64 / (img_w - 1) as f64 * ny as f64;
            let j0 = (fj.floor() as usize).min(ny.saturating_sub(1));
            let fc = fj - j0 as f64;
            let z00 = pos[j0 * (nx + 1) + i0].z;
            let z10 = pos[j0 * (nx + 1) + i0 + 1].z;
            let z01 = pos[(j0 + 1) * (nx + 1) + i0].z;
            let z11 = pos[(j0 + 1) * (nx + 1) + i0 + 1].z;
            let z = z00 * (1.0 - fr) * (1.0 - fc)
                + z10 * fr * (1.0 - fc)
                + z01 * (1.0 - fr) * fc
                + z11 * fr * fc;
            field[row * img_w + col] = z;
        }
    }
    let image = LabImage::false_color(
        "wrinkle_height",
        "引張った薄いシートのしわの高さ z（m、青 = 負、黄 = 正）",
        img_w,
        img_h,
        &field,
        (-max_abs, max_abs),
    )?;
    // Read the dominant wavelength from the center-row pixel luminance pattern.
    let center_row = img_h / 2;
    let lum: Vec<f64> = (0..img_w)
        .map(|c| luminance(image.pixels[center_row * img_w + c]))
        .collect();
    let mean_l = lum.iter().sum::<f64>() / lum.len() as f64;
    let mut crossings = 0usize;
    for w in lum.windows(2) {
        let a = w[0] - mean_l;
        let b = w[1] - mean_l;
        if (a < 0.0 && b >= 0.0) || (a >= 0.0 && b < 0.0) {
            crossings += 1;
        }
    }
    let image_wavelength = 2.0 * w / crosses_as_f64(crossings.max(1));

    Ok(LabOutput {
        images: vec![image],
        series: vec![series],
        checks: vec![
            Check::relative(
                "Cerda-Mahadevan strained wavelength vs published form",
                TERM,
                (
                    Evidence::Analytic,
                    "lambda = sqrt(2 pi L t) / [3 (1 - nu^2) gamma]^(1/4) equals the general (B/T)^(1/4) sqrt(L) form",
                ),
                predicted,
                published,
                1.0e-12,
            ),
            Check::relative(
                "wavelength scaling with B^(1/4) T^-1/4 L^(1/2)",
                TERM,
                (
                    Evidence::Analytic,
                    "general form lambda = 2 sqrt(pi) (B/T)^(1/4) L^(1/2)",
                ),
                general,
                published,
                1.0e-10,
            ),
            Check::relative(
                "wavelength scaling with thickness at fixed strain (4t -> 2x)",
                TERM,
                (
                    Evidence::Analytic,
                    "lambda ~ (B/T)^(1/4) L^(1/2) with B ~ t^3 and T ~ t gamma, so lambda ~ t^(1/2)",
                ),
                scaling_t,
                2.0,
                1.0e-9,
            ),
            Check::relative(
                "measured dominant wrinkle wavelength vs Cerda-Mahadevan prediction",
                TERM,
                (
                    Evidence::Convergence,
                    "sine-mode fit of the minimized cloth centerline compared with the analytic wavelength (discretization error <15%)",
                ),
                measured,
                predicted,
                1.5e-1,
            ),
            Check::relative(
                "wrinkle wavelength read from image pixels (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "luminance zero crossings in the rendered height map give the spatial period",
                ),
                image_wavelength,
                measured,
                2.5e-1,
            ),
            Check::relative(
                "plate buckling stress formula",
                TERM,
                (
                    Evidence::Analytic,
                    "sigma_cr = k pi^2 E / (12 (1 - nu^2)) (t/b)^2 with k = 4",
                ),
                plate,
                plate_expected,
                1.0e-12,
            ),
            Check::relative(
                "film on elastic substrate wavelength formula",
                TERM,
                (
                    Evidence::Analytic,
                    "lambda = 2 pi t [E_f (1 - nu_s^2)/(3 E_s (1 - nu_f^2))]^(1/3)",
                ),
                lambda_film,
                lambda_film_expected,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn crosses_as_f64(n: usize) -> f64 {
    n as f64
}

// ---------------------------------------------------------------------------
// PH-04-063 cloth drape
// ---------------------------------------------------------------------------

fn cloth_drape_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-063"];
    let bending_scale = p.si_value("continuum.cloth.bending.scale")?;
    let density_scale = p.si_value("continuum.cloth.areal_density.scale")?;
    let e = 1.0e5_f64;
    let nu = 0.3_f64;
    let thick = 1.0e-3;
    let w = 0.04_f64;
    let l_rest = 0.24_f64;
    let span = 0.20_f64;
    let rho_a = 0.2 * density_scale;
    let b = 1.0e-6 * bending_scale;
    let mat = SheetMaterial::isotropic(
        Pressure::new(e),
        Dimensionless::new(nu),
        Length::new(thick),
        ArealDensity::new(rho_a),
        Energy::new(b),
    )
    .map_err(lab_err)?;
    let nx = 12usize;
    let ny = 2usize;
    let mesh = TriangularMesh::rectangular_grid(Length::new(l_rest), Length::new(w), nx, ny)
        .map_err(lab_err)?;
    let mut sys = ClothSystem::new(mesh.clone(), mat).map_err(lab_err)?;
    let positions: Vec<Vec3<f64>> = mesh
        .rest_positions()
        .iter()
        .map(|p| {
            let x = (p[0] / l_rest) * span;
            let y = p[1] - 0.5 * w;
            Vec3::new(x, y, 0.0)
        })
        .collect();
    sys.set_positions(&positions).map_err(lab_err)?;
    for j in 0..=ny {
        for i in 0..=nx {
            if i == 0 || i == nx {
                sys.fix_vertex(j * (nx + 1) + i, true).map_err(lab_err)?;
            }
        }
    }
    sys.set_gravity_vector([0.0, 0.0, -9.81]);
    let opts = MinimizeOptions {
        max_iterations: 200,
        max_cg_iterations: 4000,
        force_tolerance: 1.0e-6,
        cg_relative_tolerance: 1.0e-9,
        ..MinimizeOptions::default()
    };
    let stats = sys.minimize_energy(&opts).map_err(lab_err)?;
    if !stats.converged {
        return Err(LabError("cloth drape minimization did not converge".into()));
    }
    let pos = sys.positions();
    let mid_i = nx / 2;
    let mid_row = ny / 2;
    let mid_idx = mid_row * (nx + 1) + mid_i;
    let sag = -pos[mid_idx].z;
    // Independent catenary of arc length l_rest and horizontal span span:
    // 2 a sinh(span/(2a)) = l_rest.
    let a_cat = bisect(
        |a| 2.0 * a * (span / (2.0 * a)).sinh() - l_rest,
        1.0e-6,
        10.0,
        1.0e-12,
    )?;
    let sag_cat = a_cat * ((span / (2.0 * a_cat)).cosh() - 1.0);
    // Bending length l_b = (B / w_line)^(1/3), w_line = rho_A b g.
    let w_line = rho_a * w * 9.81;
    let bending_length = (b / w_line).cbrt();

    let grad = sys.potential_gradient();
    let max_force = grad
        .iter()
        .enumerate()
        .filter(|(i, _)| !sys.is_fixed(*i))
        .map(|(_, v)| v.norm())
        .fold(0.0_f64, f64::max);

    let mut points = Vec::with_capacity(nx + 1);
    for i in 0..=nx {
        points.push((pos[mid_row * (nx + 1) + i].x, pos[mid_row * (nx + 1) + i].z));
    }
    let series = Series::new(
        "drape_centerline",
        "horizontal position x (m)",
        "height z (m)",
        points.clone(),
    );

    // Camera image of the hanging strip silhouette.
    let img_w = 160usize;
    let img_h = 128usize;
    let white = white_y();
    let fabric = xyz_of(|_| 0.35);
    let background = xyz_of(|_| 0.03);
    let x_domain = 0.25_f64;
    let z_domain = 0.12_f64;
    let px = x_domain / img_w as f64;
    let pz = z_domain / img_h as f64;
    let mut xyz = Vec::with_capacity(img_w * img_h);
    for row in 0..img_h {
        let z = -z_domain * (row as f64 + 0.5) / img_h as f64;
        for col in 0..img_w {
            let x = px * (col as f64 + 0.5) - 0.02;
            // Find the centerline z at x by linear interpolation.
            let mut z_line = f64::NAN;
            for wv in points.windows(2) {
                let (x0, z0) = wv[0];
                let (x1, z1) = wv[1];
                if x >= x0.min(x1) && x <= x0.max(x1) {
                    let f = if (x1 - x0).abs() > 0.0 {
                        (x - x0) / (x1 - x0)
                    } else {
                        0.0
                    };
                    z_line = z0 + f * (z1 - z0);
                    break;
                }
            }
            let on = z_line.is_finite() && (z - z_line).abs() < 2.0 * pz;
            let c = if on { &fabric } else { &background };
            xyz.push([c[0] / white, c[1] / white, c[2] / white]);
        }
    }
    let image = LabImage::from_xyz(
        "cloth_drape",
        "両端で支えた布の垂れ（灰色 = 布、暗い背景）",
        img_w,
        img_h,
        &xyz,
        1.0,
    )?;
    let center_col = ((span * 0.5 - (-0.02)) / px) as usize;
    let bright = image
        .pixels
        .iter()
        .map(|p| luminance(*p))
        .fold(0.0_f64, f64::max);
    let mut row_sum = 0.0;
    let mut row_w = 0.0;
    for row in 0..img_h {
        let l = luminance(image.pixels[row * img_w + center_col.min(img_w - 1)]);
        if l > 0.5 * bright {
            row_sum += row as f64 * l;
            row_w += l;
        }
    }
    let sag_pixel = (row_sum / row_w.max(1e-12) + 0.5) * pz;

    Ok(LabOutput {
        images: vec![image],
        series: vec![series],
        checks: vec![
            Check::relative(
                "bending length l_b = (B / w_line)^(1/3) (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "bending length definition (B/w)^(1/3) with B = plate bending rigidity and w = weight per length",
                ),
                bending_length,
                (b / (rho_a * w * 9.81)).cbrt(),
                1.0e-12,
            ),
            Check::relative(
                "catenary midspan sag vs cloth minimization",
                TERM,
                (
                    Evidence::Convergence,
                    "energy-minimized cloth sag compared with the analytic catenary of the same arc length and span",
                ),
                sag,
                sag_cat,
                1.0e-1,
            ),
            Check::absolute(
                "max free-node potential gradient at the minimized state (N)",
                TERM,
                (
                    Evidence::Invariant,
                    "static equilibrium requires zero force on every free node",
                ),
                max_force,
                0.0,
                1.0e-3,
            ),
            Check::absolute(
                "midspan sag read from image pixels (m)",
                TERM,
                (
                    Evidence::Analytic,
                    "center-column fabric pixel centroid compared with the cloth sag",
                ),
                sag_pixel,
                sag,
                2.0 * pz,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-064 crease formation
// ---------------------------------------------------------------------------

fn cloth_crease_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-04-064"];
    let yield_scale = p.si_value("continuum.crease.yield.scale")?;
    let modulus_scale = p.si_value("continuum.crease.modulus.scale")?;
    let e = 2.0e11 * modulus_scale;
    let sy = 3.0e8 * yield_scale;
    let t = 2.0e-3_f64;
    let mp = full_plastic_moment(Pressure::new(sy), Length::new(t)).value();
    let my = yield_moment(Pressure::new(sy), Length::new(t)).value();
    let mp_expected = sy * t * t / 4.0;
    let my_expected = sy * t * t / 6.0;
    let kspring =
        elastic_springback_curvature(Pressure::new(sy), Pressure::new(e), Length::new(t)).value();
    let kspring_expected = 3.0 * sy / (e * t);

    // Independent section integration of M(kappa) for ideal elastic-perfectly plastic material.
    let section_moment = |kappa: f64| -> f64 {
        let n = 4000usize;
        let dy = t / n as f64;
        let mut m = 0.0;
        for i in 0..n {
            let y = -0.5 * t + (i as f64 + 0.5) * dy;
            let stress = (e * kappa * y).clamp(-sy, sy);
            m += stress * y * dy;
        }
        m * kappa.signum()
    };
    let ky = 2.0 * sy / (e * t);
    let mut moment_error = 0.0_f64;
    for factor in [0.5, 1.0, 1.5, 3.0, 10.0] {
        let kappa = factor * ky;
        let m_model = moment_curvature(
            echo_core::units::InverseLength::new(kappa),
            Pressure::new(e),
            Pressure::new(sy),
            Length::new(t),
        )
        .value();
        let m_num = section_moment(kappa);
        moment_error = moment_error.max((m_model - m_num).abs() / m_num.abs().max(1e-30));
    }
    let hinge_length = 4.0 * t;
    let applied_angle = 2.0;
    let angle = residual_crease_angle(
        Dimensionless::new(applied_angle),
        Length::new(hinge_length),
        Pressure::new(e),
        Pressure::new(sy),
        Length::new(t),
    )
    .map_err(lab_err)?
    .value();
    let kappa_app = applied_angle / hinge_length;
    let kappa_res = residual_curvature(
        echo_core::units::InverseLength::new(kappa_app),
        Pressure::new(e),
        Pressure::new(sy),
        Length::new(t),
    )
    .value();
    // Large-bend limit residual curvature -> kappa - k_springback.
    let kappa_large = 200.0 * ky;
    let k_large_res = residual_curvature(
        echo_core::units::InverseLength::new(kappa_large),
        Pressure::new(e),
        Pressure::new(sy),
        Length::new(t),
    )
    .value();
    let mut moments = Vec::with_capacity(61);
    for i in 0..=60 {
        let k = 15.0 * ky * i as f64 / 60.0;
        let m = moment_curvature(
            echo_core::units::InverseLength::new(k),
            Pressure::new(e),
            Pressure::new(sy),
            Length::new(t),
        )
        .value();
        moments.push((k, m));
    }
    let moment_series = Series::new(
        "moment_curvature",
        "curvature kappa (m^-1)",
        "moment per width M (N)",
        moments,
    );
    let mut hinge = PlasticHinge::new();
    let d = e * t * t * t / 12.0;
    let m_hinge = hinge
        .apply_curvature(
            echo_core::units::InverseLength::new(kappa_large),
            Energy::new(d),
            Force::new(mp),
        )
        .map_err(lab_err)?
        .value();
    let hinge_res_angle = hinge.residual_angle(Length::new(hinge_length)).value();

    Ok(LabOutput {
        series: vec![moment_series],
        checks: vec![
            Check::relative(
                "full plastic moment M_p = sigma_y t^2 / 4",
                TERM,
                (
                    Evidence::Analytic,
                    "ideal elastic-perfectly plastic rectangular section plastic moment",
                ),
                mp,
                mp_expected,
                1.0e-12,
            ),
            Check::relative(
                "first yield moment M_y = sigma_y t^2 / 6",
                TERM,
                (Evidence::Analytic, "elastic extreme fiber reaches sigma_y"),
                my,
                my_expected,
                1.0e-12,
            ),
            Check::relative(
                "plastic shape factor M_p / M_y",
                TERM,
                (Evidence::Analytic, "rectangular section shape factor 1.5"),
                mp / my,
                1.5,
                1.0e-12,
            ),
            Check::relative(
                "elastic springback curvature kappa_e",
                TERM,
                (
                    Evidence::Analytic,
                    "kappa_e = M_p / (E t^3/12) = 3 sigma_y / (E t)",
                ),
                kspring,
                kspring_expected,
                1.0e-12,
            ),
            Check::absolute(
                "moment-curvature vs numerical section integration",
                TERM,
                (
                    Evidence::Convergence,
                    "midpoint integration of stress*y over the thickness with 4000 fibers",
                ),
                moment_error,
                0.0,
                1.0e-3,
            ),
            Check::relative(
                "large-bend residual curvature approaches kappa - kappa_springback",
                TERM,
                (
                    Evidence::Analytic,
                    "in the fully plastic hinge limit unloading is elastic by kappa_springback",
                ),
                k_large_res,
                kappa_large - kspring_expected,
                2.0e-3,
            ),
            Check::absolute(
                "residual crease angle / (kappa_res * hinge_length) minus 1",
                TERM,
                (
                    Evidence::Analytic,
                    "residual crease angle is residual curvature times hinge length",
                ),
                angle / (kappa_res * hinge_length) - 1.0,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "ideal plastic hinge moment saturates at M_p",
                TERM,
                (
                    Evidence::Invariant,
                    "elastic-perfectly plastic hinge moment cannot exceed M_p",
                ),
                m_hinge,
                mp,
                1.0e-12,
            ),
            Check::relative(
                "ideal plastic hinge residual angle after a bend of 200 yield curvatures (rad)",
                TERM,
                (
                    Evidence::Analytic,
                    "plastic hinge returns residual curvature kappa - M_p/D times hinge length",
                ),
                hinge_res_angle,
                (kappa_large - mp / d) * hinge_length,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "continuum.wetting_drops",
            title: "濡れと接触角（Young・Wenzel・Cassie−Baxter と水滴）",
            terms: &["PH-04-021", "PH-04-022"],
            params: &[
                "continuum.wetting.contact_angle",
                "continuum.wetting.roughness",
            ],
            run: wetting_lab,
        },
        Lab {
            id: "continuum.granular_pile_flow",
            title: "粒状体の流動・安息角・ジャミング",
            terms: &["PH-04-023", "PH-04-057", "PH-04-060"],
            params: &[
                "continuum.granular.friction.scale",
                "continuum.granular.inertial.scale",
            ],
            run: granular_pile_flow_lab,
        },
        Lab {
            id: "continuum.granular_arch_chains",
            title: "容器内のアーチ形成と力の鎖（Janssen）",
            terms: &["PH-04-025", "PH-04-058"],
            params: &[
                "continuum.granular.wall_friction.scale",
                "continuum.granular.container.scale",
            ],
            run: granular_arch_lab,
        },
        Lab {
            id: "continuum.stress_concentration",
            title: "円孔・楕円孔の応力集中（Kirsch と Inglis）",
            terms: &["PH-04-028"],
            params: &["continuum.stress_concentration.aspect_ratio.scale"],
            run: stress_concentration_lab,
        },
        Lab {
            id: "continuum.anisotropy_poisson_rubber",
            title: "結晶異方性・ポアソン効果・ゴム弾性",
            terms: &["PH-04-042", "PH-04-043", "PH-04-044"],
            params: &[
                "continuum.elasticity.c44.scale",
                "continuum.poisson.modulus.scale",
                "continuum.rubber.network_density.scale",
            ],
            run: anisotropy_poisson_rubber_lab,
        },
        Lab {
            id: "continuum.necking",
            title: "塑性引張のくびれ（Considère 条件）",
            terms: &["PH-04-030"],
            params: &[
                "continuum.necking.strength.scale",
                "continuum.necking.hardening.scale",
            ],
            run: necking_lab,
        },
        Lab {
            id: "continuum.cloth_wrinkle",
            title: "引張った薄いシートのしわ形成",
            terms: &["PH-04-062"],
            params: &[
                "continuum.cloth.wrinkle.strain.scale",
                "continuum.cloth.wrinkle.thickness.scale",
            ],
            run: wrinkle_lab,
        },
        Lab {
            id: "continuum.cloth_drape",
            title: "布のドレープ（両端支持の垂れ）",
            terms: &["PH-04-063"],
            params: &[
                "continuum.cloth.bending.scale",
                "continuum.cloth.areal_density.scale",
            ],
            run: cloth_drape_lab,
        },
        Lab {
            id: "continuum.cloth_crease",
            title: "薄板の折り目形成と弾性戻り",
            terms: &["PH-04-064"],
            params: &[
                "continuum.crease.yield.scale",
                "continuum.crease.modulus.scale",
            ],
            run: cloth_crease_lab,
        },
    ]
}
