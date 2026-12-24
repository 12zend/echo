//! Labs of T-0424: diffusion, advection, viscosity, pressure-driven flow, buoyancy and
//! natural convection, surface/capillary/gravity waves, breaking, tsunami, droplet
//! formation, porous flow, Plateau-Rayleigh instability and Marangoni flow.
//!
//! Terms: PH-05-025, PH-05-026, PH-05-027, PH-05-028, PH-05-029, PH-05-030,
//! PH-05-035, PH-05-036, PH-05-037, PH-05-038, PH-05-039, PH-05-040, PH-05-047,
//! PH-05-060, PH-05-061

use core::f64::consts::{PI, TAU};

use echo_core::units::{
    Acceleration, Density, Dimensionless, Frequency, InverseLength, Length, Temperature, Time,
    Velocity,
};
use echo_hydro::shallow_water::solver::ShallowWater2D;
use echo_hydro::shallow_water::tsunami::{
    carrier_greenspan_linear_eta, dispersion_phase_speed_error, green_law_amplitude, wave_speed,
};
use echo_hydro::shallow_water::{Boundaries, Grid as SwGrid, ShallowWaterConfig, SpatialOrder};
use echo_hydro::waves::breaking::{
    BreakerType, classify_breaker, deep_water_breaks, surf_similarity,
};
use echo_hydro::waves::dispersion::{
    FluidProperties, SurfaceTension as WaveSurfaceTension, WaterDepth, angular_frequency,
    capillary_length, group_velocity, minimum_phase_speed, phase_speed, wavenumber_from_frequency,
};
use echo_hydro::waves::stokes::{second_order_elevation, third_order_phase_speed};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::convection::{Boussinesq, Energy, Wall};
use crate::dispersed::SurfaceTension as DispersedTension;
use crate::dispersed::instability::{
    laplace_pressure, most_unstable_mode, plateau_rayleigh_omega_squared, tate_drop_mass,
    tate_drop_volume,
};
use crate::incompressible::{Grid, KinematicViscosity, Limiter, ScalarTransport, Solver};
use crate::rheology::{
    Consistency, DynamicViscosity, PowerLaw, PressureGradient, pipe_flow_power_law,
};
use crate::thin_film::{
    FilmProperties, FilmSolver, SurfaceTension, SurfaceTensionGradient,
    marangoni_closed_layer_surface_velocity, marangoni_closed_layer_velocity_profile,
    marangoni_free_film_flux, marangoni_free_film_surface_velocity,
    marangoni_free_film_velocity_profile,
};

// Parameter ids.
const P_DIFF: &str = "fluid.existing_s05_b.diffusivity";
const P_DIFF_SCALE: &str = "fluid.existing_s05_b.diffusion_scale";
const P_FLOW: &str = "fluid.existing_s05_b.flow_velocity";
const P_RHO: &str = "fluid.existing_s05_b.water_density";
const P_SIGMA: &str = "fluid.existing_s05_b.surface_tension";
const P_MU: &str = "fluid.existing_s05_b.water_viscosity";
const P_WAVE_PERIOD: &str = "fluid.existing_s05_b.wave_period";
const P_WAVE_HEIGHT: &str = "fluid.existing_s05_b.wave_height";
const P_BREAK_SCALE: &str = "fluid.existing_s05_b.breaking_threshold_scale";
const P_TSUNAMI_DEPTH: &str = "fluid.existing_s05_b.tsunami_depth";
const P_TSUNAMI_AMP: &str = "fluid.existing_s05_b.tsunami_amplitude";
const P_TSUNAMI_PERIOD: &str = "fluid.existing_s05_b.tsunami_period";
const P_TSUNAMI_SLOPE: &str = "fluid.existing_s05_b.tsunami_beach_slope";
const P_COLUMN_RADIUS: &str = "fluid.existing_s05_b.column_radius";
const P_NOZZLE_RADIUS: &str = "fluid.existing_s05_b.nozzle_radius";
const P_MARANGONI: &str = "fluid.existing_s05_b.marangoni_scale";
const P_FILM_THICKNESS: &str = "fluid.existing_s05_b.film_thickness";
const P_BUOY_SCALE: &str = "fluid.existing_s05_b.buoyancy_scale";
const P_DELTA_T: &str = "fluid.existing_s05_b.temperature_difference";

const P_GRAVITY: &str = "env.planet.surface_gravity";

const LAB_ADV_PARAMS: &[&str] = &[P_DIFF, P_DIFF_SCALE, P_FLOW];
const LAB_VISC_PARAMS: &[&str] = &[P_RHO, P_MU];
const LAB_BUOY_PARAMS: &[&str] = &[P_BUOY_SCALE, P_DELTA_T];
const LAB_WAVE_PARAMS: &[&str] = &[P_RHO, P_SIGMA, P_WAVE_PERIOD, P_WAVE_HEIGHT, P_BREAK_SCALE];
const LAB_TSUNAMI_PARAMS: &[&str] = &[
    P_TSUNAMI_DEPTH,
    P_TSUNAMI_AMP,
    P_TSUNAMI_PERIOD,
    P_TSUNAMI_SLOPE,
];
const LAB_DROPS_PARAMS: &[&str] = &[P_RHO, P_SIGMA, P_COLUMN_RADIUS, P_NOZZLE_RADIUS];
const LAB_MARANGONI_PARAMS: &[&str] = &[P_SIGMA, P_MU, P_MARANGONI, P_FILM_THICKNESS];

fn white_xyz() -> [f64; 3] {
    xyz_of(|_| 1.0)
}

/// Normalised water reflectance spectrum (Y = 1): blue-green body colour.
fn water_xyz() -> [f64; 3] {
    let raw = xyz_of(|nm| 0.55 + 0.45 * (-((nm - 480.0) / 70.0).powi(2)).exp());
    let s = 1.0 / raw[1].max(1e-12);
    [raw[0] * s, raw[1] * s, raw[2] * s]
}

fn camera_image(
    name: &str,
    caption: &str,
    width: usize,
    height: usize,
    base: [f64; 3],
    shade: &[f64],
    white_y: f64,
) -> Result<LabImage, LabError> {
    let xyz: Vec<[f64; 3]> = shade
        .iter()
        .map(|&s| [base[0] * s, base[1] * s, base[2] * s])
        .collect();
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

/// Distance on a periodic interval `[0, l)`.
fn periodic_delta(a: f64, b: f64, l: f64) -> f64 {
    let mut d = (a - b) % l;
    if d > 0.5 * l {
        d -= l;
    } else if d < -0.5 * l {
        d += l;
    }
    d
}

/// Simpson composite integral.
fn simpson(values: &[f64], h: f64) -> f64 {
    let n = values.len();
    if n < 2 {
        return 0.0;
    }
    let last = n - 1;
    let mut sum = values[0] + values[last];
    for (i, &v) in values.iter().enumerate().take(last).skip(1) {
        sum += if i % 2 == 1 { 4.0 * v } else { 2.0 * v };
    }
    sum * h / 3.0
}

// ---------------------------------------------------------------------------
// Lab A: diffusion and advection
// ---------------------------------------------------------------------------

fn diffusion_advection(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_DIFF: &[&str] = &["PH-05-025"];
    const TERMS_ADV: &[&str] = &["PH-05-025", "PH-05-026"];
    let d0 = p.si_value(P_DIFF)?;
    let d_scale = p.get_f64(P_DIFF_SCALE)?;
    let d = d0 * d_scale;
    let u = p.si_value(P_FLOW)?;
    if !(d > 0.0 && d.is_finite() && u.is_finite()) {
        return Err(LabError("invalid diffusion/advection inputs".into()));
    }

    const NX: usize = 256;
    const LENGTH: f64 = 0.04;
    const X0: f64 = 0.01;
    const SIGMA0: f64 = 0.0005;
    const T_END: f64 = 0.2;
    let dx = LENGTH / NX as f64;
    let grid = Grid::new(
        [NX, 1, 1],
        [Length::new(dx), Length::new(dx), Length::new(dx)],
        [true, true, true],
    )
    .map_err(lab_err)?;
    let mut sc = ScalarTransport::new(grid, Limiter::VanLeer);
    sc.set_field(|x| {
        let delta = periodic_delta(x[0].value(), X0, LENGTH);
        Dimensionless::new((-0.5 * (delta / SIGMA0).powi(2)).exp())
    });
    sc.set_diffusivity(|_| KinematicViscosity::new(d));

    let dt_adv = 0.4 * dx / u.max(1e-12);
    let dt_diff = 0.2 * dx * dx / d;
    let dt_target = dt_adv.min(dt_diff);
    let steps = ((T_END / dt_target).ceil() as usize).max(1);
    let dt = T_END / steps as f64;
    let vel = |axis: usize, _pos: [usize; 3]| Velocity::new(if axis == 0 { u } else { 0.0 });
    let total0 = sc.total().value();
    for _ in 0..steps {
        sc.step(Time::new(dt), vel);
    }
    let total1 = sc.total().value();

    let mut profile = Vec::with_capacity(NX);
    let mut analytic = Vec::with_capacity(NX);
    let mut sum = 0.0_f64;
    let mut sum_x = 0.0_f64;
    let mut sum_x2 = 0.0_f64;
    let mean_expected = X0 + u * T_END;
    let var_expected = SIGMA0 * SIGMA0 + 2.0 * d * T_END;
    for i in 0..NX {
        let c = sc.value([i, 0, 0]).value();
        let x = (i as f64 + 0.5) * dx;
        profile.push((x, c));
        let delta = periodic_delta(x, mean_expected, LENGTH);
        let g =
            (SIGMA0 / (2.0 * var_expected).sqrt()) * (-0.5 * delta * delta / var_expected).exp();
        analytic.push((x, g));
        let w = c * dx;
        sum += w;
        sum_x += w * x;
        sum_x2 += w * x * x;
    }
    let mean_num = sum_x / sum;
    let var_num = sum_x2 / sum - mean_num * mean_num;

    // Camera image of the dye transmitted light (blue dye absorbs red/orange).
    let white = white_xyz();
    const ALPHA: f64 = 1.2;
    let mut column_xyz = Vec::with_capacity(NX);
    let mut column_c = Vec::with_capacity(NX);
    for i in 0..NX {
        let c = sc.value([i, 0, 0]).value().max(0.0);
        column_c.push(c);
        column_xyz.push(xyz_of(|nm| {
            let od = ALPHA * c * (-((nm - 615.0) / 55.0).powi(2)).exp();
            (-od).exp()
        }));
    }
    const IH: usize = 128;
    let mut xyz = Vec::with_capacity(NX * IH);
    for _ in 0..IH {
        xyz.extend_from_slice(&column_xyz);
    }
    let image = LabImage::from_xyz_lit(
        "dye_profile",
        "染料の透過光（等エネルギー白色光、幅 4 cm、256 列、吸光度 αc 0–1.2、白 = 濃度 0）",
        NX,
        IH,
        &xyz,
        white[1],
        echo_lab::color::equal_energy(),
    )?;
    // Read the dye centre back from the red channel of the rendered pixels.
    let row = IH / 2;
    let mut wsum = 0.0_f64;
    let mut xsum = 0.0_f64;
    for ix in 0..NX {
        let red = f64::from(image.pixels[row * NX + ix][0]).clamp(0.0, 1.5);
        let darkness = (1.0 - red).max(0.0);
        let x = (ix as f64 + 0.5) * dx;
        wsum += darkness;
        xsum += darkness * x;
    }
    let image_center = if wsum > 0.0 { xsum / wsum } else { f64::NAN };

    let p_ref = xyz_of(|_| 1.0)[1];
    let _ = (p_ref, column_c);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "concentration_numeric",
                "x (m)",
                "normalised concentration (1)",
                profile,
            ),
            Series::new(
                "concentration_analytic",
                "x (m)",
                "normalised concentration (1)",
                analytic,
            ),
        ],
        checks: vec![
            Check::relative(
                "centre of mass after advection (m)",
                TERMS_ADV,
                (
                    Evidence::Analytic,
                    "Gaussian advected at U and diffused with D has mean x0 + U t",
                ),
                mean_num,
                mean_expected,
                2.0e-3,
            ),
            Check::relative(
                "spatial variance after diffusion (m^2)",
                TERMS_DIFF,
                (
                    Evidence::Analytic,
                    "Gaussian diffusion increases variance as sigma0^2 + 2 D t",
                ),
                var_num,
                var_expected,
                1.0e-2,
            ),
            Check::relative(
                "total dye amount after transport (1)",
                TERMS_ADV,
                (
                    Evidence::Invariant,
                    "periodic scalar flux conserves integral phi dx",
                ),
                total1 / total0,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "dye centre read from image pixels (m)",
                TERMS_ADV,
                (
                    Evidence::Analytic,
                    "centroid of (1 - red) over image columns compared with x0 + U t",
                ),
                image_center,
                mean_expected,
                5.0e-3,
            ),
        ],
        warnings: vec![
            "拡散係数は空気中の水蒸気の目安（カード PH-05-025 の記憶値、未照合）。移流は一様速度の 1 次元設定。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab B: viscosity, pressure-driven pipe flow, porous flow
// ---------------------------------------------------------------------------

/// Independent numerical Simpson integral of the power-law pipe velocity profile
/// reconstructed from the shear-rate law `tau = K gamma_dot^n` and `tau(r) = G r / 2`.
fn power_law_pipe_flow_quadrature(k: f64, n: f64, gradient: f64, radius: f64, cells: usize) -> f64 {
    let dr = radius / cells as f64;
    let mut q = 0.0;
    for i in 0..cells {
        let r = (i as f64 + 0.5) * dr;
        // Integrate gamma_dot from r to R by midpoint quadrature on the local shell thickness:
        // u(r) = integral_r^R gamma_dot(s) ds.
        let mut u = 0.0;
        let inner = cells - i;
        let ds = (radius - r) / inner as f64;
        for j in 0..inner {
            let s = r + (j as f64 + 0.5) * ds;
            let taus = 0.5 * gradient * s;
            u += (taus / k).powf(1.0 / n) * ds;
        }
        q += TAU * r * u * dr;
    }
    q
}

fn viscous_pressure_porous(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_VISC: &[&str] = &["PH-05-027"];
    const TERMS_PRES: &[&str] = &["PH-05-027", "PH-05-028"];
    const TERMS_POROUS: &[&str] = &["PH-05-047"];
    let rho = p.si_value(P_RHO)?;
    let mu = p.si_value(P_MU)?;
    let nu = mu / rho;

    // (1) Shear decay of a periodic 1D velocity wave by viscosity: exact e^{-nu k^2 t}.
    const NX: usize = 4;
    const NY: usize = 32;
    let length = 1.0;
    let dy = length / NY as f64;
    let dx = 0.25;
    let grid = Grid::new(
        [NX, NY, 1],
        [Length::new(dx), Length::new(dy), Length::new(1.0)],
        [true, true, true],
    )
    .map_err(lab_err)?;
    let mut solver = Solver::new(grid, Density::new(rho), KinematicViscosity::new(nu));
    let k_y = TAU / length;
    let u0 = 0.1;
    solver.set_face_velocity(0, |pos| Velocity::new(u0 * (k_y * pos[1].value()).sin()));
    let dt_visc = 0.2 * dy * dy / nu;
    let t_end = 2000.0;
    let steps = ((t_end / dt_visc).ceil() as usize).max(1);
    let dt = t_end / steps as f64;
    for _ in 0..steps {
        solver.step(Time::new(dt)).map_err(lab_err)?;
    }
    let decay_expected = (-nu * k_y * k_y * t_end).exp();
    let mut measured_amp: f64 = 0.0;
    let mut expected_amp: f64 = 0.0;
    let mut max_err: f64 = 0.0;
    for j in 0..NY {
        let y = (j as f64 + 0.5) * dy;
        let expected = u0 * (k_y * y).sin() * decay_expected;
        let num = solver.face_velocity(0, [0, j, 0]).value();
        measured_amp = measured_amp.max(num.abs());
        expected_amp = expected_amp.max(expected.abs());
        max_err = max_err.max((num - expected).abs());
    }

    // (2) Pressure-driven pipe flow: Newtonian (n = 1) PowerLaw with K = mu.
    const RADIUS: f64 = 0.002;
    const GRADIENT: f64 = 1200.0;
    let law = PowerLaw::new(Consistency::new(mu), 1.0).map_err(lab_err)?;
    let gradient = PressureGradient::new(GRADIENT);
    let q_pipe = pipe_flow_power_law(&law, gradient, Length::new(RADIUS))
        .map_err(lab_err)?
        .value();
    let q_hp = PI * GRADIENT * RADIUS.powi(4) / (8.0 * mu);
    let q_quad = power_law_pipe_flow_quadrature(mu, 1.0, GRADIENT, RADIUS, 1024);

    // (3) Porous medium: Darcy resistance K = nu / k_perm in a periodic box.
    // The steady balance K u = G gives u = G / K = G k_perm / nu.
    let k_perm = 1.0e-9; // m^2, 1 darcy ~ 1e-12 m^2; this is a coarse gravel (lab setting)
    let g_acc = 1.0; // m s^-2
    let darcy_k = nu / k_perm;
    let mut psolver = Solver::new(
        Grid::new(
            [2, 2, 1],
            [Length::new(1.0), Length::new(1.0), Length::new(1.0)],
            [true, true, true],
        )
        .map_err(lab_err)?,
        Density::new(rho),
        KinematicViscosity::new(nu),
    );
    psolver.set_darcy_resistance(|_| Frequency::new(darcy_k));
    psolver.set_body_acceleration([
        Acceleration::new(g_acc),
        Acceleration::new(0.0),
        Acceleration::new(0.0),
    ]);
    let dt_p = (0.1 / darcy_k).max(1e-8);
    let psteps = 200;
    for _ in 0..psteps {
        psolver.step(Time::new(dt_p)).map_err(lab_err)?;
    }
    let u_porous = psolver.face_velocity(0, [0, 0, 0]).value();
    let u_porous_expected = g_acc * k_perm / nu;
    let u_porous_steady = g_acc / darcy_k;

    // Flow curves for the report.
    let mut shear_series = Vec::new();
    for j in 0..NY {
        let y = (j as f64 + 0.5) * dy;
        shear_series.push((y, solver.face_velocity(0, [0, j, 0]).value()));
    }
    let mut pipe_profile = Vec::new();
    for s in 0..=64 {
        let r = RADIUS * s as f64 / 64.0;
        let u = GRADIENT * (RADIUS * RADIUS - r * r) / (4.0 * mu);
        pipe_profile.push((r * 1e3, u));
    }
    let mut porous_series = Vec::new();
    for s in 0..=20 {
        let t = s as f64 * dt_p;
        let frac = 1.0 - (-darcy_k * t).exp();
        porous_series.push((t, u_porous_expected * frac));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "viscous_shear_profile",
                "y (m)",
                "velocity (m s^-1)",
                shear_series,
            ),
            Series::new(
                "poiseuille_profile",
                "r (mm)",
                "axial velocity (m s^-1)",
                pipe_profile,
            ),
            Series::new(
                "darcy_startup",
                "time (s)",
                "velocity (m s^-1)",
                porous_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "viscous decay amplitude after 2000 s (m s^-1)",
                TERMS_VISC,
                (
                    Evidence::Analytic,
                    "periodic shear u = u0 sin(k y) decays as exp(-nu k^2 t) (Navier-Stokes)",
                ),
                measured_amp,
                expected_amp,
                2.0e-3,
            ),
            Check::absolute(
                "viscous profile max error (m s^-1)",
                TERMS_VISC,
                (
                    Evidence::Convergence,
                    "L-infinity difference from the analytic viscous decay at the final time",
                ),
                max_err,
                0.0,
                2.0e-4,
            ),
            Check::relative(
                "Hagen-Poiseuille pipe flow (m^3 s^-1)",
                TERMS_PRES,
                (
                    Evidence::Analytic,
                    "Q = pi G R^4 / (8 mu) for a Newtonian circular pipe",
                ),
                q_pipe,
                q_hp,
                1.0e-12,
            ),
            Check::relative(
                "pipe flow from Simpson velocity quadrature (m^3 s^-1)",
                TERMS_PRES,
                (
                    Evidence::Convergence,
                    "midpoint quadrature of the shear-rate profile reconstructed from tau = mu gamma_dot",
                ),
                q_quad,
                q_hp,
                1.0e-6,
            ),
            Check::relative(
                "Darcy porous steady velocity (m s^-1)",
                TERMS_POROUS,
                (
                    Evidence::Analytic,
                    "Darcy balance u = G / K = G k_perm / nu in a periodic box",
                ),
                u_porous,
                u_porous_expected,
                5.0e-2,
            ),
            Check::relative(
                "Darcy steady velocity after transient (m s^-1)",
                TERMS_POROUS,
                (
                    Evidence::Analytic,
                    "implicit Darcy factor integrates u = G/K (1 - exp(-K t)); 200 steps of 0.1/K",
                ),
                u_porous,
                u_porous_steady * (1.0 - (-20.0_f64).exp()),
                5.0e-2,
            ),
        ],
        warnings: vec![
            "多孔質の透過率 1e-9 m^2 は粗い砂利の実験室設定で、材料データではない。Darcy 則のみで Ergun の慣性項は含まない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab C: surface, capillary and gravity waves, breaking
// ---------------------------------------------------------------------------

/// Independent RK4 integration of the linear potential-flow vertical ODE
/// `phi'' = k^2 phi` on `[-h, 0]` with `phi(-h) = 0`, `phi'(-h) = 1`. The free-surface
/// condition gives `omega^2 = (g + sigma k^2/rho) k phi'(0)/phi(0)`.
fn dispersion_angular_frequency_ode(
    k: f64,
    gravity: f64,
    density: f64,
    sigma: f64,
    depth: f64,
    steps: usize,
) -> f64 {
    let h = depth / steps as f64;
    // No-penetration bottom: phi(-h) = 1 (arbitrary), phi'(-h) = 0.
    let (mut phi, mut dphi) = (1.0_f64, 0.0_f64);
    for _ in 0..steps {
        let k1 = (dphi, k * k * phi);
        let k2 = (dphi + 0.5 * h * k1.1, k * k * (phi + 0.5 * h * k1.0));
        let k3 = (dphi + 0.5 * h * k2.1, k * k * (phi + 0.5 * h * k2.0));
        let k4 = (dphi + h * k3.1, k * k * (phi + h * k3.0));
        phi += h * (k1.0 + 2.0 * k2.0 + 2.0 * k3.0 + k4.0) / 6.0;
        dphi += h * (k1.1 + 2.0 * k2.1 + 2.0 * k3.1 + k4.1) / 6.0;
    }
    let omega_sq = (gravity + sigma * k * k / density) * dphi / phi;
    omega_sq.sqrt()
}

/// Independent bisection for the deep-water wavenumber satisfying
/// `omega^2 = g k + sigma k^3 / rho`.
fn deep_k_independent(omega: f64, gravity: f64, density: f64, sigma: f64) -> f64 {
    let f = |k: f64| gravity * k + sigma * k * k * k / density - omega * omega;
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    while f(hi) < 0.0 {
        hi *= 2.0;
    }
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if f(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

fn waves(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_SURF: &[&str] = &["PH-05-035"];
    const TERMS_CAP: &[&str] = &["PH-05-036"];
    const TERMS_GRAV: &[&str] = &["PH-05-037"];
    const TERMS_BREAK: &[&str] = &["PH-05-038"];
    let rho = p.si_value(P_RHO)?;
    let sigma = p.si_value(P_SIGMA)?;
    let g = p.si_value(P_GRAVITY)?;
    let period = p.si_value(P_WAVE_PERIOD)?;
    let height = p.si_value(P_WAVE_HEIGHT)?;
    let break_scale = p.get_f64(P_BREAK_SCALE)?;

    let water = FluidProperties {
        gravity: Acceleration::new(g),
        density: Density::new(rho),
        surface_tension: WaveSurfaceTension::new(sigma),
    };
    let omega = TAU / period;
    let k = wavenumber_from_frequency(Frequency::new(omega), &water, WaterDepth::Infinite)
        .map_err(lab_err)?;
    let lambda = TAU / k.value();
    let amplitude = height / 2.0;

    // Phase-speed curve over wavelengths from capillary to gravity range.
    let mut speed_points = Vec::new();
    let mut speed_capillary_only = Vec::new();
    let mut speed_gravity_only = Vec::new();
    let no_sigma = FluidProperties {
        surface_tension: WaveSurfaceTension::new(0.0),
        ..water
    };
    let no_gravity = FluidProperties {
        gravity: Acceleration::new(0.0),
        ..water
    };
    for s in 0..=120 {
        let log_lambda = -3.0 + 5.0 * s as f64 / 120.0; // 1 mm .. 100 m
        let lam = 10.0_f64.powf(log_lambda);
        let kk = InverseLength::new(TAU / lam);
        speed_points.push((lam, phase_speed(kk, &water, WaterDepth::Infinite).value()));
        speed_capillary_only.push((
            lam,
            phase_speed(kk, &no_gravity, WaterDepth::Infinite).value(),
        ));
        speed_gravity_only.push((
            lam,
            phase_speed(kk, &no_sigma, WaterDepth::Infinite).value(),
        ));
    }

    // Single deep water wave surface profile for the current parameters.
    let mut profile_points = Vec::new();
    let mut stokes_points = Vec::new();
    for s in 0..=80 {
        let x = 3.0 * lambda * s as f64 / 80.0;
        let eta = amplitude * (k.value() * x).cos();
        profile_points.push((x, eta));
        let theta = k.value() * x;
        let stokes = second_order_elevation(Length::new(amplitude), k, theta).value();
        stokes_points.push((x, stokes));
    }

    // Camera image of the water surface: brightness follows the elevation (monotone).
    const IW: usize = 192;
    const IH: usize = 128;
    let width = 3.0 * lambda;
    let base = water_xyz();
    let mut shade = Vec::with_capacity(IW * IH);
    for _ in 0..IH {
        for ix in 0..IW {
            let x = width * (ix as f64 + 0.5) / IW as f64;
            let eta = amplitude * (k.value() * x).cos();
            let s = (0.5 + 0.4 * (eta / 4.0).tanh()).clamp(0.02, 0.98);
            shade.push(s);
        }
    }
    let image = camera_image(
        "water_waves",
        "深水表面波の海面（等エネルギー白色光・水の分光反射、3 波長分を 192 画素、明るさは水面変位 η を 4 m で正規化）",
        IW,
        IH,
        base,
        &shade,
        0.98,
    )?;
    // Read the crest spacing back from the middle row of the image.
    let row = IH / 2;
    let mut peaks: Vec<usize> = Vec::new();
    for ix in 1..IW - 1 {
        let a = f64::from(image.pixels[row * IW + ix - 1][1]);
        let b = f64::from(image.pixels[row * IW + ix][1]);
        let c = f64::from(image.pixels[row * IW + ix + 1][1]);
        if b > a && b >= c {
            peaks.push(ix);
        }
    }
    let crest_spacing = if peaks.len() >= 2 {
        let span_px = (peaks[peaks.len() - 1] - peaks[0]) as f64;
        let mean_px = span_px / (peaks.len() - 1) as f64;
        mean_px * width / IW as f64
    } else {
        f64::NAN
    };
    let k_independent = deep_k_independent(omega, g, rho, sigma);
    let lambda_independent = TAU / k_independent;

    // Independent check of the dispersion relation by integrating the vertical potential ODE.
    let depth_check = 20.0;
    let k_check = TAU / 30.0;
    let omega_ode = dispersion_angular_frequency_ode(k_check, g, rho, sigma, depth_check, 400);
    let omega_model = angular_frequency(
        InverseLength::new(k_check),
        &water,
        WaterDepth::Finite(Length::new(depth_check)),
    )
    .value();

    // Group velocity by independent finite difference of phase speed? Use analytic check at
    // k_check against the card formula derivative (g + 3 sigma k^2/rho)/(2 omega) tanh ...
    let derivative_expected = {
        let kh = k_check * depth_check;
        let t = kh.tanh();
        let sech2 = 1.0 - t * t;
        let base_val = g * k_check + sigma * k_check.powi(3) / rho;
        let dbase = g + 3.0 * sigma * k_check * k_check / rho;
        (dbase * t + base_val * depth_check * sech2) / (2.0 * omega_model)
    };
    let group_model = group_velocity(
        InverseLength::new(k_check),
        &water,
        WaterDepth::Finite(Length::new(depth_check)),
    )
    .value();

    // Minimum phase speed (capillary-gravity balance).
    let (c_min, k_m) = minimum_phase_speed(&water);
    let c_min_expected = (4.0 * g * sigma / rho).powf(0.25);
    let k_m_expected = (rho * g / sigma).sqrt();
    let lambda_m_expected = TAU * (sigma / (rho * g)).sqrt();
    let capillary_len = capillary_length(&water).value();

    // Gravity wave card check: deep-water wavelength for the period with surface tension zero.
    let omega_g = TAU / 10.0;
    let k_grav =
        wavenumber_from_frequency(Frequency::new(omega_g), &no_sigma, WaterDepth::Infinite)
            .map_err(lab_err)?
            .value();
    let lambda_grav = TAU / k_grav;
    let lambda_card = g * 100.0 / TAU;
    let phase_ratio = third_order_phase_speed(
        Acceleration::new(g),
        InverseLength::new(TAU / 50.0),
        Length::new(0.5),
    )
    .value()
        / phase_speed(
            InverseLength::new(TAU / 50.0),
            &no_sigma,
            WaterDepth::Infinite,
        )
        .value();
    let ka = TAU / 50.0 * 0.5;
    let phase_ratio_expected = 1.0 + 0.5 * ka * ka;

    // Breaking judgement.
    let threshold = 0.142 * break_scale;
    let just_below = deep_water_breaks(
        Length::new(threshold * 10.0 * 0.99),
        Length::new(10.0),
        Dimensionless::new(threshold),
    );
    let just_above = deep_water_breaks(
        Length::new(threshold * 10.0 * 1.01),
        Length::new(10.0),
        Dimensionless::new(threshold),
    );
    let xi_mid = surf_similarity(0.05, Length::new(1.0), Length::new(100.0));
    let xi_expected = 0.05_f64.tan() / (1.0_f64 / 100.0).sqrt();
    let breaker_spilling = classify_breaker(0.2) == BreakerType::Spilling;
    let breaker_plunging = classify_breaker(1.0) == BreakerType::Plunging;
    let breaker_surging = classify_breaker(3.0) == BreakerType::Surging;
    let break_binary = !just_below && just_above;

    let mut breaking_limit = Vec::new();
    for s in 0..=40 {
        let lam = 10.0 + 2.5 * s as f64;
        breaking_limit.push((lam, threshold * lam));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "phase_speed",
                "wavelength (m)",
                "phase speed (m s^-1)",
                speed_points,
            ),
            Series::new(
                "phase_speed_capillary_limit",
                "wavelength (m)",
                "phase speed, g = 0 (m s^-1)",
                speed_capillary_only,
            ),
            Series::new(
                "phase_speed_gravity_limit",
                "wavelength (m)",
                "phase speed, sigma = 0 (m s^-1)",
                speed_gravity_only,
            ),
            Series::new(
                "wave_profile",
                "x (m)",
                "surface elevation (m)",
                profile_points,
            ),
            Series::new(
                "stokes_profile",
                "x (m)",
                "second-order surface elevation (m)",
                stokes_points,
            ),
            Series::new(
                "breaking_limit",
                "wavelength (m)",
                "height limit (m)",
                breaking_limit,
            ),
        ],
        checks: vec![
            Check::relative(
                "dispersion angular frequency (s^-1)",
                TERMS_SURF,
                (
                    Evidence::Convergence,
                    "RK4 integration of phi'' = k^2 phi in depth with free-surface BC at k h = 2.09",
                ),
                omega_model,
                omega_ode,
                1.0e-6,
            ),
            Check::relative(
                "group velocity (m s^-1)",
                TERMS_SURF,
                (
                    Evidence::Analytic,
                    "d omega/dk = [(g + 3 sigma k^2/rho) tanh(kh) + (gk + sigma k^3/rho) h sech^2(kh)] / (2 omega)",
                ),
                group_model,
                derivative_expected,
                1.0e-9,
            ),
            Check::relative(
                "minimum phase speed (m s^-1)",
                TERMS_CAP,
                (
                    Evidence::Analytic,
                    "c_min = (4 g sigma / rho)^(1/4) at k_m = sqrt(rho g / sigma)",
                ),
                c_min.value(),
                c_min_expected,
                1.0e-9,
            ),
            Check::relative(
                "minimum-phase-speed wavenumber (m^-1)",
                TERMS_CAP,
                (
                    Evidence::Analytic,
                    "k_m = sqrt(rho g / sigma) from d(g/k + sigma k/rho)/dk = 0",
                ),
                k_m.value(),
                k_m_expected,
                1.0e-12,
            ),
            Check::relative(
                "capillary length (m)",
                TERMS_CAP,
                (
                    Evidence::Analytic,
                    "sqrt(sigma/(rho g)); minimum wavelength lambda_m = 2 pi l_c",
                ),
                capillary_len,
                lambda_m_expected / TAU,
                1.0e-12,
            ),
            Check::relative(
                "deep gravity-wave wavelength for T = 10 s (m)",
                TERMS_GRAV,
                (Evidence::Analytic, "lambda = g T^2 / (2 pi) with sigma = 0"),
                lambda_grav,
                lambda_card,
                1.0e-9,
            ),
            Check::relative(
                "Stokes third-order phase speed ratio at k a = 0.0628 (1)",
                TERMS_GRAV,
                (Evidence::Analytic, "c / c0 = 1 + (k a)^2 / 2 (Stokes 1847)"),
                phase_ratio,
                phase_ratio_expected,
                1.0e-9,
            ),
            Check::relative(
                "crest spacing read from image pixels (m)",
                TERMS_GRAV,
                (
                    Evidence::Analytic,
                    "pixel peak spacing compared with 2 pi / k from an independent bisection of omega^2 = g k + sigma k^3/rho",
                ),
                crest_spacing,
                lambda_independent,
                2.0 / IW as f64 * 3.0,
            ),
            Check::absolute(
                "breaking judgement is true just above the threshold (1)",
                TERMS_BREAK,
                (
                    Evidence::Analytic,
                    "Michell criterion H/L >= threshold: 0.99 vs 1.01 times the threshold",
                ),
                if break_binary { 1.0 } else { 0.0 },
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "surf similarity xi (1)",
                TERMS_BREAK,
                (Evidence::Analytic, "xi = tan(beta) / sqrt(H / L0)"),
                xi_mid,
                xi_expected,
                1.0e-12,
            ),
            Check::absolute(
                "breaker classification in the three Battjes bands (1)",
                TERMS_BREAK,
                (
                    Evidence::Analytic,
                    "xi = 0.2 spilling, 1.0 plunging, 3.0 surging at the card band edges 0.4 and 2.0",
                ),
                if breaker_spilling && breaker_plunging && breaker_surging {
                    1.0
                } else {
                    0.0
                },
                1.0,
                1.0e-12,
            ),
        ],
        warnings: vec![
            "分散関係は線形・非粘性のポテンシャル流。砕波の閾値 0.142 と帯 0.4/2.0 は文献未照合。"
                .into(),
            "画像の波面は 1 波長分の反射を明るさへ写した現象論的な可視化で、砕波の飛沫は描かない。"
                .into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab D: tsunami
// ---------------------------------------------------------------------------

fn tsunami(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-039"];
    let depth = p.si_value(P_TSUNAMI_DEPTH)?;
    let amp = p.si_value(P_TSUNAMI_AMP)?;
    let period = p.si_value(P_TSUNAMI_PERIOD)?;
    let slope = p.si_value(P_TSUNAMI_SLOPE)?;
    let g = p.si_value(P_GRAVITY)?;
    let gravity = Acceleration::new(g);

    let c_model = wave_speed(Length::new(depth), gravity)
        .map_err(lab_err)?
        .value();
    let c_expected = (g * depth).sqrt();
    let a_shallow = green_law_amplitude(Length::new(amp), Length::new(4.0), Length::new(1.0))
        .map_err(lab_err)?
        .value();
    let a_shallow_expected = amp * 2.0_f64.sqrt();
    let kh = 0.01;
    let disp_err = dispersion_phase_speed_error(Length::new(depth), Length::new(TAU * depth / kh))
        .map_err(lab_err)?;
    let disp_expected = kh * kh / 6.0;

    let omega = TAU / period;
    let phase = 0.7;
    let t_snap = 0.25 * period;
    let shoreline = carrier_greenspan_linear_eta(
        Length::new(amp),
        Length::new(0.0),
        Time::new(t_snap),
        gravity,
        slope,
        Frequency::new(omega),
        phase,
    )
    .map_err(lab_err)?
    .value();
    let shoreline_expected = amp * (omega * t_snap - phase).sin();

    // Independent J0 by numerical integral of the Bessel representation (1/pi int cos(k sin phi)).
    let x_probe = -500.0;
    let h_probe = -slope * x_probe;
    let k_probe = 2.0 * omega / (g * slope) * (g * h_probe).sqrt();
    let nquad = 4000usize;
    let hq = PI / nquad as f64;
    let mut j0_sum = 0.0;
    for i in 0..=nquad {
        let phi = i as f64 * hq;
        let w = if i == 0 || i == nquad {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        j0_sum += w * (k_probe * phi.sin()).cos();
    }
    let j0_num = j0_sum * hq / (3.0 * PI);
    let eta_probe = carrier_greenspan_linear_eta(
        Length::new(amp),
        Length::new(x_probe),
        Time::new(t_snap),
        gravity,
        slope,
        Frequency::new(omega),
        phase,
    )
    .map_err(lab_err)?
    .value();
    let eta_probe_expected = amp * j0_num * (omega * t_snap - phase).sin();

    // Small 1D periodic shallow-water run: a Gaussian hump at rest splits into two
    // long waves travelling at sqrt(g h).
    const NX: usize = 256;
    const DOMAIN: f64 = 1.2e6;
    let dx = DOMAIN / NX as f64;
    let grid = SwGrid::new(NX, 1, Length::new(dx), Length::new(dx)).map_err(lab_err)?;
    let mut config = ShallowWaterConfig::new(gravity);
    config.order = SpatialOrder::Second;
    config.cfl = 0.35;
    config.boundaries = Boundaries::periodic();
    let bed = vec![Length::new(0.0); NX];
    let x0 = 0.5 * DOMAIN;
    let width = 5.0 * dx;
    let depths: Vec<Length<f64>> = (0..NX)
        .map(|i| {
            let x = grid.centre_x(i).value();
            let bump = amp * (-0.5 * ((x - x0) / width).powi(2)).exp();
            Length::new(depth + bump)
        })
        .collect();
    let mut state = ShallowWater2D::new(grid, &bed, config).map_err(lab_err)?;
    state.set_depth(&depths).map_err(lab_err)?;
    let mass0 = state.total_mass().value();
    let c_nominal = (g * depth).sqrt();
    let t_sim = 3.0 * width / c_nominal + 0.1 * period;
    state.advance(Time::new(t_sim)).map_err(lab_err)?;
    let mass1 = state.total_mass().value();
    let mut eta_series = Vec::new();
    let dh: Vec<f64> = (0..NX)
        .map(|i| state.depth_at(i, 0).value() - depth)
        .collect();
    for (i, &d_i) in dh.iter().enumerate() {
        let x = grid.centre_x(i).value();
        eta_series.push((x * 1e-3, d_i));
    }
    // Find the left and right travelling pulses (the initial positive bump splits into two
    // positive pulses at x0 - c t and x0 + c t).
    let mut max_left = (f64::NEG_INFINITY, f64::NAN);
    let mut max_right = (f64::NEG_INFINITY, f64::NAN);
    for i in 1..NX - 1 {
        let x = grid.centre_x(i).value();
        if x < x0 - 2.0 * width && dh[i] >= dh[i - 1] && dh[i] >= dh[i + 1] && dh[i] > max_left.0 {
            max_left = (dh[i], x);
        }
        if x > x0 + 2.0 * width && dh[i] >= dh[i - 1] && dh[i] >= dh[i + 1] && dh[i] > max_right.0 {
            max_right = (dh[i], x);
        }
    }
    let pulse_speed = if max_left.0 > 0.0 && max_right.0 > 0.0 {
        (max_right.1 - max_left.1) / (2.0 * t_sim)
    } else {
        f64::NAN
    };

    // Camera snapshot of the ocean surface (elevation anomaly as brightness).
    const IW: usize = 192;
    const IH: usize = 128;
    let base = water_xyz();
    let mut shade = Vec::with_capacity(IW * IH);
    for _ in 0..IH {
        for ix in 0..IW {
            let x = DOMAIN * (ix as f64 + 0.5) / IW as f64;
            let i = ((x / dx) as usize).min(NX - 1);
            let s = (0.5 + 0.4 * (dh[i] / amp.max(1e-9)).tanh()).clamp(0.02, 0.98);
            shade.push(s);
        }
    }
    let image = camera_image(
        "tsunami_surface",
        "津波の海面変位のスナップショット（1.2×10^3 km を 192 画素、明るさは η/振幅 を ±1 で tanh 写像、白 = 盛り上がり）",
        IW,
        IH,
        base,
        &shade,
        0.98,
    )?;
    let row = IH / 2;
    let mut max_l = (-1.0_f64, 0.0_f64);
    let mut max_r = (-1.0_f64, 0.0_f64);
    for ix in 1..IW - 1 {
        let b = f64::from(image.pixels[row * IW + ix][1]);
        let bl = f64::from(image.pixels[row * IW + ix - 1][1]);
        let br = f64::from(image.pixels[row * IW + ix + 1][1]);
        let x = DOMAIN * (ix as f64 + 0.5) / IW as f64;
        if x < x0 - 2.0 * width && b > bl && b >= br && b > max_l.0 {
            max_l = (b, x);
        }
        if x > x0 + 2.0 * width && b > bl && b >= br && b > max_r.0 {
            max_r = (b, x);
        }
    }
    let image_speed = if max_l.0 > 0.0 && max_r.0 > 0.0 {
        (max_r.1 - max_l.1) / (2.0 * t_sim)
    } else {
        f64::NAN
    };

    let mut shoreline_profile = Vec::new();
    for s in 0..=80 {
        let x = -5000.0 * s as f64 / 80.0;
        let eta = carrier_greenspan_linear_eta(
            Length::new(amp),
            Length::new(x),
            Time::new(t_snap),
            gravity,
            slope,
            Frequency::new(omega),
            phase,
        )
        .map_err(lab_err)?
        .value();
        shoreline_profile.push((x * 1e-3, eta));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "tsunami_elevation",
                "x (km)",
                "surface elevation anomaly (m)",
                eta_series,
            ),
            Series::new(
                "carrier_greenspan_shore_profile",
                "x (km)",
                "surface elevation (m)",
                shoreline_profile,
            ),
        ],
        checks: vec![
            Check::relative(
                "long-wave speed sqrt(g h) (m s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "nondispersive shallow-water speed sqrt(g h)",
                ),
                c_model,
                c_expected,
                1.0e-12,
            ),
            Check::relative(
                "Green's law amplitude amplification (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "A/A0 = (h/h0)^(-1/4) from constant energy flux; h/h0 = 1/4 gives sqrt(2)",
                ),
                a_shallow,
                a_shallow_expected,
                1.0e-12,
            ),
            Check::relative(
                "dispersion phase-speed error at kh = 0.01 (1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "1 - sqrt(tanh x / x) = x^2 / 6 - 19 x^4 / 360 + ... at x = 0.01",
                ),
                disp_err,
                disp_expected,
                1.0e-3,
            ),
            Check::absolute(
                "shoreline elevation from Carrier-Greenspan (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "at x = 0 J0(0) = 1 so eta(0,t) = eta_max sin(omega t - psi)",
                ),
                shoreline,
                shoreline_expected,
                1.0e-12,
            ),
            Check::relative(
                "Carrier-Greenspan elevation at x = -500 m (m)",
                TERMS,
                (
                    Evidence::Convergence,
                    "J0(k) evaluated independently by Simpson integral of (1/pi) int cos(k sin phi) dphi",
                ),
                eta_probe,
                eta_probe_expected,
                2.0e-3,
            ),
            Check::relative(
                "mass conservation in the shallow-water run (1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "periodic finite-volume shallow-water solver conserves total mass",
                ),
                mass1 / mass0,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "splitting pulse speed in the shallow-water run (m s^-1)",
                TERMS,
                (
                    Evidence::Convergence,
                    "distance between the two travelling wave peaks divided by 2 t, compared with sqrt(g h)",
                ),
                pulse_speed,
                c_expected,
                3.0e-2,
            ),
            Check::relative(
                "pulse speed read from image pixels (m s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "brightness peak separation of the rendered surface divided by 2 t, compared with sqrt(g h)",
                ),
                image_speed,
                c_expected,
                5.0e-2,
            ),
        ],
        warnings: vec![
            "津波の線形理論と浅水ソルバの 1 次元周期実験。海底摩擦・遡上・砕波は含まない。Carrier-Greenspan の J0 式は副次資料による（未照合）。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab E: droplet formation and Plateau-Rayleigh instability
// ---------------------------------------------------------------------------

/// Modified Bessel `I0` and `I1` by the integral representations on `[0, pi]`.
fn bessel_i0_i1_integral(x: f64) -> (f64, f64) {
    const N: usize = 160;
    let h = PI / N as f64;
    let i0f = |t: f64| (x * t.cos()).exp();
    let i1f = |t: f64| (x * t.cos()).exp() * t.cos();
    let mut s0 = i0f(0.0) + i0f(PI);
    let mut s1 = i1f(0.0) + i1f(PI);
    for i in 1..N {
        let t = i as f64 * h;
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        s0 += w * i0f(t);
        s1 += w * i1f(t);
    }
    (s0 * h / (3.0 * PI), s1 * h / (3.0 * PI))
}

fn dispersion_factor_independent(x: f64) -> f64 {
    if x == 0.0 {
        return 0.0;
    }
    let (i0, i1) = bessel_i0_i1_integral(x);
    x * (1.0 - x * x) * i1 / i0
}

fn plateau_rayleigh_xmax_independent() -> f64 {
    // Golden-section search of x(1 - x^2) I1/I0 on (0, 1).
    let g = (5.0_f64.sqrt() - 1.0) / 2.0;
    let (mut a, mut b) = (0.0_f64, 1.0_f64);
    let mut c = b - g * (b - a);
    let mut d = a + g * (b - a);
    for _ in 0..60 {
        if dispersion_factor_independent(c) < dispersion_factor_independent(d) {
            a = c;
            c = d;
            d = a + g * (b - a);
        } else {
            b = d;
            d = c;
            c = b - g * (b - a);
        }
    }
    0.5 * (a + b)
}

fn drops_plateau_rayleigh(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_DROP: &[&str] = &["PH-05-040"];
    const TERMS_PR: &[&str] = &["PH-05-060"];
    let rho = p.si_value(P_RHO)?;
    let sigma = p.si_value(P_SIGMA)?;
    let a = p.si_value(P_COLUMN_RADIUS)?;
    let nozzle = p.si_value(P_NOZZLE_RADIUS)?;
    let g = p.si_value(P_GRAVITY)?;

    let rho_d = Density::new(rho);
    let sigma_d = DispersedTension::new(sigma);
    let a_len = Length::new(a);
    let mode = most_unstable_mode(a_len, rho_d, sigma_d).map_err(lab_err)?;
    let x_max_ind = plateau_rayleigh_xmax_independent();
    let scale = sigma / (rho * a * a * a);
    let growth_expected = (scale * dispersion_factor_independent(x_max_ind)).sqrt();

    let mut growth_curve = Vec::new();
    for s in 1..=100 {
        let x = 1.2 * s as f64 / 100.0;
        let k = InverseLength::new(x / a);
        let w2 = plateau_rayleigh_omega_squared(k, a_len, rho_d, sigma_d)
            .map_err(lab_err)?
            .value();
        growth_curve.push((x, w2.max(0.0).sqrt()));
    }
    let cutoff = plateau_rayleigh_omega_squared(InverseLength::new(1.0 / a), a_len, rho_d, sigma_d)
        .map_err(lab_err)?
        .value();

    // Droplet formation: Laplace pressure and Tate's law drop size.
    let r_drop = Length::new(1.0e-3);
    let lap = laplace_pressure(sigma_d, r_drop).map_err(lab_err)?;
    let lap_expected = 2.0 * sigma / r_drop.value();
    let drop_mass =
        tate_drop_mass(Length::new(nozzle), sigma_d, Acceleration::new(g)).map_err(lab_err)?;
    let drop_volume = tate_drop_volume(Length::new(nozzle), sigma_d, rho_d, Acceleration::new(g))
        .map_err(lab_err)?;
    let weight = drop_mass.value() * g;
    let surface_force = TAU * nozzle * sigma;
    let volume_expected = drop_mass.value() / rho;
    let drop_radius = (3.0 * drop_volume.value() / (4.0 * PI)).cbrt();
    let spacing = mode.wavelength.value();

    // Camera image of three water drops on a dark background; centers spaced at lambda_max.
    const IW: usize = 192;
    const IH: usize = 128;
    let domain_w = 4.0 * spacing;
    let domain_h = domain_w * IH as f64 / IW as f64;
    let base = water_xyz();
    let mut shade = vec![0.12_f64; IW * IH];
    let centers = [spacing, 2.0 * spacing, 3.0 * spacing];
    for iy in 0..IH {
        let y = (iy as f64 + 0.5) / IH as f64 * domain_h;
        for ix in 0..IW {
            let x = (ix as f64 + 0.5) / IW as f64 * domain_w;
            let mut inside = 0.0_f64;
            for &cx in &centers {
                let r = ((x - cx).powi(2) + (y - 0.5 * domain_h).powi(2)).sqrt();
                if r < drop_radius {
                    inside = 1.0;
                }
            }
            shade[iy * IW + ix] = if inside > 0.0 { 0.9 } else { 0.12 };
        }
    }
    let image = camera_image(
        "droplet_row",
        "液滴の列（暗い背景に水の分光反射、幅 4 λ_max = 36 mm、3 個の球形滴、輝度 0.12–0.9）",
        IW,
        IH,
        base,
        &shade,
        0.9,
    )?;
    // Read the droplet spacing back from column brightness peaks in the middle row.
    let row = IH / 2;
    let mut column_sum = vec![0.0_f64; IW];
    for (ix, slot) in column_sum.iter_mut().enumerate() {
        *slot = f64::from(image.pixels[row * IW + ix][1]);
    }
    let peak_level = 0.5
        * (column_sum.iter().cloned().fold(f64::MIN, f64::max)
            + column_sum.iter().cloned().fold(f64::MAX, f64::min));
    let mut centers_px = Vec::new();
    let mut i = 0;
    while i < IW {
        if column_sum[i] > peak_level {
            let start = i;
            while i < IW && column_sum[i] > peak_level {
                i += 1;
            }
            centers_px.push(0.5 * (start + i - 1) as f64);
        } else {
            i += 1;
        }
    }
    let spacing_px_measured = if centers_px.len() >= 2 {
        (centers_px[centers_px.len() - 1] - centers_px[0]) / (centers_px.len() - 1) as f64
            * domain_w
            / IW as f64
    } else {
        f64::NAN
    };

    let mut drop_curve = Vec::new();
    for s in 0..=40 {
        let ra = 0.5e-3 + 4.5e-3 * s as f64 / 40.0;
        let m = tate_drop_mass(Length::new(ra), sigma_d, Acceleration::new(g)).map_err(lab_err)?;
        drop_curve.push((ra * 1e3, m.value() * 1e3));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "plateau_rayleigh_growth",
                "x = k a (1)",
                "growth rate omega (s^-1)",
                growth_curve,
            ),
            Series::new(
                "tate_drop_mass",
                "nozzle radius (mm)",
                "drop mass (g)",
                drop_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "fastest Plateau-Rayleigh wavenumber x (1)",
                TERMS_PR,
                (
                    Evidence::Convergence,
                    "independent golden-section maximum using Simpson quadrature of I1/I0 integral representation",
                ),
                mode.x.value(),
                x_max_ind,
                1.0e-4,
            ),
            Check::relative(
                "fastest growth rate (s^-1)",
                TERMS_PR,
                (
                    Evidence::Convergence,
                    "sqrt(sigma/(rho a^3) * x(1-x^2) I1(x)/I0(x)) with integral-representation Bessel functions",
                ),
                mode.growth_rate.value(),
                growth_expected,
                1.0e-4,
            ),
            Check::absolute(
                "cutoff omega^2 at k a = 1 (s^-2)",
                TERMS_PR,
                (
                    Evidence::Analytic,
                    "factor (1 - x^2) vanishes at x = 1; omega^2 = 0 within the scale",
                ),
                cutoff,
                0.0,
                1.0e-9 * scale.max(1.0),
            ),
            Check::relative(
                "Laplace pressure of a 1 mm drop (Pa)",
                TERMS_DROP,
                (
                    Evidence::Analytic,
                    "2 sigma / R",
                ),
                lap.value(),
                lap_expected,
                1.0e-12,
            ),
            Check::relative(
                "Tate drop weight vs surface force (N)",
                TERMS_DROP,
                (
                    Evidence::Invariant,
                    "m g = 2 pi a sigma from vertical force balance at detaching drop",
                ),
                weight,
                surface_force,
                1.0e-12,
            ),
            Check::relative(
                "drop volume from mass / density (m^3)",
                TERMS_DROP,
                (
                    Evidence::Analytic,
                    "V = m / rho",
                ),
                drop_volume.value(),
                volume_expected,
                1.0e-12,
            ),
            Check::relative(
                "droplet spacing read from image pixels (m)",
                TERMS_PR,
                (
                    Evidence::Analytic,
                    "centre spacing of bright droplets in the rendered image compared with lambda_max = 2 pi / k_max",
                ),
                spacing_px_measured,
                spacing,
                3.0 * domain_w / IW as f64,
            ),
        ],
        warnings: vec![
            "Plateau-Rayleigh は無粘性の線形分散関係。滴形成は Tate 則（Harkins-Brown 補正なしの上限）と Laplacian 圧の球形近似。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab F: Marangoni film flow
// ---------------------------------------------------------------------------

fn marangoni(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-061"];
    let rho = p.si_value(P_RHO)?;
    let sigma = p.si_value(P_SIGMA)?;
    let mu = p.si_value(P_MU)?;
    let scale = p.get_f64(P_MARANGONI)?;
    let h = p.si_value(P_FILM_THICKNESS)?;
    if !(scale >= 0.0 && h > 0.0) {
        return Err(LabError("invalid Marangoni inputs".into()));
    }
    let gradient = 0.1 * scale; // Pa (surface tension gradient)
    let mu_typed = DynamicViscosity::new(mu);
    let g_typed = SurfaceTensionGradient::new(gradient);

    let u_surface = marangoni_free_film_surface_velocity(g_typed, mu_typed, Length::new(h))
        .map_err(lab_err)?
        .value();
    let q_model = marangoni_free_film_flux(g_typed, mu_typed, Length::new(h))
        .map_err(lab_err)?
        .value();
    let u_closed = marangoni_closed_layer_surface_velocity(g_typed, mu_typed, Length::new(h))
        .map_err(lab_err)?
        .value();
    let n = 80usize;
    let dy = h / n as f64;
    let mut profile = Vec::with_capacity(n + 1);
    let mut profile_closed = Vec::with_capacity(n + 1);
    let mut free_vals = Vec::with_capacity(n + 1);
    let mut closed_vals = Vec::with_capacity(n + 1);
    for i in 0..=n {
        let y = i as f64 * dy;
        let uf =
            marangoni_free_film_velocity_profile(g_typed, mu_typed, Length::new(h), Length::new(y))
                .map_err(lab_err)?
                .value();
        let uc = marangoni_closed_layer_velocity_profile(
            g_typed,
            mu_typed,
            Length::new(h),
            Length::new(y),
        )
        .map_err(lab_err)?
        .value();
        profile.push((y * 1e3, uf * 1e3));
        profile_closed.push((y * 1e3, uc * 1e3));
        free_vals.push(uf);
        closed_vals.push(uc);
    }
    let q_quad = simpson(&free_vals, dy);
    let closed_net = simpson(&closed_vals, dy);

    // Reverse sign of the gradient: velocity must reverse (sign check).
    let u_reverse = marangoni_free_film_surface_velocity(
        SurfaceTensionGradient::new(-gradient),
        mu_typed,
        Length::new(h),
    )
    .map_err(lab_err)?
    .value();

    // Periodic film solver with a small thickness modulation and the Marangoni flux.
    let props = FilmProperties::new(
        Density::new(rho),
        DynamicViscosity::new(mu),
        SurfaceTension::new(sigma),
        Acceleration::new(0.0),
        Dimensionless::new(0.0),
    )
    .map_err(lab_err)?;
    const NC: usize = 32;
    let length = 0.01;
    let dx = length / NC as f64;
    let initial: Vec<Length> = (0..NC)
        .map(|i| {
            let x = (i as f64 + 0.5) * dx;
            Length::new(h * (1.0 + 0.1 * (TAU * x / length).cos()))
        })
        .collect();
    let gradient_values = vec![SurfaceTensionGradient::new(gradient); NC];
    let mut film = FilmSolver::new(
        &props,
        Length::new(length),
        &initial,
        Some(&gradient_values),
    )
    .map_err(lab_err)?;
    let area0 = film.area_per_width().value();
    let dt = 0.001 * (h / 1e-4).powi(2) * (mu / 1e-3) / (scale.max(0.05) + 0.1);
    let steps = 12;
    for _ in 0..steps {
        film.step(Time::new(dt)).map_err(lab_err)?;
    }
    let area1 = film.area_per_width().value();
    let thickness = film.thickness();
    let mut film_series = Vec::with_capacity(NC);
    for (i, ht) in thickness.iter().enumerate() {
        film_series.push(((i as f64 + 0.5) * dx * 1e3, ht.value() * 1e3));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "marangoni_free_profile",
                "height y (mm)",
                "velocity u (mm s^-1)",
                profile,
            ),
            Series::new(
                "marangoni_closed_profile",
                "height y (mm)",
                "velocity u (mm s^-1)",
                profile_closed,
            ),
            Series::new(
                "marangoni_film_thickness",
                "x (mm)",
                "film thickness (mm)",
                film_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "free-film flux equals integral of its profile (m^2 s^-1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "Q = integral_0^h u(y) dy checked by Simpson quadrature of the model profile",
                ),
                q_quad,
                q_model,
                1.0e-8,
            ),
            Check::relative(
                "free-film surface speed u_s = G h / mu (m s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Stokes balance mu u'' = 0, u(0)=0, mu u'(h)=G gives u(y)=G y/mu",
                ),
                u_surface,
                gradient * h / mu,
                1.0e-12,
            ),
            Check::absolute(
                "closed-layer net flux (m^2 s^-1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "zero net flux with pressure gradient 3G/(2d): integral of profile must vanish",
                ),
                closed_net,
                0.0,
                1.0e-10 * u_closed.abs().max(1e-12) * h,
            ),
            Check::relative(
                "closed-layer surface speed u_s = G d / (4 mu) (m s^-1)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Stokes flow between no-slip wall and free surface with zero net flux",
                ),
                u_closed,
                gradient * h / (4.0 * mu),
                1.0e-12,
            ),
            Check::relative(
                "surface speed reverses when the gradient is reversed (m s^-1)",
                TERMS,
                (
                    Evidence::Invariant,
                    "u_s(-G) = -u_s(G) from linearity of the Marangoni shear stress",
                ),
                u_reverse,
                -u_surface,
                1.0e-12,
            ),
            Check::relative(
                "periodic film area conserved by ETD2RK (m^2)",
                TERMS,
                (
                    Evidence::Invariant,
                    "periodic finite-film solver conserves integral h dx",
                ),
                area1,
                area0,
                1.0e-10,
            ),
        ],
        warnings: vec![
            "表面張力勾配 0.1 Pa は実験室の基準値で、水-エタノール混合液の実測値ではない（カード PH-05-061 の物性も未照合）。".into(),
            "薄膜ソルバは等温の薄膜方程式で、蒸発・濃度輸送は含まない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab G: buoyancy and natural convection
// ---------------------------------------------------------------------------

fn buoyancy_natural(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_BUOY: &[&str] = &["PH-05-029"];
    const TERMS_NAT: &[&str] = &["PH-05-029", "PH-05-030"];
    let scale = p.get_f64(P_BUOY_SCALE)?;
    let delta_t = p.si_value(P_DELTA_T)?;
    let g = p.si_value(P_GRAVITY)?;
    let t_ref = 300.0_f64;
    let beta_air = 1.0 / t_ref; // ideal gas at 300 K
    let gb = g * beta_air * scale;

    // Single periodic box test: uniform hot fluid accelerates upward by g beta (T - T_ref) dt.
    let grid1 = Grid::new(
        [2, 2, 1],
        [Length::new(1.0), Length::new(1.0), Length::new(1.0)],
        [true, true, true],
    )
    .map_err(lab_err)?;
    let solver1 = Solver::new(
        grid1.clone(),
        Density::new(1.0),
        KinematicViscosity::new(0.1),
    );
    let mut energy1 = Energy::new(grid1, KinematicViscosity::new(1.0));
    energy1.set_field(|_| Temperature::new(t_ref + 0.5 * delta_t));
    let mut b1 = Boussinesq::new(solver1, energy1, move |t| gb * (t - t_ref));
    let dt1 = 0.01;
    b1.step(Time::new(dt1)).map_err(lab_err)?;
    let v_up = b1.solver().face_velocity(1, [0, 0, 0]).value();
    let v_expected = gb * 0.5 * delta_t * dt1;

    // Closed cavity (12 x 12) heated on x = 0 and cooled on x = 1, gravity along y.
    const N: usize = 12;
    let h = 1.0 / N as f64;
    let grid = Grid::new(
        [N, N, 1],
        [Length::new(h), Length::new(h), Length::new(1.0)],
        [false, false, true],
    )
    .map_err(lab_err)?;
    let build = |buoy_scale: f64| -> Result<Boussinesq, LabError> {
        let solver = Solver::new(
            grid.clone(),
            Density::new(1.0),
            KinematicViscosity::new(0.71),
        );
        let mut energy = Energy::new(grid.clone(), KinematicViscosity::new(1.0));
        let t_hot = t_ref + 0.5 * delta_t;
        let t_cold = t_ref - 0.5 * delta_t;
        energy.set_wall(0, 0, Wall::Dirichlet(t_hot));
        energy.set_wall(0, 1, Wall::Dirichlet(t_cold));
        energy.set_field(|x| Temperature::new(t_ref + delta_t * (0.5 - x[0].value())));
        let gb_local = g * beta_air * buoy_scale;
        Ok(Boussinesq::new(solver, energy, move |t| {
            gb_local * (t - t_ref)
        }))
    };
    let mut model = build(scale)?;
    let dt = 0.25 * h * h / 0.71;
    let steps = 40usize;
    let mut ke_series = Vec::new();
    let mut heat_total = 0.0_f64;
    let e0 = model.energy().stored();
    for s in 0..=steps {
        let ke = model.solver().kinetic_energy().value();
        ke_series.push((s as f64 * dt, ke));
        if s < steps {
            heat_total += model.step(Time::new(dt)).map_err(lab_err)?;
        }
    }
    let e1 = model.energy().stored();
    let ke_final = model.solver().kinetic_energy().value();

    // Zero-buoyancy reference: the conducting profile is steady and no flow develops.
    let mut reference = build(0.0)?;
    for _ in 0..steps {
        reference.step(Time::new(dt)).map_err(lab_err)?;
    }
    let ke_zero = reference.solver().kinetic_energy().value();

    // Vertical buoyancy sign from the temperature field: warm fluid has positive acceleration.
    let mut warm_up = 0.0_f64;
    let mut count = 0usize;
    for j in 0..N {
        for i in 0..N {
            let t = model.energy().temperature([i, j, 0]).value();
            let vy = model.solver().cell_velocity([i, j, 0])[1].value();
            if t > t_ref {
                warm_up += vy;
                count += 1;
            }
        }
    }
    let warm_mean = warm_up / count.max(1) as f64;

    Ok(LabOutput {
        series: vec![Series::new(
            "kinetic_energy",
            "time (s)",
            "kinetic energy per unit density (m^2 s^-2)",
            ke_series,
        )],
        checks: vec![
            Check::relative(
                "periodic uniform-fluid upward acceleration (m s^-1)",
                TERMS_BUOY,
                (
                    Evidence::Analytic,
                    "one step from rest gives v_y = g beta (T - T_ref) dt from the Boussinesq buoyancy term",
                ),
                v_up,
                v_expected,
                1.0e-6,
            ),
            Check::absolute(
                "closed-box heat input with adiabatic walls (K m^3)",
                TERMS_NAT,
                (
                    Evidence::Invariant,
                    "all walls are adiabatic so the energy flux through walls is exactly zero",
                ),
                heat_total,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "closed-box stored thermal energy change (K m^3)",
                TERMS_NAT,
                (
                    Evidence::Invariant,
                    "stored energy is conserved for adiabatic walls; drift is round-off only",
                ),
                e1 - e0,
                0.0,
                1.0e-10 * e0.abs().max(1.0),
            ),
            Check::relative(
                "flow is generated only when buoyancy is nonzero (1)",
                TERMS_NAT,
                (
                    Evidence::Analytic,
                    "no-buoyancy conduction reference stays at rest while positive buoyancy drives a flow",
                ),
                if ke_final > 0.0 && ke_zero == 0.0 {
                    1.0
                } else {
                    0.0
                },
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "warm fluid rises: mean v_y in warm cells vs a cold reference (m s^-1)",
                TERMS_BUOY,
                (
                    Evidence::Analytic,
                    "positive upward buoyancy g beta (T - T_ref) must give positive mean vertical velocity in T > T_ref cells",
                ),
                if warm_mean > 0.0 { 1.0 } else { 0.0 },
                1.0,
                1.0e-12,
            ),
        ],
        warnings: vec![
            "ブシネスク近似の 12×12 閉鎖 Cavity 実験（空気、Pr=0.71、T_ref=300 K、β=1/T_ref）。Ra の臨界値や乱流 Nu–Ra 相関の検証ではない。".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
///
/// Terms: PH-05-025, PH-05-026, PH-05-027, PH-05-028, PH-05-029, PH-05-030,
/// PH-05-035, PH-05-036, PH-05-037, PH-05-038, PH-05-039, PH-05-040, PH-05-047,
/// PH-05-060, PH-05-061
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "fluid.existing_s05_b.diffusion_advection",
            title: "染料の拡散と移流",
            terms: &["PH-05-025", "PH-05-026"],
            params: LAB_ADV_PARAMS,
            run: diffusion_advection,
        },
        Lab {
            id: "fluid.existing_s05_b.viscous_pressure_porous",
            title: "粘性・圧力勾配流・多孔質流れ",
            terms: &["PH-05-027", "PH-05-028", "PH-05-047"],
            params: LAB_VISC_PARAMS,
            run: viscous_pressure_porous,
        },
        Lab {
            id: "fluid.existing_s05_b.waves",
            title: "表面波・毛管波・重力波・砕波",
            terms: &["PH-05-035", "PH-05-036", "PH-05-037", "PH-05-038"],
            params: LAB_WAVE_PARAMS,
            run: waves,
        },
        Lab {
            id: "fluid.existing_s05_b.tsunami",
            title: "津波の伝播と浅水波",
            terms: &["PH-05-039"],
            params: LAB_TSUNAMI_PARAMS,
            run: tsunami,
        },
        Lab {
            id: "fluid.existing_s05_b.drops_plateau_rayleigh",
            title: "液滴形成とプラトー・レイリー不安定性",
            terms: &["PH-05-040", "PH-05-060"],
            params: LAB_DROPS_PARAMS,
            run: drops_plateau_rayleigh,
        },
        Lab {
            id: "fluid.existing_s05_b.marangoni",
            title: "マランゴニ対流",
            terms: &["PH-05-061"],
            params: LAB_MARANGONI_PARAMS,
            run: marangoni,
        },
        Lab {
            id: "fluid.existing_s05_b.buoyancy_natural",
            title: "浮力対流と自然対流",
            terms: &["PH-05-029", "PH-05-030"],
            params: LAB_BUOY_PARAMS,
            run: buoyancy_natural,
        },
    ]
}
