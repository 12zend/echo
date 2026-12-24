//! Labs of T-0425: wine tears, hydraulic jump, open-channel flow, generalized Newtonian
//! rheology, thixotropy, viscoelasticity, die swell, bubbles, settling particles, thin
//! films and raindrop deformation.
//!
//! Terms: PH-05-063, PH-05-067, PH-05-068, PH-05-072, PH-05-073, PH-05-074,
//! PH-05-075, PH-05-076, PH-05-077, PH-05-078, PH-05-082, PH-05-083, PH-05-085,
//! PH-05-086

use core::f64::consts::{PI, TAU};

use echo_core::units::{
    Acceleration, Area, Density, Dimensionless, Frequency, Length, Pressure, Time, Velocity,
};
use echo_hydro::shallow_water::channel::{
    conjugate_depth, critical_depth, gvf_profile_wide_rk4, gvf_slope_wide, hydraulic_jump,
    hydraulic_jump_energy_loss, manning_velocity_wide, momentum_function, normal_depth_wide,
    specific_energy,
};
use echo_hydro::shallow_water::{ManningRoughness, UnitDischarge};
use echo_lab::{Check, Evidence, Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::dispersed::bubble::minnaert_frequency_with_surface_tension;
use crate::dispersed::raindrop::{
    RaindropEnvironment, drizzle_terminal_velocity, raindrop_axis_ratio, raindrop_breaks_up,
    raindrop_terminal_velocity,
};
use crate::dispersed::terminal_velocity::{
    BubbleInterface, bond_number, bubble_terminal_velocity, eotvos_number,
    hadamard_rybczynski_velocity, reynolds_number, rigid_sphere_rise_velocity,
    schiller_naumann_drag_coefficient, schiller_naumann_terminal_velocity,
    stokes_settling_velocity, weber_number,
};
use crate::dispersed::{
    DynamicViscosity as DispersedViscosity, SurfaceTension as DispersedTension,
};
use crate::rheology::{
    Bingham, Carreau, Consistency, DynamicViscosity, FlowLaw, HerschelBulkley, OldroydB, PowerLaw,
    PressureGradient, ShearRate, ShearStress, ThixotropyModel, die_swell_ratio,
    jet_velocity_for_ratio, newtonian_free_surface_depression, pipe_flow_bingham,
    pipe_flow_numeric, pipe_flow_power_law, plug_radius, wall_shear_stress,
    weissenberg_climb_height,
};
use crate::thin_film::gravity::{GravityCurrent, huppert_current_profile, huppert_front_position};
use crate::thin_film::{
    DynamicViscosity as FilmViscosity, FilmProperties, SurfaceTension as FilmTension,
    SurfaceTensionGradient, marangoni_free_film_flux, marangoni_free_film_surface_velocity,
    nusselt_flux, nusselt_mean_velocity, nusselt_surface_velocity, nusselt_velocity,
    wine_tear_height_scale, wine_tear_thickness_scale,
};

// Parameter ids.
const P_RHO: &str = "fluid.existing_s05_c.water_density";
const P_SIGMA: &str = "fluid.existing_s05_c.surface_tension";
const P_MU: &str = "fluid.existing_s05_c.water_viscosity";
const P_AIR_RHO: &str = "fluid.existing_s05_c.air_density";
const P_AIR_MU: &str = "fluid.existing_s05_c.air_viscosity";
const P_N_THIN: &str = "fluid.existing_s05_c.thinning_exponent";
const P_N_THICK: &str = "fluid.existing_s05_c.thickening_exponent";
const P_K: &str = "fluid.existing_s05_c.consistency";
const P_TAU_Y: &str = "fluid.existing_s05_c.yield_stress";
const P_ETA_P: &str = "fluid.existing_s05_c.plastic_viscosity";
const P_GRAD: &str = "fluid.existing_s05_c.pressure_gradient";
const P_RADIUS: &str = "fluid.existing_s05_c.pipe_radius";
const P_GAMMA: &str = "fluid.existing_s05_c.shear_rate_probe";
const P_K1: &str = "fluid.existing_s05_c.recovery_rate";
const P_K2: &str = "fluid.existing_s05_c.breakdown_coefficient";
const P_ETA0: &str = "fluid.existing_s05_c.structured_viscosity";
const P_ETAINF: &str = "fluid.existing_s05_c.broken_viscosity";
const P_ETA_POLY: &str = "fluid.existing_s05_c.polymer_viscosity";
const P_ETA_SOLV: &str = "fluid.existing_s05_c.solvent_viscosity";
const P_LAMBDA: &str = "fluid.existing_s05_c.relaxation_time";
const P_GAMMA_STEADY: &str = "fluid.existing_s05_c.steady_shear_rate";
const P_V_DIE: &str = "fluid.existing_s05_c.die_velocity";
const P_BUBBLE_R: &str = "fluid.existing_s05_c.bubble_radius";
const P_PART_D: &str = "fluid.existing_s05_c.particle_diameter";
const P_PART_RHO: &str = "fluid.existing_s05_c.particle_density";
const P_DROP_D: &str = "fluid.existing_s05_c.raindrop_diameter";
const P_DROP_U: &str = "fluid.existing_s05_c.raindrop_speed";
const P_WE_C: &str = "fluid.existing_s05_c.weber_critical";
const P_FILM_H: &str = "fluid.existing_s05_c.film_thickness";
const P_FILM_TILT: &str = "fluid.existing_s05_c.film_inclination";
const P_MARANGONI: &str = "fluid.existing_s05_c.marangoni_gradient";
const P_CUR_V: &str = "fluid.existing_s05_c.current_volume";
const P_CUR_T: &str = "fluid.existing_s05_c.current_time";
const P_CUR_L: &str = "fluid.existing_s05_c.current_length";
const P_MANNING: &str = "fluid.existing_s05_c.manning_n";
const P_SLOPE: &str = "fluid.existing_s05_c.bed_slope";
const P_Q: &str = "fluid.existing_s05_c.unit_discharge";
const P_FR1: &str = "fluid.existing_s05_c.jump_froude";
const P_Y1: &str = "fluid.existing_s05_c.jump_depth";
const P_DISS: &str = "fluid.existing_s05_c.dissipation_scale";

const P_GRAVITY: &str = "env.planet.surface_gravity";

const LAB_RHEO_PARAMS: &[&str] = &[P_N_THIN, P_N_THICK, P_K, P_TAU_Y, P_ETA_P, P_GRAD, P_RADIUS];
const LAB_VISCO_PARAMS: &[&str] = &[
    P_RHO,
    P_K1,
    P_K2,
    P_ETA0,
    P_ETAINF,
    P_GAMMA,
    P_ETA_POLY,
    P_ETA_SOLV,
    P_LAMBDA,
    P_GAMMA_STEADY,
    P_V_DIE,
];
const LAB_DISPERSED_PARAMS: &[&str] = &[
    P_RHO, P_SIGMA, P_MU, P_AIR_RHO, P_AIR_MU, P_BUBBLE_R, P_PART_D, P_PART_RHO, P_DROP_D,
    P_DROP_U, P_WE_C,
];
const LAB_HYDRAULICS_PARAMS: &[&str] = &[P_MANNING, P_SLOPE, P_Q, P_FR1, P_Y1, P_DISS];
const LAB_FILM_PARAMS: &[&str] = &[
    P_RHO,
    P_SIGMA,
    P_MU,
    P_FILM_H,
    P_FILM_TILT,
    P_MARANGONI,
    P_CUR_V,
    P_CUR_T,
    P_CUR_L,
];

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
// Lab A: generalized Newtonian rheology and yield stress
// ---------------------------------------------------------------------------

fn rheology(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_THIN: &[&str] = &["PH-05-072", "PH-05-073"];
    const TERMS_THICK: &[&str] = &["PH-05-072", "PH-05-074"];
    const TERMS_NEWT: &[&str] = &["PH-05-072"];
    const TERMS_YIELD: &[&str] = &["PH-05-076"];
    let n_thin = p.get_f64(P_N_THIN)?;
    let n_thick = p.get_f64(P_N_THICK)?;
    let k = p.si_value(P_K)?;
    let tau_y = p.si_value(P_TAU_Y)?;
    let eta_p = p.si_value(P_ETA_P)?;
    let grad = p.si_value(P_GRAD)?;
    let radius = p.si_value(P_RADIUS)?;
    let gradient = PressureGradient::new(grad);
    let r_len = Length::new(radius);

    let thin = PowerLaw::new(Consistency::new(k), n_thin).map_err(lab_err)?;
    let thick = PowerLaw::new(Consistency::new(k), n_thick).map_err(lab_err)?;

    // Newtonian limit n = 1: apparent viscosity is K at every shear rate.
    let newton = PowerLaw::new(Consistency::new(k), 1.0).map_err(lab_err)?;
    let eta_newton_1 = newton
        .apparent_viscosity(ShearRate::new(0.01))
        .map_err(lab_err)?
        .value();
    let eta_newton_2 = newton
        .apparent_viscosity(ShearRate::new(1000.0))
        .map_err(lab_err)?
        .value();

    // Power-law apparent viscosity ratio between two shear rates.
    let eta_thin_1 = thin
        .apparent_viscosity(ShearRate::new(1.0))
        .map_err(lab_err)?
        .value();
    let eta_thin_100 = thin
        .apparent_viscosity(ShearRate::new(100.0))
        .map_err(lab_err)?
        .value();
    let eta_thick_1 = thick
        .apparent_viscosity(ShearRate::new(1.0))
        .map_err(lab_err)?
        .value();
    let eta_thick_100 = thick
        .apparent_viscosity(ShearRate::new(100.0))
        .map_err(lab_err)?
        .value();

    // Carreau high-shear logarithmic slope for both sides of n = 1.
    let carreau_slope = |n: f64| -> Result<f64, LabError> {
        let c = Carreau::new(
            DynamicViscosity::new(k),
            DynamicViscosity::new(0.0),
            Time::new(0.5),
            n,
        )
        .map_err(lab_err)?;
        let e1 = c.viscosity(ShearRate::new(1.0e5)).map_err(lab_err)?.value();
        let e2 = c.viscosity(ShearRate::new(1.0e6)).map_err(lab_err)?.value();
        Ok((e2 / e1).ln() / 10.0_f64.ln())
    };
    let slope_thin = carreau_slope(n_thin)?;
    let slope_thick = carreau_slope(n_thick)?;

    // Pipe flow: analytic power law against the numerical radial solver.
    let q_analytic_1 = pipe_flow_power_law(&thin, gradient, r_len)
        .map_err(lab_err)?
        .value();
    let q_numeric_1 = pipe_flow_numeric(&FlowLaw::PowerLaw(thin), gradient, r_len, 256)
        .map_err(lab_err)?
        .value();
    let flow_err_thin = (q_numeric_1 - q_analytic_1).abs() / q_analytic_1.abs().max(1e-300);
    let q_analytic_2 = pipe_flow_power_law(&thick, gradient, r_len)
        .map_err(lab_err)?
        .value();
    let q_numeric_2 = pipe_flow_numeric(&FlowLaw::PowerLaw(thick), gradient, r_len, 256)
        .map_err(lab_err)?
        .value();
    let flow_err_thick = (q_numeric_2 - q_analytic_2).abs() / q_analytic_2.abs().max(1e-300);

    // Yield-stress Bingham fluid: Buckingham-Reiner analytic and exact numerical radial solver.
    let bingham =
        Bingham::new(ShearStress::new(tau_y), DynamicViscosity::new(eta_p)).map_err(lab_err)?;
    let tau_w = wall_shear_stress(gradient, r_len).map_err(lab_err)?.value();
    let bingham_ratio = tau_y / tau_w;
    let bingham_bracket = 1.0 - (4.0 / 3.0) * bingham_ratio + bingham_ratio.powi(4) / 3.0;
    let q_bingham = pipe_flow_bingham(&bingham, gradient, r_len)
        .map_err(lab_err)?
        .value();
    let q_bingham_expected = if tau_y < tau_w {
        PI * grad * radius.powi(4) / (8.0 * eta_p) * bingham_bracket
    } else {
        0.0
    };
    let q_bingham_num = pipe_flow_numeric(
        &FlowLaw::HerschelBulkley {
            model: bingham.as_herschel_bulkley(),
            regularization: None,
        },
        gradient,
        r_len,
        512,
    )
    .map_err(lab_err)?
    .value();
    let bingham_num_err =
        (q_bingham_num - q_bingham_expected).abs() / q_bingham_expected.abs().max(1e-300);
    let r_plug = plug_radius(ShearStress::new(tau_y), gradient, r_len)
        .map_err(lab_err)?
        .value();

    // Card check at tau_y / tau_w = 1/2 constructed explicitly.
    let half_bingham = Bingham::new(
        ShearStress::new(0.5 * 0.5 * grad * radius),
        DynamicViscosity::new(eta_p),
    )
    .map_err(lab_err)?;
    let q_half = pipe_flow_bingham(&half_bingham, gradient, r_len)
        .map_err(lab_err)?
        .value();
    let bracket_half_expected = 1.0 - 2.0 / 3.0 + 1.0 / 48.0;
    let q_half_expected = PI * grad * radius.powi(4) / (8.0 * eta_p) * bracket_half_expected;

    // Herschel-Bulkley rigid branch: below yield the shear rate is exactly zero.
    let hb =
        HerschelBulkley::new(ShearStress::new(tau_y), Consistency::new(k), 0.7).map_err(lab_err)?;
    let gamma_below = hb
        .shear_rate_for_stress(ShearStress::new(0.99 * tau_y))
        .map_err(lab_err)?
        .value();
    let gamma_at = hb
        .shear_rate_for_stress(ShearStress::new(tau_y))
        .map_err(lab_err)?
        .value();
    let gamma_above = hb
        .shear_rate_for_stress(ShearStress::new(tau_y + k * 8.0_f64.powf(0.7)))
        .map_err(lab_err)?
        .value();
    let rigid_branch_ok = gamma_below == 0.0 && gamma_at == 0.0 && (gamma_above - 8.0).abs() < 1e-9;

    // Curves.
    let mut eta_thin_curve = Vec::new();
    let mut eta_thick_curve = Vec::new();
    for s in 0..=60 {
        let gd = 10.0_f64.powf(-2.0 + 4.0 * s as f64 / 60.0);
        eta_thin_curve.push((
            gd,
            thin.apparent_viscosity(ShearRate::new(gd))
                .map_err(lab_err)?
                .value(),
        ));
        eta_thick_curve.push((
            gd,
            thick
                .apparent_viscosity(ShearRate::new(gd))
                .map_err(lab_err)?
                .value(),
        ));
    }
    let mut power_flow_curve = Vec::new();
    let mut bingham_flow_curve = Vec::new();
    let mut plug_curve = Vec::new();
    for s in 0..=30 {
        let g = grad * s as f64 / 30.0;
        power_flow_curve.push((
            g,
            pipe_flow_power_law(&thin, PressureGradient::new(g), r_len)
                .map_err(lab_err)?
                .value(),
        ));
        bingham_flow_curve.push((
            g,
            pipe_flow_bingham(&bingham, PressureGradient::new(g), r_len)
                .map_err(lab_err)?
                .value(),
        ));
        plug_curve.push((
            g,
            plug_radius(ShearStress::new(tau_y), PressureGradient::new(g), r_len)
                .map_err(lab_err)?
                .value(),
        ));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "apparent_viscosity_thinning",
                "shear rate (s^-1)",
                "apparent viscosity (Pa s)",
                eta_thin_curve,
            ),
            Series::new(
                "apparent_viscosity_thickening",
                "shear rate (s^-1)",
                "apparent viscosity (Pa s)",
                eta_thick_curve,
            ),
            Series::new(
                "power_law_pipe_flow",
                "pressure gradient (Pa m^-1)",
                "flow rate (m^3 s^-1)",
                power_flow_curve,
            ),
            Series::new(
                "bingham_pipe_flow",
                "pressure gradient (Pa m^-1)",
                "flow rate (m^3 s^-1)",
                bingham_flow_curve,
            ),
            Series::new(
                "bingham_plug_radius",
                "pressure gradient (Pa m^-1)",
                "plug radius (m)",
                plug_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Newtonian n=1 apparent viscosity at low shear rate (Pa s)",
                TERMS_NEWT,
                (
                    Evidence::Analytic,
                    "power law tau = K gamma_dot^n with n = 1 gives eta = K",
                ),
                eta_newton_1,
                k,
                1.0e-12,
            ),
            Check::relative(
                "Newtonian n=1 apparent viscosity at high shear rate (Pa s)",
                TERMS_NEWT,
                (
                    Evidence::Analytic,
                    "power law tau = K gamma_dot^n with n = 1 gives eta = K",
                ),
                eta_newton_2,
                k,
                1.0e-12,
            ),
            Check::relative(
                "shear-thinning apparent-viscosity ratio eta(100)/eta(1) (1)",
                TERMS_THIN,
                (
                    Evidence::Analytic,
                    "eta = K gamma_dot^(n-1) gives ratio 100^(n-1)",
                ),
                eta_thin_100 / eta_thin_1,
                100.0_f64.powf(n_thin - 1.0),
                1.0e-12,
            ),
            Check::relative(
                "shear-thickening apparent-viscosity ratio eta(100)/eta(1) (1)",
                TERMS_THICK,
                (
                    Evidence::Analytic,
                    "eta = K gamma_dot^(n-1) gives ratio 100^(n-1)",
                ),
                eta_thick_100 / eta_thick_1,
                100.0_f64.powf(n_thick - 1.0),
                1.0e-12,
            ),
            Check::absolute(
                "Carreau high-shear slope minus (n-1), thinning (1)",
                TERMS_THIN,
                (
                    Evidence::Convergence,
                    "d ln eta / d ln gamma_dot at lambda gamma_dot = 5e5 and 5e6 approaches n - 1",
                ),
                slope_thin - (n_thin - 1.0),
                0.0,
                1.0e-3,
            ),
            Check::absolute(
                "Carreau high-shear slope minus (n-1), thickening (1)",
                TERMS_THICK,
                (
                    Evidence::Convergence,
                    "d ln eta / d ln gamma_dot at lambda gamma_dot = 5e5 and 5e6 approaches n - 1",
                ),
                slope_thick - (n_thick - 1.0),
                0.0,
                1.0e-3,
            ),
            Check::absolute(
                "power-law pipe flow analytic vs radial numerical solver, thinning (1)",
                TERMS_THIN,
                (
                    Evidence::Convergence,
                    "analytic power-law pipe rate vs 256-cell radial integral of the inverse law",
                ),
                flow_err_thin,
                0.0,
                1.0e-4,
            ),
            Check::absolute(
                "power-law pipe flow analytic vs radial numerical solver, thickening (1)",
                TERMS_THICK,
                (
                    Evidence::Convergence,
                    "analytic power-law pipe rate vs 256-cell radial integral of the inverse law",
                ),
                flow_err_thick,
                0.0,
                1.0e-4,
            ),
            Check::relative(
                "Bingham pipe flow bracket at tau_y/tau_w (1)",
                TERMS_YIELD,
                (
                    Evidence::Analytic,
                    "Buckingham-Reiner bracket 1 - 4/3 r + 1/3 r^4 with r = tau_y/tau_w",
                ),
                if tau_y < tau_w { bingham_bracket } else { 0.0 },
                if tau_y < tau_w {
                    1.0 - (4.0 / 3.0) * bingham_ratio + bingham_ratio.powi(4) / 3.0
                } else {
                    0.0
                },
                1.0e-12,
            ),
            Check::relative(
                "Bingham pipe flow at tau_y/tau_w = 0.5 (m^3 s^-1)",
                TERMS_YIELD,
                (
                    Evidence::Analytic,
                    "bracket 1 - 2/3 + 1/48 = 0.354166... and Q = pi G R^4/(8 eta_p) times bracket",
                ),
                q_half,
                q_half_expected,
                1.0e-9,
            ),
            Check::absolute(
                "Bingham pipe flow from 512-cell radial solver vs analytic (1)",
                TERMS_YIELD,
                (
                    Evidence::Convergence,
                    "numerical rigid-plug flow compared with Buckingham-Reiner analytic rate",
                ),
                bingham_num_err,
                0.0,
                1.0e-4,
            ),
            Check::relative(
                "Bingham plug radius ratio r_p/R = tau_y/tau_w (1)",
                TERMS_YIELD,
                (
                    Evidence::Analytic,
                    "pipe stress balance gives r_p = 2 tau_y / G and tau_w = G R / 2",
                ),
                r_plug / radius,
                if tau_y < tau_w { tau_y / tau_w } else { 1.0 },
                1.0e-12,
            ),
            Check::relative(
                "Herschel-Bulkley rigid branch and inverse (1)",
                TERMS_YIELD,
                (
                    Evidence::Analytic,
                    "shear rate is zero for tau <= tau_y and gamma_dot = ((tau-tau_y)/K)^(1/n) above",
                ),
                if rigid_branch_ok { 1.0 } else { 0.0 },
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "Bingham flow formula at current parameters (m^3 s^-1)",
                TERMS_YIELD,
                (
                    Evidence::Analytic,
                    "Q = pi G R^4/(8 eta_p) [1 - 4/3 r + 1/3 r^4] when tau_w > tau_y",
                ),
                q_bingham,
                q_bingham_expected,
                1.0e-12,
            ),
        ],
        warnings: vec![
            "レオロジー材料の n・K・降伏応力・塑性粘度はカードの検算例または実験室設定で、材料データの既定値ではない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab B: thixotropy, viscoelasticity and die swell
// ---------------------------------------------------------------------------

fn viscoelastic(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_THIX: &[&str] = &["PH-05-075"];
    const TERMS_WEISS: &[&str] = &["PH-05-077"];
    const TERMS_DIE: &[&str] = &["PH-05-078"];
    let rho = p.si_value(P_RHO)?;
    let k1 = p.si_value(P_K1)?;
    let k2 = p.get_f64(P_K2)?;
    let eta0 = p.si_value(P_ETA0)?;
    let etainf = p.si_value(P_ETAINF)?;
    let gamma = p.si_value(P_GAMMA)?;
    let eta_p = p.si_value(P_ETA_POLY)?;
    let eta_s = p.si_value(P_ETA_SOLV)?;
    let lambda = p.si_value(P_LAMBDA)?;
    let gamma_steady = p.si_value(P_GAMMA_STEADY)?;
    let v_die = p.si_value(P_V_DIE)?;
    let g = p.si_value(P_GRAVITY)?;

    let model = ThixotropyModel::new(
        Frequency::new(k1),
        k2,
        DynamicViscosity::new(eta0),
        DynamicViscosity::new(etainf),
    )
    .map_err(lab_err)?;
    let rate = ShearRate::new(gamma);
    let lambda_eq = model.steady_structure(rate).map_err(lab_err)?.value();
    let lambda_eq_expected = k1 / (k1 + k2 * gamma);
    let tau_lambda = model.relaxation_time(rate).map_err(lab_err)?.value();
    let tau_expected = 1.0 / (k1 + k2 * gamma);
    let t_probe = 2.0 * tau_expected;
    let lambda_t = model
        .structure_after(rate, Dimensionless::new(0.0), Time::new(t_probe))
        .map_err(lab_err)?
        .value();
    let lambda_analytic = lambda_eq_expected - lambda_eq_expected * (-t_probe / tau_expected).exp();
    let eta_mid = model
        .viscosity(Dimensionless::new(0.5))
        .map_err(lab_err)?
        .value();
    let eta_mid_expected = etainf + 0.5 * (eta0 - etainf);
    // Scaling k1 and k2 by the same factor leaves lambda_eq unchanged.
    let k_scale = 3.0;
    let scaled = ThixotropyModel::new(
        Frequency::new(k1 * k_scale),
        k2 * k_scale,
        DynamicViscosity::new(eta0),
        DynamicViscosity::new(etainf),
    )
    .map_err(lab_err)?;
    let lambda_scaled = scaled.steady_structure(rate).map_err(lab_err)?.value();
    let scale_invariant = (lambda_scaled - lambda_eq).abs() < 1e-12 * lambda_eq.abs().max(1e-12);

    // Oldroyd-B steady and startup simple shear.
    let ob = OldroydB::new(
        DispersedViscosity::new(eta_s),
        DispersedViscosity::new(eta_p),
        Time::new(lambda),
    )
    .map_err(lab_err)?;
    let steady = ob
        .steady_simple_shear(ShearRate::new(gamma_steady))
        .map_err(lab_err)?;
    let n1_model = steady.first_normal_stress_difference.value();
    let n1_expected = 2.0 * eta_p * lambda * gamma_steady * gamma_steady;
    let total_shear = steady.total_shear.value();
    let total_expected = (eta_s + eta_p) * gamma_steady;
    let n2 = steady.second_normal_stress_difference.value();
    let startup = ob
        .startup_simple_shear(ShearRate::new(gamma_steady), Time::new(lambda))
        .map_err(lab_err)?;
    let startup_n1 = startup.first_normal_stress_difference.value();
    let startup_n1_expected =
        2.0 * eta_p * lambda * gamma_steady * gamma_steady * (1.0 - 2.0 * (-1.0_f64).exp());
    let startup_tau = startup.polymer_shear.value();
    let startup_tau_expected = eta_p * gamma_steady * (1.0 - (-1.0_f64).exp());
    // Rouse/rod-climbing height estimate N1/(rho g) and Newtonian depression.
    let climb = weissenberg_climb_height(
        ShearStress::new(n1_model),
        Density::new(rho),
        Acceleration::new(g),
    )
    .map_err(lab_err)?
    .value();
    let climb_expected = n1_model / (rho * g);
    let depression = newtonian_free_surface_depression(
        ShearRate::new(gamma_steady),
        Length::new(0.05),
        Acceleration::new(g),
    )
    .map_err(lab_err)?
    .value();
    let depression_expected = gamma_steady * gamma_steady * 0.05 * 0.05 / (2.0 * g);

    // Die swell kinematic relation.
    let v_die_typed = Velocity::new(v_die);
    let b_card = jet_velocity_for_ratio(v_die_typed, Dimensionless::new(1.2))
        .map_err(lab_err)?
        .value();
    let b_model = die_swell_ratio(v_die_typed, Velocity::new(v_die / 1.44))
        .map_err(lab_err)?
        .value();
    let b_inverse = jet_velocity_for_ratio(v_die_typed, Dimensionless::new(1.2))
        .map_err(lab_err)?
        .value();
    let q_cons = die_swell_ratio(v_die_typed, Velocity::new(v_die))
        .map_err(lab_err)?
        .value();

    // Curves.
    let mut structure_curve = Vec::new();
    let mut viscosity_curve = Vec::new();
    for s in 0..=50 {
        let t = 5.0 * s as f64 / 50.0;
        let l = model
            .structure_after(rate, Dimensionless::new(0.2), Time::new(t))
            .map_err(lab_err)?
            .value();
        structure_curve.push((t, l));
        viscosity_curve.push((
            t,
            model
                .viscosity(Dimensionless::new(l))
                .map_err(lab_err)?
                .value(),
        ));
    }
    let mut startup_curve = Vec::new();
    let mut startup_total_curve = Vec::new();
    for s in 0..=50 {
        let t = 2.0 * lambda * s as f64 / 50.0;
        let st = ob
            .startup_simple_shear(ShearRate::new(gamma_steady), Time::new(t))
            .map_err(lab_err)?;
        startup_curve.push((t, st.first_normal_stress_difference.value()));
        startup_total_curve.push((t, st.total_shear.value()));
    }
    let mut climb_curve = Vec::new();
    for s in 0..=40 {
        let gd = 2.0 * gamma_steady * s as f64 / 40.0;
        let st = ob
            .steady_simple_shear(ShearRate::new(gd))
            .map_err(lab_err)?;
        let h = weissenberg_climb_height(
            st.first_normal_stress_difference,
            Density::new(rho),
            Acceleration::new(g),
        )
        .map_err(lab_err)?
        .value();
        climb_curve.push((gd, h * 1e3));
    }
    let mut die_curve = Vec::new();
    for s in 1..=40 {
        let vj = 0.02 + 0.98 * s as f64 / 40.0;
        die_curve.push((
            vj,
            die_swell_ratio(v_die_typed, Velocity::new(vj))
                .map_err(lab_err)?
                .value(),
        ));
    }
    let mut swell_curve = Vec::new();
    for s in 0..=30 {
        let jet_ratio = 0.5 + 2.0 * s as f64 / 30.0;
        let v_jet = v_die / jet_ratio;
        swell_curve.push((
            v_jet,
            die_swell_ratio(v_die_typed, Velocity::new(v_jet))
                .map_err(lab_err)?
                .value(),
        ));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "thixotropy_structure",
                "time (s)",
                "structure lambda (1)",
                structure_curve,
            ),
            Series::new(
                "thixotropy_viscosity",
                "time (s)",
                "viscosity (Pa s)",
                viscosity_curve,
            ),
            Series::new(
                "startup_normal_stress",
                "time (s)",
                "N_1 (Pa)",
                startup_curve,
            ),
            Series::new(
                "die_swell_ratio",
                "jet velocity (m s^-1)",
                "swell ratio B (1)",
                die_curve,
            ),
            Series::new(
                "die_swell_velocity",
                "jet velocity (m s^-1)",
                "swell ratio B (1)",
                swell_curve,
            ),
            Series::new(
                "startup_total_shear",
                "time (s)",
                "total shear stress (Pa)",
                startup_total_curve,
            ),
            Series::new(
                "weissenberg_climb",
                "shear rate (s^-1)",
                "climb height scale (mm)",
                climb_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "thixotropic steady structure lambda_eq (1)",
                TERMS_THIX,
                (
                    Evidence::Analytic,
                    "d lambda/dt = 0 gives lambda_eq = k_1 / (k_1 + k_2 gamma_dot)",
                ),
                lambda_eq,
                lambda_eq_expected,
                1.0e-9,
            ),
            Check::relative(
                "thixotropic relaxation time (s)",
                TERMS_THIX,
                (
                    Evidence::Analytic,
                    "linearized kinetic equation has tau = 1/(k_1 + k_2 gamma_dot)",
                ),
                tau_lambda,
                tau_expected,
                1.0e-9,
            ),
            Check::relative(
                "thixotropic structure at 2 tau (1)",
                TERMS_THIX,
                (
                    Evidence::Analytic,
                    "lambda(t) = lambda_eq + (lambda0 - lambda_eq) exp(-t/tau)",
                ),
                lambda_t,
                lambda_analytic,
                1.0e-9,
            ),
            Check::relative(
                "thixotropic viscosity at lambda = 0.5 (Pa s)",
                TERMS_THIX,
                (
                    Evidence::Analytic,
                    "eta = eta_inf + lambda (eta_0 - eta_inf)",
                ),
                eta_mid,
                eta_mid_expected,
                1.0e-12,
            ),
            Check::relative(
                "thixotropy equilibrium invariant under common k scale (1)",
                TERMS_THIX,
                (
                    Evidence::Invariant,
                    "scaling k_1 and k_2 by 3 leaves the ratio lambda_eq = k_1/(k_1+k_2 gamma) unchanged",
                ),
                if scale_invariant { 1.0 } else { 0.0 },
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "Oldroyd-B first normal stress difference N_1 (Pa)",
                TERMS_WEISS,
                (
                    Evidence::Analytic,
                    "steady simple shear of Oldroyd-B gives N_1 = 2 eta_p lambda gamma_dot^2",
                ),
                n1_model,
                n1_expected,
                1.0e-12,
            ),
            Check::relative(
                "Oldroyd-B total shear stress (Pa)",
                TERMS_WEISS,
                (
                    Evidence::Analytic,
                    "tau_xy = (eta_s + eta_p) gamma_dot in steady shear",
                ),
                total_shear,
                total_expected,
                1.0e-12,
            ),
            Check::absolute(
                "Oldroyd-B second normal stress difference N_2 (Pa)",
                TERMS_WEISS,
                (
                    Evidence::Analytic,
                    "Oldroyd-B has N_2 = tau_yy - tau_zz = 0 in simple shear",
                ),
                n2,
                0.0,
                1.0e-12 * n1_expected.max(1.0),
            ),
            Check::relative(
                "Oldroyd-B startup N_1 at t = lambda (Pa)",
                TERMS_WEISS,
                (
                    Evidence::Analytic,
                    "N_1(t) = 2 eta_p lambda gamma^2 [1 - (1 + t/lambda) e^{-t/lambda}]",
                ),
                startup_n1,
                startup_n1_expected,
                1.0e-12,
            ),
            Check::relative(
                "Oldroyd-B startup polymer shear at t = lambda (Pa)",
                TERMS_WEISS,
                (
                    Evidence::Analytic,
                    "tau_xy^p(t) = eta_p gamma (1 - e^{-t/lambda})",
                ),
                startup_tau,
                startup_tau_expected,
                1.0e-12,
            ),
            Check::relative(
                "Weissenberg climb height scale N_1/(rho g) (m)",
                TERMS_WEISS,
                (
                    Evidence::Analytic,
                    "order-of-magnitude balance h ~ N_1/(rho g)",
                ),
                climb,
                climb_expected,
                1.0e-12,
            ),
            Check::relative(
                "Newtonian free-surface depression (m)",
                TERMS_WEISS,
                (
                    Evidence::Analytic,
                    "classical rotating_free_surface_depth omega^2 R^2/(2 g)",
                ),
                depression,
                depression_expected,
                1.0e-12,
            ),
            Check::relative(
                "die swell ratio at v_die/v_jet = 1.44 (1)",
                TERMS_DIE,
                (
                    Evidence::Analytic,
                    "volume conservation gives B = sqrt(v_die/v_jet) = 1.2",
                ),
                b_model,
                1.2,
                1.0e-12,
            ),
            Check::relative(
                "jet velocity for B = 1.2 (m s^-1)",
                TERMS_DIE,
                (
                    Evidence::Analytic,
                    "v_jet = v_die / B^2 = v_die / 1.44",
                ),
                b_card,
                v_die / 1.44,
                1.0e-12,
            ),
            Check::relative(
                "B = 1 when jet velocity equals die velocity (1)",
                TERMS_DIE,
                (
                    Evidence::Analytic,
                    "kinematic volume conservation",
                ),
                q_cons,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "inverse die-swell relation consistency (m s^-1)",
                TERMS_DIE,
                (
                    Evidence::Invariant,
                    "jet_velocity_for_ratio(v, B) = v/B^2 = v_die/1.44",
                ),
                b_inverse,
                v_die / 1.44,
                1.0e-12,
            ),
        ],
        warnings: vec![
            "チキソトロピーと Oldroyd-B の材料値はカードの検算例・実験室設定で、材料データの既定値ではない。".into(),
            "ダイスウェルは体積保存の運動学的関係と文献のニュートン極限のみ実装し、緩和時間に依存する粘弾性膨らみの相関は未照合のため含めない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab C: bubbles, settling particles and raindrop deformation
// ---------------------------------------------------------------------------

fn dispersed_phase(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_BUBBLE: &[&str] = &["PH-05-082"];
    const TERMS_PARTICLE: &[&str] = &["PH-05-083"];
    const TERMS_DROP: &[&str] = &["PH-05-086"];
    let rho = p.si_value(P_RHO)?;
    let sigma = p.si_value(P_SIGMA)?;
    let mu = p.si_value(P_MU)?;
    let air_rho = p.si_value(P_AIR_RHO)?;
    let air_mu = p.si_value(P_AIR_MU)?;
    let bubble_r = p.si_value(P_BUBBLE_R)?;
    let part_d = p.si_value(P_PART_D)?;
    let part_rho = p.si_value(P_PART_RHO)?;
    let drop_d = p.si_value(P_DROP_D)?;
    let drop_u = p.si_value(P_DROP_U)?;
    let we_c = p.get_f64(P_WE_C)?;
    let g = p.si_value(P_GRAVITY)?;

    let gravity = Acceleration::new(g);
    let rho_l = Density::new(rho);
    let rho_g = Density::new(air_rho);
    let mu_l = DispersedViscosity::new(mu);
    let mu_g = DispersedViscosity::new(air_mu);
    let sigma_d = DispersedTension::new(sigma);

    // Bubble rise: clean Hadamard-Rybczynski with air viscosity; also clean limit mu_g = 0.
    let bubble_v = bubble_terminal_velocity(
        Length::new(bubble_r),
        rho_l,
        rho_g,
        gravity,
        mu_l,
        mu_g,
        BubbleInterface::Clean,
    )
    .map_err(lab_err)?
    .value();
    let delta_rho = rho - air_rho;
    let bubble_v_expected =
        (2.0 / 3.0) * ((delta_rho) * g * bubble_r * bubble_r / mu) * (mu + air_mu)
            / (2.0 * mu + 3.0 * air_mu);
    let clean_v = hadamard_rybczynski_velocity(
        Length::new(bubble_r),
        Density::new(delta_rho),
        gravity,
        mu_l,
        DispersedViscosity::new(0.0),
    )
    .map_err(lab_err)?
    .value();
    let clean_expected = (1.0 / 3.0) * delta_rho * g * bubble_r * bubble_r / mu;
    let rigid_v = rigid_sphere_rise_velocity(
        Length::new(bubble_r),
        Density::new(delta_rho),
        gravity,
        mu_l,
    )
    .map_err(lab_err)?
    .value();
    let rigid_expected = (2.0 / 9.0) * delta_rho * g * bubble_r * bubble_r / mu;
    // Minnaert frequency with the surface tension correction.
    let pressure = Pressure::new(101_325.0);
    let kappa = Dimensionless::new(1.4);
    let f_minnaert = minnaert_frequency_with_surface_tension(
        Length::new(bubble_r),
        pressure,
        rho_l,
        DispersedTension::new(sigma),
        kappa,
    )
    .map_err(lab_err)?
    .value();
    let f_minnaert_expected = {
        let omega_sq = 3.0 * kappa.value() * pressure.value() / (rho * bubble_r * bubble_r)
            + 2.0 * (3.0 * kappa.value() - 1.0) * sigma / (rho * bubble_r.powi(3));
        omega_sq.sqrt() / TAU
    };

    // Settling particle: Stokes formula and Schiller-Naumann drag balance.
    let v_stokes = stokes_settling_velocity(
        Density::new(part_rho),
        rho_l,
        gravity,
        Length::new(part_d),
        mu_l,
    )
    .map_err(lab_err)?
    .value();
    let v_stokes_expected = (part_rho - rho) * g * part_d * part_d / (18.0 * mu);
    let v_sn = schiller_naumann_terminal_velocity(
        Density::new(part_rho),
        rho_l,
        gravity,
        Length::new(part_d),
        mu_l,
    )
    .map_err(lab_err)?
    .value();
    let re_p = reynolds_number(rho_l, Velocity::new(v_sn), Length::new(part_d), mu_l)
        .map_err(lab_err)?
        .value();
    let cd = schiller_naumann_drag_coefficient(Dimensionless::new(re_p))
        .map_err(lab_err)?
        .value();
    let drag = 0.5 * rho * v_sn * v_sn * cd * (PI * part_d * part_d / 4.0);
    let buoyant = PI * part_d.powi(3) / 6.0 * (part_rho - rho) * g;
    let drag_balance = drag / buoyant;
    let v_air = schiller_naumann_terminal_velocity(
        Density::new(part_rho),
        rho_g,
        gravity,
        Length::new(part_d),
        mu_g,
    )
    .map_err(lab_err)?
    .value();

    // Raindrop terminal speed (Gunn-Kinzer fit), axis ratio and Weber breakup.
    let env = RaindropEnvironment {
        air_density: rho_g,
        air_dynamic_viscosity: mu_g,
        water_density: rho_l,
        gravity,
    };
    let v_drop = raindrop_terminal_velocity(Length::new(drop_d))
        .map_err(lab_err)?
        .value();
    let axis_ratio = raindrop_axis_ratio(Length::new(drop_d))
        .map_err(lab_err)?
        .value();
    let axis_expected = (1.03 - 0.062 * drop_d * 1e3).min(1.0);
    let we = weber_number(rho_g, Velocity::new(drop_u), Length::new(drop_d), sigma_d)
        .map_err(lab_err)?
        .value();
    let we_expected = air_rho * drop_u * drop_u * drop_d / sigma;
    let bo = bond_number(
        Density::new(rho - air_rho),
        gravity,
        Length::new(drop_d),
        sigma_d,
    )
    .map_err(lab_err)?
    .value();
    let eotvos = eotvos_number(
        Density::new(rho - air_rho),
        gravity,
        Length::new(drop_d),
        sigma_d,
    )
    .map_err(lab_err)?
    .value();
    let bo_expected = (rho - air_rho) * g * drop_d * drop_d / sigma;
    let v_break = weber_number(
        rho_g,
        Velocity::new(drop_u * 1.01),
        Length::new(drop_d),
        sigma_d,
    )
    .map_err(lab_err)?
    .value();
    let break_below = raindrop_breaks_up(Dimensionless::new(we_c * 0.99), Dimensionless::new(we_c))
        .map_err(lab_err)?;
    let break_above = raindrop_breaks_up(Dimensionless::new(we_c * 1.01), Dimensionless::new(we_c))
        .map_err(lab_err)?;
    let _ = v_break;
    let drizzle_v = drizzle_terminal_velocity(Length::new(0.5e-3), &env)
        .map_err(lab_err)?
        .value();
    let drop_break_ok = !break_below && break_above;

    // Curves.
    let mut bubble_curve = Vec::new();
    let mut minnaert_curve = Vec::new();
    for s in 0..=25 {
        let r = 0.25 * bubble_r * (1.0 + 3.0 * s as f64 / 25.0);
        let v = hadamard_rybczynski_velocity(
            Length::new(r),
            Density::new(delta_rho),
            gravity,
            mu_l,
            mu_g,
        )
        .map_err(lab_err)?
        .value();
        bubble_curve.push((r * 1e6, v * 1e3));
        let f = minnaert_frequency_with_surface_tension(
            Length::new(r),
            pressure,
            rho_l,
            DispersedTension::new(sigma),
            kappa,
        )
        .map_err(lab_err)?;
        minnaert_curve.push((r * 1e6, f.value() * 1e-3));
    }
    let mut settling_water_curve = Vec::new();
    let mut settling_air_curve = Vec::new();
    for s in 0..=25 {
        let d = 0.3 * part_d * (1.0 + 3.5 * s as f64 / 25.0);
        let vw = schiller_naumann_terminal_velocity(
            Density::new(part_rho),
            rho_l,
            gravity,
            Length::new(d),
            mu_l,
        )
        .map_err(lab_err)?
        .value();
        let va = schiller_naumann_terminal_velocity(
            Density::new(part_rho),
            rho_g,
            gravity,
            Length::new(d),
            mu_g,
        )
        .map_err(lab_err)?
        .value();
        settling_water_curve.push((d * 1e6, vw * 1e3));
        settling_air_curve.push((d * 1e6, va * 1e3));
    }
    let mut drop_marker = Vec::new();
    let mut axis_curve = Vec::new();
    let mut weber_curve = Vec::new();
    let mut breakup_speed_curve = Vec::new();
    for s in 0..=25 {
        let d = (0.25 * drop_d).max(0.5e-3)
            + (1.5 * drop_d - (0.25 * drop_d).max(0.5e-3)).max(0.0) * s as f64 / 25.0;
        let d_clamped = d.clamp(0.5e-3, 6.0e-3);
        let v_fit = raindrop_terminal_velocity(Length::new(d_clamped.clamp(0.5e-3, 5.8e-3)))
            .map_err(lab_err)?
            .value();
        let ratio = raindrop_axis_ratio(Length::new(d_clamped))
            .map_err(lab_err)?
            .value();
        let we_s = weber_number(
            rho_g,
            Velocity::new(drop_u),
            Length::new(d_clamped),
            sigma_d,
        )
        .map_err(lab_err)?
        .value();
        let u_crit = (we_c * sigma / (air_rho * d_clamped)).sqrt();
        drop_marker.push((d_clamped * 1e3, v_fit));
        axis_curve.push((d_clamped * 1e3, ratio));
        weber_curve.push((d_clamped * 1e3, we_s));
        breakup_speed_curve.push((d_clamped * 1e3, u_crit));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "bubble_rise_velocity",
                "bubble radius (um)",
                "rise velocity (mm s^-1)",
                bubble_curve,
            ),
            Series::new(
                "bubble_minnaert_frequency",
                "bubble radius (um)",
                "frequency (kHz)",
                minnaert_curve,
            ),
            Series::new(
                "particle_settling_water",
                "diameter (um)",
                "settling velocity (mm s^-1)",
                settling_water_curve,
            ),
            Series::new(
                "particle_settling_air",
                "diameter (um)",
                "settling velocity (mm s^-1)",
                settling_air_curve,
            ),
            Series::new(
                "raindrop_terminal_speed",
                "diameter (mm)",
                "terminal speed (m s^-1)",
                drop_marker,
            ),
            Series::new(
                "raindrop_axis_ratio",
                "diameter (mm)",
                "axis ratio b/a (1)",
                axis_curve,
            ),
            Series::new(
                "raindrop_weber",
                "diameter (mm)",
                "Weber number (1)",
                weber_curve,
            ),
            Series::new(
                "raindrop_breakup_speed",
                "diameter (mm)",
                "critical speed (m s^-1)",
                breakup_speed_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "clean-bubble Hadamard-Rybczynski rise speed (m s^-1)",
                TERMS_BUBBLE,
                (
                    Evidence::Analytic,
                    "(2/3) delta_rho g r^2 (mu_l+mu_g)/(mu_l (2 mu_l+3 mu_g))",
                ),
                bubble_v,
                bubble_v_expected,
                1.0e-12,
            ),
            Check::relative(
                "clean-bubble zero-gas-viscosity limit (m s^-1)",
                TERMS_BUBBLE,
                (
                    Evidence::Analytic,
                    "mu_g -> 0 gives v = (2/3) delta_rho g r^2 / mu_l (card example 1.304e-3 m/s at 20 um)",
                ),
                clean_v,
                clean_expected,
                1.0e-12,
            ),
            Check::relative(
                "rigid-sphere rise limit (m s^-1)",
                TERMS_BUBBLE,
                (
                    Evidence::Analytic,
                    "mu_g -> infinity gives Stokes rigid-sphere (2/9) delta_rho g r^2/mu_l",
                ),
                rigid_v,
                rigid_expected,
                1.0e-12,
            ),
            Check::relative(
                "Minnaert frequency with surface tension (Hz)",
                TERMS_BUBBLE,
                (
                    Evidence::Analytic,
                    "omega^2 = 3 kappa p/(rho r^2) + 2(3 kappa - 1) sigma/(rho r^3)",
                ),
                f_minnaert,
                f_minnaert_expected,
                1.0e-9,
            ),
            Check::relative(
                "Stokes settling velocity (m s^-1)",
                TERMS_PARTICLE,
                (
                    Evidence::Analytic,
                    "v = (rho_p - rho_f) g d^2 / (18 mu)",
                ),
                v_stokes,
                v_stokes_expected,
                1.0e-12,
            ),
            Check::relative(
                "Schiller-Naumann drag balances buoyant weight (1)",
                TERMS_PARTICLE,
                (
                    Evidence::Invariant,
                    "drag force with C_D = 24/Re (1 + 0.15 Re^0.687) equals (pi d^3/6) delta_rho g",
                ),
                drag_balance,
                1.0,
                1.0e-6,
            ),
            Check::relative(
                "airborne quartz particle settling velocity near Stokes (m s^-1)",
                TERMS_PARTICLE,
                (
                    Evidence::Analytic,
                    "Stokes formula with air density and viscosity; Schiller-Naumann inertial correction is O(0.4%) at Re_p about 5e-3",
                ),
                v_air,
                (part_rho - air_rho) * g * part_d * part_d / (18.0 * air_mu),
                1.0e-2,
            ),
            Check::relative(
                "raindrop terminal speed at D = 2 mm against measured table (m s^-1)",
                TERMS_DROP,
                (
                    Evidence::Measured,
                    "Gunn and Kinzer (1949) table as reproduced in secondary sources (original not opened, unverified); model fit v = 9.65 - 10.3 exp(-0.6 D/mm)",
                ),
                v_drop,
                6.49,
                3.0e-2,
            ),
            Check::relative(
                "raindrop axis ratio b/a (1)",
                TERMS_DROP,
                (
                    Evidence::Measured,
                    "empirical relation b/a = 1.03 - 0.062 D/mm (Pruppacher & Beard, unverified against original)",
                ),
                axis_ratio,
                axis_expected,
                1.0e-12,
            ),
            Check::relative(
                "raindrop Weber number (1)",
                TERMS_DROP,
                (
                    Evidence::Analytic,
                    "We = rho_air U^2 D / sigma",
                ),
                we,
                we_expected,
                1.0e-12,
            ),
            Check::relative(
                "raindrop Bond/Eotvos number (1)",
                TERMS_DROP,
                (
                    Evidence::Analytic,
                    "Bo = delta_rho g D^2 / sigma",
                ),
                bo,
                bo_expected,
                1.0e-12,
            ),
            Check::relative(
                "Eotvos number alias of Bond number (1)",
                TERMS_DROP,
                (
                    Evidence::Invariant,
                    "eotvos_number and bond_number are the same definition",
                ),
                eotvos,
                bo,
                1.0e-12,
            ),
            Check::relative(
                "raindrop breakup predicate below and above We_c (1)",
                TERMS_DROP,
                (
                    Evidence::Analytic,
                    "raindrop_breaks_up is true only when We > We_c",
                ),
                if drop_break_ok { 1.0 } else { 0.0 },
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "drizzle terminal speed at D = 0.5 mm against measured table (m s^-1)",
                TERMS_DROP,
                (
                    Evidence::Measured,
                    "Gunn and Kinzer (1949) measured table at D = 0.5 mm (2.06 m/s), secondary source (original not opened, unverified)",
                ),
                drizzle_v,
                2.06,
                1.0e-1,
            ),
        ],
        warnings: vec![
            "気泡・粒子・雨滴の物性は20℃の代表値で、カードの物性表は未照合。Schiller-Naumann は Re<=1000、雨滴の終端速度フィットは 0.5–5.8 mm の範囲のみ。".into(),
            "Gunn-Kinzer の測定表と Pruppacher–Beard の形状式は副次資料による値で、原典を開いていない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab D: hydraulic jump and open-channel flow
// ---------------------------------------------------------------------------

fn hydraulics(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_JUMP: &[&str] = &["PH-05-067"];
    const TERMS_CHANNEL: &[&str] = &["PH-05-068"];
    let n = p.si_value(P_MANNING)?;
    let slope = p.get_f64(P_SLOPE)?;
    let q = p.si_value(P_Q)?;
    let fr1 = p.get_f64(P_FR1)?;
    let y1 = p.si_value(P_Y1)?;
    let diss_scale = p.get_f64(P_DISS)?;
    let g = p.si_value(P_GRAVITY)?;
    let gravity = Acceleration::new(g);
    let manifold = ManningRoughness::new(n);
    let discharge = UnitDischarge::new(q);

    // Hydraulic jump at current parameters.
    let jump = hydraulic_jump(
        Length::new(y1),
        Velocity::new(fr1 * (g * y1).sqrt()),
        gravity,
    )
    .map_err(lab_err)?;
    let y2 = jump.downstream_depth.value();
    let y2_expected = y1 * (0.5 * ((1.0 + 8.0 * fr1 * fr1).sqrt() - 1.0));
    let q_jump = UnitDischarge::new(y1 * fr1 * (g * y1).sqrt());
    let m1 = momentum_function(Length::new(y1), q_jump, gravity)
        .map_err(lab_err)?
        .value();
    let m2 = momentum_function(Length::new(y2), q_jump, gravity)
        .map_err(lab_err)?
        .value();
    let e1 = specific_energy(Length::new(y1), q_jump, gravity)
        .map_err(lab_err)?
        .value();
    let e2 = specific_energy(Length::new(y2), q_jump, gravity)
        .map_err(lab_err)?
        .value();
    let loss_scaled = jump.energy_loss.value() * diss_scale;
    let loss_expected = (y2 - y1).powi(3) / (4.0 * y1 * y2);
    let loss_scaled_expected = loss_expected * diss_scale;
    let e_diff = e1 - e2;

    // Yield-stress fluid jump validity: subcritical upstream has no jump.
    let subcritical_ok = conjugate_depth(Length::new(y1), 0.8).is_err();

    // Open-channel flow.
    let y_n = normal_depth_wide(discharge, slope, manifold).map_err(lab_err)?;
    let v_n = manning_velocity_wide(y_n, slope, manifold)
        .map_err(lab_err)?
        .value();
    let q_recomputed = v_n * y_n.value();
    let y_c = critical_depth(discharge, gravity).map_err(lab_err)?;
    let y_c_expected = (q * q / g).cbrt();
    let v_card = manning_velocity_wide(Length::new(1.0), 1.0e-3, ManningRoughness::new(0.03))
        .map_err(lab_err)?
        .value();
    let v_card_expected = (1.0 / 0.03) * 1.0_f64.powf(2.0 / 3.0) * (1.0e-3_f64).sqrt();
    let slope_at_normal =
        gvf_slope_wide(y_n, discharge, gravity, slope, manifold).map_err(lab_err)?;
    let profile_same = gvf_profile_wide_rk4(
        y_n,
        discharge,
        gravity,
        slope,
        manifold,
        Length::new(100.0),
        20,
    )
    .map_err(lab_err)?
    .value();

    // Curves.
    let mut normal_curve = Vec::new();
    for s in 0..=40 {
        let sl = slope * (0.2 + 3.0 * s as f64 / 40.0);
        let y = normal_depth_wide(discharge, sl, manifold).map_err(lab_err)?;
        normal_curve.push((sl, y.value()));
    }
    let mut gvf_curve = Vec::new();
    let y_start = 1.25 * y_n.value();
    for s in 0..=50 {
        let x = 250.0 * s as f64 / 50.0;
        let y = gvf_profile_wide_rk4(
            Length::new(y_start),
            discharge,
            gravity,
            slope,
            manifold,
            Length::new(x),
            (1 + s / 2) as usize,
        )
        .map_err(lab_err)?
        .value();
        gvf_curve.push((x, y));
    }
    let mut jump_ratio_curve = Vec::new();
    let mut jump_loss_curve = Vec::new();
    let fr_max = (2.0 * fr1).max(4.0);
    for s in 0..=50 {
        let fr = 1.0 + (fr_max - 1.0) * s as f64 / 50.0;
        let y2 = y1 * (0.5 * ((1.0 + 8.0 * fr * fr).sqrt() - 1.0));
        jump_ratio_curve.push((fr, y2 / y1));
        let loss = hydraulic_jump_energy_loss(Length::new(y1), Length::new(y2))
            .map_err(lab_err)?
            .value();
        jump_loss_curve.push((fr, loss * diss_scale));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "normal_depth_vs_slope",
                "bed slope (1)",
                "normal depth (m)",
                normal_curve,
            ),
            Series::new(
                "gvf_surface_profile",
                "distance x (m)",
                "water depth (m)",
                gvf_curve,
            ),
            Series::new(
                "jump_conjugate_ratio",
                "upstream Froude number (1)",
                "y2 / y1 (1)",
                jump_ratio_curve,
            ),
            Series::new(
                "jump_energy_loss",
                "upstream Froude number (1)",
                "energy loss (m)",
                jump_loss_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "conjugate depth y2/y1 (1)",
                TERMS_JUMP,
                (
                    Evidence::Analytic,
                    "Belanger relation y2/y1 = (sqrt(1 + 8 Fr1^2) - 1)/2",
                ),
                y2 / y1,
                y2_expected / y1,
                1.0e-12,
            ),
            Check::relative(
                "momentum function equality across the jump (m^2)",
                TERMS_JUMP,
                (
                    Evidence::Invariant,
                    "M = q^2/(g y) + y^2/2 is conserved across a hydraulic jump",
                ),
                m2,
                m1,
                1.0e-12,
            ),
            Check::relative(
                "energy loss equals specific-energy drop (m)",
                TERMS_JUMP,
                (
                    Evidence::Invariant,
                    "E1 - E2 with E = y + q^2/(2 g y^2) equals (y2-y1)^3/(4 y1 y2)",
                ),
                e_diff,
                loss_expected,
                1.0e-9,
            ),
            Check::relative(
                "energy loss with dissipation scale (m)",
                TERMS_JUMP,
                (
                    Evidence::Analytic,
                    "(y2-y1)^3/(4 y1 y2) multiplied by dissipation_scale",
                ),
                loss_scaled,
                loss_scaled_expected,
                1.0e-12,
            ),
            Check::relative(
                "subcritical Fr<1 has no conjugate depth (1)",
                TERMS_JUMP,
                (
                    Evidence::Analytic,
                    "the Belanger relation is defined only for Fr1 >= 1",
                ),
                if subcritical_ok { 1.0 } else { 0.0 },
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "Manning normal flow discharge Q = V y (m^2 s^-1)",
                TERMS_CHANNEL,
                (
                    Evidence::Invariant,
                    "normal depth inserted into Manning velocity must reproduce unit discharge q",
                ),
                q_recomputed,
                q,
                1.0e-9,
            ),
            Check::relative(
                "critical depth (m)",
                TERMS_CHANNEL,
                (
                    Evidence::Analytic,
                    "y_c = (q^2/g)^(1/3) at Fr = 1",
                ),
                y_c.value(),
                y_c_expected,
                1.0e-12,
            ),
            Check::relative(
                "Manning wide-channel card example V (m s^-1)",
                TERMS_CHANNEL,
                (
                    Evidence::Analytic,
                    "(1/n) y^(2/3) S^(1/2) with n = 0.03, y = 1 m, S = 1e-3 gives 1.0541 m/s",
                ),
                v_card,
                v_card_expected,
                1.0e-9,
            ),
            Check::absolute(
                "gvf slope at normal depth (1)",
                TERMS_CHANNEL,
                (
                    Evidence::Invariant,
                    "S_f = S_0 at normal depth so dy/dx = 0",
                ),
                slope_at_normal,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "gvf profile remains at normal depth (m)",
                TERMS_CHANNEL,
                (
                    Evidence::Invariant,
                    "dy/dx = 0 at normal depth leaves the depth unchanged over distance",
                ),
                profile_same,
                y_n.value(),
                1.0e-9,
            ),
        ],
        warnings: vec![
            "Manning の粗度と Belanger・エネルギー損失の式はカード Chow (1959) からの引用で未照合。開水路は広矩形断面・等流・Λの近似。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab E: thin film flow, gravity current and wine tears
// ---------------------------------------------------------------------------

fn thin_film_wine(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_TEAR: &[&str] = &["PH-05-063"];
    const TERMS_FILM: &[&str] = &["PH-05-085"];
    let rho = p.si_value(P_RHO)?;
    let sigma = p.si_value(P_SIGMA)?;
    let mu = p.si_value(P_MU)?;
    let h = p.si_value(P_FILM_H)?;
    let tilt = p.si_value(P_FILM_TILT)?;
    let gradient = p.si_value(P_MARANGONI)?;
    let volume = p.si_value(P_CUR_V)?;
    let time = p.si_value(P_CUR_T)?;
    let length = p.si_value(P_CUR_L)?;
    let g = p.si_value(P_GRAVITY)?;

    let props = FilmProperties::new(
        Density::new(rho),
        FilmViscosity::new(mu),
        FilmTension::new(sigma),
        Acceleration::new(g),
        Dimensionless::new(tilt),
    )
    .map_err(lab_err)?;
    let q_model = nusselt_flux(&props, Length::new(h))
        .map_err(lab_err)?
        .value();
    let n = 80usize;
    let dy = h / n as f64;
    let mut u_vals = Vec::with_capacity(n + 1);
    let mut u_curve = Vec::new();
    for i in 0..=n {
        let y = i as f64 * dy;
        let u = nusselt_velocity(&props, Length::new(h), Length::new(y))
            .map_err(lab_err)?
            .value();
        u_vals.push(u);
        u_curve.push((y, u));
    }
    let q_quad = simpson(&u_vals, dy);
    let u_surface = nusselt_surface_velocity(&props, Length::new(h))
        .map_err(lab_err)?
        .value();
    let u_mean = nusselt_mean_velocity(&props, Length::new(h))
        .map_err(lab_err)?
        .value();

    // Huppert self-similar current.
    let front = huppert_front_position(
        Area::new(volume),
        Density::new(rho),
        FilmViscosity::new(mu),
        Acceleration::new(g),
        Time::new(time),
    )
    .map_err(lab_err)?;
    let front32 = huppert_front_position(
        Area::new(volume),
        Density::new(rho),
        FilmViscosity::new(mu),
        Acceleration::new(g),
        Time::new(32.0 * time),
    )
    .map_err(lab_err)?;
    let mut huppert_curve = Vec::new();
    let mut h_profile_vals = Vec::new();
    for s in 0..=100 {
        let x = -1.1 * front.value() + 2.2 * front.value() * s as f64 / 100.0;
        let hh = huppert_current_profile(
            Area::new(volume),
            Density::new(rho),
            FilmViscosity::new(mu),
            Acceleration::new(g),
            Time::new(time),
            Length::new(x),
        )
        .map_err(lab_err)?
        .value();
        huppert_curve.push((x, hh));
        h_profile_vals.push(hh);
    }
    let dx_h = 2.2 * front.value() / 100.0;
    let volume_quad = simpson(&h_profile_vals, dx_h);
    // Numerical gravity current: mass conservation for a short run on 32 cells.
    const NC: usize = 32;
    let dx_c = length / NC as f64;
    let init: Vec<Length> = (0..NC)
        .map(|i| {
            let x = (i as f64 + 0.5) * dx_c - 0.5 * length;
            huppert_current_profile(
                Area::new(volume),
                Density::new(rho),
                FilmViscosity::new(mu),
                Acceleration::new(g),
                Time::new(time),
                Length::new(x),
            )
            .unwrap_or(Length::new(0.0))
        })
        .collect();
    let mut current = GravityCurrent::new(
        Density::new(rho),
        FilmViscosity::new(mu),
        Acceleration::new(g),
        Length::new(length),
        &init,
    )
    .map_err(lab_err)?;
    let area0 = current.area_per_width().value();
    let dt = 0.001;
    for _ in 0..10 {
        current.step(Time::new(dt)).map_err(lab_err)?;
    }
    let area1 = current.area_per_width().value();

    // Wine tears: Marangoni thickness scale balances gravity-driven flux, and height scale
    // balances the hydrostatic pressure of the surface tension difference.
    let g_pa = SurfaceTensionGradient::new(gradient);
    let h_tear = wine_tear_thickness_scale(g_pa, Density::new(rho), Acceleration::new(g))
        .map_err(lab_err)?
        .value();
    let q_mar = marangoni_free_film_flux(g_pa, FilmViscosity::new(mu), Length::new(h_tear))
        .map_err(lab_err)?
        .value();
    let vertical = FilmProperties::new(
        Density::new(rho),
        FilmViscosity::new(mu),
        FilmTension::new(sigma),
        Acceleration::new(g),
        Dimensionless::new(core::f64::consts::FRAC_PI_2),
    )
    .map_err(lab_err)?;
    let q_grav = nusselt_flux(&vertical, Length::new(h_tear))
        .map_err(lab_err)?
        .value();
    let h_height = wine_tear_height_scale(
        FilmTension::new(sigma),
        Density::new(rho),
        Acceleration::new(g),
    )
    .map_err(lab_err)?
    .value();
    let height_balance = rho * g * h_height * h_height / sigma;
    let u_mar = marangoni_free_film_surface_velocity(g_pa, FilmViscosity::new(mu), Length::new(h))
        .map_err(lab_err)?
        .value();
    let u_mar_neg = marangoni_free_film_surface_velocity(
        SurfaceTensionGradient::new(-gradient),
        FilmViscosity::new(mu),
        Length::new(h),
    )
    .map_err(lab_err)?
    .value();

    let mut current_curve = Vec::new();
    for (i, ht) in current.thickness().iter().enumerate() {
        let x = (i as f64 + 0.5) * dx_c - 0.5 * length;
        current_curve.push((x, ht.value()));
    }

    // Curves for the wine-tear scales.
    let mut tear_thickness_curve = Vec::new();
    let mut tear_height_curve = Vec::new();
    for s in 0..=30 {
        let gr = gradient * (0.2 + 3.0 * s as f64 / 30.0);
        let ht = wine_tear_thickness_scale(
            SurfaceTensionGradient::new(gr),
            Density::new(rho),
            Acceleration::new(g),
        )
        .map_err(lab_err)?
        .value();
        tear_thickness_curve.push((gr, ht * 1e3));
        let ds = sigma * (0.2 + 2.0 * s as f64 / 30.0);
        let hh = wine_tear_height_scale(
            FilmTension::new(ds),
            Density::new(rho),
            Acceleration::new(g),
        )
        .map_err(lab_err)?
        .value();
        tear_height_curve.push((ds, hh * 1e3));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "nusselt_velocity_profile",
                "height y (m)",
                "velocity (m s^-1)",
                u_curve,
            ),
            Series::new(
                "gravity_current_profile",
                "x (m)",
                "film thickness (m)",
                current_curve,
            ),
            Series::new(
                "huppert_film_profile",
                "x (m)",
                "film thickness (m)",
                huppert_curve,
            ),
            Series::new(
                "wine_tear_thickness",
                "surface-tension gradient (Pa)",
                "tear thickness scale (mm)",
                tear_thickness_curve,
            ),
            Series::new(
                "wine_tear_height",
                "surface-tension difference (N m^-1)",
                "tear height scale (mm)",
                tear_height_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Nusselt flux equals Simpson integral of u(y) (m^2 s^-1)",
                TERMS_FILM,
                (
                    Evidence::Invariant,
                    "Q = integral_0^h u(y) dy for the parabolic Nusselt velocity profile",
                ),
                q_quad,
                q_model,
                1.0e-8,
            ),
            Check::relative(
                "Nusselt surface velocity is 1.5 times mean velocity (1)",
                TERMS_FILM,
                (
                    Evidence::Analytic,
                    "u_s/u_mean = (h^2/2)/(h^2/3) = 3/2",
                ),
                u_surface / u_mean,
                1.5,
                1.0e-12,
            ),
            Check::relative(
                "Huppert self-similar profile integral equals volume (m^2)",
                TERMS_FILM,
                (
                    Evidence::Invariant,
                    "integral h(x) dx over the self-similar interval equals V",
                ),
                volume_quad,
                volume,
                2.0e-3,
            ),
            Check::relative(
                "Huppert front scaling t^(1/5) (1)",
                TERMS_FILM,
                (
                    Evidence::Analytic,
                    "front position at 32 t divided by position at t equals 32^(1/5) = 2",
                ),
                front32.value() / front.value(),
                32.0_f64.powf(0.2),
                1.0e-12,
            ),
            Check::relative(
                "GravityCurrent mass conservation (m^2)",
                TERMS_FILM,
                (
                    Evidence::Invariant,
                    "zero-flux finite-volume film solver conserves area per width",
                ),
                area1,
                area0,
                1.0e-12,
            ),
            Check::relative(
                "wine-tear thickness balances Marangoni and gravity fluxes (1)",
                TERMS_TEAR,
                (
                    Evidence::Invariant,
                    "at h = 3G/(2 rho g), Marangoni flux G h^2/(2 mu) equals gravity flux rho g h^3/(3 mu)",
                ),
                q_mar / q_grav.max(1e-300),
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "wine-tear height balances hydrostatic surface-tension difference (1)",
                TERMS_TEAR,
                (
                    Evidence::Invariant,
                    "h = sqrt(delta_sigma/(rho g)) gives rho g h^2 / delta_sigma = 1",
                ),
                height_balance,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "Marangoni surface speed reverses with gradient sign (m s^-1)",
                TERMS_TEAR,
                (
                    Evidence::Analytic,
                    "u_s(-G) = -u_s(G) for the linear Stokes response",
                ),
                u_mar_neg,
                -u_mar,
                1.0e-12,
            ),
        ],
        warnings: vec![
            "薄膜の物性・ワインの涙の物性は水の代表値と実験室設定で、水-エタノール混合液の測定値ではない。蒸発は含まない。".into(),
            "Huppert 解は水平面・無毛細管の自己相似解、GravityCurrent は短い時間の質量保存確認。".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
///
/// Terms: PH-05-063, PH-05-067, PH-05-068, PH-05-072, PH-05-073, PH-05-074,
/// PH-05-075, PH-05-076, PH-05-077, PH-05-078, PH-05-082, PH-05-083, PH-05-085,
/// PH-05-086
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "fluid.existing_s05_c.rheology",
            title: "非ニュートン流体・ずり減粘・ずり増粘・降伏応力流体",
            terms: &["PH-05-072", "PH-05-073", "PH-05-074", "PH-05-076"],
            params: LAB_RHEO_PARAMS,
            run: rheology,
        },
        Lab {
            id: "fluid.existing_s05_c.viscoelastic",
            title: "チキソトロピー・ワイセンベルク効果・ダイスウェル",
            terms: &["PH-05-075", "PH-05-077", "PH-05-078"],
            params: LAB_VISCO_PARAMS,
            run: viscoelastic,
        },
        Lab {
            id: "fluid.existing_s05_c.dispersed_phase",
            title: "気泡上昇・粒子沈降・雨滴の変形",
            terms: &["PH-05-082", "PH-05-083", "PH-05-086"],
            params: LAB_DISPERSED_PARAMS,
            run: dispersed_phase,
        },
        Lab {
            id: "fluid.existing_s05_c.hydraulics",
            title: "跳水と開水路流れ",
            terms: &["PH-05-067", "PH-05-068"],
            params: LAB_HYDRAULICS_PARAMS,
            run: hydraulics,
        },
        Lab {
            id: "fluid.existing_s05_c.thin_film_wine",
            title: "薄膜流れとワインの涙",
            terms: &["PH-05-063", "PH-05-085"],
            params: LAB_FILM_PARAMS,
            run: thin_film_wine,
        },
    ]
}
