//! Labs of T-0346: Bernoulli, Magnus, water hammer, free vortex, secondary
//! flow, vortex-induced vibration, flutter and falling leaf.
//!
//! Terms: PH-05-050, PH-05-051, PH-05-066, PH-05-070, PH-05-071,
//! PH-05-079, PH-05-080, PH-05-089

use std::f64::consts::PI;

use echo_lab::{Check, Evidence, Lab, LabError, LabOutput, Series};
use echo_params::ParamSet;

use crate::flow_structures as fs;
use crate::flow_structures::FlowStructuresError;

const P_B_RHO: &str = "fluid.flow_structures.bernoulli_density";
const P_B_H: &str = "fluid.flow_structures.bernoulli_head";
const P_B_V1: &str = "fluid.flow_structures.bernoulli_inlet_speed";
const P_B_AR: &str = "fluid.flow_structures.bernoulli_area_ratio";
const P_B_GAMMA: &str = "fluid.flow_structures.bernoulli_gamma";

const P_M_RHO: &str = "fluid.flow_structures.magnus_density";
const P_M_U: &str = "fluid.flow_structures.magnus_speed";
const P_M_R: &str = "fluid.flow_structures.magnus_radius";
const P_M_W: &str = "fluid.flow_structures.magnus_angular_velocity";
const P_M_SCALE: &str = "fluid.flow_structures.magnus_lift_scale";

const P_W_K: &str = "fluid.flow_structures.water_hammer_bulk_modulus";
const P_W_E: &str = "fluid.flow_structures.water_hammer_pipe_modulus";
const P_W_D: &str = "fluid.flow_structures.water_hammer_diameter";
const P_W_T: &str = "fluid.flow_structures.water_hammer_wall_thickness";
const P_W_L: &str = "fluid.flow_structures.water_hammer_length";
const P_W_DV: &str = "fluid.flow_structures.water_hammer_velocity_change";
const P_W_RHO: &str = "fluid.flow_structures.water_hammer_density";
const P_W_C1: &str = "fluid.flow_structures.water_hammer_fixity";
const P_W_ESCALE: &str = "fluid.flow_structures.water_hammer_wall_stiffness_scale";
const P_W_KSCALE: &str = "fluid.flow_structures.water_hammer_bulk_modulus_scale";

const P_V_GAMMA: &str = "fluid.flow_structures.vortex_circulation";
const P_V_CORE: &str = "fluid.flow_structures.vortex_core_radius";

const P_S_U: &str = "fluid.flow_structures.secondary_mean_speed";
const P_S_D: &str = "fluid.flow_structures.secondary_diameter";
const P_S_R: &str = "fluid.flow_structures.secondary_bend_radius";
const P_S_SCALE: &str = "fluid.flow_structures.secondary_scale";

const P_VIV_U: &str = "fluid.flow_structures.viv_velocity";
const P_VIV_D: &str = "fluid.flow_structures.viv_diameter";
const P_VIV_ST: &str = "fluid.flow_structures.viv_strouhal";
const P_VIV_FN: &str = "fluid.flow_structures.viv_natural_frequency";
const P_VIV_ZETA: &str = "fluid.flow_structures.viv_damping_ratio";
const P_VIV_CL: &str = "fluid.flow_structures.viv_lift_coefficient";
const P_VIV_K: &str = "fluid.flow_structures.viv_stiffness";

const P_F_U: &str = "fluid.flow_structures.flutter_velocity";
const P_F_UREF: &str = "fluid.flow_structures.flutter_reference_speed";
const P_F_C: &str = "fluid.flow_structures.flutter_structural_damping";
const P_F_M: &str = "fluid.flow_structures.flutter_mass";
const P_F_K: &str = "fluid.flow_structures.flutter_stiffness";
const P_F_SCALE: &str = "fluid.flow_structures.flutter_aero_scale";

const P_L_SD: &str = "fluid.flow_structures.leaf_surface_density";
const P_L_RHO: &str = "fluid.flow_structures.leaf_fluid_density";
const P_L_CD: &str = "fluid.flow_structures.leaf_drag_coefficient";
const P_L_B: &str = "fluid.flow_structures.leaf_width";
const P_L_NU: &str = "fluid.flow_structures.leaf_kinematic_viscosity";

const ENV_G: &str = "env.planet.surface_gravity";

const BERNOULLI_PARAMS: &[&str] = &[P_B_RHO, P_B_H, P_B_V1, P_B_AR, P_B_GAMMA, ENV_G];
const MAGNUS_PARAMS: &[&str] = &[P_M_RHO, P_M_U, P_M_R, P_M_W, P_M_SCALE];
const WATER_PARAMS: &[&str] = &[
    P_W_K, P_W_E, P_W_D, P_W_T, P_W_L, P_W_DV, P_W_RHO, P_W_C1, P_W_ESCALE, P_W_KSCALE,
];
const VORTEX_PARAMS: &[&str] = &[P_V_GAMMA, P_V_CORE, ENV_G];
const SECONDARY_PARAMS: &[&str] = &[P_S_U, P_S_D, P_S_R, P_S_SCALE];
const VIV_PARAMS: &[&str] = &[
    P_VIV_U, P_VIV_D, P_VIV_ST, P_VIV_FN, P_VIV_ZETA, P_VIV_CL, P_VIV_K,
];
const FLUTTER_PARAMS: &[&str] = &[P_F_U, P_F_UREF, P_F_C, P_F_M, P_F_K, P_F_SCALE];
const LEAF_PARAMS: &[&str] = &[P_L_SD, P_L_RHO, P_L_CD, P_L_B, P_L_NU, ENV_G];

const RHO_AIR: f64 = 1.204;
const RHO_VIV: f64 = 1.225;

fn val(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.si_value(id)?)
}

fn dimless(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.get_f64(id)?)
}

fn model<T>(r: Result<T, FlowStructuresError>) -> Result<T, LabError> {
    r.map_err(|e| LabError(e.to_string()))
}

// ---------------------------------------------------------------------------
// PH-05-050 Bernoulli
// ---------------------------------------------------------------------------

fn bernoulli_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-050"];
    let rho = val(p, P_B_RHO)?;
    let head = val(p, P_B_H)?;
    let inlet = val(p, P_B_V1)?;
    let area_ratio = dimless(p, P_B_AR)?;
    let gamma = dimless(p, P_B_GAMMA)?;
    let gravity = val(p, ENV_G)?;

    let v_torricelli = model(fs::torricelli_speed(gravity, head))?;
    let dp_venturi = model(fs::venturi_pressure_drop(rho, inlet, area_ratio))?;
    let q_dyn_air = model(fs::bernoulli_total_pressure(0.0, RHO_AIR, 10.0, 0.0, 1.0))?;
    let stag_ratio = model(fs::compressible_stagnation_ratio(gamma, 0.3))?;

    let pressure_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let v = 2.0 * inlet * i as f64 / 60.0;
            let total =
                model(fs::bernoulli_total_pressure(0.0, rho, v, 0.0, gravity)).unwrap_or(0.0);
            (v, total * 1e-3)
        })
        .collect();
    let torricelli_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let h = 2.0 * head * i as f64 / 60.0;
            let v = model(fs::torricelli_speed(gravity, h)).unwrap_or(0.0);
            (h, v)
        })
        .collect();
    let venturi_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let ar = 1.05 + (2.0 * area_ratio - 1.05) * i as f64 / 60.0;
            let dp = model(fs::venturi_pressure_drop(rho, inlet, ar)).unwrap_or(0.0);
            (ar, dp)
        })
        .collect();
    let compressible_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let m = i as f64 / 60.0;
            let r = model(fs::compressible_stagnation_ratio(gamma, m)).unwrap_or(1.0);
            (m, r)
        })
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "total_pressure_vs_speed",
                "speed v (m/s)",
                "total pressure p + 1/2 rho v^2 (kPa)",
                pressure_points,
            ),
            Series::new(
                "torricelli_speed_vs_head",
                "head h (m)",
                "discharge speed (m/s)",
                torricelli_points,
            ),
            Series::new(
                "venturi_pressure_drop_vs_area_ratio",
                "area ratio A1/A2 (1)",
                "pressure drop (Pa)",
                venturi_points,
            ),
            Series::new(
                "stagnation_ratio_vs_mach",
                "Mach number (1)",
                "p0 / p (1)",
                compressible_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Torricelli speed for h=1 m, g=9.80665 (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-050 card checked value v = sqrt(2 g h) = 4.429 m/s",
                ),
                model(fs::torricelli_speed(9.80665, 1.0))?,
                4.429,
                2.0e-3,
            ),
            Check::relative(
                "Venturi pressure drop for area ratio 2, v1=1 m/s, water (Pa)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-050 card checked value dp = 0.5*998*(2^2 - 1) = 1497 Pa",
                ),
                dp_venturi,
                1497.0,
                2.0e-3,
            ),
            Check::relative(
                "dynamic pressure of air at 10 m/s (Pa)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-050 card checked value 1/2*1.204*10^2 = 60.2 Pa",
                ),
                q_dyn_air,
                60.2,
                1.0e-3,
            ),
            Check::relative(
                "compressible stagnation ratio at M=0.3, gamma=1.4",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-050 card checked value p0/p = 1.06443",
                ),
                model(fs::compressible_stagnation_ratio(1.4, 0.3))?,
                1.06443,
                5.0e-4,
            ),
            Check::relative(
                "Torricelli speed at lab gravity compared with card value",
                TERMS,
                (
                    Evidence::Analytic,
                    "card value 4.429 m/s at standard gravity; env.planet gravity differs by 0.08%",
                ),
                v_torricelli,
                4.429,
                2.0e-3,
            ),
            Check::relative(
                "compressible ratio at lab gamma compared with card value",
                TERMS,
                (
                    Evidence::Analytic,
                    "card value 1.06443 at M=0.3, gamma=1.4",
                ),
                stag_ratio,
                1.06443,
                5.0e-4,
            ),
        ],
        warnings: vec![
            "ベルヌーイの式は定常・非粘性・非圧縮・同一流線上の関係。M>0.3 では圧縮性の補正を使う。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-051 Magnus effect
// ---------------------------------------------------------------------------

fn magnus_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-051"];
    let rho = val(p, P_M_RHO)?;
    let speed = val(p, P_M_U)?;
    let radius = val(p, P_M_R)?;
    let omega = val(p, P_M_W)?;
    let scale = dimless(p, P_M_SCALE)?;
    let gamma = model(fs::magnus_circulation(radius, omega))?;
    let lift = model(fs::kutta_joukowski_lift(rho, speed, gamma))?;
    let lift_pressure = model(fs::lift_from_surface_pressure(
        rho, speed, radius, gamma, 720,
    ))?;
    let cp0 = model(fs::cylinder_pressure_coefficient(0.0, speed, radius, gamma))?;
    let _ = cp0;

    let cp_points: Vec<(f64, f64)> = (0..=120)
        .map(|i| {
            let th = 2.0 * PI * i as f64 / 120.0;
            let cp =
                model(fs::cylinder_pressure_coefficient(th, speed, radius, gamma)).unwrap_or(0.0);
            (th, cp)
        })
        .collect();
    let omega_span = 2.0 * omega.abs().max(1.0);
    let lift_points: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let w = -omega_span + 2.0 * omega_span * i as f64 / 80.0;
            let g = model(fs::magnus_circulation(radius, w)).unwrap_or(0.0);
            let f = model(fs::kutta_joukowski_lift(rho, speed, g)).unwrap_or(0.0) * scale;
            (w, f)
        })
        .collect();

    let s = radius * omega / speed;
    Ok(LabOutput {
        series: vec![
            Series::new(
                "pressure_coefficient_vs_angle",
                "cylinder angle theta (rad)",
                "Cp (1)",
                cp_points,
            ),
            Series::new(
                "lift_per_length_vs_angular_velocity",
                "angular velocity omega (rad/s)",
                "lift per unit length F'/L (N/m)",
                lift_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "circulation Gamma for R=0.05 m, omega=20 rad/s (m^2/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-051 card checked value Gamma = 0.31416 m^2/s",
                ),
                gamma,
                0.31416,
                1.0e-4,
            ),
            Check::relative(
                "Kutta-Joukowski lift magnitude per unit length (N/m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-051 card checked value |F'| = 3.8485 N/m",
                ),
                lift.abs(),
                3.8485,
                1.0e-4,
            ),
            Check::relative(
                "surface-pressure integral lift vs Kutta-Joukowski lift",
                TERMS,
                (
                    Evidence::Convergence,
                    "midpoint integration of -int (1/2 rho U^2 Cp) sin(theta) R dtheta over 720 panels vs -rho U Gamma",
                ),
                lift_pressure,
                lift,
                1.0e-6,
            ),
            Check::relative(
                "rotation ratio 2 pi S for R=0.05 m, omega=20 rad/s, U=10 m/s",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-051 card checked value 2 pi S = 0.6283",
                ),
                2.0 * PI * s,
                0.6283,
                1.0e-4,
            ),
            Check::absolute(
                "lift at zero rotation (N/m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-051 card L0: omega=0 gives F=0",
                ),
                model(fs::kutta_joukowski_lift(
                    rho,
                    speed,
                    model(fs::magnus_circulation(radius, 0.0))?,
                ))?
                .abs(),
                0.0,
                1.0e-15,
            ),
        ],
        warnings: vec![
            "理想流体の円柱（Kutta–Joukowski）モデル。実在の粘性・剥離・球の揚力係数表（Bearman & Harvey 1976）は未照合で、実測より大きい揚力を与える。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-066 water hammer
// ---------------------------------------------------------------------------

fn water_hammer_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-066"];
    let k_bulk = val(p, P_W_K)?;
    let e_pipe = val(p, P_W_E)?;
    let diameter = val(p, P_W_D)?;
    let thickness = val(p, P_W_T)?;
    let length = val(p, P_W_L)?;
    let dv = val(p, P_W_DV)?;
    let rho = val(p, P_W_RHO)?;
    let fixity = dimless(p, P_W_C1)?;
    let e_scale = dimless(p, P_W_ESCALE)?;
    let k_scale = dimless(p, P_W_KSCALE)?;
    let k_eff = k_bulk * k_scale;
    let e_eff = e_pipe * e_scale;
    let c = model(fs::pressure_wave_speed(
        k_eff, rho, e_eff, diameter, thickness, fixity,
    ))?;
    let dp = model(fs::joukowsky_pressure_rise(rho, c, dv))?;
    let history = model(fs::water_hammer_history(length, c, rho, dv, 80, 190))?;
    let p_max = history.iter().map(|(_, p)| *p).fold(0.0_f64, f64::max);

    let c_k_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let k = 0.5 * k_bulk + 2.0 * k_bulk * i as f64 / 60.0;
            let cc = model(fs::pressure_wave_speed(
                k * k_scale,
                rho,
                e_eff,
                diameter,
                thickness,
                fixity,
            ))
            .unwrap_or(0.0);
            (k * 1e-9, cc)
        })
        .collect();

    let c_inf_elastic = model(fs::pressure_wave_speed(
        k_eff, rho, 1.0e30, diameter, thickness, fixity,
    ))?;
    let c_inf_bulk = model(fs::pressure_wave_speed(
        1.0e18, rho, e_eff, diameter, thickness, fixity,
    ))?;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "valve_pressure_history",
                "time (s)",
                "valve gauge pressure (MPa)",
                history.iter().map(|(t, p)| (*t, p * 1e-6)).collect(),
            ),
            Series::new(
                "wave_speed_vs_bulk_modulus",
                "bulk modulus K (GPa)",
                "pressure wave speed c (m/s)",
                c_k_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "elastic-pipe wave speed at card parameters (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-066 card checked value c = 1193 m/s for K=2.2e9, rho=998, E=2e11, D/e=50, c1=1",
                ),
                c,
                1193.0,
                2.0e-3,
            ),
            Check::relative(
                "Joukowsky pressure rise at card parameters (Pa)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-066 card checked value dp = rho c dv ≈ 1.19e6 Pa",
                ),
                dp,
                1.19e6,
                1.0e-2,
            ),
            Check::relative(
                "MOC valve pressure maximum vs Joukowsky rise",
                TERMS,
                (
                    Evidence::Convergence,
                    "frictionless method-of-characteristics solution compared with the closed-form Joukowsky rise",
                ),
                p_max,
                dp,
                1.0e-6,
            ),
            Check::relative(
                "rigid-pipe limit E -> infinity: c -> sqrt(K/rho) (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-066 card limit: K=2.2e9, rho=998 gives 1485 m/s",
                ),
                c_inf_elastic,
                (2.2e9_f64 / 998.0).sqrt(),
                1.0e-6,
            ),
            Check::relative(
                "incompressible-liquid limit K -> infinity: c -> sqrt(E e/(rho D)) (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-066 card limit: E=2e11, e=0.001, D=0.05, rho=998 gives about 2.0e3 m/s",
                ),
                c_inf_bulk,
                (2.0e11_f64 * 0.001 / (998.0 * 0.05)).sqrt(),
                1.0e-6,
            ),
        ],
        warnings: vec![
            "水撃の特性曲線計算は摩擦・キャビテーション下限を除いた線形モデル。K=2.2e9 Pa、E=2e11 Pa、c1=1 はカードの暫定値（原典未照合）。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-070 free vortex
// ---------------------------------------------------------------------------

fn free_vortex_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-070"];
    let gamma = val(p, P_V_GAMMA)?;
    let core = val(p, P_V_CORE)?;
    let gravity = val(p, ENV_G)?;
    let vcore = model(fs::rankine_tangential_velocity(gamma, core, core))?;
    let v_expected = gamma / (2.0 * PI * core);
    let drop = model(fs::free_surface_drop(gamma, 9.81, 0.05))?;
    let drop2 = model(fs::free_surface_drop(2.0 * gamma, 9.81, 0.05))?;
    let eps = 1e-9 * core;
    let z_in = model(fs::rankine_surface_height(
        0.0,
        gamma,
        gravity,
        core,
        core - eps,
    ))?;
    let z_out = model(fs::rankine_surface_height(0.0, gamma, gravity, core, core))?;
    let z_zero = model(fs::rankine_surface_height(
        0.0,
        0.0,
        gravity,
        core,
        0.5 * core,
    ))?;

    let r_max = 0.1_f64.max(4.0 * core);
    let velocity_points: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let r = 1e-4 + (r_max - 1e-4) * i as f64 / 100.0;
            let v = model(fs::rankine_tangential_velocity(gamma, core, r)).unwrap_or(0.0);
            (r * 1e3, v)
        })
        .collect();
    let surface_points: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let r = 1e-4 + (r_max - 1e-4) * i as f64 / 100.0;
            let z = model(fs::rankine_surface_height(0.0, gamma, gravity, core, r)).unwrap_or(0.0);
            (r * 1e3, z * 1e3)
        })
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "tangential_velocity_vs_radius",
                "radius r (mm)",
                "tangential velocity u_theta (m/s)",
                velocity_points,
            ),
            Series::new(
                "surface_height_vs_radius",
                "radius r (mm)",
                "surface height relative to far field (mm)",
                surface_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "free-surface drop at Gamma=0.1, r=0.05, g=9.81 (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-070 card checked value Delta = Gamma^2/(8 pi^2 g r^2) ≈ 5.16 mm",
                ),
                drop,
                5.16e-3,
                2.0e-3,
            ),
            Check::relative(
                "funnel depth scaling Delta(2 Gamma) / Delta(Gamma) = 4",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-070 card: Delta proportional to Gamma^2",
                ),
                drop2 / drop,
                4.0,
                1.0e-12,
            ),
            Check::relative(
                "Rankine velocity continuity at r = r_core",
                TERMS,
                (
                    Evidence::Analytic,
                    "inner Omega*r_c equals outer Gamma/(2 pi r_c)",
                ),
                vcore,
                v_expected,
                1.0e-12,
            ),
            Check::absolute(
                "surface-height jump across r = r_core (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "Rankine surface profile is continuous at the core radius",
                ),
                (z_in - z_out).abs(),
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "flat surface at Gamma = 0",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-070 card: Gamma=0 gives no funnel",
                ),
                z_zero,
                0.0,
                1.0e-15,
            ),
        ],
        warnings: vec![
            "Rankine 複合渦の解析モデル。空気コアの半径・排水口流量・粘性は T1 の範囲外で、漏斗は外側の自由渦領域の式。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-071 secondary flow
// ---------------------------------------------------------------------------

fn secondary_flow_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-071"];
    const NU_WATER: f64 = 1.0e-6;
    let mean_speed = val(p, P_S_U)?;
    let diameter = val(p, P_S_D)?;
    let bend = val(p, P_S_R)?;
    let scale = dimless(p, P_S_SCALE)?;
    let reynolds = mean_speed * diameter / NU_WATER;
    let de = model(fs::dean_number(reynolds, diameter, bend))?;
    let a = 0.5 * diameter;

    let profile_points: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let u = i as f64 / 80.0;
            let (ur, ut) = model(fs::secondary_velocity(
                mean_speed,
                diameter,
                bend,
                u * a,
                0.5 * PI,
                scale,
            ))
            .unwrap_or((0.0, 0.0));
            let speed = (ur * ur + ut * ut).sqrt();
            (u, speed * 1e3)
        })
        .collect();
    let de_points: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let u = 0.2 * mean_speed + 2.0 * mean_speed * i as f64 / 80.0;
            let re = u * diameter / NU_WATER;
            let d = model(fs::dean_number(re, diameter, bend)).unwrap_or(0.0);
            (re, d)
        })
        .collect();

    let (ur_far, ut_far) = model(fs::secondary_velocity(
        mean_speed,
        diameter,
        1.0e12,
        0.4 * a,
        0.7,
        scale,
    ))?;
    let mut wall_max = 0.0_f64;
    for i in 0..=36 {
        let th = PI * i as f64 / 36.0;
        let (ur, ut) = model(fs::secondary_velocity(
            mean_speed, diameter, bend, a, th, scale,
        ))?;
        wall_max = wall_max.max(ur.abs()).max(ut.abs());
    }
    let (ur1, ut1) = model(fs::secondary_velocity(
        mean_speed,
        diameter,
        bend,
        0.4 * a,
        0.785,
        scale,
    ))?;
    let (ur2, ut2) = model(fs::secondary_velocity(
        mean_speed,
        diameter,
        bend,
        0.4 * a,
        0.785,
        2.0 * scale,
    ))?;
    let s1 = (ur1 * ur1 + ut1 * ut1).sqrt();
    let s2 = (ur2 * ur2 + ut2 * ut2).sqrt();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "secondary_speed_profile",
                "normalized radius r/a (1)",
                "secondary speed (mm/s)",
                profile_points,
            ),
            Series::new(
                "dean_number_vs_reynolds",
                "Reynolds number (1)",
                "Dean number (1)",
                de_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Dean number for Re=1000, D=0.02 m, R=0.2 m",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-071 card checked value De = 1000*sqrt(0.02/0.4) = 223.6",
                ),
                model(fs::dean_number(1000.0, 0.02, 0.2))?,
                223.6,
                1.0e-4,
            ),
            Check::relative(
                "Dean number at lab operating point",
                TERMS,
                (
                    Evidence::Analytic,
                    "De = (U D / nu) sqrt(D/(2R)) with Re = U D/nu at nu=1e-6 m^2/s",
                ),
                de,
                reynolds * (diameter / (2.0 * bend)).sqrt(),
                1.0e-12,
            ),
            Check::absolute(
                "secondary velocity as bend radius R -> infinity (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-071 card: R -> infinity gives straight-pipe flow and zero secondary velocity",
                ),
                ur_far.abs().max(ut_far.abs()),
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "maximum velocity at the pipe wall (m/s)",
                TERMS,
                (
                    Evidence::Invariant,
                    "no-penetration and no-slip: both secondary velocity components vanish at r = a",
                ),
                wall_max,
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "secondary velocity scales linearly with scale (ratio at 2x)",
                TERMS,
                (
                    Evidence::Invariant,
                    "field amplitude is proportional to the counterfactual scale",
                ),
                s2 / s1,
                2.0,
                1.0e-12,
            ),
        ],
        warnings: vec![
            "曲がり管内の二次流れは、非圧縮の二セル流線関数による運動学的な T1 近似。Dean の摂動解の係数と乱流遷移は未照合。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-079 vortex-induced vibration
// ---------------------------------------------------------------------------

fn viv_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-079"];
    let speed = val(p, P_VIV_U)?;
    let diameter = val(p, P_VIV_D)?;
    let st = dimless(p, P_VIV_ST)?;
    let fn_hz = val(p, P_VIV_FN)?;
    let zeta = dimless(p, P_VIV_ZETA)?;
    let cl = dimless(p, P_VIV_CL)?;
    let stiffness = val(p, P_VIV_K)?;
    let fs_hz = model(fs::vortex_shedding_frequency(st, speed, diameter))?;
    let ur = model(fs::reduced_velocity(speed, fn_hz, diameter))?;
    let f0 = model(fs::vortex_force_amplitude(RHO_VIV, speed, diameter, cl))?;
    let r_ratio = fs_hz / fn_hz;
    let amplitude = model(fs::forced_amplitude(f0, stiffness, zeta, r_ratio))?;

    let sweep_points: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let f = fn_hz * (0.2 + 2.8 * i as f64 / 100.0);
            let r = f / fn_hz;
            let a = model(fs::forced_amplitude(f0, stiffness, zeta, r)).unwrap_or(0.0);
            (f, a * 1e3)
        })
        .collect();
    let fs_points: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let u = 0.2 * speed + 2.0 * speed * i as f64 / 80.0;
            let f = model(fs::vortex_shedding_frequency(st, u, diameter)).unwrap_or(0.0);
            (u, f)
        })
        .collect();
    let time_points: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let t = 2.0 * i as f64 / (100.0 * fs_hz);
            let x = amplitude * (2.0 * PI * fs_hz * t).sin();
            (t * 1e3, x * 1e3)
        })
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "amplitude_vs_drive_frequency",
                "forcing frequency f (Hz)",
                "vibration amplitude X (mm)",
                sweep_points,
            ),
            Series::new(
                "shedding_frequency_vs_velocity",
                "flow speed U (m/s)",
                "Strouhal frequency f_s (Hz)",
                fs_points,
            ),
            Series::new(
                "displacement_vs_time",
                "time (ms)",
                "displacement x (mm)",
                time_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Strouhal frequency for U=1 m/s, D=0.1 m, St=0.2 (Hz)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-079 card checked value f_s = 2.0 Hz",
                ),
                model(fs::vortex_shedding_frequency(0.2, 1.0, 0.1))?,
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "reduced velocity for U=1, f_n=2 Hz, D=0.1 m",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-079 card checked value U_r = 5",
                ),
                model(fs::reduced_velocity(1.0, 2.0, 0.1))?,
                5.0,
                1.0e-12,
            ),
            Check::relative(
                "resonance amplitude at r=1, F0=1, k=1, zeta=0.01 (m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-079 card checked value X = F0/(2 k zeta) = 50 m",
                ),
                model(fs::forced_amplitude(1.0, 1.0, 0.01, 1.0))?,
                50.0,
                1.0e-9,
            ),
            Check::relative(
                "low-frequency limit r -> 0: X -> F0/k",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-079 card L1 limit",
                ),
                model(fs::forced_amplitude(1.0, 1.0, 0.01, 0.0))?,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "resonance amplitude ratio for doubled damping ratio",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-079 amplitude at resonance scales as 1/zeta",
                ),
                model(fs::forced_amplitude(1.0, 1.0, 0.02, 1.0))?
                    / model(fs::forced_amplitude(1.0, 1.0, 0.01, 1.0))?,
                0.5,
                1.0e-12,
            ),
            Check::relative(
                "shedding frequency at lab point",
                TERMS,
                (
                    Evidence::Analytic,
                    "f_s = St U / D",
                ),
                fs_hz,
                st * speed / diameter,
                1.0e-12,
            ),
            Check::relative(
                "reduced velocity at lab point",
                TERMS,
                (
                    Evidence::Analytic,
                    "U_r = U / (f_n D)",
                ),
                ur,
                speed / (fn_hz * diameter),
                1.0e-12,
            ),
        ],
        warnings: vec![
            "St≈0.2 は円柱・Re 10^3〜2e5 の目安。揚力振幅 C_L の既定 0.5・固有振動数と減衰はシーンの入力で、原典未照合。ロックインによる周波数引き込みは T1 では表さない。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-080 flutter
// ---------------------------------------------------------------------------

fn flutter_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-080"];
    let speed = val(p, P_F_U)?;
    let uref = val(p, P_F_UREF)?;
    let damping = val(p, P_F_C)?;
    let mass = val(p, P_F_M)?;
    let stiffness = val(p, P_F_K)?;
    let scale = dimless(p, P_F_SCALE)?;
    let crit = model(fs::flutter_critical_speed(uref, scale))?;

    let growth_points: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let w = 3.0 * speed * i as f64 / 80.0;
            let ca_i = model(fs::aero_dynamic_damping(damping, w, uref, scale)).unwrap_or(0.0);
            let ce_i = model(fs::effective_damping(damping, ca_i)).unwrap_or(0.0);
            let s = model(fs::flutter_growth_rate(mass, ce_i)).unwrap_or(0.0);
            (w, s)
        })
        .collect();
    let zeta_points: Vec<(f64, f64)> = (0..=80)
        .map(|i| {
            let w = 3.0 * speed * i as f64 / 80.0;
            let ca_i = model(fs::aero_dynamic_damping(damping, w, uref, scale)).unwrap_or(0.0);
            let ce_i = model(fs::effective_damping(damping, ca_i)).unwrap_or(0.0);
            let z = model(fs::damping_ratio(ce_i, stiffness, mass)).unwrap_or(0.0);
            (w, z)
        })
        .collect();

    let ca_crit = model(fs::aero_dynamic_damping(damping, crit, uref, scale))?;
    let ce_crit = model(fs::effective_damping(damping, ca_crit))?;
    let crit_double_scale = model(fs::flutter_critical_speed(uref, 2.0 * scale))?;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "growth_rate_vs_velocity",
                "velocity U (m/s)",
                "growth rate sigma (1/s)",
                growth_points,
            ),
            Series::new(
                "damping_ratio_vs_velocity",
                "velocity U (m/s)",
                "damping ratio zeta (1)",
                zeta_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "effective damping for c=0.1, c_a=-0.3 (N s/m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-080 card checked value c_eff = -0.2",
                ),
                model(fs::effective_damping(0.1, -0.3))?,
                -0.2,
                1.0e-12,
            ),
            Check::relative(
                "growth rate for m=1, c_eff=-0.2 (1/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-080 card checked value sigma = 0.1 s^-1",
                ),
                model(fs::flutter_growth_rate(1.0, -0.2))?,
                0.1,
                1.0e-12,
            ),
            Check::relative(
                "damping ratio for k=1, m=1, c_eff=-0.2",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-080 card checked value zeta = -0.1",
                ),
                model(fs::damping_ratio(-0.2, 1.0, 1.0))?,
                -0.1,
                1.0e-12,
            ),
            Check::absolute(
                "effective damping at critical flutter speed",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-080: c_a(U_F) = -c at the flutter threshold",
                ),
                ce_crit.abs(),
                0.0,
                1.0e-14,
            ),
            Check::relative(
                "critical speed scales as 1/scale when coupling doubles",
                TERMS,
                (
                    Evidence::Analytic,
                    "U_F = U_ref / scale",
                ),
                crit_double_scale / crit,
                0.5,
                1.0e-12,
            ),
            Check::relative(
                "growth rate at zero speed equals -c/(2m)",
                TERMS,
                (
                    Evidence::Analytic,
                    "no aerodynamic damping at U=0",
                ),
                model(fs::flutter_growth_rate(
                    mass,
                    model(fs::effective_damping(damping, 0.0))?,
                ))?,
                -damping / (2.0 * mass),
                1.0e-12,
            ),
        ],
        warnings: vec![
            "線形の一自由度空気力減衰モデル。基準フラッター速度 U_ref はシーン入力で、翼形状ごとの非定常空気力（Theodorsen 1935）は未照合。".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-05-089 falling plate / leaf
// ---------------------------------------------------------------------------

fn leaf_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-05-089"];
    let sd = val(p, P_L_SD)?;
    let rho = val(p, P_L_RHO)?;
    let cd = dimless(p, P_L_CD)?;
    let width = val(p, P_L_B)?;
    let nu = val(p, P_L_NU)?;
    let gravity = val(p, ENV_G)?;
    let u_term = model(fs::leaf_terminal_velocity(sd, gravity, rho, cd))?;
    let re = model(fs::leaf_reynolds(u_term, width, nu))?;
    let mstar = model(fs::leaf_mass_ratio(sd, rho, width))?;

    let u_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let sa = 0.2 * sd + 2.8 * sd * i as f64 / 60.0;
            let u = model(fs::leaf_terminal_velocity(sa, gravity, rho, cd)).unwrap_or(0.0);
            (sa, u)
        })
        .collect();
    let re_points: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let b = 0.2 * width + 1.8 * width * i as f64 / 60.0;
            let r = model(fs::leaf_reynolds(u_term, b, nu)).unwrap_or(0.0);
            (b * 100.0, r * 1e-3)
        })
        .collect();

    let u4 = model(fs::leaf_terminal_velocity(4.0 * sd, gravity, rho, cd))?;
    let u_cd2 = model(fs::leaf_terminal_velocity(sd, gravity, rho, 2.0 * cd))?;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "terminal_velocity_vs_areal_density",
                "areal density sigma_A (kg/m^2)",
                "terminal speed U (m/s)",
                u_points,
            ),
            Series::new(
                "reynolds_vs_width",
                "plate width b (cm)",
                "Reynolds number (1e3)",
                re_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "terminal speed for sigma_A=0.08, rho=1.2, C_D=1.2 (m/s)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-089 card checked value U = 1.0440 m/s (g=9.81 m/s^2; env gravity differs by 0.08%)",
                ),
                u_term,
                1.0440,
                2.0e-3,
            ),
            Check::relative(
                "plate Reynolds number for b=0.1 m (Re)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-089 card checked value Re ≈ 6.96e3",
                ),
                re,
                6.96e3,
                5.0e-3,
            ),
            Check::relative(
                "mass ratio m* = sigma_A/(rho_f b)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-089 card checked value m* = 0.667",
                ),
                mstar,
                0.667,
                1.0e-3,
            ),
            Check::relative(
                "terminal speed scaling U(4 sigma_A)/U(sigma_A) = 2",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-089 card: U proportional to sigma_A^(1/2)",
                ),
                u4 / u_term,
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "terminal speed scaling U(2 C_D)/U(C_D) = 1/sqrt(2)",
                TERMS,
                (
                    Evidence::Analytic,
                    "PH-05-089 card: U proportional to C_D^(-1/2)",
                ),
                u_cd2 / u_term,
                1.0 / 2.0_f64.sqrt(),
                1.0e-12,
            ),
        ],
        warnings: vec![
            "落ち葉の T0 終端速度のみを実装した。T1 の揺れ・回転には迎角依存の経験表 C_D(α), C_L(α)（Andersen ら 2005）が必要で、原典未照合のため揺れの軌道は出さない。".into(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "fluid.flow_structures.bernoulli",
            title: "ベルヌーイの定理・トリチェリ・ベンチュリ・圧縮性補正",
            terms: &["PH-05-050"],
            params: BERNOULLI_PARAMS,
            run: bernoulli_lab,
        },
        Lab {
            id: "fluid.flow_structures.magnus",
            title: "回転円柱の循環とマグヌス揚力（Kutta–Joukowski）",
            terms: &["PH-05-051"],
            params: MAGNUS_PARAMS,
            run: magnus_lab,
        },
        Lab {
            id: "fluid.flow_structures.water_hammer",
            title: "水撃作用の圧力波速度・Joukowsky 上昇・特性曲線",
            terms: &["PH-05-066"],
            params: WATER_PARAMS,
            run: water_hammer_lab,
        },
        Lab {
            id: "fluid.flow_structures.free_vortex",
            title: "自由渦・Rankine 複合渦の水面の漏斗",
            terms: &["PH-05-070"],
            params: VORTEX_PARAMS,
            run: free_vortex_lab,
        },
        Lab {
            id: "fluid.flow_structures.secondary_flow",
            title: "曲がり管の二次流れ（Dean 数と二セル流線）",
            terms: &["PH-05-071"],
            params: SECONDARY_PARAMS,
            run: secondary_flow_lab,
        },
        Lab {
            id: "fluid.flow_structures.vortex_induced_vibration",
            title: "渦励振のストローハル周波数と共振振幅",
            terms: &["PH-05-079"],
            params: VIV_PARAMS,
            run: viv_lab,
        },
        Lab {
            id: "fluid.flow_structures.flutter",
            title: "フラッターの成長率・減衰比・臨界速度",
            terms: &["PH-05-080"],
            params: FLUTTER_PARAMS,
            run: flutter_lab,
        },
        Lab {
            id: "fluid.flow_structures.falling_plate",
            title: "流体中の板の終端速度と質量比（落ち葉運動 T0）",
            terms: &["PH-05-089"],
            params: LEAF_PARAMS,
            run: leaf_lab,
        },
    ]
}
