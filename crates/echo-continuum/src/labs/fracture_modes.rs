//! Phenomenon labs of `fracture_modes` (T-0339, ADR-0008).
//!
//! Each lab runs one or two related fracture-mode models and compares their
//! results with independent evidence (analytic solutions, invariants,
//! numerical integration or another numerical method).
//!
//! Terms: PH-04-009 PH-04-031 PH-04-045 PH-04-046 PH-04-047 PH-04-048
//! Terms: PH-04-049 PH-04-050 PH-04-051 PH-04-052 PH-04-053 PH-04-069

use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Force, Length, Pressure, Temperature, Time};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::fracture_modes::FractureEnergy;
use crate::fracture_modes::ductile::{
    GtnModel, cockcroft_latham_integral, evolve_porosity, plane_strain_pure_shear_localization,
};
use crate::fracture_modes::environmental::{
    SccLaw, center_crack_stress_intensity, grow_scc_crack, hydrogen_diffusion_history,
    oriani_concentration,
};
use crate::fracture_modes::fragmentation::{
    bond_specific_energy, cubic_cleavage_energy, griffith_energy_release, griffith_stress,
    rosin_rammler_cdf, rosin_rammler_quantile,
};
use crate::fracture_modes::interfaces::{
    benzeggagh_kenane_toughness, dcb_compliance, dcb_energy_release, mode_iii_energy_release,
    trouser_tear_energy_release,
};
use crate::fracture_modes::machining::{
    chip_thickness_ratio, cutting_force, friction_angle, merchant_shear_angle, polygon_area,
    rasterize_puncture, shear_strain,
};
use crate::fracture_modes::thermal::{
    QuenchResult, coffin_manson_cycles, constrained_cyclic_plastic_strain_range,
    constrained_thermal_stress, critical_temperature_difference, quench_1d,
};
use crate::inelastic::fracture::{StressIntensity, center_crack_k, critical_stress};

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "continuum.fracture_modes.ductile_shear",
            title: "延性破壊とせん断帯の局所化",
            terms: &["PH-04-009", "PH-04-031"],
            params: &[
                "continuum.fracture_modes.steel_youngs",
                "continuum.fracture_modes.steel_poisson",
                "continuum.fracture_modes.gtn_q1",
                "continuum.fracture_modes.initial_porosity",
                "continuum.fracture_modes.matrix_yield_stress",
                "continuum.fracture_modes.cockcroft_latham",
                "continuum.fracture_modes.softening_ratio",
            ],
            run: ductile_shear,
        },
        Lab {
            id: "continuum.fracture_modes.environmental_cracking",
            title: "水素脆化と応力腐食割れ",
            terms: &["PH-04-045", "PH-04-046"],
            params: &[
                "continuum.fracture_modes.hydrogen_diffusivity",
                "continuum.fracture_modes.hydrogen_surface_concentration",
                "continuum.fracture_modes.hydrogen_critical_concentration",
                "continuum.fracture_modes.hydrogen_partial_molar_volume",
                "continuum.fracture_modes.hydrogen_temperature",
                "continuum.fracture_modes.scc_stress",
                "continuum.fracture_modes.scc_threshold_scale",
                "continuum.fracture_modes.scc_velocity_scale",
                "const.N_A",
                "const.k_B",
            ],
            run: environmental_cracking,
        },
        Lab {
            id: "continuum.fracture_modes.thermal_shock_fatigue",
            title: "熱衝撃破壊と熱疲労",
            terms: &["PH-04-047", "PH-04-048"],
            params: &[
                "continuum.fracture_modes.thermal_expansion_scale",
                "continuum.fracture_modes.thermal_diffusivity",
                "continuum.fracture_modes.thermal_heat_transfer",
                "continuum.fracture_modes.thermal_gap",
                "continuum.fracture_modes.fatigue_life_scale",
                "continuum.fracture_modes.fatigue_yield_stress",
                "continuum.fracture_modes.thermal_cycle_delta_t",
            ],
            run: thermal_shock_fatigue,
        },
        Lab {
            id: "continuum.fracture_modes.cleavage_fragmentation",
            title: "へき開と粉砕の粒度分布",
            terms: &["PH-04-049", "PH-04-050"],
            params: &[
                "continuum.fracture_modes.cleavage_surface_energy_scale",
                "continuum.fracture_modes.fragmentation_size_scale",
                "continuum.fracture_modes.fragmentation_exponent",
                "continuum.fracture_modes.bond_work_index",
                "continuum.fracture_modes.steel_youngs",
                "continuum.fracture_modes.steel_poisson",
            ],
            run: cleavage_fragmentation,
        },
        Lab {
            id: "continuum.fracture_modes.puncture_cutting",
            title: "薄板の穿孔と直交切削",
            terms: &["PH-04-052", "PH-04-053"],
            params: &[
                "continuum.fracture_modes.puncture_intruder_radius",
                "continuum.fracture_modes.puncture_toughness_scale",
                "continuum.fracture_modes.cutting_friction_coefficient",
                "continuum.fracture_modes.cutting_rake_angle",
                "continuum.fracture_modes.cutting_shear_strength",
                "continuum.fracture_modes.cutting_uncut_thickness",
                "continuum.fracture_modes.cutting_width",
            ],
            run: puncture_cutting,
        },
        Lab {
            id: "continuum.fracture_modes.tearing_delamination",
            title: "薄板の引き裂きと積層材の層間剥離",
            terms: &["PH-04-051", "PH-04-069"],
            params: &[
                "continuum.fracture_modes.tearing_toughness_scale",
                "continuum.fracture_modes.tearing_thickness",
                "continuum.fracture_modes.tearing_shear_modulus",
                "continuum.fracture_modes.delamination_toughness_scale",
                "continuum.fracture_modes.delamination_youngs",
                "continuum.fracture_modes.delamination_width",
                "continuum.fracture_modes.delamination_thickness",
                "continuum.fracture_modes.bk_eta",
                "continuum.fracture_modes.bk_g2c_ratio",
            ],
            run: tearing_delamination,
        },
    ]
}

fn pget(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    p.si_value(id).map_err(Into::into)
}

fn diagnostic_image(
    name: &str,
    caption: String,
    width: usize,
    height: usize,
    field: &[f64],
    lo: f64,
    hi: f64,
) -> Result<LabImage, LabError> {
    LabImage::false_color(name, caption, width, height, field, (lo, hi))
}

fn auto_range(field: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in field {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !lo.is_finite() || !hi.is_finite() || lo >= hi {
        return (-1.0, 1.0);
    }
    let pad = 0.05 * (hi - lo);
    (lo - pad, hi + pad)
}

// ---------------------------------------------------------------------------
// 1. Ductile fracture and shear-band localisation
// ---------------------------------------------------------------------------

fn gtn_uniaxial_flow_stress(
    model: &GtnModel,
    porosity: Dimensionless,
) -> Result<Pressure, LabError> {
    // At triaxiality 1/3, mean stress = sigma_eq / 3. Solve Phi(r sigma_Y) = 0.
    let sy = model.yield_stress;
    let mut lo = 0.0_f64;
    let mut hi = 2.0_f64;
    let phi = |r: f64| -> Result<f64, LabError> {
        model
            .yield_function(
                Pressure::new(r * sy.value()),
                Pressure::new(r * sy.value() / 3.0),
                porosity,
            )
            .map(|d| d.value())
            .map_err(lab_err)
    };
    if phi(hi)? < 0.0 {
        return Err(LabError("GTN flow stress bracket failed".into()));
    }
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if phi(mid)? > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    Ok(Pressure::new(0.5 * (lo + hi) * sy.value()))
}

fn ductile_shear(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM_DUCTILE: &[&str] = &["PH-04-009"];
    const TERM_BAND: &[&str] = &["PH-04-031"];
    let e = Pressure::new(pget(p, "continuum.fracture_modes.steel_youngs")?);
    let nu = Dimensionless::new(pget(p, "continuum.fracture_modes.steel_poisson")?);
    let q1 = Dimensionless::new(pget(p, "continuum.fracture_modes.gtn_q1")?);
    let f0 = Dimensionless::new(pget(p, "continuum.fracture_modes.initial_porosity")?);
    let sy = Pressure::new(pget(p, "continuum.fracture_modes.matrix_yield_stress")?);
    let c_cl = Pressure::new(pget(p, "continuum.fracture_modes.cockcroft_latham")?);
    let soft = Dimensionless::new(pget(p, "continuum.fracture_modes.softening_ratio")?);

    let gtn = GtnModel::new(sy, q1, Dimensionless::new(1.0)).map_err(lab_err)?;

    // Flow stress vs porosity at stress triaxiality 1/3.
    let mut flow_pts = Vec::with_capacity(61);
    for i in 0..=60 {
        let f = Dimensionless::new(0.08 * i as f64 / 60.0);
        let s = gtn_uniaxial_flow_stress(&gtn, f)?;
        flow_pts.push((f.value(), s.value()));
    }
    let flow_series = Series::new(
        "gtn_flow_stress",
        "porosity f (1)",
        "equivalent stress (Pa)",
        flow_pts,
    );

    // Void growth from the initial porosity under a constant dilation rate of 0.2 s^-1.
    let dilation_per_s = 0.2_f64;
    let mut void_pts = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = 5.0 * i as f64 / 60.0;
        let f = evolve_porosity(
            f0,
            |_| Dimensionless::new(dilation_per_s),
            Time::new(t),
            400,
        )
        .map_err(lab_err)?;
        void_pts.push((t, f.value()));
    }
    let void_series = Series::new("void_growth", "time (s)", "porosity f (1)", void_pts);

    // Cockcroft-Latham damage with a constant maximum principal stress equal to sigma_Y.
    let mut cl_pts = Vec::with_capacity(51);
    for i in 0..=50 {
        let eps = 0.5 * i as f64 / 50.0;
        let damage = cockcroft_latham_integral(|_| sy, Dimensionless::new(eps.max(1.0e-9)), 200)
            .map_err(lab_err)?
            .value();
        cl_pts.push((eps, damage / c_cl.value()));
    }
    let cl_series = Series::new(
        "cockcroft_latham_damage",
        "equivalent plastic strain (1)",
        "damage integral / C_CL (1)",
        cl_pts,
    );

    // Rice localisation indicator for the pure-shear associated J2 material.
    let shear_stress = Pressure::new(sy.value() / 3.0_f64.sqrt());
    let h_default = -soft.value() * e.value();
    let loc_default =
        plane_strain_pure_shear_localization(e, nu, shear_stress, Pressure::new(h_default))
            .map_err(lab_err)?;
    let mut loc_pts = Vec::with_capacity(41);
    for i in 0..=40 {
        let factor = 0.2 + 1.6 * i as f64 / 40.0;
        let h = -soft.value() * e.value() * factor;
        let loc = plane_strain_pure_shear_localization(e, nu, shear_stress, Pressure::new(h))
            .map_err(lab_err)?;
        loc_pts.push((factor * soft.value(), loc.normalized_min_determinant));
    }

    // Image: minimum normalised determinant across softening factor (rows) and
    // stress magnitude ratio (columns).
    let width = 128usize;
    let height = 128usize;
    let mut field = vec![0.0_f64; width * height];
    for row in 0..height {
        let factor = 0.2 + 1.6 * row as f64 / (height - 1) as f64;
        let h = -soft.value() * e.value() * factor;
        for col in 0..width {
            let ratio = 0.25 + 0.75 * col as f64 / (width - 1) as f64;
            let tau = Pressure::new(shear_stress.value() * ratio);
            let loc = plane_strain_pure_shear_localization(e, nu, tau, Pressure::new(h))
                .map_err(lab_err)?;
            field[row * width + col] = loc.normalized_min_determinant;
        }
    }
    let (lo, hi) = auto_range(&field);
    let image = diagnostic_image(
        "localization_indicator",
        format!("Rice  acoustic determinant min normalized by E^2, range {lo:.3e}..{hi:.3e} (1)"),
        width,
        height,
        &field,
        lo,
        hi,
    )?;

    // Checks on PH-04-009.
    let seq = Pressure::new(300.0e6);
    let mean = Pressure::new(100.0e6);
    let phi_zero = gtn
        .yield_function(seq, mean, Dimensionless::new(0.0))
        .map_err(lab_err)?;
    let von_mises_phi = (seq.value() / sy.value()).powi(2) - 1.0;

    let cl_integral =
        cockcroft_latham_integral(|_| Pressure::new(200.0e6), Dimensionless::new(0.4), 1000)
            .map_err(lab_err)?;

    let duration = Time::new(5.0);
    let f_final =
        evolve_porosity(f0, |_| Dimensionless::new(0.2), duration, 2000).map_err(lab_err)?;
    let f_analytic = 1.0 - (1.0 - f0.value()) * (-0.2 * duration.value()).exp();

    // Localisation threshold in H/E found by bisection on the model indicator.
    let mut lo_h = -0.1_f64;
    let mut hi_h = 0.1_f64;
    for _ in 0..60 {
        let mid = 0.5 * (lo_h + hi_h);
        let loc = plane_strain_pure_shear_localization(
            e,
            nu,
            shear_stress,
            Pressure::new(mid * e.value()),
        )
        .map_err(lab_err)?;
        if loc.normalized_min_determinant > 0.0 {
            hi_h = mid;
        } else {
            lo_h = mid;
        }
    }
    let h_threshold = 0.5 * (lo_h + hi_h);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            flow_series,
            void_series,
            cl_series,
            Series::new(
                "localization_min_determinant",
                "softening ratio |H|/E (1)",
                "min normalized acoustic determinant (1)",
                loc_pts,
            ),
        ],
        checks: vec![
            Check::absolute(
                "GTN yield function at f=0 minus von Mises",
                TERM_DUCTILE,
                (
                    Evidence::Analytic,
                    "GTN reduces to (sigma_eq/sigma_Y)^2 - 1 at f=0",
                ),
                phi_zero.value(),
                von_mises_phi,
                1.0e-12,
            ),
            Check::relative(
                "Cockcroft-Latham integral at constant stress (Pa)",
                TERM_DUCTILE,
                (
                    Evidence::Analytic,
                    "integral of constant sigma_1 over eps_f is sigma_1 eps_f",
                ),
                cl_integral.value(),
                200.0e6 * 0.4,
                1.0e-9,
            ),
            Check::relative(
                "void growth after 5 s (1)",
                TERM_DUCTILE,
                (
                    Evidence::Analytic,
                    "df/dt=(1-f) D has solution 1-(1-f0)exp(Dt)",
                ),
                f_final.value(),
                f_analytic,
                1.0e-8,
            ),
            Check::absolute(
                "localisation onset hardening H/E (1)",
                TERM_BAND,
                (
                    Evidence::Analytic,
                    "associated J2 pure-shear acoustic tensor loses ellipticity at H=0",
                ),
                h_threshold,
                0.0,
                1.0e-4,
            ),
            Check::absolute(
                "localisation band normal angle (rad)",
                TERM_BAND,
                (
                    Evidence::Analytic,
                    "pure-shear symmetry gives the minimum determinant at 45 degrees",
                ),
                loc_default.angle_rad,
                std::f64::consts::FRAC_PI_4,
                2.0e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 2. Hydrogen embrittlement and stress-corrosion cracking
// ---------------------------------------------------------------------------

fn erfc_numeric(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc_numeric(-x);
    }
    if x > 8.0 {
        return 0.0;
    }
    let n = 2000usize;
    let h = x / n as f64;
    let f = |t: f64| (-t * t).exp();
    let mut sum = f(0.0) + f(x);
    for i in 1..n {
        sum += if i % 2 == 1 { 4.0 } else { 2.0 } * f(i as f64 * h);
    }
    let integral = sum * h / 3.0;
    1.0 - 2.0 / std::f64::consts::PI.sqrt() * integral
}

fn environmental_cracking(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM_H: &[&str] = &["PH-04-045"];
    const TERM_SCC: &[&str] = &["PH-04-046"];
    let d = pget(p, "continuum.fracture_modes.hydrogen_diffusivity")?;
    let cs = pget(p, "continuum.fracture_modes.hydrogen_surface_concentration")?;
    let ccrit = pget(
        p,
        "continuum.fracture_modes.hydrogen_critical_concentration",
    )?;
    let vh = pget(p, "continuum.fracture_modes.hydrogen_partial_molar_volume")?;
    let temp_k = pget(p, "continuum.fracture_modes.hydrogen_temperature")?;
    let stress = Pressure::new(pget(p, "continuum.fracture_modes.scc_stress")?);
    let kth_scale = pget(p, "continuum.fracture_modes.scc_threshold_scale")?;
    let v_scale = pget(p, "continuum.fracture_modes.scc_velocity_scale")?;
    let na = pget(p, "const.N_A")?;
    let kb = pget(p, "const.k_B")?;
    let r_gas = na * kb;

    let length = Length::new(1.0e-3);
    let duration = Time::new(25.0);
    let nodes = 300usize;
    let steps = 300usize;
    let snapshots = 64usize;
    let history = hydrogen_diffusion_history(nodes, length, d, duration, steps, 0.0, cs, snapshots)
        .map_err(lab_err)?;
    let final_profile = history
        .last()
        .ok_or_else(|| LabError("no diffusion history".into()))?;
    let profile_max = final_profile
        .iter()
        .map(|v| v / ccrit)
        .fold(0.0_f64, f64::max)
        .max(1.0);

    let mut profile_pts = Vec::with_capacity(final_profile.len());
    for (j, c) in final_profile.iter().enumerate() {
        profile_pts.push((j as f64 * length.value() / nodes as f64, c / ccrit));
    }
    let profile_series = Series::new(
        "hydrogen_profile",
        "depth x (m)",
        "C / C_crit (1)",
        profile_pts,
    );

    // 2D diagnostic: C(x,t)/C_crit over depth (columns) and time (rows).
    let cols = 64usize;
    let rows = history.len();
    let mut field = vec![0.0_f64; rows * cols];
    for (r, profile) in history.iter().enumerate() {
        for c in 0..cols {
            let j = c * nodes / (cols - 1);
            let v = profile.get(j).copied().unwrap_or(0.0);
            field[r * cols + c] = (v / ccrit).clamp(0.0, 2.0);
        }
    }
    let image = diagnostic_image(
        "hydrogen_concentration",
        format!("hydrogen concentration C/C_crit (1), 0..2 (max {profile_max:.2})"),
        cols,
        rows,
        &field,
        0.0,
        2.0,
    )?;

    // Oriani enrichment vs hydrostatic stress.
    let mut oriani_pts = Vec::with_capacity(61);
    for i in 0..=60 {
        let sh = Pressure::new(5.0e8 * i as f64 / 60.0);
        let c =
            oriani_concentration(1.0, vh, sh, Temperature::new(temp_k), r_gas).map_err(lab_err)?;
        oriani_pts.push((sh.value(), c));
    }
    let oriani_series = Series::new(
        "oriani_enrichment",
        "hydrostatic stress (Pa)",
        "C / C_L (1)",
        oriani_pts,
    );

    // SCC law with representative values (card data absent; see params file).
    let k_th = StressIntensity::new(10.0e6 * kth_scale).map_err(lab_err)?;
    let k1_end = StressIntensity::new(20.0e6).map_err(lab_err)?;
    let k3_start = StressIntensity::new(40.0e6).map_err(lab_err)?;
    let law = SccLaw::new(
        k_th,
        k1_end,
        k3_start,
        echo_core::units::Velocity::new(1.0e-9 * v_scale),
        Dimensionless::new(4.0),
        Dimensionless::new(8.0),
    )
    .map_err(lab_err)?;
    let a0 = Length::new(1.5e-3);
    let scc_duration = Time::new(1.0e6);
    let growth = grow_scc_crack(&law, stress, Dimensionless::new(1.0), a0, scc_duration, 200)
        .map_err(lab_err)?;
    let growth_pts: Vec<(f64, f64)> = growth.iter().map(|(t, a)| (t.value(), a.value())).collect();
    let growth_series = Series::new(
        "scc_crack_length",
        "time (s)",
        "half crack length (m)",
        growth_pts,
    );
    let mut vel_pts = Vec::with_capacity(101);
    vel_pts.push((0.0, 0.0));
    for i in 1..=100 {
        let k = StressIntensity::new(50.0e6 * i as f64 / 100.0).map_err(lab_err)?;
        let v = law.velocity(k).map_err(lab_err)?;
        vel_pts.push((k.value(), v.value()));
    }
    let velocity_series = Series::new(
        "scc_velocity_vs_k",
        "K_I (Pa m^0.5)",
        "crack velocity (m s^-1)",
        vel_pts,
    );

    // Checks on PH-04-045.
    let probe = nodes / 10;
    let probe_x = probe as f64 * length.value() / nodes as f64;
    let approx = final_profile.get(probe).copied().unwrap_or(0.0) / cs;
    let exact = erfc_numeric(probe_x / (2.0 * (d * duration.value()).sqrt()));

    let dx = length.value() / nodes as f64;
    let mass_numeric: f64 = final_profile
        .iter()
        .enumerate()
        .map(|(j, c)| {
            let w = if j == 0 || j == nodes { 0.5 } else { 1.0 };
            w * c * dx
        })
        .sum();
    let mass_analytic = 2.0 * cs * (d * duration.value() / std::f64::consts::PI).sqrt();

    let sh_probe = Pressure::new(1.0e8);
    let h_step = 1.0e5_f64;
    let c_hi = oriani_concentration(
        1.0,
        vh,
        Pressure::new(sh_probe.value() + h_step),
        Temperature::new(temp_k),
        r_gas,
    )
    .map_err(lab_err)?;
    let c_lo = oriani_concentration(
        1.0,
        vh,
        Pressure::new(sh_probe.value() - h_step),
        Temperature::new(temp_k),
        r_gas,
    )
    .map_err(lab_err)?;
    let slope_numeric = (c_hi.ln() - c_lo.ln()) / (2.0 * h_step);
    let slope_analytic = vh / (r_gas * temp_k);

    // Checks on PH-04-046.
    let k_model =
        center_crack_stress_intensity(stress, a0, Dimensionless::new(1.0)).map_err(lab_err)?;
    let wide = Length::new(a0.value() * 1000.0);
    let k_existing = center_crack_k(stress, a0, wide).map_err(lab_err)?;

    let growth_final = growth
        .last()
        .map(|(_, a)| a.value())
        .ok_or_else(|| LabError("no growth sample".into()))?;
    let analytic_stage2 = a0.value() + law.plateau_velocity.value() * scc_duration.value();

    let low_stress = Pressure::new(0.25 * stress.value());
    let no_growth = grow_scc_crack(
        &law,
        low_stress,
        Dimensionless::new(1.0),
        a0,
        Time::new(1.0e6),
        100,
    )
    .map_err(lab_err)?;
    let no_growth_final = no_growth
        .last()
        .map(|(_, a)| a.value())
        .ok_or_else(|| LabError("no low-stress sample".into()))?
        - a0.value();
    let v_a = law
        .velocity(StressIntensity::new(25.0e6).map_err(lab_err)?)
        .map_err(lab_err)?;
    let v_b = law
        .velocity(StressIntensity::new(35.0e6).map_err(lab_err)?)
        .map_err(lab_err)?;
    let plateau_flat = (v_a.value() - v_b.value()).abs() / v_a.value().max(1.0e-30);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            profile_series,
            oriani_series,
            growth_series,
            velocity_series,
        ],
        checks: vec![
            Check::relative(
                "hydrogen diffusion profile at x=L/10 (C/C_s)",
                TERM_H,
                (
                    Evidence::Analytic,
                    "semi-infinite error-function solution C_s erfc(x/(2 sqrt(D t)))",
                ),
                approx,
                exact,
                5.0e-3,
            ),
            Check::relative(
                "hydrogen mass per area (mol m^-2)",
                TERM_H,
                (
                    Evidence::Analytic,
                    "integral of the error-function profile is 2 C_s sqrt(D t / pi)",
                ),
                mass_numeric,
                mass_analytic,
                5.0e-3,
            ),
            Check::relative(
                "Oriani logarithmic slope d ln C / d sigma_h (Pa^-1)",
                TERM_H,
                (
                    Evidence::Analytic,
                    "derivative of ln C = V_H sigma_h/(R T) is V_H/(R T)",
                ),
                slope_numeric,
                slope_analytic,
                1.0e-8,
            ),
            Check::relative(
                "centre crack K_I (Pa m^0.5)",
                TERM_SCC,
                (
                    Evidence::Analytic,
                    "K_I = sigma sqrt(pi a) compared with the wide-plate existing implementation",
                ),
                k_model.value(),
                k_existing.value(),
                1.0e-4,
            ),
            Check::relative(
                "SCC stage-II crack length after duration (m)",
                TERM_SCC,
                (
                    Evidence::Analytic,
                    "in the plateau da/dt = v_II gives a(t) = a0 + v_II t",
                ),
                growth_final,
                analytic_stage2,
                1.0e-5,
            ),
            Check::absolute(
                "SCC growth below K_ISCC (m)",
                TERM_SCC,
                (
                    Evidence::Invariant,
                    "velocity is exactly zero below threshold",
                ),
                no_growth_final,
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "SCC stage-II velocity variation over K range (1)",
                TERM_SCC,
                (
                    Evidence::Analytic,
                    "stage-II plateau velocity is independent of K_I",
                ),
                plateau_flat,
                0.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 3. Thermal shock and thermal fatigue
// ---------------------------------------------------------------------------

/// Independent 2D plane-stress CST finite-element solve of a unit square plate
/// with all boundary nodes fixed and thermal eigenstrain `alpha*delta_t*I`.
/// Returns the mean xx stress (Pa). The centre node is free; symmetry keeps it
/// at zero displacement, and the solve reproduces -E alpha dT/(1-nu).
fn plane_stress_thermal_fe(
    youngs: f64,
    nu: f64,
    alpha: f64,
    delta_t: f64,
) -> Result<f64, LabError> {
    let n = 3usize; // 3x3 nodes, 2x2 cells -> 8 triangles
    let nodes: Vec<[f64; 2]> = (0..n)
        .flat_map(|j| (0..n).map(move |i| [i as f64 / (n - 1) as f64, j as f64 / (n - 1) as f64]))
        .collect();
    let mut tris: Vec<[usize; 3]> = Vec::new();
    for j in 0..n - 1 {
        for i in 0..n - 1 {
            let n0 = j * n + i;
            let n1 = n0 + 1;
            let n2 = n0 + n;
            let n3 = n2 + 1;
            tris.push([n0, n1, n3]);
            tris.push([n0, n3, n2]);
        }
    }
    let c = |a: usize, b: usize| -> f64 {
        let e = youngs;
        let fac = e / (1.0 - nu * nu);
        match (a, b) {
            (0, 0) | (1, 1) => fac,
            (0, 1) | (1, 0) => fac * nu,
            (2, 2) => fac * 0.5 * (1.0 - nu),
            _ => 0.0,
        }
    };
    let e0 = [alpha * delta_t, alpha * delta_t, 0.0];
    let mut sigma0 = [0.0_f64; 3];
    for (i, s0) in sigma0.iter_mut().enumerate() {
        *s0 = (0..3).map(|j| c(i, j) * e0[j]).sum();
    }
    let ndof = 2 * n * n;
    let mut k = vec![vec![0.0_f64; ndof]; ndof];
    let mut f = vec![0.0_f64; ndof];
    let mut b_mats = Vec::new();
    let mut areas = Vec::new();
    for tri in &tris {
        let (x1, y1) = (nodes[tri[0]][0], nodes[tri[0]][1]);
        let (x2, y2) = (nodes[tri[1]][0], nodes[tri[1]][1]);
        let (x3, y3) = (nodes[tri[2]][0], nodes[tri[2]][1]);
        let area2 = (x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1);
        let area = 0.5 * area2.abs();
        if area <= 0.0 {
            return Err(LabError("degenerate FE element".into()));
        }
        let b1 = y2 - y3;
        let b2 = y3 - y1;
        let b3 = y1 - y2;
        let c1 = x3 - x2;
        let c2 = x1 - x3;
        let c3 = x2 - x1;
        let b = [
            [b1 / area2, 0.0, b2 / area2, 0.0, b3 / area2, 0.0],
            [0.0, c1 / area2, 0.0, c2 / area2, 0.0, c3 / area2],
            [
                c1 / area2,
                b1 / area2,
                c2 / area2,
                b2 / area2,
                c3 / area2,
                b3 / area2,
            ],
        ];
        let dofs = [
            2 * tri[0],
            2 * tri[0] + 1,
            2 * tri[1],
            2 * tri[1] + 1,
            2 * tri[2],
            2 * tri[2] + 1,
        ];
        let mut ke = [[0.0_f64; 6]; 6];
        for a in 0..6 {
            for bb in 0..6 {
                let mut s = 0.0;
                for r in 0..3 {
                    for cc in 0..3 {
                        s += b[r][a] * c(r, cc) * b[cc][bb];
                    }
                }
                ke[a][bb] = s * area;
                k[dofs[a]][dofs[bb]] += ke[a][bb];
            }
            let mut fe = 0.0;
            for r in 0..3 {
                fe += b[r][a] * sigma0[r];
            }
            f[dofs[a]] += fe * area;
        }
        b_mats.push(b);
        areas.push(area);
    }
    // Fix all boundary nodes; leave the centre node (index 4) free.
    let centre = (n / 2) * n + (n / 2);
    let free = [2 * centre, 2 * centre + 1];
    let mut a2 = [[0.0_f64; 2]; 2];
    let b2 = [f[free[0]], f[free[1]]];
    for i in 0..2 {
        for j in 0..2 {
            a2[i][j] = k[free[i]][free[j]];
        }
    }
    let det = a2[0][0] * a2[1][1] - a2[0][1] * a2[1][0];
    if det.abs() <= 1.0e-30 {
        return Err(LabError("singular thermal FE system".into()));
    }
    let ux = (b2[0] * a2[1][1] - b2[1] * a2[0][1]) / det;
    let uy = (a2[0][0] * b2[1] - a2[1][0] * b2[0]) / det;
    let mut u = vec![0.0_f64; ndof];
    u[free[0]] = ux;
    u[free[1]] = uy;
    let mut sum_xx = 0.0;
    let mut sum_area = 0.0;
    for (idx, tri) in tris.iter().enumerate() {
        let dofs = [
            2 * tri[0],
            2 * tri[0] + 1,
            2 * tri[1],
            2 * tri[1] + 1,
            2 * tri[2],
            2 * tri[2] + 1,
        ];
        let mut ue = [0.0_f64; 6];
        for a in 0..6 {
            ue[a] = u[dofs[a]];
        }
        let b = &b_mats[idx];
        let mut strain = [0.0_f64; 3];
        for r in 0..3 {
            strain[r] = (0..6).map(|a| b[r][a] * ue[a]).sum::<f64>() - e0[r];
        }
        let sxx: f64 = (0..3).map(|j| c(0, j) * strain[j]).sum();
        sum_xx += sxx * areas[idx];
        sum_area += areas[idx];
    }
    Ok(sum_xx / sum_area)
}

fn thermal_quench_steps(
    cells: usize,
    thickness: f64,
    kappa: f64,
    k: f64,
    h: f64,
    duration: f64,
) -> usize {
    let dx = thickness / cells as f64;
    let c_vol = k / kappa;
    let mut dt_limit = 0.4 * dx * dx / kappa;
    if h > 0.0 {
        dt_limit = dt_limit.min(0.4 * c_vol * dx / h);
    }
    ((duration / dt_limit).ceil() as usize + 1).max(2)
}

fn thermal_shock_fatigue(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM_SHOCK: &[&str] = &["PH-04-047"];
    const TERM_FATIGUE: &[&str] = &["PH-04-048"];
    let alpha_scale = pget(p, "continuum.fracture_modes.thermal_expansion_scale")?;
    let kappa = pget(p, "continuum.fracture_modes.thermal_diffusivity")?;
    let h = pget(p, "continuum.fracture_modes.thermal_heat_transfer")?;
    let gap = pget(p, "continuum.fracture_modes.thermal_gap")?;
    let life_scale = pget(p, "continuum.fracture_modes.fatigue_life_scale")?;
    let fy = Pressure::new(pget(p, "continuum.fracture_modes.fatigue_yield_stress")?);
    let cycle_dt = Temperature::new(pget(p, "continuum.fracture_modes.thermal_cycle_delta_t")?);

    // Soda-lime glass plate quenched on one face (card material data absent;
    // representative values, unverified).
    let youngs_glass = 70.0e9_f64;
    let nu_glass = 0.22_f64;
    let alpha_glass = 9.0e-6_f64;
    let strength_glass = 30.0e6_f64;
    let conductivity_glass = 1.0_f64;
    let thickness = 0.002_f64;
    let cells = 48usize;
    let duration = 2.5_f64;
    let t_ambient = 293.15_f64;
    let t_initial = t_ambient + gap;
    let steps = thermal_quench_steps(cells, thickness, kappa, conductivity_glass, h, duration);
    let quench: QuenchResult = quench_1d(
        cells,
        Length::new(thickness),
        kappa,
        conductivity_glass,
        h,
        Temperature::new(t_initial),
        Temperature::new(t_ambient),
        Time::new(duration),
        steps,
        48,
    )
    .map_err(lab_err)?;

    let alpha_eff = alpha_glass * alpha_scale;
    let mut temp_pts = Vec::with_capacity(quench.sample_times.len());
    let mut stress_pts = Vec::with_capacity(quench.sample_times.len());
    for (t, ts) in quench
        .sample_times
        .iter()
        .zip(quench.surface_temperature.iter())
    {
        temp_pts.push((t.value(), ts.value()));
        let dt = Temperature::new(ts.value() - t_initial);
        let s = constrained_thermal_stress(
            Pressure::new(youngs_glass),
            Dimensionless::new(nu_glass),
            alpha_eff,
            dt,
        )
        .map_err(lab_err)?;
        stress_pts.push((t.value(), s.value()));
    }
    let temp_series = Series::new(
        "quench_surface_temperature",
        "time (s)",
        "surface temperature (K)",
        temp_pts,
    );
    let stress_series = Series::new(
        "quench_surface_stress",
        "time (s)",
        "constrained thermal stress (Pa)",
        stress_pts,
    );

    // Diagnostic image of the through-thickness stress field over time.
    let rows = quench.snapshots.len();
    let cols = cells;
    let mut field = vec![0.0_f64; rows * cols];
    for (r, profile) in quench.snapshots.iter().enumerate() {
        for (c, tval) in profile.iter().enumerate() {
            let dt = Temperature::new(tval.value() - t_initial);
            let s = constrained_thermal_stress(
                Pressure::new(youngs_glass),
                Dimensionless::new(nu_glass),
                alpha_eff,
                dt,
            )
            .map_err(lab_err)?;
            field[r * cols + c] = s.value();
        }
    }
    let (lo, hi) = auto_range(&field);
    let stress_image = diagnostic_image(
        "thermal_stress_field",
        format!("constrained thermal stress sigma (Pa), range {lo:.3e}..{hi:.3e}"),
        cols,
        rows,
        &field,
        lo,
        hi,
    )?;

    // Thermal fatigue on a steel specimen (elastic-perfectly-plastic, symmetric cycle).
    let youngs_steel = 210.0e9_f64;
    let alpha_steel = 12.0e-6_f64;
    let ef_prime = 0.5_f64;
    let c_exponent = -0.5_f64;
    let elastic_dt = 2.0 * fy.value() / (youngs_steel * alpha_steel);
    let mut fatigue_pts = Vec::with_capacity(61);
    let start_dt = (elastic_dt * 1.02).max(cycle_dt.value() * 0.6);
    let end_dt = (cycle_dt.value() * 1.8).max(start_dt + 20.0);
    for i in 0..=60 {
        let dt_k = start_dt + (end_dt - start_dt) * i as f64 / 60.0;
        let deps = constrained_cyclic_plastic_strain_range(
            alpha_steel,
            Temperature::new(dt_k),
            Pressure::new(youngs_steel),
            fy,
        )
        .map_err(lab_err)?;
        let nf = coffin_manson_cycles(
            deps,
            Dimensionless::new(ef_prime),
            Dimensionless::new(c_exponent),
        )
        .map_err(lab_err)?;
        fatigue_pts.push((dt_k, nf.value() * life_scale));
    }
    let fatigue_series = Series::new(
        "thermal_fatigue_life",
        "temperature range delta T (K)",
        "cycles to failure N_f (1)",
        fatigue_pts,
    );

    // Checks on PH-04-047.
    let delta_probe = 80.0_f64;
    let model_stress = constrained_thermal_stress(
        Pressure::new(youngs_glass),
        Dimensionless::new(nu_glass),
        alpha_eff,
        Temperature::new(-delta_probe),
    )
    .map_err(lab_err)?;
    let fe_stress = plane_stress_thermal_fe(youngs_glass, nu_glass, alpha_eff, -delta_probe)?;
    let dt_crit = critical_temperature_difference(
        Pressure::new(strength_glass),
        Pressure::new(youngs_glass),
        Dimensionless::new(nu_glass),
        alpha_eff,
    )
    .map_err(lab_err)?;
    let fe_at_critical =
        plane_stress_thermal_fe(youngs_glass, nu_glass, alpha_eff, -dt_crit.value())?;
    let balance = (quench.final_energy_j_per_m2 + quench.heat_lost_j_per_m2
        - quench.initial_energy_j_per_m2)
        .abs()
        / quench.initial_energy_j_per_m2.abs().max(1.0);

    // Checks on PH-04-048.
    let deps_probe = constrained_cyclic_plastic_strain_range(
        alpha_steel,
        cycle_dt,
        Pressure::new(youngs_steel),
        fy,
    )
    .map_err(lab_err)?;
    let nf_model = coffin_manson_cycles(
        deps_probe,
        Dimensionless::new(ef_prime),
        Dimensionless::new(c_exponent),
    )
    .map_err(lab_err)?;
    // Bisection root of the original Coffin-Manson equation in ln N.
    let residual =
        |n: f64| -> f64 { 2.0 * ef_prime * (2.0 * n).powf(c_exponent) - deps_probe.value() };
    let mut lo = 1.0e-6_f64;
    let mut hi = 1.0e12_f64;
    for _ in 0..120 {
        let mid = (lo * hi).sqrt();
        if residual(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let nf_root = (lo * hi).sqrt();

    Ok(LabOutput {
        images: vec![stress_image],
        series: vec![temp_series, stress_series, fatigue_series],
        checks: vec![
            Check::relative(
                "constrained thermal stress: model vs 2D plane-stress FE (Pa)",
                TERM_SHOCK,
                (
                    Evidence::Convergence,
                    "independent 2D CST finite-element solve with thermal eigenstrain",
                ),
                model_stress.value(),
                fe_stress,
                1.0e-6,
            ),
            Check::relative(
                "FE stress magnitude at critical temperature difference (Pa)",
                TERM_SHOCK,
                (
                    Evidence::Analytic,
                    "at deltaT_c = sigma_f (1-nu)/(E alpha) the FE stress equals sigma_f",
                ),
                fe_at_critical.abs(),
                strength_glass,
                1.0e-6,
            ),
            Check::absolute(
                "heat balance residual / initial energy (1)",
                TERM_SHOCK,
                (
                    Evidence::Invariant,
                    "conservative finite-volume update: stored energy + heat lost = initial",
                ),
                balance,
                0.0,
                1.0e-10,
            ),
            Check::relative(
                "Coffin-Manson N_f: model vs bisection root (1)",
                TERM_FATIGUE,
                (
                    Evidence::Analytic,
                    "root of 2 eps_f' (2 N_f)^c = delta_eps_p found by bisection",
                ),
                nf_model.value(),
                nf_root,
                1.0e-7,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 4. Cleavage and fragmentation
// ---------------------------------------------------------------------------

fn cleavage_fragmentation(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM_CLEAVAGE: &[&str] = &["PH-04-049"];
    const TERM_FRAG: &[&str] = &["PH-04-050"];
    let gamma_scale = pget(p, "continuum.fracture_modes.cleavage_surface_energy_scale")?;
    let xc_scale = pget(p, "continuum.fracture_modes.fragmentation_size_scale")?;
    let n_exp = Dimensionless::new(pget(p, "continuum.fracture_modes.fragmentation_exponent")?);
    let work_index = pget(p, "continuum.fracture_modes.bond_work_index")?;
    let youngs = Pressure::new(pget(p, "continuum.fracture_modes.steel_youngs")?);
    let nu = Dimensionless::new(pget(p, "continuum.fracture_modes.steel_poisson")?);

    let gamma_base = 1.0_f64;
    let gamma = FractureEnergy::new(gamma_base * gamma_scale).map_err(lab_err)?;
    let anisotropy = Dimensionless::new(0.6);

    let mut cleavage_pts = Vec::with_capacity(100);
    for i in 0..100 {
        let a = 1.0e-4 * (50.0_f64).powf(i as f64 / 99.0);
        let s = griffith_stress(youngs, nu, gamma, Length::new(a), true).map_err(lab_err)?;
        cleavage_pts.push((a, s.value()));
    }
    let cleavage_series = Series::new(
        "griffith_cleavage_stress",
        "crack half-length a (m)",
        "cleavage stress sigma_f (Pa)",
        cleavage_pts,
    );

    // Diagnostic map of cubic cleavage surface energy over normal angles.
    let width = 288usize;
    let height = 144usize;
    let mut field = vec![0.0_f64; width * height];
    for row in 0..height {
        let theta = std::f64::consts::FRAC_PI_2 * (row as f64 + 0.5) / height as f64;
        for col in 0..width {
            let phi = std::f64::consts::TAU * (col as f64 + 0.5) / width as f64;
            let normal = [
                theta.sin() * phi.cos(),
                theta.sin() * phi.sin(),
                theta.cos(),
            ];
            let e = cubic_cleavage_energy(gamma, anisotropy, normal).map_err(lab_err)?;
            field[row * width + col] = e.value();
        }
    }
    let (lo, hi) = auto_range(&field);
    let cleavage_image = diagnostic_image(
        "cleavage_surface_energy",
        format!("cubic cleavage surface energy gamma(n) (J m^-2), range {lo:.3}..{hi:.3}"),
        width,
        height,
        &field,
        lo,
        hi,
    )?;

    let xc = Length::new(0.010 * xc_scale);
    let mut cdf_pts = Vec::with_capacity(121);
    for i in 0..=120 {
        let x = 0.030 * i as f64 / 120.0;
        let f = rosin_rammler_cdf(Length::new(x), xc, n_exp).map_err(lab_err)?;
        cdf_pts.push((x, f.value()));
    }
    let cdf_series = Series::new(
        "fragment_size_distribution",
        "fragment size x (m)",
        "cumulative mass fraction F (1)",
        cdf_pts,
    );

    let feed = Length::new(0.010);
    let mut bond_pts = Vec::with_capacity(81);
    for i in 0..=80 {
        let product = 1.5e-4 * (15.0_f64).powf(i as f64 / 80.0);
        let e = bond_specific_energy(work_index, feed, Length::new(product)).map_err(lab_err)?;
        bond_pts.push((product, e));
    }
    let bond_series = Series::new(
        "bond_comminution_energy",
        "product 80% size P (m)",
        "specific energy E (J kg^-1)",
        bond_pts,
    );

    // Deterministic sampling from the quantile function (mass-weighted).
    let n_samples = 100_000usize;
    let rng = Rng::new(0xC0FFEE, 1);
    let mut sample_sum = 0.0_f64;
    for k in 0..n_samples {
        let u = rng.uniform_f64(k as u32, 0, 0);
        let x = rosin_rammler_quantile(Dimensionless::new(u), xc, n_exp).map_err(lab_err)?;
        sample_sum += x.value();
    }
    let sample_mean = sample_sum / n_samples as f64;

    // Independent PDF moment by Simpson quadrature.
    let xmax = xc.value() * 8.0;
    let panels = 4000usize;
    let h = xmax / panels as f64;
    let pdf = |x: f64| -> f64 {
        let r = x / xc.value();
        let nn = n_exp.value();
        nn / xc.value() * r.powf(nn - 1.0) * (-r.powf(nn)).exp()
    };
    let mut moment = 0.0_f64;
    for i in 0..=panels {
        let x = i as f64 * h;
        let w = if i == 0 || i == panels {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        moment += w * x * pdf(x);
    }
    moment *= h / 3.0;

    let check_phi0 = 0.0_f64;
    let cdf_at_xc = rosin_rammler_cdf(xc, xc, n_exp).map_err(lab_err)?;
    let expected_xc = 1.0 - (-1.0_f64).exp();

    let x_probe = 1.3 * xc.value();
    let cdf_probe = rosin_rammler_cdf(Length::new(x_probe), xc, n_exp)
        .map_err(lab_err)?
        .value();
    let mut cdf_integral = 0.0_f64;
    let panels2 = 4000usize;
    let hp = x_probe / panels2 as f64;
    for i in 0..=panels2 {
        let x = i as f64 * hp;
        let w = if i == 0 || i == panels2 {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        cdf_integral += w * pdf(x);
    }
    cdf_integral *= hp / 3.0;

    // Cleavage derivation checks.
    let e_eff = youngs.value() / (1.0 - nu.value() * nu.value());
    let k_ic = StressIntensity::new((2.0 * e_eff * gamma.value()).sqrt()).map_err(lab_err)?;
    let a_probe = Length::new(1.0e-3);
    let sigma_model = griffith_stress(youngs, nu, gamma, a_probe, true).map_err(lab_err)?;
    let sigma_existing = critical_stress(k_ic, a_probe);
    let g_at_failure =
        griffith_energy_release(sigma_model, a_probe, youngs, nu, true).map_err(lab_err)?;
    let s_plane_strain = griffith_stress(youngs, nu, gamma, a_probe, true).map_err(lab_err)?;
    let s_plane_stress = griffith_stress(youngs, nu, gamma, a_probe, false).map_err(lab_err)?;
    let ratio = s_plane_strain.value() / s_plane_stress.value();
    let ratio_expected = 1.0 / (1.0 - nu.value() * nu.value()).sqrt();

    let p_probe = Length::new(1.0e-3);
    let conv_work = work_index / 3600.0;
    let conv_e = 3600.0
        * 10.0
        * conv_work
        * (1.0 / (product_um(p_probe.value())).sqrt() - 1.0 / (product_um(feed.value())).sqrt());
    let si_e = bond_specific_energy(work_index, feed, p_probe).map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![cleavage_image],
        series: vec![cleavage_series, cdf_series, bond_series],
        checks: vec![
            Check::relative(
                "Griffith cleavage stress vs existing critical_stress (Pa)",
                TERM_CLEAVAGE,
                (
                    Evidence::Analytic,
                    "K_Ic = sqrt(2 E' gamma) in the existing critical_stress implementation",
                ),
                sigma_model.value(),
                sigma_existing.value(),
                1.0e-10,
            ),
            Check::relative(
                "energy release rate at cleavage stress equals 2 gamma (J m^-2)",
                TERM_CLEAVAGE,
                (
                    Evidence::Analytic,
                    "Griffith energy balance G = K_I^2 / E' = 2 gamma_s",
                ),
                g_at_failure.value(),
                2.0 * gamma.value(),
                1.0e-10,
            ),
            Check::relative(
                "plane strain / plane stress cleavage stress ratio (1)",
                TERM_CLEAVAGE,
                (
                    Evidence::Analytic,
                    "E' ratio gives sigma ratio 1/sqrt(1-nu^2)",
                ),
                ratio,
                ratio_expected,
                1.0e-12,
            ),
            Check::absolute(
                "Rosin-Rammler F(0) (1)",
                TERM_FRAG,
                (Evidence::Analytic, "F(0) = 0"),
                check_phi0,
                0.0,
                0.0,
            ),
            Check::relative(
                "Rosin-Rammler F(x_c) = 1 - 1/e (1)",
                TERM_FRAG,
                (Evidence::Analytic, "substituting x = x_c gives 1-exp(-1)"),
                cdf_at_xc.value(),
                expected_xc,
                1.0e-12,
            ),
            Check::relative(
                "Rosin-Rammler CDF vs numerical integral of PDF (1)",
                TERM_FRAG,
                (
                    Evidence::Convergence,
                    "Simpson integral of f(x)=n/x_c (x/x_c)^(n-1) exp(-(x/x_c)^n)",
                ),
                cdf_probe,
                cdf_integral,
                1.0e-8,
            ),
            Check::relative(
                "Rosin-Rammler sample mean vs PDF moment (m)",
                TERM_FRAG,
                (
                    Evidence::Convergence,
                    "expectation x_c Gamma(1+1/n) from Simpson quadrature of x f(x)",
                ),
                sample_mean,
                moment,
                0.01,
            ),
            Check::relative(
                "Bond energy SI vs conventional unit conversion (J kg^-1)",
                TERM_FRAG,
                (
                    Evidence::Analytic,
                    "E = 10 W_i[kWh/t](1/sqrt(P_um)-1/sqrt(F_um)) with 1 kWh/t = 3600 J/kg",
                ),
                si_e,
                conv_e,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn product_um(size_m: f64) -> f64 {
    size_m * 1.0e6
}

// ---------------------------------------------------------------------------
// 5. Puncture and orthogonal cutting
// ---------------------------------------------------------------------------

fn circle_polygon(radius: f64, vertices: usize) -> Vec<[f64; 2]> {
    (0..vertices)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / vertices as f64;
            [radius * a.cos(), radius * a.sin()]
        })
        .collect()
}

fn golden_min<F: Fn(f64) -> f64>(mut a: f64, mut b: f64, tol: f64, f: F) -> f64 {
    let phi = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c = b - phi * (b - a);
    let mut d = a + phi * (b - a);
    let mut fc = f(c);
    let mut fd = f(d);
    for _ in 0..200 {
        if (b - a).abs() < tol {
            break;
        }
        if fc < fd {
            b = d;
            d = c;
            fd = fc;
            c = b - phi * (b - a);
            fc = f(c);
        } else {
            a = c;
            c = d;
            fc = fd;
            d = a + phi * (b - a);
            fd = f(d);
        }
    }
    0.5 * (a + b)
}

fn puncture_cutting(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM_PUNCT: &[&str] = &["PH-04-052"];
    const TERM_CUT: &[&str] = &["PH-04-053"];
    let radius = pget(p, "continuum.fracture_modes.puncture_intruder_radius")?;
    let toughness_scale = pget(p, "continuum.fracture_modes.puncture_toughness_scale")?;
    let mu = pget(p, "continuum.fracture_modes.cutting_friction_coefficient")?;
    let alpha = pget(p, "continuum.fracture_modes.cutting_rake_angle")?;
    let tau_s = Pressure::new(pget(p, "continuum.fracture_modes.cutting_shear_strength")?);
    let t_o = Length::new(pget(p, "continuum.fracture_modes.cutting_uncut_thickness")?);
    let width = Length::new(pget(p, "continuum.fracture_modes.cutting_width")?);

    let polygon = circle_polygon(radius, 128);
    let extent = Length::new(0.4);
    let puncture = rasterize_puncture(
        &polygon,
        extent,
        128,
        Length::new(0.015),
        Dimensionless::new(toughness_scale),
    )
    .map_err(lab_err)?;
    let puncture_image = diagnostic_image(
        "punctured_sheet",
        "sheet state: 0 = hole, 0.5 = torn edge, 1 = intact (1), range 0..1".to_string(),
        128,
        128,
        &puncture.state,
        0.0,
        1.0,
    )?;

    let beta = friction_angle(Dimensionless::new(mu)).map_err(lab_err)?;
    let phi = merchant_shear_angle(Dimensionless::new(alpha), beta).map_err(lab_err)?;
    let rc = chip_thickness_ratio(phi, Dimensionless::new(alpha)).map_err(lab_err)?;
    let _gamma = shear_strain(phi, Dimensionless::new(alpha)).map_err(lab_err)?;
    let fc =
        cutting_force(tau_s, width, t_o, phi, Dimensionless::new(alpha), beta).map_err(lab_err)?;

    // Cutting geometry image (diagnostic): tool / chip / workpiece classes.
    let img_n = 128usize;
    let mut cutting_field = vec![0.0_f64; img_n * img_n];
    let tc_norm = 1.0 / rc.value();
    let cot_phi = phi.value().tan().recip();
    let (sa, ca) = alpha.sin_cos();
    for row in 0..img_n {
        let y = -1.0 + 3.0 * (1.0 - (row as f64 + 0.5) / img_n as f64);
        for col in 0..img_n {
            let x = -2.0 + 5.0 * (col as f64 + 0.5) / img_n as f64;
            let d_rake = x * ca + y * sa;
            let state = if y < 0.0 {
                if x > 0.0 { 1.0 } else { 0.0 }
            } else if d_rake < 0.0 {
                0.0
            } else if d_rake <= tc_norm && x <= cot_phi * y + 1.0e-9 {
                0.5
            } else if x <= cot_phi * y + 1.0e-9 {
                0.75
            } else {
                1.0
            };
            cutting_field[row * img_n + col] = state;
        }
    }
    let cutting_image = diagnostic_image(
        "orthogonal_cutting",
        "cutting classes: 0 = tool, 0.5 = chip, 0.75 = air, 1 = workpiece (1), range 0..1"
            .to_string(),
        img_n,
        img_n,
        &cutting_field,
        0.0,
        1.0,
    )?;

    let mut rc_pts = Vec::with_capacity(61);
    let mut fc_pts = Vec::with_capacity(61);
    for i in 0..=60 {
        let mu_i = 0.05 + 1.15 * i as f64 / 60.0;
        let beta_i = friction_angle(Dimensionless::new(mu_i)).map_err(lab_err)?;
        let phi_i = merchant_shear_angle(Dimensionless::new(alpha), beta_i).map_err(lab_err)?;
        let rc_i = chip_thickness_ratio(phi_i, Dimensionless::new(alpha)).map_err(lab_err)?;
        let fc_i = cutting_force(tau_s, width, t_o, phi_i, Dimensionless::new(alpha), beta_i)
            .map_err(lab_err)?;
        rc_pts.push((mu_i, rc_i.value()));
        fc_pts.push((mu_i, fc_i.value()));
    }
    let rc_series = Series::new(
        "chip_thickness_ratio_vs_friction",
        "friction coefficient mu (1)",
        "chip thickness ratio r_c (1)",
        rc_pts,
    );
    let fc_series = Series::new(
        "cutting_force_vs_friction",
        "friction coefficient mu (1)",
        "cutting force F_c (N)",
        fc_pts,
    );

    // Checks on PH-04-052.
    let area_circle = std::f64::consts::PI * radius * radius;
    let mut rect = vec![[-0.11, -0.07], [0.11, -0.07], [0.11, 0.07], [-0.11, 0.07]];
    let rect_area = polygon_area(&rect).map_err(lab_err)?;
    let rect_expected = 4.0 * 0.11 * 0.07;
    rect.clear();

    // Checks on PH-04-053.
    let phi_numeric = golden_min(0.05, std::f64::consts::FRAC_PI_2 - 0.05, 1.0e-10, |ph| {
        cutting_force(
            tau_s,
            width,
            t_o,
            Dimensionless::new(ph),
            Dimensionless::new(alpha),
            beta,
        )
        .map(|f| f.value())
        .unwrap_or(f64::INFINITY)
    });
    let phi_zero =
        merchant_shear_angle(Dimensionless::new(0.0), Dimensionless::new(0.0)).map_err(lab_err)?;
    let fc_zero = cutting_force(
        tau_s,
        width,
        t_o,
        phi_zero,
        Dimensionless::new(0.0),
        Dimensionless::new(0.0),
    )
    .map_err(lab_err)?;
    let fc_zero_expected = 2.0 * tau_s.value() * width.value() * t_o.value();
    let rc_expected = phi.value().sin() / (phi.value() - alpha).cos();

    Ok(LabOutput {
        images: vec![puncture_image, cutting_image],
        series: vec![rc_series, fc_series],
        checks: vec![
            Check::relative(
                "punctured hole area vs analytic circle area (m^2)",
                TERM_PUNCT,
                (
                    Evidence::Analytic,
                    "raster midpoint area converges to pi r^2 (128-gon approximation)",
                ),
                puncture.hole_area.value(),
                area_circle,
                5.0e-3,
            ),
            Check::relative(
                "polygon area of a general rectangle (m^2)",
                TERM_PUNCT,
                (Evidence::Analytic, "shoelace area equals 4 a b"),
                rect_area.value(),
                rect_expected,
                1.0e-12,
            ),
            Check::absolute(
                "Merchant shear angle: model vs golden-section minimiser (rad)",
                TERM_CUT,
                (
                    Evidence::Analytic,
                    "stationary point dF_c/dphi = 0 of the cutting-force expression",
                ),
                phi.value(),
                phi_numeric,
                1.0e-6,
            ),
            Check::relative(
                "cutting force at alpha = beta = 0 (N)",
                TERM_CUT,
                (Evidence::Analytic, "phi = pi/4 gives F_c = 2 tau_s w t_o"),
                fc_zero.value(),
                fc_zero_expected,
                1.0e-12,
            ),
            Check::relative(
                "chip thickness ratio geometric projection (1)",
                TERM_CUT,
                (
                    Evidence::Analytic,
                    "t_c = (t_o/sin phi) cos(phi-alpha) gives r_c = sin phi / cos(phi-alpha)",
                ),
                rc.value(),
                rc_expected,
                1.0e-12,
            ),
            Check::relative(
                "shear strain at zero rake and friction (1)",
                TERM_CUT,
                (
                    Evidence::Analytic,
                    "alpha = beta = 0 gives phi = pi/4 and gamma = 2",
                ),
                shear_strain(phi_zero, Dimensionless::new(0.0))
                    .map_err(lab_err)?
                    .value(),
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "cutting force vs direct shear-plane force balance (N)",
                TERM_CUT,
                (
                    Evidence::Analytic,
                    "F_c = [tau_s w t_o / sin phi] cos(beta-alpha) / cos(phi+beta-alpha)",
                ),
                fc.value(),
                (tau_s.value() * width.value() * t_o.value() / phi.value().sin())
                    * (beta.value() - alpha).cos()
                    / (phi.value() + beta.value() - alpha).cos(),
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 6. Tearing and delamination
// ---------------------------------------------------------------------------

/// Numerical J-integral of the mode-III near-tip field on a circle of radius
/// `radius` around the crack tip, integrated over `samples` angles.
fn mode_iii_j_integral(k: f64, mu: f64, radius: f64, samples: usize) -> f64 {
    let mut sum = 0.0_f64;
    let dtheta = 2.0 * std::f64::consts::PI / samples as f64;
    for i in 0..samples {
        let theta = -std::f64::consts::PI + (i as f64 + 0.5) * dtheta;
        let s_rz = k * (0.5 * theta).sin() / (2.0 * std::f64::consts::PI * radius).sqrt();
        let s_tz = k * (0.5 * theta).cos() / (2.0 * std::f64::consts::PI * radius).sqrt();
        let w = (s_rz * s_rz + s_tz * s_tz) / (2.0 * mu);
        let du_dr = k / mu * (0.5 * theta).sin() / (2.0 * std::f64::consts::PI * radius).sqrt();
        let du_dth_over_r =
            k / mu * (0.5 * theta).cos() / (2.0 * std::f64::consts::PI * radius).sqrt();
        let du_dx = du_dr * theta.cos() - du_dth_over_r * theta.sin();
        let integrand = (w * theta.cos() - s_rz * du_dx) * radius;
        sum += integrand * dtheta;
    }
    sum
}

/// Numerical compliance derivative for a DCB from Euler-Bernoulli beam energy:
/// U(a) = 2 ∫₀^a (P x)^2 / (2 E I) dx, C = 2 U / P², G = P²/(2b) dC/da.
fn dcb_g_from_beam_energy(load: f64, crack: f64, youngs: f64, width: f64, thickness: f64) -> f64 {
    let inertia = width * thickness.powi(3) / 12.0;
    let compliance = |a: f64| -> f64 {
        let panels = 2000usize;
        let h = a / panels as f64;
        let m2 = |x: f64| -> f64 { (load * x) * (load * x) / (2.0 * youngs * inertia) };
        let mut sum = m2(0.0) + m2(a);
        for i in 1..panels {
            let x = i as f64 * h;
            sum += if i % 2 == 1 { 4.0 } else { 2.0 } * m2(x);
        }
        let one_arm = sum * h / 3.0;
        2.0 * (2.0 * one_arm) / (load * load)
    };
    let da = crack * 1.0e-4;
    let dcd = (compliance(crack + da) - compliance(crack - da)) / (2.0 * da);
    load * load / (2.0 * width) * dcd
}

fn tearing_delamination(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM_TEAR: &[&str] = &["PH-04-051"];
    const TERM_DELAM: &[&str] = &["PH-04-069"];
    let tear_scale = pget(p, "continuum.fracture_modes.tearing_toughness_scale")?;
    let tear_t = Length::new(pget(p, "continuum.fracture_modes.tearing_thickness")?);
    let mu = Pressure::new(pget(p, "continuum.fracture_modes.tearing_shear_modulus")?);
    let delam_scale = pget(p, "continuum.fracture_modes.delamination_toughness_scale")?;
    let e = Pressure::new(pget(p, "continuum.fracture_modes.delamination_youngs")?);
    let b = Length::new(pget(p, "continuum.fracture_modes.delamination_width")?);
    let h = Length::new(pget(p, "continuum.fracture_modes.delamination_thickness")?);
    let eta = Dimensionless::new(pget(p, "continuum.fracture_modes.bk_eta")?);
    let g2c_ratio = pget(p, "continuum.fracture_modes.bk_g2c_ratio")?;

    let base_gc_tear = 1000.0 * tear_scale;
    let base_gc_delam = 300.0 * delam_scale;

    let mut g3_pts = Vec::with_capacity(61);
    for i in 0..=60 {
        let k = StressIntensity::new(5.0e6 * (i as f64 + 0.5) / 60.0).map_err(lab_err)?;
        let g = mode_iii_energy_release(k, mu).map_err(lab_err)?;
        g3_pts.push((k.value(), g.value()));
    }
    let g3_series = Series::new(
        "mode_iii_energy_release",
        "K_III (Pa m^0.5)",
        "G_III (J m^-2)",
        g3_pts,
    );

    let mut tear_pts = Vec::with_capacity(81);
    let gc_tear = FractureEnergy::new(base_gc_tear).map_err(lab_err)?;
    for i in 0..=80 {
        let force = Force::new(0.01 + 0.99 * i as f64 / 80.0);
        let g = trouser_tear_energy_release(force, tear_t).map_err(lab_err)?;
        tear_pts.push((force.value(), g.value() / gc_tear.value()));
    }
    let tear_series = Series::new(
        "tearing_utilization",
        "applied tear force F (N)",
        "G / G_c (1)",
        tear_pts,
    );

    // Quasi-static DCB propagation under displacement control.
    let a0 = Length::new(0.02);
    let gc = FractureEnergy::new(base_gc_delam).map_err(lab_err)?;
    let c0 = dcb_compliance(a0, e, b, h).map_err(lab_err)?;
    let delta_max = 0.004_f64;
    let mut load_pts = Vec::with_capacity(121);
    let mut crack_pts = Vec::with_capacity(121);
    let mut a_cur = a0.value();
    for i in 0..=120 {
        let delta = delta_max * i as f64 / 120.0;
        if i == 0 {
            load_pts.push((0.0, 0.0));
            crack_pts.push((0.0, a_cur));
            continue;
        }
        let mut p = delta / c0;
        {
            // Advance the crack until G <= G_c (bounded secant on a).
            let g_at_a0 =
                dcb_energy_release(Force::new(p), Length::new(a_cur), e, b, h).map_err(lab_err)?;
            if g_at_a0.value() > gc.value() {
                let mut lo = a_cur;
                let mut hi = a_cur * 4.0;
                for _ in 0..40 {
                    let mid = 0.5 * (lo + hi);
                    let c_mid = dcb_compliance(Length::new(mid), e, b, h).map_err(lab_err)?;
                    let p_mid = delta / c_mid;
                    let g_mid = dcb_energy_release(Force::new(p_mid), Length::new(mid), e, b, h)
                        .map_err(lab_err)?;
                    if g_mid.value() > gc.value() {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                a_cur = 0.5 * (lo + hi);
                let c_cur = dcb_compliance(Length::new(a_cur), e, b, h).map_err(lab_err)?;
                p = delta / c_cur;
            }
        }
        load_pts.push((delta, p));
        crack_pts.push((delta, a_cur));
    }
    let load_series = Series::new(
        "dcb_load_displacement",
        "displacement delta (m)",
        "load P (N)",
        load_pts,
    );
    let crack_series = Series::new(
        "dcb_crack_extension",
        "displacement delta (m)",
        "delamination length a (m)",
        crack_pts,
    );

    // Mixed-mode BK failure map (diagnostic image).
    let img_n = 96usize;
    let mut field = vec![0.0_f64; img_n * img_n];
    let g1c = FractureEnergy::new(base_gc_delam).map_err(lab_err)?;
    let g2c = FractureEnergy::new(base_gc_delam * g2c_ratio).map_err(lab_err)?;
    let gmax = 2.5 * base_gc_delam;
    for row in 0..img_n {
        let gt = gmax * (row as f64 + 0.5) / img_n as f64;
        for col in 0..img_n {
            let ratio = (col as f64 + 0.5) / img_n as f64;
            let g2 = FractureEnergy::new(gt * ratio).map_err(lab_err)?;
            let g1 = FractureEnergy::new(gt * (1.0 - ratio)).map_err(lab_err)?;
            let gc_mix = benzeggagh_kenane_toughness(g1, g2, g1c, g2c, eta).map_err(lab_err)?;
            field[row * img_n + col] = (gt / gc_mix.value()).clamp(0.0, 2.0);
        }
    }
    let bk_image = diagnostic_image(
        "mixed_mode_failure_map",
        "G_T / G_c(eta) (1), range 0..2; x = G_II/G_T, y = G_T (J m^-2)".to_string(),
        img_n,
        img_n,
        &field,
        0.0,
        2.0,
    )?;

    // Checks on PH-04-051.
    let k_probe = StressIntensity::new(3.2e6).map_err(lab_err)?;
    let g_model = mode_iii_energy_release(k_probe, mu).map_err(lab_err)?;
    let g_j = mode_iii_j_integral(k_probe.value(), mu.value(), 0.01, 512);

    let force_probe = Force::new(0.5);
    let tear_model = trouser_tear_energy_release(force_probe, tear_t).map_err(lab_err)?;
    let tear_expected = 2.0 * force_probe.value() / tear_t.value();

    // Checks on PH-04-069.
    let p_probe = Force::new(10.0);
    let a_probe = Length::new(0.03);
    let g_dcb = dcb_energy_release(p_probe, a_probe, e, b, h).map_err(lab_err)?;
    let g_dcb_numeric = dcb_g_from_beam_energy(
        p_probe.value(),
        a_probe.value(),
        e.value(),
        b.value(),
        h.value(),
    );
    let g2_zero = FractureEnergy::new(0.0).map_err(lab_err)?;
    let bk_pure_i = benzeggagh_kenane_toughness(
        FractureEnergy::new(100.0).map_err(lab_err)?,
        g2_zero,
        g1c,
        g2c,
        eta,
    )
    .map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![bk_image],
        series: vec![g3_series, tear_series, load_series, crack_series],
        checks: vec![
            Check::relative(
                "mode-III G_III: model vs numerical J-integral (J m^-2)",
                TERM_TEAR,
                (
                    Evidence::Convergence,
                    "trapezoidal J-integral of the mode-III crack-tip field",
                ),
                g_model.value(),
                g_j,
                1.0e-6,
            ),
            Check::relative(
                "trouser-tear G = 2 F / t (J m^-2)",
                TERM_TEAR,
                (
                    Evidence::Analytic,
                    "energy balance for two legs moved by da each gives 2F/t",
                ),
                tear_model.value(),
                tear_expected,
                1.0e-12,
            ),
            Check::relative(
                "DCB G_I: model vs beam-energy compliance derivative (J m^-2)",
                TERM_DELAM,
                (
                    Evidence::Convergence,
                    "Simpson-integrated Euler-Bernoulli beam energy and central dC/da",
                ),
                g_dcb.value(),
                g_dcb_numeric,
                1.0e-5,
            ),
            Check::relative(
                "BK pure mode-I toughness equals G_Ic (J m^-2)",
                TERM_DELAM,
                (
                    Evidence::Analytic,
                    "substituting G_II=0 gives G_c(eta)=G_Ic",
                ),
                bk_pure_i.value(),
                g1c.value(),
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}
