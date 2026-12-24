//! Phenomenon labs of T-0382 (ADR-0008): musculoskeletal mechanics.
//!
//! Terms: PH-15-001, PH-15-002, PH-15-003, PH-15-004, PH-15-005, PH-15-006,
//! PH-15-007, PH-15-008, PH-15-009, PH-15-029, PH-15-030, PH-15-031, PH-15-032

use core::f64::consts::PI;

use echo_core::units::{Force, Length, Pressure, Time, Velocity};
use echo_lab::{Check, Evidence, Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::musculoskeletal as ms;

const DAY: f64 = 86_400.0;
const G: f64 = 9.806_65;

/// All labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        bone_lab(),
        muscle_contraction_lab(),
        muscle_adaptation_lab(),
        tendon_joint_lab(),
        gait_running_lab(),
        posture_reflex_lab(),
    ]
}

fn bone_lab() -> Lab {
    Lab {
        id: "body.bone_mechanics",
        title: "骨の曲げ・リモデリング・骨折治癒",
        terms: &["PH-15-001", "PH-15-002", "PH-15-032"],
        params: &[
            "body.bone.modulus.scale",
            "body.bone.yield_strain.scale",
            "body.remodel.threshold.scale",
            "body.bone.healing.rate.scale",
        ],
        run: bone_run,
    }
}

fn bone_run(p: &ParamSet) -> Result<LabOutput, LabError> {
    let e_scale = p.si_value("body.bone.modulus.scale")?;
    let ey_scale = p.si_value("body.bone.yield_strain.scale")?;
    let thr_scale = p.si_value("body.remodel.threshold.scale")?;
    let heal_scale = p.si_value("body.bone.healing.rate.scale")?;

    // --- PH-15-001: hollow-section bending and yielding ---
    let ro = Length::new(0.012);
    let ri = Length::new(0.008);
    let i_analytic = ms::second_moment_annulus(ro, ri).map_err(lab_err)?;
    let i_numeric = ms::second_moment_annulus_numeric(ro, ri, 160, 360);
    let modulus = Pressure::new(17.0e9 * e_scale);
    let yield_strain = 0.007 * ey_scale;
    let moment = 100.0_f64;
    let stress_outer = ms::bending_stress(moment, ro, i_analytic).map_err(lab_err)?;
    let strain_outer = ms::elastic_strain(stress_outer, modulus).map_err(lab_err)?;
    let yield_ratio_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let y = -ro.value() + 2.0 * ro.value() * i as f64 / 40.0;
            let sigma = moment * y / i_analytic;
            (y * 1.0e3, (sigma / modulus.value()).abs() / yield_strain)
        })
        .collect();

    // Energy density integrated across the section by quadrature vs the
    // closed-form M^2 / (2 E I).
    let energy_numeric = {
        let dr = (ro.value() - ri.value()) / 80.0;
        let dtheta = 2.0 * PI / 180.0;
        let mut sum = 0.0;
        for ir in 0..80 {
            let r = ri.value() + (ir as f64 + 0.5) * dr;
            for it in 0..180 {
                let theta = (it as f64 + 0.5) * dtheta;
                let y = r * theta.sin();
                let sigma = moment * y / i_analytic;
                sum += sigma * sigma / (2.0 * modulus.value()) * r * dr * dtheta;
            }
        }
        sum
    };
    let energy_closed = moment * moment / (2.0 * modulus.value() * i_analytic);

    // --- PH-15-002: mechanostat remodelling ---
    let eps_min = 0.0005 * thr_scale;
    let eps_max = 0.0015 * thr_scale;
    let rate_day = 5.0e4_f64; // (kg m^-3) per strain per day
    let rate = rate_day / DAY;
    let loading_strain = 0.003_f64;
    let density0 = 1000.0_f64;
    let model_days = 90.0_f64;
    let dt = Time::new(0.5 * DAY);
    let steps = (model_days / 0.5) as usize;
    let density_analytic = ms::remodel_analytic(
        density0,
        loading_strain,
        eps_min,
        eps_max,
        rate,
        Time::new(model_days * DAY),
    )
    .map_err(lab_err)?;
    let density_num = ms::remodel_rk4(density0, loading_strain, eps_min, eps_max, rate, dt, steps)
        .map_err(lab_err)?;
    let deadband_strain = 0.5 * (eps_min + eps_max);
    let density_deadband =
        ms::remodel_rk4(density0, deadband_strain, eps_min, eps_max, rate, dt, 20)
            .map_err(lab_err)?;

    let mut density_curve = Vec::with_capacity(91);
    let mut rho = density0;
    for day in 0..=90 {
        density_curve.push((day as f64, rho));
        rho = ms::remodel_rk4(
            rho,
            loading_strain,
            eps_min,
            eps_max,
            rate,
            Time::new(0.5 * DAY),
            2,
        )
        .map_err(lab_err)?;
    }

    // --- PH-15-032: healing stiffness and cantilever deflection ---
    let r_heal = Length::new(0.008);
    let r_inner_heal = Length::new(0.005);
    let i_heal = ms::second_moment_annulus(r_heal, r_inner_heal).map_err(lab_err)?;
    let ei_intact = 17.0e9 * e_scale * i_heal;
    let tau = Time::new(42.0 * DAY / heal_scale);
    let ei_now =
        ms::healed_flexural_rigidity(ei_intact, Time::new(28.0 * DAY), tau).map_err(lab_err)?;
    let load = Force::new(100.0);
    let span = Length::new(0.2);
    let defl_analytic = ms::cantilever_deflection(load, span, ei_now).map_err(lab_err)?;
    let defl_numeric =
        ms::cantilever_deflection_numeric(load, span, ei_now, 400).map_err(lab_err)?;
    let mut stiffness_curve = Vec::with_capacity(61);
    for week in 0..=60 {
        let ei = ms::healed_flexural_rigidity(ei_intact, Time::new(week as f64 * 7.0 * DAY), tau)
            .map_err(lab_err)?;
        stiffness_curve.push((week as f64 * 7.0, ei));
    }

    let stress_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let y = -ro.value() + 2.0 * ro.value() * i as f64 / 40.0;
            let s = moment * y / i_analytic / 1.0e6;
            (y * 1.0e3, s)
        })
        .collect();

    let mut warnings = Vec::new();
    if strain_outer >= yield_strain {
        warnings.push(format!(
            "outer fibre strain {strain_outer:.4} reaches the yield strain {yield_strain:.4}"
        ));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "bending_stress",
                "y from neutral axis (mm)",
                "stress (MPa)",
                stress_curve,
            ),
            Series::new(
                "bending_yield_ratio",
                "y from neutral axis (mm)",
                "|strain| / yield strain (1)",
                yield_ratio_curve,
            ),
            Series::new(
                "bone_density",
                "time (day)",
                "density (kg m^-3)",
                density_curve,
            ),
            Series::new(
                "healing_stiffness",
                "time (day)",
                "flexural rigidity EI (N m^2)",
                stiffness_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "hollow-section second moment vs quadrature (m^4)",
                &["PH-15-001"],
                (
                    Evidence::Analytic,
                    "π (r_o^4 - r_i^4) / 4 against ∫∫ y² r dr dθ on a midpoint grid",
                ),
                i_analytic,
                i_numeric,
                1.0e-4,
            ),
            Check::relative(
                "elastic strain energy from section quadrature vs M²/(2EI) (J m^-1)",
                &["PH-15-001"],
                (
                    Evidence::Analytic,
                    "∫ σ(y)²/(2E) dA equals M²/(2EI) by virtual work",
                ),
                energy_numeric,
                energy_closed,
                1.0e-4,
            ),
            Check::absolute(
                "dead-band constant strain changes density (kg m^-3)",
                &["PH-15-002"],
                (
                    Evidence::Analytic,
                    "mechanostat dead band: dρ/dt = 0 for ε_min < ε < ε_max",
                ),
                density_deadband - density0,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "remodelling density at 90 days: RK4 vs analytic (kg m^-3)",
                &["PH-15-002"],
                (
                    Evidence::Analytic,
                    "constant strain gives linear dρ/dt = B (ε - ε_max)",
                ),
                density_num,
                density_analytic,
                1.0e-9,
            ),
            Check::relative(
                "cantilever tip deflection: virtual-work Simpson vs P L³/(3EI) (m)",
                &["PH-15-032"],
                (Evidence::Analytic, "δ = ∫ P(L-x)²/(EI) dx = P L³/(3EI)"),
                defl_numeric,
                defl_analytic.value(),
                1.0e-9,
            ),
            Check::relative(
                "healed flexural rigidity at 28 days is s(t) EI_intact (N m^2)",
                &["PH-15-032"],
                (
                    Evidence::Analytic,
                    "s(t) = 1 - exp(-t/τ); remaining fraction decays as exp(-t/τ)",
                ),
                ei_now,
                ei_intact * (1.0 - (-28.0_f64 / 42.0).exp()),
                1.0e-12,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

fn muscle_contraction_lab() -> Lab {
    Lab {
        id: "body.muscle_contraction",
        title: "筋収縮の力–速度・受動弾性・疲労",
        terms: &["PH-15-003", "PH-15-004", "PH-15-030"],
        params: &[
            "body.muscle.specific_tension.scale",
            "body.muscle.vmax.scale",
            "body.muscle.passive_stiffness.scale",
            "body.muscle.fatigue.rate.scale",
        ],
        run: muscle_contraction_run,
    }
}

fn muscle_contraction_run(p: &ParamSet) -> Result<LabOutput, LabError> {
    let tension_scale = p.si_value("body.muscle.specific_tension.scale")?;
    let vmax_scale = p.si_value("body.muscle.vmax.scale")?;
    let passive_scale = p.si_value("body.muscle.passive_stiffness.scale")?;
    let fatigue_scale = p.si_value("body.muscle.fatigue.rate.scale")?;

    let f0 = Force::new(300.0 * tension_scale);
    let vmax = Velocity::new(0.30 * vmax_scale);
    let a_ratio = 0.25_f64;

    let force_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let frac = i as f64 / 50.0;
            let v = Velocity::new(frac * vmax.value());
            let f = ms::hill_force(f0, v, vmax, a_ratio)
                .map(|x| x.value() / f0.value())
                .unwrap_or(f64::NAN);
            (frac, f)
        })
        .collect();
    let f_iso = ms::hill_force(f0, Velocity::new(0.0), vmax, a_ratio).map_err(lab_err)?;
    let f_half =
        ms::hill_force(f0, Velocity::new(0.5 * vmax.value()), vmax, a_ratio).map_err(lab_err)?;
    let f_zero = ms::hill_force(f0, vmax, vmax, a_ratio).map_err(lab_err)?;

    // Activation ODE: RK4 vs analytic step response.
    let tau_act = Time::new(0.010);
    let activation_num =
        ms::activation_rk4(0.0, 1.0, tau_act, Time::new(0.040), Time::new(0.0001), 1000)
            .map_err(lab_err)?;
    let activation_exact = ms::activation_step(Time::new(0.1), tau_act, 1.0).map_err(lab_err)?;

    // Passive elasticity: zero at λ=1 and the ODE dσ/dλ = B(σ + A).
    let a_passive = Pressure::new(10.0e3);
    let b_passive = 10.0 * passive_scale;
    let zero_stretch = ms::passive_stress(a_passive, b_passive, 1.0).map_err(lab_err)?;
    let lambda = 1.2_f64;
    let sigma_p = ms::passive_stress(a_passive, b_passive, lambda).map_err(lab_err)?;
    let h = 1.0e-6;
    let sp_plus = ms::passive_stress(a_passive, b_passive, lambda + h).map_err(lab_err)?;
    let sp_minus = ms::passive_stress(a_passive, b_passive, lambda - h).map_err(lab_err)?;
    let dsigma_numeric = (sp_plus.value() - sp_minus.value()) / (2.0 * h);
    let dsigma_ode = b_passive * (sigma_p.value() + a_passive.value());

    // Fatigue: linear factor and effective force at half speed.
    let k_fat = 0.002 / fatigue_scale;
    let f_fat_200 = ms::fatigue_factor(Time::new(200.0), k_fat).map_err(lab_err)?;
    let f_eff = ms::fatigued_force(f_half, 0.6).map_err(lab_err)?;
    let fatigue_curve: Vec<(f64, f64)> = (0..=50)
        .map(|i| {
            let t = i as f64 * 10.0;
            let factor = ms::fatigue_factor(Time::new(t), k_fat).unwrap_or(0.0);
            let eff = f_half.value() * factor;
            (t, eff / f0.value())
        })
        .collect();

    let passive_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let l = 1.0 + 0.5 * i as f64 / 40.0;
            let s = ms::passive_stress(a_passive, b_passive, l)
                .map(|x| x.value() / 1.0e3)
                .unwrap_or(f64::NAN);
            (l, s)
        })
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "hill_force_velocity",
                "shortening speed / v_max",
                "force / F_0",
                force_curve,
            ),
            Series::new(
                "passive_stress",
                "stretch ratio λ",
                "passive stress (kPa)",
                passive_curve,
            ),
            Series::new(
                "fatigued_force",
                "time (s)",
                "force at 0.5 v_max / F_0",
                fatigue_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Hill isometric force F(0) / F_0",
                &["PH-15-003"],
                (Evidence::Analytic, "Hill relation at v = 0 gives F = F_0"),
                f_iso.value(),
                f0.value(),
                1.0e-9,
            ),
            Check::relative(
                "Hill force at v = 0.5 v_max is F_0/6",
                &["PH-15-003"],
                (
                    Evidence::Analytic,
                    "(F+A)(v+B) = (F_0+A)B with A=F_0/4, B=v_max/4 gives F = F_0/6",
                ),
                f_half.value(),
                f0.value() / 6.0,
                1.0e-9,
            ),
            Check::absolute(
                "Hill force at v = v_max is zero (N)",
                &["PH-15-003"],
                (Evidence::Analytic, "F = 0 at v_max by definition of B"),
                f_zero.value(),
                0.0,
                1.0e-9 * f0.value(),
            ),
            Check::relative(
                "activation after 0.1 s: RK4 vs 1 - exp(-t/τ) (1)",
                &["PH-15-003"],
                (Evidence::Analytic, "da/dt = (1-a)/τ_act with a(0)=0"),
                activation_num,
                activation_exact,
                1.0e-6,
            ),
            Check::absolute(
                "passive stress at λ = 1 is zero (Pa)",
                &["PH-15-004"],
                (Evidence::Analytic, "σ_p = 0 for λ <= 1"),
                zero_stretch.value(),
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "passive stress slope at λ = 1.2 vs B (σ + A) (Pa)",
                &["PH-15-004"],
                (
                    Evidence::Analytic,
                    "dσ/dλ = B (σ + A) from σ = A(exp(B(λ-1))-1), checked by central difference",
                ),
                dsigma_numeric,
                dsigma_ode,
                1.0e-6,
            ),
            Check::relative(
                "fatigued force at 0.5 v_max with f_fat = 0.6 is 0.1 F_0",
                &["PH-15-030"],
                (Evidence::Analytic, "F_eff = f_fat F_Hill = 0.6 × F_0/6"),
                f_eff.value(),
                f0.value() / 10.0,
                1.0e-9,
            ),
            Check::relative(
                "fatigue factor after 200 s with k_f = 0.002 s^-1 is 0.6",
                &["PH-15-030"],
                (Evidence::Analytic, "f(t) = 1 - k t in T0"),
                f_fat_200,
                0.6,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn muscle_adaptation_lab() -> Lab {
    Lab {
        id: "body.muscle_adaptation",
        title: "筋肥大と萎縮の断面積の時間変化",
        terms: &["PH-15-031"],
        params: &[
            "body.muscle.growth.rate.scale",
            "body.muscle.atrophy.rate.scale",
        ],
        run: muscle_adaptation_run,
    }
}

fn muscle_adaptation_run(p: &ParamSet) -> Result<LabOutput, LabError> {
    let growth_scale = p.si_value("body.muscle.growth.rate.scale")?;
    let atrophy_scale = p.si_value("body.muscle.atrophy.rate.scale")?;
    let k_deg = 0.02 / DAY * atrophy_scale;
    let a0 = 0.0025_f64; // m^2, PCSA 25 cm^2 scene value
    let a_star = a0 * (1.0 + 0.5 * growth_scale);
    let k_syn = a_star * k_deg;
    let dt = Time::new(0.5 * DAY);
    let steps = 240; // 120 days
    let a_num = ms::muscle_area_rk4(a0, k_syn, k_deg, dt, steps).map_err(lab_err)?;
    let a_exact =
        ms::muscle_area_analytic(a0, a_star, k_deg, Time::new(120.0 * DAY)).map_err(lab_err)?;

    // Unloaded atrophy: find the numerical half-life from fine RK4 samples.
    let mut a = a0;
    let mut half_time = None;
    let h_step = 0.01 * DAY;
    for i in 1..=20000 {
        let prev_a = a;
        a = ms::muscle_area_rk4(a, 0.0, k_deg, Time::new(h_step), 1).map_err(lab_err)?;
        if a <= 0.5 * a0 {
            let t_prev = (i - 1) as f64 * h_step;
            let frac = (prev_a - 0.5 * a0) / (prev_a - a);
            half_time = Some(t_prev + frac * h_step);
            break;
        }
    }
    let half_analytic = ms::atrophy_half_life(k_deg).map_err(lab_err)?;
    let half_numeric = half_time.ok_or_else(|| LabError("no half-life found".into()))?;

    // Balance: A(120 d) - A_0 = ∫ k_syn dt - ∫ k_deg A dt, trapezoid on RK4 samples.
    let mut area = a0;
    let mut integral_deg = 0.0;
    let mut curve = Vec::with_capacity(241);
    curve.push((0.0, area));
    let h = dt.value();
    for i in 0..steps {
        let next = ms::muscle_area_rk4(area, k_syn, k_deg, dt, 1).map_err(lab_err)?;
        integral_deg += 0.5 * (area + next) * h;
        area = next;
        curve.push(((i + 1) as f64 * 0.5, area));
    }
    let synth_total = k_syn * 120.0 * DAY;
    let balance_model = area - a0;
    let balance_parts = synth_total - k_deg * integral_deg;

    // Unloaded recovery curve after day 120.
    let mut unload_curve = curve.clone();
    let mut a_off = area;
    for i in 1..=160 {
        a_off = ms::muscle_area_rk4(a_off, 0.0, k_deg, dt, 1).map_err(lab_err)?;
        unload_curve.push((120.0 + i as f64 * 0.5, a_off));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "muscle_area_loaded",
                "time (day)",
                "physiological cross-section (m^2)",
                curve,
            ),
            Series::new(
                "muscle_area_unloaded",
                "time (day)",
                "physiological cross-section (m^2)",
                unload_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "area after 120 d loaded: RK4 vs analytic (m^2)",
                &["PH-15-031"],
                (
                    Evidence::Analytic,
                    "dA/dt = k_syn - k_deg A; A(t) = A* + (A_0-A*) exp(-k_deg t)",
                ),
                a_num,
                a_exact,
                1.0e-8,
            ),
            Check::relative(
                "unloaded half-life from simulation vs ln 2 / k_deg (s)",
                &["PH-15-031"],
                (Evidence::Analytic, "half-life of exp(-k_deg t)"),
                half_numeric,
                half_analytic.value(),
                1.0e-3,
            ),
            Check::relative(
                "balance ΔA = ∫k_syn - ∫k_deg A (m^2)",
                &["PH-15-031"],
                (
                    Evidence::Invariant,
                    "synthesis minus breakdown integrated on the same RK4 samples",
                ),
                balance_model,
                balance_parts,
                1.0e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

fn tendon_joint_lab() -> Lab {
    Lab {
        id: "body.tendon_joint",
        title: "腱の二相の応力–ひずみと二リンク関節の運動学",
        terms: &["PH-15-005", "PH-15-006"],
        params: &[
            "body.tendon.modulus.scale",
            "body.ligament.modulus.scale",
            "body.joint.range_scale",
        ],
        run: tendon_joint_run,
    }
}

fn tendon_joint_run(p: &ParamSet) -> Result<LabOutput, LabError> {
    let tendon_scale = p.si_value("body.tendon.modulus.scale")?;
    let ligament_scale = p.si_value("body.ligament.modulus.scale")?;
    let range_scale = p.si_value("body.joint.range_scale")?;

    let e_tendon = Pressure::new(1.0e9 * tendon_scale);
    let eps_c = 0.02_f64;
    let stress_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let strain = 0.06 * i as f64 / 60.0;
            let s = ms::tendon_stress(e_tendon, eps_c, strain)
                .map(|x| x.value() / 1.0e6)
                .unwrap_or(f64::NAN);
            (strain, s)
        })
        .collect();
    let h = 1.0e-6;
    let s_c = ms::tendon_stress(e_tendon, eps_c, eps_c).map_err(lab_err)?;
    let s_minus = ms::tendon_stress(e_tendon, eps_c, eps_c - h).map_err(lab_err)?;
    let s_plus = ms::tendon_stress(e_tendon, eps_c, eps_c + h).map_err(lab_err)?;
    let slope_left = (s_c.value() - s_minus.value()) / h;
    let slope_right = (s_plus.value() - s_c.value()) / h;
    let strain = 0.04_f64;
    let energy_analytic = ms::tendon_energy_density(e_tendon, eps_c, strain).map_err(lab_err)?;
    let energy_numeric =
        ms::tendon_energy_numeric(e_tendon, eps_c, strain, 200).map_err(lab_err)?;

    // Joint: planar two-link arm, compare FK with matrix composition.
    let l1 = Length::new(0.30);
    let l2 = Length::new(0.25);
    let t1 = 0.0_f64;
    let t2 = PI / 2.0;
    let (x, y) = ms::two_link_fk(l1, l2, t1, t2).map_err(lab_err)?;
    let r1 = ms::rotation_2d(t1);
    let r2 = ms::rotation_2d(t2);
    let r12 = [
        [
            r1[0][0] * r2[0][0] + r1[0][1] * r2[1][0],
            r1[0][0] * r2[0][1] + r1[0][1] * r2[1][1],
        ],
        [
            r1[1][0] * r2[0][0] + r1[1][1] * r2[1][0],
            r1[1][0] * r2[0][1] + r1[1][1] * r2[1][1],
        ],
    ];
    let x_matrix = l1.value() * r1[0][0] + l2.value() * r12[0][0];
    let y_matrix = l1.value() * r1[1][0] + l2.value() * r12[1][0];
    let orthogonality_error = {
        let rt = [[r1[0][0], r1[1][0]], [r1[0][1], r1[1][1]]];
        let mut err: f64 = 0.0;
        for (i, row) in rt.iter().enumerate() {
            for (j, col) in r1.iter().enumerate() {
                let v = row[0] * col[0] + row[1] * col[1];
                let target = if i == j { 1.0 } else { 0.0 };
                err = err.max((v - target).abs());
            }
        }
        err
    };
    let det = r1[0][0] * r1[1][1] - r1[0][1] * r1[1][0];

    // Ligament restraint near the ROM limit.
    let rom_min = 0.0_f64;
    let rom_max = 145.0_f64.to_radians();
    let e_lig = Pressure::new(0.5e9 * ligament_scale);
    let lever = 0.03_f64; // m
    let area_lig = 3.0e-5_f64; // m^2
    let torque_at = |theta: f64| -> Result<f64, LabError> {
        let limit = ms::clamp_to_range(theta, rom_min, rom_max, range_scale).map_err(lab_err)?;
        let over = (theta - limit).abs();
        let strain_lig = over * 0.02;
        let stress = ms::tendon_stress(e_lig, 0.03, strain_lig).map_err(lab_err)?;
        Ok(stress.value() * area_lig * lever)
    };
    let clamped = ms::clamp_to_range(3.0, rom_min, rom_max, range_scale).map_err(lab_err)?;

    let mut torque_curve = Vec::with_capacity(61);
    let mut reach_curve = Vec::with_capacity(61);
    let max_angle = 2.6_f64.max(rom_max * range_scale);
    for i in 0..=60 {
        let theta = max_angle * i as f64 / 60.0;
        torque_curve.push((theta, torque_at(theta)?));
        let (px, py) = ms::two_link_fk(l1, l2, 0.2, theta).map_err(lab_err)?;
        reach_curve.push((px.value(), py.value()));
    }

    Ok(LabOutput {
        series: vec![
            Series::new("tendon_stress", "strain (1)", "stress (MPa)", stress_curve),
            Series::new(
                "joint_restraint_torque",
                "joint angle (rad)",
                "ligament torque (N m)",
                torque_curve,
            ),
            Series::new(
                "joint_reach",
                "endpoint x (m)",
                "endpoint y (m)",
                reach_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "toe/linear slope below ε_c approaches E (Pa)",
                &["PH-15-005"],
                (
                    Evidence::Analytic,
                    "dσ/dε = E ε/ε_c below ε_c, equals E at ε_c",
                ),
                slope_left,
                e_tendon.value(),
                1.0e-4,
            ),
            Check::relative(
                "slope above ε_c equals E (Pa)",
                &["PH-15-005"],
                (Evidence::Analytic, "dσ/dε = E in the linear region"),
                slope_right,
                e_tendon.value(),
                1.0e-3,
            ),
            Check::relative(
                "tendon strain energy: Simpson vs closed form (J m^-3)",
                &["PH-15-005"],
                (
                    Evidence::Analytic,
                    "∫₀^ε σ dε' closed form vs Simpson quadrature of σ(ε')",
                ),
                energy_numeric,
                energy_analytic,
                1.0e-6,
            ),
            Check::relative(
                "two-link endpoint x from matrix composition (m)",
                &["PH-15-006"],
                (
                    Evidence::Analytic,
                    "x = L1 cosθ1 + L2 cos(θ1+θ2) equals row-vector composition R(θ1)R(θ2)",
                ),
                x.value(),
                x_matrix,
                1.0e-12,
            ),
            Check::relative(
                "two-link endpoint y from matrix composition (m)",
                &["PH-15-006"],
                (
                    Evidence::Analytic,
                    "y = L1 sinθ1 + L2 sin(θ1+θ2) equals row-vector composition",
                ),
                y.value(),
                y_matrix,
                1.0e-12,
            ),
            Check::absolute(
                "rotation matrix orthogonality and determinant (1)",
                &["PH-15-006"],
                (
                    Evidence::Invariant,
                    "R ∈ SO(2): max |R^T R - I| and |det R - 1|",
                ),
                orthogonality_error.max((det - 1.0).abs()),
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "clamped joint angle at 3 rad above ROM (rad)",
                &["PH-15-006"],
                (Evidence::Analytic, "θ = min(θ, 145° × range_scale)"),
                clamped,
                rom_max * range_scale,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn gait_running_lab() -> Lab {
    Lab {
        id: "body.gait_running",
        title: "歩行の倒立振り子と走行のばね–質量モデル",
        terms: &["PH-15-007", "PH-15-008"],
        params: &["body.gait.leg_length.scale", "body.leg.stiffness.scale"],
        run: gait_running_run,
    }
}

fn gait_running_run(p: &ParamSet) -> Result<LabOutput, LabError> {
    let leg_scale = p.si_value("body.gait.leg_length.scale")?;
    let stiffness_scale = p.si_value("body.leg.stiffness.scale")?;

    // --- PH-15-007: inverted pendulum stance ---
    let leg_length = Length::new(0.9 * leg_scale);
    let theta0 = 1.0_f64.to_radians();
    let growth = (G / leg_length.value()).sqrt();
    let dt = Time::new(0.0005);
    let steps = 400; // 0.2 s, small enough that the linear approximation holds
    let path = ms::inverted_pendulum_rk4(theta0, G, leg_length, dt, steps).map_err(lab_err)?;
    let last = path[path.len() - 1];
    let analytic_theta = theta0 * (growth * last.0).cosh();
    let energy = |s: &(f64, f64, f64)| {
        0.5 * leg_length.value().powi(2) * s.2 * s.2 + G * leg_length.value() * s.1.cos()
    };
    let e0 = energy(&path[0]);
    let drift = path
        .iter()
        .map(|s| (energy(s) - e0).abs())
        .fold(0.0, f64::max)
        / (G * leg_length.value());
    let growth_numeric = (last.1 / theta0).acosh() / last.0;
    let froude = ms::froude_number(Velocity::new(1.2), G, leg_length).map_err(lab_err)?;
    let froude_expected = 1.44 / (G * leg_length.value());
    let gait_curve: Vec<(f64, f64)> = path.iter().step_by(4).map(|s| (s.0, s.1)).collect();

    // --- PH-15-008: spring-mass running ---
    let mass = 70.0_f64;
    let k_leg = 15.0e3 * stiffness_scale;
    let omega = (k_leg / mass).sqrt();
    let dt_run = Time::new(1.0e-4);
    let steps_run = 3000; // 0.3 s
    // Gravity-free contact: touchdown at x = 0 with speed v0, back to x = 0
    // after a half period π/ω.
    let v0 = omega * 0.02;
    let run_path_g0 = ms::spring_mass_rk4_initial(0.0, v0, k_leg, mass, 0.0, dt_run, steps_run)
        .map_err(lab_err)?;
    let contact_expected = PI / omega;
    let contact_numeric = {
        let mut t_cross = None;
        for w in run_path_g0.windows(2) {
            if w[0].1 > 0.0 && w[1].1 <= 0.0 {
                let frac = w[0].1 / (w[0].1 - w[1].1);
                t_cross = Some(w[0].0 + frac * (w[1].0 - w[0].0));
                break;
            }
        }
        t_cross.ok_or_else(|| LabError("no contact exit found".into()))?
    };
    let run_path_g =
        ms::spring_mass_rk4(0.02, k_leg, mass, G, dt_run, steps_run).map_err(lab_err)?;
    let e_run = |s: &(f64, f64, f64)| ms::spring_mass_energy(s.1, s.2, k_leg, mass, G);
    let e_run0 = e_run(&run_path_g[0]).map_err(lab_err)?;
    let run_energy_drift = run_path_g
        .iter()
        .map(|s| (e_run(s).unwrap_or(f64::NAN) - e_run0).abs())
        .fold(0.0, f64::max);
    let run_last = run_path_g[run_path_g.len() - 1];
    let x_eq = mass * G / k_leg;
    let x_analytic = x_eq + (0.02 - x_eq) * (omega * run_last.0).cos();
    let run_curve: Vec<(f64, f64)> = run_path_g
        .iter()
        .step_by(10)
        .map(|s| (s.0, -s.1 * k_leg))
        .collect();
    let _ = ms::spring_mass_accel(0.0, k_leg, mass, G).map_err(lab_err)?;

    let mut warnings = Vec::new();
    if growth_numeric < 0.0 {
        warnings.push("negative growth rate".into());
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "stance_angle",
                "time (s)",
                "inverted-pendulum angle (rad)",
                gait_curve,
            ),
            Series::new("leg_force", "time (s)", "spring force (N)", run_curve),
        ],
        checks: vec![
            Check::relative(
                "inverted-pendulum growth rate from RK4 vs sqrt(g/L) (s^-1)",
                &["PH-15-007"],
                (
                    Evidence::Analytic,
                    "linearised θ = θ0 cosh(√(g/L) t); growth rate fitted from θ(0.2 s)",
                ),
                growth_numeric,
                growth,
                1.0e-4,
            ),
            Check::relative(
                "inverted-pendulum θ(0.2 s) vs θ0 cosh(√(g/L) t) (rad)",
                &["PH-15-007"],
                (
                    Evidence::Analytic,
                    "linearised inverted pendulum solution; θ0 = 1° keeps the error O(θ²)",
                ),
                last.1,
                analytic_theta,
                1.0e-4,
            ),
            Check::absolute(
                "inverted-pendulum energy drift / (g L)",
                &["PH-15-007"],
                (
                    Evidence::Invariant,
                    "E = ½ L² ω² + g L cosθ is conserved by θ̈ = (g/L) sinθ",
                ),
                drift,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "Froude number Fr = v²/(g L)",
                &["PH-15-007"],
                (Evidence::Analytic, "Fr = 1.44 / (9.80665 × 0.9)"),
                froude,
                froude_expected,
                1.0e-12,
            ),
            Check::relative(
                "spring-mass contact time (gravity-free) vs π/ω (s)",
                &["PH-15-008"],
                (
                    Evidence::Analytic,
                    "x = x0 cos(ω t) crosses zero at t = π/(2ω) from rest; full half-cycle π/ω",
                ),
                contact_numeric,
                contact_expected,
                1.0e-3,
            ),
            Check::relative(
                "spring-mass x(0.2 s) with gravity vs shifted harmonic solution (m)",
                &["PH-15-008"],
                (
                    Evidence::Analytic,
                    "x(t) = x_eq + (x0 - x_eq) cos(ω t), x_eq = m g / k",
                ),
                run_last.1,
                x_analytic,
                1.0e-5,
            ),
            Check::absolute(
                "spring-mass energy drift (J kg^-1)",
                &["PH-15-008"],
                (
                    Evidence::Invariant,
                    "E/m = ½v² + ½(k/m)x² - g x is conserved",
                ),
                run_energy_drift,
                0.0,
                1.0e-6,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

fn posture_reflex_lab() -> Lab {
    Lab {
        id: "body.posture_reflex",
        title: "姿勢制御の遅延フィードバックと瞳孔対光反射",
        terms: &["PH-15-009", "PH-15-029"],
        params: &[
            "body.posture.neural_delay.scale",
            "body.posture.gain.scale",
            "body.reflex.pupil.latency.scale",
            "body.reflex.pupil.gain.scale",
        ],
        run: posture_reflex_run,
    }
}

fn posture_reflex_run(p: &ParamSet) -> Result<LabOutput, LabError> {
    let delay_scale = p.si_value("body.posture.neural_delay.scale")?;
    let gain_scale = p.si_value("body.posture.gain.scale")?;
    let latency_scale = p.si_value("body.reflex.pupil.latency.scale")?;
    let pupil_gain = p.si_value("body.reflex.pupil.gain.scale")?;

    // --- PH-15-009: delayed PD posture control ---
    let params = ms::PostureParams {
        gravity: G,
        height: 1.0,
        mass: 70.0,
        kp: 1400.0 * gain_scale,
        kd: 350.0 * gain_scale,
        delay: 0.1 * delay_scale,
    };
    let dt = Time::new(0.005);
    let steps = 4000; // 20 s
    let path = ms::posture_rk4(1.0_f64.to_radians(), &params, dt, steps).map_err(lab_err)?;
    let root_real = ms::posture_dominant_root(&params)
        .ok_or_else(|| LabError("no characteristic root found".into()))?;
    // Fit the late-time decay rate from the envelope peaks after the faster
    // transient modes have died out.
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for w in path.windows(3) {
        let a = w[0].1.abs();
        let b = w[1].1.abs();
        let c = w[2].1.abs();
        if w[1].0 >= 6.0 && b >= a && b > c && b > 1.0e-12 {
            peaks.push((w[1].0, b.ln()));
        }
    }
    let (n_p, sx, sy, sxx, sxy) = peaks.iter().fold(
        (0.0, 0.0, 0.0, 0.0, 0.0),
        |(n, sx, sy, sxx, sxy), (t, y)| (n + 1.0, sx + t, sy + y, sxx + t * t, sxy + t * y),
    );
    let simulation_rate = (n_p * sxy - sx * sy) / (n_p * sxx - sx * sx);
    let free_params = ms::PostureParams {
        kp: 0.0,
        kd: 0.0,
        delay: 0.0,
        ..params
    };
    let free_path = ms::posture_rk4(0.1, &free_params, Time::new(0.001), 500).map_err(lab_err)?;
    let free_last = free_path[free_path.len() - 1];
    let a_free = G / params.height;
    let free_exact = 0.1 * (a_free.sqrt() * free_last.0).cosh();
    let posture_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by(8)
        .map(|s| (s.0, s.1.to_degrees()))
        .collect();

    // --- PH-15-029: pupil light reflex ---
    let latency = Time::new(0.25 * latency_scale);
    let d_dark = ms::pupil_steady_diameter_mm(1.0, pupil_gain).map_err(lab_err)?;
    let d_bright = ms::pupil_steady_diameter_mm(100.0, pupil_gain).map_err(lab_err)?;
    let luminance = |t: f64| if t < 0.5 { 1.0 } else { 100.0 };
    let mut pupil_curve = Vec::with_capacity(301);
    let mut first_change_time = None;
    let mut prev = ms::pupil_delayed_mm(luminance, 0.0, latency, pupil_gain).map_err(lab_err)?;
    for i in 0..=300 {
        let t = i as f64 * 0.005;
        let d = ms::pupil_delayed_mm(luminance, t, latency, pupil_gain).map_err(lab_err)?;
        if first_change_time.is_none() && (d - prev).abs() > 1.0e-12 {
            first_change_time = Some(t);
        }
        prev = d;
        pupil_curve.push((t, d));
    }
    let response_start = first_change_time.ok_or_else(|| LabError("no pupil response".into()))?;
    let measured_latency = response_start - 0.5;
    // Monotonic decrease over 20 log-spaced luminances.
    let mut violations = 0;
    let mut last = f64::INFINITY;
    for i in 0..20 {
        let l = 10.0_f64.powf(-1.0 + 4.0 * i as f64 / 19.0);
        let d = ms::pupil_steady_diameter_mm(l, pupil_gain).map_err(lab_err)?;
        if d > last + 1.0e-12 {
            violations += 1;
        }
        last = d;
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "posture_angle",
                "time (s)",
                "body tilt (deg)",
                posture_curve,
            ),
            Series::new(
                "pupil_diameter",
                "time (s)",
                "pupil diameter (mm)",
                pupil_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "free inverted-pendulum tilt at 0.5 s vs cosh(√(g/h) t) (rad)",
                &["PH-15-009"],
                (
                    Evidence::Analytic,
                    "θ̈ = (g/h) θ with zero feedback → θ = θ0 cosh(√(g/h) t)",
                ),
                free_last.1,
                free_exact,
                1.0e-6,
            ),
            Check::absolute(
                "delayed posture feedback is stable: dominant root real part < 0 (1)",
                &["PH-15-009"],
                (
                    Evidence::Invariant,
                    "Newton root of s² - g/h + (Kp + Kd s)/(m h²) e^{-sτ} = 0; stability requires Re s < 0",
                ),
                if root_real < 0.0 { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::absolute(
                "simulated late-time growth rate vs dominant characteristic root (s^-1)",
                &["PH-15-009"],
                (
                    Evidence::Convergence,
                    "log-amplitude slope of RK4 envelope peaks (t >= 6 s) vs characteristic root real part",
                ),
                simulation_rate,
                root_real,
                2.0e-2,
            ),
            Check::relative(
                "steady pupil diameter at 1 cd m^-2 (mm)",
                &["PH-15-029"],
                (
                    Evidence::Analytic,
                    "card PH-15-029 example: 4.9 - 3 tanh(0.4 (log10 1 + 1)) = 3.760 mm",
                ),
                d_dark,
                3.760,
                1.0e-3,
            ),
            Check::relative(
                "steady pupil diameter at 100 cd m^-2 (mm)",
                &["PH-15-029"],
                (
                    Evidence::Analytic,
                    "card PH-15-029 example: 4.9 - 3 tanh(0.4 (log10 100 + 1)) = 2.399 mm",
                ),
                d_bright,
                2.399,
                1.0e-3,
            ),
            Check::absolute(
                "pupil response latency after the step (s)",
                &["PH-15-029"],
                (
                    Evidence::Analytic,
                    "pure delay model: response starts at step time + τ",
                ),
                measured_latency,
                latency.value(),
                5.0e-3,
            ),
            Check::absolute(
                "monotonic decrease violations of D_ss(log L)",
                &["PH-15-029"],
                (Evidence::Invariant, "dD_ss/dL < 0 on the photopic range"),
                violations as f64,
                0.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}
