//! Phenomenon labs of T-0377: membrane transport, membrane potential, osmosis, turgor, vesicle
//! traffic and bioelectric fields (ADR-0008).

use core::f64::consts::PI;

use crate::membranes::{
    BODY_TEMPERATURE, HhParams, HydraulicConductivity, MolarConcentration, MolarFlux, Resistivity,
    SPECIFIC_CAPACITANCE, SurfaceTension, boltzmann_open, driving_force_in_to_out,
    electrochemical_driving_force, facilitated_flux, gate_relaxation, ghk_current, ghk_voltage,
    grow_cell_volume, hh_rates, hh_resting_state, hh_step, hill_release, lockhart_growth_rate,
    lockhart_volume, markov_release_probability, mean_run_length, mesh_sphere_bending_factor,
    mirror_source_potential, msd_3d, nernst_potential, osmotic_flux, point_source_potential,
    pump_flux, rc_relaxation, simple_diffusion_flux, sodium_potassium_pump_free_energy,
    solute_potential, sphere_bending_energy, sphere_time_constant, spherical_relaxation,
    stokes_einstein_diffusion, tension_energy, two_state_rates, van_t_hoff_pressure,
};
use echo_core::rng::Rng;
use echo_core::units::{
    Area, ElectricCurrent, Energy, Length, Pressure, Temperature, Time, Velocity, Volume,
};
use echo_lab::color::{planck, xyz_of};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

// ---------------------------------------------------------------------------
// PH-14-005, 006, 007, 008: membrane transport
// ---------------------------------------------------------------------------

/// RK4 for dc/dt = (3 P / r) (c_out - c), returning (t, c) samples.
fn relax_sphere(c_out: f64, c0: f64, rate: f64, dt: f64, steps: usize) -> Vec<(f64, f64)> {
    let deriv = |c: f64| rate * (c_out - c);
    let mut c = c0;
    let mut out = Vec::with_capacity(steps + 1);
    out.push((0.0, c));
    for i in 1..=steps {
        let k1 = deriv(c);
        let k2 = deriv(c + 0.5 * dt * k1);
        let k3 = deriv(c + 0.5 * dt * k2);
        let k4 = deriv(c + dt * k3);
        c += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        out.push((i as f64 * dt, c));
    }
    out
}

fn transport(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_005: &[&str] = &["PH-14-005"];
    const T_006: &[&str] = &["PH-14-006"];
    const T_007: &[&str] = &["PH-14-007"];
    const T_008: &[&str] = &["PH-14-008"];
    let perm_scale = p.si_value("bio.membrane.permeability.scale")?;
    let density_scale = p.si_value("bio.membrane.facilitated.transporter_density.scale")?;
    let km_scale = p.si_value("bio.membrane.facilitated.km.scale")?;
    let pump_scale = p.si_value("bio.membrane.active.pump_density.scale")?;
    let temp = BODY_TEMPERATURE;

    // PH-14-005: electrochemical driving force and Nernst equilibrium.
    let v_rest = crate::membranes::Voltage::new(-0.070);
    let k_in = MolarConcentration::new(140.0);
    let k_out = MolarConcentration::new(5.0);
    let na_in = MolarConcentration::new(12.0);
    let na_out = MolarConcentration::new(145.0);
    let dg_k_in = electrochemical_driving_force(1.0, v_rest, k_in, k_out, temp);
    let e_k = nernst_potential(1.0, k_in, k_out, temp);
    let dg_k_equilibrium = electrochemical_driving_force(1.0, e_k, k_in, k_out, temp);
    let dg_na_in = electrochemical_driving_force(1.0, v_rest, na_in, na_out, temp);
    let in_to_out_k = driving_force_in_to_out(1.0, v_rest, k_in, k_out, temp);

    // Driving-force curve against membrane potential for K+ and Na+.
    let mut dg_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let v = -0.100 + 0.12 * f64::from(i) / 40.0;
        let vv = crate::membranes::Voltage::new(v);
        let dg_k = electrochemical_driving_force(1.0, vv, k_in, k_out, temp);
        dg_curve.push((v * 1000.0, dg_k.value() / 1000.0));
    }
    let mut dg_na_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let v = -0.100 + 0.12 * f64::from(i) / 40.0;
        let vv = crate::membranes::Voltage::new(v);
        let dg_na = electrochemical_driving_force(1.0, vv, na_in, na_out, temp);
        dg_na_curve.push((v * 1000.0, dg_na.value() / 1000.0));
    }

    // PH-14-006: simple diffusion into a spherical cell of radius 10 um.
    let radius = Length::new(10.0e-6);
    let permeability = Velocity::new(2.0e-3 * perm_scale);
    let tau = sphere_time_constant(radius, permeability);
    let c_out = 1.0;
    let rate = 3.0 * permeability.value() / radius.value();
    let dt = tau.value() / 200.0;
    let steps = 1600;
    let path = relax_sphere(c_out, 0.0, rate, dt, steps);
    let target = c_out * (1.0 - (-1.0_f64).exp());
    let mut measured_t63 = dt * steps as f64;
    for w in path.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if c0 < target && c1 >= target {
            measured_t63 = t0 + (t1 - t0) * (target - c0) / (c1 - c0);
            break;
        }
    }
    let flux_at_equilibrium = simple_diffusion_flux(
        permeability,
        MolarConcentration::new(5.0),
        MolarConcentration::new(5.0),
    );
    let relaxation_analytic = spherical_relaxation(
        MolarConcentration::new(c_out),
        MolarConcentration::new(0.0),
        radius,
        permeability,
        Time::new(tau.value()),
    );

    // PH-14-007: facilitated diffusion.
    let km = MolarConcentration::new(1.5 * km_scale);
    let j_max = MolarFlux::new(1.0e-6 * density_scale);
    let j_half = facilitated_flux(j_max, km, km, MolarConcentration::new(0.0));
    let j_5 = facilitated_flux(
        j_max,
        km,
        MolarConcentration::new(5.0),
        MolarConcentration::new(0.0),
    );
    let j_eq = facilitated_flux(
        j_max,
        km,
        MolarConcentration::new(5.0),
        MolarConcentration::new(5.0),
    );
    let mut fac_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let c = 20.0 * f64::from(i) / 40.0;
        let j = facilitated_flux(
            j_max,
            km,
            MolarConcentration::new(c),
            MolarConcentration::new(0.0),
        );
        fac_curve.push((c, j.value() * 1.0e9));
    }
    let j_forward = facilitated_flux(
        j_max,
        km,
        MolarConcentration::new(4.0),
        MolarConcentration::new(1.0),
    );
    let j_reverse = facilitated_flux(
        j_max,
        km,
        MolarConcentration::new(1.0),
        MolarConcentration::new(4.0),
    );

    // PH-14-008: Na+/K+-ATPase free energy and ATP-limited flux.
    let dg_pump = sodium_potassium_pump_free_energy(na_in, na_out, k_in, k_out, v_rest, temp);
    let available = crate::membranes::MolarEnergy::new(50.0e3);
    let v_max = MolarFlux::new(1.0e-6 * pump_scale);
    let pump_on = pump_flux(v_max, 1.0, dg_pump, available);
    let pump_no_atp = pump_flux(v_max, 0.0, dg_pump, available);
    let pump_starved = pump_flux(
        v_max,
        1.0,
        dg_pump,
        crate::membranes::MolarEnergy::new(40.0e3),
    );
    let pump_ratio_on = pump_on.value() / v_max.value();
    let pump_ratio_off = pump_no_atp.value() / v_max.value();
    let mut pump_curve = Vec::with_capacity(21);
    for i in 0..=20 {
        let f = f64::from(i) / 20.0;
        let j = pump_flux(v_max, f, dg_pump, available);
        pump_curve.push((f, j.value() * 1.0e6));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "driving_force",
                "membrane potential (mV)",
                "ΔG K+ out->in (kJ mol^-1)",
                dg_curve,
            ),
            Series::new(
                "driving_force_na",
                "membrane potential (mV)",
                "ΔG Na+ out->in (kJ mol^-1)",
                dg_na_curve,
            ),
            Series::new(
                "simple_diffusion",
                "time (s)",
                "c_in (mol m^-3)",
                path.iter().map(|(t, c)| (*t, *c)).collect(),
            ),
            Series::new(
                "facilitated_flux",
                "c_out (mol m^-3)",
                "J (nmol m^-2 s^-1)",
                fac_curve,
            ),
            Series::new(
                "pump_flux",
                "ATP availability fraction (1)",
                "J_pump (umol m^-2 s^-1)",
                pump_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "ΔG of K+ out->in at V = -70 mV (J mol^-1)",
                T_005,
                (
                    Evidence::Analytic,
                    "zF(V_in-V_out) + RT ln(c_in/c_out) = -6754 + 8593 J mol^-1 (PH-14-005 card)",
                ),
                dg_k_in.value(),
                1839.0,
                3.0,
            ),
            Check::absolute(
                "Nernst E_K at 310.15 K (mV)",
                T_005,
                (
                    Evidence::Analytic,
                    "(RT/F) ln(c_out/c_in) = -89.06 mV (PH-14-005 card)",
                ),
                e_k.value() * 1000.0,
                -89.06,
                0.05,
            ),
            Check::absolute(
                "electrochemical driving force at Nernst equilibrium (J mol^-1)",
                T_005,
                (
                    Evidence::Invariant,
                    "ΔG = 0 at E_K by definition of equilibrium",
                ),
                dg_k_equilibrium.value(),
                0.0,
                1.0e-6,
            ),
            Check::absolute(
                "ΔG of Na+ out->in at V = -70 mV (J mol^-1)",
                T_005,
                (
                    Evidence::Analytic,
                    "zF(V_in-V_out) + RT ln(c_in/c_out) = -13.18 kJ mol^-1 (PH-14-005 card)",
                ),
                dg_na_in.value(),
                -13.18e3,
                30.0,
            ),
            Check::absolute(
                "K+ driving force in->out has opposite sign to out->in (J mol^-1)",
                T_005,
                (
                    Evidence::Invariant,
                    "ΔG(in->out) = -ΔG(out->in); negative means K+ leaves the cell",
                ),
                in_to_out_k.value(),
                -1839.0,
                3.0,
            ),
            Check::relative(
                "sphere relaxation time constant tau / analytic r/(3P) (1)",
                T_006,
                (
                    Evidence::Analytic,
                    "c(t)=c_out(1-exp(-t/tau)) with tau = r/(3P)",
                ),
                measured_t63,
                tau.value(),
                1.0e-3,
            ),
            Check::absolute(
                "simple diffusion flux at c_in = c_out (mol m^-2 s^-1)",
                T_006,
                (
                    Evidence::Invariant,
                    "J = P(c_out - c_in) = 0 at equilibrium",
                ),
                flux_at_equilibrium.value(),
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "analytic relaxation at t = tau gives 1 - 1/e of c_out (1)",
                T_006,
                (Evidence::Analytic, "c(tau)/c_out = 1 - e^-1"),
                relaxation_analytic.value() / c_out,
                1.0 - (-1.0_f64).exp(),
                1.0e-12,
            ),
            Check::relative(
                "facilitated J at c_out = K_m, c_in = 0 divided by J_max (1)",
                T_007,
                (
                    Evidence::Analytic,
                    "symmetric carrier J/J_max = (c_out/K_m)/(1+c_out/K_m) = 1/2",
                ),
                j_half.value() / j_max.value(),
                0.5,
                1.0e-9,
            ),
            Check::relative(
                "facilitated J at c_out = 5 mM, c_in = 0 divided by J_max (1)",
                T_007,
                (
                    Evidence::Analytic,
                    "card numeric example: 0.769 (PH-14-007 card)",
                ),
                j_5.value() / j_max.value(),
                0.769_23,
                1.0e-3,
            ),
            Check::absolute(
                "facilitated J at c_in = c_out (mol m^-2 s^-1)",
                T_007,
                (Evidence::Invariant, "carrier equilibrium gives J = 0"),
                j_eq.value(),
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "facilitated flux antisymmetry J(out,in)+J(in,out) (mol m^-2 s^-1)",
                T_007,
                (
                    Evidence::Invariant,
                    "symmetric carrier is reversible: J(c_out,c_in) = -J(c_in,c_out)",
                ),
                j_forward.value() + j_reverse.value(),
                0.0,
                1.0e-15,
            ),
            Check::absolute(
                "Na+/K+-ATPase minimum free energy per cycle (J mol^-1)",
                T_008,
                (
                    Evidence::Analytic,
                    "3 ΔG_Na,out + 2 ΔG_K,in = 3x13.18 + 2x1.84 = 43.2 kJ mol^-1 (PH-14-008 card)",
                ),
                dg_pump.value(),
                43.2e3,
                150.0,
            ),
            Check::relative(
                "pump flux ratio with ATP available (1)",
                T_008,
                (
                    Evidence::Analytic,
                    "thermodynamic constraint ΔG_pump <= |ΔG_ATP| is satisfied",
                ),
                pump_ratio_on,
                1.0,
                1.0e-9,
            ),
            Check::absolute(
                "pump flux ratio with ATP = 0 (1)",
                T_008,
                (
                    Evidence::Invariant,
                    "no ATP supply means no net active flux",
                ),
                pump_ratio_off,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "pump flux ratio when available energy is below ΔG_pump (1)",
                T_008,
                (
                    Evidence::Invariant,
                    "thermodynamic stall: ΔG_pump > |ΔG_ATP|",
                ),
                pump_starved.value() / v_max.value(),
                0.0,
                1.0e-12,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-010, 011, 012: membrane potential, action potential, channel gates
// ---------------------------------------------------------------------------

fn potential(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_010: &[&str] = &["PH-14-010"];
    const T_011: &[&str] = &["PH-14-011"];
    const T_012: &[&str] = &["PH-14-012"];
    let k_na_ratio = p.si_value("bio.membrane.potential.k_na_ratio")?;
    let gate_scale = p.si_value("bio.channel.gate_charge.scale")?;
    let cap_scale = p.si_value("bio.membrane.capacitance.scale")?;
    let temp = BODY_TEMPERATURE;

    let k_in = MolarConcentration::new(140.0);
    let k_out = MolarConcentration::new(5.0);
    let na_in = MolarConcentration::new(12.0);
    let na_out = MolarConcentration::new(145.0);
    let cl_in = MolarConcentration::new(9.0);
    let cl_out = MolarConcentration::new(120.0);

    // GHK curves against P_Na/P_K.
    let mut ghk_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let ratio = 0.2 * f64::from(i) / 60.0;
        let v = ghk_voltage(ratio, 0.0, k_in, k_out, na_in, na_out, cl_in, cl_out, temp);
        ghk_curve.push((ratio, v.value() * 1000.0));
    }
    let v_rest = ghk_voltage(
        k_na_ratio, 0.0, k_in, k_out, na_in, na_out, cl_in, cl_out, temp,
    );
    let v_rest_cl = ghk_voltage(
        k_na_ratio, 0.05, k_in, k_out, na_in, na_out, cl_in, cl_out, temp,
    );

    // Independent check: root of the total GHK current = 0 (with Cl- included).
    let p_k = Velocity::new(1.0e-3);
    let p_na = Velocity::new(k_na_ratio * 1.0e-3);
    let p_cl = Velocity::new(0.05 * 1.0e-3);
    let current_sum = |v: f64| {
        let vv = crate::membranes::Voltage::new(v);
        ghk_current(1.0, p_k, k_in, k_out, vv, temp)
            + ghk_current(1.0, p_na, na_in, na_out, vv, temp)
            + ghk_current(-1.0, p_cl, cl_in, cl_out, vv, temp)
    };
    let (mut lo, mut hi) = (-0.20_f64, 0.10_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if current_sum(lo) * current_sum(mid) <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let v_root = 0.5 * (lo + hi);

    // RC relaxation (T1 membrane equivalent circuit).
    let tau = Time::new(SPECIFIC_CAPACITANCE * cap_scale / 2.0);
    let e_k = nernst_potential(1.0, k_in, k_out, temp);
    let v_inf = e_k;
    let mut rc_ode = v_rest.value();
    let dt_rc = 0.000_05;
    let rc_steps = 500;
    let mut rc_curve = Vec::with_capacity(rc_steps + 1);
    rc_curve.push((0.0, rc_ode * 1000.0));
    for i in 1..=rc_steps {
        let f = |v: f64| -(v - v_inf.value()) / tau.value();
        let k1 = f(rc_ode);
        let k2 = f(rc_ode + 0.5 * dt_rc * k1);
        let k3 = f(rc_ode + 0.5 * dt_rc * k2);
        let k4 = f(rc_ode + dt_rc * k3);
        rc_ode += dt_rc / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        rc_curve.push((i as f64 * dt_rc * 1000.0, rc_ode * 1000.0));
    }
    let rc_final_analytic = rc_relaxation(v_rest, v_inf, tau, Time::new(dt_rc * rc_steps as f64));

    // Hodgkin–Huxley action potential.
    let params = HhParams {
        c_m: 1.0 * cap_scale,
        ..hh_standard_params_local()
    };
    let resting = hh_resting_state(&params);
    let mut state = resting;
    let dt_hh = 0.005_f64;
    let steps_hh = 5000; // 25 ms
    let mut hh_curve = Vec::with_capacity(251);
    let mut peak = f64::NEG_INFINITY;
    for i in 0..=steps_hh {
        let t = i as f64 * dt_hh;
        if i % 20 == 0 {
            hh_curve.push((t, state.v));
        }
        peak = peak.max(state.v);
        let i_ext = if (1.0..2.0).contains(&t) { 20.0 } else { 0.0 };
        state = hh_step(state, &params, i_ext, dt_hh);
    }
    let final_v = state.v;
    let (am, bm, ah, bh, an, bn) = hh_rates(0.0);
    let n_inf = an / (an + bn);
    let m_inf = am / (am + bm);
    let h_inf = ah / (ah + bh);

    // Boltzmann gate and two-state relaxation.
    let z = 2.0 * gate_scale;
    let v_half = crate::membranes::Voltage::new(-0.020);
    let p_at_rest = boltzmann_open(crate::membranes::Voltage::new(-0.070), v_half, z, temp);
    let p_at_peak = boltzmann_open(crate::membranes::Voltage::new(0.030), v_half, z, temp);
    let p_at_half = boltzmann_open(v_half, v_half, z, temp);
    let mut boltzmann_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let v = -0.100 + 0.150 * f64::from(i) / 60.0;
        let po = boltzmann_open(crate::membranes::Voltage::new(v), v_half, z, temp);
        boltzmann_curve.push((v * 1000.0, po));
    }
    let tau_gate = Time::new(0.004);
    let p_inf = boltzmann_open(crate::membranes::Voltage::new(-0.010), v_half, z, temp);
    let (alpha, beta) = two_state_rates(p_inf, tau_gate);
    let mut p_ode = p_at_rest;
    let dt_gate = 0.000_02;
    let gate_steps = 4000;
    for _ in 0..gate_steps {
        let f = |q: f64| alpha * (1.0 - q) - beta * q;
        let k1 = f(p_ode);
        let k2 = f(p_ode + 0.5 * dt_gate * k1);
        let k3 = f(p_ode + 0.5 * dt_gate * k2);
        let k4 = f(p_ode + dt_gate * k3);
        p_ode += dt_gate / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let gate_analytic = gate_relaxation(
        p_at_rest,
        p_inf,
        tau_gate,
        Time::new(dt_gate * gate_steps as f64),
    );

    let mut gate_curves = Vec::new();
    for i in 0..=40 {
        let v = -0.080 + 0.120 * f64::from(i) / 40.0;
        gate_curves.push((
            v * 1000.0,
            boltzmann_open(crate::membranes::Voltage::new(v), v_half, z, temp),
        ));
    }

    let width = 64;
    let height = 16;
    let mut field = Vec::with_capacity(width * height);
    for _ in 0..height {
        for x in 0..width {
            let v = -0.100 + 0.150 * (x as f64 + 0.5) / width as f64;
            field.push(boltzmann_open(
                crate::membranes::Voltage::new(v),
                v_half,
                z,
                temp,
            ));
        }
    }
    let image = LabImage::false_color(
        "open_probability",
        "電位依存チャネルの開確率 P_open（無次元、0..1）; 横は膜電位 -100..+50 mV（偽色）",
        width,
        height,
        &field,
        (0.0, 1.0),
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("ghk_voltage", "P_Na / P_K (1)", "V_m (mV)", ghk_curve),
            Series::new("rc_relaxation", "time (ms)", "V_m (mV)", rc_curve),
            Series::new("action_potential", "time (ms)", "V (mV)", hh_curve),
            Series::new("boltzmann_gate", "V (mV)", "P_open (1)", boltzmann_curve),
            Series::new("gate_transition", "V (mV)", "P_open (1)", gate_curves),
        ],
        checks: vec![
            Check::absolute(
                "GHK resting potential at P_Na/P_K = 0.04 (mV)",
                T_010,
                (
                    Evidence::Analytic,
                    "GHK closed form at card concentrations gives -68.6 mV (PH-14-010 card)",
                ),
                v_rest.value() * 1000.0,
                -68.6,
                0.2,
            ),
            Check::absolute(
                "GHK voltage vs zero-current root of ΣI_i (mV)",
                T_010,
                (
                    Evidence::Analytic,
                    "root of sum of GHK current equations, a different formulation of the same physics",
                ),
                v_rest_cl.value(),
                v_root,
                0.05,
            ),
            Check::absolute(
                "GHK with P_Na = 0 equals Nernst E_K (mV)",
                T_010,
                (
                    Evidence::Analytic,
                    "P_Na = 0 limit is the Nernst potential of K+, -89.06 mV (PH-14-010 card)",
                ),
                ghk_voltage(0.0, 0.0, k_in, k_out, na_in, na_out, cl_in, cl_out, temp).value()
                    * 1000.0,
                -89.06,
                0.05,
            ),
            Check::relative(
                "RC circuit numerical relaxation vs analytic exponential (V)",
                T_010,
                (Evidence::Analytic, "V(t)=V_inf+(V0-V_inf)e^(-t/tau)"),
                rc_ode,
                rc_final_analytic.value(),
                1.0e-6,
            ),
            Check::relative(
                "HH n gate steady value n_inf at V = 0 (1)",
                T_011,
                (
                    Evidence::Analytic,
                    "alpha_n/(alpha_n+beta_n) = 0.3177 (PH-14-011 card)",
                ),
                n_inf,
                0.3177,
                2.0e-3,
            ),
            Check::relative(
                "HH m gate steady value m_inf at V = 0 (1)",
                T_011,
                (
                    Evidence::Analytic,
                    "alpha_m/(alpha_m+beta_m) = 0.0529 (PH-14-011 card)",
                ),
                m_inf,
                0.0529,
                2.0e-3,
            ),
            Check::relative(
                "HH h gate steady value h_inf at V = 0 (1)",
                T_011,
                (
                    Evidence::Analytic,
                    "alpha_h/(alpha_h+beta_h) = 0.5961 (PH-14-011 card)",
                ),
                h_inf,
                0.5961,
                2.0e-3,
            ),
            Check::absolute(
                "HH spike peak above 80 mV (mV)",
                T_011,
                (
                    Evidence::Analytic,
                    "suprathreshold 20 uA cm^-2 for 1 ms triggers a ~100 mV spike (HH 1952, 未照合)",
                ),
                peak,
                100.0,
                25.0,
            ),
            Check::absolute(
                "HH returns toward rest after the spike (mV)",
                T_011,
                (
                    Evidence::Invariant,
                    "membrane potential repolarizes to rest after the stimulus",
                ),
                final_v,
                0.0,
                1.0,
            ),
            Check::relative(
                "Boltzmann P_open at V = -70 mV (1)",
                T_012,
                (
                    Evidence::Analytic,
                    "card numeric example: 0.0232 (PH-14-012 card)",
                ),
                p_at_rest,
                0.0232,
                5.0e-3,
            ),
            Check::relative(
                "Boltzmann P_open at V = +30 mV (1)",
                T_012,
                (
                    Evidence::Analytic,
                    "card numeric example: 0.9768 (PH-14-012 card)",
                ),
                p_at_peak,
                0.9768,
                5.0e-3,
            ),
            Check::absolute(
                "Boltzmann P_open at V = V_half (1)",
                T_012,
                (Evidence::Analytic, "symmetry of 1/(1+exp(-x)) at V = V_h"),
                p_at_half,
                0.5,
                1.0e-12,
            ),
            Check::relative(
                "two-state gate ODE vs analytic relaxation (1)",
                T_012,
                (Evidence::Analytic, "P(t)=P_inf+(P0-P_inf)e^(-t/tau)"),
                p_ode,
                gate_analytic,
                1.0e-6,
            ),
            Check::relative(
                "HH n gate steady value equals PH-14-012 card 0.318 (1)",
                T_012,
                (
                    Evidence::Analytic,
                    "HH 1952 n gate steady value (PH-14-012 card)",
                ),
                n_inf,
                0.3177, // alpha/(alpha+beta) at rest: 0.05820 / (0.05820 + 0.125)
                3.0e-3,
            ),
        ],
        warnings: vec![
            "HH parameters are the 1952 squid axon values at 6.3 °C (未照合)".to_string(),
        ],
        ..LabOutput::default()
    })
}

fn hh_standard_params_local() -> HhParams {
    crate::membranes::hh_standard_params()
}

// ---------------------------------------------------------------------------
// PH-14-009, PH-14-062: osmosis, turgor and Lockhart growth
// ---------------------------------------------------------------------------

fn osmosis(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_009: &[&str] = &["PH-14-009"];
    const T_062: &[&str] = &["PH-14-062"];
    let lp_scale = p.si_value("bio.osmosis.permeability.scale")?;
    let reflection = p.si_value("bio.osmosis.reflection_sigma")?;
    let yield_scale = p.si_value("bio.turgor.yield_threshold.scale")?;
    let extens_scale = p.si_value("bio.turgor.extensibility.scale")?;

    let temp = Temperature::new(310.15);
    let c_inside = MolarConcentration::new(300.0);
    let c_outside = MolarConcentration::new(100.0);
    let pi_in = van_t_hoff_pressure(c_inside, 1.0, temp);
    let pi_out = van_t_hoff_pressure(c_outside, 1.0, temp);
    let delta_pi = pi_in - pi_out;

    let v0 = Volume::new(4.0 / 3.0 * PI * (10.0e-6_f64).powi(3));
    let area = Area::new(4.0 * PI * (10.0e-6_f64).powi(2));
    let l_p = HydraulicConductivity::new(1.0e-11 * lp_scale);
    let compliance = 4.0e-21; // m^3 Pa^-1, lab model value
    let tau = compliance / (area.value() * l_p.value());
    let dt = Time::new(tau / 400.0);
    let steps = 2400;
    let volume_path = grow_cell_volume(v0, area, l_p, reflection, delta_pi, compliance, dt, steps);
    let v_eq_expected = v0.value() + compliance * reflection * delta_pi.value();
    let last = volume_path
        .last()
        .ok_or_else(|| LabError("empty volume path".into()))?;
    let t_end = Time::new(dt.value() * steps as f64);
    let v_analytic = v_eq_expected + (v0.value() - v_eq_expected) * (-t_end.value() / tau).exp();
    let flux_zero = osmotic_flux(l_p, reflection, Pressure::new(0.0), Pressure::new(0.0));

    // Turgor and Lockhart growth (PH-14-062).
    let temp_plant = Temperature::new(298.15);
    let psi_s = solute_potential(MolarConcentration::new(100.0), 1.0, temp_plant);
    let turgor = Pressure::new(-psi_s.value());
    let yield_p = Pressure::new(0.3e6 * yield_scale);
    let extensibility = 5.6e-11 * extens_scale; // Pa^-1 s^-1 = 0.2 MPa^-1 h^-1 (unverified)
    let psi_w = crate::membranes::water_potential(psi_s, turgor);

    let phi_const = extensibility * 0.2e6;
    let t_grow = 36_000.0; // ten hours
    let v_grow_analytic = lockhart_volume(
        v0,
        Pressure::new(0.5e6),
        yield_p,
        extensibility,
        Time::new(t_grow),
    );
    let mut v_grow = v0.value();
    let dt_g = 30.0;
    let steps_g = 1200;
    for _ in 0..steps_g {
        let f = |v: f64| v * lockhart_growth_rate(Pressure::new(0.5e6), yield_p, extensibility);
        let k1 = f(v_grow);
        let k2 = f(v_grow + 0.5 * dt_g * k1);
        let k3 = f(v_grow + 0.5 * dt_g * k2);
        let k4 = f(v_grow + dt_g * k3);
        v_grow += dt_g / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let rate_zero = lockhart_growth_rate(Pressure::new(0.25e6), yield_p, extensibility);
    let rate_prop = lockhart_growth_rate(Pressure::new(0.5e6), yield_p, extensibility);

    // Camera image of turgid plant cells: geometry and chlorophyll absorption come from the
    // model state (turgor pressure and cell thickness).
    let width = 64;
    let height = 64;
    let sun = xyz_of(|nm| planck(nm, 5772.0));
    let white = sun;
    // Chlorophyll-like absorption model (blue and red bands, green transmitted).
    let pigment = |nm: f64| {
        0.75 * (-((nm - 430.0) / 35.0).powi(2)).exp()
            + 0.55 * (-((nm - 665.0) / 30.0).powi(2)).exp()
    };
    let turgor_fraction = (turgor.value() / 0.6e6).clamp(0.15, 1.0);
    let cell_cols = 4usize;
    let cell_rows = 4usize;
    let cell_w = width / cell_cols;
    let cell_h = height / cell_rows;
    let mut xyz = Vec::with_capacity(width * height);
    let mut inside_count = 0usize;
    let mut thickness_levels: Vec<[f64; 3]> = Vec::new();
    for level in 0..=16 {
        let d = 0.25 + 1.2 * f64::from(level) / 16.0;
        thickness_levels.push(xyz_of(|nm| planck(nm, 5772.0) * (-pigment(nm) * d).exp()));
    }
    for row in 0..height {
        let cy = row % cell_h;
        let local_y = cy as f64 / cell_h as f64;
        let h_frac = 0.25 + 0.70 * turgor_fraction;
        let in_y_band = local_y >= 0.5 - 0.5 * h_frac && local_y <= 0.5 + 0.5 * h_frac;
        for col in 0..width {
            let cx = col % cell_w;
            let local_x = cx as f64 / cell_w as f64;
            let in_x_band = local_x > 0.08 && local_x < 0.92;
            if in_y_band && in_x_band {
                inside_count += 1;
                let d = 0.25 + 1.2 * h_frac;
                let level = ((d - 0.25) / 1.2 * 16.0).round().clamp(0.0, 16.0) as usize;
                xyz.push(thickness_levels[level]);
            } else {
                xyz.push(sun);
            }
        }
    }
    let image = LabImage::from_xyz_balanced(
        "plant_turgor",
        "膨圧で張った植物細胞の葉（葉緑素の吸収スペクトル模型、未照合）; 光は太陽光 (5772 K)、ホワイトバランス済み",
        width,
        height,
        &xyz,
        white,
    )?;
    // Read the image back: the fraction of pigment-absorbing (green-dominant, darkened)
    // pixels must equal the cell coverage computed from the turgor geometry.
    let green_pixels = image
        .pixels
        .iter()
        .filter(|p| p[1] > p[0] * 1.05 && p[1] > p[2] * 1.05 && (p[0] + p[1] + p[2]) < 2.7)
        .count();
    let readback_coverage = green_pixels as f64 / (width * height) as f64;
    let expected_coverage = inside_count as f64 / (width * height) as f64;

    let mut lockhart_series = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = f64::from(i) * 600.0;
        lockhart_series.push((
            t,
            lockhart_volume(
                v0,
                Pressure::new(0.5e6),
                yield_p,
                extensibility,
                Time::new(t),
            )
            .value(),
        ));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "cell_volume",
                "time (s)",
                "V (m^3)",
                volume_path.clone(),
            ),
            Series::new(
                "lockhart_growth",
                "time (s)",
                "V (m^3)",
                lockhart_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "van 't Hoff osmotic pressure of 0.3 osmol/L at 310.15 K (Pa)",
                T_009,
                (Evidence::Analytic, "Π = i c R T = 773.6 kPa (PH-14-009 card)"),
                pi_in.value(),
                773.6e3,
                1.0e-3,
            ),
            Check::absolute(
                "osmotic flux at Δπ = ΔP = 0 (m s^-1)",
                T_009,
                (Evidence::Invariant, "no driving force gives no water flux"),
                flux_zero.value(),
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "volume ODE numerical solution vs analytic exponential (m^3)",
                T_009,
                (Evidence::Analytic, "dV/dt=A Lp(σΔπ-(V-V0)/C) -> exponential with tau=C/(A Lp)"),
                last.1,
                v_analytic,
                1.0e-5,
            ),
            Check::relative(
                "final volume approaches equilibrium V0 + C σ Δπ (m^3)",
                T_009,
                (Evidence::Analytic, "equilibrium condition σΔπ = ΔP"),
                last.1,
                v_eq_expected,
                1.0e-2,
            ),
            Check::relative(
                "solute potential of 100 mol m^-3 at 298.15 K (Pa)",
                T_062,
                (Evidence::Analytic, "ψ_s = -cRT = -2.479e5 Pa (PH-14-062 card)"),
                psi_s.value(),
                -2.479e5,
                1.0e-3,
            ),
            Check::absolute(
                "Lockhart growth rate at P <= Y (s^-1)",
                T_062,
                (Evidence::Analytic, "Lockhart branch: dV/dt/V = 0 for P <= Y"),
                rate_zero,
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "Lockhart rate at P - Y = 0.2 MPa (s^-1)",
                T_062,
                (Evidence::Analytic, "dV/dt/V = φ (P - Y)"),
                rate_prop,
                phi_const,
                1.0e-12,
            ),
            Check::relative(
                "Lockhart ODE growth vs analytic exponential (m^3)",
                T_062,
                (Evidence::Analytic, "V(t)=V0 exp(φ(P-Y)t) at constant P"),
                v_grow,
                v_grow_analytic.value(),
                1.0e-5,
            ),
            Check::absolute(
                "image cell coverage read back from pixels vs model geometry (1)",
                T_062,
                (Evidence::Analytic, "pixels classified as chlorophyll-absorbing must match the cell area fraction computed from turgor"),
                readback_coverage,
                expected_coverage,
                0.03,
            ),
            Check::absolute(
                "water potential ψ_w = ψ_s + P at turgor equilibrium with pure water (Pa)",
                T_062,
                (Evidence::Invariant, "water equilibrium across the membrane requires ψ_w = 0 when outside is pure water"),
                psi_w.value(),
                0.0,
                1.0e-6,
            ),
        ],
        warnings: vec![
            "Lp, compliance, extensibility and turgor are lab model values from the PH-14-009/062 cards (未照合)".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-043, 044, 045: vesicle transport, endocytosis, exocytosis
// ---------------------------------------------------------------------------

fn vesicles(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_043: &[&str] = &["PH-14-043"];
    const T_044: &[&str] = &["PH-14-044"];
    const T_045: &[&str] = &["PH-14-045"];
    let speed_scale = p.si_value("bio.transport.active_speed.scale")?;
    let kappa_scale = p.si_value("bio.endocytosis.bending_rigidity.scale")?;
    let tension_scale = p.si_value("bio.endocytosis.tension.scale")?;
    let k_half_scale = p.si_value("bio.exocytosis.half_saturation.scale")?;
    let k_b = p.si_value("const.k_B")?;

    // PH-14-043: Stokes-Einstein and active run length.
    let radius = Length::new(50.0e-9);
    let eta = 1.0e-3;
    let temp = Temperature::new(300.0);
    let diffusion = stokes_einstein_diffusion(radius, eta, temp, k_b);
    let speed = Velocity::new(0.8e-6 * speed_scale);
    let k_off = 0.5;
    let run_length = mean_run_length(speed, k_off);

    // 3D Brownian Monte Carlo of free vesicles vs <x^2> = 6 D t.
    let rng = Rng::new(0x0430_0017, 43);
    let dt = 0.02; // s
    let steps = 400;
    let trials = 256u32;
    let mut msd = vec![0.0_f64; steps + 1];
    let sigma = (2.0 * diffusion * dt).sqrt();
    for trial in 0..trials {
        let (mut x, mut y, mut z) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (step, acc) in msd.iter_mut().enumerate().skip(1) {
            let s = step as u32 - 1;
            let mut gauss = [0.0_f64; 3];
            for (d, g) in gauss.iter_mut().enumerate() {
                let u1 = rng.uniform_f64(trial, s, (d as u32) * 2 + 1).max(1.0e-12);
                let u2 = rng.uniform_f64(trial, s, (d as u32) * 2 + 2);
                *g = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
            }
            x += sigma * gauss[0];
            y += sigma * gauss[1];
            z += sigma * gauss[2];
            *acc += (x * x + y * y + z * z) / trials as f64;
        }
    }
    let t_msd = Time::new(dt * steps as f64);
    let msd_analytic = msd_3d(diffusion, t_msd);
    let msd_measured = *msd.last().unwrap_or(&0.0);

    // PH-14-044: Helfrich bending energy and membrane tension.
    let kbt = k_b * temp.value();
    let kappa = Energy::new(20.0 * kbt * kappa_scale);
    let e_bend = sphere_bending_energy(kappa);
    let e_bend_expected_kbt = 8.0 * PI * 20.0 * kappa_scale;
    let sigma = SurfaceTension::new(1.0e-5 * tension_scale);
    let vesicle_r = Length::new(50.0e-9);
    let e_tension = tension_energy(sigma, vesicle_r);
    let mesh_factor = mesh_sphere_bending_factor(3);
    let mesh_error = |level| (mesh_sphere_bending_factor(level) - 8.0 * PI).abs();
    let mesh_order = (mesh_error(2) / mesh_error(3)).ln() / 4.0_f64.ln();
    let kappa_double = sphere_bending_energy(kappa * 2.0);

    // PH-14-045: Hill release and two-state Markov vesicle.
    let k_half = MolarConcentration::new(10.0 * k_half_scale);
    let p_half = hill_release(k_half, k_half, 4.0);
    let p_5 = hill_release(MolarConcentration::new(5.0), k_half, 4.0);
    let p_20 = hill_release(MolarConcentration::new(20.0), k_half, 4.0);
    let mut release_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let c = 30.0 * f64::from(i) / 40.0;
        release_curve.push((c, hill_release(MolarConcentration::new(c), k_half, 4.0)));
    }
    let k_f = 4.0;
    let k_r = 1.0;
    let p_markov = markov_release_probability(k_f, k_r);
    let mut p_ode = 0.0;
    let dt_m = 0.000_5;
    let steps_m = 10_000; // 25 time constants
    for _ in 0..steps_m {
        let f = |q: f64| k_f * (1.0 - q) - k_r * q;
        let k1 = f(p_ode);
        let k2 = f(p_ode + 0.5 * dt_m * k1);
        let k3 = f(p_ode + 0.5 * dt_m * k2);
        let k4 = f(p_ode + dt_m * k3);
        p_ode += dt_m / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    // Vesicle number conservation under release.
    let initial_pool = 100.0_f64;
    let mut pool = initial_pool;
    let mut released = 0.0;
    let mut release_path = Vec::with_capacity(201);
    let p_fuse = p_5.max(0.02);
    for i in 0..=200 {
        if i % 5 == 0 {
            release_path.push((i as f64 * 0.001, released));
        }
        let d_released = p_fuse * pool * 0.001;
        pool -= d_released;
        released += d_released;
    }
    let conservation = (pool + released - initial_pool).abs();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "motor_displacement",
                "time (s)",
                "distance carried along a microtubule (m)",
                (0..=20)
                    .map(|i| {
                        let t = f64::from(i) * 0.1;
                        // Mean of an exponentially distributed run stopped at 1 / k_off.
                        (t, run_length.value() * (1.0 - (-k_off * t).exp()))
                    })
                    .collect(),
            ),
            Series::new(
                "endocytosis_cost",
                "vesicle radius (m)",
                "bending plus tension energy (J)",
                (1..=20)
                    .map(|i| {
                        let r = Length::new(f64::from(i) * 1.0e-8);
                        (r.value(), e_bend.value() + tension_energy(sigma, r).value())
                    })
                    .collect(),
            ),
            Series::new(
                "msd",
                "time (s)",
                "<r^2> (um^2)",
                msd.iter()
                    .enumerate()
                    .map(|(i, m)| (i as f64 * dt, m * 1.0e12))
                    .collect(),
            ),
            Series::new("release_curve", "Ca2+ (uM)", "p_release (1)", release_curve),
            Series::new("released", "time (s)", "released vesicles (1)", release_path),
        ],
        checks: vec![
            Check::relative(
                "Stokes-Einstein D of a 50 nm vesicle in water at 300 K (m^2 s^-1)",
                T_043,
                (Evidence::Analytic, "D = k_B T/(6πηr) = 4.39 um^2 s^-1 (PH-14-043 card)"),
                diffusion,
                4.39e-12,
                1.0e-2,
            ),
            Check::relative(
                "mean run length v/k_off at v = 0.8 um s^-1, k_off = 0.5 s^-1 (m)",
                T_043,
                (Evidence::Analytic, "ℓ = v/k_off = 1.6 um (PH-14-043 card)"),
                run_length.value(),
                1.6e-6,
                1.0e-9,
            ),
            Check::relative(
                "3D Brownian Monte Carlo MSD at t = 8 s vs 6 D t (m^2)",
                T_043,
                (Evidence::Analytic, "<r^2> = 6 D t; Monte Carlo with 256 trajectories"),
                msd_measured,
                msd_analytic,
                0.05,
            ),
            Check::relative(
                "Helfrich sphere bending energy at κ = 20 k_B T (k_B T)",
                T_044,
                (Evidence::Analytic, "E_b = 8πκ = 502.7 k_B T (PH-14-044 card)"),
                e_bend.value() / kbt,
                e_bend_expected_kbt,
                1.0e-9,
            ),
            Check::relative(
                "membrane tension energy σ 4π R^2 at 50 nm, 1e-5 N/m (k_B T)",
                T_044,
                (Evidence::Analytic, "E_t = σ 4π R^2 = 75.8 k_B T (PH-14-044 card)"),
                e_tension.value() / kbt,
                75.8,
                1.0e-2,
            ),
            Check::relative(
                "bending energy doubles when κ doubles (1)",
                T_044,
                (Evidence::Invariant, "E_b is linear in bending rigidity κ"),
                kappa_double.value() / e_bend.value(),
                2.0,
                1.0e-12,
            ),
            Check::absolute(
                "triangulated sphere bending factor vs 8π (1)",
                T_044,
                (Evidence::Convergence, "discrete cotangent curvature approaches 8π as the mesh is refined"),
                mesh_factor,
                8.0 * PI,
                0.25,
            ),
            Check::absolute(
                "observed order of the mesh bending energy under refinement",
                T_044,
                (Evidence::Convergence, "log4 of the error ratio of successive subdivisions; second order in the edge length"),
                mesh_order,
                1.0,
                0.15,
            ),
            Check::absolute(
                "Hill release probability at c = K (1)",
                T_045,
                (Evidence::Analytic, "c=K gives p = 1/2"),
                p_half,
                0.5,
                1.0e-12,
            ),
            Check::relative(
                "Hill release probability at 5 uM, K = 10 uM, n = 4 (1)",
                T_045,
                (Evidence::Analytic, "5^4/(10^4+5^4) = 0.0588 (PH-14-045 card)"),
                p_5,
                0.058_8,
                1.0e-2,
            ),
            Check::relative(
                "Hill release probability at 20 uM, K = 10 uM, n = 4 (1)",
                T_045,
                (Evidence::Analytic, "20^4/(10^4+20^4) = 0.9412 (PH-14-045 card)"),
                p_20,
                0.941_2,
                2.0e-3,
            ),
            Check::relative(
                "two-state Markov vesicle ODE vs analytic k_f/(k_f+k_r) (1)",
                T_045,
                (Evidence::Analytic, "dp/dt = k_f(1-p)-k_r p has steady k_f/(k_f+k_r)"),
                p_ode,
                p_markov,
                1.0e-6,
            ),
            Check::absolute(
                "vesicle number conservation pool + fused + released - initial (1)",
                T_045,
                (Evidence::Invariant, "vesicle counts are conserved by fusion and release"),
                conservation,
                0.0,
                1.0e-12,
            ),
        ],
        warnings: vec![
            "Vesicle radius, viscosity, k_off and rate constants are card/lab model values (未照合)".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-069: bioelectric field
// ---------------------------------------------------------------------------

fn bioelectric(p: &ParamSet) -> Result<LabOutput, LabError> {
    const T_069: &[&str] = &["PH-14-069"];
    let rate_scale = p.si_value("bio.electric.pulse_rate.scale")?;

    let rho = Resistivity::new(20.0); // ohm m (fresh water conductivity 0.05 S/m)
    let current = ElectricCurrent::new(1.0e-3); // A
    let distance = Length::new(0.05);
    let v_analytic = point_source_potential(rho, current, distance);

    // Random-walk Monte Carlo solution of the 3D Laplace equation between two spheres:
    // probability of hitting the inner radius before the outer one gives V(r)/V(r_inner).
    let r_inner = 0.010_f64;
    let r_outer = 0.100_f64;
    let r_probe = 0.030_f64;
    let rng = Rng::new(0x0690_0017, 69);
    let walks = 12_000u32;
    let skin = 1.0e-6_f64;
    let mut hits = 0u32;
    for walk in 0..walks {
        let mut r = r_probe;
        let mut count = 0u32;
        while r > r_inner + skin && r < r_outer - skin && count < 20_000 {
            // Walk on spheres: jump to a uniform point of the largest sphere inside the shell.
            let cos_t = 2.0 * rng.uniform_f64(walk, count, 2) - 1.0;
            let step = (r - r_inner).min(r_outer - r);
            r = (r * r + 2.0 * r * step * cos_t + step * step).sqrt();
            count += 1;
        }
        if r <= r_inner + skin {
            hits += 1;
        }
    }
    let p_hit_mc = hits as f64 / walks as f64;
    let v_ratio_mc = p_hit_mc;
    // Potential of the point source model, shifted to zero on the outer sphere.
    let v_of = |r: f64| point_source_potential(rho, current, Length::new(r)).value();
    let v_ratio_expected = (v_of(r_probe) - v_of(r_outer)) / (v_of(r_inner) - v_of(r_outer));

    // Current conservation: integrate radial current density over a sphere numerically.
    // The field is the numerical gradient of the potential; the closed surface is a cube, on which
    // neither the field nor its normal component is constant.
    let half = 0.05_f64;
    let cells = 80usize;
    let d = 2.0 * half / cells as f64;
    let mut flux_integral = 0.0;
    for a in 0..cells {
        for b in 0..cells {
            let at = |i: usize| -half + (i as f64 + 0.5) * d;
            let v = |z: f64| v_of((at(a).powi(2) + at(b).powi(2) + z * z).sqrt());
            let field = -(v(half + 1.0e-5) - v(half - 1.0e-5)) / 2.0e-5;
            flux_integral += 6.0 * field / rho.value() * d * d;
        }
    }
    let conservation_err = (flux_integral - current.value()).abs() / current.value();

    // Mirror source at an insulating plane.
    let h = Length::new(0.03);
    let v_mirror = mirror_source_potential(rho, current, h, h);
    let v_free = point_source_potential(rho, current, h);
    let mirror_factor = v_mirror.value() / v_free.value();

    // Pulse train over 2 s at base 2 Hz.
    let base_rate = 2.0 * rate_scale;
    let width_s = 0.05;
    let dt = 0.005;
    let steps = 400;
    let mut pulse_curve = Vec::with_capacity(steps);
    for i in 0..steps {
        let t = (i as f64 + 0.5) * dt;
        let phase = (t * base_rate).fract();
        let on = phase < width_s * base_rate;
        let v = if on { v_analytic.value() } else { 0.0 };
        pulse_curve.push((t, v * 1000.0));
    }
    let mut pulses = 0usize;
    let mut was_on = false;
    for &(_, v) in &pulse_curve {
        let on = v > 0.0;
        if on && !was_on {
            pulses += 1;
        }
        was_on = on;
    }

    // Diagnostic field in the x-y plane around the source.
    let width = 64;
    let height = 32;
    let mut field = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let px = ((x as f64 + 0.5) / width as f64 - 0.5) * 0.20;
            let py = ((y as f64 + 0.5) / height as f64 - 0.5) * 0.10;
            let r = (px * px + py * py).sqrt().max(0.004);
            let v = point_source_potential(rho, current, Length::new(r)).value();
            field.push(v.max(1e-30).log10());
        }
    }
    let image = LabImage::false_color(
        "bioelectric_field",
        "点電流源のまわりの電位（0.03..3.2 V の範囲を対数の偽色で表示、横 20 cm）",
        width,
        height,
        &field,
        (0.03_f64.log10(), 3.2_f64.log10()),
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("pulse_potential", "time (s)", "V (mV)", pulse_curve),
        ],
        checks: vec![
            Check::absolute(
                "point-source potential at r = 5 cm, rho = 20 ohm m, I = 1 mA (V)",
                T_069,
                (Evidence::Analytic, "V = ρ I/(4π r) = 20x1e-3/(4πx0.05) = 31.8 mV"),
                v_analytic.value(),
                0.031_83,
                1.0e-4,
            ),
            Check::relative(
                "Monte Carlo Laplace hitting probability vs analytic V(r)/V(r_in) (1)",
                T_069,
                (Evidence::Analytic, "harmonic measure between concentric spheres: (1/r-1/r_out)/(1/r_in-1/r_out)"),
                v_ratio_mc,
                v_ratio_expected,
                0.04,
            ),
            Check::absolute(
                "relative error of ∫ J·dA - I over a sphere (1)",
                T_069,
                (Evidence::Invariant, "Gauss: the current through a closed cube around the source equals I"),
                conservation_err,
                0.0,
                1.0e-4,
            ),
            Check::relative(
                "insulating-plane mirror potential doubles at the wall (1)",
                T_069,
                (Evidence::Analytic, "Neumann boundary at an insulating wall: image source same sign"),
                mirror_factor,
                2.0,
                1.0e-9,
            ),
            Check::relative(
                "pulse count in 2 s equals 2 s x pulse rate (1)",
                T_069,
                (Evidence::Analytic, "regular pulse train at rate 2 Hz x scale"),
                pulses as f64 / 2.0,
                base_rate,
                1.0e-9,
            ),
        ],
        warnings: vec![
            "Freshwater resistivity 20 ohm m and pulse current 1 mA are lab model inputs (PH-14-069 card: current is a scene input, 未照合)".to_string(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "bio.membranes.transport",
            title: "膜輸送：単純拡散・促進拡散・能動輸送",
            terms: &["PH-14-005", "PH-14-006", "PH-14-007", "PH-14-008"],
            params: &[
                "bio.membrane.permeability.scale",
                "bio.membrane.facilitated.transporter_density.scale",
                "bio.membrane.facilitated.km.scale",
                "bio.membrane.active.pump_density.scale",
            ],
            run: transport,
        },
        Lab {
            id: "bio.membranes.potential",
            title: "膜電位・活動電位・イオンチャネル",
            terms: &["PH-14-010", "PH-14-011", "PH-14-012"],
            params: &[
                "bio.membrane.potential.k_na_ratio",
                "bio.channel.gate_charge.scale",
                "bio.membrane.capacitance.scale",
            ],
            run: potential,
        },
        Lab {
            id: "bio.membranes.osmosis",
            title: "浸透・膨圧・植物細胞の張り",
            terms: &["PH-14-009", "PH-14-062"],
            params: &[
                "bio.osmosis.permeability.scale",
                "bio.osmosis.reflection_sigma",
                "bio.turgor.yield_threshold.scale",
                "bio.turgor.extensibility.scale",
            ],
            run: osmosis,
        },
        Lab {
            id: "bio.membranes.vesicles",
            title: "小胞輸送・エンドサイトーシス・エキソサイトーシス",
            terms: &["PH-14-043", "PH-14-044", "PH-14-045"],
            params: &[
                "bio.transport.active_speed.scale",
                "bio.endocytosis.bending_rigidity.scale",
                "bio.endocytosis.tension.scale",
                "bio.exocytosis.half_saturation.scale",
            ],
            run: vesicles,
        },
        Lab {
            id: "bio.membranes.bioelectric",
            title: "電気魚の電場（点電流源）",
            terms: &["PH-14-069"],
            params: &["bio.electric.pulse_rate.scale"],
            run: bioelectric,
        },
    ]
}
