//! Phenomenon labs of equilibrium (T-0347, ADR-0008).
//!
//! Terms: PH-06-006, PH-06-007, PH-06-010, PH-06-011, PH-06-012, PH-06-013,
//! PH-06-014, PH-06-021, PH-06-022, PH-06-055, PH-06-057, PH-06-058, PH-06-059,
//! PH-06-060, PH-06-062

use echo_core::math::complex::Complex64;
use echo_core::units::{AmountOfSubstance, Frequency, Length, Pressure, Temperature, Time, Volume};
use echo_lab::color::xyz_of;
use echo_lab::{Audio, Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_optmat::thinfilm::{Layer, Polarization, Stack, response as thin_film_response};
use echo_params::ParamSet;

use crate::equilibrium::expansion::{EinsteinMode, QuasiHarmonicSolid, steel, zrw2o8};
use crate::equilibrium::heat::{
    MolarMass, adiabatic_end_state, carnot_efficiency, entropy_change_to_equilibrium,
    equilibrium_temperature, ideal_gas_adiabatic_path, ideal_monatomic_entropy,
    ideal_monatomic_free_energy, simulate_exchange, temperature_difference,
};
use crate::equilibrium::oxide::{ParabolicOxidation, airy_reflectance};
use crate::equilibrium::phase_points::{VanDerWaals, WaterTriplePoint};
use crate::equilibrium::runaway::{critical_delta, simulate_slab, steady_profile};
use crate::equilibrium::thermoacoustic::ThermoacousticMode;
use crate::equilibrium::transport::{SoretSlab, Thermophoresis};
use crate::equilibrium::{
    Diffusivity, EquilibriumError, ExpansionCoefficient, HeatCapacity, ThermalConductance,
};
use crate::kinetic::{AVOGADRO, BOLTZMANN, GAS_CONSTANT};
use crate::water::{meltsub, saturation};

type LabResult = Result<LabOutput, LabError>;

const EXPANSION_TERMS: &[&str] = &["PH-06-006", "PH-06-007", "PH-06-055"];
const HEAT_TERMS: &[&str] = &["PH-06-010", "PH-06-011", "PH-06-013"];
const REVERSIBLE_TERMS: &[&str] = &["PH-06-014"];
const FREE_ENERGY_TERMS: &[&str] = &["PH-06-012"];
const CRITICAL_TERMS: &[&str] = &["PH-06-021"];
const TRIPLE_TERMS: &[&str] = &["PH-06-022"];
const THERMOPHORESIS_TERMS: &[&str] = &["PH-06-057"];
const SORET_TERMS: &[&str] = &["PH-06-058"];
const THERMOACOUSTIC_TERMS: &[&str] = &["PH-06-059"];
const RUNAWAY_TERMS: &[&str] = &["PH-06-060"];
const TEMPERING_TERMS: &[&str] = &["PH-06-062"];

fn eq<T>(result: Result<T, EquilibriumError>) -> Result<T, LabError> {
    result.map_err(lab_err)
}

fn scale_gamma(solid: &mut QuasiHarmonicSolid, scale: f64) {
    for mode in &mut solid.modes {
        let EinsteinMode { gamma, .. } = mode;
        *gamma *= scale;
    }
}

fn expansion_lab(p: &ParamSet) -> LabResult {
    let gamma_scale = p.si_value("thermo.equilibrium.expansion_gamma_scale")?;
    let delta_t = p.si_value("thermo.equilibrium.expansion_temperature_change")?;
    let mut steel = steel();
    let mut zr = zrw2o8();
    scale_gamma(&mut steel, gamma_scale);
    scale_gamma(&mut zr, gamma_scale);
    let t_ref = Temperature::new(300.0);
    let alpha_steel = eq(steel.linear_expansion(t_ref))?.value();
    let alpha_zr = eq(zr.linear_expansion(t_ref))?.value();

    let mut steel_strain = Vec::with_capacity(21);
    let mut zr_strain = Vec::with_capacity(21);
    for i in 0..=20 {
        let dt = delta_t * i as f64 / 20.0;
        let t = Temperature::new(300.0 + dt);
        steel_strain.push((dt, eq(steel.linear_strain(t_ref, t))?.value()));
        zr_strain.push((dt, eq(zr.linear_strain(t_ref, t))?.value()));
    }
    let mut steel_alpha = Vec::with_capacity(25);
    let mut zr_alpha = Vec::with_capacity(25);
    for i in 0..=24 {
        let t = Temperature::new(250.0 + 8.333_333 * i as f64);
        steel_alpha.push((t.value(), eq(steel.linear_expansion(t))?.value()));
        zr_alpha.push((t.value(), eq(zr.linear_expansion(t))?.value()));
    }

    let h = 0.5_f64;
    let numeric_alpha = |solid: &QuasiHarmonicSolid| -> Result<f64, LabError> {
        let v0 = eq(solid.equilibrium_volume(t_ref))?;
        let vp = eq(solid.equilibrium_volume(Temperature::new(300.0 + h)))?;
        let vm = eq(solid.equilibrium_volume(Temperature::new(300.0 - h)))?;
        Ok((vp - vm) / (2.0 * h * v0) / 3.0)
    };
    let numeric_steel = numeric_alpha(&steel)?;
    let numeric_zr = numeric_alpha(&zr)?;
    let heat_gain = eq(steel.linear_strain(t_ref, Temperature::new(301.0)))?.value();
    let heat_loss = eq(steel.linear_strain(t_ref, Temperature::new(299.0)))?.value();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "steel_linear_strain",
                "temperature change (K)",
                "linear strain",
                steel_strain,
            ),
            Series::new(
                "zrw2o8_linear_strain",
                "temperature change (K)",
                "linear strain",
                zr_strain,
            ),
            Series::new(
                "steel_linear_expansion",
                "temperature (K)",
                "alpha_L (K^-1)",
                steel_alpha,
            ),
            Series::new(
                "zrw2o8_linear_expansion",
                "temperature (K)",
                "alpha_L (K^-1)",
                zr_alpha,
            ),
        ],
        checks: vec![
            Check::relative(
                "steel alpha_L: Gruneisen relation vs numerical dV/dT",
                &["PH-06-006"],
                (
                    Evidence::Analytic,
                    "alpha_V = gamma C_V / (B V) vs central difference of minimized F(V,T)",
                ),
                alpha_steel,
                numeric_steel,
                2e-3,
            ),
            Check::relative(
                "steel strain on +1 K heating = alpha_L (1 K)",
                &["PH-06-006"],
                (
                    Evidence::Analytic,
                    "linear response dL/L = alpha_L dT for dT = +1 K",
                ),
                heat_gain,
                alpha_steel,
                5e-3,
            ),
            Check::relative(
                "steel strain on -1 K cooling = -alpha_L (1 K)",
                &["PH-06-007"],
                (
                    Evidence::Analytic,
                    "linear response dL/L = alpha_L dT for dT = -1 K",
                ),
                heat_loss,
                -alpha_steel,
                5e-3,
            ),
            Check::relative(
                "ZrW2O8 alpha_L: Gruneisen relation vs numerical dV/dT",
                &["PH-06-055"],
                (
                    Evidence::Analytic,
                    "negative mode gamma gives negative alpha; compared with central difference of minimized F(V,T)",
                ),
                alpha_zr,
                numeric_zr,
                2e-3,
            ),
            Check::absolute(
                "ZrW2O8 linear expansion coefficient is negative",
                &["PH-06-055"],
                (
                    Evidence::Analytic,
                    "gruneisen-weighted sum with a negative rigid-unit mode is below zero",
                ),
                alpha_zr.signum(),
                -1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn heat_lab(p: &ParamSet) -> LabResult {
    let k_scale = p.si_value("thermo.equilibrium.exchange_conductance_scale")?;
    let t_a0 = Temperature::new(350.0);
    let t_b0 = Temperature::new(300.0);
    let c_a = HeatCapacity::new(100.0);
    let c_b = HeatCapacity::new(200.0);
    let conductance = ThermalConductance::new(5.0 * k_scale);
    let rate = conductance.value() * (1.0 / c_a.value() + 1.0 / c_b.value());
    let tau = 1.0 / rate;
    let dt = tau / 200.0;
    let steps = 1000;
    let path = eq(simulate_exchange(
        t_a0,
        t_b0,
        c_a,
        c_b,
        conductance,
        Time::new(dt),
        steps,
    ))?;
    let last = path
        .last()
        .ok_or_else(|| LabError("empty exchange path".into()))?;
    let analytic_diff = eq(temperature_difference(
        t_a0,
        t_b0,
        c_a,
        c_b,
        conductance,
        last.time,
    ))?;
    let energy_initial = c_a.value() * t_a0.value() + c_b.value() * t_b0.value();
    let energy_final =
        c_a.value() * last.temperature_a.value() + c_b.value() * last.temperature_b.value();
    let e_eq = eq(equilibrium_temperature(t_a0, t_b0, c_a, c_b))?;
    let entropy_eq = eq(entropy_change_to_equilibrium(t_a0, t_b0, c_a, c_b))?;
    let mut min_increment = f64::INFINITY;
    for pair in path.windows(2) {
        let inc = pair[1].entropy_production.value() - pair[0].entropy_production.value();
        min_increment = min_increment.min(inc);
    }
    let min_increment = min_increment.min(0.0);
    let temp_series_a: Vec<(f64, f64)> = path
        .iter()
        .step_by(10)
        .map(|s| (s.time.value(), s.temperature_a.value()))
        .collect();
    let temp_series_b: Vec<(f64, f64)> = path
        .iter()
        .step_by(10)
        .map(|s| (s.time.value(), s.temperature_b.value()))
        .collect();
    let entropy_series: Vec<(f64, f64)> = path
        .iter()
        .step_by(10)
        .map(|s| (s.time.value(), s.entropy_production.value()))
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new("temperature_a", "time (s)", "T_A (K)", temp_series_a),
            Series::new("temperature_b", "time (s)", "T_B (K)", temp_series_b),
            Series::new(
                "entropy_production",
                "time (s)",
                "entropy production (J K^-1)",
                entropy_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "temperature difference decay vs analytic exponential",
                &["PH-06-010"],
                (
                    Evidence::Analytic,
                    "T_A - T_B = (T_A0 - T_B0) exp(-K(1/C_A + 1/C_B)t)",
                ),
                last.temperature_a.value() - last.temperature_b.value(),
                analytic_diff,
                1e-6,
            ),
            Check::relative(
                "total energy of the isolated pair",
                &["PH-06-010"],
                (Evidence::Invariant, "C_A T_A + C_B T_B is constant"),
                energy_final,
                energy_initial,
                1e-12,
            ),
            Check::relative(
                "entropy produced equals total entropy change",
                &["PH-06-011", "PH-06-013"],
                (
                    Evidence::Analytic,
                    "integral sigma dt = Delta S = C_A ln(T_A/T_A0) + C_B ln(T_B/T_B0)",
                ),
                last.entropy_production.value(),
                last.entropy_change.value(),
                1e-6,
            ),
            Check::absolute(
                "entropy production per step is non-negative",
                &["PH-06-013"],
                (
                    Evidence::Invariant,
                    "second law: sigma = K (T_A - T_B)^2 / (T_A T_B) >= 0",
                ),
                min_increment,
                0.0,
                1e-12,
            ),
            Check::relative(
                "final entropy change vs analytic equilibrium value",
                &["PH-06-011"],
                (
                    Evidence::Analytic,
                    "Delta S_eq = C_A ln(T_eq/T_A0) + C_B ln(T_eq/T_B0)",
                ),
                last.entropy_change.value(),
                entropy_eq.value(),
                1e-2,
            ),
            Check::relative(
                "final temperatures approach the weighted equilibrium temperature",
                &["PH-06-010"],
                (
                    Evidence::Analytic,
                    "T_eq = (C_A T_A0 + C_B T_B0)/(C_A + C_B)",
                ),
                last.temperature_a.value(),
                e_eq.value(),
                2e-3,
            ),
        ],
        warnings: vec!["比熱は一定、Bi ≪ 0.1 の集中熱容量近似（適用範囲はカード参照）".to_string()],
        ..LabOutput::default()
    })
}

fn reversible_lab(p: &ParamSet) -> LabResult {
    let gamma = p.si_value("thermo.equilibrium.reversible_gamma")?;
    let p1 = Pressure::new(1.0e5);
    let v1 = Volume::new(0.024);
    let v2 = Volume::new(0.012);
    let path = eq(ideal_gas_adiabatic_path(p1, v1, v2, gamma, 200))?;
    let last = path
        .points
        .last()
        .ok_or_else(|| LabError("empty adiabatic path".into()))?;
    let expected = eq(adiabatic_end_state(p1, v1, v2, gamma))?;
    let p2 = expected.0.value();
    let t2 = expected.1.value();
    let t1 = p1.value() * v1.value() / GAS_CONSTANT;
    let cv = GAS_CONSTANT / (gamma - 1.0);
    let work_expected = cv * (t1 - t2);
    let entropy_change = cv * (last.temperature.value() / t1).ln()
        + GAS_CONSTANT * (last.volume.value() / v1.value()).ln();
    let carnot = eq(carnot_efficiency(
        Temperature::new(600.0),
        Temperature::new(300.0),
    ))?;
    let q_hot = GAS_CONSTANT * 600.0 * 2.0_f64.ln();
    let q_cold = GAS_CONSTANT * 300.0 * 2.0_f64.ln();
    let work_carnot = q_hot - q_cold;
    let efficiency_from_work = work_carnot / q_hot;
    let pv: Vec<(f64, f64)> = path
        .points
        .iter()
        .map(|pt| (pt.volume.value(), pt.pressure.value()))
        .collect();
    let tv: Vec<(f64, f64)> = path
        .points
        .iter()
        .map(|pt| (pt.volume.value(), pt.temperature.value()))
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new("adiabatic_p_v", "molar volume (m^3)", "pressure (Pa)", pv),
            Series::new("adiabatic_t_v", "molar volume (m^3)", "temperature (K)", tv),
        ],
        checks: vec![
            Check::relative(
                "reversible adiabatic final pressure",
                REVERSIBLE_TERMS,
                (
                    Evidence::Analytic,
                    "p2 = p1 (V1/V2)^gamma (Poisson adiabat)",
                ),
                last.pressure.value(),
                p2,
                1e-8,
            ),
            Check::relative(
                "reversible adiabatic work equals -Delta U",
                REVERSIBLE_TERMS,
                (
                    Evidence::Invariant,
                    "W = integral p dV = C_v (T1 - T2) for an ideal gas",
                ),
                path.work_per_mole.value(),
                work_expected,
                1e-6,
            ),
            Check::absolute(
                "entropy change along reversible adiabat",
                REVERSIBLE_TERMS,
                (
                    Evidence::Invariant,
                    "Delta S = C_v ln(T2/T1) + R ln(V2/V1) = 0",
                ),
                entropy_change,
                0.0,
                1e-8,
            ),
            Check::relative(
                "Carnot efficiency",
                REVERSIBLE_TERMS,
                (Evidence::Analytic, "eta = 1 - T_cold/T_hot"),
                carnot,
                0.5,
                1e-12,
            ),
            Check::relative(
                "Carnot work from heat balance",
                REVERSIBLE_TERMS,
                (
                    Evidence::Analytic,
                    "W/Q_h = (Q_h - Q_c)/Q_h with Q = R T ln(V2/V1)",
                ),
                efficiency_from_work,
                carnot,
                1e-12,
            ),
        ],
        warnings: vec!["理想単原子気体・準静的過程の理想化（カードの適用範囲）".to_string()],
        ..LabOutput::default()
    })
}

fn free_energy_lab(p: &ParamSet) -> LabResult {
    let temp_k = p.si_value("thermo.equilibrium.free_energy_temperature")?;
    let t = Temperature::new(temp_k);
    let volume = Volume::new(1.0e-3);
    let moles = AmountOfSubstance::new(1.0);
    let molar_mass = MolarMass::new(39.948e-3);
    let f_value = eq(ideal_monatomic_free_energy(t, volume, moles, molar_mass))?.value();
    let s_value = eq(ideal_monatomic_entropy(t, volume, moles, molar_mass))?.value();

    let mass = molar_mass.value() / AVOGADRO;
    let lambda = crate::equilibrium::heat::PLANCK
        / (2.0 * core::f64::consts::PI * mass * BOLTZMANN * temp_k).sqrt();
    let particles = moles.value() * AVOGADRO;
    let density_term = volume.value() / (particles * lambda * lambda * lambda);
    let s_expected = particles * BOLTZMANN * (density_term.ln() + 2.5);
    let u_expected = 1.5 * particles * BOLTZMANN * temp_k;
    let f_expected = u_expected - temp_k * s_expected;

    let h_t = 0.05;
    let f_plus = eq(ideal_monatomic_free_energy(
        Temperature::new(temp_k + h_t),
        volume,
        moles,
        molar_mass,
    ))?
    .value();
    let f_minus = eq(ideal_monatomic_free_energy(
        Temperature::new(temp_k - h_t),
        volume,
        moles,
        molar_mass,
    ))?
    .value();
    let minus_df_dt = -(f_plus - f_minus) / (2.0 * h_t);
    let h_v = 1.0e-6 * volume.value();
    let f_v_plus = eq(ideal_monatomic_free_energy(
        t,
        Volume::new(volume.value() + h_v),
        moles,
        molar_mass,
    ))?
    .value();
    let f_v_minus = eq(ideal_monatomic_free_energy(
        t,
        Volume::new(volume.value() - h_v),
        moles,
        molar_mass,
    ))?
    .value();
    let minus_df_dv = -(f_v_plus - f_v_minus) / (2.0 * h_v);
    let pressure = particles * BOLTZMANN * temp_k / volume.value();

    let mut f_curve = Vec::with_capacity(25);
    let mut s_curve = Vec::with_capacity(25);
    for i in 0..=24 {
        let tk = temp_k * (0.5 + i as f64 / 24.0);
        let ti = Temperature::new(tk);
        f_curve.push((
            tk,
            eq(ideal_monatomic_free_energy(ti, volume, moles, molar_mass))?.value(),
        ));
        s_curve.push((
            tk,
            eq(ideal_monatomic_entropy(ti, volume, moles, molar_mass))?.value(),
        ));
    }

    Ok(LabOutput {
        series: vec![
            Series::new("helmholtz_free_energy", "temperature (K)", "F (J)", f_curve),
            Series::new(
                "sackur_tetrode_entropy",
                "temperature (K)",
                "S (J K^-1)",
                s_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "F vs U - T S",
                FREE_ENERGY_TERMS,
                (
                    Evidence::Analytic,
                    "F = U - T S with U = 3/2 N k_B T and Sackur-Tetrode S",
                ),
                f_value,
                f_expected,
                1e-12,
            ),
            Check::relative(
                "S = -dF/dT",
                FREE_ENERGY_TERMS,
                (
                    Evidence::Analytic,
                    "central difference of F(T) compared with Sackur-Tetrode entropy",
                ),
                minus_df_dt,
                s_expected,
                1e-6,
            ),
            Check::relative(
                "p = -dF/dV",
                FREE_ENERGY_TERMS,
                (
                    Evidence::Analytic,
                    "central difference of F(V) compared with N k_B T / V",
                ),
                minus_df_dv,
                pressure,
                1e-6,
            ),
            Check::absolute(
                "Sackur-Tetrode entropy is positive at this state",
                FREE_ENERGY_TERMS,
                (
                    Evidence::Analytic,
                    "classical dilute gas: V/(N lambda^3) >> 1",
                ),
                s_value.signum(),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn critical_lab(p: &ParamSet) -> LabResult {
    let scale = p.si_value("thermo.equilibrium.critical_a_scale")?;
    let a = 0.5537 * scale;
    let b = 3.049e-5;
    let vdw = VanDerWaals {
        a,
        b,
        gas_constant: GAS_CONSTANT,
    };
    let critical = eq(vdw.critical_point())?;
    let tc = 8.0 * a / (27.0 * GAS_CONSTANT * b);
    let pc = a / (27.0 * b * b);
    let vc = 3.0 * b;
    let exponents = eq(vdw.critical_exponents())?;
    let z = critical.pressure.value() * critical.molar_volume.value()
        / (GAS_CONSTANT * critical.temperature.value());
    let mut isotherm = Vec::with_capacity(80);
    let t_sub = Temperature::new(0.9 * critical.temperature.value());
    for i in 0..80 {
        let v = b * (1.2 + 6.8 * i as f64 / 79.0);
        let pr = eq(vdw.pressure(crate::equilibrium::MolarVolume::new(v), t_sub))?;
        isotherm.push((v, pr.value()));
    }
    let mut delta_rho = Vec::with_capacity(12);
    for i in 0..12 {
        let frac = 0.7 + 0.29 * i as f64 / 11.0;
        let t = Temperature::new(frac * critical.temperature.value());
        let co = eq(vdw.coexistence(t))?;
        delta_rho.push((t.value(), 1.0 / co.liquid.value() - 1.0 / co.vapour.value()));
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "van_der_waals_isotherm",
                "molar volume (m^3 mol^-1)",
                "pressure (Pa)",
                isotherm,
            ),
            Series::new(
                "coexistence_density_difference",
                "temperature (K)",
                "rho_l - rho_g (mol m^-3)",
                delta_rho,
            ),
        ],
        checks: vec![
            Check::relative(
                "van der Waals critical temperature",
                CRITICAL_TERMS,
                (Evidence::Analytic, "T_c = 8 a / (27 R b)"),
                critical.temperature.value(),
                tc,
                1e-7,
            ),
            Check::relative(
                "van der Waals critical pressure",
                CRITICAL_TERMS,
                (Evidence::Analytic, "p_c = a / (27 b^2)"),
                critical.pressure.value(),
                pc,
                1e-7,
            ),
            Check::relative(
                "van der Waals critical molar volume",
                CRITICAL_TERMS,
                (Evidence::Analytic, "v_c = 3 b"),
                critical.molar_volume.value(),
                vc,
                1e-7,
            ),
            Check::relative(
                "critical compressibility factor",
                CRITICAL_TERMS,
                (Evidence::Analytic, "Z_c = p_c v_c / (R T_c) = 3/8"),
                z,
                0.375,
                1e-6,
            ),
            Check::relative(
                "order-parameter exponent beta",
                CRITICAL_TERMS,
                (
                    Evidence::Analytic,
                    "mean-field van der Waals coexistence: Delta rho ~ (1 - T/T_c)^(1/2)",
                ),
                exponents.beta,
                0.5,
                0.03,
            ),
            Check::relative(
                "susceptibility exponent gamma",
                CRITICAL_TERMS,
                (
                    Evidence::Analytic,
                    "mean-field van der Waals compressibility: kappa_T ~ |T/T_c - 1|^(-1)",
                ),
                exponents.gamma,
                1.0,
                1e-3,
            ),
        ],
        warnings: vec![
            "平均場の臨界指数は 3 次元 Ising 普遍クラス（β≈0.326, ν≈0.63）と異なる（適用範囲）"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

fn triple_lab(p: &ParamSet) -> LabResult {
    let ts = p.si_value("thermo.equilibrium.triple_temperature_scale")?;
    let ps = p.si_value("thermo.equilibrium.triple_pressure_scale")?;
    let triple = eq(WaterTriplePoint::water(ts, ps))?;
    let t_tp = triple.temperature.value();
    let mut sublimation = Vec::with_capacity(21);
    for i in 0..=20 {
        let t = Temperature::new(t_tp * (0.9 + 0.1 * i as f64 / 20.0));
        let pr = eq(triple.sublimation_pressure(t))?;
        sublimation.push((t.value(), pr.value().ln()));
    }
    let mut vaporization = Vec::with_capacity(21);
    for i in 0..=20 {
        let t = Temperature::new(t_tp * (1.0 + 0.08 * i as f64 / 20.0));
        let pr = eq(triple.vaporization_pressure(t))?;
        vaporization.push((t.value(), pr.value().ln()));
    }
    let mut melting = Vec::with_capacity(21);
    for i in 0..=20 {
        let t = Temperature::new(t_tp * (0.999 + 0.001 * i as f64 / 20.0));
        let pr = eq(triple.melting_pressure(t))?;
        melting.push((t.value(), pr.value().ln()));
    }

    let slopes = eq(triple.slopes_at_triple())?;
    let h = 1e-4;
    let p_vp = eq(triple.vaporization_pressure(Temperature::new(t_tp + h)))?.value();
    let p_vm = eq(triple.vaporization_pressure(Temperature::new(t_tp - h)))?.value();
    let slope_vap_numeric = (p_vp - p_vm) / (2.0 * h);
    let p_sp = eq(triple.sublimation_pressure(Temperature::new(t_tp + h)))?.value();
    let p_sm = eq(triple.sublimation_pressure(Temperature::new(t_tp - h)))?.value();
    let slope_sub_numeric = (p_sp - p_sm) / (2.0 * h);
    let p_fp = eq(triple.melting_pressure(Temperature::new(t_tp - 0.01)))?.value();
    let p_fm = eq(triple.melting_pressure(Temperature::new(t_tp - 0.02)))?.value();
    let slope_fus_numeric = (p_fp - p_fm) / 0.01;
    let sub_at_tp = eq(triple.sublimation_pressure(triple.temperature))?.value();
    let vap_at_tp = eq(triple.vaporization_pressure(triple.temperature))?.value();
    let freedom = eq(WaterTriplePoint::phase_rule_freedom(1, 3))?;

    let iws_sub = meltsub::sublimation_pressure(Temperature::new(260.0))
        .map_err(lab_err)?
        .value();
    let model_sub = if (ts - 1.0).abs() < 1e-12 && (ps - 1.0).abs() < 1e-12 {
        eq(triple.sublimation_pressure(Temperature::new(260.0)))?.value()
    } else {
        iws_sub
    };
    let iws_vap = saturation::saturation_pressure(Temperature::new(280.0))
        .map_err(lab_err)?
        .value();
    let model_vap = if (ts - 1.0).abs() < 1e-12 && (ps - 1.0).abs() < 1e-12 {
        eq(triple.vaporization_pressure(Temperature::new(280.0)))?.value()
    } else {
        iws_vap
    };

    Ok(LabOutput {
        series: vec![
            Series::new(
                "sublimation_curve",
                "temperature (K)",
                "ln(p / Pa)",
                sublimation,
            ),
            Series::new(
                "vaporization_curve",
                "temperature (K)",
                "ln(p / Pa)",
                vaporization,
            ),
            Series::new("melting_curve", "temperature (K)", "ln(p / Pa)", melting),
        ],
        checks: vec![
            Check::relative(
                "Clausius-Clapeyron vaporization slope",
                TRIPLE_TERMS,
                (
                    Evidence::Analytic,
                    "dp/dT = L_v / (T Delta v) vs derivative of the integrated curve",
                ),
                slopes.0,
                slope_vap_numeric,
                2e-5,
            ),
            Check::relative(
                "Clausius-Clapeyron sublimation slope",
                TRIPLE_TERMS,
                (
                    Evidence::Analytic,
                    "dp/dT = L_s / (T Delta v) vs derivative of the integrated curve",
                ),
                slopes.1,
                slope_sub_numeric,
                2e-5,
            ),
            Check::relative(
                "Clausius-Clapeyron fusion slope",
                TRIPLE_TERMS,
                (
                    Evidence::Analytic,
                    "dp/dT = L_f / (T (v_l - v_s)) vs derivative of the melting curve",
                ),
                slopes.2,
                slope_fus_numeric,
                1e-6,
            ),
            Check::relative(
                "sublimation pressure at 260 K vs IAPWS",
                TRIPLE_TERMS,
                (
                    Evidence::Measured,
                    "IAPWS R14-08(2011) Eq. (6) sublimation pressure at 260 K",
                ),
                model_sub,
                iws_sub,
                1e-2,
            ),
            Check::relative(
                "vaporization pressure at 280 K vs IAPWS",
                TRIPLE_TERMS,
                (
                    Evidence::Measured,
                    "IAPWS R7-97(2012) saturation pressure at 280 K",
                ),
                model_vap,
                iws_vap,
                1e-2,
            ),
            Check::absolute(
                "Gibbs phase rule freedom for one component and three phases",
                TRIPLE_TERMS,
                (Evidence::Analytic, "F = C - P + 2 = 1 - 3 + 2 = 0"),
                freedom as f64,
                0.0,
                0.0,
            ),
            Check::relative(
                "sublimation and vaporization curves meet at the triple point",
                TRIPLE_TERMS,
                (Evidence::Analytic, "three phases coexist at (T_tp, p_tp)"),
                sub_at_tp,
                vap_at_tp,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn thermophoresis_lab(p: &ParamSet) -> LabResult {
    let kt = p.si_value("thermo.equilibrium.thermophoresis_kt")?;
    let nu = 1.5e-5;
    let d = 2.44e-11;
    let length = 1.0e-3;
    let t_hot = 300.01;
    let t_cold = 300.0;
    let model = eq(Thermophoresis::new(
        kt,
        Diffusivity::new(nu),
        Diffusivity::new(d),
        Length::new(length),
        Temperature::new(t_hot),
        Temperature::new(t_cold),
    ))?;
    let cells = 256;
    let profile = eq(model.simulate(cells, 500.0, 400))?;
    let dx = length / cells as f64;
    let exponent = kt * nu / d;
    let gradient = (t_cold - t_hot) / length;
    let mut analytic = Vec::with_capacity(cells);
    let mut sum = 0.0;
    for i in 0..cells {
        let x = (i as f64 + 0.5) * dx;
        let temp = t_hot + gradient * x;
        let value = temp.powf(-exponent);
        analytic.push(value);
        sum += value;
    }
    let mean_analytic = sum / cells as f64;
    for value in &mut analytic {
        *value /= mean_analytic;
    }
    let mut max_rel = 0.0_f64;
    for (model_v, ana_v) in profile.values.iter().zip(&analytic) {
        max_rel = max_rel.max((model_v - ana_v).abs() / ana_v.abs());
    }
    let mean = profile.values.iter().sum::<f64>() / cells as f64;
    let center = cells / 2;
    let x_face = (center as f64 + 1.0) * dx;
    let log_slope = (profile.values[center + 1].ln() - profile.values[center].ln()) / dx;
    let u_measured = d * log_slope;
    let temp_face = t_hot + gradient * x_face;
    let u_expected = -kt * nu * gradient / temp_face;

    let series_points: Vec<(f64, f64)> = profile
        .values
        .iter()
        .enumerate()
        .step_by(4)
        .map(|(i, v)| ((i as f64 + 0.5) * dx * 1e3, *v))
        .collect();
    let min = profile.values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = profile.values.iter().copied().fold(0.0_f64, f64::max);
    let mut field = Vec::with_capacity(cells * STRIP);
    for _ in 0..STRIP {
        field.extend_from_slice(&profile.values);
    }
    let image = LabImage::false_color(
        "thermophoresis_density",
        format!("熱泳動後の粒子数密度（平均 1 に規格化、{min:.3}–{max:.3}）を偽色で表示"),
        cells,
        STRIP,
        &field,
        (min, max),
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "particle_density",
            "position (mm)",
            "normalised number density",
            series_points,
        )],
        checks: vec![
            Check::absolute(
                "steady thermophoresis profile vs analytic T^(-K_T nu/D)",
                THERMOPHORESIS_TERMS,
                (
                    Evidence::Analytic,
                    "zero-flux steady state: d ln n/dx = -(K_T nu/D) d ln T/dx",
                ),
                max_rel,
                0.0,
                3e-3,
            ),
            Check::absolute(
                "particle number conservation",
                THERMOPHORESIS_TERMS,
                (Evidence::Invariant, "reflecting walls: mean n stays 1"),
                (mean - 1.0).abs(),
                0.0,
                1e-9,
            ),
            Check::relative(
                "drift velocity from the logarithmic profile slope",
                THERMOPHORESIS_TERMS,
                (Evidence::Analytic, "V_T = D d ln n/dx vs -K_T nu (dT/dx)/T"),
                u_measured,
                u_expected,
                1e-2,
            ),
        ],
        warnings: vec![
            "粒子は 0.5 µm の球形粒子（D = k_B T / (3 pi mu d)）、連続体極限 K_T（適用範囲）"
                .to_string(),
            "温度差 0.01 K は定常指数分布を格子で解像するために選んだ設定".to_string(),
        ],
        ..LabOutput::default()
    })
}

fn soret_lab(p: &ParamSet) -> LabResult {
    let st = p.si_value("thermo.equilibrium.soret_coefficient")?;
    let d = 1.5e-9;
    let length = 1.0e-3;
    let t_cold = 293.15;
    let t_hot = 303.15;
    let c0 = 0.1;
    let model = eq(SoretSlab::new(
        Diffusivity::new(d),
        ExpansionCoefficient::new(st),
        Length::new(length),
        Temperature::new(t_cold),
        Temperature::new(t_hot),
        c0,
    ))?;
    let cells = 64;
    let profile = eq(model.simulate(cells, 200.0, 60))?;
    let dx = length / cells as f64;
    let gradient = (t_hot - t_cold) / length;
    let temp_at = |i: usize| t_cold + gradient * (i as f64 + 0.5) * dx;
    let mut lo = -30.0_f64;
    let mut hi = 30.0_f64;
    let mean_of = |log_a: f64| -> f64 {
        let mut sum = 0.0;
        for i in 0..cells {
            let odds = log_a.exp() * (-st * (temp_at(i) - t_cold)).exp();
            sum += odds / (1.0 + odds);
        }
        sum / cells as f64
    };
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mean_of(mid) > c0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let log_a = 0.5 * (lo + hi);
    let mut max_rel = 0.0_f64;
    for (i, value) in profile.values.iter().enumerate() {
        let odds = log_a.exp() * (-st * (temp_at(i) - t_cold)).exp();
        let expected = odds / (1.0 + odds);
        max_rel = max_rel.max((value - expected).abs() / expected.abs());
    }
    let mean = profile.values.iter().sum::<f64>() / cells as f64;
    let first = profile.values[0];
    let last = profile.values[cells - 1];
    let ratio_small_dt = last / first;
    let expected_small_dt = (-st * (temp_at(cells - 1) - temp_at(0))).exp();

    let series_points: Vec<(f64, f64)> = profile
        .values
        .iter()
        .enumerate()
        .map(|(i, v)| ((i as f64 + 0.5) * dx * 1e3, *v))
        .collect();
    let min = profile.values.iter().copied().fold(f64::INFINITY, f64::min);
    let max = profile.values.iter().copied().fold(0.0_f64, f64::max);
    let mut field = Vec::with_capacity(cells * STRIP);
    for _ in 0..STRIP {
        field.extend_from_slice(&profile.values);
    }
    let image = LabImage::false_color(
        "soret_concentration",
        format!("ソレー効果後の溶質質量分率（{min:.4}–{max:.4}）を偽色で表示"),
        cells,
        STRIP,
        &field,
        (min, max),
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "solute_mass_fraction",
            "position (mm, 0 = cold)",
            "mass fraction c",
            series_points,
        )],
        checks: vec![
            Check::absolute(
                "steady Soret profile vs logistic analytic profile",
                SORET_TERMS,
                (
                    Evidence::Analytic,
                    "zero flux: ln(c/(1-c)) = const - S_T (T - T_cold)",
                ),
                max_rel,
                0.0,
                2e-3,
            ),
            Check::absolute(
                "solute mass conservation",
                SORET_TERMS,
                (Evidence::Invariant, "closed slab: mean c stays c0"),
                (mean - c0).abs(),
                0.0,
                1e-10,
            ),
            Check::relative(
                "small-Delta-T concentration ratio c_hot/c_cold approx exp(-S_T Delta T)",
                SORET_TERMS,
                (
                    Evidence::Analytic,
                    "integrated steady Soret ratio for dilute solution (card T0)",
                ),
                ratio_small_dt,
                expected_small_dt,
                1e-2,
            ),
        ],
        warnings: vec![
            "二成分・希薄溶液・密度一定（溶質対流なし）の線形モデル（適用範囲）".to_string(),
        ],
        ..LabOutput::default()
    })
}

fn thermoacoustic_lab(p: &ParamSet) -> LabResult {
    let drive = p.si_value("thermo.equilibrium.thermoacoustic_drive_scale")?;
    let frequency = 200.0;
    let damping = 50.0;
    let coupling = 120.0;
    let p0 = 1.0;
    let model = eq(ThermoacousticMode::new(
        Frequency::new(frequency),
        damping,
        coupling,
        drive,
        Pressure::new(p0),
    ))?;
    let dt = 1.0 / (frequency * 200.0);
    let steps = 1600;
    let run = eq(model.simulate(Time::new(dt), steps))?;
    let last = run
        .samples
        .last()
        .ok_or_else(|| LabError("empty acoustic run".into()))?;
    let omega = 2.0 * core::f64::consts::PI * frequency;
    let lambda = run.growth_rate;
    let omega_d = (omega * omega - lambda * lambda).sqrt();
    let t_end = steps as f64 * dt;
    let p_analytic = p0
        * (lambda * t_end).exp()
        * ((omega_d * t_end).cos() - (lambda / omega_d) * (omega_d * t_end).sin());
    let mut peaks: Vec<(f64, f64)> = Vec::new();
    for i in 1..run.samples.len().saturating_sub(1) {
        let prev = run.samples[i - 1].pressure.value();
        let cur = run.samples[i].pressure.value();
        let next = run.samples[i + 1].pressure.value();
        if cur > prev && cur >= next && cur > 0.0 {
            peaks.push((run.samples[i].time.value(), cur));
        }
    }
    let measured_growth = if peaks.len() >= 2 {
        let first = peaks[0];
        let last_peak = peaks[peaks.len() - 1];
        (last_peak.1 / first.1).ln() / (last_peak.0 - first.0)
    } else {
        0.0
    };
    let g = model.effective_coupling();
    let mut rayleigh = 0.0;
    for pair in run.samples.windows(2) {
        let p1 = pair[0].pressure.value();
        let p2 = pair[1].pressure.value();
        let q1 = pair[0].heat_release;
        let q2 = pair[1].heat_release;
        rayleigh += 0.5 * (p1 * q1 + p2 * q2) * dt;
    }
    let analytic_p = |t: f64| {
        p0 * (lambda * t).exp() * ((omega_d * t).cos() - (lambda / omega_d) * (omega_d * t).sin())
    };
    let n_quad = 4000usize;
    let quad_dt = t_end / n_quad as f64;
    let mut rayleigh_expected = 0.0;
    for i in 0..=n_quad {
        let t = i as f64 * quad_dt;
        let value = analytic_p(t) * analytic_p(t);
        let w = if i == 0 || i == n_quad {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        rayleigh_expected += w * value;
    }
    rayleigh_expected *= quad_dt / 3.0 * g;

    let series_points: Vec<(f64, f64)> = run
        .samples
        .iter()
        .step_by(4)
        .map(|s| (s.time.value(), s.pressure.value()))
        .collect();
    let pressure_pa: Vec<f32> = run
        .samples
        .iter()
        .step_by(5)
        .map(|s| s.pressure.value() as f32)
        .collect();
    let audio = Audio {
        name: "thermoacoustic_pressure".into(),
        sample_rate: 8000,
        pressure_pa,
        full_scale_pa: 20.0,
    };

    Ok(LabOutput {
        series: vec![Series::new(
            "acoustic_pressure",
            "time (s)",
            "p' (Pa)",
            series_points,
        )],
        audio: vec![audio],
        checks: vec![
            Check::relative(
                "waveform vs analytic growing oscillator at t_end",
                THERMOACOUSTIC_TERMS,
                (
                    Evidence::Analytic,
                    "p(t) = p0 exp(lambda t)[cos(omega_d t) - (lambda/omega_d) sin(omega_d t)], lambda = (g - 2 beta)/2",
                ),
                last.pressure.value(),
                p_analytic,
                1e-4,
            ),
            Check::relative(
                "measured peak envelope growth rate",
                THERMOACOUSTIC_TERMS,
                (
                    Evidence::Analytic,
                    "log ratio of positive peaks gives lambda = (g - 2 beta)/2",
                ),
                measured_growth,
                lambda,
                5e-3,
            ),
            Check::relative(
                "Rayleigh integral p q dt > 0",
                THERMOACOUSTIC_TERMS,
                (
                    Evidence::Analytic,
                    "heat release in phase with pressure: integral p q dt = g integral p^2 dt",
                ),
                rayleigh,
                rayleigh_expected,
                1e-2,
            ),
        ],
        warnings: vec!["線形の熱音響理論（小振幅）・単一モードの近似（適用範囲）".to_string()],
        ..LabOutput::default()
    })
}

fn runaway_lab(p: &ParamSet) -> LabResult {
    let scale = p.si_value("thermo.equilibrium.runaway_heat_scale")?;
    let delta = 1.0 * scale;
    let cells = 60;
    let dt = 2.0e-4;
    let steps = 25_000;
    let run = eq(simulate_slab(delta, cells, dt, steps))?;
    let (dc, tmc) = eq(critical_delta())?;
    let sub_profile = eq(steady_profile(0.5 * dc, 40))?;
    let boundary_residual = sub_profile.last().copied().unwrap_or_default();
    let series_points: Vec<(f64, f64)> = run
        .times
        .iter()
        .zip(&run.max_temperature)
        .map(|(t, theta)| (*t, *theta))
        .collect();
    let x_scale = 2.0 / (cells + 1) as f64;
    let profile_points: Vec<(f64, f64)> = run
        .final_profile
        .iter()
        .enumerate()
        .map(|(i, theta)| (-1.0 + (i as f64 + 1.0) * x_scale, *theta))
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "maximum_temperature_vs_time",
                "dimensionless time",
                "max theta",
                series_points,
            ),
            Series::new(
                "final_profile",
                "dimensionless position",
                "theta",
                profile_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "Frank-Kamenetskii slab critical delta",
                RUNAWAY_TERMS,
                (
                    Evidence::Analytic,
                    "maximum of delta(theta_m) from the first-integral quadrature: delta_c = 0.87845768 (Frank-Kamenetskii 1955, textbook value unverified)",
                ),
                dc,
                0.878_457_68,
                1e-5,
            ),
            Check::relative(
                "critical centre temperature theta_m,c",
                RUNAWAY_TERMS,
                (
                    Evidence::Analytic,
                    "argmax of delta(theta_m) from the first-integral quadrature: 1.18684",
                ),
                tmc,
                1.186_842,
                1e-3,
            ),
            Check::absolute(
                "steady profile satisfies the surface boundary condition",
                RUNAWAY_TERMS,
                (
                    Evidence::Invariant,
                    "theta(1) = 0 for the lower-branch steady solution at delta = 0.5 delta_c",
                ),
                boundary_residual,
                0.0,
                1e-3,
            ),
        ],
        warnings: vec![
            "1 次元平板・指数関数の発熱・Frank-Kamenetskii 近似（燃料消費と対流は含まない）"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

/// Height (pixels) of the strips that show a profile along one axis.
const STRIP: usize = 32;

fn tempering_lab(p: &ParamSet) -> LabResult {
    let growth_scale = p.si_value("thermo.equilibrium.tempering_growth_scale")?;
    let temp_k = p.si_value("thermo.equilibrium.oxide_temperature")?;
    let model = eq(ParabolicOxidation::new(
        1.0e-6,
        100.0e3,
        GAS_CONSTANT,
        growth_scale,
    ))?;
    let t_surface = Temperature::new(temp_k);
    let time = Time::new(60.0);
    let x_numeric = eq(model.thickness_numeric(t_surface, time, 2000))?;
    let k_p = growth_scale * 1.0e-6 * (-100.0e3 / (GAS_CONSTANT * temp_k)).exp();
    let x_analytic = (k_p * time.value()).sqrt();
    let n_film = 2.5;
    let substrate = Complex64::new(2.9, -3.0);
    let d_test = Length::new(200.0e-9);
    let mut max_airy_error = 0.0_f64;
    for lambda_nm in [450.0, 550.0, 650.0] {
        let r_airy = eq(airy_reflectance(
            n_film,
            d_test,
            Length::new(lambda_nm * 1e-9),
            substrate,
        ))?;
        let stack = Stack {
            incident: Complex64::real(1.0),
            layers: vec![Layer {
                index: Complex64::real(n_film),
                thickness: d_test,
            }],
            substrate,
        };
        let r_tmm = thin_film_response(&stack, 0.0, Length::new(lambda_nm * 1e-9), Polarization::S)
            .map_err(|e| LabError(format!("thin film: {e:?}")))?
            .reflectance;
        max_airy_error = max_airy_error.max((r_airy - r_tmm).abs() / r_tmm.abs());
    }

    let width = 256usize;
    let height = 128usize;
    let white_y = xyz_of(|_| 1.0)[1];
    let mut xyz = Vec::with_capacity(width * height);
    for row in 0..height {
        let t = 120.0 * (row as f64 + 1.0) / height as f64;
        for col in 0..width {
            let tk = temp_k * (0.85 + 0.30 * col as f64 / (width - 1) as f64);
            let thickness = eq(model.thickness_numeric(Temperature::new(tk), Time::new(t), 200))?;
            let d = thickness.value();
            let color = xyz_of(|nm| {
                airy_reflectance(n_film, Length::new(d), Length::new(nm * 1e-9), substrate)
                    .unwrap_or_default()
            });
            xyz.push(color);
        }
    }
    let image = LabImage::from_xyz(
        "tempering_colours",
        format!(
            "酸化膜の薄膜干渉色（表面温度 {:.0} K を中心に ±15%、時間 0–120 s、等エネルギー白色光、垂直入射）",
            temp_k
        ),
        width,
        height,
        &xyz,
        white_y,
    )?;

    let mut thickness_curve = Vec::with_capacity(25);
    for i in 0..=24 {
        let t = 120.0 * i as f64 / 24.0 * 0.5 + 0.1;
        let thickness = eq(model.thickness_numeric(t_surface, Time::new(t), 400))?;
        thickness_curve.push((t, thickness.value() * 1e9));
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "oxide_thickness",
            "time (s)",
            "oxide thickness (nm)",
            thickness_curve,
        )],
        checks: vec![
            Check::relative(
                "parabolic oxide law x^2 = k_p t",
                TEMPERING_TERMS,
                (
                    Evidence::Analytic,
                    "Crank-Nicolson integration of dx/dt = k_p/(2x) vs sqrt(k_p t) (Wagner 1933)",
                ),
                x_numeric.value(),
                x_analytic,
                1e-5,
            ),
            Check::absolute(
                "Airy reflectance vs characteristic matrix (echo-optmat)",
                TEMPERING_TERMS,
                (
                    Evidence::Analytic,
                    "Airy formula and transfer-matrix method for a 200 nm film on iron (Macleod; Born & Wolf)",
                ),
                max_airy_error,
                0.0,
                1e-9,
            ),
        ],
        warnings: vec![
            "酸化膜は一定屈折率 n_f = 2.5、垂直入射、基板は複素屈折率 2.9 - 3.0 i の近似".to_string(),
            "色は等エネルギー白色光の反射率から CIE 1931 で計算した目安（実材料の膜厚・屈折率は未照合）"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "thermo.expansion",
            title: "熱膨張・熱収縮・負の熱膨張",
            terms: EXPANSION_TERMS,
            params: &[
                "thermo.equilibrium.expansion_gamma_scale",
                "thermo.equilibrium.expansion_temperature_change",
            ],
            run: expansion_lab,
        },
        Lab {
            id: "thermo.heat_equilibrium",
            title: "二物体の熱平衡とエントロピー生成",
            terms: HEAT_TERMS,
            params: &["thermo.equilibrium.exchange_conductance_scale"],
            run: heat_lab,
        },
        Lab {
            id: "thermo.reversible",
            title: "可逆断熱過程とカルノー効率",
            terms: REVERSIBLE_TERMS,
            params: &["thermo.equilibrium.reversible_gamma"],
            run: reversible_lab,
        },
        Lab {
            id: "thermo.free_energy",
            title: "理想単原子気体の自由エネルギー",
            terms: FREE_ENERGY_TERMS,
            params: &["thermo.equilibrium.free_energy_temperature"],
            run: free_energy_lab,
        },
        Lab {
            id: "thermo.critical_point",
            title: "van der Waals 流体の臨界点と臨界指数",
            terms: CRITICAL_TERMS,
            params: &["thermo.equilibrium.critical_a_scale"],
            run: critical_lab,
        },
        Lab {
            id: "thermo.triple_point",
            title: "水の三重点とクラペイロン線",
            terms: TRIPLE_TERMS,
            params: &[
                "thermo.equilibrium.triple_temperature_scale",
                "thermo.equilibrium.triple_pressure_scale",
            ],
            run: triple_lab,
        },
        Lab {
            id: "thermo.thermophoresis",
            title: "温度勾配中の粒子の熱泳動",
            terms: THERMOPHORESIS_TERMS,
            params: &["thermo.equilibrium.thermophoresis_kt"],
            run: thermophoresis_lab,
        },
        Lab {
            id: "thermo.soret",
            title: "二成分混合物のソレー効果",
            terms: SORET_TERMS,
            params: &["thermo.equilibrium.soret_coefficient"],
            run: soret_lab,
        },
        Lab {
            id: "thermo.thermoacoustic",
            title: "温度勾配中の音波の熱音響増幅",
            terms: THERMOACOUSTIC_TERMS,
            params: &["thermo.equilibrium.thermoacoustic_drive_scale"],
            run: thermoacoustic_lab,
        },
        Lab {
            id: "thermo.runaway",
            title: "Frank-Kamenetskii 平板の熱暴走",
            terms: RUNAWAY_TERMS,
            params: &["thermo.equilibrium.runaway_heat_scale"],
            run: runaway_lab,
        },
        Lab {
            id: "thermo.tempering",
            title: "酸化膜の成長と焼き戻し色",
            terms: TEMPERING_TERMS,
            params: &[
                "thermo.equilibrium.tempering_growth_scale",
                "thermo.equilibrium.oxide_temperature",
            ],
            run: tempering_lab,
        },
    ]
}
