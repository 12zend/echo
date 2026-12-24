//! Labs of T-0352: superconductivity, electromagnetic radiation, shielding and loss,
//! magnetic domains, spin waves and electrorheological fluids.
//!
//! Terms: PH-07-010, PH-07-024, PH-07-027, PH-07-029, PH-07-030, PH-07-059,
//! PH-07-060, PH-07-061, PH-07-062, PH-07-064, PH-07-070

use echo_core::units::{
    Acceleration, Area, ElectricCharge, ElectricCurrent, Energy, Frequency, Length, Pressure,
    Temperature, Time, Velocity,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::magnetic_media::domains;
use crate::magnetic_media::em_waves;
use crate::magnetic_media::radiation;
use crate::magnetic_media::rheology;
use crate::magnetic_media::spin_wave;
use crate::magnetic_media::superconductivity;
use crate::magnetic_media::{
    AnisotropyConstant, Capacitance, ElectricalConductivity, ExchangeStiffness,
    MagneticFieldStrength, MagneticFluxDensity, MagneticMediaError, Resistance,
    SaturationMagnetization, Viscosity,
};
use crate::plasma::NumberDensity;
use crate::plasma::constants::{
    ELECTRON_MASS, ELEMENTARY_CHARGE, EPSILON_0, MU_0, PLANCK, SPEED_OF_LIGHT,
};

const P_SC_TEMP: &str = "em.superconductor.temperature";
const P_SC_NS_SCALE: &str = "em.superconductor.superfluid_density_scale";
const P_SC_PEN_SCALE: &str = "em.superconductor.penetration_scale";
const P_SC_TC_SCALE: &str = "em.superconductor.tc_scale";
const P_JJ_IC_SCALE: &str = "em.josephson.critical_current_scale";
const P_JJ_C_SCALE: &str = "em.josephson.capacitance_scale";
const P_JJ_FREQ: &str = "em.josephson.frequency";

const P_RAD_ACC: &str = "em.radiation.acceleration";

const P_SH_SIGMA: &str = "em.shielding.conductivity";
const P_SH_THICK: &str = "em.shielding.thickness";
const P_SH_FREQ: &str = "em.shielding.frequency";
const P_SH_MUR: &str = "em.shielding.relative_permeability";
const P_ML_DMU: &str = "em.magnetic_loss.delta_mu";
const P_ML_TAU: &str = "em.magnetic_loss.relaxation_time";
const P_ML_H: &str = "em.magnetic_loss.field_amplitude";
const P_AB_ER: &str = "em.wave_absorption.permittivity_real";
const P_AB_EI: &str = "em.wave_absorption.permittivity_imag";
const P_AB_FREQ: &str = "em.wave_absorption.frequency";
const P_AB_THICK: &str = "em.wave_absorption.thickness";

const P_DOM_A: &str = "em.magnet.exchange_stiffness";
const P_DOM_K: &str = "em.magnet.anisotropy";
const P_DOM_A_SCALE: &str = "em.magnet.exchange_scale";
const P_DOM_K_SCALE: &str = "em.magnet.anisotropy_scale";
const P_DOM_PIN: &str = "em.magnet.pinning_density_scale";

const P_SW_A: &str = "em.magnetism.exchange_stiffness";
const P_SW_MS: &str = "em.magnetism.saturation_magnetization";
const P_SW_ALPHA: &str = "em.magnetism.damping";
const P_SW_ALPHA_SCALE: &str = "em.magnetism.damping_scale";
const P_SW_A_SCALE: &str = "em.magnetism.exchange_stiffness_scale";
const P_SW_B0: &str = "em.magnetism.bias_field";

const P_ER_SCALE: &str = "em.electrorheological.yield_scale";
const P_ER_PHI: &str = "em.electrorheological.volume_fraction";
const P_ER_FIELD: &str = "em.electrorheological.field";
const P_ER_EPS_P: &str = "em.electrorheological.particle_permittivity";
const P_ER_EPS_F: &str = "em.electrorheological.fluid_permittivity";
const P_ER_COEF: &str = "em.electrorheological.coefficient";
const P_MR_SCALE: &str = "em.magnetorheological.yield_scale";
const P_MR_PHI: &str = "em.magnetorheological.volume_fraction";
const P_MR_FIELD: &str = "em.magnetorheological.field";
const P_MR_MU_P: &str = "em.magnetorheological.particle_permeability";
const P_MR_MU_F: &str = "em.magnetorheological.fluid_permeability";
const P_MR_COEF: &str = "em.magnetorheological.coefficient";
const P_RH_GAP: &str = "em.rheology.half_gap";
const P_RH_ETA: &str = "em.rheology.base_viscosity";
const P_RH_TAUW: &str = "em.rheology.wall_stress";

fn lab_err(e: MagneticMediaError) -> LabError {
    LabError(e.to_string())
}

fn image_range(field: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &v in field {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !(lo.is_finite() && hi.is_finite()) {
        return (0.0, 1.0);
    }
    if hi - lo < 1e-30 {
        (lo - 1.0, hi + 1.0)
    } else {
        (lo, hi)
    }
}

// ---------------------------------------------------------------------------
// PH-07-010, PH-07-061, PH-07-062: superconductivity and Josephson effect
// ---------------------------------------------------------------------------

fn superconductivity_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term_current = &["PH-07-010"];
    let term_meissner = &["PH-07-061"];
    let term_jj = &["PH-07-062"];
    let temp = p.si_value(P_SC_TEMP)?;
    let ns_scale = p.get_f64(P_SC_NS_SCALE)?;
    let pen_scale = p.get_f64(P_SC_PEN_SCALE)?;
    let tc_scale = p.get_f64(P_SC_TC_SCALE)?;
    let ic_scale = p.get_f64(P_JJ_IC_SCALE)?;
    let c_scale = p.get_f64(P_JJ_C_SCALE)?;
    let frequency = p.si_value(P_JJ_FREQ)?;

    // Example material: n_s = 1e28 m^-3, T_c = 9.2 K (Nb), I_c = 1 mA, C = 1 pF.
    let ns_base = 1.0e28;
    let tc_base = 9.2;
    let ns = NumberDensity::new(ns_base * ns_scale);
    let lambda0 = superconductivity::london_penetration_depth(ns).map_err(lab_err)?;
    let lambda_scaled = Length::new(lambda0.value() * pen_scale);
    let lambda_t = superconductivity::penetration_depth_at_temperature(
        lambda_scaled,
        Temperature::new(temp),
        Temperature::new(tc_base * tc_scale),
    )
    .map_err(lab_err)?;

    let mut profile = Vec::with_capacity(61);
    for i in 0..=60 {
        let depth = Length::new(5.0 * lambda_t.value() * i as f64 / 60.0);
        let b =
            superconductivity::london_field_profile(MagneticFluxDensity::new(1.0), depth, lambda_t)
                .map_err(lab_err)?;
        profile.push((depth.value() * 1e9, b.value()));
    }

    let ic0 = ElectricCurrent::new(ic_scale * 1.0e-3);
    let phi0 = superconductivity::flux_quantum().value();
    let mut fraunhofer = Vec::with_capacity(81);
    for i in 0..=80 {
        let ratio = 3.2 * i as f64 / 80.0;
        let cur = superconductivity::fraunhofer_current(
            crate::magnetism::MagneticFlux::new(ratio * phi0),
            ic0,
        )
        .map_err(lab_err)?;
        fraunhofer.push((ratio, cur.value()));
    }

    let mut shapiro = Vec::with_capacity(6);
    for n in 0..=5i32 {
        let v = superconductivity::shapiro_step_voltage(Frequency::new(frequency), n)
            .map_err(lab_err)?;
        shapiro.push((f64::from(n), v.value() * 1e6));
    }

    // RCSJ trace with the example junction parameters.
    let rn = Resistance::new(1.0);
    let cap = Capacitance::new(c_scale * 1.0e-12);
    let beta_c = superconductivity::stewart_mccumber_beta(ic0, rn, cap).map_err(lab_err)?;
    let mut phi = 0.0_f64;
    let mut u = 0.0_f64;
    let mut rcsj = Vec::with_capacity(201);
    for i in 0..=200 {
        if i > 0 {
            let (nphi, nu) =
                superconductivity::rcsj_step(phi, u, 1.2, beta_c, 0.05).map_err(lab_err)?;
            phi = nphi;
            u = nu;
        }
        rcsj.push((i as f64 * 0.05, u));
    }

    // Diagnostic image of the screening profile over temperature and depth.
    const W: usize = 144;
    const H: usize = 144;
    let tc = tc_base * tc_scale;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        let tr = 0.1 + 0.8 * iy as f64 / (H - 1) as f64;
        let lam = superconductivity::penetration_depth_at_temperature(
            lambda_scaled,
            Temperature::new(tr * tc),
            Temperature::new(tc),
        )
        .map_err(lab_err)?;
        for ix in 0..W {
            let depth = Length::new(5.0 * lam.value() * ix as f64 / (W - 1) as f64);
            let b =
                superconductivity::london_field_profile(MagneticFluxDensity::new(1.0), depth, lam)
                    .map_err(lab_err)?;
            field_map[iy * W + ix] = b.value();
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "london_screening_map",
        format!("B/B0, T 0.1..0.9 T_c, depth 0..5 lambda(T), range {lo:.3}..{hi:.3}"),
        W,
        H,
        &field_map,
        (lo, hi),
    )?;

    // Independent analytic values.
    let lambda_expected =
        (ELECTRON_MASS / (MU_0 * 1.0e28 * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE)).sqrt();
    let profile_at_lambda =
        superconductivity::london_field_profile(MagneticFluxDensity::new(1.0), lambda0, lambda0)
            .map_err(lab_err)?
            .value();
    let half_lambda = superconductivity::london_penetration_depth(NumberDensity::new(0.5e28))
        .map_err(lab_err)?
        .value();
    let ratio_half = half_lambda / lambda0.value();

    let b0 = MagneticFluxDensity::new(1.0);
    let sphere = superconductivity::meissner_sphere_equator_field(b0)
        .map_err(lab_err)?
        .value();
    let inside_sc = superconductivity::field_inside_after_cooling(
        superconductivity::CoolingMode::Superconductor,
        b0,
    )
    .map_err(lab_err)?
    .value();
    let inside_pc = superconductivity::field_inside_after_cooling(
        superconductivity::CoolingMode::PerfectConductor,
        b0,
    )
    .map_err(lab_err)?
    .value();

    let v1 = superconductivity::shapiro_step_voltage(Frequency::new(1.0e10), 1)
        .map_err(lab_err)?
        .value();
    let v1_expected = PLANCK * 1.0e10 / (2.0 * ELEMENTARY_CHARGE);

    // Fraunhofer first-zero location by golden-section minimization of |I_c|.
    let mut lo_f = 0.8;
    let mut hi_f = 1.2;
    let gr = (5.0_f64.sqrt() - 1.0) / 2.0;
    let ic0_check = ElectricCurrent::new(1.0e-3);
    let evaluate = |ratio: f64| -> Result<f64, LabError> {
        Ok(superconductivity::fraunhofer_current(
            crate::magnetism::MagneticFlux::new(ratio * phi0),
            ic0_check,
        )
        .map_err(lab_err)?
        .value()
        .abs())
    };
    let mut c = hi_f - gr * (hi_f - lo_f);
    let mut d = lo_f + gr * (hi_f - lo_f);
    let mut fc = evaluate(c)?;
    let mut fd = evaluate(d)?;
    for _ in 0..70 {
        if fc < fd {
            hi_f = d;
            d = c;
            fd = fc;
            c = hi_f - gr * (hi_f - lo_f);
            fc = evaluate(c)?;
        } else {
            lo_f = c;
            c = d;
            fc = fd;
            d = lo_f + gr * (hi_f - lo_f);
            fd = evaluate(d)?;
        }
    }
    let zero_ratio = 0.5 * (lo_f + hi_f);

    let delta = Energy::new(1.40e-3 * ELEMENTARY_CHARGE);
    let ic_rn = superconductivity::ambegaokar_baratoff(delta, None)
        .map_err(lab_err)?
        .value();
    let ic_rn_expected = core::f64::consts::PI * delta.value() / (2.0 * ELEMENTARY_CHARGE);
    let beta_expected =
        2.0 * ELEMENTARY_CHARGE * 1.0e-3 * 1.0 * 1.0e-12 / (PLANCK / (2.0 * core::f64::consts::PI));
    let beta_check = superconductivity::stewart_mccumber_beta(
        ElectricCurrent::new(1.0e-3),
        Resistance::new(1.0),
        Capacitance::new(1.0e-12),
    )
    .map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("london_profile", "depth (nm)", "B/B0", profile),
            Series::new(
                "josephson_fraunhofer",
                "flux / Phi_0",
                "critical current (A)",
                fraunhofer,
            ),
            Series::new(
                "shapiro_steps",
                "step index n",
                "step voltage (uV)",
                shapiro,
            ),
            Series::new(
                "rcsj_trace",
                "normalized time s = omega_p t",
                "normalized voltage u",
                rcsj,
            ),
        ],
        checks: vec![
            Check::relative(
                "London penetration depth at n_s = 1e28 m^-3 (m)",
                term_current,
                (
                    Evidence::Analytic,
                    "lambda_L = sqrt(m_e / (mu_0 n_s e^2)) (card example 53.1 nm)",
                ),
                lambda0.value(),
                lambda_expected,
                1e-9,
            ),
            Check::relative(
                "London depth ratio for n_s / 2",
                term_current,
                (
                    Evidence::Analytic,
                    "lambda_L ~ n_s^{-1/2}; half density gives sqrt(2)",
                ),
                ratio_half,
                2.0_f64.sqrt(),
                1e-12,
            ),
            Check::relative(
                "London field profile at x = lambda_L (B/B0)",
                term_current,
                (
                    Evidence::Analytic,
                    "B(x)/B0 = exp(-x/lambda_L) = 1/e at x = lambda_L",
                ),
                profile_at_lambda,
                (-1.0_f64).exp(),
                1e-6,
            ),
            Check::relative(
                "Meissner sphere equator field / B0",
                term_meissner,
                (
                    Evidence::Analytic,
                    "perfectly diamagnetic sphere in a uniform field: equator B = 3/2 B0",
                ),
                sphere,
                1.5,
                1e-12,
            ),
            Check::absolute(
                "interior field after Meissner cooling (T)",
                term_meissner,
                (
                    Evidence::Invariant,
                    "Meissner state expels the interior field (B = 0)",
                ),
                inside_sc,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "interior field of a perfect conductor after cooling (T)",
                term_meissner,
                (
                    Evidence::Invariant,
                    "a perfect conductor traps the pre-existing uniform field",
                ),
                inside_pc,
                1.0,
                1e-12,
            ),
            Check::relative(
                "Shapiro step V1 at 10 GHz (V)",
                term_jj,
                (
                    Evidence::Analytic,
                    "V_n = n h f / (2 e); 10 GHz gives 20.68 uV",
                ),
                v1,
                v1_expected,
                1e-9,
            ),
            Check::relative(
                "Fraunhofer first-zero flux / Phi_0",
                term_jj,
                (
                    Evidence::Analytic,
                    "zeros of |sin(pi Phi/Phi_0)/(pi Phi/Phi_0)| at Phi = n Phi_0",
                ),
                zero_ratio,
                1.0,
                1e-5,
            ),
            Check::relative(
                "Ambegaokar-Baratoff I_c R_N (V)",
                term_jj,
                (
                    Evidence::Analytic,
                    "I_c R_N(0) = pi Delta / (2 e), Delta = 1.40 meV",
                ),
                ic_rn,
                ic_rn_expected,
                1e-9,
            ),
            Check::relative(
                "Stewart-McCumber beta_c at 1 mA, 1 ohm, 1 pF",
                term_jj,
                (Evidence::Analytic, "beta_c = 2 e I_c R_N^2 C / hbar"),
                beta_check,
                beta_expected,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-07-024: electromagnetic radiation
// ---------------------------------------------------------------------------

fn radiation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-07-024"];
    let accel = Acceleration::new(p.si_value(P_RAD_ACC)?);
    let charge = ElectricCharge::new(ELEMENTARY_CHARGE);

    let mut pattern = Vec::with_capacity(181);
    for i in 0..=180 {
        let theta = core::f64::consts::PI * i as f64 / 180.0;
        let y = radiation::angular_power_density(charge, accel, theta)
            .map_err(lab_err)?
            .value();
        pattern.push((theta, y));
    }

    const W: usize = 144;
    const H: usize = 144;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        let phi = 2.0 * core::f64::consts::PI * iy as f64 / H as f64;
        for ix in 0..W {
            let theta = core::f64::consts::PI * ix as f64 / (W - 1) as f64;
            let p_omega = radiation::angular_power_density(charge, accel, theta)
                .map_err(lab_err)?
                .value();
            field_map[iy * W + ix] = p_omega * theta.sin();
            let _ = phi;
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "dipole_radiation_pattern",
        format!(
            "dP/dOmega * sin(theta) (W sr^-1), theta 0..pi, phi 0..2pi, range {lo:.3e}..{hi:.3e}"
        ),
        W,
        H,
        &field_map,
        (lo, hi),
    )?;

    let p_e = radiation::larmor_power(charge, accel).map_err(lab_err)?;
    let p_expected = ELEMENTARY_CHARGE * ELEMENTARY_CHARGE * accel.value() * accel.value()
        / (6.0 * core::f64::consts::PI * EPSILON_0 * SPEED_OF_LIGHT.powi(3));

    let beta = 1.0e-3;
    let speed = Velocity::new(beta * SPEED_OF_LIGHT);
    let lienard = radiation::lienard_power(charge, speed, Acceleration::new(0.0), accel)
        .map_err(lab_err)?
        .value();

    // Independent Poynting-flux integration over a sphere of radius r.
    let mut poynting = 0.0;
    let radius = Length::new(1.0);
    let n_ang = 720usize;
    let dtheta = core::f64::consts::PI / n_ang as f64;
    for i in 0..=n_ang {
        let theta = i as f64 * dtheta;
        let e = radiation::radiation_electric_field(charge, accel, radius, theta)
            .map_err(lab_err)?
            .value();
        let s = EPSILON_0 * SPEED_OF_LIGHT * e * e;
        let weight = if i == 0 || i == n_ang {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        poynting += weight * s * theta.sin();
    }
    poynting *= 2.0 * core::f64::consts::PI * radius.value() * radius.value() * dtheta / 3.0;

    let radius2 = Length::new(2.0);
    let mut poynting2 = 0.0;
    for i in 0..=n_ang {
        let theta = i as f64 * dtheta;
        let e = radiation::radiation_electric_field(charge, accel, radius2, theta)
            .map_err(lab_err)?
            .value();
        let s = EPSILON_0 * SPEED_OF_LIGHT * e * e;
        let weight = if i == 0 || i == n_ang {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        poynting2 += weight * s * theta.sin();
    }
    poynting2 *= 2.0 * core::f64::consts::PI * radius2.value() * radius2.value() * dtheta / 3.0;

    let peak = pattern
        .get(90)
        .ok_or_else(|| LabError("missing theta = pi/2".into()))?
        .1;
    let peak_expected = 3.0 * p_expected / (8.0 * core::f64::consts::PI);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "dipole_pattern",
            "polar angle theta (rad)",
            "dP/dOmega (W sr^-1)",
            pattern,
        )],
        checks: vec![
            Check::relative(
                "Larmor power of an electron at a = 1e15 m s^-2 (W)",
                term,
                (
                    Evidence::Analytic,
                    "P = q^2 a^2 / (6 pi eps0 c^3); card example 5.71e-24 W",
                ),
                p_e.value(),
                p_expected,
                1e-4,
            ),
            Check::relative(
                "Lienard power in the non-relativistic limit (W)",
                term,
                (
                    Evidence::Analytic,
                    "Lienard formula at beta = 1e-3 differs from Larmor by O(beta^2)",
                ),
                lienard,
                p_expected,
                5e-6,
            ),
            Check::relative(
                "Poynting flux integrated over a sphere (W)",
                term,
                (
                    Evidence::Invariant,
                    "integral of eps0 c E_rad^2 over the sphere equals the Larmor power",
                ),
                poynting,
                p_expected,
                1e-6,
            ),
            Check::relative(
                "Poynting flux radius independence",
                term,
                (
                    Evidence::Invariant,
                    "flux through a closed sphere is radius independent",
                ),
                poynting2 / poynting,
                1.0,
                1e-6,
            ),
            Check::relative(
                "dipole pattern peak dP/dOmega at theta = pi/2 (W sr^-1)",
                term,
                (
                    Evidence::Analytic,
                    "dP/dOmega = 3 P sin^2(theta) / (8 pi), maximum at pi/2",
                ),
                peak,
                peak_expected,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-07-027, PH-07-029, PH-07-030: propagation, shielding, magnetic loss, absorption
// ---------------------------------------------------------------------------

fn propagation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term_shield = &["PH-07-027"];
    let term_loss = &["PH-07-029"];
    let term_absorb = &["PH-07-030"];
    let sigma = ElectricalConductivity::new(p.si_value(P_SH_SIGMA)?);
    let thick = Length::new(p.si_value(P_SH_THICK)?);
    let f_shield = Frequency::new(p.si_value(P_SH_FREQ)?);
    let mu_r = p.get_f64(P_SH_MUR)?;
    let delta_mu = p.get_f64(P_ML_DMU)?;
    let tau = Time::new(p.si_value(P_ML_TAU)?);
    let h_amp = MagneticFieldStrength::new(p.si_value(P_ML_H)?);
    let eps_r = p.get_f64(P_AB_ER)?;
    let eps_i = p.get_f64(P_AB_EI)?;
    let f_abs = Frequency::new(p.si_value(P_AB_FREQ)?);
    let thick_abs = Length::new(p.si_value(P_AB_THICK)?);

    let mut shield_exact = Vec::with_capacity(61);
    for i in 0..=60 {
        let f = f_shield.value() * 10.0_f64.powf(-1.0 + 2.0 * i as f64 / 60.0);
        let eps =
            em_waves::conductor_relative_permittivity(Frequency::new(f), sigma).map_err(lab_err)?;
        let resp =
            em_waves::slab_coefficients(Frequency::new(f), eps, mu_r, thick).map_err(lab_err)?;
        shield_exact.push((f, resp.shielding_db));
    }

    let mut shield_approx = Vec::with_capacity(61);
    for i in 0..=60 {
        let f = f_shield.value() * 10.0_f64.powf(-1.0 + 2.0 * i as f64 / 60.0);
        let skin = em_waves::skin_depth(Frequency::new(f), sigma, mu_r).map_err(lab_err)?;
        let a = em_waves::shielding_absorption_db(thick, skin).map_err(lab_err)?;
        let r =
            em_waves::shielding_reflection_db(Frequency::new(f), sigma, mu_r).map_err(lab_err)?;
        shield_approx.push((f, a + r));
    }

    // Diagnostic map: exact slab shielding SE over frequency and thickness.
    const W: usize = 144;
    const H: usize = 144;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        let t = thick.value() * (0.1 + 1.9 * iy as f64 / (H - 1) as f64);
        for ix in 0..W {
            let f = f_shield.value() * 10.0_f64.powf(-1.0 + 2.0 * ix as f64 / (W - 1) as f64);
            let eps = em_waves::conductor_relative_permittivity(Frequency::new(f), sigma)
                .map_err(lab_err)?;
            let resp = em_waves::slab_coefficients(Frequency::new(f), eps, mu_r, Length::new(t))
                .map_err(lab_err)?;
            field_map[iy * W + ix] = resp.shielding_db;
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "shielding_map",
        format!("exact slab shielding (dB), f 0.1..10 f0, t 0.1..2 t0, range {lo:.1}..{hi:.1}"),
        W,
        H,
        &field_map,
        (lo, hi),
    )?;

    let f_relax = 1.0 / (2.0 * core::f64::consts::PI * tau.value());
    let mut loss_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let f = f_relax * 10.0_f64.powf(-2.0 + 4.0 * i as f64 / 60.0);
        let (_, mu2) =
            em_waves::debye_permeability(Frequency::new(f), delta_mu, tau).map_err(lab_err)?;
        let loss =
            em_waves::magnetic_loss_density(Frequency::new(f), mu2, h_amp).map_err(lab_err)?;
        loss_curve.push((f, loss.value()));
    }

    let mut alpha_exact = Vec::with_capacity(61);
    let mut alpha_approx = Vec::with_capacity(61);
    for i in 0..=60 {
        let f = f_abs.value() * 10.0_f64.powf(-1.0 + 2.0 * i as f64 / 60.0);
        let (a, _) = em_waves::propagation_constants(Frequency::new(f), eps_r, eps_i, 1.0)
            .map_err(lab_err)?;
        let a2 =
            em_waves::low_loss_attenuation(Frequency::new(f), eps_r, eps_i).map_err(lab_err)?;
        alpha_exact.push((f, a.value()));
        alpha_approx.push((f, a2.value()));
    }

    let mut slab_trans = Vec::with_capacity(41);
    let eps_water = crate::circuits::complex::Complex::new(eps_r, -eps_i);
    for i in 0..=40 {
        let t = 2.0 * thick_abs.value() * i as f64 / 40.0;
        let resp =
            em_waves::slab_coefficients(f_abs, eps_water, 1.0, Length::new(t)).map_err(lab_err)?;
        slab_trans.push((t, resp.transmittance));
    }

    // Independent values for checks.
    let skin = em_waves::skin_depth(Frequency::new(1.0e6), sigma, 1.0).map_err(lab_err)?;
    let skin_expected = (2.0 / (2.0 * core::f64::consts::PI * 1.0e6 * MU_0 * 5.80e7)).sqrt();
    let a_check = em_waves::shielding_absorption_db(Length::new(1.0e-3), skin).map_err(lab_err)?;
    let a_expected = 20.0 / 10.0_f64.ln() * 1.0e-3 / skin_expected;
    let r_check =
        em_waves::shielding_reflection_db(Frequency::new(1.0e6), sigma, 1.0).map_err(lab_err)?;
    let z_w = (MU_0 / EPSILON_0).sqrt();
    let z_s = (2.0 * core::f64::consts::PI * 1.0e6 * MU_0 * 1.0 / 5.80e7).sqrt();
    let r_expected = 20.0 * (z_w / (4.0 * z_s)).log10();

    let eps_cu = em_waves::conductor_relative_permittivity(f_shield, sigma).map_err(lab_err)?;
    let slab_cu = em_waves::slab_coefficients(f_shield, eps_cu, mu_r, thick).map_err(lab_err)?;
    let skin_c = em_waves::skin_depth(f_shield, sigma, mu_r).map_err(lab_err)?;
    let a_c = em_waves::shielding_absorption_db(thick, skin_c).map_err(lab_err)?;
    let r_c = em_waves::shielding_reflection_db(f_shield, sigma, mu_r).map_err(lab_err)?;
    let slab_zero =
        em_waves::slab_coefficients(f_shield, eps_cu, mu_r, Length::new(0.0)).map_err(lab_err)?;

    let loss_example = em_waves::magnetic_loss_density(
        Frequency::new(1.0e6),
        100.0,
        MagneticFieldStrength::new(1.0),
    )
    .map_err(lab_err)?;
    let loss_expected = 0.5 * 2.0 * core::f64::consts::PI * 1.0e6 * MU_0 * 100.0;

    let (mu_p, mu_pp) =
        em_waves::debye_permeability(Frequency::new(1.0e6), 200.0, tau).map_err(lab_err)?;
    let n_time = 4096usize;
    let period = 1.0 / 1.0e6;
    let dt = period / n_time as f64;
    let mut integral = 0.0;
    for i in 0..n_time {
        let t0 = i as f64 * dt;
        let t1 = (i as f64 + 1.0) * dt;
        let b0 = em_waves::debye_flux_density_at(
            Frequency::new(1.0e6),
            mu_p,
            mu_pp,
            MagneticFieldStrength::new(1.0),
            Time::new(t0),
        )
        .map_err(lab_err)?
        .value();
        let b1 = em_waves::debye_flux_density_at(
            Frequency::new(1.0e6),
            mu_p,
            mu_pp,
            MagneticFieldStrength::new(1.0),
            Time::new(t1),
        )
        .map_err(lab_err)?
        .value();
        let tm = 0.5 * (t0 + t1);
        let h = (2.0 * core::f64::consts::PI * 1.0e6 * tm).cos();
        integral += h * (b1 - b0);
    }
    let loss_time = integral / period;
    let loss_phase = em_waves::magnetic_loss_density(
        Frequency::new(1.0e6),
        mu_pp,
        MagneticFieldStrength::new(1.0),
    )
    .map_err(lab_err)?
    .value();
    let peak_expected = 200.0 / 2.0;

    let f_ref = Frequency::new(2.45e9);
    let (alpha_w, _) = em_waves::propagation_constants(f_ref, 77.2, 9.20, 1.0).map_err(lab_err)?;
    // Independent direct algebra: alpha = k0 sqrt((sqrt(ep^2+ei^2) - ep)/2).
    let mag = (77.2_f64 * 77.2 + 9.20 * 9.20).sqrt();
    let alpha_expected =
        2.0 * core::f64::consts::PI * 2.45e9 / SPEED_OF_LIGHT * ((mag - 77.2) / 2.0).sqrt();
    let a_approx_w = em_waves::low_loss_attenuation(f_ref, 77.2, 9.20).map_err(lab_err)?;
    let rel_err = (alpha_w.value() - a_approx_w.value()).abs() / alpha_w.value();
    let a_exact_small = em_waves::propagation_constants(Frequency::new(1.0e8), 77.2, 0.92, 1.0)
        .map_err(lab_err)?
        .0
        .value();
    let a_approx_small = em_waves::low_loss_attenuation(Frequency::new(1.0e8), 77.2, 0.92)
        .map_err(lab_err)?
        .value();
    let err1 = (a_exact_small - a_approx_small).abs();
    let a_exact_half = em_waves::propagation_constants(Frequency::new(1.0e8), 77.2, 0.46, 1.0)
        .map_err(lab_err)?
        .0
        .value();
    let a_approx_half = em_waves::low_loss_attenuation(Frequency::new(1.0e8), 77.2, 0.46)
        .map_err(lab_err)?
        .value();
    let err2 = (a_exact_half - a_approx_half).abs();
    let rel1 = if a_exact_small > 0.0 {
        err1 / a_exact_small
    } else {
        0.0
    };
    let rel2 = if a_exact_half > 0.0 {
        err2 / a_exact_half
    } else {
        0.0
    };
    let error_ratio = if rel1 > 0.0 { rel2 / rel1 } else { 0.0 };

    let eps_thick = crate::circuits::complex::Complex::new(77.2, -9.20);
    let thick_slab =
        em_waves::slab_coefficients(f_ref, eps_thick, 1.0, Length::new(1.0)).map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "shielding_exact",
                "frequency (Hz)",
                "shielding effectiveness (dB)",
                shield_exact,
            ),
            Series::new(
                "shielding_approx",
                "frequency (Hz)",
                "A + R (dB)",
                shield_approx,
            ),
            Series::new(
                "magnetic_loss_spectrum",
                "frequency (Hz)",
                "magnetic loss power density (W m^-3)",
                loss_curve,
            ),
            Series::new(
                "absorption_exact",
                "frequency (Hz)",
                "attenuation alpha (m^-1)",
                alpha_exact,
            ),
            Series::new(
                "absorption_low_loss",
                "frequency (Hz)",
                "low-loss attenuation alpha (m^-1)",
                alpha_approx,
            ),
            Series::new(
                "absorption_slab_transmittance",
                "thickness (m)",
                "power transmittance",
                slab_trans,
            ),
        ],
        checks: vec![
            Check::relative(
                "copper skin depth at 1 MHz (m)",
                term_shield,
                (
                    Evidence::Analytic,
                    "delta = sqrt(2/(omega mu sigma)); copper 1 MHz gives 66.1 um",
                ),
                skin.value(),
                skin_expected,
                1e-3,
            ),
            Check::relative(
                "copper absorption A for t = 1 mm at 1 MHz (dB)",
                term_shield,
                (
                    Evidence::Analytic,
                    "A = 8.6858896 t / delta (card example 131.4 dB)",
                ),
                a_check,
                a_expected,
                1e-3,
            ),
            Check::absolute(
                "copper reflection loss R at 1 MHz (dB)",
                term_shield,
                (
                    Evidence::Analytic,
                    "R = 20 log10(Z_w/(4|Z_s|)); card example about 108 dB",
                ),
                r_check,
                r_expected,
                0.5,
            ),
            Check::absolute(
                "exact slab SE vs A + R at high loss (dB)",
                term_shield,
                (
                    Evidence::Convergence,
                    "transfer-matrix slab (T2) vs Schelkunoff A + R when A >= 10 dB",
                ),
                slab_cu.shielding_db,
                a_c + r_c,
                1.0,
            ),
            Check::absolute(
                "slab power balance R + T + A",
                term_shield,
                (Evidence::Invariant, "lossless exterior: R + T + A = 1"),
                slab_cu.reflectance + slab_cu.transmittance + slab_cu.absorptance,
                1.0,
                1e-6,
            ),
            Check::absolute(
                "zero-thickness slab SE (dB)",
                term_shield,
                (Evidence::Analytic, "t -> 0 gives t = 1 and SE -> 0 dB"),
                slab_zero.shielding_db,
                0.0,
                1e-6,
            ),
            Check::relative(
                "magnetic loss at mu'' = 100, H = 1 A/m, 1 MHz (W m^-3)",
                term_loss,
                (
                    Evidence::Analytic,
                    "p = (1/2) omega mu0 mu'' H^2; card example 394.8 W m^-3",
                ),
                loss_example.value(),
                loss_expected,
                1e-4,
            ),
            Check::relative(
                "time-domain (1/T) integral H dB/dt vs phase formula",
                term_loss,
                (
                    Evidence::Invariant,
                    "periodic average of H dB/dt equals (1/2) omega mu0 mu'' H0^2",
                ),
                loss_time,
                loss_phase,
                1e-3,
            ),
            Check::relative(
                "Debye loss peak at omega tau = 1",
                term_loss,
                (Evidence::Analytic, "Debye mu'' maximum is Delta mu / 2"),
                mu_pp,
                peak_expected,
                1e-9,
            ),
            Check::relative(
                "water attenuation at 2.45 GHz (m^-1)",
                term_absorb,
                (
                    Evidence::Analytic,
                    "alpha = k0 sqrt((sqrt(eps'^2+eps''^2) - eps')/2); card example 26.84 m^-1",
                ),
                alpha_w.value(),
                alpha_expected,
                1e-9,
            ),
            Check::absolute(
                "low-loss approximation relative error at tan delta = 0.119",
                term_absorb,
                (
                    Evidence::Analytic,
                    "low-loss approximation differs from exact by O(tan^2 delta); card 0.2%",
                ),
                rel_err,
                0.0,
                1e-2,
            ),
            Check::absolute(
                "low-loss error ratio when eps'' is halved (expected ~1/4)",
                term_absorb,
                (
                    Evidence::Convergence,
                    "error of the low-loss attenuation scales as tan^2 delta",
                ),
                error_ratio,
                0.25,
                0.03,
            ),
            Check::absolute(
                "thick water slab power balance",
                term_absorb,
                (Evidence::Invariant, "R + T + A = 1 for the slab"),
                thick_slab.reflectance + thick_slab.transmittance + thick_slab.absorptance,
                1.0,
                1e-6,
            ),
            Check::absolute(
                "thick water slab transmittance (t = 0.1 m)",
                term_absorb,
                (
                    Evidence::Analytic,
                    "t >> delta_p gives exponentially small transmission",
                ),
                thick_slab.transmittance,
                0.0,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-07-059, PH-07-060: magnetic domains and Barkhausen effect
// ---------------------------------------------------------------------------

fn domains_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term_domain = &["PH-07-059"];
    let term_bark = &["PH-07-060"];
    let a_base = p.si_value(P_DOM_A)?;
    let k_base = p.si_value(P_DOM_K)?;
    let a_scale = p.get_f64(P_DOM_A_SCALE)?;
    let k_scale = p.get_f64(P_DOM_K_SCALE)?;
    let pin_scale = p.get_f64(P_DOM_PIN)?;
    let a = ExchangeStiffness::new(a_base * a_scale);
    let k = AnisotropyConstant::new(k_base * k_scale);

    let delta = domains::bloch_wall_delta(a, k).map_err(lab_err)?;
    let width = domains::bloch_wall_width(a, k).map_err(lab_err)?;

    let mut profile = Vec::with_capacity(121);
    for i in 0..=120 {
        let x = delta.value() * (-3.0 + 6.0 * i as f64 / 120.0);
        let theta = domains::bloch_wall_angle(Length::new(x), delta).map_err(lab_err)?;
        profile.push((x * 1e9, theta / core::f64::consts::PI));
    }

    // Barkhausen pulse train over 1 ms.
    let seed = 0x5EED_u64;
    let turns = 100.0_f64;
    let area = Area::new(1.0e-6);
    let total_change = MagneticFluxDensity::new(0.1);
    let duration = 1.0e-3_f64;
    let count = ((40.0 * pin_scale).round() as usize).max(4);
    let jumps = domains::barkhausen_flux_jumps(seed, count, total_change, 1.5).map_err(lab_err)?;
    let mut pulses = Vec::with_capacity(3 * count + 2);
    pulses.push((0.0, 0.0));
    let interval = duration / count as f64;
    let half_width = 0.25 * interval;
    for (i, jump) in jumps.iter().enumerate() {
        let center = (i as f64 + 0.5) * interval;
        let v_avg = domains::coil_pulse_voltage(turns, area, *jump, Time::new(2.0 * half_width))
            .map_err(lab_err)?
            .value();
        let v_peak = 2.0 * v_avg;
        pulses.push((center - half_width, 0.0));
        pulses.push((center, v_peak));
        pulses.push((center + half_width, 0.0));
    }
    pulses.push((duration, 0.0));

    // Diagnostic image: wall angle across a fixed 400 nm window.
    const W: usize = 144;
    const H: usize = 144;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        for ix in 0..W {
            let x = -200.0e-9 + 400.0e-9 * ix as f64 / (W - 1) as f64;
            let theta = domains::bloch_wall_angle(Length::new(x), delta).map_err(lab_err)?;
            field_map[iy * W + ix] = theta / core::f64::consts::PI;
        }
    }
    let image = LabImage::false_color(
        "bloch_wall_map",
        "magnetization angle theta / pi, x = -200..200 nm, y = -200..200 nm, range 0..1",
        W,
        H,
        &field_map,
        (0.0, 1.0),
    )?;

    // Checks.
    let h_fd = 1.0e-12;
    let theta_plus = domains::bloch_wall_angle(Length::new(h_fd), delta).map_err(lab_err)?;
    let theta_minus = domains::bloch_wall_angle(Length::new(-h_fd), delta).map_err(lab_err)?;
    let max_slope = (theta_plus - theta_minus) / (2.0 * h_fd);
    let width_from_slope = core::f64::consts::PI / max_slope;

    // Simpson integral of the local wall energy density.
    let n_int = 1200usize;
    let span = 15.0 * delta.value();
    let hx = 2.0 * span / n_int as f64;
    let mut integral = 0.0;
    for i in 0..=n_int {
        let x = -span + i as f64 * hx;
        let ed = domains::bloch_wall_energy_density_at(Length::new(x), a, k)
            .map_err(lab_err)?
            .value();
        let w = if i == 0 || i == n_int {
            1.0
        } else if i % 2 == 0 {
            2.0
        } else {
            4.0
        };
        integral += w * ed;
    }
    let energy_numeric = integral * hx / 3.0;
    let energy_expected = 4.0 * (a_base * a_scale * k_base * k_scale).sqrt();

    let single_voltage = domains::coil_pulse_voltage(
        turns,
        area,
        MagneticFluxDensity::new(0.1),
        Time::new(1.0e-6),
    )
    .map_err(lab_err)?;
    let faraday_expected = turns * area.value() * 0.1;

    // Trapezoidal integral of the generated voltage pulse train.
    let mut pulse_integral = 0.0;
    for pair in pulses.windows(2) {
        let (t0, v0) = pair[0];
        let (t1, v1) = pair[1];
        pulse_integral += 0.5 * (v0 + v1) * (t1 - t0);
    }
    let total_expected = turns * area.value() * total_change.value();
    let jump_sum: f64 = jumps.iter().map(|j| j.value()).sum();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "bloch_wall_profile",
                "position x (nm)",
                "theta / pi",
                profile,
            ),
            Series::new(
                "barkhausen_voltage",
                "time (s)",
                "coil voltage magnitude (V)",
                pulses,
            ),
        ],
        checks: vec![
            Check::relative(
                "Bloch wall width from profile slope (m)",
                term_domain,
                (
                    Evidence::Analytic,
                    "max slope theta'(0) = 1/Delta; width = pi Delta = pi / max slope",
                ),
                width.value(),
                width_from_slope,
                1e-6,
            ),
            Check::relative(
                "numerical integral of wall energy density (J m^-2)",
                term_domain,
                (
                    Evidence::Invariant,
                    "integral of A theta'^2 + K sin^2 theta over the wall equals 4 sqrt(A K)",
                ),
                energy_numeric,
                energy_expected,
                1e-6,
            ),
            Check::relative(
                "single jump Faraday integral (Wb)",
                term_bark,
                (
                    Evidence::Analytic,
                    "integral |V| dt = N A_s Delta B for one jump",
                ),
                single_voltage.value() * 1.0e-6,
                faraday_expected,
                1e-9,
            ),
            Check::relative(
                "generated pulse train integral (Wb)",
                term_bark,
                (
                    Evidence::Invariant,
                    "sum of jump pulses gives N A_s times the total flux change",
                ),
                pulse_integral,
                total_expected,
                1e-9,
            ),
            Check::relative(
                "sum of generated Barkhausen jump sizes (T)",
                term_bark,
                (
                    Evidence::Invariant,
                    "the jumps partition the total flux change",
                ),
                jump_sum,
                total_change.value(),
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-07-064: spin wave
// ---------------------------------------------------------------------------

fn gamma_exp() -> f64 {
    spin_wave::ELECTRON_G_FACTOR * spin_wave::BOHR_MAGNETON
        / (PLANCK / (2.0 * core::f64::consts::PI))
}

fn measure_frequency(samples: &[(f64, f64)]) -> Option<f64> {
    // Samples are (time, sine). Use upward zero crossings with linear interpolation.
    let mut crossings = Vec::new();
    for pair in samples.windows(2) {
        let (t0, y0) = pair[0];
        let (t1, y1) = pair[1];
        if y0 <= 0.0 && y1 > 0.0 && y1 != y0 {
            crossings.push(t0 + (-y0) * (t1 - t0) / (y1 - y0));
        }
    }
    if crossings.len() < 2 {
        return None;
    }
    let ts = crossings[crossings.len() - 1] - crossings[0];
    let periods = (crossings.len() - 1) as f64;
    if ts <= 0.0 {
        None
    } else {
        Some(2.0 * core::f64::consts::PI * periods / ts)
    }
}

type SampleSeries = Vec<(f64, f64)>;

fn simulate_uniform(
    initial: [f64; 3],
    field: MagneticFluxDensity,
    alpha: f64,
    omega: f64,
    dt_period: f64,
    cycles: f64,
    store_stride: usize,
) -> Result<(SampleSeries, SampleSeries), LabError> {
    let period = 2.0 * core::f64::consts::PI / omega;
    let dt = period / dt_period;
    let steps = ((cycles * dt_period).round() as usize).max(10);
    let mut m = initial;
    let b = [
        MagneticFluxDensity::new(0.0),
        MagneticFluxDensity::new(0.0),
        field,
    ];
    let mut mx = Vec::new();
    let mut envelope = Vec::new();
    for i in 0..=steps {
        if i % store_stride == 0 {
            let t = i as f64 * dt;
            mx.push((t, m[0]));
            let r = (m[0] * m[0] + m[1] * m[1]).sqrt();
            envelope.push((t, r));
        }
        if i < steps {
            m = spin_wave::llg_step(m, b, alpha, Time::new(dt)).map_err(lab_err)?;
        }
    }
    Ok((mx, envelope))
}

fn spin_wave_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-07-064"];
    let a = ExchangeStiffness::new(p.si_value(P_SW_A)? * p.get_f64(P_SW_A_SCALE)?);
    let ms = SaturationMagnetization::new(p.si_value(P_SW_MS)?);
    let alpha = p.get_f64(P_SW_ALPHA)? * p.get_f64(P_SW_ALPHA_SCALE)?;
    let b0 = MagneticFluxDensity::new(p.si_value(P_SW_B0)?);

    let omega0 = spin_wave::uniform_resonance_frequency(b0).map_err(lab_err)?;
    let tilt = 0.01_f64;
    let m0 = [tilt.sin(), 0.0, tilt.cos()];
    let (uniform_mx, _) = simulate_uniform(m0, b0, alpha, omega0.value(), 200.0, 4.0, 2)?;

    let k_max = 2.0e7_f64;
    let mut dispersion = Vec::with_capacity(61);
    for i in 0..=60 {
        let k = k_max * i as f64 / 60.0;
        let omega = spin_wave::exchange_spin_wave_frequency(
            b0,
            a,
            ms,
            crate::magnetic_media::InverseLength::new(k),
        )
        .map_err(lab_err)?;
        dispersion.push((k, omega.value() / (2.0 * core::f64::consts::PI * 1e9)));
    }

    const W: usize = 144;
    const H: usize = 144;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        let b_scale = 0.5 + 1.0 * iy as f64 / (H - 1) as f64;
        let b_here = MagneticFluxDensity::new(b0.value() * b_scale);
        for ix in 0..W {
            let k = k_max * ix as f64 / (W - 1) as f64;
            let omega = spin_wave::exchange_spin_wave_frequency(
                b_here,
                a,
                ms,
                crate::magnetic_media::InverseLength::new(k),
            )
            .map_err(lab_err)?;
            field_map[iy * W + ix] = omega.value() / (2.0 * core::f64::consts::PI * 1e9);
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "spin_wave_dispersion_map",
        format!(
            "frequency f = omega/(2 pi) (GHz), k 0..2e7 m^-1, B 0.5..1.5 B0, range {lo:.2}..{hi:.2}"
        ),
        W,
        H,
        &field_map,
        (lo, hi),
    )?;

    // Uniform precession check from the simulated m_x zero crossings.
    let omega_measured = measure_frequency(&uniform_mx)
        .ok_or_else(|| LabError("uniform precession gave fewer than two crossings".into()))?;
    let gamma = gamma_exp();
    let omega_expected = gamma * b0.value();

    // Damping check with fixed alpha = 0.05.
    let alpha_probe = 0.05_f64;
    let field_probe = MagneticFluxDensity::new(0.1);
    let omega_probe = spin_wave::uniform_resonance_frequency(field_probe)
        .map_err(lab_err)?
        .value();
    let (_, envelope) =
        simulate_uniform(m0, field_probe, alpha_probe, omega_probe, 200.0, 18.0, 4)?;
    // Linear fit of ln(transverse magnitude) vs time.
    let mut n_fit = 0.0;
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    for &(t, r) in &envelope {
        if r > 1e-6 && r < 0.05 {
            let y = r.ln();
            n_fit += 1.0;
            sx += t;
            sy += y;
            sxx += t * t;
            sxy += t * y;
        }
    }
    let denom = n_fit * sxx - sx * sx;
    let measured_rate = if denom != 0.0 {
        -(n_fit * sxy - sx * sy) / denom
    } else {
        0.0
    };
    let expected_rate =
        alpha_probe * gamma * field_probe.value() / (1.0 + alpha_probe * alpha_probe);

    // Independent 1D chain LLG dispersion check.
    let n_chain = 32usize;
    let k_chain = 1.0e7_f64;
    let length_chain = 2.0 * core::f64::consts::PI / k_chain;
    let dx = length_chain / n_chain as f64;
    let d_ex = 2.0 * a.value() / ms.value();
    let omega_chain = spin_wave::exchange_spin_wave_frequency(
        b0,
        a,
        ms,
        crate::magnetic_media::InverseLength::new(k_chain),
    )
    .map_err(lab_err)?
    .value();
    let period_chain = 2.0 * core::f64::consts::PI / omega_chain;
    let dt_chain = period_chain / 200.0;
    let steps_chain = 1200usize;
    let eps = 0.01_f64;
    let mut spins = Vec::with_capacity(n_chain);
    for i in 0..n_chain {
        let x = i as f64 * dx;
        let mx = eps * (k_chain * x).cos();
        let mz = (1.0 - mx * mx).sqrt();
        spins.push([mx, 0.0, mz]);
    }
    let mut chain_series = Vec::with_capacity(steps_chain + 1);
    for step in 0..=steps_chain {
        chain_series.push((step as f64 * dt_chain, spins[0][1]));
        if step == steps_chain {
            break;
        }
        let mut next = Vec::with_capacity(n_chain);
        for i in 0..n_chain {
            let im = (i + n_chain - 1) % n_chain;
            let ip = (i + 1) % n_chain;
            let m = spins[i];
            let lap_x = (spins[im][0] + spins[ip][0] - 2.0 * m[0]) / (dx * dx);
            let lap_y = (spins[im][1] + spins[ip][1] - 2.0 * m[1]) / (dx * dx);
            let b_eff = [
                MagneticFluxDensity::new(d_ex * lap_x),
                MagneticFluxDensity::new(d_ex * lap_y),
                b0,
            ];
            let m_next =
                spin_wave::llg_step(m, b_eff, alpha, Time::new(dt_chain)).map_err(lab_err)?;
            next.push(m_next);
        }
        spins = next;
    }
    let omega_chain_measured = measure_frequency(&chain_series)
        .ok_or_else(|| LabError("chain LLG gave fewer than two crossings".into()))?;
    let omega_chain_expected =
        gamma * (b0.value() + 2.0 * a.value() / ms.value() * k_chain * k_chain);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "uniform_precession",
                "time (s)",
                "m_x (unit vector)",
                uniform_mx,
            ),
            Series::new(
                "spin_wave_dispersion",
                "wavenumber k (m^-1)",
                "frequency f (GHz)",
                dispersion,
            ),
        ],
        checks: vec![
            Check::relative(
                "uniform precession angular frequency from LLG trace (rad s^-1)",
                term,
                (
                    Evidence::Analytic,
                    "Kittel omega = gamma B0; measured from zero crossings of the LLG integration",
                ),
                omega_measured,
                omega_expected,
                1e-3,
            ),
            Check::relative(
                "Gilbert damping rate from envelope fit (s^-1)",
                term,
                (
                    Evidence::Convergence,
                    "Gamma = alpha gamma B0 / (1+alpha^2); linear fit of ln(|m_perp|) from LLG steps",
                ),
                measured_rate,
                expected_rate,
                1e-2,
            ),
            Check::relative(
                "1D chain LLG spin-wave frequency at k = 1e7 m^-1 (rad s^-1)",
                term,
                (
                    Evidence::Convergence,
                    "exchange dispersion omega = gamma [B0 + (2A/Ms) k^2] vs time-domain 32-spin LLG chain",
                ),
                omega_chain_measured,
                omega_chain_expected,
                1e-2,
            ),
            Check::relative(
                "dispersion k = 0 limit matches uniform resonance (rad s^-1)",
                term,
                (Evidence::Analytic, "omega(k=0) = gamma B0"),
                spin_wave::exchange_spin_wave_frequency(
                    b0,
                    a,
                    ms,
                    crate::magnetic_media::InverseLength::new(0.0),
                )
                .map_err(lab_err)?
                .value(),
                omega_expected,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-07-070: electrorheological / magnetorheological effect
// ---------------------------------------------------------------------------

fn rheology_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = &["PH-07-070"];
    let er_scale = p.get_f64(P_ER_SCALE)?;
    let er_phi = p.get_f64(P_ER_PHI)?;
    let er_field = p.si_value(P_ER_FIELD)?;
    let eps_p = p.get_f64(P_ER_EPS_P)?;
    let eps_f = p.get_f64(P_ER_EPS_F)?;
    let er_coef = p.get_f64(P_ER_COEF)?;
    let mr_scale = p.get_f64(P_MR_SCALE)?;
    let mr_phi = p.get_f64(P_MR_PHI)?;
    let mr_field = p.si_value(P_MR_FIELD)?;
    let mu_p = p.get_f64(P_MR_MU_P)?;
    let mu_f = p.get_f64(P_MR_MU_F)?;
    let mr_coef = p.get_f64(P_MR_COEF)?;
    let half_gap = Length::new(p.si_value(P_RH_GAP)?);
    let eta = Viscosity::new(p.si_value(P_RH_ETA)?);
    let wall = Pressure::new(p.si_value(P_RH_TAUW)?);

    let er_tau = rheology::er_yield_stress(
        er_phi,
        eps_p,
        eps_f,
        crate::plasma::ElectricField::new(er_field),
        er_coef * er_scale,
    )
    .map_err(lab_err)?;

    let mut er_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let e = 2.0 * er_field * i as f64 / 60.0;
        let tau = rheology::er_yield_stress(
            er_phi,
            eps_p,
            eps_f,
            crate::plasma::ElectricField::new(e),
            er_coef * er_scale,
        )
        .map_err(lab_err)?;
        er_curve.push((e, tau.value()));
    }
    let mut mr_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let h = 2.0 * mr_field * i as f64 / 60.0;
        let tau = rheology::mr_yield_stress(
            mr_phi,
            mu_p,
            mu_f,
            MagneticFieldStrength::new(h),
            mr_coef * mr_scale,
        )
        .map_err(lab_err)?;
        mr_curve.push((h, tau.value()));
    }
    let flow =
        rheology::bingham_slit_velocity(wall, er_tau, half_gap, eta, 101).map_err(lab_err)?;
    let mut flow_curve = Vec::with_capacity(101);
    for (pos, vel) in flow.positions.iter().zip(flow.velocities.iter()) {
        flow_curve.push((pos.value() * 1e3, vel.value()));
    }

    const W: usize = 144;
    const H: usize = 144;
    let mut field_map = vec![0.0; W * H];
    for iy in 0..H {
        let phi = 0.05 + 0.45 * iy as f64 / (H - 1) as f64;
        for ix in 0..W {
            let e = 2.0 * er_field * ix as f64 / (W - 1) as f64;
            let tau = rheology::er_yield_stress(
                phi,
                eps_p,
                eps_f,
                crate::plasma::ElectricField::new(e),
                er_coef * er_scale,
            )
            .map_err(lab_err)?;
            field_map[iy * W + ix] = tau.value();
        }
    }
    let (lo, hi) = image_range(&field_map);
    let image = LabImage::false_color(
        "er_yield_map",
        format!(
            "ER yield stress (Pa), E 0..2 E0, volume fraction 0.05..0.5, range {lo:.2}..{hi:.2}"
        ),
        W,
        H,
        &field_map,
        (lo, hi),
    )?;

    // Checks.
    let newton = rheology::bingham_slit_velocity(wall, Pressure::new(0.0), half_gap, eta, 101)
        .map_err(lab_err)?;
    let center_index = 50usize;
    let newton_center = newton
        .velocities
        .get(center_index)
        .ok_or_else(|| LabError("missing Bingham centre".into()))?
        .value();
    let newton_expected = wall.value() * half_gap.value() / (2.0 * eta.value());

    let bingham_probe = rheology::bingham_slit_velocity(
        Pressure::new(500.0),
        Pressure::new(100.0),
        Length::new(5.0e-4),
        Viscosity::new(0.1),
        101,
    )
    .map_err(lab_err)?;
    let center_velocity = bingham_probe
        .velocities
        .get(center_index)
        .ok_or_else(|| LabError("missing Bingham probe centre".into()))?
        .value();
    // Independent numerical integration of the Bingham constitutive law.
    let n_int = 20000usize;
    let h_probe = 5.0e-4;
    let y0 = h_probe * 100.0 / 500.0;
    let dy = (h_probe - y0) / n_int as f64;
    let mut numeric_velocity = 0.0;
    for i in 0..n_int {
        let y = y0 + (i as f64 + 0.5) * dy;
        let tau = 500.0 * y / h_probe;
        numeric_velocity += (tau - 100.0) / 0.1 * dy;
    }

    let tau_e = rheology::er_yield_stress(
        er_phi,
        eps_p,
        eps_f,
        crate::plasma::ElectricField::new(1.0e6),
        er_coef * er_scale,
    )
    .map_err(lab_err)?;
    let tau_2e = rheology::er_yield_stress(
        er_phi,
        eps_p,
        eps_f,
        crate::plasma::ElectricField::new(2.0e6),
        er_coef * er_scale,
    )
    .map_err(lab_err)?;
    let tau_h = rheology::mr_yield_stress(
        mr_phi,
        mu_p,
        mu_f,
        MagneticFieldStrength::new(1.0e5),
        mr_coef * mr_scale,
    )
    .map_err(lab_err)?;
    let tau_2h = rheology::mr_yield_stress(
        mr_phi,
        mu_p,
        mu_f,
        MagneticFieldStrength::new(2.0e5),
        mr_coef * mr_scale,
    )
    .map_err(lab_err)?;
    let tau_zero = rheology::er_yield_stress(
        er_phi,
        eps_p,
        eps_p,
        crate::plasma::ElectricField::new(1.0e6),
        er_coef * er_scale,
    )
    .map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "er_yield_field",
                "electric field (V m^-1)",
                "ER yield stress (Pa)",
                er_curve,
            ),
            Series::new(
                "mr_yield_field",
                "magnetic field (A m^-1)",
                "MR yield stress (Pa)",
                mr_curve,
            ),
            Series::new(
                "bingham_profile",
                "position across gap (mm)",
                "velocity (m s^-1)",
                flow_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Bingham zero-field limit velocity at the centre (m s^-1)",
                term,
                (
                    Evidence::Analytic,
                    "tau_y = 0 gives the Newtonian parabola u(0) = tau_w h / (2 eta)",
                ),
                newton_center,
                newton_expected,
                1e-6,
            ),
            Check::relative(
                "Bingham plug velocity from analytic profile vs numerical integral (m s^-1)",
                term,
                (
                    Evidence::Convergence,
                    "Buckingham-Reiner profile vs 20000-point midpoint integration of du/dy",
                ),
                center_velocity,
                numeric_velocity,
                1e-3,
            ),
            Check::relative(
                "ER yield stress scaling tau_y(2E)/tau_y(E)",
                term,
                (Evidence::Analytic, "ER yield stress is proportional to E^2"),
                tau_2e.value() / tau_e.value(),
                4.0,
                1e-9,
            ),
            Check::relative(
                "MR yield stress scaling tau_y(2H)/tau_y(H)",
                term,
                (Evidence::Analytic, "MR yield stress is proportional to H^2"),
                tau_2h.value() / tau_h.value(),
                4.0,
                1e-9,
            ),
            Check::absolute(
                "ER yield stress when eps_p = eps_f (Pa)",
                term,
                (
                    Evidence::Analytic,
                    "beta = 0 when particle and fluid permittivity match",
                ),
                tau_zero.value(),
                0.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// All labs of the magnetic-media module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "em.superconductivity",
            title: "超伝導電流・マイスナー効果・ジョセフソン効果",
            terms: &["PH-07-010", "PH-07-061", "PH-07-062"],
            params: &[
                P_SC_TEMP,
                P_SC_NS_SCALE,
                P_SC_PEN_SCALE,
                P_SC_TC_SCALE,
                P_JJ_IC_SCALE,
                P_JJ_C_SCALE,
                P_JJ_FREQ,
            ],
            run: superconductivity_lab,
        },
        Lab {
            id: "em.radiation",
            title: "電磁放射（Larmor と双極子パターン）",
            terms: &["PH-07-024"],
            params: &[P_RAD_ACC],
            run: radiation_lab,
        },
        Lab {
            id: "em.propagation",
            title: "電磁遮蔽・磁気損失・電磁波吸収",
            terms: &["PH-07-027", "PH-07-029", "PH-07-030"],
            params: &[
                P_SH_SIGMA, P_SH_THICK, P_SH_FREQ, P_SH_MUR, P_ML_DMU, P_ML_TAU, P_ML_H, P_AB_ER,
                P_AB_EI, P_AB_FREQ, P_AB_THICK,
            ],
            run: propagation_lab,
        },
        Lab {
            id: "em.magnetic_domains",
            title: "磁区と磁壁・バルクハウゼン効果",
            terms: &["PH-07-059", "PH-07-060"],
            params: &[P_DOM_A, P_DOM_K, P_DOM_A_SCALE, P_DOM_K_SCALE, P_DOM_PIN],
            run: domains_lab,
        },
        Lab {
            id: "em.spin_wave",
            title: "スピン波と Gilbert 減衰",
            terms: &["PH-07-064"],
            params: &[
                P_SW_A,
                P_SW_MS,
                P_SW_ALPHA,
                P_SW_ALPHA_SCALE,
                P_SW_A_SCALE,
                P_SW_B0,
            ],
            run: spin_wave_lab,
        },
        Lab {
            id: "em.rheology",
            title: "電気粘性効果・磁気粘性効果と Bingham 流",
            terms: &["PH-07-070"],
            params: &[
                P_ER_SCALE, P_ER_PHI, P_ER_FIELD, P_ER_EPS_P, P_ER_EPS_F, P_ER_COEF, P_MR_SCALE,
                P_MR_PHI, P_MR_FIELD, P_MR_MU_P, P_MR_MU_F, P_MR_COEF, P_RH_GAP, P_RH_ETA,
                P_RH_TAUW,
            ],
            run: rheology_lab,
        },
    ]
}
