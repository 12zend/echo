//! Phenomenon labs for fundamental interactions and particles (T-0334, ADR-0008).
//!
//! All terms are invisible to a camera at the microscopic scale, so the
//! observables are diagnostic curves and checks against measured constants,
//! analytic limits and conservation laws.
//!
//! Terms: PH-02-001, PH-02-002, PH-02-003, PH-02-004, PH-02-005, PH-02-006,
//! PH-02-007, PH-02-008, PH-02-009, PH-02-010, PH-02-011, PH-02-022,
//! PH-02-031, PH-02-032, PH-02-033, PH-02-034, PH-02-037, PH-02-038, PH-02-039

use core::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::units::{
    ElectricCharge, Energy, Force, Frequency, Length, Mass, Temperature, Velocity,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::particles::{
    CKM_A, CKM_ETA_BAR, CKM_LAMBDA, CKM_RHO_BAR, ModelError, Particle, QuarkFlavor, SemiEmpirical,
    alpha_s_one_loop, alpha_s_two_loop, annihilation_cross_section, antiparticle, casimir_pressure,
    casimir_pressure_numeric, ckm_matrix, classical_electron_radius, compton_wavelength,
    cornell_potential, coulomb_force, deuteron_binding, dirac_hydrogen_level,
    fine_structure_constant, fragment_energies, gravity_force, hadron_charge_e, higgs_boson_mass,
    higgs_potential, higgs_vacuum_expectation, jarlskog_invariant, lund_normalization, lund_pdf,
    mediator_range, muon_decay_lifetime, muon_decay_phase_space, pair_production_threshold,
    photon_energy, photon_wavelength, qcd_thresholds, qed_radiative_correction,
    qgp_energy_density_ideal, two_photon_annihilation_at_rest, weak_coupling_from_fermi,
    yukawa_potential,
};

fn m_err(e: ModelError) -> LabError {
    lab_err(e)
}

const EV_J: f64 = 1.602_176_634e-19;
const GEV_J: f64 = 1.602_176_634e-10;
const HBAR_CODATA: f64 = 1.054_571_817_646_156e-34;
const C_SI: f64 = 299_792_458.0;
const ALPHA_CODATA: f64 = 7.297_352_564_3e-3;
const K_B_CODATA: f64 = 1.380_649e-23;

// ---------------------------------------------------------------------------
// Lab 1: fundamental interactions, gauge bosons and the weak decay
// Terms: PH-02-001, PH-02-002, PH-02-004, PH-02-007
// ---------------------------------------------------------------------------

const INTERACTIONS_PARAMS: &[&str] = &[
    "const.c",
    "const.hbar",
    "const.G",
    "const.epsilon_0",
    "const.e",
    "const.m_e",
    "const.m_p",
    "micro.fermion.m_mu",
    "micro.gauge.mw",
    "micro.gauge.mz",
    "micro.weak.g_f",
    "law.gravity.exponent",
    "law.coulomb.exponent",
    "law.photon.mass",
];

fn interactions(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_g = &["PH-02-001"];
    let terms_em = &["PH-02-002"];
    let terms_weak = &["PH-02-004"];
    let terms_gauge = &["PH-02-007"];

    let c = p.si_value("const.c")?;
    let hbar = p.si_value("const.hbar")?;
    let g_const = p.si_value("const.G")?;
    let eps0 = p.si_value("const.epsilon_0")?;
    let e_charge = p.si_value("const.e")?;
    let m_e = p.si_value("const.m_e")?;
    let m_p = p.si_value("const.m_p")?;
    let m_mu = p.si_value("micro.fermion.m_mu")?;
    let m_w = p.si_value("micro.gauge.mw")?;
    let m_z = p.si_value("micro.gauge.mz")?;
    let g_f = p.si_value("micro.weak.g_f")?;
    let exp_g = p.get_f64("law.gravity.exponent")?;
    let exp_e = p.get_f64("law.coulomb.exponent")?;
    let photon_mass_energy = p.si_value("law.photon.mass")?;

    let k_e = 1.0 / (4.0 * PI * eps0);
    let q = ElectricCharge::new(e_charge);
    let me_mass = Mass::new(m_e);
    let mp_mass = Mass::new(m_p);

    // Gravity / EM force ratio against distance (counterfactual exponents show up as slopes).
    let mut force_ratio = Vec::new();
    for i in 0..=15 {
        let log_r = -15.0 + f64::from(i);
        let r = Length::new(10.0_f64.powf(log_r));
        let fg = gravity_force(mp_mass, me_mass, r, g_const, exp_g).map_err(m_err)?;
        let fe = coulomb_force(q, q, r, k_e, exp_e).map_err(m_err)?;
        force_ratio.push((log_r, (fg.value() / fe.value()).log10()));
    }

    // Photon-mass suppression factor of the Yukawa field against distance.
    let mut photon_field = Vec::new();
    for i in 0..=14 {
        let log_r = -6.0 + f64::from(i);
        let r = Length::new(10.0_f64.powf(log_r));
        let m_photon = if photon_mass_energy == 0.0 {
            Mass::new(0.0)
        } else {
            Mass::new(photon_mass_energy / (c * c))
        };
        let shifted = yukawa_potential(1.0, r, m_photon, hbar, c).map_err(m_err)?;
        let coulomb = yukawa_potential(1.0, r, Mass::new(0.0), hbar, c).map_err(m_err)?;
        photon_field.push((log_r, shifted.value() / coulomb.value()));
    }

    // Gauge boson ranges (fm) against mass (kg / 1e-25).
    let mut gauge_ranges = Vec::new();
    for mass in [m_w, m_z] {
        let lambda = mediator_range(Mass::new(mass), hbar, c)
            .map_err(m_err)?
            .ok_or_else(|| LabError("gauge boson must be massive".into()))?;
        gauge_ranges.push((mass / 1.0e-25, lambda.value() / 1.0e-15));
    }

    // Muon lifetime (microseconds) against a multiplier of the Fermi constant.
    let mut lifetime_curve = Vec::new();
    let m_mu_energy = Energy::new(m_mu * c * c);
    for i in 3..=7 {
        let s = f64::from(i) * 0.2;
        let tau = muon_decay_lifetime(g_f * s, m_mu_energy, hbar).map_err(m_err)?;
        lifetime_curve.push((s, tau.value() * 1.0e6));
    }

    // Checks.
    let r1 = Length::new(1.0);
    let fg1 = gravity_force(mp_mass, me_mass, r1, g_const, exp_g).map_err(m_err)?;
    let fe1 = coulomb_force(q, q, r1, k_e, exp_e).map_err(m_err)?;
    let ratio = fg1.value() / fe1.value();

    let r_lo = Length::new(1.0e-10);
    let r_hi = Length::new(2.0e-10);
    let fg_hi = gravity_force(mp_mass, me_mass, r_hi, g_const, exp_g).map_err(m_err)?;
    let fg_lo = gravity_force(mp_mass, me_mass, r_lo, g_const, exp_g).map_err(m_err)?;
    let gravity_slope = -(fg_hi.value() / fg_lo.value()).ln() / 2.0_f64.ln();
    let fe_hi = coulomb_force(q, q, r_hi, k_e, exp_e).map_err(m_err)?;
    let fe_lo = coulomb_force(q, q, r_lo, k_e, exp_e).map_err(m_err)?;
    let coulomb_slope = -(fe_hi.value() / fe_lo.value()).ln() / 2.0_f64.ln();

    let alpha_model = fine_structure_constant(k_e, q, hbar, c);

    // Photon mass 0: Yukawa potential is Coulomb (log-log slope -1).
    let r_a = Length::new(1.0e-15);
    let r_b = Length::new(2.0e-15);
    let v_a = yukawa_potential(1.0, r_a, Mass::new(0.0), hbar, c).map_err(m_err)?;
    let v_b = yukawa_potential(1.0, r_b, Mass::new(0.0), hbar, c).map_err(m_err)?;
    let photon_slope = -(v_b.value() / v_a.value()).ln() / 2.0_f64.ln();

    let lambda_w = mediator_range(Mass::new(m_w), hbar, c)
        .map_err(m_err)?
        .ok_or_else(|| LabError("W boson must be massive".into()))?;

    let alpha = ALPHA_CODATA;
    let rad = qed_radiative_correction(alpha);
    let m_e_energy = Energy::new(m_e * c * c);
    let phase = muon_decay_phase_space(m_e_energy, m_mu_energy).map_err(m_err)?;
    let tau_lo = muon_decay_lifetime(g_f, m_mu_energy, hbar).map_err(m_err)?;
    let tau_corr = tau_lo.value() / (rad * phase);

    let g_from_gf = weak_coupling_from_fermi(g_f, Energy::new(m_w * c * c)).map_err(m_err)?;
    let sin2_theta_w = 1.0 - (m_w / m_z) * (m_w / m_z);
    let g_from_e = (4.0 * PI * alpha).sqrt() / sin2_theta_w.sqrt();

    let checks = vec![
        Check::relative(
            "proton-electron gravity / EM force ratio",
            terms_g,
            (
                Evidence::Measured,
                "G m_p m_e / (k_e e^2) = 4.408e-40 (CODATA, card PH-02-001, unverified)",
            ),
            ratio,
            4.408e-40,
            1.0e-3,
        ),
        Check::absolute(
            "gravity distance exponent",
            terms_g,
            (Evidence::Analytic, "inverse-square law F ~ r^-2"),
            gravity_slope,
            2.0,
            1.0e-9,
        ),
        Check::relative(
            "fine-structure constant from k_e e^2/(hbar c)",
            terms_em,
            (
                Evidence::Measured,
                "CODATA 2018 alpha = 7.2973525693e-3 (unverified)",
            ),
            alpha_model,
            ALPHA_CODATA,
            1.0e-4,
        ),
        Check::absolute(
            "Coulomb distance exponent",
            terms_em,
            (Evidence::Analytic, "Coulomb law F ~ r^-2"),
            coulomb_slope,
            2.0,
            1.0e-9,
        ),
        Check::relative(
            "muon lifetime with QED + phase-space corrections (s)",
            terms_weak,
            (
                Evidence::Measured,
                "PDG 2022 muon lifetime 2.1969811e-6 s (card PH-02-004, unverified)",
            ),
            tau_corr,
            2.196_981_1e-6,
            1.0e-4,
        ),
        Check::relative(
            "weak coupling g from G_F and M_W vs e/sin(theta_W)",
            terms_weak,
            (
                Evidence::Analytic,
                "tree-level e = g sin(theta_W) differs from G_F relation by ~1.8% (card PH-02-004)",
            ),
            g_from_gf,
            g_from_e,
            0.03,
        ),
        Check::absolute(
            "W boson mediator range (fm)",
            terms_gauge,
            (
                Evidence::Analytic,
                "hbar c/(M_W c^2) = 197.327 MeV fm / 80377 MeV = 2.455e-3 fm (card PH-02-007, unverified)",
            ),
            lambda_w.value() / 1.0e-15,
            2.455e-3,
            1.0e-4,
        ),
        Check::absolute(
            "massless Yukawa log-log slope",
            terms_gauge,
            (Evidence::Analytic, "m = 0 gives V ~ 1/r, slope -1"),
            photon_slope,
            1.0,
            1.0e-9,
        ),
    ];

    Ok(LabOutput {
        series: vec![
            Series::new(
                "gravity_em_force_ratio",
                "log10(r / m)",
                "log10(F_grav / F_em) (1)",
                force_ratio,
            ),
            Series::new(
                "photon_mass_yukawa_ratio",
                "log10(r / m)",
                "V(r) / V_Coulomb(r) (1)",
                photon_field,
            ),
            Series::new(
                "gauge_boson_range",
                "mediator mass (10^-25 kg)",
                "range hbar/(M c) (fm)",
                gauge_ranges,
            ),
            Series::new(
                "muon_lifetime_coupling",
                "G_F multiplier s (1)",
                "muon lifetime (us)",
                lifetime_curve,
            ),
        ],
        checks,
        warnings: vec![
            "G_F and quark/boson masses are cosmological/laboratory inputs marked unverified in the card sources".into(),
            "radiative corrections of the weak coupling relation are not modelled; the ~1.8% tree-level difference is kept".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: strong Yukawa force and nuclear binding
// Terms: PH-02-003, PH-02-022
// ---------------------------------------------------------------------------

const STRONG_PARAMS: &[&str] = &[
    "const.c",
    "const.hbar",
    "const.m_p",
    "const.m_n",
    "micro.pion.mass_charged",
    "micro.nuclear.m_d",
    "micro.strong.potential.scale",
];

fn strong_binding(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_strong = &["PH-02-003"];
    let terms_binding = &["PH-02-022"];

    let c = p.si_value("const.c")?;
    let hbar = p.si_value("const.hbar")?;
    let m_p = p.si_value("const.m_p")?;
    let m_n = p.si_value("const.m_n")?;
    let m_d = p.si_value("micro.nuclear.m_d")?;
    let m_pi = p.si_value("micro.pion.mass_charged")?;
    let scale = p.get_f64("micro.strong.potential.scale")?;
    let m_pi_mass = Mass::new(m_pi);

    let mut yukawa = Vec::new();
    for i in 0..=35 {
        let r_fm = 0.5 + f64::from(i) * 0.1;
        let r = Length::new(r_fm * 1.0e-15);
        let v = yukawa_potential(scale, r, m_pi_mass, hbar, c).map_err(m_err)?;
        yukawa.push((r_fm, v.value() / (1.0e6 * EV_J)));
    }

    let semi = SemiEmpirical::standard(EV_J);
    let mp = Mass::new(m_p);
    let mn = Mass::new(m_n);
    let md = Mass::new(m_d);
    let mut binding = Vec::new();
    let deuteron = deuteron_binding(mp, mn, md, c).map_err(m_err)?;
    binding.push((2.0, deuteron.value() / (2.0 * 1.0e6 * EV_J)));
    let mut best_b = f64::NEG_INFINITY;
    let mut peak_a = 0.0;
    let mut peak_ba = 0.0;
    for a in (4..=260_u32).step_by(2) {
        let mut best_for_a = f64::NEG_INFINITY;
        for z in 0..=a {
            let b = semi.binding(z, a - z).map_err(m_err)?.value();
            if b > best_for_a {
                best_for_a = b;
            }
        }
        let ba = best_for_a / (f64::from(a) * 1.0e6 * EV_J);
        if ba > best_b {
            best_b = ba;
            peak_a = f64::from(a);
            peak_ba = ba;
        }
        binding.push((f64::from(a), ba));
    }

    let lambda_model = mediator_range(m_pi_mass, hbar, c)
        .map_err(m_err)?
        .ok_or_else(|| LabError("pion must be massive".into()))?;
    let r1 = Length::new(1.0e-15);
    let r2 = Length::new(2.0e-15);
    let v1 = yukawa_potential(1.0, r1, m_pi_mass, hbar, c).map_err(m_err)?;
    let v2 = yukawa_potential(1.0, r2, m_pi_mass, hbar, c).map_err(m_err)?;
    let decay_slope = -((-v2.value() * 2.0e-15).ln() - (-v1.value() * 1.0e-15).ln()) / 1.0e-15;

    let checks = vec![
        Check::relative(
            "deuteron binding energy from mass difference (MeV)",
            terms_binding,
            (
                Evidence::Measured,
                "CODATA 2018 deuteron binding 2.224566 MeV (card PH-02-022, unverified)",
            ),
            deuteron.value() / (1.0e6 * EV_J),
            2.224_566,
            1.0e-5,
        ),
        Check::absolute(
            "semi-empirical maximum B/A (MeV)",
            terms_binding,
            (
                Evidence::Measured,
                "observed maximum B/A ~8.8 MeV near iron (card PH-02-022, unverified)",
            ),
            peak_ba,
            8.8,
            0.3,
        ),
        Check::absolute(
            "mass number of the B/A maximum",
            terms_binding,
            (
                Evidence::Measured,
                "B/A peaks near Fe-56 (card PH-02-022, unverified)",
            ),
            peak_a,
            56.0,
            10.0,
        ),
        Check::relative(
            "pion exchange range hbar/(m_pi c) (fm)",
            terms_strong,
            (
                Evidence::Analytic,
                "hbar c/(m_pi c^2) = 197.327 MeV fm / 139.570 MeV = 1.414 fm (card PH-02-003, unverified)",
            ),
            lambda_model.value() / 1.0e-15,
            1.413_816_9,
            1.0e-4,
        ),
        Check::relative(
            "Yukawa exponential decay slope (1/fm)",
            terms_strong,
            (
                Evidence::Convergence,
                "logarithmic slope of r V(r) gives -1/lambda, lambda = hbar/(m_pi c)",
            ),
            decay_slope,
            1.0 / 1.413_816_9e-15,
            1.0e-4,
        ),
    ];

    Ok(LabOutput {
        series: vec![
            Series::new(
                "yukawa_potential",
                "r (fm)",
                "V(r) with g^2 = scale (MeV)",
                yukawa,
            ),
            Series::new(
                "nuclear_binding_per_nucleon",
                "mass number A",
                "binding energy B/A (MeV)",
                binding,
            ),
        ],
        checks,
        warnings: vec![
            "semi-empirical coefficients are the standard Krane table (unverified) and ignore shell effects".into(),
            "the absolute Yukawa strength g^2 is a phenomenological scale; the card checks only its range and shape".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: confinement and asymptotic freedom
// Terms: PH-02-031, PH-02-032
// ---------------------------------------------------------------------------

const QCD_PARAMS: &[&str] = &[
    "const.hbar",
    "const.c",
    "const.e",
    "micro.confinement.sigma",
    "micro.confinement.alpha_s",
    "micro.qcd.alpha_s_mz",
    "micro.gauge.mz",
];

fn rk4_one_loop(alpha0: f64, e_ref: f64, q: f64, n_f: u32, steps: u32) -> f64 {
    let t0 = e_ref.ln();
    let t1 = q.ln();
    let h = (t1 - t0) / f64::from(steps);
    let b0 = crate::particles::qcd_beta0(n_f);
    let derivative = |a: f64| -(b0 / (2.0 * PI)) * a * a;
    let mut a = alpha0;
    for _ in 0..steps {
        let k1 = derivative(a);
        let k2 = derivative(a + 0.5 * h * k1);
        let k3 = derivative(a + 0.5 * h * k2);
        let k4 = derivative(a + h * k3);
        a += h * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0;
    }
    a
}

fn qcd_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_conf = &["PH-02-031"];
    let terms_run = &["PH-02-032"];

    let c = p.si_value("const.c")?;
    let hbar = p.si_value("const.hbar")?;
    let e_charge = p.si_value("const.e")?;
    let sigma = p.si_value("micro.confinement.sigma")?;
    let alpha_conf = p.get_f64("micro.confinement.alpha_s")?;
    let alpha_mz = p.get_f64("micro.qcd.alpha_s_mz")?;
    let m_z = p.si_value("micro.gauge.mz")?;
    let e_ref = Energy::new(m_z * c * c);
    let thresholds = qcd_thresholds();

    let mut cornell = Vec::new();
    for i in 0..=39 {
        let r_fm = 0.05 + f64::from(i) * 0.05;
        let v = cornell_potential(
            Length::new(r_fm * 1.0e-15),
            alpha_conf,
            Force::new(sigma),
            hbar,
            c,
        )
        .map_err(m_err)?;
        cornell.push((r_fm, v.value() / (1.0e6 * e_charge)));
    }

    let mut running = Vec::new();
    for i in 0..=25 {
        let log_q = 0.477 + f64::from(i) * 0.1;
        let q_gev = 10.0_f64.powf(log_q);
        let q_j = Energy::new(q_gev * 1.0e9 * e_charge);
        let a = alpha_s_two_loop(alpha_mz, e_ref, q_j, &thresholds, 128).map_err(m_err)?;
        running.push((log_q, a));
    }

    // Long-distance Cornell slope (equality with sigma) by central difference.
    let r_slope = Length::new(200.0e-15);
    let dr = Length::new(0.01e-15);
    let r_plus = Length::new(r_slope.value() + dr.value());
    let r_minus = Length::new(r_slope.value() - dr.value());
    let v_plus =
        cornell_potential(r_plus, alpha_conf, Force::new(sigma), hbar, c).map_err(m_err)?;
    let v_minus =
        cornell_potential(r_minus, alpha_conf, Force::new(sigma), hbar, c).map_err(m_err)?;
    let slope = (v_plus.value() - v_minus.value()) / (2.0 * dr.value());

    // Independent one-loop RK4 integration in the lab.
    let alpha_ana =
        alpha_s_one_loop(alpha_mz, e_ref, Energy::new(10.0e9 * e_charge), 5).map_err(m_err)?;
    let alpha_rk4 = rk4_one_loop(alpha_mz, e_ref.value(), 10.0e9 * e_charge, 5, 512);

    // Monotonic decrease of the two-loop curve with Q.
    let mut max_upward = f64::NEG_INFINITY;
    for w in running.windows(2) {
        max_upward = max_upward.max(w[1].1 - w[0].1);
    }
    let monotonic_slack = max_upward.max(0.0);

    // Continuity at the b-quark threshold.
    let thr = thresholds[1].value();
    let below = alpha_s_two_loop(
        alpha_mz,
        e_ref,
        Energy::new(thr * (1.0 - 1.0e-6)),
        &thresholds,
        128,
    )
    .map_err(m_err)?;
    let above = alpha_s_two_loop(
        alpha_mz,
        e_ref,
        Energy::new(thr * (1.0 + 1.0e-6)),
        &thresholds,
        128,
    )
    .map_err(m_err)?;
    let threshold_jump = (above - below).abs();

    let expected_sigma = 0.18 * GEV_J * GEV_J / (HBAR_CODATA * C_SI);

    let checks = vec![
        Check::relative(
            "Cornell long-distance slope dV/dr (N)",
            terms_conf,
            (
                Evidence::Analytic,
                "d(-(4/3) alpha_s hbar c/r + sigma r)/dr -> sigma = 0.18 GeV^2 (card PH-02-031, unverified)",
            ),
            slope,
            expected_sigma,
            1.0e-4,
        ),
        Check::relative(
            "one-loop alpha_s vs independent RK4 integration",
            terms_run,
            (
                Evidence::Convergence,
                "RK4 integration of d alpha_s/d ln Q = -(beta_0/2pi) alpha_s^2, 512 steps, at Q = 10 GeV",
            ),
            alpha_ana,
            alpha_rk4,
            1.0e-6,
        ),
        Check::absolute(
            "largest upward step of alpha_s(Q) across Q grid",
            terms_run,
            (
                Evidence::Invariant,
                "asymptotic freedom: alpha_s decreases monotonically with Q",
            ),
            monotonic_slack,
            0.0,
            0.0,
        ),
        Check::absolute(
            "alpha_s discontinuity across the b threshold",
            terms_run,
            (
                Evidence::Invariant,
                "alpha_s is continuous when n_f switches at the threshold",
            ),
            threshold_jump,
            0.0,
            1.0e-5,
        ),
    ];

    Ok(LabOutput {
        series: vec![
            Series::new(
                "cornell_potential",
                "r (fm)",
                "V(r) (MeV)",
                cornell,
            ),
            Series::new(
                "alpha_s_running",
                "log10(Q / GeV)",
                "alpha_s(Q) (1)",
                running,
            ),
        ],
        checks,
        warnings: vec![
            "perturbative running is only valid for Q >> Lambda_QCD; Q < 2 GeV is not plotted".into(),
            "quark thresholds use PDG mass values marked unverified; the string tension temperature dependence is omitted".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 4: quarks, Lund hadronisation and the QGP equation of state
// Terms: PH-02-005, PH-02-033, PH-02-034
// ---------------------------------------------------------------------------

const HADRONS_PARAMS: &[&str] = &[
    "const.c",
    "const.hbar",
    "const.e",
    "micro.quark.m_u",
    "micro.quark.m_d",
    "micro.quark.m_s",
    "micro.lund.a",
    "micro.lund.b",
    "micro.lund.m_perp",
    "micro.qgp.tc",
    "micro.qgp.dof",
];

fn quarks_hadrons(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_quark = &["PH-02-005"];
    let terms_lund = &["PH-02-033"];
    let terms_qgp = &["PH-02-034"];

    let c = p.si_value("const.c")?;
    let hbar = p.si_value("const.hbar")?;
    let e_charge = p.si_value("const.e")?;
    let k_b = K_B_CODATA;
    let m_u = p.si_value("micro.quark.m_u")?;
    let m_d = p.si_value("micro.quark.m_d")?;
    let m_s = p.si_value("micro.quark.m_s")?;
    let a = p.get_f64("micro.lund.a")?;
    let b = p.si_value("micro.lund.b")?;
    let m_perp = p.si_value("micro.lund.m_perp")?;
    let t_c = p.si_value("micro.qgp.tc")?;
    let dof = p.get_f64("micro.qgp.dof")?;

    let mut masses = Vec::new();
    for (i, m) in [m_u, m_d, m_s].iter().enumerate() {
        let e = Energy::new(m * c * c);
        masses.push((i as f64, e.value() / (1.0e6 * e_charge)));
    }

    let mut lund = Vec::new();
    for i in 1..20 {
        let z = f64::from(i) * 0.05;
        lund.push((z, lund_pdf(z, a, b, Energy::new(m_perp))));
    }

    let mut qgp = Vec::new();
    for i in 5..=20 {
        let t_mev = f64::from(i) * 20.0;
        let t_k = t_mev * 1.0e6 * e_charge / k_b;
        let eps =
            qgp_energy_density_ideal(Temperature::new(t_k), dof, k_b, hbar, c).map_err(m_err)?;
        let gev_fm3 = eps.value() / 1.602_176_634e35;
        qgp.push((t_mev, gev_fm3));
    }

    let mut fraction = Vec::new();
    for i in 4..=16 {
        let peak_mev = f64::from(i) * 25.0;
        let peak_j = peak_mev * 1.0e6 * e_charge;
        let f = if peak_j > t_c {
            1.0 - t_c / peak_j
        } else {
            0.0
        };
        fraction.push((peak_mev, f));
    }

    // Quark charge checks.
    let proton = hadron_charge_e(&[
        (QuarkFlavor::Up, false),
        (QuarkFlavor::Up, false),
        (QuarkFlavor::Down, false),
    ]);
    let neutron = hadron_charge_e(&[
        (QuarkFlavor::Up, false),
        (QuarkFlavor::Down, false),
        (QuarkFlavor::Down, false),
    ]);
    let delta_pp = hadron_charge_e(&[
        (QuarkFlavor::Up, false),
        (QuarkFlavor::Up, false),
        (QuarkFlavor::Up, false),
    ]);
    let pion_plus = hadron_charge_e(&[(QuarkFlavor::Up, false), (QuarkFlavor::Down, true)]);
    // Lund normalisation checked by an independent finer Simpson sum.
    let m_perp_energy = Energy::new(m_perp);
    let norm = lund_normalization(a, b, m_perp_energy).map_err(m_err)?;
    let steps = 4096usize;
    let h = 1.0 / steps as f64;
    let mut simpson = 0.0;
    for i in 0..=steps {
        let z = i as f64 * h;
        let w = if i == 0 || i == steps {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        simpson += w * lund_pdf(z, a, b, m_perp_energy) / norm;
    }
    let integral = simpson * h / 3.0;

    // Fragmentation energy conservation with the deterministic counter RNG.
    let total = Energy::new(10.0 * GEV_J);
    let min_fragment = Energy::new(0.5 * GEV_J);
    let pieces =
        fragment_energies(total, m_perp_energy, a, b, min_fragment, 12_345).map_err(m_err)?;
    let sum: f64 = pieces.iter().map(|e| e.value()).sum();
    let energy_error = ((sum - total.value()) / total.value()).abs();

    // QGP ideal-gas check with an independently counted g = 16 + (7/8) * 36.
    let t200 = 200.0 * 1.0e6 * EV_J / 1.380_649e-23;
    let g_count = 16.0 + (7.0 / 8.0) * 36.0;
    let eps_expected = PI * PI / 30.0 * g_count * (1.380_649e-23 * t200).powi(4)
        / (HBAR_CODATA * C_SI).powi(3)
        / 1.602_176_634e35;
    let eps_model = qgp_energy_density_ideal(Temperature::new(t200), dof, k_b, hbar, c)
        .map_err(m_err)?
        .value()
        / 1.602_176_634e35;
    let t400 = 400.0 * 1.0e6 * EV_J / 1.380_649e-23;
    let eps_400 = qgp_energy_density_ideal(Temperature::new(t400), dof, k_b, hbar, c)
        .map_err(m_err)?
        .value();
    let eps_ratio = eps_400 / (eps_model * 1.602_176_634e35);

    let checks = vec![
        Check::absolute(
            "proton charge from uud (e)",
            terms_quark,
            (Evidence::Analytic, "2/3 + 2/3 - 1/3 = 1 (card PH-02-005)"),
            proton,
            1.0,
            1.0e-12,
        ),
        Check::absolute(
            "neutron charge from udd (e)",
            terms_quark,
            (Evidence::Analytic, "2/3 - 1/3 - 1/3 = 0 (card PH-02-005)"),
            neutron,
            0.0,
            1.0e-12,
        ),
        Check::absolute(
            "Delta++ charge from uuu (e)",
            terms_quark,
            (Evidence::Analytic, "3 * 2/3 = 2 (card PH-02-005)"),
            delta_pp,
            2.0,
            1.0e-12,
        ),
        Check::absolute(
            "pi+ charge from u anti-d (e)",
            terms_quark,
            (Evidence::Analytic, "2/3 + 1/3 = 1 (card PH-02-005)"),
            pion_plus,
            1.0,
            1.0e-12,
        ),
        Check::relative(
            "integral of normalised Lund f(z) over (0,1)",
            terms_lund,
            (
                Evidence::Convergence,
                "Simpson integral with 4096 intervals against model normalisation (2048 intervals)",
            ),
            integral,
            1.0,
            1.0e-4,
        ),
        Check::absolute(
            "fragmentation energy conservation (relative error)",
            terms_lund,
            (
                Evidence::Invariant,
                "sum of fragment energies equals the string energy (RNG seed 12345)",
            ),
            energy_error,
            0.0,
            1.0e-12,
        ),
        Check::relative(
            "QGP ideal-gas energy density at T = 200 MeV (GeV/fm^3)",
            terms_qgp,
            (
                Evidence::Analytic,
                "epsilon = (pi^2/30) g (k_B T)^4/(hbar c)^3 with g = 16 + (7/8)*36 = 47.5 (card PH-02-034)",
            ),
            eps_model,
            eps_expected,
            1.0e-6,
        ),
        Check::relative(
            "QGP ideal-gas T^4 scaling eps(400 MeV)/eps(200 MeV)",
            terms_qgp,
            (
                Evidence::Invariant,
                "ideal-gas energy density scales as T^4",
            ),
            eps_ratio,
            16.0,
            1.0e-10,
        ),
    ];

    Ok(LabOutput {
        series: vec![
            Series::new(
                "quark_mass_energies",
                "flavour index (0 = u, 1 = d, 2 = s)",
                "m c^2 (MeV)",
                masses,
            ),
            Series::new(
                "lund_fragmentation_function",
                "momentum fraction z (1)",
                "f(z) (unnormalised)",
                lund,
            ),
            Series::new(
                "qgp_energy_density",
                "temperature (MeV)",
                "epsilon (GeV/fm^3), ideal gas",
                qgp,
            ),
            Series::new(
                "qgp_volume_fraction",
                "peak temperature (MeV)",
                "hot volume fraction (1)",
                fraction,
            ),
        ],
        checks,
        warnings: vec![
            "quark masses are MS-bar values at 2 GeV and marked unverified; absolute values are scale dependent".into(),
            "the ideal-gas QGP equation of state overestimates the lattice value near T_c (card PH-02-034)".into(),
            "fragmentation uses a single string with the Lund function; cluster hadronisation and decays are outside this lab".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 5: leptons and the Higgs mechanism
// Terms: PH-02-006, PH-02-008
// ---------------------------------------------------------------------------

const LEPTON_HIGGS_PARAMS: &[&str] = &[
    "const.m_e",
    "const.c",
    "const.hbar",
    "const.e",
    "micro.fermion.m_mu",
    "micro.fermion.m_tau",
    "micro.weak.g_f",
    "micro.higgs.lambda",
];

fn leptons_higgs(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_lepton = &["PH-02-006"];
    let terms_higgs = &["PH-02-008"];

    let c = p.si_value("const.c")?;
    let hbar = p.si_value("const.hbar")?;
    let e_charge = p.si_value("const.e")?;
    let m_e = p.si_value("const.m_e")?;
    let m_mu = p.si_value("micro.fermion.m_mu")?;
    let m_tau = p.si_value("micro.fermion.m_tau")?;
    let g_f = p.si_value("micro.weak.g_f")?;
    let lambda = p.get_f64("micro.higgs.lambda")?;

    let lepton_masses = [m_e, m_mu, m_tau];
    let mut masses_mev = Vec::new();
    let mut compton = Vec::new();
    for (i, m) in lepton_masses.iter().enumerate() {
        let energy = Energy::new(m * c * c);
        masses_mev.push((i as f64, energy.value() / (1.0e6 * e_charge)));
        let lambda_c = compton_wavelength(Mass::new(*m), hbar, c).map_err(m_err)?;
        compton.push((i as f64, lambda_c.value() / 1.0e-15));
    }

    let v = higgs_vacuum_expectation(g_f).map_err(m_err)?;
    let mut potential = Vec::new();
    for i in 0..=32 {
        let phi_gev = -400.0 + f64::from(i) * 25.0;
        let phi = Energy::new(phi_gev * 1.0e9 * e_charge);
        let pressure = higgs_potential(phi, v, lambda, hbar, c).map_err(m_err)?;
        let factor = (1.0e9 * e_charge).powi(4) / (hbar * c).powi(3);
        potential.push((phi_gev, pressure.value() / factor));
    }

    let m_mu_over_m_e = m_mu / m_e;
    let lambda_e = compton_wavelength(Mass::new(m_e), hbar, c).map_err(m_err)?;
    let v_gev = v.value() / (1.0e9 * e_charge);
    let m_h_gev = higgs_boson_mass(v, lambda).map_err(m_err)?.value() / (1.0e9 * e_charge);

    // Numerical minimisation of V(phi) in GeV (golden-section search).
    let potential_gev4 = |phi_gev: f64| -> Result<f64, LabError> {
        let phi = Energy::new(phi_gev * 1.0e9 * e_charge);
        let p_val = higgs_potential(phi, v, lambda, hbar, c).map_err(m_err)?;
        let factor = (1.0e9 * e_charge).powi(4) / (hbar * c).powi(3);
        Ok(p_val.value() / factor)
    };
    let mut lo = 50.0_f64;
    let mut hi = 400.0_f64;
    let phi_golden = 0.5 * (5.0_f64.sqrt() - 1.0);
    let mut c_pt = hi - phi_golden * (hi - lo);
    let mut d_pt = lo + phi_golden * (hi - lo);
    let mut fc = potential_gev4(c_pt)?;
    let mut fd = potential_gev4(d_pt)?;
    for _ in 0..120 {
        if fc < fd {
            hi = d_pt;
            d_pt = c_pt;
            fd = fc;
            c_pt = hi - phi_golden * (hi - lo);
            fc = potential_gev4(c_pt)?;
        } else {
            lo = c_pt;
            c_pt = d_pt;
            fc = fd;
            d_pt = lo + phi_golden * (hi - lo);
            fd = potential_gev4(d_pt)?;
        }
    }
    let phi_min = 0.5 * (lo + hi);

    let checks = vec![
        Check::relative(
            "mass ratio m_mu / m_e",
            terms_lepton,
            (
                Evidence::Measured,
                "CODATA 2018 m_mu/m_e = 105.6583755/0.51099895 = 206.7682830 (card PH-02-006, unverified)",
            ),
            m_mu_over_m_e,
            206.768_283_0,
            1.0e-5,
        ),
        Check::relative(
            "electron Compton wavelength hbar/(m_e c) (m)",
            terms_lepton,
            (
                Evidence::Measured,
                "CODATA electron Compton wavelength 3.8616e-13 m (card PH-02-006, unverified)",
            ),
            lambda_e.value(),
            3.861_592_68e-13,
            1.0e-4,
        ),
        Check::relative(
            "Higgs vacuum expectation v from G_F (GeV)",
            terms_higgs,
            (
                Evidence::Measured,
                "PDG 2022 v = 246.22 GeV (card PH-02-008, unverified)",
            ),
            v_gev,
            246.22,
            1.0e-4,
        ),
        Check::relative(
            "numerical minimum of V(phi) vs v (GeV)",
            terms_higgs,
            (
                Evidence::Convergence,
                "golden-section minimisation of V(phi) = (lambda/4)(phi^2 - v^2)^2 gives phi_min = v",
            ),
            phi_min,
            v_gev,
            1.0e-6,
        ),
        Check::relative(
            "Higgs mass from m_H = v sqrt(2 lambda) (GeV)",
            terms_higgs,
            (
                Evidence::Measured,
                "PDG 2022 m_H ~ 125.25 GeV (card PH-02-008, 125 GeV scale, unverified)",
            ),
            m_h_gev,
            125.25,
            0.01,
        ),
    ];

    Ok(LabOutput {
        series: vec![
            Series::new(
                "lepton_mass_spectrum",
                "generation index (0 = e, 1 = mu, 2 = tau)",
                "m c^2 (MeV)",
                masses_mev,
            ),
            Series::new(
                "lepton_compton_wavelength",
                "generation index (0 = e, 1 = mu, 2 = tau)",
                "hbar/(m c) (fm)",
                compton,
            ),
            Series::new(
                "higgs_potential",
                "field phi (GeV)",
                "V(phi) (GeV^4)",
                potential,
            ),
        ],
        checks,
        warnings: vec![
            "the Higgs potential uses the tree-level form with a 1/4 quartic convention; radiative corrections are not modelled".into(),
            "m_H is derived from lambda; the comparison with the measured 125.25 GeV is approximate (unverified input)".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 6: antimatter, annihilation and pair production
// Terms: PH-02-009, PH-02-010, PH-02-011
// ---------------------------------------------------------------------------

const ANTIMATTER_PARAMS: &[&str] = &[
    "const.m_e",
    "const.c",
    "const.hbar",
    "const.e",
    "const.alpha",
    "const.m_p",
    "micro.antimatter.cpt.mass_asymmetry",
];

fn antimatter(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_anti = &["PH-02-009"];
    let terms_ann = &["PH-02-010"];
    let terms_pair = &["PH-02-011"];

    let c = p.si_value("const.c")?;
    let hbar = p.si_value("const.hbar")?;
    let e_charge = p.si_value("const.e")?;
    let alpha = p.get_f64("const.alpha")?;
    let m_e = p.si_value("const.m_e")?;
    let m_p = p.si_value("const.m_p")?;
    let asymmetry = p.get_f64("micro.antimatter.cpt.mass_asymmetry")?;

    let electron = Particle {
        mass_energy: Energy::new(m_e * c * c),
        charge_e: -1.0,
        lepton_number: 1,
        baryon_number: 0,
    };
    let positron = antiparticle(&electron, asymmetry);
    let proton = Particle {
        mass_energy: Energy::new(m_p * c * c),
        charge_e: 1.0,
        lepton_number: 0,
        baryon_number: 1,
    };

    let pair_rest = Energy::new(electron.mass_energy.value() + positron.mass_energy.value());
    let photons = two_photon_annihilation_at_rest(positron.mass_energy, electron.mass_energy)
        .map_err(m_err)?;
    let line_mev = photons[0].value() / (1.0e6 * e_charge);

    let mut spectrum = Vec::new();
    for i in 0..=40 {
        let e_mev = 0.4 + f64::from(i) * 0.005;
        let width = 0.005;
        let intensity = (-((e_mev - line_mev) / width).powi(2)).exp();
        spectrum.push((e_mev, intensity));
    }

    let r_e = classical_electron_radius(alpha, hbar, Mass::new(m_e), c).map_err(m_err)?;
    let mut sigma_curve = Vec::new();
    for i in 0..=12 {
        let log_beta = -4.0 + f64::from(i) * 0.25;
        let beta = 10.0_f64.powf(log_beta);
        let sigma =
            annihilation_cross_section(Velocity::new(beta * c), r_e, c, 1.0).map_err(m_err)?;
        sigma_curve.push((log_beta, sigma.value().log10()));
    }

    let mut thresholds = Vec::new();
    for a in [1_u32, 4, 12, 56, 208] {
        let target = Energy::new(f64::from(a) * proton.mass_energy.value());
        let thr = pair_production_threshold(pair_rest, target).map_err(m_err)?;
        thresholds.push((f64::from(a), thr.value() / (1.0e6 * e_charge)));
    }

    // Measurements and checks.
    let charge_sum = electron.charge_e + positron.charge_e;
    let mass_ratio = positron.mass_energy.value() / electron.mass_energy.value();

    let beta_check = 1.0e-3;
    let v_check = Velocity::new(beta_check * c);
    let sigma_check = annihilation_cross_section(v_check, r_e, c, 1.0).map_err(m_err)?;
    let sigma_v = sigma_check.value() * v_check.value();
    let r_e_literal = 2.817_940_326_2e-15;
    let expected_sigma_v = PI * r_e_literal * r_e_literal * C_SI;

    let heavy_target = Energy::new(1.0e6 * proton.mass_energy.value());
    let heavy_thr = pair_production_threshold(pair_rest, heavy_target).map_err(m_err)?;

    // Independent check: bisection root of the invariant-mass threshold
    // s = M^2 + 2 M E_gamma = (M + E_pair)^2 for a proton target.
    let m_target = proton.mass_energy.value();
    let s_thr = (m_target + pair_rest.value()).powi(2);
    let mut lo = 0.0_f64;
    let mut hi = 1.0e-12_f64;
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        let s = m_target * m_target + 2.0 * m_target * mid;
        if s < s_thr {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let root = 0.5 * (lo + hi);
    let proton_target = Energy::new(m_target);
    let model_thr = pair_production_threshold(pair_rest, proton_target).map_err(m_err)?;
    let root_rel_err = (model_thr.value() - root).abs() / root;

    let checks = vec![
        Check::absolute(
            "charge of electron + positron (e)",
            terms_anti,
            (
                Evidence::Invariant,
                "charge conjugation reverses additive charge: (-1) + (+1) = 0",
            ),
            charge_sum,
            0.0,
            1.0e-15,
        ),
        Check::absolute(
            "antiparticle / particle mass ratio at default asymmetry",
            terms_anti,
            (
                Evidence::Invariant,
                "CPT: antiparticle mass equals particle mass when mass_asymmetry = 0",
            ),
            mass_ratio,
            1.0,
            1.0e-12,
        ),
        Check::relative(
            "two-photon annihilation energy at rest (MeV)",
            terms_ann,
            (
                Evidence::Measured,
                "m_e c^2 = 0.51099895 MeV (CODATA 2018, card PH-02-010, unverified)",
            ),
            line_mev,
            0.510_998_95,
            1.0e-5,
        ),
        Check::relative(
            "Dirac low-velocity annihilation sigma v (m^3/s)",
            terms_ann,
            (
                Evidence::Analytic,
                "sigma v = pi r_e^2 c with r_e = 2.8179403262e-15 m (Dirac 1930, card PH-02-010, unverified)",
            ),
            sigma_v,
            expected_sigma_v,
            1.0e-4,
        ),
        Check::relative(
            "pair threshold for a heavy target (MeV)",
            terms_pair,
            (
                Evidence::Measured,
                "2 m_e c^2 = 1.02199790 MeV (CODATA 2018, card PH-02-011, unverified)",
            ),
            heavy_thr.value() / (1.0e6 * e_charge),
            1.021_997_90,
            1.0e-5,
        ),
        Check::absolute(
            "pair threshold vs invariant-mass bisection root (relative)",
            terms_pair,
            (
                Evidence::Convergence,
                "bisection of s = M^2 + 2 M E_gamma = (M + E_pair)^2 for a proton target",
            ),
            root_rel_err,
            0.0,
            1.0e-10,
        ),
    ];

    Ok(LabOutput {
        series: vec![
            Series::new(
                "annihilation_line_spectrum",
                "photon energy (MeV)",
                "relative line intensity (1)",
                spectrum,
            ),
            Series::new(
                "annihilation_cross_section",
                "log10(v / c)",
                "log10(sigma / m^2)",
                sigma_curve,
            ),
            Series::new(
                "pair_production_threshold",
                "target mass number A (m_target = A m_p)",
                "threshold energy (MeV)",
                thresholds,
            ),
        ],
        checks,
        warnings: vec![
            "three-photon orthopositronium decay and Bethe-Heitler differential cross sections are outside this lab".into(),
            "pair thresholds use a point target approximated by A m_p; nuclear binding and form factors are neglected".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 7: Casimir effect
// Terms: PH-02-037
// ---------------------------------------------------------------------------

const CASIMIR_PARAMS: &[&str] = &["const.hbar", "const.c", "micro.casimir.scale"];

fn casimir_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_casimir = &["PH-02-037"];
    let hbar = p.si_value("const.hbar")?;
    let c = p.si_value("const.c")?;
    let scale = p.get_f64("micro.casimir.scale")?;

    let mut curve = Vec::new();
    for i in 1..=30 {
        let d_um = 0.02 * 1.3_f64.powi(i);
        if d_um > 20.0 {
            break;
        }
        let d = Length::new(d_um * 1.0e-6);
        let pressure = casimir_pressure(d, hbar, c, scale).map_err(m_err)?;
        curve.push((d_um, pressure.value().abs().log10()));
    }

    let d1 = Length::new(1.0e-6);
    let d2 = Length::new(2.0e-6);
    let p1 = casimir_pressure(d1, hbar, c, scale).map_err(m_err)?;
    let p2 = casimir_pressure(d2, hbar, c, scale).map_err(m_err)?;
    let scaling = p1.value() / p2.value();
    let numeric = casimir_pressure_numeric(d1, hbar, c, scale).map_err(m_err)?;
    let expected_at_1um = PI * PI * HBAR_CODATA * C_SI / (240.0 * 1.0e-24);

    let checks = vec![
        Check::relative(
            "Casimir pressure magnitude at 1 um from -dV/dd numerical derivative (Pa)",
            terms_casimir,
            (
                Evidence::Convergence,
                "central derivative of E/A = -pi^2 hbar c/(720 d^3) vs analytic -pi^2 hbar c/(240 d^4)",
            ),
            numeric.value().abs(),
            expected_at_1um,
            1.0e-5,
        ),
        Check::relative(
            "Casimir pressure scaling P(d)/P(2d)",
            terms_casimir,
            (
                Evidence::Analytic,
                "ideal-plate pressure scales as d^-4 (Casimir 1948)",
            ),
            scaling,
            16.0,
            1.0e-9,
        ),
        Check::absolute(
            "sign of the Casimir pressure (negative = attraction)",
            terms_casimir,
            (Evidence::Invariant, "plates attract: F/A < 0 for d > 0"),
            p1.value().signum(),
            -1.0,
            0.0,
        ),
    ];

    Ok(LabOutput {
        series: vec![Series::new(
            "casimir_pressure_vs_distance",
            "plate separation d (um)",
            "log10(|P| / Pa)",
            curve,
        )],
        checks,
        warnings: vec![
            "ideal conductors only: finite conductivity and thermal corrections (Lifshitz, T > 0) are not included".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 8: Lamb shift
// Terms: PH-02-038
// ---------------------------------------------------------------------------

const LAMB_PARAMS: &[&str] = &[
    "const.h",
    "const.c",
    "const.e",
    "const.m_e",
    "const.alpha",
    "micro.qed.lamb_shift_frequency",
];

fn lamb_shift(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_lamb = &["PH-02-038"];
    let h = p.si_value("const.h")?;
    let c = p.si_value("const.c")?;
    let e_charge = p.si_value("const.e")?;
    let m_e = p.si_value("const.m_e")?;
    let alpha = p.get_f64("const.alpha")?;
    let freq = p.si_value("micro.qed.lamb_shift_frequency")?;

    let mass_energy = Energy::new(m_e * c * c);
    let e_1s = dirac_hydrogen_level(1, 0.5, 1.0, mass_energy, alpha).map_err(m_err)?;
    let e_2s_dirac = dirac_hydrogen_level(2, 0.5, 1.0, mass_energy, alpha).map_err(m_err)?;
    let e_2p12 = dirac_hydrogen_level(2, 0.5, 1.0, mass_energy, alpha).map_err(m_err)?;
    let e_2p32 = dirac_hydrogen_level(2, 1.5, 1.0, mass_energy, alpha).map_err(m_err)?;
    let shift_energy = photon_energy(Frequency::new(freq), h);
    let e_2s = Energy::new(e_2s_dirac.value() + shift_energy.value());

    let levels = vec![
        (1.0, e_1s.value() / e_charge),
        (2.0, e_2s.value() / e_charge),
        (3.0, e_2p12.value() / e_charge),
        (4.0, e_2p32.value() / e_charge),
    ];

    let mut spectrum = Vec::new();
    let mut energy_curve = Vec::new();
    let mut wavelength_curve = Vec::new();
    let center_ghz = freq / 1.0e9;
    for i in 0..=14 {
        let ghz = 1040.0 + f64::from(i) * 2.5;
        let width_ghz = 0.5;
        spectrum.push((ghz, (-((ghz - center_ghz) / width_ghz).powi(2)).exp()));
        let e = photon_energy(Frequency::new(ghz * 1.0e9), h);
        energy_curve.push((ghz, e.value() / e_charge * 1.0e6));
        let lambda = photon_wavelength(Frequency::new(ghz * 1.0e9), c).map_err(m_err)?;
        wavelength_curve.push((ghz, lambda.value() * 100.0));
    }

    let degeneracy = (e_2s_dirac.value() - e_2p12.value()) / e_charge;
    let photon_e = photon_energy(Frequency::new(freq), h).value() / e_charge;
    let lambda_model = photon_wavelength(Frequency::new(freq), c).map_err(m_err)?;
    let fine_split = (e_2p32.value() - e_2p12.value()) / e_charge;
    let fine_expected = m_e * c * c * alpha.powi(4) / 32.0 / e_charge;

    let checks = vec![
        Check::absolute(
            "Dirac 2S1/2 - 2P1/2 degeneracy (eV)",
            terms_lamb,
            (
                Evidence::Analytic,
                "Dirac fine structure depends only on n and j: 2S1/2 and 2P1/2 are degenerate (card PH-02-038 T0)",
            ),
            degeneracy,
            0.0,
            1.0e-20,
        ),
        Check::relative(
            "Lamb photon energy h nu (eV)",
            terms_lamb,
            (
                Evidence::Analytic,
                "h * 1057.845 MHz = 4.375e-6 eV (card PH-02-038)",
            ),
            photon_e,
            4.375e-6,
            1.0e-4,
        ),
        Check::relative(
            "Lamb transition wavelength c/nu (m)",
            terms_lamb,
            (
                Evidence::Analytic,
                "c / 1057.845 MHz = 28.34 cm (card PH-02-038)",
            ),
            lambda_model.value(),
            0.2834,
            1.0e-4,
        ),
        Check::relative(
            "Dirac 2P3/2 - 2P1/2 fine splitting (eV)",
            terms_lamb,
            (
                Evidence::Analytic,
                "leading fine structure m_e c^2 alpha^4 / 32",
            ),
            fine_split,
            fine_expected,
            1.0e-9,
        ),
    ];

    Ok(LabOutput {
        series: vec![
            Series::new(
                "hydrogen_n2_levels",
                "level index (1 = 1S1/2, 2 = 2S1/2 + Lamb, 3 = 2P1/2, 4 = 2P3/2)",
                "energy (eV)",
                levels,
            ),
            Series::new(
                "lamb_line_spectrum",
                "frequency (GHz)",
                "relative line intensity (1)",
                spectrum,
            ),
            Series::new(
                "lamb_photon_energy",
                "frequency (GHz)",
                "photon energy (ueV)",
                energy_curve,
            ),
            Series::new(
                "lamb_wavelength",
                "frequency (GHz)",
                "wavelength (cm)",
                wavelength_curve,
            ),
        ],
        checks,
        warnings: vec![
            "the Lamb shift is inserted as the measured frequency from the parameter; the Bethe self-energy integral is not re-derived".into(),
            "the Dirac level uses the O((Z alpha)^2) fine-structure expansion and neglects nuclear size and recoil".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 9: CP violation in the CKM matrix
// Terms: PH-02-039
// ---------------------------------------------------------------------------

const CP_PARAMS: &[&str] = &["micro.cp.phase.scale"];

fn cp_violation(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms_cp = &["PH-02-039"];
    let phase_scale = p.get_f64("micro.cp.phase.scale")?;

    let mut curve = Vec::new();
    for i in 0..=20 {
        let eta = f64::from(i) * 0.05;
        let matrix =
            ckm_matrix(CKM_LAMBDA, CKM_A, CKM_RHO_BAR, eta * phase_scale).map_err(m_err)?;
        curve.push((eta, jarlskog_invariant(&matrix)));
    }

    let matrix =
        ckm_matrix(CKM_LAMBDA, CKM_A, CKM_RHO_BAR, CKM_ETA_BAR * phase_scale).map_err(m_err)?;
    let j_value = jarlskog_invariant(&matrix);

    // Independent unitarity check: max |(V V^dagger)_ij - delta_ij|.
    let mut unitarity = 0.0_f64;
    for i in 0..3 {
        for j in 0..3 {
            let mut sum = Complex64::ZERO;
            for (left, right) in matrix[i].iter().zip(matrix[j].iter()) {
                sum = sum + *left * right.conj();
            }
            let target = if i == j {
                Complex64::ONE
            } else {
                Complex64::ZERO
            };
            unitarity = unitarity.max((sum - target).abs());
        }
    }

    let matrix_eta0 = ckm_matrix(CKM_LAMBDA, CKM_A, CKM_RHO_BAR, 0.0).map_err(m_err)?;
    let j_eta0 = jarlskog_invariant(&matrix_eta0);

    let eta_used = CKM_ETA_BAR * phase_scale;
    let leading = CKM_A * CKM_A * CKM_LAMBDA.powi(6) * eta_used;

    let checks = vec![
        Check::absolute(
            "max |(V V^dagger) - 1|",
            terms_cp,
            (
                Evidence::Invariant,
                "CKM matrix from the exact unitary standard parametrisation satisfies V V^dagger = 1",
            ),
            unitarity,
            0.0,
            1.0e-12,
        ),
        Check::relative(
            "Jarlskog invariant J vs PDG fit",
            terms_cp,
            (
                Evidence::Measured,
                "PDG CKM fit J ~ 3.0e-5 (card PH-02-039, unverified)",
            ),
            j_value,
            3.0e-5,
            0.05,
        ),
        Check::absolute(
            "Jarlskog invariant when eta_bar = 0",
            terms_cp,
            (
                Evidence::Invariant,
                "CP is conserved (J = 0) when the CKM phase vanishes",
            ),
            j_eta0,
            0.0,
            1.0e-18,
        ),
        Check::relative(
            "Jarlskog J vs Wolfenstein leading term A^2 lambda^6 eta_bar",
            terms_cp,
            (
                Evidence::Analytic,
                "Wolfenstein leading term; O(lambda^2) corrections are about 2.7%",
            ),
            j_value,
            leading,
            0.04,
        ),
    ];

    Ok(LabOutput {
        series: vec![Series::new(
            "jarlskog_vs_eta",
            "eta_bar (scaled by phase parameter)",
            "Jarlskog invariant J (1)",
            curve,
        )],
        checks,
        warnings: vec![
            "CKM parameters are embedded PDG fit values marked unverified; the hadronic matrix element of epsilon_K is not computed".into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Registry of labs
// ---------------------------------------------------------------------------

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "micro.particles.interactions",
            title: "4つの基本相互作用の強さと到達距離",
            terms: &["PH-02-001", "PH-02-002", "PH-02-004", "PH-02-007"],
            params: INTERACTIONS_PARAMS,
            run: interactions,
        },
        Lab {
            id: "micro.particles.strong_binding",
            title: "湯川型核力と原子核の結合エネルギー",
            terms: &["PH-02-003", "PH-02-022"],
            params: STRONG_PARAMS,
            run: strong_binding,
        },
        Lab {
            id: "micro.particles.qcd",
            title: "色の閉じ込めと漸近的自由性",
            terms: &["PH-02-031", "PH-02-032"],
            params: QCD_PARAMS,
            run: qcd_lab,
        },
        Lab {
            id: "micro.particles.quarks_hadrons",
            title: "クォーク・ハドロン化・QGP",
            terms: &["PH-02-005", "PH-02-033", "PH-02-034"],
            params: HADRONS_PARAMS,
            run: quarks_hadrons,
        },
        Lab {
            id: "micro.particles.leptons_higgs",
            title: "レプトンとヒッグス機構",
            terms: &["PH-02-006", "PH-02-008"],
            params: LEPTON_HIGGS_PARAMS,
            run: leptons_higgs,
        },
        Lab {
            id: "micro.particles.antimatter",
            title: "反粒子・対消滅・対生成",
            terms: &["PH-02-009", "PH-02-010", "PH-02-011"],
            params: ANTIMATTER_PARAMS,
            run: antimatter,
        },
        Lab {
            id: "micro.particles.casimir",
            title: "カシミール効果",
            terms: &["PH-02-037"],
            params: CASIMIR_PARAMS,
            run: casimir_lab,
        },
        Lab {
            id: "micro.particles.lamb_shift",
            title: "水素のラムシフト",
            terms: &["PH-02-038"],
            params: LAMB_PARAMS,
            run: lamb_shift,
        },
        Lab {
            id: "micro.particles.cp_violation",
            title: "CKM 行列の CP 対称性の破れ",
            terms: &["PH-02-039"],
            params: CP_PARAMS,
            run: cp_violation,
        },
    ]
}
