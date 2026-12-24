//! Phenomenon labs of T-0376: metabolism, enzyme kinetics, oxygen transport, photosynthesis,
//! homeostasis, respiration and fermentation (ADR-0008).

use crate::metabolism::{
    ArealMolarRate, CARBON_DIOXIDE, ETHANOL, FarquharParams, GLUCOSE, GLUCOSE_COMBUSTION,
    HB_STANDARD, HILL_N_STANDARD, HUFNER, LACTATE, MOLAR_VOLUME_STP, Mechanism, MolarConcentration,
    MolarEnergy, MolarRateDensity, O2_SOLUBILITY, OXYGEN, P50_STANDARD, WATER,
    assimilation_enthalpy, element_residual, emission_line_shape, energy_partition, heat_rate,
    hill_relaxation, hill_saturation, integrate_first_order, integrate_mm_depletion,
    integrate_proportional_control, leaf_reflectance, michaelis_menten, net_assimilation,
    oxygen_content, photon_molar_energy, photons_emitted, simulate_mechanism, simulate_nadh,
};
use echo_core::units::{AmountOfSubstance, Density, Length, Pressure, Temperature, Time};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

const MMHG_PA: f64 = 133.322;

/// Steady-state fraction of Rubisco in the carboxylating complex, from the mass-action
/// binding scheme E + C <-> EC -> E + P, E + O <-> EO (dimensionless x = C/K_c, y = O/K_o).
/// Integrated as an ODE so that the closed-form W_c check has an independent numerical route.
fn rubisco_binding_steady(x: f64, y: f64) -> f64 {
    let derivative = |ec: f64, eo: f64| {
        let e = 1.0 - ec - eo;
        (2.0 * x * e - 2.0 * ec, y * e - eo)
    };
    let (mut ec, mut eo) = (0.0, 0.0);
    let h = 0.002;
    for _ in 0..4000 {
        let (k1c, k1o) = derivative(ec, eo);
        let (k2c, k2o) = derivative(ec + 0.5 * h * k1c, eo + 0.5 * h * k1o);
        let (k3c, k3o) = derivative(ec + 0.5 * h * k2c, eo + 0.5 * h * k2o);
        let (k4c, k4o) = derivative(ec + h * k3c, eo + h * k3o);
        ec += h / 6.0 * (k1c + 2.0 * k2c + 2.0 * k3c + k4c);
        eo += h / 6.0 * (k1o + 2.0 * k2o + 2.0 * k3o + k4o);
    }
    ec
}

// ---------------------------------------------------------------------------
// PH-14-022: enzyme kinetics and luminescence
// ---------------------------------------------------------------------------

fn enzyme(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-022"];
    let kcat_scale = p.si_value("bio.metabolism.enzyme_kcat_scale")?;
    let km_scale = p.si_value("bio.metabolism.enzyme_km_scale")?;
    let n_a = p.si_value("const.N_A")?;

    let k_cat = 10.0 * kcat_scale; // s^-1 (lab model value, source in params)
    let k_m = 0.5 * km_scale; // mol m^-3
    let e_total = 1.0e-3; // mol m^-3
    let s0 = 1.0; // mol m^-3
    let k1 = 1.0e4; // m^3 mol^-1 s^-1
    let k_minus1 = (k_m * k1 - k_cat).max(1.0e-6); // K_m = (k_-1 + k_cat) / k1
    let mechanism = Mechanism {
        k1,
        k_minus1,
        k_cat,
    };
    let dt = 5.0e-5; // s
    let steps = 2000; // 0.1 s
    let path = simulate_mechanism(
        MolarConcentration::new(s0),
        MolarConcentration::new(e_total),
        &mechanism,
        Time::new(dt),
        steps,
    );

    let i1 = 800;
    let i2 = 1200;
    let a = path
        .get(i1)
        .ok_or_else(|| LabError("missing mechanism sample".into()))?;
    let b = path
        .get(i2)
        .ok_or_else(|| LabError("missing mechanism sample".into()))?;
    let rate = (b.product.value() - a.product.value()) / (b.time.value() - a.time.value());
    let s_mid = 0.5 * (a.substrate.value() + b.substrate.value());
    let rate_expected = k_cat * e_total * s_mid / (k_m + s_mid);

    let max_e_drift = path
        .iter()
        .map(|s| ((s.free_enzyme.value() + s.complex.value() - e_total) / e_total).abs())
        .fold(0.0, f64::max);
    let max_s_drift = path
        .iter()
        .map(|s| ((s.substrate.value() + s.complex.value() + s.product.value() - s0) / s0).abs())
        .fold(0.0, f64::max);

    let v_max = MolarRateDensity::new(k_cat * e_total);
    let v_at_km = michaelis_menten(
        MolarConcentration::new(k_m),
        v_max,
        MolarConcentration::new(k_m),
    );
    let v_at_10km = michaelis_menten(
        MolarConcentration::new(10.0 * k_m),
        v_max,
        MolarConcentration::new(k_m),
    );
    let photons = photons_emitted(AmountOfSubstance::new(1.0e-12), 0.41, n_a);

    let rate_curve: Vec<(f64, f64)> = (0..=40)
        .map(|i| {
            let s = 5.0 * k_m * f64::from(i) / 40.0;
            let v = michaelis_menten(
                MolarConcentration::new(s),
                v_max,
                MolarConcentration::new(k_m),
            );
            (s, v.value())
        })
        .collect();
    let product_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by(100)
        .map(|s| (s.time.value(), s.product.value()))
        .collect();
    let photon_curve: Vec<(f64, f64)> = (0..=20)
        .map(|i| {
            let pmol = f64::from(i) * 0.05;
            (
                pmol,
                photons_emitted(AmountOfSubstance::new(pmol * 1.0e-12), 0.41, n_a),
            )
        })
        .collect();

    let peak = Length::new(560.0e-9);
    let fwhm = Length::new(60.0e-9);
    let spectral_xyz = xyz_of(|nm| emission_line_shape(Length::new(nm * 1.0e-9), peak, fwhm));
    let white_y = spectral_xyz[1] * 1.1;
    let width = 48;
    let height = 48;
    let mut xyz = Vec::with_capacity(width * height);
    for y in 0..height {
        for x in 0..width {
            let dx = (x as f64 + 0.5) / width as f64 * 2.0 - 1.0;
            let dy = (y as f64 + 0.5) / height as f64 * 2.0 - 1.0;
            let intensity = (-3.0 * (dx * dx + dy * dy)).exp();
            xyz.push(spectral_xyz.map(|v| v * intensity));
        }
    }
    let image = LabImage::from_xyz(
        "luminescence",
        "ホタルの発光（ピーク 560 nm、幅 60 nm のガウス近似、未照合）; 明るさは反応速度に対応",
        width,
        height,
        &xyz,
        white_y,
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "rate_vs_substrate",
                "[S] (mol m^-3)",
                "v (mol m^-3 s^-1)",
                rate_curve,
            ),
            Series::new("product", "time (s)", "[P] (mol m^-3)", product_curve),
            Series::new(
                "photons",
                "reaction amount (pmol)",
                "emitted photons (1)",
                photon_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "QSSA rate error (mol m^-3 s^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "v = k_cat E_T S/(K_m + S), K_m = (k_-1 + k_cat)/k1; E_T << K_m + S",
                ),
                rate,
                rate_expected,
                1.0e-2,
            ),
            Check::absolute(
                "max relative enzyme conservation drift (1)",
                TERM,
                (Evidence::Invariant, "[E] + [ES] = [E]_T"),
                max_e_drift,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "max relative substrate conservation drift (1)",
                TERM,
                (Evidence::Invariant, "[S] + [ES] + [P] = [S]_0"),
                max_s_drift,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "rate at [S] = K_m divided by V_max (1)",
                TERM,
                (Evidence::Analytic, "v(K_m) = V_max / 2"),
                v_at_km.value() / v_max.value(),
                0.5,
                1.0e-9,
            ),
            Check::relative(
                "rate at [S] = 10 K_m divided by V_max (1)",
                TERM,
                (Evidence::Analytic, "10 / (1 + 10) = 0.909 (PH-14-022 card)"),
                v_at_10km.value() / v_max.value(),
                10.0 / 11.0,
                1.0e-9,
            ),
            Check::relative(
                "photons from 1 pmol reaction (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "0.41 x N_A x 1 pmol = 2.47e11 photons (PH-14-022 card)",
                ),
                photons,
                2.47e11,
                1.0e-2,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-033: oxygen transport
// ---------------------------------------------------------------------------

fn oxygen_transport(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-033"];
    let p50_scale = p.si_value("bio.metabolism.hb_p50_scale")?;
    let hb_scale = p.si_value("bio.metabolism.hb_concentration_scale")?;
    let p50 = Pressure::new(P50_STANDARD.value() * p50_scale);
    let hb = Density::new(HB_STANDARD.value() * hb_scale);

    let mut saturation_curve = Vec::with_capacity(61);
    let mut content_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let mmhg = f64::from(i) * 2.5;
        let pressure = Pressure::new(mmhg * MMHG_PA);
        saturation_curve.push((
            pressure.value(),
            hill_saturation(pressure, p50, HILL_N_STANDARD),
        ));
        let content = oxygen_content(pressure, hb, p50, HILL_N_STANDARD, HUFNER, O2_SOLUBILITY);
        content_curve.push((pressure.value(), content.value()));
    }

    let width = 64;
    let height = 16;
    let mut field = Vec::with_capacity(width * height);
    for _row in 0..height {
        for x in 0..width {
            let pressure = Pressure::new(150.0 * MMHG_PA * (x as f64 + 0.5) / width as f64);
            field.push(hill_saturation(pressure, p50, HILL_N_STANDARD));
        }
    }
    let image = LabImage::false_color(
        "saturation_map",
        "血液の酸素飽和度 S（無次元、0..1）; 横は P_O2 = 0..150 mmHg の分布（偽色）",
        width,
        height,
        &field,
        (0.0, 1.0),
    )?;

    let p100 = Pressure::new(100.0 * MMHG_PA);
    let p40 = Pressure::new(40.0 * MMHG_PA);
    let s100 = hill_saturation(p100, p50, HILL_N_STANDARD);
    let s40 = hill_saturation(p40, p50, HILL_N_STANDARD);
    let s_p50 = hill_saturation(p50, p50, HILL_N_STANDARD);
    let content_100 = oxygen_content(p100, hb, p50, HILL_N_STANDARD, HUFNER, O2_SOLUBILITY);
    let content_100_ml_dl = content_100.value() * MOLAR_VOLUME_STP * 100.0;
    let relaxed = hill_relaxation(p100, p50, HILL_N_STANDARD, 10.0, Time::new(1.0e-3), 3000);
    let r100 = (p100.value() / p50.value()).powf(HILL_N_STANDARD);
    let relaxed_expected = r100 / (1.0 + r100);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("saturation_curve", "P_O2 (Pa)", "S (1)", saturation_curve),
            Series::new(
                "oxygen_content_curve",
                "P_O2 (Pa)",
                "C_O2 (mol m^-3)",
                content_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "S at P_O2 = 100 mmHg (1)",
                TERM,
                (
                    Evidence::Measured,
                    "standard dissociation curve S(100 mmHg) = 0.972 (West/Hall, 未照合; PH-14-033 card)",
                ),
                s100,
                0.972,
                2.0e-3,
            ),
            Check::relative(
                "S at P_O2 = 40 mmHg (1)",
                TERM,
                (
                    Evidence::Measured,
                    "standard dissociation curve S(40 mmHg) = 0.747 (West/Hall, 未照合; PH-14-033 card)",
                ),
                s40,
                0.747,
                3.0e-3,
            ),
            Check::relative(
                "S at P_O2 = P50 (1)",
                TERM,
                (Evidence::Analytic, "Hill formula at P = P50 gives 1/2"),
                s_p50,
                0.5,
                1.0e-12,
            ),
            Check::relative(
                "blood O2 content at 100 mmHg, 15 g/dL Hb (mL dL^-1)",
                TERM,
                (
                    Evidence::Measured,
                    "C_O2 = 1.34 [Hb] S + 0.003 P_O2 ~ 19.8 mL dL^-1 (West, 未照合)",
                ),
                content_100_ml_dl,
                19.8,
                1.0e-2,
            ),
            Check::relative(
                "relaxation ODE steady state S (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "fixed point of dS/dt = k(r^n(1-S)-S) is r^n/(1+r^n)",
                ),
                relaxed,
                relaxed_expected,
                1.0e-6,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-034: photosynthesis
// ---------------------------------------------------------------------------

fn photosynthesis(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-034"];
    let vmax_scale = p.si_value("bio.metabolism.photosynthesis_vmax_scale")?;
    let q_scale = p.si_value("bio.metabolism.photosynthesis_quantum_yield_scale")?;
    let chlorophyll_scale = p.si_value("bio.metabolism.chlorophyll_scale")?;
    let planck = p.si_value("const.h")?;
    let light_speed = p.si_value("const.c")?;
    let avogadro = p.si_value("const.N_A")?;

    let v_cmax = ArealMolarRate::new(60.0e-6 * vmax_scale); // mol CO2 m^-2 s^-1
    let j_max = ArealMolarRate::new(200.0e-6); // mol e^- m^-2 s^-1
    let alpha = 0.30 * q_scale; // mol e^- per mol photon
    let theta = 0.9;
    let r_d = ArealMolarRate::new(1.0e-6);
    let k_c = Pressure::new(41.0); // Pa (405 umol mol^-1 at 101325 Pa)
    let k_o = Pressure::new(28200.0); // Pa (278.4 mmol mol^-1)
    let o_i = Pressure::new(21200.0); // Pa (209 mmol mol^-1)
    let gamma_star = Pressure::new(4.33); // Pa (42.75 umol mol^-1)
    let c_i = Pressure::new(25.0); // Pa
    let farq = FarquharParams {
        v_cmax,
        j_max,
        alpha,
        theta,
        r_d,
        k_c,
        k_o,
        o_i,
        gamma_star,
    };

    let mut light_curve = Vec::with_capacity(51);
    let mut max_quantum_ratio: f64 = 0.0;
    for i in 0..=50 {
        let par_umol = f64::from(i) * 40.0;
        let par = ArealMolarRate::new(par_umol * 1.0e-6);
        let a = net_assimilation(c_i, par, &farq);
        light_curve.push((par_umol, a.value() * 1.0e6));
        if par_umol > 0.0 && a.value() > 0.0 {
            max_quantum_ratio = max_quantum_ratio.max(a.value() / par.value());
        }
    }

    let photon_curve: Vec<(f64, f64)> = (0..=30)
        .map(|i| {
            let nm = 400.0 + f64::from(i) * 10.0;
            let e = photon_molar_energy(Length::new(nm * 1.0e-9), planck, light_speed, avogadro);
            (nm, e.value() / 1000.0)
        })
        .collect();

    let photon_680 =
        photon_molar_energy(Length::new(680.0e-9), planck, light_speed, avogadro).value() / 1000.0;
    let photons_48 = 48.0 * photon_680;
    let efficiency = 2870.0 / photons_48;

    let high_par = ArealMolarRate::new(2000.0e-6);
    let a_saturated = net_assimilation(c_i, high_par, &farq).value();
    let x_c = c_i.value() / k_c.value();
    let y_o = o_i.value() / k_o.value();
    let ec_fraction = rubisco_binding_steady(x_c, y_o);
    let w_c_expected = v_cmax.value() * ec_fraction - r_d.value();
    let quantum_violation = (max_quantum_ratio - 1.0 / 8.0).max(0.0);

    let width = 64;
    let height = 32;
    let mut column_xyz = Vec::with_capacity(width);
    for x in 0..width {
        let chl = chlorophyll_scale * (0.25 + 1.75 * x as f64 / (width - 1) as f64);
        column_xyz.push(xyz_of(|nm| leaf_reflectance(Length::new(nm * 1.0e-9), chl)));
    }
    let max_y = column_xyz.iter().map(|c| c[1]).fold(0.0, f64::max);
    let white_y = if max_y > 0.0 { max_y * 1.25 } else { 1.0 };
    let mut xyz = Vec::with_capacity(width * height);
    for _row in 0..height {
        for color in &column_xyz {
            xyz.push(*color);
        }
    }
    let image = LabImage::from_xyz(
        "leaf_colour",
        "葉の反射色（等エネルギー光、CIE 1931 XYZ）; 左 0.25 倍から右 2 倍のクロロフィル量",
        width,
        height,
        &xyz,
        white_y,
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "light_response",
                "PAR (umol photon m^-2 s^-1)",
                "A (umol CO2 m^-2 s^-1)",
                light_curve,
            ),
            Series::new(
                "photon_energy",
                "wavelength (nm)",
                "molar photon energy (kJ mol^-1)",
                photon_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "molar photon energy at 680 nm (kJ mol^-1)",
                TERM,
                (
                    Evidence::Analytic,
                    "E = hc/lambda = 1.82 eV = 175.9 kJ mol^-1 (PH-14-034 card)",
                ),
                photon_680,
                175.9,
                1.0e-3,
            ),
            Check::relative(
                "48 photons at 680 nm (kJ mol^-1)",
                TERM,
                (Evidence::Analytic, "48 x 175.9 = 8.44e3 kJ mol^-1 (card)"),
                photons_48,
                8.44e3,
                1.0e-3,
            ),
            Check::relative(
                "free-energy / photon-energy ratio (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "2870 kJ mol^-1 / (48 x 175.9) = 0.34 (PH-14-034 card)",
                ),
                efficiency,
                0.34,
                1.0e-2,
            ),
            Check::relative(
                "strong-light assimilation limit (mol CO2 m^-2 s^-1)",
                TERM,
                (
                    Evidence::Convergence,
                    "steady state of mass-action E+C<->EC->E+P and E+O<->EO integrated numerically; equals W_c = V_cmax C_i/(C_i+K_c(1+O_i/K_o)) minus R_d (Farquhar 1980, 未照合)",
                ),
                a_saturated,
                w_c_expected,
                1.0e-3,
            ),
            Check::absolute(
                "quantum-requirement violation above 1/8 CO2 per photon (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "8 photons per CO2: 4 electrons per CO2 at 2 photons per electron",
                ),
                quantum_violation,
                0.0,
                0.0,
            ),
        ],
        warnings: vec![
            "葉の反射スペクトルは 430/662 nm のガウス吸収帯模型で、幅は測定値ではない（未照合）"
                .into(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-001, PH-14-002, PH-14-003: metabolism, assimilation, catabolism
// ---------------------------------------------------------------------------

fn metabolism_balance(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS_CAT: &[&str] = &["PH-14-001", "PH-14-003"];
    const TERMS_ASSIM: &[&str] = &["PH-14-001", "PH-14-002"];
    const TERM_CAT: &[&str] = &["PH-14-003"];
    const TERM_ASSIM: &[&str] = &["PH-14-002"];

    let rate_scale = p.si_value("bio.metabolism.rate_scale")?;
    let heat_fraction = p.si_value("bio.metabolism.heat_fraction")?;

    let k = 0.01 * rate_scale; // s^-1
    let c0 = 0.1; // mol m^-3
    let dt = 0.5; // s
    let steps = 400; // 200 s
    let decay = integrate_first_order(MolarConcentration::new(c0), k, Time::new(dt), steps);
    let combustion_signed = MolarEnergy::new(-GLUCOSE_COMBUSTION.value());
    let assimilation = assimilation_enthalpy(combustion_signed);

    let glucose_curve: Vec<(f64, f64)> = decay
        .iter()
        .step_by(5)
        .map(|(t, c)| (t.value(), c.value()))
        .collect();
    let catabolism_heat: Vec<(f64, f64)> = decay
        .iter()
        .step_by(5)
        .map(|(t, c)| {
            let rate = MolarRateDensity::new(k * c.value());
            let q = heat_rate(rate, combustion_signed, heat_fraction);
            (t.value(), q.value())
        })
        .collect();
    let assimilation_heat: Vec<(f64, f64)> = decay
        .iter()
        .step_by(5)
        .map(|(t, c)| {
            let rate = MolarRateDensity::new(k * c.value());
            let q = heat_rate(rate, assimilation, heat_fraction);
            (t.value(), q.value())
        })
        .collect();

    let oxidation = element_residual(
        &[(1.0, GLUCOSE), (6.0, OXYGEN)],
        &[(6.0, CARBON_DIOXIDE), (6.0, WATER)],
    );
    let reduction = element_residual(
        &[(6.0, CARBON_DIOXIDE), (6.0, WATER)],
        &[(1.0, GLUCOSE), (6.0, OXYGEN)],
    );
    let oxidation_residual = oxidation.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let reduction_residual = reduction.iter().map(|v| v.abs()).fold(0.0, f64::max);

    let last = decay
        .last()
        .ok_or_else(|| LabError("empty decay series".into()))?;
    let expected_decay = c0 * (-k * last.0.value()).exp();

    let heat_per_litre = GLUCOSE_COMBUSTION.value() / 6.0 / MOLAR_VOLUME_STP / 1.0e6;
    let enthalpy_sum = combustion_signed.value() + assimilation.value();

    Ok(LabOutput {
        series: vec![
            Series::new("glucose", "time (s)", "C_glucose (mol m^-3)", glucose_curve),
            Series::new(
                "catabolism_heat",
                "time (s)",
                "Q_catabolism (W m^-3)",
                catabolism_heat,
            ),
            Series::new(
                "assimilation_heat",
                "time (s)",
                "Q_assimilation (W m^-3)",
                assimilation_heat,
            ),
        ],
        checks: vec![
            Check::absolute(
                "oxidation element residual (atom counts)",
                TERMS_CAT,
                (
                    Evidence::Invariant,
                    "C6H12O6 + 6 O2 -> 6 CO2 + 6 H2O (C, H, O closed)",
                ),
                oxidation_residual,
                0.0,
                0.0,
            ),
            Check::absolute(
                "reverse-synthesis element residual (atom counts)",
                TERMS_ASSIM,
                (
                    Evidence::Invariant,
                    "6 CO2 + 6 H2O -> C6H12O6 + 6 O2 (C, H, O closed)",
                ),
                reduction_residual,
                0.0,
                0.0,
            ),
            Check::relative(
                "first-order ODE endpoint (mol m^-3)",
                TERMS_CAT,
                (
                    Evidence::Analytic,
                    "analytic solution C(t) = C0 exp(-k t) of dC/dt = -k C",
                ),
                last.1.value(),
                expected_decay,
                1.0e-6,
            ),
            Check::relative(
                "heat per litre of O2 (kJ L^-1)",
                TERM_CAT,
                (
                    Evidence::Measured,
                    "Lusk empirical value ~20 kJ L^-1 O2 (PH-14-003 card, 未照合)",
                ),
                heat_per_litre,
                20.0,
                5.0e-2,
            ),
            Check::absolute(
                "closed catabolism-plus-assimilation enthalpy (J mol^-1)",
                TERM_ASSIM,
                (
                    Evidence::Invariant,
                    "reverse reaction reverses the enthalpy sign: deltaH + (-deltaH) = 0",
                ),
                enthalpy_sum,
                0.0,
                0.0,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-004: homeostasis
// ---------------------------------------------------------------------------

fn homeostasis(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-004"];
    let gain_scale = p.si_value("bio.metabolism.homeostasis_gain_scale")?;
    let tau_s = p.si_value("bio.metabolism.homeostasis_tau")?;
    let setpoint = p.si_value("bio.metabolism.homeostasis_setpoint")?;

    let gain = 20.0 * gain_scale;
    let disturbance = 1.0; // K step
    let tau = Time::new(tau_s);
    let tau_eff = tau_s / (1.0 + gain);
    let steps = 1000;
    let dt = tau_eff / 50.0; // 20 effective time constants
    let path = integrate_proportional_control(
        Temperature::new(0.0),
        Temperature::new(disturbance),
        gain,
        tau,
        Time::new(dt),
        steps,
    );

    let deviation_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by(20)
        .map(|(t, e)| (t.value(), e.value()))
        .collect();
    let temperature_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by(20)
        .map(|(t, e)| (t.value(), setpoint + e.value()))
        .collect();

    let last = path
        .last()
        .ok_or_else(|| LabError("empty control series".into()))?;
    let expected_steady = disturbance / (1.0 + gain);
    let target = expected_steady * (1.0 - (-1.0_f64).exp());
    let mut crossing = None;
    for w in path.windows(2) {
        let (t0, e0) = w[0];
        let (t1, e1) = w[1];
        if e0.value() <= target && e1.value() >= target && e1.value() > e0.value() {
            let frac = (target - e0.value()) / (e1.value() - e0.value());
            crossing = Some(t0.value() + frac * (t1.value() - t0.value()));
            break;
        }
    }
    let crossing_time = crossing.ok_or_else(|| LabError("no 63 % crossing".into()))?;
    let analytic_crossing = tau_s / (1.0 + gain);

    Ok(LabOutput {
        series: vec![
            Series::new("deviation", "time (s)", "deviation e (K)", deviation_curve),
            Series::new("temperature", "time (s)", "T (K)", temperature_curve),
        ],
        checks: vec![
            Check::relative(
                "steady-state deviation (K)",
                TERM,
                (Evidence::Analytic, "e_ss = d / (1 + K)"),
                last.1.value(),
                expected_steady,
                1.0e-6,
            ),
            Check::relative(
                "63 % rise time (s)",
                TERM,
                (
                    Evidence::Analytic,
                    "tau / (1 + K); K=20, tau=7200 s gives 342.9 s (PH-14-004 card)",
                ),
                crossing_time,
                analytic_crossing,
                1.0e-3,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-035: cellular respiration
// ---------------------------------------------------------------------------

fn respiration(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-035"];
    let rate_scale = p.si_value("bio.metabolism.respiration_rate_scale")?;
    let atp_yield = p.si_value("bio.metabolism.respiration_atp_yield")?;

    let free_energy = MolarEnergy::new(2.87e6); // J mol^-1, PH-14-035 card (未照合)
    let atp_energy = MolarEnergy::new(50.0e3); // J mol^-1, cellular ΔG_ATP (未照合)
    let (stored, heat) = energy_partition(atp_yield, atp_energy, free_energy);

    let v_max = MolarRateDensity::new(0.01 * rate_scale); // mol m^-3 s^-1
    let km = MolarConcentration::new(0.5); // mol m^-3
    let c0: f64 = 1.0; // mol m^-3
    let dt = 0.25; // s
    let steps = 1600; // 400 s
    let path = integrate_mm_depletion(MolarConcentration::new(c0), v_max, km, Time::new(dt), steps);

    let glucose_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by(20)
        .map(|(t, c)| (t.value(), c.value()))
        .collect();
    let heat_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by(20)
        .map(|(t, c)| {
            let rate = michaelis_menten(*c, v_max, km);
            let q = heat_rate(rate, MolarEnergy::new(-heat.value()), 1.0);
            (t.value(), q.value())
        })
        .collect();

    let target: f64 = 0.5 * c0;
    let mut crossing = None;
    for w in path.windows(2) {
        let (t0, c_0) = w[0];
        let (t1, c_1) = w[1];
        if c_0.value() >= target && c_1.value() <= target {
            let frac = (c_0.value() - target) / (c_0.value() - c_1.value());
            crossing = Some(t0.value() + frac * (t1.value() - t0.value()));
            break;
        }
    }
    let numeric_time = crossing.ok_or_else(|| LabError("no half-depletion crossing".into()))?;
    let expected_time =
        (c0 - target) / v_max.value() + (km.value() / v_max.value()) * (c0 / target).ln();

    let residual = element_residual(
        &[(1.0, GLUCOSE), (6.0, OXYGEN)],
        &[(6.0, CARBON_DIOXIDE), (6.0, WATER)],
    );
    let residual_max = residual.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let budget = (stored.value() + heat.value()) / free_energy.value();
    let capture = stored.value() / free_energy.value();

    Ok(LabOutput {
        series: vec![
            Series::new("glucose", "time (s)", "C_glucose (mol m^-3)", glucose_curve),
            Series::new(
                "heat_rate",
                "time (s)",
                "Q_respiration (W m^-3)",
                heat_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "oxidation element residual (atom counts)",
                TERM,
                (Evidence::Invariant, "C6H12O6 + 6 O2 -> 6 CO2 + 6 H2O"),
                residual_max,
                0.0,
                0.0,
            ),
            Check::absolute(
                "energy budget error (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "ATP stored + heat = deltaG of glucose oxidation (2870 kJ mol^-1)",
                ),
                budget - 1.0,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "ATP capture fraction (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "30 x 50 / 2870 = 52 %, 32 x 50 / 2870 = 56 %; n=31 gives 54 % (PH-14-035 card)",
                ),
                capture,
                0.54,
                1.0e-2,
            ),
            Check::relative(
                "time to half glucose depletion (s)",
                TERM,
                (
                    Evidence::Analytic,
                    "integrated Michaelis-Menten: t = (C0-C)/Vmax + (Km/Vmax) ln(C0/C)",
                ),
                numeric_time,
                expected_time,
                1.0e-3,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-036: fermentation
// ---------------------------------------------------------------------------

fn fermentation(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-036"];
    let rate_scale = p.si_value("bio.metabolism.fermentation_rate_scale")?;

    let free_lactate = MolarEnergy::new(197.0e3); // J mol^-1, PH-14-036 card (未照合)
    let free_alcohol = MolarEnergy::new(235.0e3); // J mol^-1
    let atp_energy = MolarEnergy::new(50.0e3);
    let atp_yield = 2.0;
    let (stored_lac, heat_lac) = energy_partition(atp_yield, atp_energy, free_lactate);
    let (stored_alc, heat_alc) = energy_partition(atp_yield, atp_energy, free_alcohol);

    let k = 0.01 * rate_scale;
    let c0 = 1.0; // mol m^-3 glucose
    let dt = 1.0; // s
    let steps = 300;
    let decay = integrate_first_order(MolarConcentration::new(c0), k, Time::new(dt), steps);
    let lactate_curve: Vec<(f64, f64)> = decay
        .iter()
        .step_by(10)
        .map(|(t, c)| (t.value(), 2.0 * (c0 - c.value())))
        .collect();
    let ethanol_curve: Vec<(f64, f64)> = decay
        .iter()
        .step_by(10)
        .map(|(t, c)| (t.value(), 2.0 * (c0 - c.value())))
        .collect();

    let v_gapdh = MolarRateDensity::new(2.0e-3 * rate_scale);
    let k_reox = 0.01; // s^-1
    let nadh_steps = 1000;
    let nadh_dt = 1.0;
    let nadh = simulate_nadh(
        v_gapdh,
        k_reox,
        MolarConcentration::new(0.0),
        Time::new(nadh_dt),
        nadh_steps,
    );
    let nadh_curve: Vec<(f64, f64)> = nadh
        .iter()
        .step_by(10)
        .map(|(t, n)| (t.value(), n.value()))
        .collect();
    let nadh_end = nadh
        .last()
        .ok_or_else(|| LabError("empty NADH series".into()))?;
    let nadh_expected = v_gapdh.value() / k_reox;

    let lact_res = element_residual(&[(1.0, GLUCOSE)], &[(2.0, LACTATE)]);
    let alc_res = element_residual(&[(1.0, GLUCOSE)], &[(2.0, ETHANOL), (2.0, CARBON_DIOXIDE)]);
    let lact_res_max = lact_res.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let alc_res_max = alc_res.iter().map(|v| v.abs()).fold(0.0, f64::max);
    let capture_lac = stored_lac.value() / free_lactate.value();
    let capture_alc = stored_alc.value() / free_alcohol.value();
    let budget_lac = (stored_lac.value() + heat_lac.value()) / free_lactate.value();
    let budget_alc = (stored_alc.value() + heat_alc.value()) / free_alcohol.value();

    Ok(LabOutput {
        series: vec![
            Series::new("lactate", "time (s)", "C_lactate (mol m^-3)", lactate_curve),
            Series::new("ethanol", "time (s)", "C_ethanol (mol m^-3)", ethanol_curve),
            Series::new("nadh", "time (s)", "[NADH] (mol m^-3)", nadh_curve),
        ],
        checks: vec![
            Check::absolute(
                "lactate fermentation element residual (atom counts)",
                TERM,
                (Evidence::Invariant, "C6H12O6 -> 2 C3H6O3"),
                lact_res_max,
                0.0,
                0.0,
            ),
            Check::absolute(
                "alcohol fermentation element residual (atom counts)",
                TERM,
                (Evidence::Invariant, "C6H12O6 -> 2 C2H5OH + 2 CO2"),
                alc_res_max,
                0.0,
                0.0,
            ),
            Check::relative(
                "lactate ATP capture fraction (1)",
                TERM,
                (Evidence::Analytic, "2 x 50 / 197 = 51 % (PH-14-036 card)"),
                capture_lac,
                0.51,
                2.0e-2,
            ),
            Check::relative(
                "alcohol ATP capture fraction (1)",
                TERM,
                (Evidence::Analytic, "2 x 50 / 235 = 43 % (PH-14-036 card)"),
                capture_alc,
                0.43,
                2.0e-2,
            ),
            Check::absolute(
                "lactate energy budget error (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "ATP stored + heat = 197 kJ mol^-1 of lactate fermentation",
                ),
                budget_lac - 1.0,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "alcohol energy budget error (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "ATP stored + heat = 235 kJ mol^-1 of alcohol fermentation",
                ),
                budget_alc - 1.0,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "NADH steady state (mol m^-3)",
                TERM,
                (
                    Evidence::Analytic,
                    "fixed point of d[NADH]/dt = v_gapdh - k_reox [NADH] is v_gapdh/k_reox",
                ),
                nadh_end.1.value(),
                nadh_expected,
                1.0e-3,
            ),
        ],
        warnings: Vec::new(),
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "bio.metabolism.enzyme",
            title: "酵素反応とホタル発光",
            terms: &["PH-14-022"],
            params: &[
                "bio.metabolism.enzyme_kcat_scale",
                "bio.metabolism.enzyme_km_scale",
                "const.N_A",
            ],
            run: enzyme,
        },
        Lab {
            id: "bio.metabolism.oxygen_transport",
            title: "ヘモグロビンの酸素運搬",
            terms: &["PH-14-033"],
            params: &[
                "bio.metabolism.hb_p50_scale",
                "bio.metabolism.hb_concentration_scale",
            ],
            run: oxygen_transport,
        },
        Lab {
            id: "bio.metabolism.photosynthesis",
            title: "光合成の光応答と葉の色",
            terms: &["PH-14-034"],
            params: &[
                "bio.metabolism.photosynthesis_vmax_scale",
                "bio.metabolism.photosynthesis_quantum_yield_scale",
                "bio.metabolism.chlorophyll_scale",
                "const.h",
                "const.c",
                "const.N_A",
            ],
            run: photosynthesis,
        },
        Lab {
            id: "bio.metabolism.balance",
            title: "代謝・同化・異化の物質と熱収支",
            terms: &["PH-14-001", "PH-14-002", "PH-14-003"],
            params: &["bio.metabolism.rate_scale", "bio.metabolism.heat_fraction"],
            run: metabolism_balance,
        },
        Lab {
            id: "bio.metabolism.homeostasis",
            title: "恒常性の比例制御",
            terms: &["PH-14-004"],
            params: &[
                "bio.metabolism.homeostasis_gain_scale",
                "bio.metabolism.homeostasis_tau",
                "bio.metabolism.homeostasis_setpoint",
            ],
            run: homeostasis,
        },
        Lab {
            id: "bio.metabolism.respiration",
            title: "細胞呼吸のエネルギー収支と酸素消費",
            terms: &["PH-14-035"],
            params: &[
                "bio.metabolism.respiration_rate_scale",
                "bio.metabolism.respiration_atp_yield",
            ],
            run: respiration,
        },
        Lab {
            id: "bio.metabolism.fermentation",
            title: "発酵の化学量論と酸化還元",
            terms: &["PH-14-036"],
            params: &["bio.metabolism.fermentation_rate_scale"],
            run: fermentation,
        },
    ]
}
