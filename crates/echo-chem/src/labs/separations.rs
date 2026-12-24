//! Phenomenon labs of T-0367: diffusion reaction, ion exchange, extraction, distillation,
//! azeotrope, leaching and etching (ADR-0008).
//!
//! Terms: PH-11-029, PH-11-040, PH-11-045, PH-11-046, PH-11-047, PH-11-048, PH-11-049

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, Pressure, Time};
use echo_lab::color::{xyz_of, xyz_to_linear_srgb};
use echo_lab::{Check, Evidence, ImageKind, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::separations::{
    ANTOINE_ETHANOL, DiffusionCoefficient, MolarConcentration, bubble_temperature, etch_depth,
    etch_flux, etch_velocity, extraction_remaining, extraction_state, fenske_min_stages,
    find_azeotrope, ion_exchange_equilibrium, leaching_early_approximation, leaching_fraction,
    leaching_spherical_fd, modified_raoult, reaction_diffusion_analytic, reaction_diffusion_length,
    reaction_diffusion_steady, saturation_pressure, smoluchowski_rate,
};

fn coarse_xyz(spectrum: impl Fn(f64) -> f64) -> [f64; 3] {
    let mut xyz = [0.0; 3];
    for (nm, cmf) in cie1931_2deg().rows().step_by(5) {
        let s = spectrum(nm);
        for (acc, c) in xyz.iter_mut().zip(cmf) {
            *acc += 5.0 * s * c;
        }
    }
    xyz
}

// ---------------------------------------------------------------------------
// Lab 1: diffusion reaction, leaching and etching (PH-11-029, 048, 049)
// ---------------------------------------------------------------------------

fn diffusion_etch_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let d_scale = p.si_value("chem.separations.diffusivity_scale")?;
    let k_scale = p.si_value("chem.separations.reaction_rate_scale")?;
    let km_scale = p.si_value("chem.separations.mass_transfer_scale")?;
    let ks_scale = p.si_value("chem.separations.surface_reaction_scale")?;
    let n_a = p.si_value("const.N_A")?;

    // Smoluchowski card example.
    let smol = smoluchowski_rate(
        DiffusionCoefficient::new(1.0e-9),
        DiffusionCoefficient::new(1.0e-9),
        Length::new(0.5e-9),
        n_a,
    )
    .map_err(lab_err)?;
    let smol_card_l_per_mol_s = smol * 1000.0;

    let d = DiffusionCoefficient::new(1.0e-9 * d_scale);
    let k1 = 4.0e-4 * k_scale;
    let ell = reaction_diffusion_length(d, k1).map_err(lab_err)?.value();
    let length = 10.0 * ell;
    let c0 = MolarConcentration::new(1.0);
    let intervals = 200usize; // divisible by 10 so x = ell is a node
    let profile =
        reaction_diffusion_steady(c0, d, k1, Length::new(length), intervals).map_err(lab_err)?;
    let x_ell = profile[intervals / 10].1.value();
    let exact_ell = reaction_diffusion_analytic(c0, d, k1, Length::new(ell))
        .map_err(lab_err)?
        .value();
    // Convergence: error on N and 2N grids at x = ell.
    let profile_half =
        reaction_diffusion_steady(c0, d, k1, Length::new(length), 100).map_err(lab_err)?;
    let profile_full =
        reaction_diffusion_steady(c0, d, k1, Length::new(length), 200).map_err(lab_err)?;
    let err_half = (profile_half[100 / 10].1.value() - exact_ell).abs();
    let err_full = (profile_full[200 / 10].1.value() - exact_ell).abs();
    let convergence_ratio = err_half / err_full.max(1e-30);

    let mut rd_curve: Vec<(f64, f64)> = profile
        .iter()
        .step_by(3)
        .map(|(x, c)| (x.value(), c.value()))
        .collect();
    if rd_curve.is_empty() {
        rd_curve.push((0.0, 1.0));
    }

    // Diagnostic image of the steady concentration field.
    let width = 128usize;
    let height = 128usize;
    let profile_img =
        reaction_diffusion_steady(c0, d, k1, Length::new(length), width - 1).map_err(lab_err)?;
    let mut pixels = Vec::with_capacity(width * height);
    let row: Vec<[f32; 3]> = profile_img[..width]
        .iter()
        .map(|(_, c)| {
            let v = c.value().clamp(0.0, 1.0) as f32;
            [v, v, v]
        })
        .collect();
    for _y in 0..height {
        pixels.extend(row.iter().copied());
    }
    let rd_image = LabImage {
        name: "reaction_diffusion_field".into(),
        caption: "定常反応拡散の濃度 c/c0（無次元 0..1）; 横は x = 0..10 ell".into(),
        kind: ImageKind::Diagnostic,
        width,
        height,
        pixels,
    };
    let read_x = 40usize;
    let v_read = f64::from(rd_image.pixels[(height / 2) * width + read_x][0]);
    let x_read = length * read_x as f64 / (width - 1) as f64;
    let v_expected = (-x_read / ell).exp();

    // Leaching.
    let a = 1.0e-3_f64; // m
    let mut leach_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = 200.0 * i as f64 / 60.0;
        let fo = d.value() * t / (a * a);
        leach_curve.push((t, leaching_fraction(fo, 200).map_err(lab_err)?));
    }
    let fo_card = 0.01;
    let series_card = leaching_fraction(fo_card, 200).map_err(lab_err)?;
    let approx_card = leaching_early_approximation(fo_card).map_err(lab_err)?;
    let fd_card = leaching_spherical_fd(fo_card, 80).map_err(lab_err)?;
    let fd_long = leaching_spherical_fd(0.1, 80).map_err(lab_err)?;
    let series_long = leaching_fraction(0.1, 200).map_err(lab_err)?;

    // Etching.
    let c_bulk = MolarConcentration::new(100.0);
    let k_m = 1.0e-4 * km_scale;
    let k_s = 1.0e-6 * ks_scale;
    let flux = etch_flux(c_bulk, k_m, k_s).map_err(lab_err)?;
    let c_solid = 27000.0_f64; // mol m^-3
    let velocity = etch_velocity(flux, c_solid).map_err(lab_err)?;
    let mut etch_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = Time::new(3600.0 * i as f64 / 60.0);
        etch_curve.push((t.value(), etch_depth(velocity, t).map_err(lab_err)?.value()));
    }
    let flux_km_limit = etch_flux(c_bulk, 1.0e-4, 1.0e3).map_err(lab_err)?;
    let flux_ks_limit = etch_flux(c_bulk, 1.0e3, 1.0e-6).map_err(lab_err)?;
    let limit_km_ratio = flux_km_limit.value() / (1.0e-4 * c_bulk.value());
    let limit_ks_ratio = flux_ks_limit.value() / (1.0e-6 * c_bulk.value());
    let depth_3600 = etch_depth(velocity, Time::new(3600.0))
        .map_err(lab_err)?
        .value();
    let mass_balance = depth_3600 * c_solid - flux.value() * 3600.0;

    Ok(LabOutput {
        images: vec![rd_image],
        series: vec![
            Series::new(
                "reaction_diffusion",
                "distance (m)",
                "concentration (mol m^-3)",
                rd_curve,
            ),
            Series::new("leaching", "time (s)", "leached fraction (1)", leach_curve),
            Series::new("etch_depth", "time (s)", "recession depth (m)", etch_curve),
        ],
        checks: vec![
            Check::relative(
                "Smoluchowski rate (L mol^-1 s^-1)",
                &["PH-11-029"],
                (
                    Evidence::Analytic,
                    "PH-11-029 card: 4 pi (2e-9)(0.5e-9) N_A = 7.6e9 L mol^-1 s^-1",
                ),
                smol_card_l_per_mol_s,
                7.6e9,
                2.0e-2,
            ),
            Check::relative(
                "steady reaction-diffusion concentration at x = ell (mol m^-3)",
                &["PH-11-029"],
                (
                    Evidence::Analytic,
                    "finite-difference solution vs c0 exp(-1)",
                ),
                x_ell,
                exact_ell,
                2.0e-3,
            ),
            Check::relative(
                "second-order grid convergence error ratio (1)",
                &["PH-11-029"],
                (
                    Evidence::Convergence,
                    "halving dx reduces the error by about 4",
                ),
                convergence_ratio,
                4.0,
                0.25,
            ),
            Check::relative(
                "concentration read from image pixel vs c0 exp(-x/ell) (1)",
                &["PH-11-029"],
                (
                    Evidence::Convergence,
                    "grayscale linear profile at pixel column 40",
                ),
                v_read,
                v_expected,
                1.0e-2,
            ),
            Check::relative(
                "leaching fraction at Fo = 0.01 (1)",
                &["PH-11-048"],
                (
                    Evidence::Analytic,
                    "PH-11-048 card: series gives M_t/M_inf ≈ 0.309",
                ),
                series_card,
                0.309,
                2.0e-3,
            ),
            Check::relative(
                "early-time leaching approximation at Fo = 0.01 (1)",
                &["PH-11-048"],
                (
                    Evidence::Analytic,
                    "PH-11-048 card: 6 sqrt(Fo)/sqrt(pi) ≈ 0.339",
                ),
                approx_card,
                0.339,
                2.0e-3,
            ),
            Check::relative(
                "spherical finite-difference leaching vs series at Fo = 0.01 (1)",
                &["PH-11-048"],
                (
                    Evidence::Convergence,
                    "radial finite-difference solution vs Crank series",
                ),
                fd_card,
                series_card,
                2.0e-3,
            ),
            Check::relative(
                "spherical finite-difference leaching vs series at Fo = 0.1 (1)",
                &["PH-11-048"],
                (
                    Evidence::Convergence,
                    "radial finite-difference solution vs Crank series",
                ),
                fd_long,
                series_long,
                2.0e-3,
            ),
            Check::relative(
                "etch flux / (k_m c_b) in the k_s >> k_m limit (1)",
                &["PH-11-049"],
                (Evidence::Analytic, "series resistance approaches k_m c_b"),
                limit_km_ratio,
                1.0,
                1.0e-5,
            ),
            Check::relative(
                "etch flux / (k_s c_b) in the k_m >> k_s limit (1)",
                &["PH-11-049"],
                (Evidence::Analytic, "series resistance approaches k_s c_b"),
                limit_ks_ratio,
                1.0,
                1.0e-5,
            ),
            Check::absolute(
                "etching solid mass balance drift (mol m^-2)",
                &["PH-11-049"],
                (
                    Evidence::Invariant,
                    "recession depth * c_solid = flux * time",
                ),
                mass_balance,
                0.0,
                1.0e-10 * flux.value() * 3600.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: extraction and ion exchange (PH-11-045, 040)
// ---------------------------------------------------------------------------

fn extraction_exchange_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let dist_coef = p.si_value("chem.separations.partition_coefficient")?;
    let stages_f = p.si_value("chem.separations.extraction_stages")?;
    let selectivity = p.si_value("chem.separations.exchange_selectivity")?;
    let capacity = p.si_value("chem.separations.exchange_capacity")?;
    let stages = stages_f.round().max(1.0) as usize;

    let mut extract_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let ratio = 0.1 + 4.9 * i as f64 / 60.0;
        extract_curve.push((
            ratio,
            extraction_remaining(1.0, ratio, dist_coef, stages).map_err(lab_err)?,
        ));
    }
    let q_single = extraction_remaining(100.0, 100.0, 5.0, 1).map_err(lab_err)?;
    let q_double = extraction_remaining(100.0, 100.0, 5.0, 2).map_err(lab_err)?;
    let split_ratio = q_double / q_single;
    let split_expected = 6.0 / 3.5_f64.powi(2);
    let state = extraction_state(1.0, 1.0, 1.0, dist_coef, stages).map_err(lab_err)?;
    let mass_sum = state.aqueous + state.organic;

    // Camera image: organic upper layer and aqueous lower layer.
    let white_xyz = xyz_of(|_| 1.0);
    let white_y = white_xyz[1];
    let width = 256usize;
    let height = 128usize;
    let eps_si = 100.0_f64;
    let path = 0.02_f64;
    let st = extraction_state(1.0, 1.0, 1.0, dist_coef, stages).map_err(lab_err)?;
    let c_org = st.organic / 1.0;
    let c_aq = st.aqueous / 1.0;
    let color_of = |c: f64| {
        xyz_of(|nm| {
            let eps = eps_si * (-0.5 * ((nm - 520.0) / 60.0).powi(2)).exp();
            10.0_f64.powf(-eps * c * path)
        })
    };
    let org_xyz = color_of(c_org);
    let aq_xyz = color_of(c_aq);
    let mut xyz_img = Vec::with_capacity(width * height);
    for y in 0..height {
        let c = if y < height / 2 { org_xyz } else { aq_xyz };
        for _x in 0..width {
            xyz_img.push(c);
        }
    }
    let image = LabImage::from_xyz(
        "two_phase_extraction",
        "二相抽出の透過色（相対輝度 0..1）; 上層=有機相、下層=水相、色素 ε(520 nm)",
        width,
        height,
        &xyz_img,
        white_y,
    )?;
    let px = image.pixels[(height / 4) * width + width / 2];
    let va = 1.0;
    let vo = 1.0;
    let v_o_each = vo / stages as f64;
    let remaining_expected = (va / (va + dist_coef * v_o_each)).powi(stages as i32);
    let c_org_expected = (1.0 - remaining_expected) * 1.0 / vo;
    let coarse = coarse_xyz(|nm| {
        let eps = eps_si * (-0.5 * ((nm - 520.0) / 60.0).powi(2)).exp();
        10.0_f64.powf(-eps * c_org_expected * path)
    });
    let expected_rgb = xyz_to_linear_srgb(coarse.map(|v| v / white_y));

    // Ion exchange equilibrium curves.
    let mut ix_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let total_a = 2.0 * i as f64 / 40.0;
        let ix = ion_exchange_equilibrium(capacity, total_a, 1.0, selectivity).map_err(lab_err)?;
        ix_curve.push((total_a, ix.resin_a));
    }
    let ix = ion_exchange_equilibrium(capacity, 1.0, 1.0, selectivity).map_err(lab_err)?;
    let ix_mass_a = ix.resin_a + ix.solution_a;
    let ix_capacity = ix.resin_a + ix.resin_b;
    let ix_quotient = (ix.resin_a * ix.solution_b) / (ix.resin_b * ix.solution_a).max(1e-30);
    // Closed-form quadratic root for the default parameters Q=A=B=1, K=2.
    let (q_def, a_def, b_def, k_def) = (1.0_f64, 1.0_f64, 1.0_f64, 2.0_f64);
    let qa_desc = k_def * q_def * a_def;
    let qb_coef = -(k_def * (q_def + a_def) + (b_def - q_def));
    let qc_coef = k_def - 1.0;
    let disc = qb_coef * qb_coef - 4.0 * qc_coef * qa_desc;
    let roots = if disc >= 0.0 {
        let r1 = (-qb_coef - disc.sqrt()) / (2.0 * qc_coef);
        let r2 = (-qb_coef + disc.sqrt()) / (2.0 * qc_coef);
        (r1.min(r2), r1.max(r2))
    } else {
        (0.0, 0.0)
    };
    let root_bounds = (0.0_f64.max(q_def - b_def), q_def.min(a_def));
    let closed_root = if (root_bounds.0..=root_bounds.1).contains(&roots.0) {
        roots.0
    } else {
        roots.1
    };

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "extraction_remaining",
                "V_organic / V_aqueous (1)",
                "aqueous fraction remaining (1)",
                extract_curve,
            ),
            Series::new(
                "ion_exchange",
                "total A (mol m^-3)",
                "resin A (mol m^-3)",
                ix_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "single extraction remaining fraction D=5, Va=Vo (1)",
                &["PH-11-045"],
                (
                    Evidence::Analytic,
                    "PH-11-045 card: q = Va/(Va + D Vo) = 1/6",
                ),
                q_single,
                1.0 / 6.0,
                1.0e-3,
            ),
            Check::relative(
                "two-stage extraction remaining fraction (1)",
                &["PH-11-045"],
                (Evidence::Analytic, "PH-11-045 card: (100/350)^2 ≈ 0.082"),
                q_double,
                0.082,
                2.0e-2,
            ),
            Check::relative(
                "split extraction ratio q2/q1 (1)",
                &["PH-11-045"],
                (Evidence::Analytic, "((1+D)/(1+D/2)^2) = 6/12.25 at D=5"),
                split_ratio,
                split_expected,
                1.0e-12,
            ),
            Check::absolute(
                "extraction solute mass balance drift (mol)",
                &["PH-11-045"],
                (Evidence::Invariant, "aqueous + organic = total solute"),
                mass_sum,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "organic layer green channel read from image pixel (1)",
                &["PH-11-045"],
                (
                    Evidence::Convergence,
                    "Beer-Lambert colour from closed-form extraction compared with 5 nm CIE",
                ),
                f64::from(px[1]),
                expected_rgb[1],
                5.0e-2,
            ),
            Check::absolute(
                "ion exchange A balance drift (mol m^-3)",
                &["PH-11-040"],
                (Evidence::Invariant, "resin A + solution A = total A"),
                ix_mass_a,
                1.0,
                1.0e-10,
            ),
            Check::absolute(
                "ion exchange capacity drift (mol m^-3)",
                &["PH-11-040"],
                (Evidence::Invariant, "resin A + resin B = Q"),
                ix_capacity,
                capacity,
                1.0e-10,
            ),
            Check::relative(
                "ion exchange mass-action quotient / K (1)",
                &["PH-11-040"],
                (Evidence::Invariant, "K = ([A]_r [B]_s)/([B]_r [A]_s)"),
                ix_quotient / selectivity,
                1.0,
                1.0e-8,
            ),
            Check::relative(
                "ion exchange resin A vs closed-form quadratic root (mol m^-3)",
                &["PH-11-040"],
                (
                    Evidence::Analytic,
                    "root of (K-1)q^2 - [K(Q+A)+(B-Q)]q + KQA = 0",
                ),
                ix.resin_a,
                closed_root,
                1.0e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: distillation and azeotrope (PH-11-046, 047)
// ---------------------------------------------------------------------------

fn distillation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let alpha = p.si_value("chem.separations.distillation_alpha")?;
    let pressure = Pressure::new(p.si_value("chem.separations.azeotrope_pressure")?);
    let margules_scale = p.si_value("chem.separations.margules_scale")?;
    let a12 = 1.232 * margules_scale;
    let a21 = 1.002 * margules_scale;

    let mut bubble_curve = Vec::with_capacity(41);
    let mut vapor_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let x1 = 0.0025 + 0.995 * i as f64 / 40.0;
        let t_k = bubble_temperature(x1, pressure, 0.0, 0.0).map_err(lab_err)?;
        let t_c = t_k.value() - 273.15;
        let (_, y1) = modified_raoult(x1, t_c, 0.0, 0.0).map_err(lab_err)?;
        bubble_curve.push((x1, t_k.value()));
        vapor_curve.push((x1, y1));
    }
    // Normal boiling points of pure components from Antoine.
    let t_eth = bubble_temperature(1.0, Pressure::new(101325.0), 0.0, 0.0).map_err(lab_err)?;
    let t_wat = bubble_temperature(0.0, Pressure::new(101325.0), 0.0, 0.0).map_err(lab_err)?;

    let mut fenske_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let x_d = 0.1 + 0.85 * i as f64 / 40.0;
        let n = fenske_min_stages(alpha, x_d, 0.05).map_err(lab_err)?;
        fenske_curve.push((x_d, n));
    }
    let fenske_card = fenske_min_stages(2.5, 0.9, 0.1).map_err(lab_err)?;
    let fenske_expected = 81.0_f64.ln() / 2.5_f64.ln();

    let mut azeo_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let x1 = 0.01 + 0.98 * i as f64 / 60.0;
        let t = bubble_temperature(x1, pressure, a12, a21).map_err(lab_err)?;
        let (_, y1) = modified_raoult(x1, t.value() - 273.15, a12, a21).map_err(lab_err)?;
        azeo_curve.push((x1, y1 - x1));
    }
    let ideal_aze = find_azeotrope(0.0, 0.0, pressure).map_err(lab_err)?;
    let ideal_has = if ideal_aze.is_some() { 1.0 } else { 0.0 };
    let aze = find_azeotrope(a12, a21, pressure).map_err(lab_err)?;
    let mut warnings = Vec::new();
    let (az_x, az_t) = match aze {
        Some(a) => (a.x1, a.temperature.value()),
        None => {
            warnings.push("Margules パラメータで共沸点が見つからない".to_string());
            (0.0, 0.0)
        }
    };
    let aze_y_minus_x = if let Some(a) = aze {
        let t_c = a.temperature.value() - 273.15;
        let (_, y) = modified_raoult(a.x1, t_c, a12, a21).map_err(lab_err)?;
        y - a.x1
    } else {
        1.0
    };
    let p_eth_78 = saturation_pressure(&ANTOINE_ETHANOL, 78.32)
        .map_err(lab_err)?
        .value();

    Ok(LabOutput {
        series: vec![
            Series::new("bubble_temperature", "x_ethanol (1)", "T (K)", bubble_curve),
            Series::new(
                "vapor_composition",
                "x_ethanol (1)",
                "y_ethanol (1)",
                vapor_curve,
            ),
            Series::new("fenske_stages", "x_D (1)", "N_min (1)", fenske_curve),
            Series::new(
                "azeotrope_y_minus_x",
                "x_ethanol (1)",
                "y - x (1)",
                azeo_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "ethanol normal boiling point (K)",
                &["PH-11-046"],
                (
                    Evidence::Measured,
                    "CRC Handbook ethanol bp 351.5 K (78.4 °C) at 101.325 kPa (版未照合); Antoine",
                ),
                t_eth.value(),
                351.5,
                2.0e-3,
            ),
            Check::relative(
                "water normal boiling point (K)",
                &["PH-11-046"],
                (
                    Evidence::Measured,
                    "CRC Handbook water bp 373.15 K (100 °C) at 101.325 kPa (版未照合); Antoine",
                ),
                t_wat.value(),
                373.15,
                2.0e-3,
            ),
            Check::relative(
                "Fenske minimum stages for alpha=2.5, xD=0.9, xB=0.1 (1)",
                &["PH-11-046"],
                (Evidence::Analytic, "ln[(xD/(1-xD))((1-xB)/xB)] / ln(alpha)"),
                fenske_card,
                fenske_expected,
                1.0e-9,
            ),
            Check::absolute(
                "ideal solution azeotrope indicator (1)",
                &["PH-11-047"],
                (
                    Evidence::Analytic,
                    "ideal solution has no interior point with y_i = x_i",
                ),
                ideal_has,
                0.0,
                0.0,
            ),
            Check::relative(
                "ethanol-water azeotrope composition x1 (1)",
                &["PH-11-047"],
                (
                    Evidence::Measured,
                    "CRC Handbook ethanol-water azeotrope 95.6 wt% ≈ x=0.895 at 101.325 kPa (版未照合)",
                ),
                az_x,
                0.895,
                1.0e-2,
            ),
            Check::absolute(
                "ethanol-water azeotrope temperature (K)",
                &["PH-11-047"],
                (
                    Evidence::Measured,
                    "CRC Handbook ethanol-water azeotrope 351.3 K (78.15 °C) (版未照合)",
                ),
                az_t,
                351.3,
                0.5,
            ),
            Check::absolute(
                "azeotrope y1 - x1 residual (1)",
                &["PH-11-047"],
                (Evidence::Analytic, "at the azeotrope y1 = x1"),
                aze_y_minus_x,
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "pure ethanol vapour pressure at 78.32 °C (Pa)",
                &["PH-11-046"],
                (
                    Evidence::Measured,
                    "Boiling point definition: Psat = 101.325 kPa near 78.4 °C",
                ),
                p_eth_78,
                101325.0,
                2.0e-3,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.separations.diffusion_etch",
            title: "拡散反応・浸出・エッチング",
            terms: &["PH-11-029", "PH-11-048", "PH-11-049"],
            params: &[
                "chem.separations.diffusivity_scale",
                "chem.separations.reaction_rate_scale",
                "chem.separations.mass_transfer_scale",
                "chem.separations.surface_reaction_scale",
            ],
            run: diffusion_etch_lab,
        },
        Lab {
            id: "chem.separations.extraction_exchange",
            title: "二相抽出・イオン交換",
            terms: &["PH-11-045", "PH-11-040"],
            params: &[
                "chem.separations.partition_coefficient",
                "chem.separations.extraction_stages",
                "chem.separations.exchange_selectivity",
                "chem.separations.exchange_capacity",
            ],
            run: extraction_exchange_lab,
        },
        Lab {
            id: "chem.separations.distillation",
            title: "蒸留・共沸",
            terms: &["PH-11-046", "PH-11-047"],
            params: &[
                "chem.separations.distillation_alpha",
                "chem.separations.azeotrope_pressure",
                "chem.separations.margules_scale",
            ],
            run: distillation_lab,
        },
    ]
}
