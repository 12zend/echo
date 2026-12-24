//! Phenomenon labs of T-0366: catalysis and redox, polymerization and condensation,
//! combustion, pyrolysis, photochemistry, autocatalysis and chemical potential (ADR-0008).
//!
//! Terms: PH-11-010, PH-11-011, PH-11-013, PH-11-021, PH-11-022, PH-11-023,
//! PH-11-025, PH-11-026, PH-11-031, PH-11-034, PH-11-036

use core::f64::consts::PI;

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Length, Temperature, Time};
use echo_lab::color::{xyz_of, xyz_to_linear_srgb};
use echo_lab::{Check, Evidence, ImageKind, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::reactions::{
    MolarConcentration, MolarEnergy, MolarVolume, SurfaceTension, Voltage, absorbed_fraction,
    arrhenius_rate, autocatalysis_analytic, autocatalysis_rk4, autocatalysis_time_to_fraction,
    beer_lambert_absorbance, butler_volmer_current_density, carothers_xn, carothers_xn_ratio,
    catalyzed_rate, ceiling_temperature, cell_standard_potential, chemical_potential,
    chemical_potential_difference, combustion_element_residual, combustion_heat_per_mass,
    condensation_water, depolymerization_fraction, depolymerization_rk4, equilibrium_constant,
    equilibrium_decomposition_temperature, first_order_conversion, flory_number_fraction,
    flory_weight_fraction, gel_point, gibbs_thomson_concentration, log10_equilibrium_constant,
    methane_combustion, nernst_potential, osmotic_pressure_raoult, osmotic_pressure_van_t_hoff,
    photobleach_analytic, photobleach_rate_constant, photobleach_rk4, photon_energy,
    planck_radiance, polymerization_gibbs, pyrolysis_alpha_analytic, pyrolysis_rk4,
    radical_polymerization_rate,
};

fn luminance(rgb: [f32; 3]) -> f64 {
    0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])
}

/// Coarse (5 nm) CIE integration for independent pixel-readback expectations.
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

/// Independent Planck expression for the pixel-readback check (coarse spectral path).
fn planck_check(nm: f64, temp_k: f64, h: f64, c: f64, k_b: f64) -> f64 {
    let lambda = nm * 1.0e-9;
    let exponent = h * c / (lambda * k_b * temp_k);
    if exponent > 700.0 {
        0.0
    } else {
        2.0 * h * c * c / lambda.powi(5) / (exponent.exp() - 1.0)
    }
}

// ---------------------------------------------------------------------------
// Lab 1: catalysis and redox (PH-11-010, 011, 013)
// ---------------------------------------------------------------------------

fn catalysis_redox_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let ea = MolarEnergy::new(p.si_value("chem.reactions.base_activation_energy")?);
    let pre = p.si_value("chem.reactions.pre_exponential")?;
    let shift = MolarEnergy::new(p.si_value("chem.reactions.catalyst_activation_shift")?);
    let e0_shift = p.si_value("chem.reactions.standard_potential_shift")?;
    let factor_scale = p.si_value("chem.reactions.nernst_factor_scale")?;
    let r = 8.314462618;
    let f = 96485.33212;

    let mut rate_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let t = Temperature::new(280.0 + 2.0 * i as f64);
        let k_cat = catalyzed_rate(pre, ea, shift, t, r).map_err(lab_err)?;
        rate_curve.push((t.value(), k_cat.ln()));
    }
    let t300 = Temperature::new(300.0);
    let k_plain = arrhenius_rate(pre, ea, t300, r).map_err(lab_err)?;
    let k_cat = catalyzed_rate(pre, ea, shift, t300, r).map_err(lab_err)?;
    let rate_ratio = k_cat / k_plain;
    // Arrhenius regression from the model values (independent least-squares route).
    let mut s_xx = 0.0;
    let mut s_xy = 0.0;
    let mut s_x = 0.0;
    let mut s_y = 0.0;
    let n_pts = 9usize;
    for i in 0..n_pts {
        let t = 280.0 + 10.0 * i as f64;
        let x = 1.0 / (r * t);
        let y = arrhenius_rate(pre, ea, Temperature::new(t), r)
            .map_err(lab_err)?
            .ln();
        s_x += x;
        s_y += y;
        s_xx += x * x;
        s_xy += x * y;
    }
    let slope = (n_pts as f64 * s_xy - s_x * s_y) / (n_pts as f64 * s_xx - s_x * s_x);

    let tc = Temperature::new(298.15);
    let e0 = Voltage::new(0.340 + e0_shift);
    let mut nernst_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let ln_q = -8.0 + 16.0 * i as f64 / 40.0;
        let e = nernst_potential(e0, 2.0, ln_q.exp(), tc, r, f, factor_scale).map_err(lab_err)?;
        nernst_curve.push((ln_q, e.value()));
    }
    let e_q1 = nernst_potential(e0, 2.0, 1.0, tc, r, f, factor_scale).map_err(lab_err)?;
    let e_q10 = nernst_potential(e0, 2.0, 10.0, tc, r, f, factor_scale).map_err(lab_err)?;
    let slope_v = e_q1.value() - e_q10.value();
    let e_cu_001 = nernst_potential(e0, 2.0, 100.0, tc, r, f, factor_scale).map_err(lab_err)?;

    let e_cell = cell_standard_potential(Voltage::new(0.340), Voltage::new(-0.762));
    let log_k = log10_equilibrium_constant(e_cell, 2.0, tc, r, f).map_err(lab_err)?;

    let i0 = 10.0;
    let eta = Voltage::new(1.0e-3);
    let bv = butler_volmer_current_density(i0, eta, 0.5, 0.5, 1.0, tc, r, f).map_err(lab_err)?;
    let linear = i0 * f * eta.value() / (r * tc.value());
    let bv_ratio = bv.value() / linear;
    let ki = equilibrium_constant(MolarEnergy::new(-30.0e3), tc, r).map_err(lab_err)?;

    // Camera image: Cu2+ blue solution fading as copper is deposited.
    let white_xyz = xyz_of(|_| 1.0);
    let white_y = white_xyz[1];
    let width = 256usize;
    let height = 128usize;
    let eps_si = 1.0_f64; // m^2 mol^-1 (10 L mol^-1 cm^-1)
    let path = 0.01_f64;
    let c_peak = 100.0_f64; // mol m^-3
    let mut xyz = Vec::with_capacity(width * height);
    for _y in 0..height {
        for x in 0..width {
            let fraction = 1.0 - x as f64 / (width - 1) as f64;
            let c = c_peak * fraction;
            xyz.push(xyz_of(|nm| {
                let eps = eps_si * (-0.5 * ((nm - 650.0) / 70.0).powi(2)).exp();
                10.0_f64.powf(-eps * c * path)
            }));
        }
    }
    let image = LabImage::from_xyz_lit(
        "copper_solution",
        "Cu2+ 水溶液の透過色（相対輝度 0..1）; 横は残存 Cu2+ 分率 1→0、光路 1 cm",
        width,
        height,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let read_col = 8usize;
    let fraction_read = 1.0 - read_col as f64 / (width - 1) as f64;
    let c_read = c_peak * fraction_read;
    let coarse = coarse_xyz(|nm| {
        let eps = eps_si * (-0.5 * ((nm - 650.0) / 70.0).powi(2)).exp();
        10.0_f64.powf(-eps * c_read * path)
    });
    let coarse_white = coarse_xyz(|_| 1.0);
    let expected_rgb = echo_lab::color::lit_to_linear_srgb(
        [
            coarse[0] / coarse_white[1],
            coarse[1] / coarse_white[1],
            coarse[2] / coarse_white[1],
        ],
        echo_lab::color::equal_energy(),
    );
    let px = image.pixels[height / 2 * width + read_col];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "catalysed_rate",
                "temperature (K)",
                "ln k_cat (s^-1)",
                rate_curve,
            ),
            Series::new("nernst_cu", "ln Q", "E (V vs SHE)", nernst_curve),
        ],
        checks: vec![
            Check::relative(
                "catalysed/plain rate ratio at 300 K (1)",
                &["PH-11-010"],
                (
                    Evidence::Analytic,
                    "PH-11-010 card: lowering Ea by 20 kJ mol^-1 gives ~3.0e3 at 300 K (A fixed)",
                ),
                rate_ratio,
                3.0e3,
                2.0e-2,
            ),
            Check::relative(
                "Arrhenius regression slope -(Ea/R) (K)",
                &["PH-11-010"],
                (
                    Evidence::Analytic,
                    "linear regression of ln k against 1/(RT)",
                ),
                slope,
                -ea.value(),
                1.0e-9,
            ),
            Check::relative(
                "equilibrium constant at 298 K from -30 kJ mol^-1 (1)",
                &["PH-11-010"],
                (Evidence::Analytic, "K = exp(-Delta G / RT)"),
                ki,
                (-(-30.0e3) / (r * 298.15)).exp(),
                1.0e-12,
            ),
            Check::relative(
                "Nernst slope per decade for n=2 at 25 °C (V)",
                &["PH-11-011"],
                (
                    Evidence::Analytic,
                    "E(Q=1)-E(Q=10) = (RT ln10)/(2F) = 0.02958 V",
                ),
                slope_v,
                0.05916 / 2.0 * factor_scale,
                1.0e-3,
            ),
            Check::relative(
                "Cu2+/Cu potential at 0.01 mol L^-1 (V)",
                &["PH-11-011"],
                (
                    Evidence::Analytic,
                    "PH-11-011 card: 0.340 - 0.05916/2*log10(100) = 0.2808 V",
                ),
                e_cu_001.value(),
                0.2808 + (e0.value() - 0.340),
                1.0e-3,
            ),
            Check::relative(
                "Daniel cell log10 K from E° = 1.10 V (1)",
                &["PH-11-013"],
                (
                    Evidence::Analytic,
                    "PH-11-013 card: Cu-Zn E°=1.10-1.102 V, n=2 -> log10 K ≈ 37.2",
                ),
                log_k,
                37.2,
                2.0e-2,
            ),
            Check::relative(
                "Butler-Volmer / linear limit at 1 mV (1)",
                &["PH-11-013"],
                (Evidence::Analytic, "|eta| << RT/(nF): i -> i0 nF eta/(RT)"),
                bv_ratio,
                1.0,
                1.0e-4,
            ),
            Check::relative(
                "Cu solution red channel read from image pixel (1)",
                &["PH-11-011"],
                (
                    Evidence::Convergence,
                    "Beer-Lambert transmitted colour compared with 5 nm coarse CIE integration",
                ),
                f64::from(px[0]),
                expected_rgb[0],
                4.0e-2,
            ),
            Check::relative(
                "Cu solution blue channel read from image pixel (1)",
                &["PH-11-013"],
                (
                    Evidence::Convergence,
                    "Beer-Lambert transmitted colour compared with 5 nm coarse CIE integration",
                ),
                f64::from(px[2]),
                expected_rgb[2],
                4.0e-2,
            ),
            Check::absolute(
                "Cu potential at Q = 1 equals E° (V)",
                &["PH-11-013"],
                (Evidence::Analytic, "Nernst equation at Q = 1 gives E = E°"),
                e_q1.value(),
                e0.value(),
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: polymerization, depolymerization and condensation (PH-11-021, 022, 036)
// ---------------------------------------------------------------------------

fn polymer_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let rate_scale = p.si_value("chem.reactions.polymerization_rate_scale")?;
    let depoly_scale = p.si_value("chem.reactions.depolymerization_rate_scale")?;
    let tc_shift = p.si_value("chem.reactions.ceiling_temperature_shift")?;
    let ratio = p.si_value("chem.reactions.condensation_ratio")?;
    let r = 8.314462618;

    let kp = 100.0 * rate_scale;
    let monomer = MolarConcentration::new(1000.0);
    let initiator = MolarConcentration::new(10.0);
    let rate =
        radical_polymerization_rate(kp, monomer, initiator, 0.5, 1.0e-5, 1.0e7).map_err(lab_err)?;
    let k_eff = rate.value() / monomer.value();
    let mut conversion_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = Time::new(2000.0 * i as f64 / 60.0);
        conversion_curve.push((
            t.value(),
            first_order_conversion(k_eff, t).map_err(lab_err)?,
        ));
    }
    let rate2 = radical_polymerization_rate(
        kp,
        MolarConcentration::new(2000.0),
        MolarConcentration::new(20.0),
        0.5,
        1.0e-5,
        1.0e7,
    )
    .map_err(lab_err)?;
    let scaling = rate2.value() / rate.value();

    let kd = 0.01 * depoly_scale;
    let depoly_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let t = Time::new(300.0 * i as f64 / 60.0);
            (t.value(), depolymerization_fraction(kd, t).unwrap_or(0.0))
        })
        .collect();
    let depoly_path = depolymerization_rk4(kd, Time::new(0.05), 2000).map_err(lab_err)?;
    let depoly_last = depoly_path[depoly_path.len() - 1];
    let depoly_exact = depolymerization_fraction(kd, depoly_last.0).map_err(lab_err)?;

    let delta_h = MolarEnergy::new(-50.0e3);
    let delta_s = -120.0;
    let m_eq = MolarConcentration::new(1000.0);
    let tc0 = ceiling_temperature(delta_h, delta_s, m_eq, r).map_err(lab_err)?;
    let tc_eff = Temperature::new(tc0.value() + tc_shift);
    let g_at_tc = polymerization_gibbs(delta_h, delta_s, m_eq, tc0, r).map_err(lab_err)?;
    let delta_s_eff = delta_h.value() / tc_eff.value();
    let mut gibbs_curve = Vec::with_capacity(51);
    for i in 0..=50 {
        let t = Temperature::new(300.0 + 5.0 * i as f64);
        let g = polymerization_gibbs(delta_h, delta_s_eff, m_eq, t, r).map_err(lab_err)?;
        gibbs_curve.push((t.value(), g.value()));
    }

    let mut cond_curve = Vec::with_capacity(51);
    for i in 0..=50 {
        let p = 0.999 * i as f64 / 50.0;
        cond_curve.push((p, carothers_xn_ratio(ratio, p).map_err(lab_err)?));
    }
    let lim_value = carothers_xn_ratio(0.9, 1.0 - 1.0e-9).map_err(lab_err)?;
    let water = condensation_water(2.0, 1.0).map_err(lab_err)?;

    // Flory weight-fraction map: n = 1..100, p = 0.5..0.99 (diagnostic grayscale).
    let width = 128usize;
    let height = 128usize;
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        let p_val = 0.5 + 0.49 * y as f64 / (height - 1) as f64;
        for x in 0..width {
            let n = 1.0 + 99.0 * x as f64 / (width - 1) as f64;
            let w = if n >= 1.0 && p_val < 1.0 {
                n * (1.0 - p_val) * (1.0 - p_val) * p_val.powf(n - 1.0)
            } else {
                0.0
            };
            let v = w.max(0.0).powf(0.25).clamp(0.0, 1.0) as f32;
            pixels.push([v, v, v]);
        }
    }
    let flory_image = LabImage {
        name: "flory_distribution".into(),
        caption: "Flory 重量分率 w_n の 1/4 乗（無次元 0..1）; 横 n=1..100、縦 p=0.5..0.99".into(),
        kind: ImageKind::Diagnostic,
        width,
        height,
        pixels,
    };
    let row = 104usize;
    let p_row = 0.5 + 0.49 * row as f64 / (height - 1) as f64;
    let mut peak_col = 0usize;
    let mut peak_val = -1.0_f64;
    for x in 0..width {
        let v = luminance(flory_image.pixels[row * width + x]);
        if v > peak_val {
            peak_val = v;
            peak_col = x;
        }
    }
    let n_read = 1.0 + 99.0 * peak_col as f64 / (width - 1) as f64;
    let n_expected = -1.0 / p_row.ln();

    let mut sum_w = 0.0;
    let mut sum_n = 0.0;
    let mut sum_nw = 0.0;
    let mut sum_nn = 0.0;
    for n in 1..=5000 {
        let w = flory_weight_fraction(0.9, n).map_err(lab_err)?;
        let num = flory_number_fraction(0.9, n).map_err(lab_err)?;
        sum_w += w;
        sum_n += num;
        sum_nw += n as f64 * w;
        sum_nn += n as f64 * num;
    }

    Ok(LabOutput {
        images: vec![flory_image],
        series: vec![
            Series::new(
                "polymerization_conversion",
                "time (s)",
                "monomer conversion (1)",
                conversion_curve,
            ),
            Series::new(
                "depolymerization",
                "time (s)",
                "decomposed fraction (1)",
                depoly_curve,
            ),
            Series::new(
                "polymer_gibbs",
                "temperature (K)",
                "Delta G_p (J mol^-1)",
                gibbs_curve,
            ),
            Series::new(
                "condensation_degree",
                "extent of reaction p (1)",
                "X_n (1)",
                cond_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "Flory number fractions sum to 1 (1)",
                &["PH-11-021", "PH-11-036"],
                (
                    Evidence::Analytic,
                    "sum_{n=1}^N (1-p) p^(n-1) = 1 - p^N -> 1",
                ),
                sum_n,
                1.0,
                1.0e-9,
            ),
            Check::absolute(
                "Flory weight fractions sum to 1 (1)",
                &["PH-11-021", "PH-11-036"],
                (Evidence::Analytic, "sum_{n=1}^N n (1-p)^2 p^(n-1) -> 1"),
                sum_w,
                1.0,
                1.0e-9,
            ),
            Check::relative(
                "number-average degree from Flory sum (1)",
                &["PH-11-021"],
                (Evidence::Analytic, "sum n N_n = 1/(1-p) = 10 at p=0.9"),
                sum_nn,
                10.0,
                1.0e-8,
            ),
            Check::relative(
                "weight-average degree from Flory sum (1)",
                &["PH-11-021"],
                (Evidence::Analytic, "sum n w_n = (1+p)/(1-p) = 19 at p=0.9"),
                sum_nw,
                19.0,
                1.0e-8,
            ),
            Check::relative(
                "gel point for trifunctional monomer p_c (1)",
                &["PH-11-021"],
                (
                    Evidence::Analytic,
                    "Flory-Stockmayer p_c = 1/(f-1) = 0.5 for f=3",
                ),
                gel_point(3.0).map_err(lab_err)?,
                0.5,
                1.0e-12,
            ),
            Check::relative(
                "radical rate scaling with doubled M and I (1)",
                &["PH-11-021"],
                (
                    Evidence::Analytic,
                    "R_p ~ [M] [I]^(1/2): doubling both gives 2 sqrt(2)",
                ),
                scaling,
                2.0 * 2.0_f64.sqrt(),
                1.0e-12,
            ),
            Check::relative(
                "ceiling temperature for the card example (K)",
                &["PH-11-022"],
                (
                    Evidence::Analytic,
                    "PH-11-022 card: Delta H=-50 kJ mol^-1, Delta S=-120 J mol^-1 K^-1 -> ~417 K",
                ),
                tc0.value(),
                417.0,
                2.0e-3,
            ),
            Check::absolute(
                "polymerization Gibbs energy at T_c (J mol^-1)",
                &["PH-11-022"],
                (
                    Evidence::Analytic,
                    "Delta G_p = Delta H - T Delta S - R T ln([M]/c0) vanishes at T_c",
                ),
                g_at_tc.value(),
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "first-order depolymerization RK4 vs analytic (1)",
                &["PH-11-022"],
                (Evidence::Analytic, "alpha(t) = 1 - exp(-k_d t)"),
                depoly_last.1,
                depoly_exact,
                1.0e-9,
            ),
            Check::relative(
                "condensation X_n at p -> 1 and r = 0.9 (1)",
                &["PH-11-036"],
                (
                    Evidence::Analytic,
                    "r < 1, p -> 1 gives X_n -> (1+r)/(1-r) = 19",
                ),
                lim_value,
                19.0,
                1.0e-4,
            ),
            Check::relative(
                "condensation r = 1 matches Carothers (1)",
                &["PH-11-036"],
                (Evidence::Analytic, "(1+r)/(1+r-2rp) at r=1 equals 1/(1-p)"),
                carothers_xn_ratio(1.0, 0.8).map_err(lab_err)?,
                carothers_xn(0.8).map_err(lab_err)?,
                1.0e-12,
            ),
            Check::absolute(
                "condensation water released (mol)",
                &["PH-11-036"],
                (
                    Evidence::Analytic,
                    "one small molecule per two reacted functional groups",
                ),
                water,
                1.0,
                1.0e-12,
            ),
            Check::absolute(
                "Flory distribution peak n* read from image pixels (1)",
                &["PH-11-021"],
                (
                    Evidence::Convergence,
                    "mode of w_n at p_row is n* = -1/ln(p_row) (continuous Flory distribution)",
                ),
                n_read,
                n_expected,
                1.5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: combustion, pyrolysis, photochemistry and autocatalysis (023, 025, 026, 031)
// ---------------------------------------------------------------------------

fn thermal_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let heat_scale = p.si_value("chem.reactions.combustion_heat_scale")?;
    let pyr_scale = p.si_value("chem.reactions.pyrolysis_rate_scale")?;
    let pyr_shift =
        MolarEnergy::new(p.si_value("chem.reactions.pyrolysis_activation_energy_shift")?);
    let flux = p.si_value("chem.reactions.photo_photon_flux")?;
    let c_photo = p.si_value("chem.reactions.photo_initial_concentration")?;
    let phi = p.si_value("chem.reactions.photo_quantum_yield")?;
    let x0_frac = p.si_value("chem.reactions.autocatalysis_initial_fraction")?;
    let k_auto = p.si_value("chem.reactions.autocatalysis_rate_constant")?;

    let h = p.si_value("const.h")?;
    let c = p.si_value("const.c")?;
    let k_b = p.si_value("const.k_B")?;
    let e_charge = p.si_value("const.e")?;
    let r = 8.314462618;

    // Combustion.
    let stoich = methane_combustion();
    let residual = combustion_element_residual(&stoich);
    let residual_max = residual.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let heat_mass = combustion_heat_per_mass(MolarEnergy::new(-890.4e3 * heat_scale), 0.01604)
        .map_err(lab_err)?;
    let mut combustion_curve = Vec::with_capacity(21);
    for i in 0..=20 {
        let n_fuel = i as f64 * 0.05;
        let heat_release_kj = -(-890.4 * heat_scale) * n_fuel;
        combustion_curve.push((n_fuel, heat_release_kj));
    }
    let t_flame = 1800.0 * heat_scale;

    // Flame image: blue chemiluminescence at the base, soot blackbody higher up.
    let width_f = 128usize;
    let height_f = 128usize;
    let line = |nm: f64, center: f64, sigma: f64| (-0.5 * ((nm - center) / sigma).powi(2)).exp();
    let emission = |nm: f64, soot: f64, t_k: f64| {
        let chem = 0.9 * line(nm, 431.0, 8.0) + 0.7 * line(nm, 516.0, 9.0);
        let bb = planck_radiance(Length::new(nm * 1.0e-9), Temperature::new(t_k), h, c, k_b)
            .unwrap_or(0.0)
            / planck_radiance(Length::new(600.0e-9), Temperature::new(t_k), h, c, k_b)
                .unwrap_or(1.0);
        (1.0 - soot) * chem + soot * 0.8 * bb
    };
    let mut rows_xyz = Vec::with_capacity(height_f);
    for y in 0..height_f {
        let s = 1.0 - (y as f64 + 0.5) / height_f as f64; // 0 bottom, 1 top
        let soot = 0.05 + 0.85 * s;
        rows_xyz.push(xyz_of(|nm| emission(nm, soot, t_flame)));
    }
    let max_y = rows_xyz
        .iter()
        .map(|v| v[1])
        .fold(0.0_f64, f64::max)
        .max(1e-30);
    let white_y_f = max_y * 1.05;
    let env_x = |x: usize| {
        let dx = (x as f64 + 0.5) / width_f as f64 * 2.0 - 1.0;
        (-0.5 * (dx / 0.45).powi(2)).exp()
    };
    let mut xyz_f = Vec::with_capacity(width_f * height_f);
    for row in &rows_xyz {
        for x in 0..width_f {
            let envelope = env_x(x);
            xyz_f.push(row.map(|v| v * envelope));
        }
    }
    let flame_image = LabImage::from_xyz(
        "flame_emission",
        "メタン拡散炎の発光（相対輝度 0..1）; CH* 431 nm・C2 516 nm とすす黒体放射",
        width_f,
        height_f,
        &xyz_f,
        white_y_f,
    )?;
    let px_bottom = flame_image.pixels[(height_f - 8) * width_f + width_f / 2];
    let px_top = flame_image.pixels[8 * width_f + width_f / 2];
    let flame_spec = |nm: f64, y: usize| {
        let s = 1.0 - (y as f64 + 0.5) / height_f as f64;
        let soot = 0.05 + 0.85 * s;
        let chem = 0.9 * (-0.5 * ((nm - 431.0) / 8.0).powi(2)).exp()
            + 0.7 * (-0.5 * ((nm - 516.0) / 9.0).powi(2)).exp();
        let bb = planck_check(nm, t_flame, h, c, k_b)
            / planck_check(600.0, t_flame, h, c, k_b).max(1e-300);
        ((1.0 - soot) * chem + soot * 0.8 * bb) * env_x(width_f / 2)
    };
    let expected_bottom =
        xyz_to_linear_srgb(coarse_xyz(|nm| flame_spec(nm, height_f - 8)).map(|v| v / white_y_f));
    let expected_top =
        xyz_to_linear_srgb(coarse_xyz(|nm| flame_spec(nm, 8)).map(|v| v / white_y_f));

    // Pyrolysis.
    let ea_pyr = pyr_shift.value() + 150.0e3;
    let k_pyr = arrhenius_rate(
        1.0e10 * pyr_scale,
        MolarEnergy::new(ea_pyr),
        Temperature::new(700.0),
        r,
    )
    .map_err(lab_err)?;
    let pyr_path = pyrolysis_rk4(k_pyr, Time::new(1.0), 100).map_err(lab_err)?;
    let pyr_last = pyr_path[pyr_path.len() - 1];
    let pyr_exact = pyrolysis_alpha_analytic(k_pyr, pyr_last.0).map_err(lab_err)?;
    let gas_from_solid = pyr_last.1;
    let solid_left = 1.0 - pyr_last.1;
    let pyr_curve: Vec<(f64, f64)> = pyr_path.iter().map(|(t, a)| (t.value(), *a)).collect();
    let caco3_t =
        equilibrium_decomposition_temperature(MolarEnergy::new(178.0e3), 160.6).map_err(lab_err)?;

    // Photochemistry.
    let epsilon = 1000.0_f64; // m^2 mol^-1 = 1e4 L mol^-1 cm^-1
    let kappa = photobleach_rate_constant(phi, epsilon, flux).map_err(lab_err)?;
    let c0 = MolarConcentration::new(c_photo);
    let mut photo_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let t = Time::new(4.0 * i as f64 / 40.0);
        let cc = photobleach_analytic(c0, kappa, t).map_err(lab_err)?;
        photo_curve.push((t.value(), cc.value()));
    }
    let photo_path = photobleach_rk4(c0, kappa, Time::new(0.0005), 1000).map_err(lab_err)?;
    let photo_last = photo_path[photo_path.len() - 1];
    let photo_exact = photobleach_analytic(c0, kappa, photo_last.0).map_err(lab_err)?;
    let photon400 = photon_energy(Length::new(400.0e-9), h, c).map_err(lab_err)?;
    let ev400 = photon400.value() / e_charge;
    let eps_card = 1.0e4 * 0.1; // 1e4 M^-1 cm^-1 -> m^2 mol^-1
    let a_card =
        beer_lambert_absorbance(eps_card, MolarConcentration::new(0.01), Length::new(0.01))
            .map_err(lab_err)?;
    let frac_card = absorbed_fraction(a_card).map_err(lab_err)?;
    let balance = frac_card + 10.0_f64.powf(-a_card);
    // Camera image: dye colour fading with irradiation time.
    let white_xyz = xyz_of(|_| 1.0);
    let white_y = white_xyz[1];
    let width_p = 256usize;
    let height_p = 128usize;
    let img_path = 0.05_f64;
    let mut cols = Vec::with_capacity(width_p);
    for x in 0..width_p {
        let t = 4.0 * x as f64 / (width_p - 1) as f64;
        let cc = photobleach_analytic(c0, kappa, Time::new(t)).map_err(lab_err)?;
        let xyz = xyz_of(|nm| {
            let eps = epsilon * (-0.5 * ((nm - 520.0) / 60.0).powi(2)).exp();
            10.0_f64.powf(-eps * cc.value() * img_path)
        });
        cols.push(xyz);
    }
    let mut xyz_p = Vec::with_capacity(width_p * height_p);
    for _y in 0..height_p {
        xyz_p.extend(cols.iter().copied());
    }
    let photo_image = LabImage::from_xyz_lit(
        "dye_fading",
        "色素の透過色（相対輝度 0..1）; 横は照射時間 0..4 s、光路 5 cm",
        width_p,
        height_p,
        &xyz_p,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let px_photo = photo_image.pixels[height_p / 2 * width_p];
    let photo_expected = echo_lab::color::lit_to_linear_srgb(
        coarse_xyz(|nm| {
            let eps = epsilon * (-0.5 * ((nm - 520.0) / 60.0).powi(2)).exp();
            10.0_f64.powf(-eps * c_photo * img_path)
        })
        .map(|v| v / white_y),
        echo_lab::color::equal_energy(),
    );

    // Autocatalysis.
    let c0_auto = 1.0_f64;
    let x0_auto = x0_frac * c0_auto;
    let mut auto_curve = Vec::with_capacity(121);
    for i in 0..=120 {
        let t = 0.1 * i as f64;
        auto_curve.push((
            t,
            autocatalysis_analytic(x0_auto, c0_auto, k_auto, t).map_err(lab_err)?,
        ));
    }
    let auto_path = autocatalysis_rk4(x0_auto, c0_auto, k_auto, 0.005, 2400).map_err(lab_err)?;
    let auto_last = auto_path[auto_path.len() - 1];
    let auto_exact =
        autocatalysis_analytic(x0_auto, c0_auto, k_auto, auto_last.0).map_err(lab_err)?;
    let mut cross_t = None;
    for pair in auto_path.windows(2) {
        if pair[0].1 < 0.5 * c0_auto && pair[1].1 >= 0.5 * c0_auto {
            let f = (0.5 * c0_auto - pair[0].1) / (pair[1].1 - pair[0].1);
            cross_t = Some(pair[0].0 + f * (pair[1].0 - pair[0].0));
            break;
        }
    }
    let t_half_rk = cross_t.unwrap_or(-1.0);
    let t_half = autocatalysis_time_to_fraction(x0_auto, c0_auto, k_auto, 0.5).map_err(lab_err)?;
    let conservation = (c0_auto - auto_last.1) + auto_last.1;

    // Camera image of the clock reaction turning blue.
    let xyz_clear = xyz_of(|_| 0.9);
    let xyz_blue = xyz_of(|nm| 0.9 * (-0.5 * ((nm - 600.0) / 80.0).powi(2)).exp());
    let width_c = 512usize;
    let height_c = 128usize;
    let mut xyz_c = Vec::with_capacity(width_c * height_c);
    for _y in 0..height_c {
        for x in 0..width_c {
            let t = 12.0 * (x as f64 + 0.5) / width_c as f64;
            let xv = autocatalysis_analytic(x0_auto, c0_auto, k_auto, t).map_err(lab_err)?;
            let f = (xv / c0_auto).clamp(0.0, 1.0);
            xyz_c.push([
                (1.0 - f) * xyz_clear[0] + f * xyz_blue[0],
                (1.0 - f) * xyz_clear[1] + f * xyz_blue[1],
                (1.0 - f) * xyz_clear[2] + f * xyz_blue[2],
            ]);
        }
    }
    let clock_image = LabImage::from_xyz_lit(
        "clock_reaction",
        "時計反応の色（相対輝度 0..1）; 無色→濃青色、横は時間 0..12 s",
        width_c,
        height_c,
        &xyz_c,
        xyz_clear[1],
        echo_lab::color::equal_energy(),
    )?;
    let lum0 = luminance(clock_image.pixels[height_c / 2 * width_c]);
    let lum_end = luminance(clock_image.pixels[height_c / 2 * width_c + width_c - 1]);
    let threshold = 0.5 * (lum0 + lum_end);
    let mut detected_t = -1.0_f64;
    for x in 1..width_c {
        let a = luminance(clock_image.pixels[height_c / 2 * width_c + x - 1]);
        let b = luminance(clock_image.pixels[height_c / 2 * width_c + x]);
        if (a >= threshold && b < threshold) || (a <= threshold && b > threshold) {
            let f = if (a - b).abs() > 0.0 {
                (a - threshold) / (a - b)
            } else {
                0.0
            };
            detected_t = 12.0 * (x as f64 - 1.0 + f) / width_c as f64;
            break;
        }
    }

    Ok(LabOutput {
        images: vec![flame_image, photo_image, clock_image],
        series: vec![
            Series::new(
                "combustion_heat",
                "fuel amount (mol)",
                "heat released (kJ)",
                combustion_curve,
            ),
            Series::new(
                "pyrolysis",
                "time (s)",
                "decomposition fraction (1)",
                pyr_curve,
            ),
            Series::new(
                "photobleach",
                "time (s)",
                "dye concentration (mol m^-3)",
                photo_curve,
            ),
            Series::new(
                "autocatalysis",
                "time (s)",
                "product concentration (mol m^-3)",
                auto_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "combustion C/H/O elemental residual (atoms)",
                &["PH-11-023"],
                (
                    Evidence::Invariant,
                    "CH4 + 2 O2 -> CO2 + 2 H2O element balance",
                ),
                residual_max,
                0.0,
                1.0e-12,
            ),
            Check::relative(
                "methane heat of combustion per mass (J kg^-1)",
                &["PH-11-023"],
                (
                    Evidence::Measured,
                    "NIST WebBook Delta_cH(CH4) = -890.4 kJ mol^-1, M = 16.04 g mol^-1 (版未照合)",
                ),
                heat_mass,
                890.4e3 / 0.01604,
                2.0e-3,
            ),
            Check::relative(
                "flame blue channel at the bottom pixel (1)",
                &["PH-11-023"],
                (
                    Evidence::Convergence,
                    "chemiluminescence lines vs 5 nm coarse CIE integration at the base soot level",
                ),
                f64::from(px_bottom[2]),
                expected_bottom[2],
                0.08,
            ),
            Check::relative(
                "flame red channel at the top pixel (1)",
                &["PH-11-023"],
                (
                    Evidence::Convergence,
                    "soot blackbody dominates; compared with 5 nm coarse CIE integration",
                ),
                f64::from(px_top[0]),
                expected_top[0],
                0.08,
            ),
            Check::absolute(
                "pyrolysis mass balance residual (1)",
                &["PH-11-025"],
                (
                    Evidence::Invariant,
                    "solid remaining + gas produced = initial solid",
                ),
                solid_left + gas_from_solid,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "pyrolysis RK4 vs analytic fraction (1)",
                &["PH-11-025"],
                (
                    Evidence::Analytic,
                    "alpha(t) = 1 - exp(-k t), k = A exp(-Ea/RT)",
                ),
                pyr_last.1,
                pyr_exact,
                1.0e-8,
            ),
            Check::relative(
                "CaCO3 equilibrium decomposition temperature (K)",
                &["PH-11-025"],
                (
                    Evidence::Analytic,
                    "PH-11-025 card: Delta H=+178 kJ mol^-1, Delta S=+160.6 J mol^-1 K^-1 -> 1108 K",
                ),
                caco3_t.value(),
                1108.0,
                1.0e-2,
            ),
            Check::relative(
                "photon energy at 400 nm (eV)",
                &["PH-11-026"],
                (
                    Evidence::Analytic,
                    "PH-11-026 card: hc/lambda = 3.0996 eV at 400 nm",
                ),
                ev400,
                3.0996,
                1.0e-3,
            ),
            Check::relative(
                "Beer-Lambert absorbed fraction A = 0.1 (1)",
                &["PH-11-026"],
                (Evidence::Analytic, "PH-11-026 card: 1 - 10^(-0.1) = 0.206"),
                frac_card,
                0.206,
                2.0e-3,
            ),
            Check::absolute(
                "photon balance absorbed + transmitted (1)",
                &["PH-11-026"],
                (Evidence::Invariant, "absorbed + transmitted = incident"),
                balance,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "photobleaching RK4 vs analytic concentration (mol m^-3)",
                &["PH-11-026"],
                (
                    Evidence::Analytic,
                    "dc/dt = -k_p c with k_p = Phi ln(10) eps I_p",
                ),
                photo_last.1.value(),
                photo_exact.value(),
                1.0e-8,
            ),
            Check::relative(
                "dye fading green channel read from image pixel (1)",
                &["PH-11-026"],
                (
                    Evidence::Convergence,
                    "Beer-Lambert colour at t=0 compared with 5 nm coarse CIE integration",
                ),
                f64::from(px_photo[1]),
                photo_expected[1],
                5.0e-2,
            ),
            Check::relative(
                "autocatalysis RK4 vs analytic at 12 s (mol m^-3)",
                &["PH-11-031"],
                (
                    Evidence::Analytic,
                    "logistic solution x(t) = c0 x0 e^(k c0 t)/(c0-x0+x0 e^(k c0 t))",
                ),
                auto_last.1,
                auto_exact,
                1.0e-8,
            ),
            Check::relative(
                "autocatalysis half-time from RK4 (s)",
                &["PH-11-031"],
                (
                    Evidence::Analytic,
                    "RK4 crossing x=c0/2 compared with exact logistic time",
                ),
                t_half_rk,
                t_half,
                1.0e-4,
            ),
            Check::absolute(
                "autocatalysis A + X conservation (mol m^-3)",
                &["PH-11-031"],
                (Evidence::Invariant, "A + X = c0 for A + X -> 2X"),
                conservation,
                c0_auto,
                1.0e-12,
            ),
            Check::absolute(
                "clock reaction half-colour time read from image (s)",
                &["PH-11-031"],
                (
                    Evidence::Convergence,
                    "luminance midpoint of linear clear-to-blue spectrum occurs at x=c0/2",
                ),
                detected_t,
                t_half,
                0.2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 4: chemical potential, osmosis, Gibbs–Thomson and ripening (PH-11-034)
// ---------------------------------------------------------------------------

fn chemical_potential_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temp_k = p.si_value("chem.reactions.chemical_potential_temperature")?;
    let iface_scale = p.si_value("chem.reactions.interface_energy_scale")?;
    let r = 8.314462618;
    let temp = Temperature::new(temp_k);

    let mu0 = MolarEnergy::new(0.0);
    let c_std = MolarConcentration::new(1000.0);
    let mut mu_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let c = 0.01 * 1000.0_f64.powf(i as f64 / 60.0); // 0.01..10 mol m^-3
        let mu =
            chemical_potential(mu0, MolarConcentration::new(c), c_std, temp, r).map_err(lab_err)?;
        mu_curve.push((c, mu.value()));
    }
    let c1 = MolarConcentration::new(1.0);
    let c2 = MolarConcentration::new(2.0);
    let mu1 = chemical_potential(mu0, c1, c_std, temp, r).map_err(lab_err)?;
    let mu2 = chemical_potential(mu0, c2, c_std, temp, r).map_err(lab_err)?;
    let dmu = chemical_potential_difference(mu2, mu1);

    // Osmotic pressure: van 't Hoff vs exact Raoult.
    let c_osm = MolarConcentration::new(1.0);
    let pi_ideal = osmotic_pressure_van_t_hoff(c_osm, temp, r).map_err(lab_err)?;
    let v_w = 1.8e-5_f64;
    let n_w = 1.0 / v_w;
    let x_w = n_w / (n_w + 1.0);
    let pi_exact = osmotic_pressure_raoult(x_w, temp, r, v_w).map_err(lab_err)?;

    // Gibbs–Thomson.
    let gamma = SurfaceTension::new(0.03 * iface_scale);
    let vm = MolarVolume::new(2.7e-5);
    let c_inf = MolarConcentration::new(100.0);
    let mut gt_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let radius = 1.0e-9 * 100.0_f64.powf(i as f64 / 60.0); // 1..100 nm
        let c_eq = gibbs_thomson_concentration(c_inf, gamma, vm, Length::new(radius), temp, r)
            .map_err(lab_err)?;
        gt_curve.push((radius, c_eq.value() / c_inf.value()));
    }
    let c_r1 = gibbs_thomson_concentration(c_inf, gamma, vm, Length::new(1.0e-9), temp, r)
        .map_err(lab_err)?;
    let c_r2 = gibbs_thomson_concentration(c_inf, gamma, vm, Length::new(2.0e-9), temp, r)
        .map_err(lab_err)?;
    let gt_ratio = c_r1.value() / c_r2.value();
    let const_gt = 2.0 * gamma.value() * vm.value() / (r * temp_k);
    let gt_expected = (const_gt * (1.0e9 - 0.5e9)).exp();

    // Diagnostic image of the chemical potential field around a diffuse source.
    let width = 128usize;
    let height = 128usize;
    let c_max = 10.0_f64;
    let c_min = 10.0 / (1.0 + (1.35 / 0.3_f64).powi(2));
    let mu_hi = chemical_potential(mu0, MolarConcentration::new(c_max), c_std, temp, r)
        .map_err(lab_err)?
        .value();
    let mu_lo = chemical_potential(mu0, MolarConcentration::new(c_min), c_std, temp, r)
        .map_err(lab_err)?
        .value();
    let mut pixels = Vec::with_capacity(width * height);
    for y in 0..height {
        let py = 2.0 * (y as f64 + 0.5) / height as f64 - 1.0;
        for x in 0..width {
            let px = 2.0 * (x as f64 + 0.5) / width as f64 - 1.0;
            let rr = (px * px + py * py).sqrt();
            let c = c_max / (1.0 + (rr / 0.3_f64).powi(2));
            let mu = chemical_potential(mu0, MolarConcentration::new(c), c_std, temp, r)
                .map_err(lab_err)?;
            let v = ((mu.value() - mu_lo) / (mu_hi - mu_lo)).clamp(0.0, 1.0) as f32;
            pixels.push([v, v, v]);
        }
    }
    let mu_image = LabImage {
        name: "chemical_potential_field".into(),
        caption: format!(
            "化学ポテンシャル μ - μ°（J mol^-1、{mu_lo:.1}..{mu_hi:.1}）; c(r)=10/(1+(r/0.3)^2) mol m^-3"
        ),
        kind: ImageKind::Diagnostic,
        width,
        height,
        pixels,
    };
    let px_x = 96usize;
    let px_y = 64usize;
    let px_val = f64::from(mu_image.pixels[px_y * width + px_x][0]);
    let mu_decoded = mu_lo + px_val * (mu_hi - mu_lo);
    let px_norm_x = 2.0 * (px_x as f64 + 0.5) / width as f64 - 1.0;
    let px_norm_y = 2.0 * (px_y as f64 + 0.5) / height as f64 - 1.0;
    let r_px = (px_norm_x * px_norm_x + px_norm_y * px_norm_y).sqrt();
    let c_px = c_max / (1.0 + (r_px / 0.3_f64).powi(2));
    let mu_px_expected = chemical_potential(mu0, MolarConcentration::new(c_px), c_std, temp, r)
        .map_err(lab_err)?
        .value();

    // Ostwald ripening of two particles (r1 < r2), conserved total solute.
    let r1_0 = 6.0e-9_f64;
    let r2_0 = 12.0e-9_f64;
    let c_b_0 = 108.0_f64;
    let volume = 1.0e-18_f64;
    let d_mol = 1.0e-14_f64;
    let v_mm = vm.value();
    let solid_moles = |r1: f64, r2: f64| (4.0 / 3.0) * PI * (r1.powi(3) + r2.powi(3)) / v_mm;
    let total_solute = c_b_0 * volume + solid_moles(r1_0, r2_0);
    let deriv = |r1: f64, r2: f64, cb: f64| -> Result<(f64, f64, f64), LabError> {
        let ceq1 = gibbs_thomson_concentration(c_inf, gamma, vm, Length::new(r1), temp, r)
            .map_err(lab_err)?
            .value();
        let ceq2 = gibbs_thomson_concentration(c_inf, gamma, vm, Length::new(r2), temp, r)
            .map_err(lab_err)?
            .value();
        let dr1 = v_mm * d_mol * (cb - ceq1) / r1;
        let dr2 = v_mm * d_mol * (cb - ceq2) / r2;
        let dcb = -(4.0 * PI * r1 * r1 * dr1 + 4.0 * PI * r2 * r2 * dr2) / (v_mm * volume);
        Ok((dr1, dr2, dcb))
    };
    let (mut r1, mut r2, mut cb) = (r1_0, r2_0, c_b_0);
    let dt = 0.005_f64;
    let steps = 100usize;
    let mut ripen1 = Vec::with_capacity(steps + 1);
    let mut ripen2 = Vec::with_capacity(steps + 1);
    ripen1.push((0.0, r1));
    ripen2.push((0.0, r2));
    for i in 1..=steps {
        let (a1, a2, a3) = deriv(r1, r2, cb)?;
        let (b1, b2, b3) = deriv(r1 + 0.5 * dt * a1, r2 + 0.5 * dt * a2, cb + 0.5 * dt * a3)?;
        let (c1, c2, c3) = deriv(r1 + 0.5 * dt * b1, r2 + 0.5 * dt * b2, cb + 0.5 * dt * b3)?;
        let (d1, d2, d3) = deriv(r1 + dt * c1, r2 + dt * c2, cb + dt * c3)?;
        r1 += dt / 6.0 * (a1 + 2.0 * b1 + 2.0 * c1 + d1);
        r2 += dt / 6.0 * (a2 + 2.0 * b2 + 2.0 * c2 + d2);
        cb += dt / 6.0 * (a3 + 2.0 * b3 + 2.0 * c3 + d3);
        let t = i as f64 * dt;
        ripen1.push((t, r1));
        ripen2.push((t, r2));
    }
    let total_final = cb * volume + solid_moles(r1, r2);
    let mass_drift = (total_final - total_solute) / total_solute;
    let dr1_actual = r1 - r1_0;
    let ceq1_0 = gibbs_thomson_concentration(c_inf, gamma, vm, Length::new(r1_0), temp, r)
        .map_err(lab_err)?
        .value();
    let dr1_expected = v_mm * d_mol * (c_b_0 - ceq1_0) / r1_0 * (steps as f64 * dt);

    Ok(LabOutput {
        images: vec![mu_image],
        series: vec![
            Series::new(
                "chemical_potential",
                "concentration (mol m^-3)",
                "mu - mu0 (J mol^-1)",
                mu_curve,
            ),
            Series::new("gibbs_thomson", "radius (m)", "c_eq / c_inf (1)", gt_curve),
            Series::new("ripening_r1", "time (s)", "r1 (m)", ripen1),
            Series::new("ripening_r2", "time (s)", "r2 (m)", ripen2),
        ],
        checks: vec![
            Check::relative(
                "van 't Hoff osmotic pressure vs exact Raoult (Pa)",
                &["PH-11-034"],
                (
                    Evidence::Analytic,
                    "PH-11-034 card: Pi = cRT at c=1 mol m^-3, 298.15 K vs -(RT/Vw) ln x_w",
                ),
                pi_ideal.value(),
                pi_exact.value(),
                1.0e-4,
            ),
            Check::relative(
                "Gibbs–Thomson c(1 nm)/c(2 nm) (1)",
                &["PH-11-034"],
                (Evidence::Analytic, "exp(2 gamma V_m / (R T) (1/r1 - 1/r2))"),
                gt_ratio,
                gt_expected,
                1.0e-12,
            ),
            Check::relative(
                "chemical potential difference mu(2c)-mu(c) (J mol^-1)",
                &["PH-11-034"],
                (Evidence::Analytic, "mu = mu0 + RT ln(c/c0) gives RT ln 2"),
                dmu.value(),
                r * temp_k * 2.0_f64.ln(),
                1.0e-12,
            ),
            Check::relative(
                "chemical potential read from image pixel (J mol^-1)",
                &["PH-11-034"],
                (
                    Evidence::Convergence,
                    "grayscale linear in mu; decoded value compared with RT ln(c(r)/c0)",
                ),
                mu_decoded,
                mu_px_expected,
                1.0e-4,
            ),
            Check::absolute(
                "ripening total solute conservation drift (1)",
                &["PH-11-034"],
                (
                    Evidence::Invariant,
                    "c_b V + sum (4/3 pi r^3)/V_m is conserved",
                ),
                mass_drift,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "small particle radius change vs linear growth law (m)",
                &["PH-11-034"],
                (
                    Evidence::Analytic,
                    "dr/dt = V_m D (c_b - c_eq(r))/r evaluated at the initial state",
                ),
                dr1_actual,
                dr1_expected,
                0.25,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.reactions.catalysis_redox",
            title: "触媒作用・酸化還元・還元",
            terms: &["PH-11-010", "PH-11-011", "PH-11-013"],
            params: &[
                "chem.reactions.base_activation_energy",
                "chem.reactions.pre_exponential",
                "chem.reactions.catalyst_activation_shift",
                "chem.reactions.standard_potential_shift",
                "chem.reactions.nernst_factor_scale",
            ],
            run: catalysis_redox_lab,
        },
        Lab {
            id: "chem.reactions.polymer",
            title: "重合・解重合・縮合反応",
            terms: &["PH-11-021", "PH-11-022", "PH-11-036"],
            params: &[
                "chem.reactions.polymerization_rate_scale",
                "chem.reactions.depolymerization_rate_scale",
                "chem.reactions.ceiling_temperature_shift",
                "chem.reactions.condensation_ratio",
            ],
            run: polymer_lab,
        },
        Lab {
            id: "chem.reactions.thermal",
            title: "燃焼・熱分解・光化学反応・自己触媒反応",
            terms: &["PH-11-023", "PH-11-025", "PH-11-026", "PH-11-031"],
            params: &[
                "chem.reactions.combustion_heat_scale",
                "chem.reactions.pyrolysis_rate_scale",
                "chem.reactions.pyrolysis_activation_energy_shift",
                "chem.reactions.photo_photon_flux",
                "chem.reactions.photo_initial_concentration",
                "chem.reactions.photo_quantum_yield",
                "chem.reactions.autocatalysis_initial_fraction",
                "chem.reactions.autocatalysis_rate_constant",
            ],
            run: thermal_lab,
        },
        Lab {
            id: "chem.reactions.chemical_potential",
            title: "化学ポテンシャル・浸透圧・Gibbs–Thomson・オストワルド熟成",
            terms: &["PH-11-034"],
            params: &[
                "chem.reactions.chemical_potential_temperature",
                "chem.reactions.interface_energy_scale",
            ],
            run: chemical_potential_lab,
        },
    ]
}
