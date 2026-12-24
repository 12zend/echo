//! Phenomenon labs of T-0365: solutions, dissolution, precipitation, complexes, humidity,
//! supercritical CO2, solubility temperature dependence and Henry's law (ADR-0008).
//!
//! Terms: PH-11-016, PH-11-018, PH-11-019, PH-11-020, PH-11-039, PH-11-042,
//! PH-11-043, PH-11-044, PH-11-061, PH-11-062, PH-11-063

use core::f64::consts::{PI, SQRT_2};

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{
    AmountOfSubstance, Area, Length, Mass, Pressure, Temperature, Time, Volume,
};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::solutions::{
    DiffusionCoefficient, MolarConcentration, MolarEnergy, PengRobinson, SurfaceTension,
    classical_nucleation, complex_1to1, deliquescence_fraction, dissolution_analytic,
    dissolution_rk4, efflorescence_analytic, efflorescence_rate_factor, efflorescence_rk4,
    henry_closed_pressure, henry_molality, is_supercritical, moles_from_mole_fraction,
    noyes_whitney_rate, nucleus_free_energy, peng_robinson_critical_volume,
    peng_robinson_molar_volume, peng_robinson_pressure, precipitate_equilibrium, remaining_solid,
    rock_salt_density, salting_out_state, saturated_water_activity, setschemow_solubility,
    vant_hoff_fraction, vant_hoff_rk4, wulff_polygon,
};

fn luminance(rgb: [f32; 3]) -> f64 {
    0.2126 * f64::from(rgb[0]) + 0.7152 * f64::from(rgb[1]) + 0.0722 * f64::from(rgb[2])
}

/// Coarse (5 nm) CIE integration used as an independent expected-value path for pixel readback.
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
// Lab 1: dissolution, precipitation and crystal habit (PH-11-016, 018, 020)
// ---------------------------------------------------------------------------

fn dissolution_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sol_scale = p.si_value("chem.solutions.solubility_scale")?;
    let rate_scale = p.si_value("chem.solutions.dissolution_rate_scale")?;
    let sigma_scale = p.si_value("chem.solutions.surface_energy_scale")?;
    let habit_scale = p.si_value("chem.solutions.habit_anisotropy_scale")?;
    let k_b = p.si_value("const.k_B")?;
    let n_a = p.si_value("const.N_A")?;

    // Noyes–Whitney dissolution curve.
    let volume = 1.0e-6_f64; // m^3
    let c_sat_value = 1000.0 * sol_scale; // mol m^-3
    let c_sat = MolarConcentration::new(c_sat_value);
    let diffusion = DiffusionCoefficient::new(1.6e-9 * rate_scale);
    let area = Area::new(1.0e-4);
    let delta = Length::new(1.0e-4);
    let k = diffusion.value() * area.value() / (delta.value() * volume);
    let dt = Time::new(1.0);
    let path = dissolution_rk4(k, c_sat, MolarConcentration::new(0.0), dt, 600).map_err(lab_err)?;
    let last = path[path.len() - 1];
    let exact =
        dissolution_analytic(k, c_sat, MolarConcentration::new(0.0), last.0).map_err(lab_err)?;
    let total_solute = AmountOfSubstance::new(1.2 * c_sat_value * volume);
    let solid_left = remaining_solid(total_solute, Volume::new(volume), last.1).map_err(lab_err)?;
    let mass_balance_value = solid_left.value() + last.1.value() * volume;
    let rate_zero = noyes_whitney_rate(diffusion, area, c_sat, c_sat, delta).map_err(lab_err)?;
    let rate_saturated =
        noyes_whitney_rate(diffusion, area, c_sat, MolarConcentration::new(0.0), delta)
            .map_err(lab_err)?;
    let rate_expected = diffusion.value() * area.value() * c_sat_value / delta.value();

    // Classical nucleation barrier and critical radius.
    let temperature = Temperature::new(300.0);
    let supersaturation = 1.0 + sol_scale;
    let gamma = SurfaceTension::new(0.03 * sigma_scale);
    let v_m = Volume::new(4.48e-29);
    let nucleus =
        classical_nucleation(gamma, v_m, supersaturation, temperature, k_b).map_err(lab_err)?;
    let barrier_alternate = 4.0 / 3.0 * PI * gamma.value() * nucleus.radius.value().powi(2);
    let h = nucleus.radius.value() * 1.0e-4;
    let gp = nucleus_free_energy(
        Length::new(nucleus.radius.value() + h),
        gamma,
        v_m,
        supersaturation,
        temperature,
        k_b,
    )
    .map_err(lab_err)?;
    let gm = nucleus_free_energy(
        Length::new(nucleus.radius.value() - h),
        gamma,
        v_m,
        supersaturation,
        temperature,
        k_b,
    )
    .map_err(lab_err)?;
    let derivative_abs = (gp.value() - gm.value()).abs() / (2.0 * h);
    let derivative_scaled = derivative_abs * nucleus.radius.value() / nucleus.barrier.value();

    let mut barrier_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let s = 1.05 + i as f64 * 0.1;
        let n = classical_nucleation(gamma, v_m, s, temperature, k_b).map_err(lab_err)?;
        barrier_curve.push((s, n.barrier.value()));
    }

    // Wulff cross-section: {100} square with {110} corner truncation.
    let h100 = 1.0_f64;
    let h110 = h100 * SQRT_2 * habit_scale;
    // Isotropic control: equal face distances give a regular octagon (all vertex radii equal).
    let isotropic = wulff_polygon(1.0, 1.0).map_err(lab_err)?;
    let radii: Vec<f64> = isotropic
        .iter()
        .map(|(x, y)| (x * x + y * y).sqrt())
        .collect();
    let r_mean = radii.iter().sum::<f64>() / radii.len() as f64;
    let r_spread = (radii.iter().copied().fold(f64::NEG_INFINITY, f64::max)
        - radii.iter().copied().fold(f64::INFINITY, f64::min))
        / r_mean;

    let width = 128usize;
    let height = 128usize;
    let domain_half = 1.5_f64;
    let edge = 0.02_f64;
    let mut pixels = Vec::with_capacity(width * height);
    let mut sum_v = 0.0;
    for y in 0..height {
        for x in 0..width {
            let px = (2.0 * (x as f64 + 0.5) / width as f64 - 1.0) * domain_half;
            let py = (1.0 - 2.0 * (y as f64 + 0.5) / height as f64) * domain_half;
            let margin = (h100 - px.abs().max(py.abs())).min(h110 - (px.abs() + py.abs()) / SQRT_2);
            let v = (0.5 + margin / edge).clamp(0.0, 1.0);
            sum_v += v;
            pixels.push([v as f32, v as f32, v as f32]);
        }
    }
    let image = LabImage {
        name: "wulff_section".into(),
        caption: "Wulff 断面の内部指標（無次元、0..1）; 座標は h_100 = 1 の ±1.5 の範囲".into(),
        kind: echo_lab::ImageKind::Diagnostic,
        width,
        height,
        pixels,
    };
    let covered_area = sum_v / (width * height) as f64 * (2.0 * domain_half).powi(2);
    let expected_area = if h110 >= h100 * SQRT_2 {
        4.0 * h100 * h100
    } else {
        let leg = 2.0 * h100 - SQRT_2 * h110;
        4.0 * h100 * h100 - 2.0 * leg * leg
    };
    // Lattice density of rock salt from the lattice constant.
    let density = rock_salt_density(0.05844, Length::new(0.564e-9), n_a).map_err(lab_err)?;
    let solubility_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by(20)
        .map(|(t, c)| (t.value(), c.value()))
        .collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "dissolution",
                "time (s)",
                "concentration (mol m^-3)",
                solubility_curve,
            ),
            Series::new(
                "nucleation_barrier",
                "supersaturation (1)",
                "Delta G* (J)",
                barrier_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "dissolved concentration at 600 s vs analytic (mol m^-3)",
                &["PH-11-016"],
                (
                    Evidence::Analytic,
                    "c(t) = c_sat + (c0 - c_sat) exp(-k t), k = D A/(delta V)",
                ),
                last.1.value(),
                exact.value(),
                1.0e-8,
            ),
            Check::relative(
                "Noyes-Whitney rate at c_b = 0 (mol s^-1)",
                &["PH-11-016"],
                (Evidence::Analytic, "D A c_sat / delta"),
                rate_saturated.value(),
                rate_expected,
                1.0e-12,
            ),
            Check::absolute(
                "solute mass balance drift (mol)",
                &["PH-11-016"],
                (
                    Evidence::Invariant,
                    "solid_left + dissolved * V = total solute",
                ),
                mass_balance_value,
                total_solute.value(),
                1.0e-12 * total_solute.value(),
            ),
            Check::absolute(
                "dissolution rate at saturation (mol s^-1)",
                &["PH-11-016"],
                (Evidence::Analytic, "c_b = c_s: dm/dt = 0 (card L1)"),
                rate_zero.value(),
                0.0,
                1.0e-15,
            ),
            Check::relative(
                "critical-nucleus barrier from (4/3) pi gamma r*^2 (J)",
                &["PH-11-018"],
                (Evidence::Analytic, "at r*, Delta G* = 4 pi gamma r*^2 / 3"),
                nucleus.barrier.value(),
                barrier_alternate,
                1.0e-10,
            ),
            Check::absolute(
                "r* |d Delta G / dr| / Delta G* at r* (1)",
                &["PH-11-018"],
                (
                    Evidence::Analytic,
                    "stationary point of 4 pi r^2 gamma - 4/3 pi r^3 Delta g_v",
                ),
                derivative_scaled,
                0.0,
                1.0e-6,
            ),
            Check::absolute(
                "isotropic Wulff vertex radius spread (1)",
                &["PH-11-020"],
                (
                    Evidence::Analytic,
                    "equal surface energies give a regular octagon on one circle",
                ),
                r_spread,
                0.0,
                1.0e-10,
            ),
            Check::absolute(
                "Wulff section area read from image pixels (1)",
                &["PH-11-020"],
                (
                    Evidence::Convergence,
                    "pixel-integrated polygon vs closed-form half-plane area",
                ),
                covered_area,
                expected_area,
                0.05 * expected_area,
            ),
            Check::relative(
                "NaCl density from the rock-salt lattice (kg m^-3)",
                &["PH-11-020"],
                (
                    Evidence::Measured,
                    "CRC Handbook NaCl 2.165 g cm^-3 (25 °C, 版未照合); rho = 4M/(N_A a^3)",
                ),
                density.value(),
                2165.0,
                0.002,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: precipitation of AgCl and complex colour (PH-11-019, 039)
// ---------------------------------------------------------------------------

fn precipitate_complex_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let ksp_scale = p.si_value("chem.solutions.ksp_scale")?;
    let kf_scale = p.si_value("chem.solutions.complex_formation_scale")?;
    let eps_scale = p.si_value("chem.solutions.complex_extinction_scale")?;

    let ksp_si = 1.8e-10 * 1.0e6 * ksp_scale; // (mol m^-3)^2
    let c_ag = MolarConcentration::new(0.5);
    let state = precipitate_equilibrium(c_ag, c_ag, ksp_si).map_err(lab_err)?;
    let q_over_ksp = (c_ag.value() * c_ag.value()) / ksp_si;
    // Closed-form root in the check (independent of the bisection in the model).
    let sum = 0.5 + 0.5;
    let disc = (sum * sum - 4.0 * (0.25 - ksp_si)).max(0.0);
    let precip_closed = 0.5 * (sum - disc.sqrt()) * 2.0 / 2.0;

    let mut precip_curve = Vec::with_capacity(81);
    for i in 0..=80 {
        let cl = 2.0 * i as f64 / 80.0;
        let st =
            precipitate_equilibrium(c_ag, MolarConcentration::new(cl), ksp_si).map_err(lab_err)?;
        precip_curve.push((cl, st.precipitate.value()));
    }

    // White suspension image (Camera): scattering optical depth proportional to precipitated AgCl.
    let white_xyz = xyz_of(|_| 1.0);
    let white_y = white_xyz[1];
    let width_p = 1024usize;
    let height_p = 128usize;
    let mut xyz_precip = Vec::with_capacity(width_p * height_p);
    for _y in 0..height_p {
        for x in 0..width_p {
            let cl = 2.0 * (x as f64 + 0.5) / width_p as f64;
            let st = precipitate_equilibrium(c_ag, MolarConcentration::new(cl), ksp_si)
                .map_err(lab_err)?;
            let tau = 4.0 * st.precipitate.value();
            let b = 1.0 - (-tau).exp();
            xyz_precip.push(white_xyz.map(|v| v * b));
        }
    }
    let precip_image = LabImage::from_xyz_lit(
        "agcl_suspension",
        "AgCl 懸濁の散乱光（白色・相対輝度 0..1）; 横は Cl^- = 0..2 mol m^-3",
        width_p,
        height_p,
        &xyz_precip,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let read_col = 96usize;
    let px_precip = precip_image.pixels[8 * width_p + read_col];
    let lum_precip = luminance(px_precip);
    let cl_read = 2.0 * (read_col as f64 + 0.5) / width_p as f64;
    let sum_read = 0.5 + cl_read;
    let disc_r = (sum_read * sum_read - 4.0 * (0.5 * cl_read - ksp_si)).max(0.0);
    let precip_read = 0.5 * (sum_read - disc_r.sqrt());
    let lum_expected = 1.0 - (-4.0 * precip_read).exp();

    // 1:1 complex equilibrium and blue solution colour.
    let k_f = 10.0 * kf_scale; // m^3 mol^-1 (1e4 L mol^-1)
    let complex_state = complex_1to1(
        MolarConcentration::new(1.0),
        MolarConcentration::new(1.0),
        k_f,
    )
    .map_err(lab_err)?;
    let mut complex_curve = Vec::with_capacity(81);
    for i in 0..=80 {
        let ligand = 8.0 * i as f64 / 80.0;
        let st = complex_1to1(
            MolarConcentration::new(1.0),
            MolarConcentration::new(ligand),
            k_f,
        )
        .map_err(lab_err)?;
        complex_curve.push((ligand, st.complex.value()));
    }

    let eps_peak = 100.0 * eps_scale; // m^2 mol^-1 (1e3 L mol^-1 cm^-1)
    let path_len = 0.01_f64; // m
    let absorption = |nm: f64, c: f64| {
        let eps = eps_peak * (-0.5 * ((nm - 600.0) / 55.0).powi(2)).exp();
        eps * c * path_len
    };
    let width = 256usize;
    let height = 128usize;
    let mut xyz_complex = Vec::with_capacity(width * height);
    let ligand_max = 8.0_f64;
    for _y in 0..height {
        for x in 0..width {
            let ligand = ligand_max * x as f64 / (width - 1) as f64;
            let st = complex_1to1(
                MolarConcentration::new(1.0),
                MolarConcentration::new(ligand),
                k_f,
            )
            .map_err(lab_err)?;
            let c = st.complex.value();
            xyz_complex.push(xyz_of(|nm| 10.0_f64.powf(-absorption(nm, c))));
        }
    }
    let complex_image = LabImage::from_xyz_lit(
        "complex_colour",
        "Cu–NH3 錯体の透過色（平坦スペクトル、光路 1 cm、ε_peak 600 nm）; 横は配位子 0..8 mol m^-3",
        width,
        height,
        &xyz_complex,
        white_xyz[1],
        echo_lab::color::equal_energy(),
    )?;
    let col_read = 96usize;
    let ligand_read = ligand_max * col_read as f64 / (width - 1) as f64;
    // Closed-form quadratic concentration in the check.
    let k = k_f;
    let m0 = 1.0_f64;
    let l0 = ligand_read;
    let bcoef = m0 + l0 + 1.0 / k;
    let c_closed = 0.5 * (bcoef - (bcoef * bcoef - 4.0 * m0 * l0).sqrt());
    let coarse_trans = coarse_xyz(|nm| 10.0_f64.powf(-absorption(nm, c_closed)));
    let coarse_white = coarse_xyz(|_| 1.0);
    let expected_rgb = echo_lab::color::lit_to_linear_srgb(
        [
            coarse_trans[0] / coarse_white[1],
            coarse_trans[1] / coarse_white[1],
            coarse_trans[2] / coarse_white[1],
        ],
        echo_lab::color::equal_energy(),
    );
    let px_complex = complex_image.pixels[height / 2 * width + col_read];

    Ok(LabOutput {
        images: vec![precip_image, complex_image],
        series: vec![
            Series::new(
                "precipitated_agcl",
                "Cl^- (mol m^-3)",
                "AgCl precipitated (mol m^-3)",
                precip_curve,
            ),
            Series::new(
                "complex_fraction",
                "ligand total (mol m^-3)",
                "ML (mol m^-3)",
                complex_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "AgCl equilibrium [Ag+][Cl-] / K_sp (1)",
                &["PH-11-019"],
                (Evidence::Invariant, "solubility product at equilibrium"),
                state.metal.value() * state.ligand.value() / ksp_si,
                1.0,
                1.0e-9,
            ),
            Check::relative(
                "AgCl precipitated vs closed-form quadratic (mol m^-3)",
                &["PH-11-019"],
                (
                    Evidence::Analytic,
                    "x = ((cM+cL) - sqrt((cM+cL)^2 - 4(cM cL - K_sp)))/2",
                ),
                state.precipitate.value(),
                precip_closed,
                1.0e-8,
            ),
            Check::absolute(
                "AgCl silver mass balance drift (mol m^-3)",
                &["PH-11-019"],
                (Evidence::Invariant, "[Ag+] + precipitate = initial Ag"),
                state.metal.value() + state.precipitate.value(),
                0.5,
                1.0e-10,
            ),
            Check::relative(
                "initial Q/K_sp for 0.5 mol m^-3 AgCl (1)",
                &["PH-11-019"],
                (
                    Evidence::Analytic,
                    "Q = c^2, Q/K_sp = 1.4e3 at the card example",
                ),
                q_over_ksp,
                0.25 / 1.8e-4,
                1.0e-9,
            ),
            Check::relative(
                "suspension luminance read from image pixel (1)",
                &["PH-11-019"],
                (
                    Evidence::Analytic,
                    "L = 1 - exp(-4 p), p from closed-form precipitation equilibrium",
                ),
                lum_precip,
                lum_expected,
                1.0e-3,
            ),
            Check::relative(
                "1:1 complex [ML] vs card example 7.30e-4 M (mol m^-3)",
                &["PH-11-039"],
                (
                    Evidence::Measured,
                    "PH-11-039 card numeric example K_f=1e4 M^-1, 1 mM each",
                ),
                complex_state.complex.value() / 1000.0,
                7.30e-4,
                1.0e-3,
            ),
            Check::relative(
                "1:1 complex mass balance metal (mol m^-3)",
                &["PH-11-039"],
                (Evidence::Invariant, "[M] + [ML] = M_0"),
                complex_state.metal.value() + complex_state.complex.value(),
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "complex solution blue channel read from pixel (1)",
                &["PH-11-039"],
                (
                    Evidence::Analytic,
                    "Beer-Lambert T=10^(-eps c l), closed-form c, coarse 5 nm CIE integration",
                ),
                f64::from(px_complex[2]),
                expected_rgb[2],
                3.0e-2,
            ),
            Check::relative(
                "complex solution green channel read from pixel (1)",
                &["PH-11-039"],
                (
                    Evidence::Analytic,
                    "Beer-Lambert T=10^(-eps c l), closed-form c, coarse 5 nm CIE integration",
                ),
                f64::from(px_complex[1]),
                expected_rgb[1],
                3.0e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: salting out, deliquescence and efflorescence (PH-11-042, 043, 044)
// ---------------------------------------------------------------------------

fn salting_humidity_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let ks = p.si_value("chem.solutions.setschenow_ks")?;
    let salt = MolarConcentration::new(p.si_value("chem.solutions.salting_salt_concentration")?);
    let drh = p.si_value("chem.solutions.deliquescence_drh")?;
    let erh = p.si_value("chem.solutions.efflorescence_erh")?;
    let k_eff = p.si_value("chem.solutions.efflorescence_rate")?;

    let s0 = MolarConcentration::new(1000.0);
    let total = MolarConcentration::new(1200.0);
    let state = salting_out_state(total, s0, ks, salt).map_err(lab_err)?;
    let s_model = setschemow_solubility(s0, ks, salt).map_err(lab_err)?;
    let s_exp = s0.value() * (-10.0_f64.ln() * ks * salt.value()).exp();
    let mut salting_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let c_salt = 2.0 * salt.value() * i as f64 / 60.0;
        let st =
            salting_out_state(total, s0, ks, MolarConcentration::new(c_salt)).map_err(lab_err)?;
        salting_curve.push((c_salt, st.dissolved.value()));
    }

    let mut deliq_curve = Vec::with_capacity(101);
    for i in 0..=100 {
        let rh = i as f64;
        deliq_curve.push((rh, deliquescence_fraction(rh, drh).map_err(lab_err)?));
    }
    let below = deliquescence_fraction((drh - 0.1).max(0.0), drh).map_err(lab_err)?;
    let above = deliquescence_fraction((drh + 0.1).min(100.0), drh).map_err(lab_err)?;
    let aw = saturated_water_activity(drh).map_err(lab_err)?;

    let dt = Time::new(1.0);
    let steps = 600usize;
    let rh_eff = (erh * 0.5).max(0.0);
    let path = efflorescence_rk4(1.0, k_eff, rh_eff, erh, dt, steps).map_err(lab_err)?;
    let last = path[path.len() - 1];
    let exact = efflorescence_analytic(1.0, k_eff, rh_eff, erh, last.0).map_err(lab_err)?;
    let factor_above = efflorescence_rate_factor((erh + 1.0).min(100.0), erh).map_err(lab_err)?;
    let factor_below = efflorescence_rate_factor((erh - 10.0).max(0.0), erh).map_err(lab_err)?;
    let effl_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by(20)
        .map(|(t, theta)| (t.value(), *theta))
        .collect();

    // Camera image of a salt patch along an RH gradient: powder (below ERH), crystal (ERH..DRH),
    // deliquesced solution (above DRH).
    let white_xyz = xyz_of(|_| 1.0);
    let white_y = white_xyz[1];
    let width = 1024usize;
    let height = 128usize;
    let mut xyz = Vec::with_capacity(width * height);
    for _y in 0..height {
        for x in 0..width {
            let rh = 100.0 * (x as f64 + 0.5) / width as f64;
            let reflect = if rh > drh {
                0.30
            } else if rh < erh {
                0.85
            } else {
                0.55
            };
            xyz.push(white_xyz.map(|v| v * reflect));
        }
    }
    let image = LabImage::from_xyz_lit(
        "salt_humidity",
        "塩の表面反射率（無次元、0.30 溶液 / 0.55 結晶 / 0.85 粉化）; 横は RH = 0..100 %",
        width,
        height,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let mut boundaries = Vec::new();
    for x in 1..width {
        let a = luminance(image.pixels[(height / 2) * width + x - 1]);
        let b = luminance(image.pixels[(height / 2) * width + x]);
        if (a - b).abs() > 0.1 {
            boundaries.push(x as f64 / width as f64 * 100.0);
        }
    }
    let detected_drh = boundaries.last().copied().unwrap_or(-1.0);
    let detected_erh = boundaries.first().copied().unwrap_or(-1.0);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "salting_out",
                "salt concentration (mol m^-3)",
                "dissolved solute (mol m^-3)",
                salting_curve,
            ),
            Series::new(
                "deliquescence",
                "RH (%)",
                "deliquesced fraction (1)",
                deliq_curve,
            ),
            Series::new(
                "efflorescence",
                "time (s)",
                "remaining hydrate water (1)",
                effl_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Setschenow solubility vs exp form (mol m^-3)",
                &["PH-11-042"],
                (
                    Evidence::Analytic,
                    "s = s0 10^(-k_s C_s) = s0 exp(-ln 10 k_s C_s)",
                ),
                s_model.value(),
                s_exp,
                1.0e-12,
            ),
            Check::absolute(
                "salting-out solute balance drift (mol m^-3)",
                &["PH-11-042"],
                (
                    Evidence::Invariant,
                    "dissolved + precipitated = total solute",
                ),
                state.dissolved.value() + state.precipitated.value(),
                total.value(),
                1.0e-12,
            ),
            Check::absolute(
                "deliquescence just below DRH (1)",
                &["PH-11-043"],
                (Evidence::Analytic, "RH < DRH: solid stays (PH-11-043 T0)"),
                below,
                0.0,
                0.0,
            ),
            Check::absolute(
                "deliquescence just above DRH (1)",
                &["PH-11-043"],
                (Evidence::Analytic, "RH > DRH: deliquesces (PH-11-043 T0)"),
                above,
                1.0,
                0.0,
            ),
            Check::relative(
                "saturated water activity at DRH (1)",
                &["PH-11-043"],
                (Evidence::Analytic, "a_w = RH_deliquescence / 100 = DRH/100"),
                aw,
                drh / 100.0,
                1.0e-12,
            ),
            Check::absolute(
                "deliquescence boundary read from image pixels (% RH)",
                &["PH-11-043"],
                (
                    Evidence::Convergence,
                    "first brightness jump above ERH / solution step at DRH",
                ),
                detected_drh,
                drh,
                1.2,
            ),
            Check::absolute(
                "efflorescence rate factor above ERH (s^-1)",
                &["PH-11-044"],
                (Evidence::Analytic, "RH > ERH: no dehydration, factor 0"),
                factor_above,
                0.0,
                0.0,
            ),
            Check::relative(
                "efflorescence remaining water RK4 vs analytic (1)",
                &["PH-11-044"],
                (
                    Evidence::Analytic,
                    "theta(t) = theta0 exp(-k max(1-RH/ERH,0) t)",
                ),
                last.1,
                exact,
                1.0e-9,
            ),
            Check::absolute(
                "efflorescence rate factor below ERH (s^-1)",
                &["PH-11-044"],
                (Evidence::Analytic, "factor = 1 - RH/ERH > 0 below ERH"),
                factor_below,
                1.0 - (erh - 10.0).max(0.0) / erh,
                1.0e-12,
            ),
            Check::absolute(
                "efflorescence boundary read from image pixels (% RH)",
                &["PH-11-044"],
                (
                    Evidence::Convergence,
                    "powder-to-crystal brightness step at ERH",
                ),
                detected_erh,
                erh,
                1.2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 4: supercritical CO2, van 't Hoff solubility and Henry's law (PH-11-061..063)
// ---------------------------------------------------------------------------

fn phase_henry_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let t_shift = p.si_value("chem.solutions.critical_temperature_shift")?;
    let opalescence = p.si_value("chem.solutions.opalescence_scale")?;
    let dh_scale = p.si_value("chem.solutions.solubility_enthalpy_scale")?;
    let sol_scale = p.si_value("chem.solutions.solubility_saturation_scale")?;
    let henry_scale = p.si_value("chem.solutions.henry_constant_scale")?;
    let r = 8.314462618;

    // Peng–Robinson CO2 (NIST critical constants, 版未照合).
    let eos = PengRobinson {
        critical_temperature: Temperature::new(304.13 + t_shift),
        critical_pressure: Pressure::new(7.3773e6),
        acentric: 0.22394,
    };
    let vc = peng_robinson_critical_volume(&eos, r).map_err(lab_err)?;
    let pc_eos = peng_robinson_pressure(&eos, eos.critical_temperature, vc, r).map_err(lab_err)?;
    let t_test = Temperature::new(313.15);
    let p_test = Pressure::new(10.0e6);
    let v_test = peng_robinson_molar_volume(&eos, t_test, p_test, r).map_err(lab_err)?;
    let p_back = peng_robinson_pressure(&eos, t_test, v_test, r).map_err(lab_err)?;
    let class_hot = is_supercritical(
        &eos,
        Temperature::new(304.13 + t_shift + 1.0),
        Pressure::new(7.4773e6),
    )
    .map_err(lab_err)?;
    let class_cold = is_supercritical(
        &eos,
        Temperature::new(304.13 + t_shift - 1.0),
        Pressure::new(7.4773e6),
    )
    .map_err(lab_err)?;

    // Opalescence tube image over T = 280..360 K.
    let white_xyz = xyz_of(|_| 1.0);
    let white_y = white_xyz[1];
    let width = 512usize;
    let height = 128usize;
    let tc = eos.critical_temperature.value();
    let mut xyz = Vec::with_capacity(width * height);
    for _y in 0..height {
        for x in 0..width {
            let t = 280.0 + 80.0 * (x as f64 + 0.5) / width as f64;
            let drive = opalescence * (-0.5 * ((t - tc) / 3.0).powi(2)).exp();
            let b = 0.15 + 0.5 * (1.0 - (-drive).exp());
            // Slightly bluish clear fluid, white scattered light.
            xyz.push([
                white_xyz[0] * b * 0.96,
                white_xyz[1] * b * 0.98,
                white_xyz[2] * b,
            ]);
        }
    }
    let image = LabImage::from_xyz_lit(
        "critical_opalescence",
        "臨界乳光の相対輝度（無次元、0.15..1.0）; 横は温度 280..360 K",
        width,
        height,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let mut peak_col = 0usize;
    let mut peak_lum = -1.0_f64;
    for x in 0..width {
        let lum = luminance(image.pixels[(height / 2) * width + x]);
        if lum > peak_lum {
            peak_lum = lum;
            peak_col = x;
        }
    }
    let peak_temperature = 280.0 + 80.0 * (peak_col as f64 + 0.5) / width as f64;

    // van 't Hoff for KNO3 (x0 at 293.15 K from 31.6 g / 100 g water).
    let m_kno3 = 0.101103_f64; // kg mol^-1
    let m_water = 0.01801528_f64;
    let n_water_amount = AmountOfSubstance::new(100.0e-3 / m_water);
    let x0_base = (31.6e-3 / m_kno3) / (31.6e-3 / m_kno3 + 100.0e-3 / m_water);
    let x0 = x0_base * sol_scale;
    let t0 = Temperature::new(293.15);
    let delta_h = MolarEnergy::new(26.0e3 * dh_scale);
    let mut sol_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = 283.15 + 30.0 * i as f64 / 60.0;
        let x = vant_hoff_fraction(x0, delta_h, r, t0, Temperature::new(t)).map_err(lab_err)?;
        let n_s = moles_from_mole_fraction(x, n_water_amount).map_err(lab_err)?;
        let grams_per_100g = n_s.value() * m_kno3 / 100.0e-3 * 100.0;
        sol_curve.push((t, grams_per_100g));
    }
    let t30 = Temperature::new(303.15);
    let x30 = vant_hoff_fraction(x0, delta_h, r, t0, t30).map_err(lab_err)?;
    let grams30 = moles_from_mole_fraction(x30, n_water_amount)
        .map_err(lab_err)?
        .value()
        * m_kno3
        / 100.0e-3
        * 100.0;
    let rk = vant_hoff_rk4(x0, delta_h, r, t0, Temperature::new(313.15), 200).map_err(lab_err)?;
    let x_rk = rk[rk.len() - 1].1;
    let x_analytic =
        vant_hoff_fraction(x0, delta_h, r, t0, Temperature::new(313.15)).map_err(lab_err)?;
    let x_zero_h = vant_hoff_fraction(x0, MolarEnergy::new(0.0), r, t0, Temperature::new(373.15))
        .map_err(lab_err)?;
    let x_hot =
        vant_hoff_fraction(x0, delta_h, r, t0, Temperature::new(313.15)).map_err(lab_err)?;
    let x_cold = vant_hoff_fraction(x0, delta_h, r, t0, t0).map_err(lab_err)?;
    let n_hot = moles_from_mole_fraction(x_hot, n_water_amount).map_err(lab_err)?;
    let n_cold = moles_from_mole_fraction(x_cold, n_water_amount).map_err(lab_err)?;
    let precip_n = n_hot.value() - n_cold.value();

    // Henry's law for CO2 (25 °C, k_H = 0.034 mol kg^-1 bar^-1).
    let k_h = 0.034 / 1.0e5 * henry_scale; // mol kg^-1 Pa^-1
    let molality_card = henry_molality(k_h, Pressure::new(2.0e5)).map_err(lab_err)?;
    let grams_per_kg = molality_card.value() * 0.04401 * 1000.0;
    let mut henry_curve = Vec::with_capacity(51);
    for i in 0..=50 {
        let pressure = Pressure::new(5.0e5 * i as f64 / 50.0);
        let m = henry_molality(k_h, pressure).map_err(lab_err)?;
        henry_curve.push((pressure.value(), m.value() * 0.04401 * 1000.0));
    }
    let p1 = henry_molality(k_h, Pressure::new(1.0e5)).map_err(lab_err)?;
    let p2 = henry_molality(k_h, Pressure::new(2.0e5)).map_err(lab_err)?;
    let total_gas = AmountOfSubstance::new(0.5);
    let liquid_mass = Mass::new(1.0);
    let headspace = Volume::new(1.0e-3);
    let p_eq = henry_closed_pressure(
        total_gas,
        liquid_mass,
        headspace,
        k_h,
        Temperature::new(298.15),
        r,
    )
    .map_err(lab_err)?;
    let n_check =
        liquid_mass.value() * k_h * p_eq.value() + p_eq.value() * headspace.value() / (r * 298.15);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "kno3_solubility",
                "temperature (K)",
                "solubility (g / 100 g water)",
                sol_curve,
            ),
            Series::new(
                "henry_co2",
                "partial pressure (Pa)",
                "dissolved CO2 (g kg^-1)",
                henry_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Peng-Robinson pressure at PR critical volume (Pa)",
                &["PH-11-061"],
                (
                    Evidence::Analytic,
                    "PR at (T_c, V_c = 0.30740 R T_c/P_c) reproduces P_c to 1e-4",
                ),
                pc_eos.value(),
                eos.critical_pressure.value(),
                1.0e-4,
            ),
            Check::relative(
                "Peng-Robinson inversion P(T, V(T,P)) (Pa)",
                &["PH-11-061"],
                (
                    Evidence::Analytic,
                    "molar volume root substituted back into the PR EOS",
                ),
                p_back.value(),
                p_test.value(),
                1.0e-9,
            ),
            Check::absolute(
                "supercritical classification above T_c, P_c (1)",
                &["PH-11-061"],
                (
                    Evidence::Analytic,
                    "T > T_c and P > P_c gives supercritical (PH-11-061 T0)",
                ),
                if class_hot { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
            Check::absolute(
                "supercritical classification below T_c (1)",
                &["PH-11-061"],
                (
                    Evidence::Analytic,
                    "T < T_c is not supercritical (PH-11-061 T0)",
                ),
                if class_cold { 1.0 } else { 0.0 },
                0.0,
                0.0,
            ),
            Check::absolute(
                "opalescence peak temperature read from image pixels (K)",
                &["PH-11-061"],
                (
                    Evidence::Convergence,
                    "peak of exp(-((T-T_c)/3 K)^2) over 280..360 K",
                ),
                peak_temperature,
                tc,
                0.7,
            ),
            Check::relative(
                "KNO3 solubility at 30 °C vs CRC measured (g / 100 g water)",
                &["PH-11-062"],
                (
                    Evidence::Measured,
                    "CRC Handbook KNO3 30 °C solubility 45.8 g / 100 g water (版未照合)",
                ),
                grams30,
                45.8,
                5.0e-2,
            ),
            Check::relative(
                "van 't Hoff RK4 vs analytic mole fraction (1)",
                &["PH-11-062"],
                (
                    Evidence::Analytic,
                    "d ln x/dT = Delta H/(R T^2) integrated from 293.15 to 313.15 K",
                ),
                x_rk,
                x_analytic,
                1.0e-8,
            ),
            Check::relative(
                "Delta H = 0 limit solubility (1)",
                &["PH-11-062"],
                (Evidence::Analytic, "x(T) = x0 when Delta H = 0"),
                x_zero_h,
                x0,
                1.0e-12,
            ),
            Check::relative(
                "cooling mass balance (mol)",
                &["PH-11-062"],
                (
                    Evidence::Invariant,
                    "dissolved at cold + precipitate = dissolved at hot",
                ),
                n_cold.value() + precip_n,
                n_hot.value(),
                1.0e-12,
            ),
            Check::relative(
                "Henry CO2 solubility at 2 bar (g kg^-1)",
                &["PH-11-063"],
                (
                    Evidence::Analytic,
                    "k_H = 0.034 mol kg^-1 bar^-1, p = 2 bar, M = 44.01 g mol^-1",
                ),
                grams_per_kg,
                0.034 * 2.0 * 44.01,
                1.0e-12,
            ),
            Check::relative(
                "Henry law linearity c(2p)/c(p) (1)",
                &["PH-11-063"],
                (Evidence::Analytic, "c = k_H p is linear in pressure"),
                p2.value() / p1.value(),
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "closed liquid + headspace mass balance (mol)",
                &["PH-11-063"],
                (Evidence::Invariant, "n_total = m_w k_H p + p V_g/(R T)"),
                n_check,
                total_gas.value(),
                1.0e-10,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.solutions.dissolution",
            title: "溶解・析出核生成・Wulff 晶癖",
            terms: &["PH-11-016", "PH-11-018", "PH-11-020"],
            params: &[
                "chem.solutions.solubility_scale",
                "chem.solutions.dissolution_rate_scale",
                "chem.solutions.surface_energy_scale",
                "chem.solutions.habit_anisotropy_scale",
            ],
            run: dissolution_lab,
        },
        Lab {
            id: "chem.solutions.precipitate_complex",
            title: "AgCl 沈殿の白濁と錯体の青色",
            terms: &["PH-11-019", "PH-11-039"],
            params: &[
                "chem.solutions.ksp_scale",
                "chem.solutions.complex_formation_scale",
                "chem.solutions.complex_extinction_scale",
            ],
            run: precipitate_complex_lab,
        },
        Lab {
            id: "chem.solutions.salting_humidity",
            title: "塩析・潮解・風解",
            terms: &["PH-11-042", "PH-11-043", "PH-11-044"],
            params: &[
                "chem.solutions.setschenow_ks",
                "chem.solutions.salting_salt_concentration",
                "chem.solutions.deliquescence_drh",
                "chem.solutions.efflorescence_erh",
                "chem.solutions.efflorescence_rate",
            ],
            run: salting_humidity_lab,
        },
        Lab {
            id: "chem.solutions.phase_henry",
            title: "超臨界 CO2・溶解度の温度依存・ヘンリー則",
            terms: &["PH-11-061", "PH-11-062", "PH-11-063"],
            params: &[
                "chem.solutions.critical_temperature_shift",
                "chem.solutions.opalescence_scale",
                "chem.solutions.solubility_enthalpy_scale",
                "chem.solutions.solubility_saturation_scale",
                "chem.solutions.henry_constant_scale",
            ],
            run: phase_henry_lab,
        },
    ]
}
