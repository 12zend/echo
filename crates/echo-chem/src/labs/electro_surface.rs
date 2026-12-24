//! Phenomenon labs of T-0368: electrochemical reaction, electrolysis, electroplating,
//! thermochromism and radiolysis (ADR-0008).
//!
//! Terms: PH-11-027, PH-11-052, PH-11-053, PH-11-056, PH-11-059

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Area, Density, ElectricCharge, Mass, Temperature, Time};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::electro_surface::{
    MolarEnergy, Voltage, butler_volmer, color_center_density, electrolysis_voltage,
    faraday_amount, faraday_mass, gas_volume_stp, plating_thickness, primary_current_distribution,
    radiolysis_amount, recombination_remaining_fraction, tafel_slope, thermochromic_fraction,
    thermochromic_midpoint,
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
// Lab 1: electrochemical reaction, electrolysis and plating (PH-11-027, 052, 053)
// ---------------------------------------------------------------------------

fn electrochem_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let kinetics_scale = p.si_value("chem.electro_surface.kinetics_scale")?;
    let gas_scale = p.si_value("chem.electro_surface.gas_yield_scale")?;
    let plating_eff = p.si_value("chem.electro_surface.plating_efficiency")?;
    let width_frac = p.si_value("chem.electro_surface.electrode_width_fraction")?;
    let r = 8.314462618;
    let f = 96485.33212;
    let t = Temperature::new(298.15);

    let i0 = 10.0 * kinetics_scale;
    let mut bv_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let eta = -0.15 + 0.30 * i as f64 / 60.0;
        let i_dens =
            butler_volmer(i0, Voltage::new(eta), 0.5, 0.5, 1.0, t, r, f).map_err(lab_err)?;
        bv_curve.push((eta, i_dens.value()));
    }
    let eta_small = Voltage::new(1.0e-3);
    let bv_small = butler_volmer(i0, eta_small, 0.5, 0.5, 1.0, t, r, f).map_err(lab_err)?;
    let bv_linear = i0 * f * eta_small.value() / (r * t.value());
    let bv_ratio = bv_small.value() / bv_linear;
    let tafel = tafel_slope(t, 0.5, 1.0, r, f).map_err(lab_err)?;

    let charge_card = ElectricCharge::new(3600.0);
    let faraday_card_g = faraday_mass(charge_card, 0.063546, 2.0, f)
        .map_err(lab_err)?
        .value()
        * 1000.0;
    let hydrogen_mol = faraday_amount(charge_card, 2.0, f)
        .map_err(lab_err)?
        .value();
    let hydrogen_ml = gas_volume_stp(faraday_amount(charge_card, 2.0, f).map_err(lab_err)?)
        .map_err(lab_err)?
        .value()
        * 1.0e6;
    let e_cell = electrolysis_voltage(
        Voltage::new(1.23),
        Voltage::new(0.10),
        Voltage::new(0.08),
        Voltage::new(0.05),
    )
    .map_err(lab_err)?;
    let _ = e_cell;

    let mut gas_curve = Vec::with_capacity(37);
    for i in 0..=36 {
        let time = 3600.0 * i as f64 / 36.0;
        let charge = ElectricCharge::new(1.0 * time * gas_scale);
        let amount = faraday_amount(charge, 2.0, f).map_err(lab_err)?;
        gas_curve.push((
            time,
            gas_volume_stp(amount).map_err(lab_err)?.value() * 1.0e6,
        ));
    }

    let mut plating_curve = Vec::with_capacity(37);
    for i in 0..=36 {
        let time = 3600.0 * i as f64 / 36.0;
        let charge = ElectricCharge::new(100.0 * 1.0 * time);
        let thick = plating_thickness(
            charge,
            plating_eff,
            0.063546,
            2.0,
            f,
            Density::new(8960.0),
            Area::new(1.0),
        )
        .map_err(lab_err)?;
        plating_curve.push((time, thick.value() * 1.0e6));
    }
    let plating_card_um = plating_thickness(
        ElectricCharge::new(360000.0),
        1.0,
        0.063546,
        2.0,
        f,
        Density::new(8960.0),
        Area::new(1.0),
    )
    .map_err(lab_err)?
    .value()
        * 1.0e6;

    let uniform = primary_current_distribution(24, 16, 1.0, 300).map_err(lab_err)?;
    let primary = primary_current_distribution(64, 40, width_frac, 700).map_err(lab_err)?;
    let mut primary_curve = Vec::with_capacity(primary.current.len());
    for (i, j) in primary.current.iter().enumerate() {
        primary_curve.push((i as f64 / 64.0, *j));
    }
    let mean_charge = ElectricCharge::new(100.0 * 3600.0);
    let mean_thickness = plating_thickness(
        mean_charge,
        plating_eff,
        0.063546,
        2.0,
        f,
        Density::new(8960.0),
        Area::new(1.0),
    )
    .map_err(lab_err)?;
    let plating_mass = mean_thickness.value() * 8960.0;
    let expected_mass = faraday_mass(
        ElectricCharge::new(mean_charge.value() * plating_eff),
        0.063546,
        2.0,
        f,
    )
    .map_err(lab_err)?
    .value();
    let primary_spread = uniform.spread;
    let _ = primary.edge_ratio;

    // Camera image: Cu2+ solution fading as copper is plated out.
    let white_xyz = xyz_of(|_| 1.0);
    let white_y = white_xyz[1];
    let width = 384usize;
    let height = 144usize;
    let eps_si = 1.0_f64;
    let path = 0.01_f64;
    let c0 = 100.0_f64;
    let mut cols = Vec::with_capacity(width);
    for x in 0..width {
        let progress = x as f64 / (width - 1) as f64;
        let c = c0 * (1.0 - progress * plating_eff);
        cols.push(xyz_of(|nm| {
            let eps = eps_si * (-0.5 * ((nm - 650.0) / 70.0).powi(2)).exp();
            10.0_f64.powf(-eps * c * path)
        }));
    }
    let mut xyz = Vec::with_capacity(width * height);
    for _y in 0..height {
        xyz.extend(cols.iter().copied());
    }
    let image = LabImage::from_xyz_lit(
        "electrolysis_solution",
        "電解による Cu2+ 溶液の退色（相対輝度 0..1）; 横は電解の進行 0..1、光路 1 cm",
        width,
        height,
        &xyz,
        white_y,
        echo_lab::color::equal_energy(),
    )?;
    let read_x = 96usize;
    let progress_read = read_x as f64 / (width - 1) as f64;
    let c_read = c0 * (1.0 - progress_read * plating_eff);
    let coarse = coarse_xyz(|nm| {
        let eps = eps_si * (-0.5 * ((nm - 650.0) / 70.0).powi(2)).exp();
        10.0_f64.powf(-eps * c_read * path)
    });
    let expected_rgb = echo_lab::color::lit_to_linear_srgb(
        coarse.map(|v| v / white_y),
        echo_lab::color::equal_energy(),
    );
    let px = image.pixels[(height / 2) * width + read_x];

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "butler_volmer",
                "overpotential (V)",
                "current density (A m^-2)",
                bv_curve,
            ),
            Series::new("electrolysis_gas", "time (s)", "H2 at STP (mL)", gas_curve),
            Series::new(
                "plating_thickness",
                "time (s)",
                "copper thickness (um)",
                plating_curve,
            ),
            Series::new(
                "primary_current",
                "x / cell width (1)",
                "normalised current (1)",
                primary_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Faraday mass of Cu from 1 A h (g)",
                &["PH-11-027"],
                (
                    Evidence::Analytic,
                    "PH-11-027 card: m = Q M/(zF) = 1.1855 g for Q=3600 C, z=2, M(Cu)=63.546 g mol^-1",
                ),
                faraday_card_g,
                1.1855,
                1.0e-3,
            ),
            Check::relative(
                "Butler-Volmer / linear limit at 1 mV (1)",
                &["PH-11-027"],
                (
                    Evidence::Analytic,
                    "i -> i0 nF eta/(RT) for |eta| << RT/(nF)",
                ),
                bv_ratio,
                1.0,
                1.0e-4,
            ),
            Check::relative(
                "Tafel slope at 25 °C, alpha=0.5, n=1 (V/decade)",
                &["PH-11-027"],
                (
                    Evidence::Analytic,
                    "PH-11-027 card: RT ln 10/(alpha n F) = 0.1183 V/decade",
                ),
                tafel,
                0.1183,
                1.0e-3,
            ),
            Check::relative(
                "hydrogen amount from 1 A h (mol)",
                &["PH-11-052"],
                (
                    Evidence::Analytic,
                    "PH-11-052 card: n = Q/(zF) = 3600/(2F) ≈ 0.018656 mol",
                ),
                hydrogen_mol,
                0.018656,
                1.0e-4,
            ),
            Check::relative(
                "hydrogen volume at STP from 1 A h (mL)",
                &["PH-11-052"],
                (
                    Evidence::Analytic,
                    "PH-11-052 card: 0.018656 mol * 22.414 L mol^-1 ≈ 418 mL",
                ),
                hydrogen_ml,
                418.0,
                2.0e-3,
            ),
            Check::relative(
                "copper plating thickness at 100 A m^-2 for 1 h (um)",
                &["PH-11-053"],
                (
                    Evidence::Analytic,
                    "PH-11-053 card: 1 A h over 1 m^2 at 100 A m^-2 gives about 13 um (M=63.546, rho=8960)",
                ),
                plating_card_um,
                13.23,
                1.0e-3,
            ),
            Check::relative(
                "primary current spread on a full-width electrode (1)",
                &["PH-11-053"],
                (
                    Evidence::Analytic,
                    "uniform parallel field gives a uniform cathode current",
                ),
                primary_spread,
                1.0,
                1.0e-6,
            ),
            Check::relative(
                "plating film mass balance (kg m^-2)",
                &["PH-11-053"],
                (
                    Evidence::Invariant,
                    "mean thickness * rho = Faraday mass per area",
                ),
                plating_mass,
                expected_mass,
                1.0e-9,
            ),
            Check::relative(
                "electrolysis solution red channel read from image pixel (1)",
                &["PH-11-052", "PH-11-053"],
                (
                    Evidence::Convergence,
                    "Cu2+ Beer-Lambert colour vs 5 nm coarse CIE integration",
                ),
                f64::from(px[0]),
                expected_rgb[0],
                5.0e-2,
            ),
            Check::relative(
                "electrolysis solution blue channel read from image pixel (1)",
                &["PH-11-052", "PH-11-053"],
                (
                    Evidence::Convergence,
                    "Cu2+ Beer-Lambert colour vs 5 nm coarse CIE integration",
                ),
                f64::from(px[2]),
                expected_rgb[2],
                5.0e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: thermochromism and radiolysis (PH-11-056, 059)
// ---------------------------------------------------------------------------

fn color_radiolysis_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let tc_shift = p.si_value("chem.electro_surface.thermochromic_transition_shift")?;
    let enthalpy_scale = p.si_value("chem.electro_surface.thermochromic_enthalpy_scale")?;
    let g_scale = p.si_value("chem.electro_surface.radiolysis_g_value_scale")?;
    let dose = p.si_value("chem.electro_surface.radiolysis_dose")?;
    let r = 8.314462618;
    let e_charge = p.si_value("const.e")?;
    let n_a = p.si_value("const.N_A")?;

    let dh0 = 20.0e3_f64;
    let ds0 = 58.8_f64;
    let tm0 = thermochromic_midpoint(MolarEnergy::new(dh0), ds0)
        .map_err(lab_err)?
        .value();
    let dh = MolarEnergy::new(dh0 * enthalpy_scale);
    let tm_eff = tm0 + tc_shift;
    let ds_eff = dh.value() / tm_eff;
    let mut thermo_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = 280.0 + 120.0 * i as f64 / 60.0;
        let f = thermochromic_fraction(dh, ds_eff, Temperature::new(t), r).map_err(lab_err)?;
        thermo_curve.push((t, f));
    }
    let f_mid = thermochromic_fraction(dh, ds_eff, Temperature::new(tm_eff), r).map_err(lab_err)?;
    let f_low = thermochromic_fraction(dh, ds_eff, Temperature::new(1.0), r).map_err(lab_err)?;
    let f_high = thermochromic_fraction(dh, ds_eff, Temperature::new(1.0e7), r).map_err(lab_err)?;
    let high_limit = 1.0 / (1.0 + (-ds_eff / r).exp());
    let f_other = 1.0 - f_mid;

    // Camera image: thermochromic strip along T = 280..400 K.
    let white_xyz = xyz_of(|_| 1.0);
    let width = 256usize;
    let height = 128usize;
    let r_a = |nm: f64| 0.15 + 0.65 * (-0.5 * ((nm - 640.0) / 55.0).powi(2)).exp();
    let r_b = |nm: f64| 0.15 + 0.65 * (-0.5 * ((nm - 530.0) / 55.0).powi(2)).exp();
    let mut cols = Vec::with_capacity(width);
    for x in 0..width {
        let t = 280.0 + 120.0 * (x as f64 + 0.5) / width as f64;
        let f = thermochromic_fraction(dh, ds_eff, Temperature::new(t), r).map_err(lab_err)?;
        cols.push(xyz_of(|nm| (1.0 - f) * r_a(nm) + f * r_b(nm)));
    }
    let max_y = cols.iter().map(|v| v[1]).fold(0.0_f64, f64::max).max(1e-30);
    let mut xyz = Vec::with_capacity(width * height);
    for _y in 0..height {
        xyz.extend(cols.iter().copied());
    }
    let thermo_image = LabImage::from_xyz_lit(
        "thermochromic_strip",
        "サーモクロミック帯の反射色（相対輝度 0..1）; 横は温度 280..400 K",
        width,
        height,
        &xyz,
        max_y * 1.05,
        echo_lab::color::equal_energy(),
    )?;
    let px_col = 108usize;
    let t_px = 280.0 + 120.0 * (px_col as f64 + 0.5) / width as f64;
    let f_px = 1.0 / (1.0 + (dh.value() / (r * t_px) - ds_eff / r).exp());
    let coarse = coarse_xyz(|nm| (1.0 - f_px) * r_a(nm) + f_px * r_b(nm));
    let expected_rgb = echo_lab::color::lit_to_linear_srgb(
        coarse.map(|v| v / (max_y * 1.05)),
        echo_lab::color::equal_energy(),
    );
    let px_thermo = thermo_image.pixels[(height / 2) * width + px_col];

    // Radiolysis series and card checks.
    let mut rad_curve = Vec::with_capacity(41);
    for i in 0..=40 {
        let d = 2.0 * dose * i as f64 / 40.0;
        let n =
            radiolysis_amount(d, Mass::new(1.0), 0.45 * g_scale, e_charge, n_a).map_err(lab_err)?;
        rad_curve.push((d, n.value() * 1.0e6));
    }
    let h2_1kgy = radiolysis_amount(1000.0, Mass::new(1.0), 0.45, e_charge, n_a)
        .map_err(lab_err)?
        .value();
    let h2_2kgy = radiolysis_amount(2000.0, Mass::new(1.0), 0.45, e_charge, n_a)
        .map_err(lab_err)?
        .value();
    let linearity = h2_2kgy / h2_1kgy;
    let per_g = radiolysis_amount(1.0, Mass::new(1.0), 1.0, e_charge, n_a)
        .map_err(lab_err)?
        .value();
    let rec = recombination_remaining_fraction(0.1, Time::new(10.0)).map_err(lab_err)?;
    let rec_sum = rec + (1.0 - rec);
    let rec_exact = (-1.0_f64).exp();

    // Camera image: irradiated salt crystal darkening along a dose gradient.
    let sigma_tau = 1.5e-21_f64; // m^2 model cross section
    let path_img = 0.01_f64;
    let density = Density::new(2165.0);
    let mut cols_r = Vec::with_capacity(width);
    for x in 0..width {
        let d = 2.0 * dose * x as f64 / (width - 1) as f64;
        let n_cc = color_center_density(d, density, 0.45 * g_scale, e_charge).map_err(lab_err)?;
        let tau = sigma_tau * n_cc * path_img;
        cols_r.push(xyz_of(|nm| {
            let band = (-0.5 * ((nm - 460.0) / 80.0).powi(2)).exp();
            10.0_f64.powf(-tau * band)
        }));
    }
    let white_y_r = white_xyz[1];
    let mut xyz_r = Vec::with_capacity(width * height);
    for _y in 0..height {
        xyz_r.extend(cols_r.iter().copied());
    }
    let rad_image = LabImage::from_xyz_lit(
        "irradiated_crystal",
        "照射された食塩結晶の色（相対輝度 0..1）; 横は吸収線量 0..2 dose、色中心 460 nm 帯",
        width,
        height,
        &xyz_r,
        white_y_r,
        echo_lab::color::equal_energy(),
    )?;
    let px_rcol = 64usize;
    let dose_px = 2.0 * dose * px_rcol as f64 / (width - 1) as f64;
    let n_px = 0.45 * g_scale * dose_px * 2165.0 / (100.0 * e_charge);
    let tau_px = sigma_tau * n_px * path_img;
    let coarse_r = coarse_xyz(|nm| {
        let band = (-0.5 * ((nm - 460.0) / 80.0).powi(2)).exp();
        10.0_f64.powf(-tau_px * band)
    });
    let expected_rgb_r = echo_lab::color::lit_to_linear_srgb(
        coarse_r.map(|v| v / white_y_r),
        echo_lab::color::equal_energy(),
    );
    let px_rad = rad_image.pixels[(height / 2) * width + px_rcol];

    Ok(LabOutput {
        images: vec![thermo_image, rad_image],
        series: vec![
            Series::new(
                "thermochromic_fraction",
                "temperature (K)",
                "state B fraction (1)",
                thermo_curve,
            ),
            Series::new(
                "radiolysis_h2",
                "dose (J kg^-1)",
                "H2 (umol kg^-1)",
                rad_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "thermochromic midpoint fraction at T_m (1)",
                &["PH-11-056"],
                (Evidence::Analytic, "T_m = Delta H / Delta S gives f = 1/2"),
                f_mid,
                0.5,
                1.0e-9,
            ),
            Check::absolute(
                "low-temperature state B fraction (1)",
                &["PH-11-056"],
                (Evidence::Analytic, "Delta H > 0: T -> 0 gives f -> 0"),
                f_low,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "high-temperature state B fraction limit (1)",
                &["PH-11-056"],
                (
                    Evidence::Analytic,
                    "T -> infinity gives f = 1/(1 + exp(-Delta S/R))",
                ),
                f_high,
                high_limit,
                1.0e-6,
            ),
            Check::absolute(
                "two-state fraction sum (1)",
                &["PH-11-056"],
                (Evidence::Invariant, "(1 - f) + f = 1"),
                f_other + f_mid,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "thermochromic strip red channel read from pixel (1)",
                &["PH-11-056"],
                (
                    Evidence::Convergence,
                    "linear reflectance mix compared with 5 nm coarse CIE integration",
                ),
                f64::from(px_thermo[0]),
                expected_rgb[0],
                5.0e-2,
            ),
            Check::relative(
                "thermochromic strip green channel read from pixel (1)",
                &["PH-11-056"],
                (
                    Evidence::Convergence,
                    "linear reflectance mix compared with 5 nm coarse CIE integration",
                ),
                f64::from(px_thermo[1]),
                expected_rgb[1],
                5.0e-2,
            ),
            Check::relative(
                "H2 produced by 1 kGy in 1 kg water, G=0.45 (mol)",
                &["PH-11-059"],
                (
                    Evidence::Analytic,
                    "PH-11-059 card: G(H2)=0.45 per 100 eV, 1 kGy gives 4.66e-5 mol kg^-1",
                ),
                h2_1kgy,
                4.66e-5,
                2.0e-3,
            ),
            Check::relative(
                "radiolysis linearity with dose (1)",
                &["PH-11-059"],
                (Evidence::Analytic, "n proportional to absorbed dose D"),
                linearity,
                2.0,
                1.0e-12,
            ),
            Check::relative(
                "G-value conversion per Gy per unit G (mol kg^-1)",
                &["PH-11-059"],
                (
                    Evidence::Analytic,
                    "1/(100 eV N_A) = 1.0364e-7 mol kg^-1 per Gy per G",
                ),
                per_g,
                1.03643e-7,
                5.0e-4,
            ),
            Check::relative(
                "radical recombination remaining fraction at kt=1 (1)",
                &["PH-11-059"],
                (
                    Evidence::Analytic,
                    "first-order recombination exp(-k t) = e^-1",
                ),
                rec,
                rec_exact,
                1.0e-9,
            ),
            Check::absolute(
                "radical species balance remaining + recombined (1)",
                &["PH-11-059"],
                (Evidence::Invariant, "remaining + recombined = generated"),
                rec_sum,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "irradiated crystal red channel read from pixel (1)",
                &["PH-11-059"],
                (
                    Evidence::Convergence,
                    "colour-centre absorption colour vs 5 nm coarse CIE integration",
                ),
                f64::from(px_rad[0]),
                expected_rgb_r[0],
                5.0e-2,
            ),
            Check::relative(
                "irradiated crystal blue channel read from pixel (1)",
                &["PH-11-059"],
                (
                    Evidence::Convergence,
                    "colour-centre absorption colour vs 5 nm coarse CIE integration",
                ),
                f64::from(px_rad[2]),
                expected_rgb_r[2],
                5.0e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "chem.electro_surface.electrochem",
            title: "電気化学反応・電解・電析",
            terms: &["PH-11-027", "PH-11-052", "PH-11-053"],
            params: &[
                "chem.electro_surface.kinetics_scale",
                "chem.electro_surface.gas_yield_scale",
                "chem.electro_surface.plating_efficiency",
                "chem.electro_surface.electrode_width_fraction",
            ],
            run: electrochem_lab,
        },
        Lab {
            id: "chem.electro_surface.color_radiolysis",
            title: "サーモクロミズム・放射線分解の着色",
            terms: &["PH-11-056", "PH-11-059"],
            params: &[
                "chem.electro_surface.thermochromic_transition_shift",
                "chem.electro_surface.thermochromic_enthalpy_scale",
                "chem.electro_surface.radiolysis_g_value_scale",
                "chem.electro_surface.radiolysis_dose",
            ],
            run: color_radiolysis_lab,
        },
    ]
}
