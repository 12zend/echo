//! Phenomenon labs of T-0403: crystal diffraction, phonons, defects and diffusion
//! (ADR-0008).
//!
//! Terms: PH-22-001, PH-22-002, PH-22-006, PH-22-007, PH-22-015, PH-22-016,
//! PH-22-018

use core::f64::consts::{PI, TAU};

use echo_core::spectral::cie1931_2deg;
use echo_core::units::{Energy, Length, Temperature, Time};
use echo_lab::color::{planck, xyz_of, xyz_to_linear_srgb};
use echo_lab::{Check, Evidence, ImageKind, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::crystals::amorphous::{
    debye_scattering, dense_random_cluster, orientational_scattering, pair_correlation,
};
use crate::crystals::defect::{
    edge_dislocation_stress, f_center_optical_depth, grain_boundary_fraction,
    grain_boundary_fraction_exact, vacancy_fraction,
};
use crate::crystals::diffusion::{diffusion_coefficient, erfc_profile, implicit_diffusion_1d};
use crate::crystals::phonon::{callaway_conductivity, chain_dispersion, debye_heat_capacity};
use crate::crystals::quasicrystal::{
    GOLDEN_RATIO, cut_and_project, diffraction_intensity, penrose_rhombus_area_ratio,
};
use crate::crystals::structure::{diamond_density, diamond_intensity_sq, diamond_nearest_neighbor};

// ---------------------------------------------------------------------------
// Lab 1: crystal, amorphous and quasicrystal structures (PH-22-001, 015, 016)
// ---------------------------------------------------------------------------

fn crystal_diffraction_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let a = Length::new(p.si_value("solid.crystal.lattice_constant")?);
    let bond = p.si_value("solid.amorphous.bond_length")?;
    let edge = p.si_value("solid.quasicrystal.edge_length")?;
    let n_a = p.si_value("const.N_A")?;

    // --- crystal structure (PH-22-001) ---
    let density_g_cm3 = diamond_density(a, 0.028_085_5, n_a).map_err(lab_err)? / 1000.0;
    let nn_nm = diamond_nearest_neighbor(a).map_err(lab_err)?.value() * 1.0e9;
    let i_200 = diamond_intensity_sq(2, 0, 0);
    let i_111 = diamond_intensity_sq(1, 1, 1);

    // Diagnostic diffraction map in the hk0 plane, h,k = -2..2 (32 px per cell).
    let cell = 32usize;
    let width = 5 * cell;
    let mut pixels = Vec::with_capacity(width * width);
    for py in 0..width {
        let k = 2 - (py / cell) as i32;
        for px in 0..width {
            let h = (px / cell) as i32 - 2;
            let v = (diamond_intensity_sq(h, k, 1) / 64.0).clamp(0.0, 1.0);
            pixels.push([v as f32, v as f32, v as f32]);
        }
    }
    let crystal_image = LabImage {
        name: "diamond_hk0".into(),
        caption: "ダイヤモンド構造の構造因子 |F|²/(64 f²)（無次元、0..1）、(h,k,1) 面、h,k = -2..2"
            .into(),
        kind: ImageKind::Diagnostic,
        width,
        height: width,
        pixels,
    };
    let at = |h: i32, k: i32| -> f64 {
        let x = (h + 2) as usize * cell + cell / 2;
        let y = (2 - k) as usize * cell + cell / 2;
        f64::from(crystal_image.pixels[y * width + x][0])
    };
    let p_200 = at(2, 0);
    let p_111 = at(1, 1);

    let mut reflections: Vec<(f64, f64)> = Vec::new();
    for h in -2..=2 {
        for k in -2..=2 {
            for l in -2..=2 {
                if h == 0 && k == 0 && l == 0 {
                    continue;
                }
                let i2 = diamond_intensity_sq(h, k, l);
                if i2 > 1.0e-9 {
                    let q = TAU * (f64::from(h * h + k * k + l * l)).sqrt() / a.value();
                    reflections.push((q * 1.0e-9, i2 / 64.0));
                }
            }
        }
    }
    reflections.sort_by(|x, y| x.0.total_cmp(&y.0));

    // --- amorphous Si (PH-22-015) ---
    let box_length = 5.5 * bond;
    let cluster = dense_random_cluster(60, box_length, bond, 20_240_403).map_err(lab_err)?;
    let n_atoms = cluster.len() as f64;
    let mut s_q = Vec::with_capacity(121);
    for i in 0..=120 {
        let q = 1.0e9 + i as f64 * (3.9e10 / 120.0);
        let intensity = debye_scattering(q, &cluster, 1.0).map_err(lab_err)?;
        s_q.push((q * 1.0e-9, intensity / (n_atoms * n_atoms)));
    }
    let q_limit = 1.0e5;
    let i_small_q = debye_scattering(q_limit, &cluster, 1.0).map_err(lab_err)?;
    let q_probe = 1.5e10;
    let i_debye = debye_scattering(q_probe, &cluster, 1.0).map_err(lab_err)? / (n_atoms * n_atoms);
    let i_oriented = orientational_scattering(q_probe, &cluster, 1.0, 6000, 20_240_404)
        .map_err(lab_err)?
        / (n_atoms * n_atoms);
    let g_r = pair_correlation(&cluster, box_length, 4.0 * bond, 60).map_err(lab_err)?;

    // --- quasicrystal (PH-22-016) ---
    let raw_points = cut_and_project(0.8, 5, 6.0).map_err(lab_err)?;
    let points: Vec<[f64; 2]> = raw_points
        .iter()
        .map(|q| [q[0] * edge, q[1] * edge])
        .collect();
    let width_q = 160usize;
    let height_q = 128usize;
    let q_min = 1.0e9;
    let q_max = 2.5e10;
    let mut field = Vec::with_capacity(width_q * height_q);
    for row in 0..height_q {
        let q = q_min + (row as f64 + 0.5) / height_q as f64 * (q_max - q_min);
        for col in 0..width_q {
            let angle = (col as f64 + 0.5) / width_q as f64 * TAU;
            field.push(diffraction_intensity(
                [q * angle.cos(), q * angle.sin()],
                &points,
            ));
        }
    }
    let max_field = field.iter().copied().fold(0.0, f64::max);
    let qc_image = LabImage::false_color(
        "quasicrystal_diffraction",
        format!(
            "準結晶の回折強度 |S(q)|²（無次元、0..{max_field:.3e}）; 横軸は方位角 0..2π、縦軸は q {:.1}..{:.1} nm⁻¹",
            q_min * 1.0e-9,
            q_max * 1.0e-9
        ),
        width_q,
        height_q,
        &field,
        (0.0, max_field.max(1.0e-12)),
    )
    .map_err(lab_err)?;
    // Pixel readback: rotation by 36 degrees is 16 columns of 160 (10-fold symmetry).
    let mut symmetry_error = 0.0_f64;
    for row in 0..height_q {
        for col in 0..width_q {
            let a = qc_image.pixels[row * width_q + col];
            let b = qc_image.pixels[row * width_q + (col + 16) % width_q];
            for c in 0..3 {
                symmetry_error = symmetry_error.max(f64::from((a[c] - b[c]).abs()));
            }
        }
    }
    let mut qc_series = Vec::with_capacity(height_q);
    for row in 0..height_q {
        let q = q_min + (row as f64 + 0.5) / height_q as f64 * (q_max - q_min);
        qc_series.push((
            q * 1.0e-9,
            diffraction_intensity([q, 0.0], &points) / max_field.max(1.0e-12),
        ));
    }

    Ok(LabOutput {
        images: vec![crystal_image, qc_image],
        series: vec![
            Series::new("reflections", "q (nm^-1)", "|F|^2 / (64 f^2)", reflections),
            Series::new("amorphous_S_q", "q (nm^-1)", "I(q)/(N f)^2", s_q),
            Series::new(
                "amorphous_g_r",
                "r (nm)",
                "g(r)",
                g_r.iter().map(|(r, g)| (r * 1.0e9, *g)).collect(),
            ),
            Series::new(
                "quasicrystal_S_q",
                "q (nm^-1), theta = 0",
                "S(q)/max",
                qc_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "Si diamond density (g cm^-3)",
                &["PH-22-001"],
                (
                    Evidence::Measured,
                    "CRC Handbook の Si 密度 2.33 g cm^-3（未照合）",
                ),
                density_g_cm3,
                2.33,
                5.0e-3,
            ),
            Check::relative(
                "Si nearest-neighbour distance (nm)",
                &["PH-22-001"],
                (
                    Evidence::Measured,
                    "Si の結合長 0.235 nm（カード PH-22-001、未照合）",
                ),
                nn_nm,
                0.2352,
                2.0e-3,
            ),
            Check::absolute(
                "diamond |F(200)|^2 (f^2)",
                &["PH-22-001"],
                (
                    Evidence::Analytic,
                    "ダイヤモンド構造の消滅則 h+k+l ≡ 2 (mod 4) で F = 0",
                ),
                i_200,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "diamond |F(111)|^2 (f^2)",
                &["PH-22-001"],
                (
                    Evidence::Analytic,
                    "|F_fcc|=4f、|1+e^{iπ(h+k+l)/2}|^2=2 より 32 f^2",
                ),
                i_111,
                32.0,
                1.0e-12,
            ),
            Check::absolute(
                "diffraction image pixel at (200) (1)",
                &["PH-22-001"],
                (Evidence::Analytic, "消滅則によりセル中心の画素輝度は 0"),
                p_200,
                0.0,
                1.0e-6,
            ),
            Check::relative(
                "diffraction image pixel at (111) (1)",
                &["PH-22-001"],
                (Evidence::Analytic, "|F|^2/(64 f^2) = 0.5"),
                p_111,
                0.5,
                2.0e-6,
            ),
            Check::relative(
                "Debye I(q→0) / N^2",
                &["PH-22-015"],
                (Evidence::Analytic, "q→0 で sin(qr)/(qr)→1 より I→N² f²"),
                i_small_q / (n_atoms * n_atoms),
                1.0,
                1.0e-6,
            ),
            Check::relative(
                "Debye vs orientational average at q = 1.5e10 m^-1",
                &["PH-22-015"],
                (
                    Evidence::Convergence,
                    "Debye の閉じた和と、散乱振幅の無作為回転 6000 方向の平均（独立な数値法）",
                ),
                i_oriented,
                i_debye,
                0.06,
            ),
            Check::absolute(
                "quasicrystal diffraction image 36° shift (sRGB units)",
                &["PH-22-016"],
                (
                    Evidence::Invariant,
                    "回折像は 5 回回転と中心対称より 36° 回転で不変（10 回対称）",
                ),
                symmetry_error,
                0.0,
                1.0e-4,
            ),
            Check::relative(
                "Penrose rhombus area ratio thick/thin",
                &["PH-22-016"],
                (
                    Evidence::Analytic,
                    "sin(72°)/sin(36°) = 2 cos(36°) = τ = (1+√5)/2",
                ),
                penrose_rhombus_area_ratio(),
                GOLDEN_RATIO,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 2: lattice vibrations and phonon thermal conduction (PH-22-002, 018)
// ---------------------------------------------------------------------------

fn phonon_transport_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let theta = Temperature::new(p.si_value("solid.phonon.debye_temperature")?);
    let v = p.si_value("solid.phonon.sound_velocity")?;
    let umklapp = p.si_value("solid.phonon.umklapp_coefficient")?;
    let length = Length::new(p.si_value("solid.phonon.boundary_length")?);
    let k_b = p.si_value("const.k_B")?;
    let hbar = p.si_value("const.hbar")?;
    let n_a = p.si_value("const.N_A")?;

    let mut cv_curve = Vec::with_capacity(121);
    for i in 0..=120 {
        let t = 5.0 + i as f64 * (1495.0 / 120.0);
        let c = debye_heat_capacity(Temperature::new(t), theta, 1.0, k_b).map_err(lab_err)?;
        cv_curve.push((t, c / k_b));
    }
    let mut kappa_curve = Vec::with_capacity(121);
    for i in 0..=120 {
        // log-spaced from 20 K to 1200 K
        let t = 20.0 * (1200.0_f64 / 20.0).powf(i as f64 / 120.0);
        let kappa =
            callaway_conductivity(Temperature::new(t), theta, v, umklapp, length, k_b, hbar)
                .map_err(lab_err)?;
        kappa_curve.push((t, kappa));
    }

    // 1D chain dispersion: sound velocity sets K = m (v/a)^2 so that a sqrt(K/m) = v.
    let a_chain = 5.431e-10;
    let m_atom = 0.028_085_5 / n_a;
    let spring = m_atom * (v / a_chain).powi(2);
    let mut dispersion = Vec::with_capacity(101);
    for i in 0..=100 {
        let k = i as f64 * PI / (100.0 * a_chain);
        let omega = chain_dispersion(k, Length::new(a_chain), spring, m_atom).map_err(lab_err)?;
        dispersion.push((k * 1.0e-9, omega * 1.0e-12));
    }
    let k_small = 1.0e-3 * PI / a_chain;
    let omega_small =
        chain_dispersion(k_small, Length::new(a_chain), spring, m_atom).map_err(lab_err)?;
    let omega_slope_expected = a_chain * (spring / m_atom).sqrt() * k_small;
    let omega_edge =
        chain_dispersion(PI / a_chain, Length::new(a_chain), spring, m_atom).map_err(lab_err)?;

    let t_high = Temperature::new(100.0 * theta.value());
    let cv_high = debye_heat_capacity(t_high, theta, 1.0, k_b).map_err(lab_err)? / k_b;
    let t_low = Temperature::new(theta.value() / 100.0);
    let cv_low = debye_heat_capacity(t_low, theta, 1.0, k_b).map_err(lab_err)? / k_b;
    let low_expected = 12.0 * PI.powi(4) / 5.0 * (t_low.value() / theta.value()).powi(3);

    // Constant-relaxation-time check: κ = (1/3) C_v v l with l = L.
    let t_check = Temperature::new(300.0);
    let kappa_boundary_only =
        callaway_conductivity(t_check, theta, v, 0.0, length, k_b, hbar).map_err(lab_err)?;
    let omega_d = k_b * theta.value() / hbar;
    // Three acoustic branches: ω_D³ / (6 π² v³) atoms per unit volume.
    let number_density = omega_d.powi(3) / (6.0 * PI.powi(2) * v.powi(3));
    let cv_per_volume =
        debye_heat_capacity(t_check, theta, number_density, k_b).map_err(lab_err)?;
    let kappa_kinetic = cv_per_volume * v * length.value() / 3.0;

    let kappa_300 =
        callaway_conductivity(t_check, theta, v, umklapp, length, k_b, hbar).map_err(lab_err)?;
    // High-temperature log slope between 800 K and 1000 K (umklapp dominated).
    let k800 = callaway_conductivity(
        Temperature::new(800.0),
        theta,
        v,
        umklapp,
        length,
        k_b,
        hbar,
    )
    .map_err(lab_err)?;
    let k1000 = callaway_conductivity(
        Temperature::new(1000.0),
        theta,
        v,
        umklapp,
        length,
        k_b,
        hbar,
    )
    .map_err(lab_err)?;
    let slope = (k1000.ln() - k800.ln()) / (1000.0_f64 / 800.0).ln();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "debye_heat_capacity",
                "temperature (K)",
                "C_V / (N k_B)",
                cv_curve,
            ),
            Series::new(
                "phonon_conductivity",
                "temperature (K)",
                "kappa (W m^-1 K^-1)",
                kappa_curve,
            ),
            Series::new(
                "chain_dispersion",
                "k (nm^-1)",
                "omega (10^12 rad s^-1)",
                dispersion,
            ),
        ],
        checks: vec![
            Check::relative(
                "Debye C_V high-T limit / (N k_B)",
                &["PH-22-002"],
                (Evidence::Analytic, "T ≫ θ_D で Dulong–Petit 3 N k_B"),
                cv_high,
                3.0,
                1.0e-4,
            ),
            Check::relative(
                "Debye C_V low-T limit / (N k_B)",
                &["PH-22-002"],
                (Evidence::Analytic, "(12π⁴/5) (T/θ_D)³（T ≪ θ_D）"),
                cv_low,
                low_expected,
                1.0e-3,
            ),
            Check::relative(
                "1D chain small-k slope ω/k (rad m s^-1)",
                &["PH-22-002"],
                (Evidence::Analytic, "ω ≈ a sqrt(K/m) k（k→0）"),
                omega_small / k_small,
                omega_slope_expected / k_small,
                1.0e-6,
            ),
            Check::relative(
                "1D chain zone-edge ω(π/a) (rad s^-1)",
                &["PH-22-002"],
                (Evidence::Analytic, "ω_max = 2 sqrt(K/m)"),
                omega_edge,
                2.0 * (spring / m_atom).sqrt(),
                1.0e-9,
            ),
            Check::relative(
                "constant-τ Callaway κ vs (1/3) C_v v L (W m^-1 K^-1)",
                &["PH-22-018"],
                (
                    Evidence::Analytic,
                    "運動論の式 (1/3) C_v v l と Debye 波数積分の一致（τ = L/v）",
                ),
                kappa_boundary_only,
                kappa_kinetic,
                1.0e-4,
            ),
            Check::absolute(
                "high-T log slope d ln κ / d ln T (1)",
                &["PH-22-018"],
                (Evidence::Analytic, "Umklapp 支配の高温極限で κ ∝ 1/T"),
                slope,
                -1.0,
                0.25,
            ),
            Check::relative(
                "Si κ at 300 K (W m^-1 K^-1)",
                &["PH-22-018"],
                (
                    Evidence::Measured,
                    "Glassbrenner & Slack (1964) の Si 148 W m^-1 K^-1（未照合）。B はこの値に合わせたため独立ではない（弱い検証）",
                ),
                kappa_300,
                148.0,
                0.1,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Lab 3: defects, colour centres and diffusion (PH-22-006, 007)
// ---------------------------------------------------------------------------

fn defects_diffusion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let ef = Energy::new(p.si_value("solid.defect.vacancy_formation_energy")?);
    let grain_size = Length::new(p.si_value("solid.defect.grain_size")?);
    let grain_delta = Length::new(p.si_value("solid.defect.grain_boundary_thickness")?);
    let mu = p.si_value("solid.defect.shear_modulus")?;
    let nu = p.si_value("solid.defect.poisson_ratio")?;
    let n0 = p.si_value("solid.defect.color_center_concentration")?;
    let lambda_pk = p.si_value("solid.defect.f_center_wavelength")?;
    let d0 = p.si_value("solid.diffusion.prefactor")?;
    let q_act = p.si_value("solid.diffusion.activation_energy")?;
    let t_diff = Temperature::new(p.si_value("solid.diffusion.temperature")?);
    let k_b = p.si_value("const.k_B")?;
    let n_a = p.si_value("const.N_A")?;
    let r_gas = k_b * n_a;
    let h_planck = p.si_value("const.h")?;
    let c_light = p.si_value("const.c")?;
    let e_charge = p.si_value("const.e")?;

    // --- point defects (PH-22-006) ---
    let mut vacancy_curve = Vec::with_capacity(121);
    for i in 0..=120 {
        let t = 300.0 + i as f64 * (1200.0 / 120.0);
        let f = vacancy_fraction(ef, Temperature::new(t), k_b).map_err(lab_err)?;
        vacancy_curve.push((1000.0 / t, f.ln()));
    }
    let mut gb_curve = Vec::with_capacity(61);
    for i in 0..=60 {
        let d = Length::new(grain_size.value() * (0.5 + i as f64 * 1.5 / 60.0));
        let f = grain_boundary_fraction(grain_delta, d).map_err(lab_err)?;
        gb_curve.push((d.value() * 1.0e6, f));
    }
    let gb_approx = grain_boundary_fraction(grain_delta, grain_size).map_err(lab_err)?;
    let gb_exact = grain_boundary_fraction_exact(grain_delta, grain_size).map_err(lab_err)?;

    // Edge dislocation stress field image: R = σ_xx, G = σ_xy (symmetric mapping).
    let burgers = Length::new(2.556e-10); // Cu fcc a/√2 (unverified)
    let domain = 8.0 * burgers.value();
    let d_prefactor = mu * burgers.value() / (2.0 * PI * (1.0 - nu));
    let scale = d_prefactor / (2.0 * burgers.value());
    let s_width = 128usize;
    let s_height = 128usize;
    let mut stress_pixels = Vec::with_capacity(s_width * s_height);
    for py in 0..s_height {
        let y = (0.5 - (py as f64 + 0.5) / s_height as f64) * 2.0 * domain;
        for px in 0..s_width {
            let x = ((px as f64 + 0.5) / s_width as f64 - 0.5) * 2.0 * domain;
            let (sxx, _, sxy) =
                edge_dislocation_stress(mu, nu, burgers, Length::new(x), Length::new(y))
                    .map_err(lab_err)?;
            let r = (0.5 + 0.5 * sxx / scale).clamp(0.0, 1.0) as f32;
            let g = (0.5 + 0.5 * sxy / scale).clamp(0.0, 1.0) as f32;
            stress_pixels.push([r, g, 0.5]);
        }
    }
    let stress_image = LabImage {
        name: "edge_dislocation_stress".into(),
        caption: "刃状転位の応力場（Pa）。R = 0.5 + 0.5 σ_xx/scale、G = 0.5 + 0.5 σ_xy/scale、scale は D/(2b)、各 0..1".into(),
        kind: ImageKind::Diagnostic,
        width: s_width,
        height: s_height,
        pixels: stress_pixels,
    };
    // Pixel readback: finite-difference equilibrium ∂σ_xx/∂x + ∂σ_xy/∂y ≈ 0.
    let decode = |px: usize, py: usize| -> (f64, f64) {
        let pix = stress_image.pixels[py * s_width + px];
        (
            (2.0 * f64::from(pix[0]) - 1.0) * scale,
            (2.0 * f64::from(pix[1]) - 1.0) * scale,
        )
    };
    let dx = 2.0 * domain / s_width as f64;
    let mut max_div = 0.0_f64;
    let mut r_probe = 0.0_f64;
    for py in 2..(s_height - 2) {
        let y = (0.5 - (py as f64 + 0.5) / s_height as f64) * 2.0 * domain;
        for px in 2..(s_width - 2) {
            let x = ((px as f64 + 0.5) / s_width as f64 - 0.5) * 2.0 * domain;
            let r = (x * x + y * y).sqrt();
            if r < 3.5 * burgers.value() || r > 7.0 * burgers.value() {
                continue;
            }
            let (sxx_p, _) = decode(px + 1, py);
            let (sxx_m, _) = decode(px - 1, py);
            // Row index increases downward, so y decreases with py.
            let (_, sxy_p) = decode(px, py - 1);
            let (_, sxy_m) = decode(px, py + 1);
            let div = (sxx_p - sxx_m) / (2.0 * dx) + (sxy_p - sxy_m) / (2.0 * dx);
            max_div = max_div.max(div.abs());
            r_probe = r_probe.max(r);
        }
    }
    // Normalise the residual by a typical stress gradient away from the core.
    let residual = max_div / (scale / r_probe.max(1.0e-30));
    let mut stress_line = Vec::with_capacity(61);
    for i in 0..=60 {
        let y = Length::new(burgers.value() * (1.0 + i as f64 * 0.1));
        let (sxx, _, _) =
            edge_dislocation_stress(mu, nu, burgers, Length::new(2.0 * burgers.value()), y)
                .map_err(lab_err)?;
        stress_line.push((y.value() * 1.0e9, sxx * 1.0e-6));
    }

    // --- colour centres: camera image of an irradiated NaCl slab (PH-22-006) ---
    let width = 128usize;
    let height = 128usize;
    let physical = 2.0e-3_f64;
    let thickness = 1.0e-3;
    let spot_sigma = 0.35e-3;
    let width_ev = 0.35;
    let cross_section = 1.0e-20; // m^2 (model value, unverified)
    let conc_at = |x: f64, y: f64| -> f64 {
        let r2 = x * x + y * y;
        n0 * (-r2 / (2.0 * spot_sigma * spot_sigma)).exp()
    };
    let tau_at = |nm: f64, conc: f64| -> f64 {
        f_center_optical_depth(
            nm,
            conc.max(1.0e-9),
            Length::new(thickness),
            lambda_pk * 1.0e9,
            width_ev,
            cross_section,
            h_planck,
            c_light,
            e_charge,
        )
        .unwrap_or(0.0)
    };
    let white = xyz_of(|nm| planck(nm, 5772.0));
    let mut xyz_pixels = Vec::with_capacity(width * height);
    let mut conc_pixels = Vec::with_capacity(width * height);
    for py in 0..height {
        let y = ((py as f64 + 0.5) / height as f64 - 0.5) * physical;
        for px in 0..width {
            let x = ((px as f64 + 0.5) / width as f64 - 0.5) * physical;
            let conc = conc_at(x, y);
            conc_pixels.push(conc);
            xyz_pixels.push(xyz_of(|nm| planck(nm, 5772.0) * (-tau_at(nm, conc)).exp()));
        }
    }
    let color_image = LabImage::from_xyz_balanced(
        "nacl_color_centers",
        "放射線照射した NaCl 結晶の上面（カメラ像、太陽光 5772 K、照射スポットの F 中心吸収 465 nm）",
        width,
        height,
        &xyz_pixels,
        white,
    )
    .map_err(lab_err)?;
    // Independent coarse (5 nm) CIE integration of the centre pixel.
    let center_idx = (height / 2) * width + width / 2;
    let center_conc = conc_pixels[center_idx];
    let coarse_xyz = |conc: f64| -> [f64; 3] {
        let mut out = [0.0; 3];
        for (nm, cmf) in cie1931_2deg().rows().step_by(5) {
            let s = planck(nm, 5772.0) * (-tau_at(nm, conc)).exp();
            for (acc, c) in out.iter_mut().zip(cmf) {
                *acc += 5.0 * s * c;
            }
        }
        out
    };
    let coarse_white = coarse_xyz(0.0);
    let coarse_center = echo_lab::color::white_balance(coarse_xyz(center_conc), coarse_white);
    let coarse_rgb = xyz_to_linear_srgb(coarse_center);
    let coarse_ratio = coarse_rgb[0] / coarse_rgb[2].max(1.0e-12);
    let center_pix = color_image.pixels[center_idx];
    let corner_pix = color_image.pixels[0];
    let center_ratio = f64::from(center_pix[0]) / f64::from(center_pix[2]).max(1.0e-12);
    let corner_ratio = f64::from(corner_pix[0]) / f64::from(corner_pix[2]).max(1.0e-12);

    // --- diffusion (PH-22-007) ---
    let diffusivity = diffusion_coefficient(d0, q_act, r_gas, t_diff).map_err(lab_err)?;
    let t_final = Time::new(1000.0);
    let sqrt_dt = (diffusivity * t_final.value()).sqrt();
    let mut profile = Vec::with_capacity(121);
    for i in 0..=120 {
        let x = Length::new(4.0 * sqrt_dt * i as f64 / 120.0);
        let c = erfc_profile(x, t_final, diffusivity, 1.0).map_err(lab_err)?;
        profile.push((x.value() * 1.0e3, c));
    }
    let mut arrhenius = Vec::with_capacity(61);
    for i in 0..=60 {
        let t = 700.0 + i as f64 * (800.0 / 60.0);
        let d = diffusion_coefficient(d0, q_act, r_gas, Temperature::new(t)).map_err(lab_err)?;
        arrhenius.push((1000.0 / t, d.ln()));
    }
    let t1 = 1000.0_f64;
    let t2 = 1400.0_f64;
    let d1 = diffusion_coefficient(d0, q_act, r_gas, Temperature::new(t1)).map_err(lab_err)?;
    let d2 = diffusion_coefficient(d0, q_act, r_gas, Temperature::new(t2)).map_err(lab_err)?;
    let slope = (d2.ln() - d1.ln()) / (1.0 / t2 - 1.0 / t1);
    let expected_slope = -q_act / r_gas;

    // Implicit finite-difference solution compared with erfc(1) = 0.157299207.
    let nodes = 301usize;
    let length = Length::new(6.0 * sqrt_dt);
    let steps = 400usize;
    let dt = Time::new(t_final.value() / steps as f64);
    let numeric =
        implicit_diffusion_1d(nodes, length, diffusivity, dt, steps, 1.0).map_err(lab_err)?;
    let dx = length.value() / (nodes - 1) as f64;
    let target_x = 2.0 * sqrt_dt;
    let idx = (target_x / dx).round() as usize;
    let x_node = idx as f64 * dx;
    let numeric_at = numeric[idx];
    let analytic_at =
        erfc_profile(Length::new(x_node), t_final, diffusivity, 1.0).map_err(lab_err)?;

    Ok(LabOutput {
        images: vec![stress_image, color_image],
        series: vec![
            Series::new(
                "vacancy_arrhenius",
                "1000/T (K^-1)",
                "ln(n/N)",
                vacancy_curve,
            ),
            Series::new(
                "grain_boundary_fraction",
                "grain size (um)",
                "boundary volume fraction (1)",
                gb_curve,
            ),
            Series::new("diffusion_profile", "depth (mm)", "C / C_s", profile),
            Series::new(
                "diffusion_arrhenius",
                "1000/T (K^-1)",
                "ln D (m^2 s^-1)",
                arrhenius,
            ),
            Series::new(
                "edge_dislocation_stress",
                "y (nm)",
                "sigma_xx at x = 2b (MPa)",
                stress_line,
            ),
        ],
        checks: vec![
            Check::relative(
                "grain boundary fraction 3δ/d vs exact cubic geometry",
                &["PH-22-006"],
                (
                    Evidence::Analytic,
                    "厳密な立方体の粒の殻の体積比 1-(1-δ/d)³",
                ),
                gb_approx,
                gb_exact,
                1.0e-3,
            ),
            Check::absolute(
                "stress image divergence residual (1)",
                &["PH-22-006"],
                (
                    Evidence::Invariant,
                    "画像から読み戻した σ_xx, σ_xy が平衡方程式 ∂σ_xx/∂x+∂σ_xy/∂y=0 を満たす",
                ),
                residual,
                0.0,
                0.05,
            ),
            Check::relative(
                "color centre pixel R/B vs coarse CIE (1)",
                &["PH-22-006"],
                (
                    Evidence::Convergence,
                    "画像画素の色度比と、5 nm 刻み CIE 積分による Beer–Lambert 透過の独立計算",
                ),
                center_ratio,
                coarse_ratio,
                0.02,
            ),
            Check::relative(
                "unirradiated corner R/B vs white-balanced sunlight (1)",
                &["PH-22-006"],
                (
                    Evidence::Analytic,
                    "ホワイトバランスにより無着色の太陽光は R/B = 1",
                ),
                corner_ratio,
                1.0,
                0.02,
            ),
            Check::relative(
                "Arrhenius slope d ln D / d(1/T) vs -Q/R (K)",
                &["PH-22-007"],
                (Evidence::Analytic, "D = D_0 exp(-Q/(R T)) より傾き = -Q/R"),
                slope,
                expected_slope,
                1.0e-9,
            ),
            Check::relative(
                "implicit finite-difference C at x = 2 sqrt(Dt) vs erfc(1)",
                &["PH-22-007"],
                (
                    Evidence::Analytic,
                    "erfc(1) = 0.157299207（半無限体の解析解）",
                ),
                numeric_at,
                0.157_299_207_050_285_5,
                5.0e-3,
            ),
            Check::relative(
                "implicit vs analytic erfc profile at grid node (C/C_s)",
                &["PH-22-007"],
                (
                    Evidence::Convergence,
                    "陰解法の差分解と erfc(x/(2√(Dt))) の格子収束比較",
                ),
                numeric_at,
                analytic_at,
                5.0e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
///
/// Terms: PH-22-001, PH-22-002, PH-22-006, PH-22-007, PH-22-015, PH-22-016,
/// PH-22-018
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "solidstate.crystal_diffraction",
            title: "結晶・非晶質・準結晶の構造と回折",
            terms: &["PH-22-001", "PH-22-015", "PH-22-016"],
            params: &[
                "solid.crystal.lattice_constant",
                "solid.amorphous.bond_length",
                "solid.quasicrystal.edge_length",
            ],
            run: crystal_diffraction_lab,
        },
        Lab {
            id: "solidstate.phonon_transport",
            title: "格子振動の比熱とフォノン熱伝導",
            terms: &["PH-22-002", "PH-22-018"],
            params: &[
                "solid.phonon.debye_temperature",
                "solid.phonon.sound_velocity",
                "solid.phonon.umklapp_coefficient",
                "solid.phonon.boundary_length",
            ],
            run: phonon_transport_lab,
        },
        Lab {
            id: "solidstate.defects_diffusion",
            title: "結晶欠陥・色中心と固体内拡散",
            terms: &["PH-22-006", "PH-22-007"],
            params: &[
                "solid.defect.vacancy_formation_energy",
                "solid.defect.grain_size",
                "solid.defect.grain_boundary_thickness",
                "solid.defect.shear_modulus",
                "solid.defect.poisson_ratio",
                "solid.defect.color_center_concentration",
                "solid.defect.f_center_wavelength",
                "solid.diffusion.prefactor",
                "solid.diffusion.activation_energy",
                "solid.diffusion.temperature",
            ],
            run: defects_diffusion_lab,
        },
    ]
}
