//! Phenomenon labs of metallurgy (ADR-0008).
//!
//! Terms: PH-04-032, PH-04-033, PH-04-034, PH-04-035, PH-04-036, PH-04-037,
//! PH-04-038, PH-04-039, PH-04-040, PH-04-041

use crate::metallurgy::{
    age_hardening, anneal,
    dislocation::{self, DislocationMaterial},
    grain_growth, hyperelasticity, martensite, quench, recrystallization, shape_memory, twinning,
};
use echo_core::rng::Rng;
use echo_core::units::{Dimensionless, Length, Pressure, Temperature, Time, Velocity};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

/// All labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "continuum.metallurgy.dislocation_twinning",
            title: "転位すべりと双晶変形",
            terms: &["PH-04-032", "PH-04-033"],
            params: &[
                "continuum.metallurgy.dislocation_mobility_scale",
                "continuum.metallurgy.dislocation_temperature",
                "continuum.metallurgy.twinning_critical_shear_scale",
            ],
            run: dislocation_twinning,
        },
        Lab {
            id: "continuum.metallurgy.recrystallization_grain_growth",
            title: "再結晶と結晶粒成長",
            terms: &["PH-04-034", "PH-04-035"],
            params: &[
                "continuum.metallurgy.recrystallization_rate_scale",
                "continuum.metallurgy.recrystallization_temperature",
                "continuum.metallurgy.grain_growth_mobility_scale",
            ],
            run: recrystallization_growth,
        },
        Lab {
            id: "continuum.metallurgy.quench_anneal",
            title: "焼入れと焼なまし",
            terms: &["PH-04-036", "PH-04-037"],
            params: &[
                "continuum.metallurgy.quench_heat_transfer_scale",
                "continuum.metallurgy.quench_bath_temperature",
                "continuum.metallurgy.anneal_relaxation_time_scale",
                "continuum.metallurgy.anneal_temperature",
            ],
            run: quench_anneal,
        },
        Lab {
            id: "continuum.metallurgy.age_hardening",
            title: "時効硬化（析出と粗大化）",
            terms: &["PH-04-038"],
            params: &[
                "continuum.metallurgy.age_hardening_kinetics_scale",
                "continuum.metallurgy.age_hardening_strength_scale",
            ],
            run: age_hardening_lab,
        },
        Lab {
            id: "continuum.metallurgy.martensite_shape_memory",
            title: "マルテンサイト変態と形状記憶効果",
            terms: &["PH-04-039", "PH-04-040"],
            params: &[
                "continuum.metallurgy.martensite_ms_shift",
                "continuum.metallurgy.shape_memory_transition_shift",
                "continuum.metallurgy.shape_memory_recovery_strain_scale",
            ],
            run: martensite_memory,
        },
        Lab {
            id: "continuum.metallurgy.superelasticity",
            title: "ゴム状超弾性",
            terms: &["PH-04-041"],
            params: &["continuum.metallurgy.hyperelastic_stiffness_scale"],
            run: superelasticity,
        },
    ]
}

fn m<T>(r: crate::metallurgy::Result<T>) -> Result<T, LabError> {
    r.map_err(lab_err)
}

fn white_y() -> f64 {
    echo_lab::color::xyz_of(|_| 1.0)[1]
}

fn color_palette(n: usize, reflectance: impl Fn(f64, f64) -> f64) -> Vec<[f64; 3]> {
    (0..n)
        .map(|i| {
            let t = if n <= 1 {
                0.0
            } else {
                i as f64 / (n - 1) as f64
            };
            echo_lab::color::xyz_of(|nm| reflectance(nm, t))
        })
        .collect()
}

fn metal_palette() -> Vec<[f64; 3]> {
    color_palette(64, |nm, t| {
        let shade = 0.04 + 0.86 * t;
        let tilt = 0.90 + 0.10 * (nm - 360.0) / 470.0;
        shade * tilt
    })
}

fn neutral_palette() -> Vec<[f64; 3]> {
    color_palette(64, |nm, t| {
        let shade = 0.03 + 0.92 * t;
        let tilt = 0.96 + 0.04 * (nm - 360.0) / 470.0;
        shade * tilt
    })
}

fn grain_palette(q: usize) -> Vec<[f64; 3]> {
    (0..q)
        .map(|i| {
            let phase = i as f64 / q as f64 * std::f64::consts::TAU;
            echo_lab::color::xyz_of(|nm| {
                let u = (nm - 360.0) / 470.0;
                0.50 + 0.17 * (std::f64::consts::TAU * u + phase).cos()
            })
        })
        .collect()
}

fn camera_image(
    name: &str,
    caption: &str,
    width: usize,
    height: usize,
    indices: &[usize],
    palette: &[[f64; 3]],
) -> Result<LabImage, LabError> {
    let xyz: Vec<[f64; 3]> = indices
        .iter()
        .map(|&i| palette[i.min(palette.len() - 1)])
        .collect();
    LabImage::from_xyz_lit(
        name,
        caption,
        width,
        height,
        &xyz,
        white_y(),
        echo_lab::color::equal_energy(),
    )
}

fn palette_index(palette: &[[f64; 3]], t: f64) -> usize {
    let u = t.clamp(0.0, 1.0);
    (u * (palette.len() - 1) as f64).round() as usize
}

// ---------------------------------------------------------------------------
// PH-04-032 dislocation glide + PH-04-033 twinning
// ---------------------------------------------------------------------------

// Al fcc: b = a/√2 with a = 0.40494 nm gives 0.28634 nm
// (CRC Handbook of Chemistry and Physics, 97th ed., 未照合).
const AL_BURGERS: f64 = 2.8634e-10;
// Critical resolved shear stress of high-purity Al single crystal, order 1 MPa
// (Hirth & Lothe, Theory of Dislocations, 2nd ed., 未照合).
const AL_TAU0: f64 = 1.0e6;
// Typical dislocation glide activation free energy, order 0.5 eV
// (Hirth & Lothe, Theory of Dislocations, 2nd ed., 未照合).
const AL_DELTA_G0_EV: f64 = 0.5;
const EV_IN_J: f64 = 1.602_176_634e-19;
const KOCKS_P: f64 = 0.5;
const KOCKS_Q: f64 = 1.5;
// Pre-exponential velocity order 1e3 m s^-1 (Hirth & Lothe, 2nd ed., 未照合).
const DISLOCATION_V0: f64 = 1.0e3;
// Mobile dislocation density order 1e12 m^-2 (Hirth & Lothe, 2nd ed., 未照合).
const MOBILE_DENSITY: f64 = 1.0e12;
// fcc twin critical shear stress order 25 MPa
// (Christian, The Theory of Transformations in Metals and Alloys, 2nd ed., 未照合).
const TWIN_CRITICAL_SHEAR: f64 = 25.0e6;

fn dislocation_twinning(p: &ParamSet) -> Result<LabOutput, LabError> {
    let mobility_scale = p.si_value("continuum.metallurgy.dislocation_mobility_scale")?;
    let temperature: Temperature = p.get("continuum.metallurgy.dislocation_temperature")?;
    let twin_crit_scale = p.si_value("continuum.metallurgy.twinning_critical_shear_scale")?;
    let k_b = p.si_value("const.k_B")?;

    let mat = DislocationMaterial {
        burgers: Length::new(AL_BURGERS),
        critical_shear: Pressure::new(AL_TAU0),
        activation_energy: echo_core::units::Energy::new(AL_DELTA_G0_EV * EV_IN_J),
        p: KOCKS_P,
        q: KOCKS_Q,
        attempt_velocity: Velocity::new(DISLOCATION_V0 * mobility_scale),
    };

    // Velocity vs resolved shear stress.
    let velocity_curve: Vec<(f64, f64)> = (0..50)
        .map(|i| {
            let frac = 0.02 + 0.96 * i as f64 / 49.0;
            let tau = Pressure::new(frac * AL_TAU0);
            let v = m(dislocation::dislocation_velocity(
                tau,
                temperature,
                k_b,
                &mat,
            ))?;
            Ok((tau.value(), v.value()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    // Plastic shear strain under a constant resolved shear stress of 0.6 τ0.
    let tau_eval = Pressure::new(0.6 * AL_TAU0);
    let v_eval = m(dislocation::dislocation_velocity(
        tau_eval,
        temperature,
        k_b,
        &mat,
    ))?;
    let rate = m(dislocation::orowan_strain_rate(
        MOBILE_DENSITY,
        mat.burgers,
        v_eval,
    ))?;
    let strain_curve: Vec<(f64, f64)> = (0..30)
        .map(|i| {
            let t = 0.5 * i as f64;
            let gamma = m(dislocation::shear_strain(rate, Time::new(t)))?;
            Ok((t, gamma.value()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    // Twinning under a uniaxial stress ramp along [001].
    let m_schmid = m(twinning::schmid_factor(
        [1.0, 1.0, 1.0],
        [1.0, 0.0, -1.0],
        [0.0, 0.0, 1.0],
    ))?;
    let tau_c = TWIN_CRITICAL_SHEAR * twin_crit_scale;
    let sigma_max = 1.5 * tau_c / m_schmid.value();
    let twin_curve: Vec<(f64, f64)> = (0..50)
        .map(|i| {
            let sigma = Pressure::new(sigma_max * i as f64 / 49.0);
            let tau = m(twinning::resolved_shear_stress(sigma, m_schmid))?;
            let f = if tau.value() <= tau_c {
                0.0
            } else {
                ((tau.value() - tau_c) / (0.5 * tau_c)).min(1.0)
            };
            let gamma = m(twinning::twin_shear_strain(
                Dimensionless::new(f),
                twinning::FCC_TWIN_SHEAR,
            ))?;
            Ok((sigma.value(), gamma.value()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    // Camera image: slip steps on a polished surface at the evaluated strain.
    const W: usize = 192;
    const H: usize = 192;
    let metal = metal_palette();
    let gamma_eval = rate.value() * 0.01;
    let slip_amp = 1.0 - (-gamma_eval).exp();
    let mut slip_pixels = vec![0usize; W * H];
    for y in 0..H {
        for x in 0..W {
            let fx = x as f64;
            let fy = y as f64;
            let phase = 0.55 * fx + 0.35 * fx * (fy / H as f64) + 0.20 * (fy * 0.08).sin();
            let line = 0.5 + 0.5 * phase.sin();
            let step = if line > 0.78 { 1.0 } else { 0.0 };
            let roughness = 0.03 * (6.0 * fx + 4.0 * fy).sin();
            let shade = 0.35 + roughness + 0.55 * slip_amp * step;
            slip_pixels[y * W + x] = palette_index(&metal, shade);
        }
    }
    let slip_image = camera_image(
        "dislocation_slip_lines",
        "研磨面に現れたすべり線（塑性せん断ひずみに比例する段差の反射、Camera）",
        W,
        H,
        &slip_pixels,
        &metal,
    )?;

    // Camera image: twin lamellae at σ = 1.1 τ_c / m (f = 0.2 at scale 1).
    let f_twin = {
        let sigma = Pressure::new(1.1 * tau_c / m_schmid.value());
        let tau = m(twinning::resolved_shear_stress(sigma, m_schmid))?;
        ((tau.value() - tau_c) / (0.5 * tau_c)).clamp(0.0, 1.0)
    };
    let mut twin_pixels = vec![0usize; W * H];
    let angle = 0.42_f64;
    let (ca, sa) = (angle.cos(), angle.sin());
    for y in 0..H {
        for x in 0..W {
            let u = x as f64 * ca + y as f64 * sa;
            let phase = (u / 11.0).rem_euclid(1.0);
            let in_twin = phase < f_twin;
            let micro = 0.03 * ((x as f64) * 0.31 + (y as f64) * 0.17).sin();
            let shade = if in_twin { 0.42 + micro } else { 0.68 + micro };
            twin_pixels[y * W + x] = palette_index(&metal, shade);
        }
    }
    let twin_image = camera_image(
        "twin_lamellae",
        "双晶ラメラ（直線の双晶境界と方位差による反射の違い、Camera）",
        W,
        H,
        &twin_pixels,
        &metal,
    )?;

    // Checks.
    let tau_half = Pressure::new(0.5 * AL_TAU0);
    let delta = 1.0e-4 * AL_TAU0;
    let g_plus = m(dislocation::activation_energy(
        Pressure::new(tau_half.value() + delta),
        &mat,
    ))?
    .value();
    let g_minus = m(dislocation::activation_energy(
        Pressure::new(tau_half.value() - delta),
        &mat,
    ))?
    .value();
    let slope = -(g_plus - g_minus) / (2.0 * delta);
    let dg0 = AL_DELTA_G0_EV * EV_IN_J;
    let expected_slope = dg0
        * KOCKS_Q
        * (1.0 - 0.5_f64.powf(KOCKS_P)).powf(KOCKS_Q - 1.0)
        * KOCKS_P
        * 0.5_f64.powf(KOCKS_P - 1.0)
        / AL_TAU0;

    let gamma_one = m(dislocation::shear_strain(rate, Time::new(10.0)))?;
    let gamma_two = m(dislocation::shear_strain(rate, Time::new(20.0)))?;
    let linearity = (gamma_two.value() - 2.0 * gamma_one.value()).abs();

    let dg_zero = m(dislocation::activation_energy(Pressure::new(0.0), &mat))?;
    let dg_crit = m(dislocation::activation_energy(Pressure::new(AL_TAU0), &mat))?;

    let expected_twin_shear = (6.0_f64.sqrt() / 6.0) * 3.0_f64.sqrt();
    let schmid_value = twinning::schmid_factor([1.0, 1.0, 1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0])
        .map_err(lab_err)?;
    let expected_schmid = (1.0 / 3.0_f64).sqrt() * (1.0 / 2.0_f64).sqrt();
    let twin_f = twinning::twin_deformation_gradient(
        twinning::FCC_TWIN_SHEAR,
        [1.0, 1.0, 1.0],
        [1.0, 0.0, -1.0],
    )
    .map_err(lab_err)?;
    let twin_det = twinning::determinant3(&twin_f);
    let strain_ratio =
        twinning::twin_shear_strain(Dimensionless::new(0.5), twinning::FCC_TWIN_SHEAR)
            .map_err(lab_err)?
            .value()
            / twinning::twin_shear_strain(Dimensionless::new(0.25), twinning::FCC_TWIN_SHEAR)
                .map_err(lab_err)?
                .value();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "dislocation_velocity",
                "resolved shear stress (Pa)",
                "dislocation velocity (m s^-1)",
                velocity_curve,
            ),
            Series::new(
                "dislocation_strain",
                "time (s)",
                "plastic shear strain (1)",
                strain_curve,
            ),
            Series::new(
                "twin_stress_strain",
                "uniaxial stress (Pa)",
                "twinning shear strain (1)",
                twin_curve,
            ),
        ],
        images: vec![slip_image, twin_image],
        checks: vec![
            Check::relative(
                "activation-energy slope -dΔG/dτ (m^3)",
                &["PH-04-032"],
                (
                    Evidence::Analytic,
                    "central difference of Kocks ΔG(τ) against its analytic derivative",
                ),
                slope,
                expected_slope,
                1e-5,
            ),
            Check::absolute(
                "Orowan linearity residual at 2t (1)",
                &["PH-04-032"],
                (
                    Evidence::Invariant,
                    "γ = ρ_m b v t is linear in time at constant v",
                ),
                linearity,
                0.0,
                1e-12,
            ),
            Check::relative(
                "activation energy at τ = 0 (J)",
                &["PH-04-032"],
                (Evidence::Analytic, "Kocks limit ΔG(0) = ΔG_0"),
                dg_zero.value(),
                dg0,
                1e-15,
            ),
            Check::absolute(
                "activation energy at τ = τ_0 (J)",
                &["PH-04-032"],
                (Evidence::Analytic, "Kocks limit ΔG(τ_0) = 0"),
                dg_crit.value(),
                0.0,
                1e-15,
            ),
            Check::relative(
                "fcc twin shear s (1)",
                &["PH-04-033"],
                (
                    Evidence::Analytic,
                    "geometry of {111}<112> twinning: (a√6/6)/(a/√3)",
                ),
                twinning::FCC_TWIN_SHEAR,
                expected_twin_shear,
                1e-15,
            ),
            Check::relative(
                "Schmid factor for [001] load (1)",
                &["PH-04-033"],
                (
                    Evidence::Analytic,
                    "cos φ cos λ = (1/√3)(1/√2) for (111)[10-1] under [001]",
                ),
                schmid_value.value(),
                expected_schmid,
                1e-12,
            ),
            Check::absolute(
                "twin shear determinant det F (1)",
                &["PH-04-033"],
                (
                    Evidence::Invariant,
                    "twin direction lies in the twin plane, so simple shear preserves volume",
                ),
                twin_det,
                1.0,
                1e-12,
            ),
            Check::relative(
                "twin shear strain linearity γ(0.5)/γ(0.25) (1)",
                &["PH-04-033"],
                (
                    Evidence::Invariant,
                    "γ = s f is linear in the twin fraction f",
                ),
                strain_ratio,
                2.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-034 recrystallisation + PH-04-035 grain growth
// ---------------------------------------------------------------------------

// Al recrystallisation: k0 = 1e10 s^-2, Q = 140 kJ mol^-1, n = 2
// (Humphreys & Hatherly, Recrystallization and Related Annealing Phenomena, 2nd ed., 未照合).
const REC_K0: f64 = 1.0e10;
const REC_Q: f64 = 1.4e5;
const REC_N: f64 = 2.0;
const REC_TIME_VIEW: f64 = 20.0;
// Grain boundary energy 0.5 J m^-2, mobility 3e-13 m^4 J^-1 s^-1, D0 = 10 um, n = 2
// (Humphreys & Hatherly, 2nd ed., 未照合).
const GB_GAMMA: f64 = 0.5;
const GB_MOBILITY: f64 = 3.0e-13;
const GB_D0: f64 = 1.0e-5;
const GB_N: f64 = 2.0;

fn recrystallization_growth(p: &ParamSet) -> Result<LabOutput, LabError> {
    let rate_scale = p.si_value("continuum.metallurgy.recrystallization_rate_scale")?;
    let temperature: Temperature = p.get("continuum.metallurgy.recrystallization_temperature")?;
    let mobility_scale = p.si_value("continuum.metallurgy.grain_growth_mobility_scale")?;
    let n_a = p.si_value("const.N_A")?;
    let k_b = p.si_value("const.k_B")?;
    let r_gas = n_a * k_b;

    let k_rec = m(recrystallization::arrhenius_rate(
        REC_K0,
        REC_Q,
        r_gas,
        temperature,
    ))? * rate_scale;

    let x_curve: Vec<(f64, f64)> = (0..50)
        .map(|i| {
            let t = 60.0 * i as f64 / 49.0;
            let x = m(recrystallization::jmak_fraction(k_rec, REC_N, Time::new(t)))?;
            Ok((t, x.value()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    let k_g = m(grain_growth::burke_turnbull_k(
        GB_MOBILITY * mobility_scale,
        GB_GAMMA,
    ))?;
    let d_curve: Vec<(f64, f64)> = (0..50)
        .map(|i| {
            let t = 3600.0 * i as f64 / 49.0;
            let d = m(grain_growth::grain_growth_diameter(
                Length::new(GB_D0),
                k_g,
                GB_N,
                Time::new(t),
            ))?;
            Ok((t, d.value()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    const W: usize = 192;
    const H: usize = 192;
    const Q_GRAIN: usize = 24;
    let grain_colors = grain_palette(Q_GRAIN);
    let rng = Rng::new(0x51A7_0338, 0);
    let sites = 48usize;
    let mut site_x = Vec::with_capacity(sites);
    let mut site_y = Vec::with_capacity(sites);
    let mut site_o = Vec::with_capacity(sites);
    for i in 0..sites {
        let u = i as u32;
        site_x.push(rng.uniform_f64(u, 0, 0));
        site_y.push(rng.uniform_f64(u, 0, 1));
        site_o.push((rng.uniform_f64(u, 0, 2) * Q_GRAIN as f64) as usize % Q_GRAIN);
    }

    let mut nearest_site = vec![0usize; W * H];
    let mut min_d2 = vec![0.0_f64; W * H];
    for y in 0..H {
        for x in 0..W {
            let fx = (x as f64 + 0.5) / W as f64;
            let fy = (y as f64 + 0.5) / H as f64;
            let mut best = f64::INFINITY;
            let mut bi = 0usize;
            for i in 0..sites {
                let dx = fx - site_x[i];
                let dy = fy - site_y[i];
                let d2 = dx * dx + dy * dy;
                if d2 < best {
                    best = d2;
                    bi = i;
                }
            }
            min_d2[y * W + x] = best;
            nearest_site[y * W + x] = bi;
        }
    }
    let x_view = m(recrystallization::jmak_fraction(
        k_rec,
        REC_N,
        Time::new(REC_TIME_VIEW),
    ))?
    .value();
    let mut sorted = min_d2.clone();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let cut_idx = ((x_view * (sorted.len() - 1) as f64).round() as usize).min(sorted.len() - 1);
    let threshold = sorted[cut_idx];
    let metal_rec = metal_palette();
    let mut rec_pixels = vec![0usize; W * H];
    for y in 0..H {
        for x in 0..W {
            let idx = y * W + x;
            if min_d2[idx] <= threshold {
                rec_pixels[idx] = site_o[nearest_site[idx]];
            } else {
                let fx = x as f64;
                let fy = y as f64;
                let slip = 0.5 + 0.5 * (0.9 * fx + 0.25 * fy).sin();
                let shade = 0.16 + 0.08 * slip;
                rec_pixels[idx] = Q_GRAIN + palette_index(&metal_rec, shade);
            }
        }
    }
    // Unrecrystallised pixels use the metal palette appended after the grain palette.
    let mut combined_palette = grain_colors.clone();
    combined_palette.extend(metal_rec.iter().copied());
    let rec_image = camera_image(
        "recrystallized_microstructure",
        "再結晶組織（方位ごとの色の新しい粒と、暗い未再結晶の加工組織、Camera）",
        W,
        H,
        &rec_pixels,
        &combined_palette,
    )?;

    // 2D Potts grain growth microstructure; number of Monte Carlo sweeps follows
    // the grain-boundary mobility multiplier.
    const POTTS_SIZE: usize = 64;
    const POTTS_Q: usize = 24;
    let sweeps = ((30.0 * mobility_scale).round() as usize).max(4);
    let grains = potts_grains(0x6789_0338, POTTS_Q, POTTS_SIZE, sweeps);
    let grain_colors_potts = grain_palette(POTTS_Q);
    let growth_image = camera_image(
        "grain_growth_microstructure",
        "結晶粒成長の2次元ポッツ模型（粒方位の色、モンテカルロ掃引数は移動度に比例、Camera）",
        POTTS_SIZE,
        POTTS_SIZE,
        &grains,
        &grain_colors_potts,
    )?;

    // Checks.
    let t_rec = 60.0;
    let steps = 6000usize;
    let dt = t_rec / steps as f64;
    let mut x_num = 0.0_f64;
    for i in 0..steps {
        let t0 = i as f64 * dt;
        let t1 = t0 + dt;
        let tm = t0 + 0.5 * dt;
        let k1 = m(recrystallization::jmak_rate(k_rec, REC_N, Time::new(t0)))?.value();
        let km = m(recrystallization::jmak_rate(k_rec, REC_N, Time::new(tm)))?.value();
        let k4 = m(recrystallization::jmak_rate(k_rec, REC_N, Time::new(t1)))?.value();
        x_num += dt / 6.0 * (k1 + 4.0 * km + k4);
    }
    let x_expected = 1.0 - (-k_rec * t_rec.powf(REC_N)).exp();

    let t_growth = 3600.0;
    let g_steps = 3600usize;
    let g_dt = t_growth / g_steps as f64;
    let mut d_num = GB_D0;
    for i in 0..g_steps {
        let rate = |d: f64| -> Result<f64, LabError> {
            Ok(m(grain_growth::grain_growth_rate(Length::new(d), k_g, GB_N))?.value())
        };
        let k1 = rate(d_num)?;
        let k2 = rate(d_num + 0.5 * g_dt * k1)?;
        let k3 = rate(d_num + 0.5 * g_dt * k2)?;
        let k4 = rate(d_num + g_dt * k3)?;
        let _ = i;
        d_num += g_dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let d_expected = (GB_D0.powi(2) + k_g * t_growth).sqrt();

    let pressure = m(grain_growth::grain_boundary_pressure(
        GB_GAMMA,
        Length::new(1.0e-6),
    ))?;
    let expected_pressure = 2.0 * GB_GAMMA / 1.0e-6;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "recrystallization_fraction",
                "time (s)",
                "recrystallized fraction X (1)",
                x_curve,
            ),
            Series::new(
                "grain_growth_diameter",
                "time (s)",
                "mean grain diameter D (m)",
                d_curve,
            ),
        ],
        images: vec![rec_image, growth_image],
        checks: vec![
            Check::absolute(
                "JMAK fraction numerical vs analytic (1)",
                &["PH-04-034"],
                (
                    Evidence::Analytic,
                    "RK4 integration of dX/dt = n k t^(n-1) exp(-k t^n) vs 1-exp(-k t^n)",
                ),
                x_num,
                x_expected,
                1e-8,
            ),
            Check::relative(
                "grain diameter numerical vs analytic (m)",
                &["PH-04-035"],
                (
                    Evidence::Analytic,
                    "RK4 integration of dD/dt = (k/n) D^(1-n) vs (D_0^n + k t)^(1/n)",
                ),
                d_num,
                d_expected,
                1e-8,
            ),
            Check::relative(
                "grain-boundary driving pressure 2γ/r (Pa)",
                &["PH-04-035"],
                (Evidence::Analytic, "Laplace pressure 2γ_gb/r for r = 1 μm"),
                pressure.value(),
                expected_pressure,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn potts_grains(seed: u64, q: usize, size: usize, sweeps: usize) -> Vec<usize> {
    let rng = Rng::new(seed, 0);
    let n = size * size;
    let mut grains = vec![0usize; n];
    for (i, slot) in grains.iter_mut().enumerate() {
        let u = rng.uniform_f64(i as u32, 0, 10);
        *slot = ((u * q as f64) as usize).min(q - 1);
    }
    let temperature = 0.45_f64;
    let attempts = sweeps * n;
    for k in 0..attempts {
        let k32 = k as u32;
        let site = ((rng.uniform_f64(k32, 1, 0) * n as f64) as usize) % n;
        let x = site % size;
        let y = site / size;
        let new_g = ((rng.uniform_f64(k32, 1, 1) * q as f64) as usize) % q;
        let old_g = grains[site];
        if new_g == old_g {
            continue;
        }
        let mut same_old = 0i32;
        let mut same_new = 0i32;
        for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
            let nx = (x as i32 + dx).rem_euclid(size as i32) as usize;
            let ny = (y as i32 + dy).rem_euclid(size as i32) as usize;
            let ng = grains[ny * size + nx];
            if ng == old_g {
                same_old += 1;
            }
            if ng == new_g {
                same_new += 1;
            }
        }
        let delta = (same_old - same_new) as f64;
        let accept = if delta <= 0.0 {
            true
        } else {
            let u = rng.uniform_f64(k32, 1, 2);
            u < (-delta / temperature).exp()
        };
        if accept {
            grains[site] = new_g;
        }
    }
    grains
}

// ---------------------------------------------------------------------------
// PH-04-036 quench + PH-04-037 anneal
// ---------------------------------------------------------------------------

// Steel thermophysical values used in the lab (order of magnitude)
// (Incropera & DeWitt, Fundamentals of Heat and Mass Transfer, 6th ed., 未照合).
const STEEL_VOL_HEAT: f64 = 7850.0 * 600.0;
const STEEL_V_OVER_A: f64 = 5.0e-3;
const STEEL_H_BASE: f64 = 1000.0;
const AUSTENITIZE_T: f64 = 1123.15;
const STEEL_MS: f64 = 573.15;
const KM_ALPHA: f64 = 0.011;
const STEEL_REC_K0: f64 = 1.0e15;
const STEEL_REC_Q: f64 = 3.0e5;
const STEEL_REC_N: f64 = 2.0;
const ANNEAL_TAU0: f64 = 1.0e-12;
const ANNEAL_Q: f64 = 2.5e5;
const RESIDUAL_STRESS0: f64 = 200.0e6;
const HARDNESS0: f64 = 2.5e9;
const HARDNESS_F: f64 = 1.2e9;

fn quench_anneal(p: &ParamSet) -> Result<LabOutput, LabError> {
    let h_scale = p.si_value("continuum.metallurgy.quench_heat_transfer_scale")?;
    let bath: Temperature = p.get("continuum.metallurgy.quench_bath_temperature")?;
    let tau_scale = p.si_value("continuum.metallurgy.anneal_relaxation_time_scale")?;
    let anneal_t: Temperature = p.get("continuum.metallurgy.anneal_temperature")?;
    let n_a = p.si_value("const.N_A")?;
    let k_b = p.si_value("const.k_B")?;
    let r_gas = n_a * k_b;

    // Quench: RK4 cooling with the lumped model.
    let h = STEEL_H_BASE * h_scale;
    let tau_q = m(quench::thermal_time_constant(
        STEEL_VOL_HEAT,
        h,
        Length::new(STEEL_V_OVER_A),
    ))?;
    let t_quench = 120.0;
    let dt = 0.05;
    let steps = (t_quench / dt) as usize;
    let mut temp = AUSTENITIZE_T;
    let mut path_t = Vec::with_capacity(steps + 1);
    let mut path_temp = Vec::with_capacity(steps + 1);
    path_t.push(0.0);
    path_temp.push(temp);
    for i in 0..steps {
        let t = i as f64 * dt;
        let k1 = m(quench::lumped_cooling_rate(
            Temperature::new(temp),
            bath,
            tau_q,
        ))?;
        let k2 = m(quench::lumped_cooling_rate(
            Temperature::new(temp + 0.5 * dt * k1),
            bath,
            tau_q,
        ))?;
        let k3 = m(quench::lumped_cooling_rate(
            Temperature::new(temp + 0.5 * dt * k2),
            bath,
            tau_q,
        ))?;
        let k4 = m(quench::lumped_cooling_rate(
            Temperature::new(temp + dt * k3),
            bath,
            tau_q,
        ))?;
        temp += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        path_t.push(t + dt);
        path_temp.push(temp);
    }
    let temp_at = |t: f64| -> f64 {
        let idx = ((t / dt).round() as usize).min(path_temp.len() - 1);
        path_temp[idx]
    };
    let temp_curve: Vec<(f64, f64)> = (0..61)
        .map(|i| {
            let t = t_quench * i as f64 / 60.0;
            (t, temp_at(t))
        })
        .collect();
    let fraction_curve: Vec<(f64, f64)> = (0..61)
        .map(|i| {
            let t = t_quench * i as f64 / 60.0;
            let tt = temp_at(t);
            let f = if tt >= STEEL_MS {
                0.0
            } else {
                m(martensite::koistinen_marburger_fraction(
                    Temperature::new(tt),
                    Temperature::new(STEEL_MS),
                    KM_ALPHA,
                ))?
                .value()
            };
            Ok((t, f))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    // Diagnostic field: local cooling due to a non-uniform heat-transfer coefficient.
    const W: usize = 192;
    const H: usize = 192;
    let t_view = 40.0;
    let mut field = vec![0.0_f64; W * H];
    for y in 0..H {
        for x in 0..W {
            let u = x as f64 / W as f64;
            let v = y as f64 / H as f64;
            let factor = 1.0
                + 0.45 * (std::f64::consts::TAU * u).sin() * (std::f64::consts::PI * v).cos()
                + 0.25 * (2.0 * std::f64::consts::TAU * v + 1.3 * u).sin();
            let local_tau = m(quench::thermal_time_constant(
                STEEL_VOL_HEAT,
                h * factor.max(0.2),
                Length::new(STEEL_V_OVER_A),
            ))?
            .value();
            let local_t =
                bath.value() + (AUSTENITIZE_T - bath.value()) * (-t_view / local_tau).exp();
            let f = if local_t >= STEEL_MS {
                0.0
            } else {
                m(martensite::koistinen_marburger_fraction(
                    Temperature::new(local_t),
                    Temperature::new(STEEL_MS),
                    KM_ALPHA,
                ))?
                .value()
            };
            field[y * W + x] = f;
        }
    }
    let quench_image = LabImage::false_color(
        "quench_martensite_field",
        "板断面のマルテンサイト体積分率 f_M（無次元、0〜1、局所熱伝達のむら、診断）",
        W,
        H,
        &field,
        (0.0, 1.0),
    )?;

    // Quench checks.
    let t_check = 30.0;
    let value_t = temp_at(t_check);
    let tau_exact = STEEL_VOL_HEAT * STEEL_V_OVER_A / h;
    let expected_t = bath.value() + (AUSTENITIZE_T - bath.value()) * (-t_check / tau_exact).exp();

    // Energy balance with Simpson integration of the surface heat flux.
    let even_steps = steps - (steps % 2);
    let mut integral = 0.0_f64;
    for (i, &temp_i) in path_temp.iter().enumerate().take(even_steps + 1) {
        let w = if i == 0 || i == even_steps {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        integral += w * h * (temp_i - bath.value());
    }
    integral *= dt / 3.0;
    let heat_capacity_per_area = STEEL_VOL_HEAT * STEEL_V_OVER_A;
    let heat_lost = heat_capacity_per_area * (AUSTENITIZE_T - temp);

    // Anneal: relaxation time and RK4 residual stress.
    let tau_r = m(anneal::relaxation_time(
        Time::new(ANNEAL_TAU0),
        ANNEAL_Q,
        r_gas,
        anneal_t,
    ))?
    .value()
        * tau_scale;
    let t_anneal = 900.0;
    let a_steps = 3600usize;
    let a_dt = t_anneal / a_steps as f64;
    let mut sigma = RESIDUAL_STRESS0;
    let mut stress_path = Vec::with_capacity(a_steps + 1);
    stress_path.push(sigma);
    for i in 0..a_steps {
        let k1 = m(anneal::relaxation_rate(
            Pressure::new(sigma),
            Time::new(tau_r),
        ))?;
        let k2 = m(anneal::relaxation_rate(
            Pressure::new(sigma + 0.5 * a_dt * k1),
            Time::new(tau_r),
        ))?;
        let k3 = m(anneal::relaxation_rate(
            Pressure::new(sigma + 0.5 * a_dt * k2),
            Time::new(tau_r),
        ))?;
        let k4 = m(anneal::relaxation_rate(
            Pressure::new(sigma + a_dt * k3),
            Time::new(tau_r),
        ))?;
        sigma += a_dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        let _ = i;
        stress_path.push(sigma);
    }
    let stress_curve: Vec<(f64, f64)> = (0..64)
        .map(|i| {
            let t = t_anneal * i as f64 / 63.0;
            let idx = ((t / a_dt).round() as usize).min(stress_path.len() - 1);
            (t, stress_path[idx])
        })
        .collect();
    let k_rec = m(recrystallization::arrhenius_rate(
        STEEL_REC_K0,
        STEEL_REC_Q,
        r_gas,
        anneal_t,
    ))?;
    let hardness_curve: Vec<(f64, f64)> = (0..64)
        .map(|i| {
            let t = t_anneal * i as f64 / 63.0;
            let x = m(recrystallization::jmak_fraction(
                k_rec,
                STEEL_REC_N,
                Time::new(t),
            ))?;
            let h = m(anneal::hardness(
                Pressure::new(HARDNESS0),
                Pressure::new(HARDNESS_F),
                x,
            ))?;
            Ok((t, h.value()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    // Anneal check values.
    let expected_sigma = RESIDUAL_STRESS0 * (-t_anneal / tau_r).exp();

    // Camera image: warped thin strip after annealing; curvature follows residual stress.
    let ratio = (sigma / RESIDUAL_STRESS0).clamp(0.0, 1.0);
    let neutral = neutral_palette();
    const SW: usize = 120;
    const SH: usize = 84;
    let mut stripe_pixels = vec![0usize; SW * SH];
    let bend = 0.55 * ratio;
    for py in 0..SH {
        for px in 0..SW {
            let x = -1.2 + 2.4 * px as f64 / (SW - 1) as f64;
            let y = 1.2 - 2.4 * py as f64 / (SH - 1) as f64;
            let yc = bend * x * x;
            let half_thick = 0.07;
            let inside = y.abs() <= 1.15 && (y - yc).abs() <= half_thick;
            let shade = if inside {
                let slope = 2.0 * bend * x;
                let inv = 1.0 / (1.0 + slope * slope).sqrt();
                let nx = -slope * inv;
                let ny = inv;
                let light = (-0.35 * nx + 0.94 * ny).max(0.0);
                0.12 + 0.62 * light
            } else {
                0.82 + 0.03 * x
            };
            stripe_pixels[py * SW + px] = palette_index(&neutral, shade);
        }
    }
    let warp_image = camera_image(
        "anneal_warp_strip",
        "焼なまし後の薄板の反り（残留応力に比例する曲率、Camera）",
        SW,
        SH,
        &stripe_pixels,
        &neutral,
    )?;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "quench_temperature",
                "time (s)",
                "temperature (K)",
                temp_curve,
            ),
            Series::new(
                "quench_martensite_fraction",
                "time (s)",
                "martensite fraction f_M (1)",
                fraction_curve,
            ),
            Series::new(
                "anneal_residual_stress",
                "time (s)",
                "residual stress (Pa)",
                stress_curve,
            ),
            Series::new(
                "anneal_hardness",
                "time (s)",
                "hardness (Pa)",
                hardness_curve,
            ),
        ],
        images: vec![quench_image, warp_image],
        checks: vec![
            Check::relative(
                "lumped cooling RK4 vs analytic (K)",
                &["PH-04-036"],
                (
                    Evidence::Analytic,
                    "RK4 of dT/dt = -(T-T∞)/τ vs T∞ + (T_0-T∞)e^(-t/τ) at t = 30 s",
                ),
                value_t,
                expected_t,
                1e-6,
            ),
            Check::relative(
                "quench energy balance sustained heat = surface flux integral (J m^-2)",
                &["PH-04-036"],
                (
                    Evidence::Invariant,
                    "ρ c_p (V/A)(T_0-T_end) vs Simpson integral of h(T-T∞) dt",
                ),
                heat_lost,
                integral,
                1e-6,
            ),
            Check::absolute(
                "residual stress at t = 0 (Pa)",
                &["PH-04-037"],
                (
                    Evidence::Analytic,
                    "exponential relaxation boundary σ_r(0) = σ_0",
                ),
                m(anneal::residual_stress(
                    Pressure::new(RESIDUAL_STRESS0),
                    Time::new(0.0),
                    Time::new(tau_r),
                ))?
                .value(),
                RESIDUAL_STRESS0,
                1e-3,
            ),
            Check::relative(
                "residual stress relaxation RK4 vs analytic (Pa)",
                &["PH-04-037"],
                (
                    Evidence::Analytic,
                    "RK4 of dσ/dt = -σ/τ vs σ_0 e^(-t/τ) at t = 900 s",
                ),
                sigma,
                expected_sigma,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-038 age hardening
// ---------------------------------------------------------------------------

// Al-Cu material values (order of magnitude)
// (Porter & Easterling, Phase Transformations in Metals and Alloys, 2nd ed., 未照合).
const AL_SHEAR_MODULUS: f64 = 26.0e9;
const AL_BURGERS_AH: f64 = 2.8634e-10;
const TAYLOR_M: f64 = 3.06;
const OROWAN_CORE_RADIUS: f64 = 5.0e-10;
const LSW_R0: f64 = 1.0e-9;
const LSW_K: f64 = 1.2e-30;
const PRECIP_K: f64 = 2.0e-6;
const PRECIP_N: f64 = 1.5;
const PRECIP_MAX_VOLUME_FRACTION: f64 = 0.03;
const SOLUTE_INITIAL: f64 = 0.04;

fn age_strength(t: f64, kinetics_scale: f64, strength_scale: f64) -> Result<f64, LabError> {
    let t_eff = Time::new((t * kinetics_scale).max(0.0));
    let fp = m(recrystallization::jmak_fraction(PRECIP_K, PRECIP_N, t_eff))?;
    let f_vol = (PRECIP_MAX_VOLUME_FRACTION * fp.value()).clamp(1.0e-9, 0.999);
    let r = m(age_hardening::lsw_radius(Length::new(LSW_R0), LSW_K, t_eff))?;
    let spacing = m(age_hardening::interparticle_spacing(
        Dimensionless::new(f_vol),
        r,
    ))?;
    let diameter = Length::new(2.0 * r.value());
    let ds = m(age_hardening::orowan_increment(
        TAYLOR_M,
        Pressure::new(AL_SHEAR_MODULUS),
        Length::new(AL_BURGERS_AH),
        spacing,
        diameter,
        Length::new(OROWAN_CORE_RADIUS),
    ))?;
    Ok(ds.value() * strength_scale)
}

fn age_hardening_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let kinetics_scale = p.si_value("continuum.metallurgy.age_hardening_kinetics_scale")?;
    let strength_scale = p.si_value("continuum.metallurgy.age_hardening_strength_scale")?;

    let curve: Vec<(f64, f64)> = (0..64)
        .map(|i| {
            let u = i as f64 / 63.0;
            let t = 10.0_f64.powf(2.0 + 3.0 * u);
            let ds = age_strength(t, kinetics_scale, strength_scale)?;
            Ok((t, ds))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    // Diagnostic field of local strength with a smooth and random microstructural variation.
    const W: usize = 192;
    const H: usize = 192;
    let rng = Rng::new(0x0A6E_0338, 3);
    let t_view = 2.0e4;
    let mut field = vec![0.0_f64; W * H];
    for y in 0..H {
        for x in 0..W {
            let u = x as f64 / W as f64;
            let v = y as f64 / H as f64;
            let smooth = 1.0
                + 0.12 * (std::f64::consts::TAU * u).sin()
                + 0.10 * (std::f64::consts::TAU * v + 0.7).cos();
            let noise = 0.94 + 0.12 * rng.uniform_f64((y * W + x) as u32, 0, 0);
            let local_t = t_view * kinetics_scale * smooth * noise;
            field[y * W + x] =
                age_strength(local_t / kinetics_scale, kinetics_scale, strength_scale)?;
        }
    }
    let lowest = field.iter().copied().fold(f64::INFINITY, f64::min);
    let highest = field.iter().copied().fold(lowest + 1.0, f64::max);
    let diag = LabImage::false_color(
        "age_hardening_strength_field",
        format!(
            "Orowan 強化 Δσ の局所分布（{:.1}〜{:.1} MPa、時効進行のむら、診断）",
            lowest / 1e6,
            highest / 1e6
        ),
        W,
        H,
        &field,
        (lowest, highest),
    )?;

    // Checks.
    // 1) LSW ODE RK4 vs closed form.
    let t_lsw = 1.0e5;
    let lsw_steps = 2000usize;
    let lsw_dt = t_lsw / lsw_steps as f64;
    let mut r_num = LSW_R0;
    for _ in 0..lsw_steps {
        let rate = |r: f64| -> Result<f64, LabError> {
            Ok(m(age_hardening::lsw_rate(Length::new(r), LSW_K))?.value())
        };
        let k1 = rate(r_num)?;
        let k2 = rate(r_num + 0.5 * lsw_dt * k1)?;
        let k3 = rate(r_num + 0.5 * lsw_dt * k2)?;
        let k4 = rate(r_num + lsw_dt * k3)?;
        r_num += lsw_dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let r_expected = (LSW_R0.powi(3) + LSW_K * t_lsw).cbrt();

    // 2) Orowan proportional to 1/λ.
    let spacing = Length::new(1.0e-8);
    let d_p = Length::new(4.0e-9);
    let core = Length::new(OROWAN_CORE_RADIUS);
    let ds1 = m(age_hardening::orowan_increment(
        TAYLOR_M,
        Pressure::new(AL_SHEAR_MODULUS),
        Length::new(AL_BURGERS_AH),
        spacing,
        d_p,
        core,
    ))?
    .value();
    let ds2 = m(age_hardening::orowan_increment(
        TAYLOR_M,
        Pressure::new(AL_SHEAR_MODULUS),
        Length::new(AL_BURGERS_AH),
        Length::new(2.0 * spacing.value()),
        d_p,
        core,
    ))?
    .value();
    let ratio = ds1 / ds2;
    let ds_far = m(age_hardening::orowan_increment(
        TAYLOR_M,
        Pressure::new(AL_SHEAR_MODULUS),
        Length::new(AL_BURGERS_AH),
        Length::new(1.0e12),
        d_p,
        core,
    ))?
    .value();

    // 3) Solute mass conservation.
    let fp_bal = Dimensionless::new(0.8);
    let dissolved = m(age_hardening::dissolved_solute(
        SOLUTE_INITIAL,
        fp_bal,
        SOLUTE_INITIAL,
    ))?;
    let total = dissolved + 0.8 * SOLUTE_INITIAL;

    // 4) JMAK ODE for precipitation vs analytic.
    let t_precip = 1.0e4;
    let p_steps = 40000usize;
    let p_dt = t_precip / p_steps as f64;
    let mut x_num = 0.0_f64;
    for i in 0..p_steps {
        let t0 = i as f64 * p_dt;
        let tm = t0 + 0.5 * p_dt;
        let t1 = t0 + p_dt;
        let f = |t: f64| -> Result<f64, LabError> {
            Ok(m(recrystallization::jmak_rate(
                PRECIP_K,
                PRECIP_N,
                Time::new(t),
            ))?
            .value())
        };
        let k1 = f(t0)?;
        let k4 = f(t1)?;
        let km = f(tm)?;
        x_num += p_dt / 6.0 * (k1 + 4.0 * km + k4);
    }
    let x_expected = 1.0 - (-PRECIP_K * t_precip.powf(PRECIP_N)).exp();

    Ok(LabOutput {
        series: vec![Series::new(
            "age_hardening_curve",
            "aging time (s)",
            "yield strength increment Δσ (Pa)",
            curve,
        )],
        images: vec![diag],
        checks: vec![
            Check::relative(
                "LSW radius RK4 vs analytic (m)",
                &["PH-04-038"],
                (
                    Evidence::Analytic,
                    "RK4 of dr/dt = K/(3r²) vs (r_0³ + K t)^(1/3)",
                ),
                r_num,
                r_expected,
                1e-8,
            ),
            Check::relative(
                "Orowan spacing scaling Δσ(λ)/Δσ(2λ) (1)",
                &["PH-04-038"],
                (Evidence::Analytic, "Δσ ∝ 1/λ at fixed particle size"),
                ratio,
                2.0,
                1e-12,
            ),
            Check::absolute(
                "Orowan λ→∞ limit (Pa)",
                &["PH-04-038"],
                (Evidence::Analytic, "Δσ → 0 as λ → ∞"),
                ds_far,
                0.0,
                1e-10,
            ),
            Check::absolute(
                "dissolved + precipitated solute mass balance (1)",
                &["PH-04-038"],
                (Evidence::Invariant, "c_dissolved + f_p c_precip = c_0"),
                total,
                SOLUTE_INITIAL,
                1e-15,
            ),
            Check::relative(
                "precipitation fraction ODE vs JMAK (1)",
                &["PH-04-038"],
                (
                    Evidence::Analytic,
                    "RK4 of JMAK rate equation vs 1-exp(-k t^n)",
                ),
                x_num,
                x_expected,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-039 martensite + PH-04-040 shape memory
// ---------------------------------------------------------------------------

// Steel lattice parameters (Christian, The Theory of Transformations in Metals and
// Alloys, 2nd ed., 未照合): fcc austenite a = 0.362 nm, bct martensite a = 0.287 nm, c = 0.304 nm.
const STEEL_A_FCC: f64 = 0.362e-9;
const STEEL_A_BCT: f64 = 0.287e-9;
const STEEL_C_BCT: f64 = 0.304e-9;
// NiTi shape-memory transformation temperatures and strain
// (Otsuka & Wayman, Shape Memory Materials, 1998, 未照合).
const NITI_AS: f64 = 338.15;
const NITI_AF: f64 = 358.15;
const NITI_STRAIN: f64 = 0.06;

fn martensite_memory(p: &ParamSet) -> Result<LabOutput, LabError> {
    let ms_shift = p.si_value("continuum.metallurgy.martensite_ms_shift")?;
    let transition_shift = p.si_value("continuum.metallurgy.shape_memory_transition_shift")?;
    let strain_scale = p.si_value("continuum.metallurgy.shape_memory_recovery_strain_scale")?;
    let ms = STEEL_MS + ms_shift;
    let a_s = NITI_AS + transition_shift;
    let a_f = NITI_AF + transition_shift;
    let eps_tr = Dimensionless::new(NITI_STRAIN * strain_scale);

    let martensite_curve: Vec<(f64, f64)> = (0..60)
        .map(|i| {
            let t = 250.0 + 400.0 * i as f64 / 59.0;
            let f = m(martensite::koistinen_marburger_fraction(
                Temperature::new(t),
                Temperature::new(ms),
                KM_ALPHA,
            ))?;
            Ok((t, f.value()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    let memory_curve: Vec<(f64, f64)> = (0..60)
        .map(|i| {
            let t = 300.0 + 100.0 * i as f64 / 59.0;
            let xi = m(shape_memory::reverse_fraction(
                Temperature::new(t),
                Temperature::new(a_s),
                Temperature::new(a_f),
            ))?;
            let res = m(shape_memory::residual_strain(eps_tr, xi))?;
            Ok((t, res.value()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    // Microstructure camera image: martensite needle bands in polycrystal grains.
    const W: usize = 192;
    const H: usize = 192;
    let metal = metal_palette();
    let f_room = m(martensite::koistinen_marburger_fraction(
        Temperature::new(293.15),
        Temperature::new(ms),
        KM_ALPHA,
    ))?
    .value();
    let rng = Rng::new(0x04A7_0338, 7);
    let n_grains = 20usize;
    let mut gx = Vec::with_capacity(n_grains);
    let mut gy = Vec::with_capacity(n_grains);
    let mut ga = Vec::with_capacity(n_grains);
    for i in 0..n_grains {
        let u = i as u32;
        gx.push(rng.uniform_f64(u, 0, 0));
        gy.push(rng.uniform_f64(u, 0, 1));
        ga.push(rng.uniform_f64(u, 0, 2) * std::f64::consts::PI);
    }
    let mut micro_pixels = vec![0usize; W * H];
    for y in 0..H {
        for x in 0..W {
            let fx = (x as f64 + 0.5) / W as f64;
            let fy = (y as f64 + 0.5) / H as f64;
            let mut best = f64::INFINITY;
            let mut bi = 0usize;
            for i in 0..n_grains {
                let dx = fx - gx[i];
                let dy = fy - gy[i];
                let d2 = dx * dx + dy * dy;
                if d2 < best {
                    best = d2;
                    bi = i;
                }
            }
            let ca = ga[bi].cos();
            let sa = ga[bi].sin();
            let local = (x as f64 - gx[bi] * W as f64) * ca + (y as f64 - gy[bi] * H as f64) * sa;
            let band = (local / 7.0).rem_euclid(1.0);
            let is_martensite = band < f_room;
            let micro = 0.03 * ((x as f64) * 0.27 + (y as f64) * 0.41 + bi as f64).sin();
            let shade = if is_martensite {
                0.62 + micro
            } else {
                0.38 + micro
            };
            micro_pixels[y * W + x] = palette_index(&metal, shade);
        }
    }
    let micro_image = camera_image(
        "martensite_microstructure",
        "焼入れ鋼の針状マルテンサイト組織（方位の異なる針状板と残留オーステナイト、Camera）",
        W,
        H,
        &micro_pixels,
        &metal,
    )?;

    // Camera image: shape-memory strip at T = midpoint of A_s and A_f.
    let t_view_memory = 0.5 * (NITI_AS + NITI_AF);
    let xi_view = m(shape_memory::reverse_fraction(
        Temperature::new(t_view_memory),
        Temperature::new(a_s),
        Temperature::new(a_f),
    ))?;
    let residual_view = m(shape_memory::residual_strain(eps_tr, xi_view))?;
    let neutral = neutral_palette();
    const SW: usize = 112;
    const SH: usize = 112;
    let mut strip_pixels = vec![0usize; SW * SH];
    let bend = 14.0 * residual_view.value();
    for py in 0..SH {
        for px in 0..SW {
            let x = -1.2 + 2.4 * px as f64 / (SW - 1) as f64;
            let y = 1.2 - 2.4 * py as f64 / (SH - 1) as f64;
            let yc = bend * x * x;
            let half_thick = 0.09;
            let inside = y.abs() <= 1.2 && (y - yc).abs() <= half_thick;
            let shade = if inside {
                0.35 + 0.35 * ((y - yc) / half_thick).cos()
            } else {
                0.80 + 0.04 * x
            };
            strip_pixels[py * SW + px] = palette_index(&neutral, shade);
        }
    }
    let strip_image = camera_image(
        "shape_memory_strip",
        format!(
            "加熱中の形状記憶合金の帯（残留ひずみ {:.4}、温度 {:.1} K、Camera）",
            residual_view.value(),
            t_view_memory
        )
        .as_str(),
        SW,
        SH,
        &strip_pixels,
        &neutral,
    )?;

    // Checks for PH-04-039.
    let t_target = 293.15_f64;
    let k_steps = 4000usize;
    let h = (t_target - ms) / k_steps as f64;
    let mut f_num = 0.0_f64;
    for _ in 0..k_steps {
        let rhs = |f: f64| -KM_ALPHA * (1.0 - f);
        let k1 = rhs(f_num);
        let k2 = rhs(f_num + 0.5 * h * k1);
        let k3 = rhs(f_num + 0.5 * h * k2);
        let k4 = rhs(f_num + h * k3);
        f_num += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let f_expected = if t_target >= ms {
        0.0
    } else {
        1.0 - (-KM_ALPHA * (ms - t_target)).exp()
    };
    let stretches = m(martensite::bain_stretches(
        Length::new(STEEL_A_FCC),
        Length::new(STEEL_A_BCT),
        Length::new(STEEL_C_BCT),
    ))?;
    let f_matrix = m(martensite::transformation_deformation_gradient(
        Dimensionless::new(1.0),
        stretches,
    ))?;
    let det_f = martensite::determinant(&f_matrix);
    let volume_ratio = 2.0 * STEEL_A_BCT * STEEL_A_BCT * STEEL_C_BCT / STEEL_A_FCC.powi(3);
    let f_at_ms = m(martensite::koistinen_marburger_fraction(
        Temperature::new(ms),
        Temperature::new(ms),
        KM_ALPHA,
    ))?;

    // Checks for PH-04-040.
    let xi_s = m(shape_memory::reverse_fraction(
        Temperature::new(a_s),
        Temperature::new(a_s),
        Temperature::new(a_f),
    ))?;
    let xi_f = m(shape_memory::reverse_fraction(
        Temperature::new(a_f),
        Temperature::new(a_s),
        Temperature::new(a_f),
    ))?;
    let xi_mid = m(shape_memory::reverse_fraction(
        Temperature::new(0.5 * (a_s + a_f)),
        Temperature::new(a_s),
        Temperature::new(a_f),
    ))?;
    let residual_as = m(shape_memory::residual_strain(eps_tr, xi_s))?;
    let mut martensite_monotonic_violation = 0.0_f64;
    for w in martensite_curve.windows(2) {
        martensite_monotonic_violation += (w[1].1 - w[0].1).max(0.0);
    }
    let mut reverse_monotonic_violation = 0.0_f64;
    for i in 0..=50usize {
        let t0 = a_s + (a_f - a_s) * i as f64 / 50.0;
        let t1 = a_s + (a_f - a_s) * (i + 1) as f64 / 50.0;
        let x0 = m(shape_memory::reverse_fraction(
            Temperature::new(t0),
            Temperature::new(a_s),
            Temperature::new(a_f),
        ))?
        .value();
        let x1 = m(shape_memory::reverse_fraction(
            Temperature::new(t1),
            Temperature::new(a_s),
            Temperature::new(a_f),
        ))?
        .value();
        reverse_monotonic_violation += (x0 - x1).max(0.0);
    }

    Ok(LabOutput {
        series: vec![
            Series::new(
                "martensite_fraction",
                "temperature (K)",
                "martensite fraction f_M (1)",
                martensite_curve,
            ),
            Series::new(
                "shape_memory_residual_strain",
                "temperature (K)",
                "residual strain (1)",
                memory_curve,
            ),
        ],
        images: vec![micro_image, strip_image],
        checks: vec![
            Check::relative(
                "Koistinen–Marburger cooling ODE vs closed form (1)",
                &["PH-04-039"],
                (
                    Evidence::Analytic,
                    "RK4 of df/dT = -α(1-f) from M_s to 293.15 K vs 1-exp(-α(M_s-T))",
                ),
                f_num,
                f_expected,
                1e-8,
            ),
            Check::relative(
                "Bain transformation volume ratio det F (1)",
                &["PH-04-039"],
                (
                    Evidence::Analytic,
                    "det F at f_M = 1 equals 2 a_bct² c_bct / a_fcc³",
                ),
                det_f,
                volume_ratio,
                1e-12,
            ),
            Check::absolute(
                "martensite fraction monotonicity violation (1)",
                &["PH-04-039"],
                (
                    Evidence::Invariant,
                    "f_M is non-increasing as temperature rises",
                ),
                martensite_monotonic_violation,
                0.0,
                0.0,
            ),
            Check::absolute(
                "martensite fraction at T = M_s (1)",
                &["PH-04-039"],
                (
                    Evidence::Analytic,
                    "Koistinen–Marburger boundary f_M(M_s) = 0",
                ),
                f_at_ms.value(),
                0.0,
                1e-15,
            ),
            Check::absolute(
                "reverse fraction at A_s (1)",
                &["PH-04-040"],
                (Evidence::Analytic, "boundary definition ξ(A_s) = 0"),
                xi_s.value(),
                0.0,
                1e-15,
            ),
            Check::absolute(
                "reverse fraction at A_f (1)",
                &["PH-04-040"],
                (Evidence::Analytic, "boundary definition ξ(A_f) = 1"),
                xi_f.value(),
                1.0,
                1e-15,
            ),
            Check::absolute(
                "reverse fraction at midpoint (1)",
                &["PH-04-040"],
                (
                    Evidence::Analytic,
                    "cosine interpolation is symmetric about (A_s+A_f)/2",
                ),
                xi_mid.value(),
                0.5,
                1e-15,
            ),
            Check::absolute(
                "reverse fraction monotonicity violation (1)",
                &["PH-04-040"],
                (
                    Evidence::Invariant,
                    "ξ(T) is non-decreasing between A_s and A_f",
                ),
                reverse_monotonic_violation,
                0.0,
                0.0,
            ),
            Check::relative(
                "residual strain upper bound at T = A_s (1)",
                &["PH-04-040"],
                (
                    Evidence::Invariant,
                    "ε_res = ε_tr (1-ξ) reaches ε_tr at ξ = 0 and never exceeds it",
                ),
                residual_as.value(),
                eps_tr.value(),
                1e-15,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-04-041 superelasticity
// ---------------------------------------------------------------------------

// Cured natural rubber shear modulus, order 0.5 MPa
// (Treloar, The Physics of Rubber Elasticity, 3rd ed., 未照合).
const RUBBER_MU: f64 = 0.5e6;
const APPLIED_NOMINAL_STRESS: f64 = 0.8e6;

fn superelasticity(p: &ParamSet) -> Result<LabOutput, LabError> {
    let stiffness_scale = p.si_value("continuum.metallurgy.hyperelastic_stiffness_scale")?;
    let mu = Pressure::new(RUBBER_MU * stiffness_scale);

    let curve: Vec<(f64, f64)> = (0..60)
        .map(|i| {
            let lambda = 1.0 + 1.5 * i as f64 / 59.0;
            let stress = m(hyperelasticity::neo_hookean_nominal_stress(
                mu,
                Dimensionless::new(lambda),
            ))?;
            Ok((lambda, stress.value()))
        })
        .collect::<Result<Vec<_>, LabError>>()?;

    let lambda_load = m(hyperelasticity::solve_uniaxial_stretch(
        mu,
        Pressure::new(APPLIED_NOMINAL_STRESS),
        1e-12,
    ))?;

    // Camera image: incompressible rubber strip stretched by a dead load.
    let neutral = neutral_palette();
    const SW: usize = 120;
    const SH: usize = 72;
    let mut strip_pixels = vec![0usize; SW * SH];
    let half_length = 0.26 * lambda_load.value();
    let half_width = 0.15 / lambda_load.value().sqrt();
    for py in 0..SH {
        for px in 0..SW {
            let x = -1.2 + 2.4 * px as f64 / (SW - 1) as f64;
            let y = 1.0 - 2.0 * py as f64 / (SH - 1) as f64;
            let inside = x.abs() <= half_length && y.abs() <= half_width;
            let shade = if inside {
                let edge = (y / half_width).abs();
                0.10 + 0.35 * (1.0 - edge * edge) + 0.10 * (y / half_width)
            } else {
                0.84 + 0.03 * x
            };
            strip_pixels[py * SW + px] = palette_index(&neutral, shade);
        }
    }
    let strip_image = camera_image(
        "stretched_rubber_strip",
        format!(
            "一定荷重で伸ばされた非圧縮ゴム帯（伸長比 λ = {:.3}、幅は λ^(-1/2)、Camera）",
            lambda_load.value()
        )
        .as_str(),
        SW,
        SH,
        &strip_pixels,
        &neutral,
    )?;

    // Checks.
    // 1) Work-energy: Simpson integral of P dλ vs W(λmax)-W(1).
    let lambda_max = 2.0_f64;
    let n_simpson = 400usize;
    let h = (lambda_max - 1.0) / n_simpson as f64;
    let mut work = 0.0_f64;
    for i in 0..=n_simpson {
        let lam = 1.0 + i as f64 * h;
        let p = m(hyperelasticity::neo_hookean_nominal_stress(
            mu,
            Dimensionless::new(lam),
        ))?
        .value();
        let w = if i == 0 || i == n_simpson {
            1.0
        } else if i % 2 == 1 {
            4.0
        } else {
            2.0
        };
        work += w * p;
    }
    work *= h / 3.0;
    let mu_v = mu.value();
    let energy_expected = 0.5 * mu_v * (lambda_max * lambda_max + 2.0 / lambda_max - 3.0);

    // 2) Small-strain slope -> 3 μ.
    let eps = 1.0e-5;
    let p_plus = m(hyperelasticity::neo_hookean_nominal_stress(
        mu,
        Dimensionless::new(1.0 + eps),
    ))?
    .value();
    let p_minus = m(hyperelasticity::neo_hookean_nominal_stress(
        mu,
        Dimensionless::new(1.0 - eps),
    ))?
    .value();
    let slope = (p_plus - p_minus) / (2.0 * eps);
    let expected_slope = 3.0 * mu_v;

    // 3) Residual stretch after unloading.
    let lambda_unloaded = m(hyperelasticity::solve_uniaxial_stretch(
        mu,
        Pressure::new(0.0),
        1e-12,
    ))?;
    let residual = lambda_unloaded.value() - 1.0;

    Ok(LabOutput {
        series: vec![Series::new(
            "neo_hookean_uniaxial",
            "stretch λ (1)",
            "nominal stress P (Pa)",
            curve,
        )],
        images: vec![strip_image],
        checks: vec![
            Check::relative(
                "work-energy ∫P dλ vs W(λmax)-W(1) (J m^-3)",
                &["PH-04-041"],
                (
                    Evidence::Invariant,
                    "Simpson integral of P(λ) equals the Neo-Hookean energy difference",
                ),
                work,
                energy_expected,
                1e-8,
            ),
            Check::relative(
                "small-strain modulus dP/dλ at λ=1 (Pa)",
                &["PH-04-041"],
                (
                    Evidence::Analytic,
                    "central difference slope equals E = 3 μ for incompressible Neo-Hookean",
                ),
                slope,
                expected_slope,
                1e-6,
            ),
            Check::absolute(
                "residual stretch after unloading λ-1 (1)",
                &["PH-04-041"],
                (
                    Evidence::Invariant,
                    "hyperelastic unloading at zero stress returns to λ = 1",
                ),
                residual,
                0.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}
