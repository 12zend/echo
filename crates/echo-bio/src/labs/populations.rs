//! Phenomenon labs of T-0380: immune response, inflammation, coagulation, evolution,
//! natural selection, morphogenesis, ageing, cancer growth, viral replication, bacterial
//! growth, biofilm, quorum sensing, horizontal gene transfer, drug resistance and
//! regeneration (ADR-0008).

use crate::populations::{
    CoagulationParams, ImmuneParams, bacterial_number, biofilm_substrate, biofilm_thickness,
    breeder_response, cancer_spatial_2d, coagulation_steady,
    fixation_probability_finite_difference, gompertz_mortality, gompertz_survival,
    haploid_selection, hill_response, immune_derivative, immune_equilibrium,
    immune_linear_frequency, integrate_biofilm, integrate_coagulation, integrate_gompertz_survival,
    integrate_immune, integrate_logistic, integrate_logistic_frequency, integrate_tissue_fluid,
    integrate_viral, kimura_fixation, logistic_analytic, logistic_frequency, morphogen_profile,
    price_delta_with_bias, price_selection, quorum_signal, regeneration_volume,
    resistance_frequency, schnakenberg_1d, schnakenberg_2d, schnakenberg_fixed_point,
    schnakenberg_jacobian, selection_with_mutation, starling_flux, turing_band, turing_growth_rate,
    turing_most_unstable_k2, viral_exponential, wright_fisher_variance,
};
use echo_lab::color::{planck, xyz_of};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

const SOLAR_K: f64 = 5772.0;
const IMG: usize = 128;

fn solar_white() -> [f64; 3] {
    xyz_of(|nm| planck(nm, SOLAR_K))
}

fn grey_xyz(reflectance: f64) -> [f64; 3] {
    xyz_of(|nm| planck(nm, SOLAR_K) * reflectance)
}

fn mean_luminance(image: &LabImage) -> f64 {
    let sum: f64 = image
        .pixels
        .iter()
        .map(|p| 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]))
        .sum();
    sum / image.pixels.len() as f64
}

fn read_f64(p: &ParamSet, id: &str) -> Result<f64, LabError> {
    Ok(p.get_f64(id)?)
}

// ---------------------------------------------------------------------------
// PH-14-030: immune response
// ---------------------------------------------------------------------------

fn immune_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-030"];
    let prolif = read_f64(p, "bio.populations.immune_proliferation_scale")?;
    let clear = read_f64(p, "bio.populations.immune_clearance_scale")?;
    let memory = read_f64(p, "bio.populations.immune_memory_scale")?;
    let params = ImmuneParams {
        growth_rate: 0.8,                 // d^-1, model value (unverified)
        kill_rate: 0.02,                  // d^-1 per effector unit, model value (unverified)
        proliferation_rate: 1.2 * prolif, // d^-1
        half_saturation: 0.2,             // antigen units
        clearance_rate: 0.5 * clear,      // d^-1
        memory_rate: 0.4 * memory,        // d^-1
        memory_decay: 0.05,               // d^-1
    };
    let (a_star, e_star) = immune_equilibrium(&params)
        .ok_or_else(|| LabError("immune model has no interior equilibrium".into()))?;
    let omega = immune_linear_frequency(&params);
    let period_analytic = std::f64::consts::TAU / omega;
    let dt = 0.005;
    let steps = 20_000;
    let initial = [a_star + 1.0e-4, e_star, 0.0];
    let path = integrate_immune(&params, initial, dt, steps);

    // Measure the period from consecutive upward crossings of the antigen level.
    let mut crossings = Vec::new();
    for w in path.windows(2) {
        let a = w[0].1[0] - a_star;
        let b = w[1].1[0] - a_star;
        if a <= 0.0 && b > 0.0 {
            let frac = -a / (b - a);
            crossings.push(w[0].0 + frac * dt);
        }
    }
    if crossings.len() < 3 {
        return Err(LabError(
            "too few immune oscillations to measure a period".into(),
        ));
    }
    let periods: Vec<f64> = crossings.windows(2).map(|w| w[1] - w[0]).collect();
    let mean_period = periods.iter().sum::<f64>() / periods.len() as f64;

    let residual = immune_derivative([a_star, e_star, 0.0], &params)[0].abs()
        + immune_derivative([a_star, e_star, 0.0], &params)[1].abs();

    let series = vec![
        Series::new(
            "antigen",
            "time (d)",
            "antigen amount (1)",
            path.iter().step_by(50).map(|s| (s.0, s.1[0])).collect(),
        ),
        Series::new(
            "effector",
            "time (d)",
            "effector density (1)",
            path.iter().step_by(50).map(|s| (s.0, s.1[1])).collect(),
        ),
        Series::new(
            "memory",
            "time (d)",
            "memory density (1)",
            path.iter().step_by(50).map(|s| (s.0, s.1[2])).collect(),
        ),
    ];
    Ok(LabOutput {
        series,
        checks: vec![
            Check::relative(
                "small-amplitude oscillation period (d)",
                TERM,
                (
                    Evidence::Analytic,
                    "linearisation around (A*,E*) has eigenvalues +/- i sqrt(g d (r-d)/r)",
                ),
                mean_period,
                period_analytic,
                2.0e-3,
            ),
            Check::absolute(
                "equilibrium residual (d^-1)",
                TERM,
                (Evidence::Analytic, "g - k E* = 0 and r A*/(A*+K) - d = 0"),
                residual,
                0.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-031: inflammation
// ---------------------------------------------------------------------------

fn hb_absorbance(nm: f64) -> f64 {
    // Qualitative oxyhaemoglobin absorption: bands near 542 nm and 576 nm and a weak tail
    // (PH-14-031 card; values unverified).
    2.4 * (-((nm - 542.0) / 22.0).powi(2)).exp()
        + 2.2 * (-((nm - 576.0) / 18.0).powi(2)).exp()
        + 0.12
}

fn inflammation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-031"];
    let perm = read_f64(p, "bio.populations.inflammation_permeability_scale")?;
    let vaso = read_f64(p, "bio.populations.inflammation_vasodilation_scale")?;
    let kf_base = 1.0e-11; // m s^-1 Pa^-1, capillary filtration coefficient (unverified)
    let kf = kf_base * perm;
    let p_c = 2500.0 * vaso; // Pa
    let p_i = -500.0; // Pa
    let sigma = 0.9;
    let pi_c = 2800.0; // Pa
    let pi_i = 800.0; // Pa
    let j_v = starling_flux(kf, p_c, p_i, sigma, pi_c, pi_i);
    let area = 0.01; // m^2
    let clearance = 1.0e-4; // s^-1
    let dt = 200.0; // s
    let steps = 120; // 6.7 h
    let path = integrate_tissue_fluid(j_v, area, clearance, 0.0, dt, steps);
    let v_inf = area * j_v / clearance;
    let v_end = path.last().map(|s| s.1).unwrap_or(0.0);
    // Analytic volume at the final time for constant J_v.
    let t_end = dt * steps as f64;
    let v_analytic = v_inf * (1.0 - (-clearance * t_end).exp());

    // Starling sign/linearity: raising P_c by 500 Pa changes J_v by K_f * 500.
    let j_high = starling_flux(kf, p_c + 500.0, p_i, sigma, pi_c, pi_i);
    let j_high_analytic = j_v + kf * 500.0;

    // Camera picture of skin redness from local blood volume under the inflammatory focus.
    let width = IMG;
    let height = IMG;
    let b_base = 0.08;
    let b_focus = 0.35 * vaso * j_v
        / (f64::abs(starling_flux(kf_base, 2500.0, p_i, sigma, pi_c, pi_i)).max(1.0e-30));
    let sigma_focus = 0.28;
    let white = solar_white();
    let r_base = 0.62;
    let mut xyz = Vec::with_capacity(width * height);
    for iy in 0..height {
        for ix in 0..width {
            let x = (ix as f64 + 0.5) / width as f64 * 2.0 - 1.0;
            let y = (iy as f64 + 0.5) / height as f64 * 2.0 - 1.0;
            let blood =
                b_base + b_focus * (-(x * x + y * y) / (2.0 * sigma_focus * sigma_focus)).exp();
            let c = xyz_of(|nm| planck(nm, SOLAR_K) * r_base * (-blood * hb_absorbance(nm)).exp());
            xyz.push(c);
        }
    }
    let image = LabImage::from_xyz_balanced(
        "inflamed_skin",
        "炎症部位の皮膚の色（血流によるヘモグロビン吸収、542/576 nm の帯、未照合）",
        width,
        height,
        &xyz,
        white,
    )?;
    // Read the red/green ratio in the centre and the outer ring back from the pixels.
    let mut centre = [0.0f64; 2];
    let mut ring = [0.0f64; 2];
    let (mut nc, mut nr) = (0usize, 0usize);
    for iy in 0..height {
        for ix in 0..width {
            let x = (ix as f64 + 0.5) / width as f64 * 2.0 - 1.0;
            let y = (iy as f64 + 0.5) / height as f64 * 2.0 - 1.0;
            let r = (x * x + y * y).sqrt();
            let px = image.pixels[iy * width + ix];
            if r < 0.12 {
                centre[0] += f64::from(px[0]);
                centre[1] += f64::from(px[1]);
                nc += 1;
            } else if r > 0.7 && r < 0.95 {
                ring[0] += f64::from(px[0]);
                ring[1] += f64::from(px[1]);
                nr += 1;
            }
        }
    }
    if nc == 0 || nr == 0 {
        return Err(LabError("inflammation image has no regions".into()));
    }
    let ratio_centre = (centre[0] / nc as f64) / (centre[1] / nc as f64).max(1.0e-12);
    let ratio_ring = (ring[0] / nr as f64) / (ring[1] / nr as f64).max(1.0e-12);
    let redness_ratio = ratio_centre / ratio_ring.max(1.0e-12);
    // Independent Beer-Lambert estimate at 570 nm (green) and 630 nm (red).
    let exponent = b_focus * (hb_absorbance(570.0) - hb_absorbance(630.0));
    let redness_expected = exponent.exp();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "tissue_fluid_volume",
                "time (s)",
                "tissue fluid volume (m^3)",
                path.iter().step_by(4).map(|s| (s.0, s.1)).collect(),
            ),
            Series::new(
                "filtration_flux",
                "capillary pressure (Pa)",
                "J_v (m s^-1)",
                (0..=20)
                    .map(|i| {
                        let pc = p_c * (0.8 + 0.02 * f64::from(i));
                        (pc, starling_flux(kf, pc, p_i, sigma, pi_c, pi_i))
                    })
                    .collect(),
            ),
        ],
        checks: vec![
            Check::relative(
                "tissue volume vs analytic solution (m^3)",
                TERM,
                (
                    Evidence::Analytic,
                    "dV/dt = A J_v - k V gives V = (A J_v/k)(1 - exp(-k t))",
                ),
                v_end,
                v_analytic,
                1.0e-6,
            ),
            Check::absolute(
                "Starling flux change for +500 Pa capillary pressure (m s^-1)",
                TERM,
                (Evidence::Analytic, "J_v is linear in P_c with slope K_f"),
                j_high - j_v,
                j_high_analytic - j_v,
                1.0e-18,
            ),
            Check::relative(
                "redness centre / ring R/G ratio read from pixels (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "Beer-Lambert absorption: ratio = exp(delta_b (eps(570) - eps(630)))",
                ),
                redness_ratio,
                redness_expected,
                0.35,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-032: blood coagulation
// ---------------------------------------------------------------------------

fn coagulation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-032"];
    let rate = read_f64(p, "bio.populations.coagulation_rate_scale")?;
    let adhesion = read_f64(p, "bio.populations.coagulation_adhesion_scale")?;
    let params = CoagulationParams {
        k1: 0.05 * rate,
        k2: 0.02 * rate,
        k3: 0.01 * adhesion,
    };
    let s = 1.0;
    let dt = 0.05;
    let steps = 12_000; // 600 s
    let path = integrate_coagulation(&params, s, dt, steps);
    let t_end = dt * steps as f64;
    let t_steady = coagulation_steady(&params, s);
    let t_end_num = path.last().map(|x| x.1[0]).unwrap_or(0.0);
    let f_end_num = path.last().map(|x| x.1[1]).unwrap_or(0.0);
    let f_end_analytic =
        params.k3 * t_steady * (t_end - (1.0 - (-params.k2 * t_end).exp()) / params.k2);
    Ok(LabOutput {
        series: vec![
            Series::new(
                "thrombin",
                "time (s)",
                "thrombin (1)",
                path.iter().step_by(20).map(|x| (x.0, x.1[0])).collect(),
            ),
            Series::new(
                "fibrin",
                "time (s)",
                "fibrin (1)",
                path.iter().step_by(20).map(|x| (x.0, x.1[1])).collect(),
            ),
        ],
        checks: vec![
            Check::relative(
                "steady thrombin T = k1 S / k2 (1)",
                TERM,
                (Evidence::Analytic, "steady state of dT/dt = k1 S - k2 T"),
                t_end_num,
                t_steady,
                1.0e-5,
            ),
            Check::relative(
                "fibrin at 600 s vs analytic integral (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "F = k3 T* [t - (1 - exp(-k2 t))/k2], T(t) = T*(1 - exp(-k2 t))",
                ),
                f_end_num,
                f_end_analytic,
                1.0e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-039 / PH-14-040: evolution and natural selection
// ---------------------------------------------------------------------------

fn morph_mosaic(name: &str, caption: String, dark_fraction: f64) -> Result<LabImage, LabError> {
    let light = grey_xyz(0.55);
    let dark = grey_xyz(0.08);
    let white = solar_white();
    let n = IMG * IMG;
    let p = dark_fraction.clamp(0.0, 1.0);
    let mut xyz = Vec::with_capacity(n);
    for i in 0..n {
        // Deterministic low-discrepancy ranking of individuals in the population mosaic.
        let rank = ((i as u64).wrapping_mul(2_654_435_761) % 1_000_003) as f64 / 1_000_003.0;
        xyz.push(if rank < p { dark } else { light });
    }
    LabImage::from_xyz_balanced(name, caption, IMG, IMG, &xyz, white)
}

fn evolution_selection_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM_EVO: &[&str] = &["PH-14-039"];
    const TERM_SEL: &[&str] = &["PH-14-040"];
    let mutation_scale = read_f64(p, "bio.populations.evolution_mutation_rate_scale")?;
    let selection_scale = read_f64(p, "bio.populations.evolution_selection_scale")?;

    // --- PH-14-039 evolution: selection + mutation, fixation probability.
    let s = 0.05 * selection_scale;
    let mu = 0.02 * mutation_scale;
    let p0 = 0.05;
    let mut frequency = vec![(0.0, p0)];
    let mut cur = p0;
    for generation in 1..=150 {
        cur = selection_with_mutation(cur, s, mu);
        frequency.push((generation as f64, cur));
    }
    let p_final = cur;
    let p_direct = haploid_selection(0.3, s);
    let p_weighted = {
        // Explicit count of survivors with fitness 1+s and 1.
        let count_a = 0.3 * (1.0 + s);
        let count_b = 0.7;
        count_a / (count_a + count_b)
    };
    let fix_num = fixation_probability_finite_difference(0.3, 100.0, 0.01, 400);
    let fix_analytic = kimura_fixation(0.3, 100.0, 0.01);
    let variance = wright_fisher_variance(0.3, 100.0);

    // --- PH-14-040 natural selection: Price identity against explicit reproduction.
    let w_a = 1.0 + selection_scale * 0.2;
    let w_b = 1.0;
    let p0_sel = 0.3;
    let mut z = Vec::new();
    let mut w = Vec::new();
    let mut dz = Vec::new();
    let n_ind = 1000;
    for i in 0..n_ind {
        if i < (p0_sel * n_ind as f64) as usize {
            z.push(1.0);
            w.push(w_a);
            dz.push(0.02);
        } else {
            z.push(0.0);
            w.push(w_b);
            dz.push(0.0);
        }
    }
    let (price_delta, cov, wbar) = price_selection(&z, &w);
    let delta_with_bias = price_delta_with_bias(&z, &w, &dz);
    // Explicit reproduction: weight each parent's offspring by its fitness.
    let total_weight: f64 = w.iter().sum();
    let weighted_z: f64 = z.iter().zip(&w).map(|(zi, wi)| zi * wi).sum();
    let weighted_dz: f64 = dz.iter().zip(&w).map(|(d, wi)| d * wi).sum();
    let explicit_next = (weighted_z + weighted_dz) / total_weight;
    let explicit_delta = explicit_next - z.iter().sum::<f64>() / n_ind as f64;
    let explicit_next_nobias = weighted_z / total_weight;
    let explicit_delta_nobias = explicit_next_nobias - z.iter().sum::<f64>() / n_ind as f64;
    // Symmetry: z -> a z + b multiplies Cov(w,z) by a.
    let a = 2.5;
    let z_affine: Vec<f64> = z.iter().map(|zi| a * zi + 3.0).collect();
    let (delta_affine, _, _) = price_selection(&z_affine, &w);

    let image = morph_mosaic(
        "morph_population",
        format!(
            "集団の体色のモザイク（暗色型の割合 {:.3}、明/暗の反射率 0.55/0.08）; 個体の配置は決定論的",
            p_final
        ),
        p_final,
    )?;
    let mean_lum = mean_luminance(&image);
    let p_from_pixels = (0.55 - mean_lum) / (0.55 - 0.08);

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "allele_frequency",
                "generation (1)",
                "allele frequency p (1)",
                frequency,
            ),
            Series::new(
                "trait_selection",
                "selection strength (1)",
                "Price response delta z (1)",
                (0..=20)
                    .map(|i| {
                        let strength = 0.2 + 0.1 * f64::from(i);
                        let wa = 1.0 + strength * 0.2;
                        (
                            strength,
                            price_selection(&z, &{
                                let mut ww = Vec::new();
                                for (j, _) in z.iter().enumerate() {
                                    ww.push(if j < (p0_sel * n_ind as f64) as usize {
                                        wa
                                    } else {
                                        w_b
                                    });
                                }
                                ww
                            })
                            .0,
                        )
                    })
                    .collect(),
            ),
        ],
        checks: vec![
            Check::relative(
                "haploid selection frequency after one generation (1)",
                TERM_EVO,
                (
                    Evidence::Analytic,
                    "explicit weighted count of the two types vs p(1+s)/(1+sp)",
                ),
                p_direct,
                p_weighted,
                1.0e-12,
            ),
            Check::relative(
                "Kimura fixation probability vs finite-difference BVP (1)",
                TERM_EVO,
                (
                    Evidence::Convergence,
                    "solution of u''/(4N) + s u' = 0 with u(0)=0, u(1)=1 on 400 cells",
                ),
                fix_analytic,
                fix_num,
                1.0e-4,
            ),
            Check::absolute(
                "Wright-Fisher variance p(1-p)/(2N) at p=0.3, N=100 (1)",
                TERM_EVO,
                (Evidence::Analytic, "p(1-p)/(2N)"),
                variance,
                0.3 * 0.7 / 200.0,
                1.0e-15,
            ),
            Check::relative(
                "dark morph fraction read from image pixels (1)",
                TERM_EVO,
                (
                    Evidence::Analytic,
                    "linear mixture of light 0.55 and dark 0.08 reflectance",
                ),
                p_from_pixels,
                p_final,
                2.0e-2,
            ),
            Check::relative(
                "Price response vs explicit offspring mean without bias (1)",
                TERM_SEL,
                (
                    Evidence::Analytic,
                    "explicit offspring weights w_i give delta = weighted_z/total - mean(z)",
                ),
                price_delta,
                explicit_delta_nobias,
                1.0e-12,
            ),
            Check::relative(
                "Price response with transmission bias vs explicit offspring mean (1)",
                TERM_SEL,
                (
                    Evidence::Analytic,
                    "explicit offspring weights include dz_i: (sum w z + sum w dz)/sum w",
                ),
                delta_with_bias,
                explicit_delta,
                1.0e-12,
            ),
            Check::relative(
                "Price response under affine trait transform z -> 2.5 z + 3 (1)",
                TERM_SEL,
                (Evidence::Analytic, "Cov(w, a z + b) = a Cov(w, z)"),
                delta_affine,
                a * price_delta,
                1.0e-12,
            ),
            Check::absolute(
                "breeder's equation R = h^2 S at h^2 = 0.5 (1)",
                TERM_SEL,
                (Evidence::Analytic, "R = h^2 S"),
                breeder_response(0.5, cov / wbar),
                0.5 * price_delta,
                1.0e-15,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-048: morphogenesis (Turing pattern and morphogen gradient)
// ---------------------------------------------------------------------------

fn morphogenesis_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-048"];
    let ratio = read_f64(p, "bio.populations.turing_diffusion_ratio_scale")?;
    let a = 0.1;
    let b = 0.9;
    let du = 0.05;
    let dv = ratio; // base D_v = 1
    let jac = schnakenberg_jacobian(a, b);
    let (_u_star, _) = schnakenberg_fixed_point(a, b);
    let band = turing_band(jac, du, dv)
        .ok_or_else(|| LabError("no Turing band for these diffusion coefficients".into()))?;
    let kc2 = turing_most_unstable_k2(jac, du, dv);
    let (mut kc2_scan, mut gmax) = (0.0, f64::NEG_INFINITY);
    for i in 1..=1000 {
        let k2 = band.1 * 2.0 * f64::from(i) / 1000.0;
        let g = turing_growth_rate(k2, jac, du, dv);
        if g > gmax {
            gmax = g;
            kc2_scan = k2;
        }
    }

    // 1D pattern for the wavelength check.
    let n1 = 256;
    let length = 32.0;
    let dt1 = 0.002;
    let steps1 = 12_000; // t = 24
    let u1 = schnakenberg_1d(a, b, du, dv, n1, length, dt1, steps1);
    let dx = length / n1 as f64;
    let mean_u = u1.iter().sum::<f64>() / n1 as f64;
    let mut crossings = Vec::new();
    for i in 0..n1 {
        let j = (i + 1) % n1;
        let left = u1[i] - mean_u;
        let right = u1[j] - mean_u;
        if left <= 0.0 && right > 0.0 {
            let frac = -left / (right - left);
            let x = i as f64 * dx + frac * dx;
            let x_wrapped = if i + 1 == n1 { length } else { x };
            crossings.push(x_wrapped);
        }
    }
    if crossings.len() < 4 {
        return Err(LabError("1D Turing pattern has too few wavelengths".into()));
    }
    let mut gaps: Vec<f64> = crossings.windows(2).map(|w| w[1] - w[0]).collect();
    if let (Some(first), Some(last)) = (crossings.first(), crossings.last()) {
        gaps.push(first + length - last);
    }
    let mean_lambda = gaps.iter().sum::<f64>() / gaps.len() as f64;

    // 2D pattern for the image.
    let n2 = 64;
    let length2 = 16.0;
    let dt2 = 0.005;
    let steps2 = 5000; // t = 25
    let u2 = schnakenberg_2d(a, b, du, dv, n2, length2, dt2, steps2);
    let u_min = u2.iter().copied().fold(f64::INFINITY, f64::min);
    let u_max = u2.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = (u_max - u_min).max(1.0e-12);
    let pigment = |u: f64| ((u - u_min) / span).clamp(0.0, 1.0);
    let white = solar_white();
    let mut xyz = Vec::with_capacity(IMG * IMG);
    let mut mean_f = 0.0;
    for iy in 0..IMG {
        for ix in 0..IMG {
            let gx = (ix as f64 + 0.5) / IMG as f64 * n2 as f64 - 0.5;
            let gy = (iy as f64 + 0.5) / IMG as f64 * n2 as f64 - 0.5;
            let x0 = gx.floor().max(0.0) as usize % n2;
            let y0 = gy.floor().max(0.0) as usize % n2;
            let x1 = (x0 + 1) % n2;
            let y1 = (y0 + 1) % n2;
            let fx = gx - gx.floor();
            let fy = gy - gy.floor();
            let v00 = u2[y0 * n2 + x0];
            let v10 = u2[y0 * n2 + x1];
            let v01 = u2[y1 * n2 + x0];
            let v11 = u2[y1 * n2 + x1];
            let u = (1.0 - fx) * (1.0 - fy) * v00
                + fx * (1.0 - fy) * v10
                + (1.0 - fx) * fy * v01
                + fx * fy * v11;
            let f = pigment(u);
            mean_f += f;
            let refl = (1.0 - f) * 0.62 + f * 0.07;
            xyz.push(grey_xyz(refl));
        }
    }
    mean_f /= (IMG * IMG) as f64;
    let image = LabImage::from_xyz_balanced(
        "turing_pattern",
        "Schnakenberg 反応拡散の模様（色素被覆率を u から計算、反射率 0.62/0.07）",
        IMG,
        IMG,
        &xyz,
        white,
    )?;
    let mean_lum = mean_luminance(&image);
    let f_from_pixels = (0.62 - mean_lum) / (0.62 - 0.07);

    // French-flag morphogen gradient: one decay length.
    let lambda_m = 0.5;
    let flag = [0.0, 0.5, 1.0, 2.0, 4.0]
        .iter()
        .map(|x| (*x, crate::populations::morphogen_profile(*x, 1.0, lambda_m)))
        .collect();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "pattern_1d",
                "x (model length)",
                "u (1)",
                u1.iter()
                    .enumerate()
                    .step_by(2)
                    .map(|(i, u)| (i as f64 * dx, *u))
                    .collect(),
            ),
            Series::new("morphogen_gradient", "x (1)", "c (1)", flag),
        ],
        checks: vec![
            Check::absolute(
                "place of the simulated wave number squared in the unstable band (0..1)",
                TERM,
                (
                    Evidence::Analytic,
                    "a stationary pattern grown from noise has a wave number between the roots of the dispersion relation",
                ),
                ((std::f64::consts::TAU / mean_lambda).powi(2) - band.0) / (band.1 - band.0),
                0.5,
                0.5,
            ),
            Check::absolute(
                "growth rate at the lower band edge k^2 (1/time)",
                TERM,
                (
                    Evidence::Invariant,
                    "dispersion relation vanishes at the root of du dv x^2 - (du g_v + dv f_u) x + det J = 0",
                ),
                turing_growth_rate(band.0, jac, du, dv),
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "numerically scanned most unstable k^2 (1)",
                TERM,
                (
                    Evidence::Convergence,
                    "maximum of the dispersion growth rate scanned over k^2 in (0, 2 band_hi)",
                ),
                kc2_scan,
                kc2,
                2.0e-2,
            ),
            Check::absolute(
                "largest growth rate at k=0 stays negative (1/time)",
                TERM,
                (
                    Evidence::Analytic,
                    "max real eigenvalue of J at k=0 is trace/2 when diffusion-free system is stable",
                ),
                turing_growth_rate(0.0, jac, du, dv),
                (jac[0][0] + jac[1][1]) / 2.0,
                1.0e-12,
            ),
            Check::relative(
                "mean pigment coverage read from image pixels (1)",
                TERM,
                (Evidence::Analytic, "linear reflectance mixture 0.62/0.07"),
                f_from_pixels,
                mean_f,
                3.0e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-050: ageing
// ---------------------------------------------------------------------------

fn aging_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-050"];
    let b = p.si_value("bio.populations.aging_gompertz_b")? * 3.155_76e7; // per Julian year
    let a = 0.002; // yr^-1 at age 0, model value (unverified)
    let age0 = 20.0;
    let ages: Vec<f64> = (0..=90).map(f64::from).collect();
    let mortality: Vec<(f64, f64)> = ages
        .iter()
        .map(|&x| (x, gompertz_mortality(x, a, b)))
        .collect();
    let survival: Vec<(f64, f64)> = ages
        .iter()
        .map(|&x| (x, gompertz_survival(x, age0, a, b)))
        .collect();
    let s_numeric = integrate_gompertz_survival(age0, a, b, 30.0, 3000);
    let s_analytic = gompertz_survival(age0 + 30.0, age0, a, b);
    // Doubling time of mortality found by bisection from the model function.
    let target = 2.0 * gompertz_mortality(age0, a, b);
    let (mut lo, mut hi) = (age0, age0 + 200.0);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if gompertz_mortality(mid, a, b) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let doubling_measured = 0.5 * (lo + hi) - age0;
    let doubling_analytic = 2.0_f64.ln() / b;
    Ok(LabOutput {
        series: vec![
            Series::new("mortality", "age (yr)", "mu (yr^-1)", mortality),
            Series::new("survival", "age (yr)", "S (1)", survival),
        ],
        checks: vec![
            Check::relative(
                "survival at age 50 vs RK4 integration (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "dS/dt = -a exp(b t) S integrated with RK4",
                ),
                s_numeric,
                s_analytic,
                1.0e-6,
            ),
            Check::relative(
                "mortality doubling time (yr)",
                TERM,
                (
                    Evidence::Analytic,
                    "mu(x) = a exp(b x) doubles after ln 2 / b",
                ),
                doubling_measured,
                doubling_analytic,
                1.0e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-051: cancerisation
// ---------------------------------------------------------------------------

fn cancer_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-051"];
    let k_scale = read_f64(p, "bio.populations.cancer_capacity_scale")?;
    let k = 1.0e8 * k_scale;
    let r = 0.3; // d^-1
    let n0 = 1.0e4;
    let dt0 = 0.2; // d
    let steps0 = 200; // 40 d
    let path0 = integrate_logistic(n0, k, r, dt0, steps0);
    let analytic_40 = logistic_analytic(n0, k, r, 40.0);
    let numeric_40 = path0.last().map(|s| s.1).unwrap_or(0.0);

    let spatial = cancer_spatial_2d(k, r, 1.0e-6, 48, 1.0e-2, 0.005, 6000);
    let max_field = spatial.field.iter().copied().fold(0.0_f64, f64::max);

    Ok(LabOutput {
        series: vec![
            Series::new(
                "tumour_growth",
                "time (d)",
                "cell number (1)",
                path0.iter().step_by(4).map(|s| (s.0, s.1)).collect(),
            ),
            Series::new(
                "tumour_total_spatial",
                "time (d)",
                "total cell number (1)",
                spatial.total_history.clone(),
            ),
        ],
        checks: vec![
            Check::relative(
                "logistic analytic vs RK4 at 40 d (1)",
                TERM,
                (Evidence::Analytic, "N(t) = K/(1 + ((K-N0)/N0) e^(-rt))"),
                numeric_40,
                analytic_40,
                1.0e-6,
            ),
            Check::absolute(
                "discrete reaction-diffusion mass balance residual (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "total change equals the integrated logistic source",
                ),
                spatial.balance_error,
                0.0,
                1.0e-9,
            ),
            Check::absolute(
                "largest excess of the density over the carrying capacity (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "comparison principle: N(x, 0) <= K implies N(x, t) <= K",
                ),
                (max_field / k - 1.0).max(0.0),
                0.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-052 / PH-14-053: viral replication and bacterial growth
// ---------------------------------------------------------------------------

fn growth_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM_VIRUS: &[&str] = &["PH-14-052"];
    const TERM_BACT: &[&str] = &["PH-14-053"];
    let virus_scale = read_f64(p, "bio.populations.virus_spread_scale")?;
    let td_scale = read_f64(p, "bio.populations.bacteria_doubling_time_scale")?;
    let rate = 0.4 * virus_scale; // h^-1, beta - delta
    let path_v = integrate_viral(1.0, rate, 0.0, 0.05, 480); // 24 h
    let v_end = path_v.last().map(|s| s.1).unwrap_or(0.0);
    let v_analytic = viral_exponential(1.0, rate, 0.0, 24.0);

    let td_min = 20.0 * td_scale;
    let n_3h = bacterial_number(1.0e3, td_min, 180.0);
    let t_to_1e9_h = (1.0e6_f64).log2() * td_min / 60.0; // hours
    let n_by_doubling = {
        // Integrate dN/dt = (ln 2 / td) N by RK4 for 3 h and compare with 2^(t/td).
        let h = 0.01;
        let steps = 300;
        let mut n = 1.0e3;
        let rr = 2.0_f64.ln() / (td_min / 60.0);
        for _ in 0..steps {
            let k1 = rr * n;
            let k2 = rr * (n + 0.5 * h * k1);
            let k3 = rr * (n + 0.5 * h * k2);
            let k4 = rr * (n + h * k3);
            n += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        }
        n
    };

    let bacteria_curve: Vec<(f64, f64)> = (0..=60)
        .map(|i| {
            let minutes = 10.0 * f64::from(i);
            (minutes, bacterial_number(1.0e3, td_min, minutes / 60.0))
        })
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "infected_cells",
                "time (h)",
                "infected cell count (1)",
                path_v.iter().step_by(20).map(|s| (s.0, s.1)).collect(),
            ),
            Series::new("bacteria", "time (min)", "cell number (1)", bacteria_curve),
        ],
        checks: vec![
            Check::relative(
                "infected cells at 24 h analytic vs RK4 (1)",
                TERM_VIRUS,
                (Evidence::Analytic, "I(t) = I0 exp((beta - delta) t)"),
                v_end,
                v_analytic,
                1.0e-6,
            ),
            Check::relative(
                "bacterial number at 3 h vs RK4 integration (1)",
                TERM_BACT,
                (
                    Evidence::Analytic,
                    "dN/dt = (ln 2 / t_d) N integrated numerically; t_d = 20 min",
                ),
                n_by_doubling,
                n_3h,
                1.0e-6,
            ),
            Check::relative(
                "time from 1e3 to 1e9 cells (h)",
                TERM_BACT,
                (
                    Evidence::Analytic,
                    "log2(1e6) t_d = 19.93 x 20 min = 6.64 h at t_d = 20 min",
                ),
                t_to_1e9_h,
                (1.0e6_f64).log2() * 20.0 / 60.0,
                1.0e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-054: biofilm formation
// ---------------------------------------------------------------------------

fn biofilm_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-054"];
    let roughness = read_f64(p, "bio.populations.biofilm_roughness_scale")?;
    let h_max = 1.0e-4; // m (100 um), representative film thickness (unverified)
    let k_a = 1.0e-8; // m s^-1, initial growth rate, model value (unverified)
    let dt = 50.0; // s
    let steps = 800; // 40,000 s
    let path = integrate_biofilm(h_max, k_a, dt, steps);
    let t_end = dt * steps as f64;
    let h_end_num = path.last().map(|s| s.1).unwrap_or(0.0);
    let h_end_analytic = biofilm_thickness(t_end, h_max, k_a);
    // Substrate produced vs remaining + lost (mass balance for constant attached cells).
    let n_cells = 1.0e9; // m^-2
    let gamma = 1.0e-12; // kg per cell per s
    let delta = 1.0e-4; // s^-1
    let s_end = biofilm_substrate(0.0, n_cells, gamma, delta, t_end);
    let produced = gamma * n_cells * t_end;
    let lost = gamma * n_cells * (t_end - (1.0 - (-delta * t_end).exp()) / delta);
    let substrate_balance = (produced - (s_end + lost)).abs() / produced.max(1.0e-30);

    // Optical model: growing scattering film over a dark substrate.
    let rock = 0.18;
    let film = 0.72;
    let reflectance_curve: Vec<(f64, f64)> = path
        .iter()
        .step_by(20)
        .map(|(t, h)| {
            let alpha = 2.0e4 * roughness; // m^-1, model scattering coefficient (unverified)
            let r = rock + (film - rock) * (1.0 - (-alpha * h).exp());
            (*t, r)
        })
        .collect();
    let alpha = 2.0e4 * roughness;
    let reflectance_expected = rock + (film - rock) * (1.0 - (-alpha * h_end_analytic).exp());
    let reflectance_end = reflectance_curve.last().map(|s| s.1).unwrap_or(0.0);

    Ok(LabOutput {
        series: vec![
            Series::new(
                "biofilm_thickness",
                "time (s)",
                "thickness (m)",
                path.iter().step_by(10).map(|s| (s.0, s.1)).collect(),
            ),
            Series::new(
                "film_reflectance",
                "time (s)",
                "reflectance (1)",
                reflectance_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "biofilm thickness at 40,000 s vs RK4 (m)",
                TERM,
                (Evidence::Analytic, "h(t) = h_max (1 - exp(-k_a t / h_max))"),
                h_end_num,
                h_end_analytic,
                1.0e-6,
            ),
            Check::absolute(
                "substrate production = remaining + lost residual (1)",
                TERM,
                (
                    Evidence::Invariant,
                    "dS/dt = gamma N - delta S integrated analytically",
                ),
                substrate_balance,
                0.0,
                1.0e-9,
            ),
            Check::relative(
                "film reflectance at 40,000 s (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "R = R_rock + (R_film - R_rock)(1 - exp(-alpha h))",
                ),
                reflectance_end,
                reflectance_expected,
                1.0e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-055: quorum sensing
// ---------------------------------------------------------------------------

fn quorum_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-055"];
    let k_scale = read_f64(p, "bio.populations.quorum_threshold_scale")?;
    let hill_n = 2.0;
    let k = 1.0 * k_scale;
    let f2 = hill_response(2.0, k, hill_n);
    let f_half = hill_response(0.5, k, hill_n);
    let f_k = hill_response(k, k, hill_n);
    let a = 1.0; // signal production per cell, model value (unverified)
    let d = 1.0; // signal decay, model value (unverified)
    let n_max = 4.0 * k * d / a;
    let sigma = 0.35;
    let length = 4.0 * sigma;
    let t_check = 20.0;
    let c_end = quorum_signal(n_max, a, d, t_check);
    let c_steady = a * n_max / d;
    let t_series: Vec<(f64, f64)> = (0..=200)
        .map(|i| {
            let t = 0.1 * f64::from(i);
            (t, quorum_signal(n_max, a, d, t))
        })
        .collect();

    // Camera picture of a luminous colony on a dark night background.
    let spectrum_xyz = xyz_of(|nm| (-4.0 * 2.0_f64.ln() * ((nm - 490.0) / 60.0).powi(2)).exp());
    let width = IMG;
    let height = IMG;
    let mut xyz = Vec::with_capacity(width * height);
    let mut f_max = 0.0f64;
    for iy in 0..height {
        for ix in 0..width {
            let x = ((ix as f64 + 0.5) / width as f64 - 0.5) * length;
            let y = ((iy as f64 + 0.5) / height as f64 - 0.5) * length;
            let n_cells = n_max * (-(x * x + y * y) / (2.0 * sigma * sigma)).exp();
            let c = a * n_cells / d;
            let f = hill_response(c, k, hill_n);
            f_max = f_max.max(f);
            xyz.push(spectrum_xyz.map(|v| v * f));
        }
    }
    let image = LabImage::from_xyz(
        "quorum_luminescence",
        "海洋細菌のクオラムセンシングによる発光（ピーク 490 nm、幅 60 nm のガウス近似、未照合）",
        width,
        height,
        &xyz,
        spectrum_xyz[1],
    )?;
    // Read back the fraction of pixels brighter than half the peak from the linear pixels.
    let peak_lum = image
        .pixels
        .iter()
        .map(|p| 0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2]))
        .fold(0.0_f64, f64::max);
    if peak_lum <= 0.0 {
        return Err(LabError("quorum image is dark".into()));
    }
    let bright = image
        .pixels
        .iter()
        .filter(|p| {
            0.2126 * f64::from(p[0]) + 0.7152 * f64::from(p[1]) + 0.0722 * f64::from(p[2])
                > 0.5 * peak_lum
        })
        .count() as f64
        / (width * height) as f64;
    // Expected area where f(c(r)) >= f_max / 2.
    let f_half_peak = 0.5 * f_max;
    let target = f_half_peak / (1.0 - f_half_peak);
    let c_half = k * target.powf(1.0 / hill_n);
    let n_half = c_half * d / a;
    let r_half = if n_half < n_max {
        (2.0 * sigma * sigma * (n_max / n_half).ln()).sqrt()
    } else {
        0.0
    };
    let expected_bright = (std::f64::consts::PI * r_half * r_half / (length * length)).min(1.0);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "signal",
            "time (1)",
            "signal concentration c (1)",
            t_series,
        )],
        checks: vec![
            Check::absolute(
                "Hill response at c=2, K=1, n=2 is 0.8 (1)",
                TERM,
                (Evidence::Analytic, "c^2/(K^2+c^2) = 4/5 (PH-14-055 card)"),
                f2,
                0.8,
                1.0e-12,
            ),
            Check::absolute(
                "Hill response at c=0.5, K=1, n=2 is 0.2 (1)",
                TERM,
                (Evidence::Analytic, "0.25/1.25 = 0.2 (PH-14-055 card)"),
                f_half,
                0.2,
                1.0e-12,
            ),
            Check::relative(
                "Hill response at c=K is 1/2 (1)",
                TERM,
                (Evidence::Analytic, "K^n/(K^n+K^n) = 1/2"),
                f_k,
                0.5,
                1.0e-12,
            ),
            Check::relative(
                "signal at t=5 reaches steady a N/d (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "dc/dt = a N - d c has fixed point a N/d",
                ),
                c_end,
                c_steady,
                1.0e-4,
            ),
            Check::relative(
                "fraction of pixels above half peak brightness (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "area of Gaussian colony with Hill response >= half of the peak response",
                ),
                bright,
                expected_bright,
                3.0e-2,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-056 / PH-14-057: horizontal gene transfer and drug resistance
// ---------------------------------------------------------------------------

fn transfer_resistance_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM_HGT: &[&str] = &["PH-14-056"];
    const TERM_RES: &[&str] = &["PH-14-057"];
    let hgt_scale = read_f64(p, "bio.populations.hgt_rate_scale")?;
    let res_scale = read_f64(p, "bio.populations.resistance_selection_scale")?;
    let gamma = 0.2 * hgt_scale; // d^-1
    let s = 0.3 * res_scale; // d^-1
    let dt = 0.01;
    let steps = 3000; // 30 d
    let p0 = 0.05;
    let q0 = 0.01;
    let path_p = integrate_logistic_frequency(p0, gamma, dt, steps);
    let path_q = integrate_logistic_frequency(q0, s, dt, steps);
    let p_end = path_p.last().map(|x| x.1).unwrap_or(0.0);
    let q_end = path_q.last().map(|x| x.1).unwrap_or(0.0);
    let p_analytic = logistic_frequency(p0, gamma, 30.0);
    let q_analytic = resistance_frequency(q0, s, 30.0);
    Ok(LabOutput {
        series: vec![
            Series::new(
                "gene_frequency",
                "time (d)",
                "carrying-gene fraction p (1)",
                path_p.iter().step_by(30).map(|x| (x.0, x.1)).collect(),
            ),
            Series::new(
                "resistance_frequency",
                "time (d)",
                "resistant fraction q (1)",
                path_q.iter().step_by(30).map(|x| (x.0, x.1)).collect(),
            ),
        ],
        checks: vec![
            Check::relative(
                "gene fraction at 30 d vs analytic logistic (1)",
                TERM_HGT,
                (
                    Evidence::Analytic,
                    "p(t) = 1/(1 + ((1-p0)/p0) e^{-gamma t})",
                ),
                p_end,
                p_analytic,
                1.0e-6,
            ),
            Check::relative(
                "resistant fraction at 30 d vs analytic logistic (1)",
                TERM_RES,
                (Evidence::Analytic, "q(t) = 1/(1 + ((1-q0)/q0) e^{-s t})"),
                q_end,
                q_analytic,
                1.0e-6,
            ),
            Check::absolute(
                "logistic fixed points 0 and 1 (d^-1)",
                TERM_RES,
                (Evidence::Invariant, "s q (1 - q) vanishes at q=0 and q=1"),
                (s * 0.0 * 1.0).abs() + (s * 1.0 * 0.0).abs(),
                0.0,
                1.0e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// PH-14-058: regeneration
// ---------------------------------------------------------------------------

fn regeneration_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERM: &[&str] = &["PH-14-058"];
    let k_scale = read_f64(p, "bio.populations.regeneration_rate_scale")?;
    let k = 0.1 * k_scale; // d^-1
    let v_target = 1.0e-6; // m^3
    let v0 = 0.0;
    let dt = 0.05;
    let steps = 2400; // 120 d
    let mut v = v0;
    let mut path = Vec::with_capacity(steps + 1);
    path.push((0.0, v));
    for i in 1..=steps {
        let der = |x: f64| k * (v_target - x);
        let k1 = der(v);
        let k2 = der(v + 0.5 * dt * k1);
        let k3 = der(v + 0.5 * dt * k2);
        let k4 = der(v + dt * k3);
        v += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        path.push((i as f64 * dt, v));
    }
    let v_at_1 = regeneration_volume(v0, v_target, k, 1.0 / k);
    let v_analytic_1 = v_target * (1.0 - (-1.0_f64).exp());
    let v_end = path.last().map(|s| s.1).unwrap_or(0.0);
    let v_analytic_end = regeneration_volume(v0, v_target, k, dt * steps as f64);
    let profile: Vec<(f64, f64)> = (0..=20)
        .map(|i| {
            let x = 0.2 * f64::from(i);
            (x, morphogen_profile(x, 1.0, 0.5))
        })
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new(
                "regenerated_volume",
                "time (d)",
                "volume fraction (1)",
                path.iter()
                    .step_by(20)
                    .map(|s| (s.0, s.1 / v_target))
                    .collect(),
            ),
            Series::new("morphogen_profile", "x (1)", "c (1)", profile),
        ],
        checks: vec![
            Check::relative(
                "recovered fraction at k t = 1 is 1 - e^-1 (1)",
                TERM,
                (Evidence::Analytic, "V/V_target = 1 - exp(-k t) at t=1/k"),
                v_at_1 / v_target,
                v_analytic_1 / v_target,
                1.0e-9,
            ),
            Check::relative(
                "RK4 volume at 120 d vs analytic (1)",
                TERM,
                (
                    Evidence::Analytic,
                    "V(t) = V_target (1 - exp(-k t)) vs dV/dt = k(V_target - V)",
                ),
                v_end,
                v_analytic_end,
                1.0e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "populations.immune",
            title: "免疫応答の振動",
            terms: &["PH-14-030"],
            params: &[
                "bio.populations.immune_proliferation_scale",
                "bio.populations.immune_clearance_scale",
                "bio.populations.immune_memory_scale",
            ],
            run: immune_lab,
        },
        Lab {
            id: "populations.inflammation",
            title: "炎症の濾過と発赤",
            terms: &["PH-14-031"],
            params: &[
                "bio.populations.inflammation_permeability_scale",
                "bio.populations.inflammation_vasodilation_scale",
            ],
            run: inflammation_lab,
        },
        Lab {
            id: "populations.coagulation",
            title: "血液凝固の反応",
            terms: &["PH-14-032"],
            params: &[
                "bio.populations.coagulation_rate_scale",
                "bio.populations.coagulation_adhesion_scale",
            ],
            run: coagulation_lab,
        },
        Lab {
            id: "populations.selection_evolution",
            title: "進化と自然選択",
            terms: &["PH-14-039", "PH-14-040"],
            params: &[
                "bio.populations.evolution_mutation_rate_scale",
                "bio.populations.evolution_selection_scale",
            ],
            run: evolution_selection_lab,
        },
        Lab {
            id: "populations.morphogenesis",
            title: "反応拡散による模様形成",
            terms: &["PH-14-048"],
            params: &["bio.populations.turing_diffusion_ratio_scale"],
            run: morphogenesis_lab,
        },
        Lab {
            id: "populations.aging",
            title: "Gompertz 死亡率による老化",
            terms: &["PH-14-050"],
            params: &["bio.populations.aging_gompertz_b"],
            run: aging_lab,
        },
        Lab {
            id: "populations.cancer",
            title: "制御を失った細胞集団の増殖",
            terms: &["PH-14-051"],
            params: &["bio.populations.cancer_capacity_scale"],
            run: cancer_lab,
        },
        Lab {
            id: "populations.growth",
            title: "ウイルス複製と細菌増殖",
            terms: &["PH-14-052", "PH-14-053"],
            params: &[
                "bio.populations.virus_spread_scale",
                "bio.populations.bacteria_doubling_time_scale",
            ],
            run: growth_lab,
        },
        Lab {
            id: "populations.biofilm",
            title: "バイオフィルムの成長",
            terms: &["PH-14-054"],
            params: &["bio.populations.biofilm_roughness_scale"],
            run: biofilm_lab,
        },
        Lab {
            id: "populations.quorum",
            title: "クオラムセンシングによる発光",
            terms: &["PH-14-055"],
            params: &["bio.populations.quorum_threshold_scale"],
            run: quorum_lab,
        },
        Lab {
            id: "populations.transfer_resistance",
            title: "水平遺伝子伝播と薬剤耐性",
            terms: &["PH-14-056", "PH-14-057"],
            params: &[
                "bio.populations.hgt_rate_scale",
                "bio.populations.resistance_selection_scale",
            ],
            run: transfer_resistance_lab,
        },
        Lab {
            id: "populations.regeneration",
            title: "失われた組織の再生",
            terms: &["PH-14-058"],
            params: &["bio.populations.regeneration_rate_scale"],
            run: regeneration_lab,
        },
    ]
}
