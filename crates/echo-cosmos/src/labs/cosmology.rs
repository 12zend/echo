//! Phenomenon labs of cosmology (T-0398, ADR-0008).
//!
//! Terms: PH-18-013, PH-18-024, PH-18-025, PH-18-026, PH-18-050, PH-18-051

use core::f64::consts::{PI, TAU};

use echo_core::rng::Rng;
use echo_core::units::{Frequency, Length, Mass, Temperature};
use echo_lab::color::{false_color, xyz_of};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::cosmology::{self, CosmologyError};

const CMB_T: &str = "cosmos.cosmology.cmb_temperature";
const CMB_BETA: &str = "cosmos.cosmology.cmb_dipole_beta";
const H0: &str = "cosmos.cosmology.h0";
const OMEGA_M: &str = "cosmos.cosmology.omega_m";
const SIGMA8: &str = "cosmos.cosmology.sigma8";
const N_S: &str = "cosmos.cosmology.n_s";
const W0: &str = "cosmos.cosmology.w0";
const WA: &str = "cosmos.cosmology.wa";
const DM_MASS: &str = "cosmos.cosmology.dm_halo_mass";
const DM_CONC: &str = "cosmos.cosmology.dm_concentration";
const COL_M1: &str = "cosmos.cosmology.collision_mass1";
const COL_RATIO: &str = "cosmos.cosmology.collision_mass_ratio";
const COL_SEP: &str = "cosmos.cosmology.collision_separation";
const COL_DISK: &str = "cosmos.cosmology.collision_disk_radius";
const COL_PHASE: &str = "cosmos.cosmology.collision_initial_phase";
const ZEL_AMP: &str = "cosmos.cosmology.zeldovich_amplitude";
const ZEL_SCALE: &str = "cosmos.cosmology.zeldovich_scale";
const ZEL_BOX: &str = "cosmos.cosmology.zeldovich_box";

const CMB_TERMS: &[&str] = &["PH-18-013"];
const CMB_PARAMS: &[&str] = &[CMB_T, CMB_BETA];
const GALAXY_TERMS: &[&str] = &["PH-18-024"];
const GALAXY_PARAMS: &[&str] = &[H0, OMEGA_M, SIGMA8, N_S];
const DM_TERMS: &[&str] = &["PH-18-025"];
const DM_PARAMS: &[&str] = &[H0, DM_MASS, DM_CONC];
const EXP_TERMS: &[&str] = &["PH-18-026"];
const EXP_PARAMS: &[&str] = &[H0, OMEGA_M, W0, WA];
const COL_TERMS: &[&str] = &["PH-18-050"];
const COL_PARAMS: &[&str] = &[COL_M1, COL_RATIO, COL_SEP, COL_DISK, COL_PHASE];
const LSS_TERMS: &[&str] = &["PH-18-051"];
const LSS_PARAMS: &[&str] = &[H0, OMEGA_M, SIGMA8, N_S, ZEL_AMP, ZEL_SCALE, ZEL_BOX];

const H_PLANCK: f64 = 6.626_070_15e-34;
const K_B: f64 = 1.380_649e-23;
const C_LIGHT: f64 = 299_792_458.0;
const MPC: f64 = 3.085_677_581_491_367e22;
const SOLAR_MASS: f64 = 1.988_41e30;
const DELTA_C: f64 = 1.686;

/// All labs of T-0398.
///
/// Terms: PH-18-013, PH-18-024, PH-18-025, PH-18-026, PH-18-050, PH-18-051
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "cosmos.cosmology.cmb",
            title: "CMB の黒体スペクトルと双極子",
            terms: CMB_TERMS,
            params: CMB_PARAMS,
            run: cmb_lab,
        },
        Lab {
            id: "cosmos.cosmology.galaxy_formation",
            title: "Press-Schechter のハロー質量関数と NFW ハロー",
            terms: GALAXY_TERMS,
            params: GALAXY_PARAMS,
            run: galaxy_formation_lab,
        },
        Lab {
            id: "cosmos.cosmology.dark_matter",
            title: "NFW ハローの回転曲線と重力レンズ",
            terms: DM_TERMS,
            params: DM_PARAMS,
            run: dark_matter_lab,
        },
        Lab {
            id: "cosmos.cosmology.expansion",
            title: "平坦 ΛCDM と CPL の膨張史",
            terms: EXP_TERMS,
            params: EXP_PARAMS,
            run: expansion_lab,
        },
        Lab {
            id: "cosmos.cosmology.galaxy_collision",
            title: "制限三体問題の銀河衝突",
            terms: COL_TERMS,
            params: COL_PARAMS,
            run: galaxy_collision_lab,
        },
        Lab {
            id: "cosmos.cosmology.large_scale_structure",
            title: "線形成長と Zeldovich 近似の大規模構造",
            terms: LSS_TERMS,
            params: LSS_PARAMS,
            run: lss_lab,
        },
    ]
}

fn cg<T>(result: Result<T, CosmologyError>) -> Result<T, LabError> {
    result.map_err(lab_err)
}

fn simpson(a: f64, b: f64, n: usize, f: &impl Fn(f64) -> f64) -> f64 {
    let m = if n % 2 == 0 { n } else { n + 1 };
    let h = (b - a) / m as f64;
    let mut sum = f(a) + f(b);
    for i in 1..m {
        let x = a + i as f64 * h;
        sum += if i % 2 == 1 { 4.0 * f(x) } else { 2.0 * f(x) };
    }
    sum * h / 3.0
}

fn planck_lambda(lambda_m: f64, temperature: f64) -> f64 {
    let x = H_PLANCK * C_LIGHT / (lambda_m * K_B * temperature);
    2.0 * H_PLANCK * C_LIGHT * C_LIGHT / (lambda_m.powi(5) * (x.exp() - 1.0))
}

fn blackbody_chroma(temperature: f64) -> [f64; 3] {
    let xyz = xyz_of(|nm| planck_lambda(nm * 1.0e-9, temperature));
    let y = xyz[1].max(1e-300);
    [xyz[0] / y, 1.0, xyz[2] / y]
}

fn pixel_luma(pixel: [f32; 3]) -> f64 {
    0.2126 * pixel[0] as f64 + 0.7152 * pixel[1] as f64 + 0.0722 * pixel[2] as f64
}

fn hubble_h(h0: f64) -> f64 {
    h0 * MPC / 1.0e5
}

// ---------------------------------------------------------------------------
// CMB
// ---------------------------------------------------------------------------

fn cmb_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let h = p.si_value("const.h")?;
    let k_b = p.si_value("const.k_B")?;
    let hbar = p.si_value("const.hbar")?;
    let c = p.si_value("const.c")?;
    let sigma = p.si_value("const.sigma_SB")?;
    let temp = p.si_value(CMB_T)?;
    let beta = p.get_f64(CMB_BETA)?;

    let t = Temperature::new(temp);
    let nu_peak = cg(cosmology::cmb_peak_frequency(t, k_b, h))?;
    let lam_peak = cg(cosmology::cmb_peak_wavelength(t))?;
    let u = cg(cosmology::cmb_energy_density(t, sigma, c))?;
    let n_gamma = cg(cosmology::cmb_number_density(t, k_b, hbar, c))?;

    // Spectrum B_nu over 1..600 GHz.
    let mut spectrum = Vec::with_capacity(200);
    for i in 0..=199 {
        let nu_ghz = 1.0 + 599.0 * i as f64 / 199.0;
        let b = cg(cosmology::planck_b_nu(
            Frequency::new(nu_ghz * 1.0e9),
            t,
            h,
            k_b,
            c,
        ))?;
        spectrum.push((nu_ghz, b));
    }

    // Numerical energy-density integral: (4 pi / c) int B_nu dnu over x 0..40.
    let nu_scale = k_b * temp / h;
    let integral_u = 4.0 * PI / c
        * simpson(1e-8, 40.0, 20_000, &|x| {
            let b =
                cosmology::planck_b_nu(Frequency::new(x * nu_scale), t, h, k_b, c).unwrap_or(0.0);
            b * nu_scale
        });
    let integral_n = 4.0 * PI / c
        * simpson(1e-8, 40.0, 20_000, &|x| {
            let nu = x * nu_scale;
            let b = cosmology::planck_b_nu(Frequency::new(nu), t, h, k_b, c).unwrap_or(0.0);
            b / (h * nu) * nu_scale
        });

    // Full-sky temperature average of the relativistic dipole.
    let gamma = 1.0 / (1.0 - beta * beta).sqrt();
    let avg_analytic = temp / (2.0 * beta * gamma) * ((1.0 + beta) / (1.0 - beta)).ln();
    let avg_numeric = 0.5
        * simpson(-1.0, 1.0, 4000, &|mu| {
            cosmology::dipole_temperature(t, beta, mu)
                .map(|x| x.value())
                .unwrap_or(f64::NAN)
        });

    // Dipole map: 128x128 pixels, lon = 2 pi (i+0.5)/W, mu = 1 - 2(j+0.5)/H.
    let w = 128_usize;
    let lo = -0.004_f64;
    let hi = 0.004_f64;
    let mut field = vec![0.0_f64; w * w];
    for j in 0..w {
        let mu = 1.0 - 2.0 * (j as f64 + 0.5) / w as f64;
        let sin_lat = (1.0 - mu * mu).max(0.0).sqrt();
        for i in 0..w {
            let lon = TAU * (i as f64 + 0.5) / w as f64;
            let cos_theta = sin_lat * lon.cos();
            let tp = cg(cosmology::dipole_temperature(t, beta, cos_theta))?;
            field[j * w + i] = tp.value() - temp;
        }
    }
    let image = LabImage::false_color(
        "cmb_dipole",
        "CMB 温度の双極子（K、表示範囲 −0.004 〜 +0.004 K、128×128）",
        w,
        w,
        &field,
        (lo, hi),
    )?;

    // Decode the false-colour image back to Kelvin using the monotonic palette luma.
    let n_lut = 1024_usize;
    let luma_lut: Vec<f64> = (0..=n_lut)
        .map(|i| pixel_luma(false_color(i as f64 / n_lut as f64)))
        .collect();
    let mut pos_sum = 0.0;
    let mut pos_w = 0.0;
    let mut neg_sum = 0.0;
    let mut neg_w = 0.0;
    for j in 0..w {
        for i in 0..w {
            let lum = pixel_luma(image.pixels[j * w + i]);
            // binary search in the monotone LUT
            let (mut a, mut b) = (0_usize, n_lut);
            while b - a > 1 {
                let m = (a + b) / 2;
                if luma_lut[m] <= lum {
                    a = m;
                } else {
                    b = m;
                }
            }
            let frac = if luma_lut[b] > luma_lut[a] {
                ((lum - luma_lut[a]) / (luma_lut[b] - luma_lut[a])).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let tt = (a as f64 + frac) / n_lut as f64;
            let decoded = lo + (hi - lo) * tt;
            let lon = TAU * (i as f64 + 0.5) / w as f64;
            if lon.cos() > 0.0 {
                pos_sum += decoded;
                pos_w += 1.0;
            } else {
                neg_sum += decoded;
                neg_w += 1.0;
            }
        }
    }
    let dipole_contrast = pos_sum / pos_w - neg_sum / neg_w;
    let dipole_expected = temp * beta;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "cmb_spectrum",
            "frequency (GHz)",
            "B_nu (W sr^-1 m^-2 Hz^-1)",
            spectrum,
        )],
        checks: vec![
            Check::relative(
                "integral (4 pi/c) int B_nu dnu / (a T^4) (J m^-3)",
                &["PH-18-013"],
                (
                    Evidence::Analytic,
                    "Simpson integral of the Planck spectrum over x = h nu / k T vs 4 sigma_SB T^4 / c",
                ),
                integral_u,
                u,
                1e-5,
            ),
            Check::relative(
                "photon number density from integral / closed form (m^-3)",
                &["PH-18-013"],
                (
                    Evidence::Analytic,
                    "(4 pi/c) int B_nu/(h nu) dnu equals (2 zeta(3)/pi^2)(k_B T/(hbar c))^3",
                ),
                integral_n,
                n_gamma,
                1e-5,
            ),
            Check::relative(
                "T = 2.72548 K photon number density / 411 cm^-3 (m^-3)",
                &["PH-18-013"],
                (
                    Evidence::Analytic,
                    "card PH-18-013 L1: n_gamma = 411 cm^-3 at T0 = 2.72548 K",
                ),
                n_gamma,
                411.0e6,
                5e-3,
            ),
            Check::relative(
                "peak frequency / 160.2 GHz (Hz)",
                &["PH-18-013"],
                (
                    Evidence::Analytic,
                    "nu_max = 2.821439 k_B T / h = 160.2 GHz at 2.72548 K (card PH-18-013 L1)",
                ),
                nu_peak.value(),
                160.2e9,
                2e-3,
            ),
            Check::relative(
                "Wien peak wavelength / 1.063 mm (m)",
                &["PH-18-013"],
                (
                    Evidence::Analytic,
                    "lambda_max = 2.897772e-3 m K / T = 1.063 mm at 2.72548 K (card PH-18-013 L1)",
                ),
                lam_peak.value(),
                1.063e-3,
                2e-3,
            ),
            Check::relative(
                "dipole forward temperature excess / (T0 beta) (K)",
                &["PH-18-013"],
                (
                    Evidence::Analytic,
                    "T(theta=0) - T0 ~ T0 beta = 3.36 mK for beta = 1.2335e-3 (card PH-18-013 L1)",
                ),
                cg(cosmology::dipole_temperature(t, beta, 1.0))?.value() - temp,
                dipole_expected,
                1e-2,
            ),
            Check::relative(
                "full-sky average of T(theta) / closed form (K)",
                &["PH-18-013"],
                (
                    Evidence::Analytic,
                    "0.5 int_{-1}^{1} T0/(gamma(1 - beta mu)) dmu = T0 ln((1+beta)/(1-beta))/(2 beta gamma)",
                ),
                avg_numeric,
                avg_analytic,
                1e-8,
            ),
            Check::relative(
                "dipole image hemisphere contrast decoded from pixels (K)",
                &["PH-18-013"],
                (
                    Evidence::Analytic,
                    "pixel decode of the false-colour map; analytic hemisphere mean difference beta T0/2 - (-beta T0/2) = beta T0",
                ),
                dipole_contrast,
                dipole_expected,
                3e-2,
            ),
        ],
        warnings: vec![
            "CMB は可視光でないため診断可視化（偽色）のみ。揺らぎのパワースペクトル C_l は含まない。"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// galaxy formation (Press-Schechter + NFW)
// ---------------------------------------------------------------------------

fn galaxy_formation_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let h0 = p.si_value(H0)?;
    let om = p.get_f64(OMEGA_M)?;
    let sigma8 = p.get_f64(SIGMA8)?;
    let ns = p.get_f64(N_S)?;
    let h = hubble_h(h0);

    let rho_c = cg(cosmology::critical_density(Frequency::new(h0), g))?;
    let rho_bar = om * rho_c.value();
    let r8 = 8.0 / h * MPC;
    let m8 = 4.0 / 3.0 * PI * rho_bar * r8.powi(3);
    let slope = (ns + 3.0) / 6.0;

    let mut mass_func = Vec::with_capacity(160);
    for i in 0..=159 {
        let m_sun = 1.0e8 * (1.0e8_f64).powf(i as f64 / 159.0);
        let m_kg = m_sun * SOLAR_MASS;
        let sigma = cg(cosmology::sigma_of_mass(Mass::new(m_kg), sigma8, m8, slope))?;
        let dsigma_dm = -slope * sigma / m_kg;
        let dn = cg(cosmology::press_schechter_dndm(
            Mass::new(m_kg),
            sigma,
            dsigma_dm,
            rho_bar,
            DELTA_C,
        ))?;
        mass_func.push((m_sun, dn));
    }

    // Mass conservation: integrate M dn/dM dM = rho_bar in nu = delta_c/sigma.
    let nu_integral = |n: usize| {
        let u_min = -15.0_f64;
        let u_max = 2.5_f64;
        simpson(u_min, u_max, n, &|u| {
            let nu = u.exp();
            let sigma = DELTA_C / nu;
            // M(nu) from sigma = sigma8 (M/M8)^(-slope)
            let m_kg = m8 * (sigma / sigma8).powf(-1.0 / slope);
            let dsigma_dm = -slope * sigma / m_kg;
            let dn = cosmology::press_schechter_dndm(
                Mass::new(m_kg),
                sigma,
                dsigma_dm,
                rho_bar,
                DELTA_C,
            )
            .unwrap_or(f64::NAN);
            // dM/dnu = M / (slope nu); dnu = nu du
            m_kg * dn * m_kg / slope
        })
    };
    let total_mass = nu_integral(6000);

    // NFW mass from direct quadrature vs analytic expression (at r = 5 r_s).
    let rho_s = rho_bar * 100.0;
    let r_s = 50.0 * MPC;
    let r_test = 5.0 * r_s;
    let nfw_analytic = cg(cosmology::nfw_mass(Length::new(r_test), rho_s, r_s))?;
    let nfw_numeric =
        4.0 * PI * rho_s * r_s.powi(3) * simpson(1e-6, 5.0, 4000, &|x| x / (1.0 + x).powi(2));

    Ok(LabOutput {
        series: vec![Series::new(
            "halo_mass_function",
            "halo mass (M_sun)",
            "dn/dM (m^-3 kg^-1)",
            mass_func,
        )],
        checks: vec![
            Check::relative(
                "integral M dn/dM dM / rho_bar (1)",
                &["PH-18-024"],
                (
                    Evidence::Analytic,
                    "sigma(M) power law with the Bond sqrt(2/pi) normalisation: int_0^inf sqrt(2/pi) e^-nu^2/2 dnu = 1",
                ),
                total_mass,
                rho_bar,
                1e-4,
            ),
            Check::relative(
                "NFW mass analytic / 4 pi integral x/(1+x)^2 dx (kg)",
                &["PH-18-024"],
                (
                    Evidence::Analytic,
                    "M(<r) = 4 pi rho_s r_s^3 [ln(1+x)-x/(1+x)] vs Simpson integral in x",
                ),
                nfw_analytic.value(),
                nfw_numeric,
                1e-6,
            ),
            Check::relative(
                "critical density at H0 = 67.4 km s^-1 Mpc^-1 / 8.5e-27 kg m^-3",
                &["PH-18-024"],
                (
                    Evidence::Analytic,
                    "rho_c = 3 H0^2/(8 pi G) = 8.5e-27 kg m^-3 (card PH-18-024 L1)",
                ),
                rho_c.value(),
                8.5e-27,
                0.03,
            ),
        ],
        warnings: vec![
            "sigma(M) はべき乗則の近似。Sheth-Tormen 補正と非線形の流体計算は含まない。"
                .to_string(),
            "宇宙論パラメータ（H0, Omega_m, sigma8, n_s）は Planck 2018 の代表値（未照合）。"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// dark matter rotation curve and lensing
// ---------------------------------------------------------------------------

fn dark_matter_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let c = p.si_value("const.c")?;
    let h0 = p.si_value(H0)?;
    let halo_mass = p.si_value(DM_MASS)?;
    let conc = p.get_f64(DM_CONC)?;

    let rho_c = cg(cosmology::critical_density(Frequency::new(h0), g))?;
    let (rho_s, r_s) = cg(cosmology::nfw_from_mass_concentration(
        Mass::new(halo_mass),
        conc,
        rho_c.value(),
    ))?;

    let mut curve = Vec::with_capacity(160);
    for i in 0..=159 {
        let r_kpc = 0.5 * (200.0_f64).powf(i as f64 / 159.0);
        let r = Length::new(r_kpc * 1000.0 * 3.085_677_581_491_367e16);
        let v = cg(cosmology::nfw_velocity(r, rho_s, r_s, g))?;
        curve.push((r_kpc, v.value() / 1.0e3));
    }

    // NFW M(<r) analytic vs numerical integral of 4 pi r^2 rho(r).
    let r_test = 4.0 * r_s;
    let m_analytic = cg(cosmology::nfw_mass(Length::new(r_test), rho_s, r_s))?;
    let m_numeric =
        4.0 * PI * rho_s * r_s.powi(3) * simpson(1e-7, 4.0, 4000, &|x| x / (1.0 + x).powi(2));

    // Isothermal sphere: enclosed mass from r0 to r plus M(r0) = 2 sigma^2 r0/G
    // gives v_c = sqrt(2) sigma independent of r.
    let sigma_v = 200.0e3_f64;
    let r0 = 10.0_f64 * 1000.0 * 3.085_677_581_491_367e16;
    let r1 = 30.0_f64 * r0;
    // Direct log substitution integral of 4 pi r'^2 rho dr' from r0 to r1.
    let ratio = r1 / r0;
    let inv: f64 = ratio.ln();
    let mass_shell = simpson(0.0, 1.0, 4000, &|u| {
        let rp = r0 * (ratio).powf(u);
        let rho = sigma_v * sigma_v / (2.0 * PI * g * rp * rp);
        4.0 * PI * rp * rp * rho * rp * inv
    });
    let m0 = 2.0 * sigma_v * sigma_v * r0 / g;
    let v_iso = (g * (m0 + mass_shell) / r1).sqrt();
    let v_iso_model = cg(cosmology::isothermal_velocity(sigma_v))?;

    // Point lens deflection: 4GM/(c^2 b) vs Newtonian 2GM/(c^2 b).
    let lens_mass = Mass::new(1.0e11 * SOLAR_MASS);
    let b = Length::new(1000.0 * g * 1.0e11 * SOLAR_MASS / (c * c));
    let alpha = cg(cosmology::point_lens_deflection(lens_mass, b, g, c))?;
    let newtonian = 2.0 * g * 1.0e11 * SOLAR_MASS / (c * c * b.value());

    // Einstein radius and lens-equation roots.
    let theta_e = cg(cosmology::einstein_radius(
        lens_mass,
        Length::new(1.0e9 * 3.085_677_581_491_367e16),
        Length::new(2.0e9 * 3.085_677_581_491_367e16),
        Length::new(1.0e9 * 3.085_677_581_491_367e16),
        g,
        c,
    ))?;
    let beta = 0.5 * theta_e;
    let theta_plus = 0.5 * (beta + (beta * beta + 4.0 * theta_e * theta_e).sqrt());
    // Newton solve beta = theta - theta_E^2/theta from theta=2 theta_E.
    let mut th = 2.0 * theta_e;
    for _ in 0..50 {
        let f = th - theta_e * theta_e / th - beta;
        let df = 1.0 + theta_e * theta_e / (th * th);
        th -= f / df;
    }

    Ok(LabOutput {
        series: vec![Series::new(
            "rotation_curve",
            "radius (kpc)",
            "circular speed (km s^-1)",
            curve,
        )],
        checks: vec![
            Check::relative(
                "NFW enclosed mass analytic / numerical integral (kg)",
                &["PH-18-025"],
                (
                    Evidence::Analytic,
                    "M(<r) = 4 pi rho_s r_s^3 [ln(1+x)-x/(1+x)] vs Simpson integral x/(1+x)^2",
                ),
                m_analytic.value(),
                m_numeric,
                1e-6,
            ),
            Check::relative(
                "isothermal rotation speed from shell integral / sqrt(2) sigma (m s^-1)",
                &["PH-18-025"],
                (
                    Evidence::Convergence,
                    "M(<r) = 2 sigma^2 r/G from rho = sigma^2/(2 pi G r^2) gives constant v_c = sqrt(2) sigma",
                ),
                v_iso,
                v_iso_model.value(),
                1e-5,
            ),
            Check::relative(
                "point-mass deflection / Newtonian 2GM/(c^2 b) (1)",
                &["PH-18-025"],
                (
                    Evidence::Analytic,
                    "GR weak-field deflection is 4GM/(c^2 b), twice the Newtonian value",
                ),
                alpha / newtonian,
                2.0,
                1e-10,
            ),
            Check::relative(
                "lens equation positive image / analytic root (rad)",
                &["PH-18-025"],
                (
                    Evidence::Convergence,
                    "Newton solution of beta = theta - theta_E^2/theta with beta=theta_E/2 equals (beta+sqrt(beta^2+4 theta_E^2))/2",
                ),
                th,
                theta_plus,
                1e-8,
            ),
        ],
        warnings: vec![
            "暗黒物質は球対称の無衝突 NFW 分布として扱う。ガスと星の円盤は加えていない。"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// expansion history
// ---------------------------------------------------------------------------

fn expansion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let c = p.si_value("const.c")?;
    let h0 = p.si_value(H0)?;
    let om = p.get_f64(OMEGA_M)?;
    let w0 = p.get_f64(W0)?;
    let wa = p.get_f64(WA)?;

    // Scale factor from ODE da/dt = a H(a), t in Gyr.
    let year = 3.155_76e7_f64;
    let t_max_s = 1.5 / h0;
    let n_steps = 4000_usize;
    let dt = t_max_s / n_steps as f64;
    let mut a = 0.02_f64;
    let mut scale = Vec::with_capacity(401);
    for i in 0..=n_steps {
        if i % 10 == 0 {
            let t_gyr = i as f64 * dt / year;
            scale.push((t_gyr, a));
        }
        if i == n_steps {
            break;
        }
        let f = |a: f64| a * h0 * cosmology::hubble_e2(a, om, w0, wa).unwrap_or(0.0).sqrt();
        let k1 = f(a);
        let k2 = f(a + 0.5 * dt * k1);
        let k3 = f(a + 0.5 * dt * k2);
        let k4 = f(a + dt * k3);
        a += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }

    let mut dist = Vec::with_capacity(100);
    for i in 1..=100 {
        let z = 0.01 * (300.0_f64).powf(i as f64 / 100.0);
        let dl = cg(cosmology::luminosity_distance(
            z,
            Frequency::new(h0),
            om,
            w0,
            wa,
            c,
        ))?;
        dist.push((z, dl.value() / MPC));
    }

    // Test 1: LCDM analytic a(t) vs RK4 at reference cosmology.
    let h0_ref = 2.18427e-18_f64;
    let om_ref = 0.315_f64;
    let ol_ref = 1.0 - om_ref;
    let t_of_a = |a: f64| -> f64 {
        2.0 / (3.0 * ol_ref.sqrt() * h0_ref) * ((ol_ref / om_ref).sqrt() * a.powf(1.5)).asinh()
    };
    let t0 = t_of_a(0.05);
    let t1 = t_of_a(1.0);
    let (mut a_num, n_ode) = (0.05_f64, 3000_usize);
    let h_dt = (t1 - t0) / n_ode as f64;
    for _ in 0..n_ode {
        let f = |a: f64| {
            a * h0_ref
                * cosmology::hubble_e2(a, om_ref, -1.0, 0.0)
                    .unwrap_or(0.0)
                    .sqrt()
        };
        let k1 = f(a_num);
        let k2 = f(a_num + 0.5 * h_dt * k1);
        let k3 = f(a_num + 0.5 * h_dt * k2);
        let k4 = f(a_num + h_dt * k3);
        a_num += h_dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }

    // Test 2: deceleration parameter q0 from finite differences of a(t).
    let t_now = t_of_a(1.0);
    let d = 0.001 / h0_ref;
    let am = cg(cosmology::lcdm_scale_factor(
        t_now - d,
        h0_ref,
        om_ref,
        ol_ref,
    ))?;
    let a0 = cg(cosmology::lcdm_scale_factor(t_now, h0_ref, om_ref, ol_ref))?;
    let ap = cg(cosmology::lcdm_scale_factor(
        t_now + d,
        h0_ref,
        om_ref,
        ol_ref,
    ))?;
    let a_dot = (ap - am) / (2.0 * d);
    let a_ddot = (ap - 2.0 * a0 + am) / (d * d);
    let q_num = -a0 * a_ddot / (a_dot * a_dot);
    let q0_expected = om_ref / 2.0 - ol_ref;

    // Test 3: acceleration onset a^3 = Om/(2 Ol) from bisection on q(a).
    let (mut lo, mut hi) = (0.1_f64, 1.0_f64);
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        let q = cg(cosmology::deceleration_parameter(mid, om_ref, -1.0, 0.0))?;
        if q > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let a_acc = 0.5 * (lo + hi);
    let a_acc_expected = (om_ref / (2.0 * ol_ref)).cbrt();

    // Test 4: luminosity distance vs independent RK4 integration of dDc/dz.
    let z_test = 1.0_f64;
    let n_rk = 4000_usize;
    let dz = z_test / n_rk as f64;
    let mut dc = 0.0_f64;
    for i in 0..n_rk {
        let z = i as f64 * dz;
        let g = |zz: f64| {
            let aa = 1.0 / (1.0 + zz);
            c / (h0 * cosmology::hubble_e2(aa, om, w0, wa).unwrap_or(1.0).sqrt())
        };
        let k1 = g(z);
        let k2 = g(z + 0.5 * dz);
        let k3 = g(z + 0.5 * dz);
        let k4 = g(z + dz);
        dc += dz / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let dl_rk = (1.0 + z_test) * dc;
    let dl_model = cg(cosmology::luminosity_distance(
        z_test,
        Frequency::new(h0),
        om,
        w0,
        wa,
        c,
    ))?
    .value();

    // Test 5: CPL continuity d ln rho_DE / d ln a = -3(1+w(a)).
    let a_c = 0.5_f64;
    let h = 1e-5_f64;
    let rho_hi = cg(cosmology::de_density_ratio(a_c * (1.0 + h), -0.9, 0.2))?;
    let rho_lo = cg(cosmology::de_density_ratio(a_c * (1.0 - h), -0.9, 0.2))?;
    let dlnrho_dlna = (rho_hi.ln() - rho_lo.ln()) / ((1.0 + h).ln() - (1.0 - h).ln());
    let w = cg(cosmology::w_de(a_c, -0.9, 0.2))?;
    let continuity = -3.0 * (1.0 + w);

    Ok(LabOutput {
        series: vec![
            Series::new("scale_factor", "time (Gyr)", "scale factor a", scale),
            Series::new(
                "luminosity_distance",
                "redshift z",
                "luminosity distance (Mpc)",
                dist,
            ),
        ],
        checks: vec![
            Check::relative(
                "RK4 a(t) / analytic sinh^(2/3) scale factor (1)",
                &["PH-18-026"],
                (
                    Evidence::Convergence,
                    "RK4 on da/dt = a H0 sqrt(Om a^-3 + Ol) from a=0.05 to a=1 vs (Om/Ol)^(1/3) sinh^(2/3)(1.5 sqrt(Ol) H0 t)",
                ),
                a_num,
                1.0,
                1e-6,
            ),
            Check::relative(
                "q0 from finite differences of a(t) / (Om/2 - Ol) (1)",
                &["PH-18-026"],
                (
                    Evidence::Convergence,
                    "central differences of analytic a(t) at t(a=1) give q0 = -a a''/a'^2",
                ),
                q_num,
                q0_expected,
                1e-4,
            ),
            Check::relative(
                "acceleration onset a^3 / Om/(2 Ol) (1)",
                &["PH-18-026"],
                (
                    Evidence::Analytic,
                    "q(a)=0 for flat LCDM when Om a^-3 = 2 Ol, i.e. a^3 = Om/(2 Ol)",
                ),
                a_acc,
                a_acc_expected,
                1e-8,
            ),
            Check::relative(
                "luminosity distance at z=1: Simpson / RK4 integration (m)",
                &["PH-18-026"],
                (
                    Evidence::Convergence,
                    "RK4 integration of dD_c/dz = c/(H0 E(z)) compared with Simpson comoving integral times (1+z)",
                ),
                dl_model,
                dl_rk,
                1e-5,
            ),
            Check::relative(
                "CPL continuity d ln rho_DE/d ln a / (-3(1+w(a))) (1)",
                &["PH-18-026"],
                (
                    Evidence::Analytic,
                    "finite difference of a^(-3(1+w0+wa)) exp(-3 wa(1-a)) equals -3(1+w0+wa(1-a)) at a=0.5",
                ),
                dlnrho_dlna,
                continuity,
                1e-6,
            ),
        ],
        warnings: vec![
            "平坦 ΛCDM/CPL、放射の項は無視。H0 と Ω の値は Planck 2018 の代表値（未照合）。"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// galaxy collision (restricted three-body)
// ---------------------------------------------------------------------------

fn galaxy_collision_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let m1 = p.si_value(COL_M1)?;
    let ratio = p.get_f64(COL_RATIO)?;
    let sep = p.si_value(COL_SEP)?;
    let disk_ratio = p.get_f64(COL_DISK)?;
    let phase = p.si_value(COL_PHASE)?;
    let m2 = m1 * ratio;
    let total = m1 + m2;
    let omega = (g * total / sep.powi(3)).sqrt();
    let mu = m2 / total;
    let x1 = -mu * sep;
    let x2 = (1.0 - mu) * sep;
    let softening = 0.05 * sep;

    // Initial test particles: disk around each galaxy.
    let rng = Rng::new(17, 0);
    let mut particles: Vec<([f64; 6], f64)> = Vec::new(); // pos, vel, galaxy mass
    let n1 = 160_usize;
    let n2 = 80_usize;
    let setup_disk =
        |n: usize, cx: f64, mass: f64, r_max: f64, offset: u32, rng: &Rng| -> Vec<[f64; 6]> {
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let idx = offset + i as u32;
                let rr = r_max * (0.15 + 0.85 * rng.uniform_f64(idx, 0, 0).sqrt());
                let ang = TAU * rng.uniform_f64(idx, 0, 1) + phase;
                let px = cx + rr * ang.cos();
                let py = rr * ang.sin();
                let vc = (g * mass / rr).sqrt();
                let vix = -vc * ang.sin();
                let viy = vc * ang.cos();
                // subtract rotating-frame velocity Omega x r (origin at barycentre)
                let vrx = vix + omega * py;
                let vry = viy - omega * px;
                out.push([px, py, vrx, vry, 0.0, 0.0]);
            }
            out
        };
    for q in setup_disk(n1, x1, m1, disk_ratio * sep, 0, &rng) {
        particles.push((q, m1));
    }
    for q in setup_disk(n2, x2, m2, 0.5 * disk_ratio * sep, 1000, &rng) {
        particles.push((q, m2));
    }
    // Period and final time: 1.2 binary periods.
    let period = TAU / omega;
    let t_final = 0.75 * period;
    let n_steps = 400_usize;
    let dt = t_final / n_steps as f64;
    let acc = |pos: [f64; 2], vel: [f64; 2]| -> [f64; 2] {
        cosmology::rotating_cr3bp_acceleration(pos, vel, m1, m2, sep, softening, g)
            .unwrap_or([0.0, 0.0])
    };
    let n_total = particles.len();
    let mut pos: Vec<[f64; 2]> = particles.iter().map(|q| [q.0[0], q.0[1]]).collect();
    let mut vel: Vec<[f64; 2]> = particles.iter().map(|q| [q.0[2], q.0[3]]).collect();
    for _ in 0..n_steps {
        for i in 0..n_total {
            let p0 = pos[i];
            let v0 = vel[i];
            let a0 = acc(p0, v0);
            let p1 = [p0[0] + 0.5 * dt * v0[0], p0[1] + 0.5 * dt * v0[1]];
            let v1 = [v0[0] + 0.5 * dt * a0[0], v0[1] + 0.5 * dt * a0[1]];
            let a1 = acc(p1, v1);
            let p2 = [p0[0] + 0.5 * dt * v1[0], p0[1] + 0.5 * dt * v1[1]];
            let v2 = [v0[0] + 0.5 * dt * a1[0], v0[1] + 0.5 * dt * a1[1]];
            let a2 = acc(p2, v2);
            let p3 = [p0[0] + dt * v2[0], p0[1] + dt * v2[1]];
            let v3 = [v0[0] + dt * a2[0], v0[1] + dt * a2[1]];
            let a3 = acc(p3, v3);
            pos[i] = [
                p0[0] + dt / 6.0 * (v0[0] + 2.0 * v1[0] + 2.0 * v2[0] + v3[0]),
                p0[1] + dt / 6.0 * (v0[1] + 2.0 * v1[1] + 2.0 * v2[1] + v3[1]),
            ];
            vel[i] = [
                v0[0] + dt / 6.0 * (a0[0] + 2.0 * a1[0] + 2.0 * a2[0] + a3[0]),
                v0[1] + dt / 6.0 * (a0[1] + 2.0 * a1[1] + 2.0 * a2[1] + a3[1]),
            ];
        }
    }

    // Jacobi constant conservation on a test particle.
    let jac0 = cosmology::jacobi_integral(
        [particles[0].0[0], particles[0].0[1]],
        [particles[0].0[2], particles[0].0[3]],
        m1,
        m2,
        sep,
        softening,
        g,
    );
    let jac1 = cosmology::jacobi_integral(pos[0], vel[0], m1, m2, sep, softening, g);

    // Two-body Kepler period with weak softening: integrate relative orbit.
    let sep_check = sep;
    let m_total = total;
    let soft = 1e-4 * sep;
    let t_period = TAU * (sep_check.powi(3) / (g * m_total)).sqrt();
    let mut rel_p = [sep_check, 0.0_f64];
    let v_circ = (g * m_total / sep_check).sqrt();
    let mut rel_v = [0.0_f64, v_circ];
    let steps_k = 4000_usize;
    let dt_k = t_period / steps_k as f64;
    // Leapfrog on the relative orbit with Plummer softening.
    let mut energy0 = 0.0;
    let mut energy1 = 0.0;
    for step in 0..=steps_k {
        let r2 = rel_p[0] * rel_p[0] + rel_p[1] * rel_p[1] + soft * soft;
        let ke = 0.5 * (rel_v[0] * rel_v[0] + rel_v[1] * rel_v[1]);
        if step == 0 {
            energy0 = ke - g * m_total / r2.sqrt();
        }
        if step == steps_k {
            energy1 = ke - g * m_total / r2.sqrt();
            break;
        }
        let a = [
            -g * m_total * rel_p[0] / (r2 * r2.sqrt()),
            -g * m_total * rel_p[1] / (r2 * r2.sqrt()),
        ];
        rel_v[0] += 0.5 * dt_k * a[0];
        rel_v[1] += 0.5 * dt_k * a[1];
        rel_p[0] += dt_k * rel_v[0];
        rel_p[1] += dt_k * rel_v[1];
        let r2n = rel_p[0] * rel_p[0] + rel_p[1] * rel_p[1] + soft * soft;
        rel_v[0] += 0.5 * dt_k * (-g * m_total * rel_p[0] / (r2n * r2n.sqrt()));
        rel_v[1] += 0.5 * dt_k * (-g * m_total * rel_p[1] / (r2n * r2n.sqrt()));
    }
    let kepler_error = ((rel_p[0] - sep_check).powi(2) + rel_p[1] * rel_p[1]).sqrt() / sep_check;
    let _ = (kepler_error, energy0, energy1);

    // Render Camera image: star light at 5500 K; particle counts per pixel.
    let w = 128_usize;
    let max_extent = pos
        .iter()
        .map(|p| p[0].hypot(p[1]))
        .fold(0.0_f64, f64::max)
        .max(softening);
    let side = 2.1 * max_extent;
    let mut counts = vec![0.0_f64; w * w];
    let mut direct_second = 0.0_f64;
    let mut direct_mass = 0.0_f64;
    for (i, p) in pos.iter().enumerate() {
        // weight galaxy 2 (index >= n1) by mass ratio to show both galaxies
        let weight = if i < n1 { 1.0 } else { ratio.max(0.15) };
        let fx = (p[0] / side + 0.5) * w as f64 - 0.5;
        let fy = (p[1] / side + 0.5) * w as f64 - 0.5;
        let ix = fx.floor() as isize;
        let iy = fy.floor() as isize;
        if ix >= 0 && ix < w as isize && iy >= 0 && iy < w as isize {
            // bilinear deposit
            let tx = fx - ix as f64;
            let ty = fy - iy as f64;
            for (dx, dy, wgt) in [
                (0, 0, (1.0 - tx) * (1.0 - ty)),
                (1, 0, tx * (1.0 - ty)),
                (0, 1, (1.0 - tx) * ty),
                (1, 1, tx * ty),
            ] {
                let xi = ix + dx;
                let yi = iy + dy;
                if xi >= 0 && xi < w as isize && yi >= 0 && yi < w as isize {
                    counts[yi as usize * w + xi as usize] += weight * wgt;
                }
            }
        }
        let px = (p[0] / side + 0.5) * w as f64 - 0.5;
        let py = (p[1] / side + 0.5) * w as f64 - 0.5;
        direct_second += weight * ((px - 63.5).powi(2) + (py - 63.5).powi(2));
        direct_mass += weight;
    }
    direct_second /= direct_mass;
    let max_count = counts.iter().cloned().fold(0.0_f64, f64::max).max(1e-300);
    let chroma = blackbody_chroma(5500.0);
    let xyz: Vec<[f64; 3]> = counts
        .iter()
        .map(|c| {
            let lum = c / max_count;
            [chroma[0] * lum, chroma[1] * lum, chroma[2] * lum]
        })
        .collect();
    let image = LabImage::from_xyz(
        "galaxy_collision",
        "制限三体問題の試験粒子分布（星の光 5500 K、1.2 倍の分離長の視野）",
        w,
        w,
        &xyz,
        1.0,
    )?;
    // Pixel readback: luminance-weighted second moment of pixel coordinates.
    let mut lum_sum = 0.0;
    let mut lum_second = 0.0;
    for j in 0..w {
        for i in 0..w {
            let l = pixel_luma(image.pixels[j * w + i]);
            lum_sum += l;
            lum_second += l * ((i as f64 - 63.5).powi(2) + (j as f64 - 63.5).powi(2));
        }
    }
    let measured_second = lum_second / lum_sum;

    Ok(LabOutput {
        images: vec![image],
        series: vec![],
        checks: vec![
            Check::absolute(
                "relative Jacobi drift |dC/C| (1)",
                &["PH-18-050"],
                (
                    Evidence::Invariant,
                    "Jacobi integral C = v^2 - Omega^2 r^2 + 2 Phi of the circular restricted three-body problem",
                ),
                ((jac1 - jac0) / jac0).abs(),
                0.0,
                2e-4,
            ),
            Check::relative(
                "two-body orbit energy drift after one period / (m^2 s^-2)",
                &["PH-18-050"],
                (
                    Evidence::Invariant,
                    "symplectic leapfrog on a circular Plummer-softened two-body orbit conserves energy",
                ),
                energy1.abs(),
                energy0.abs(),
                1e-4,
            ),
            Check::relative(
                "two-body orbit returns to its initial separation after T=2pi sqrt(d^3/GM) (m)",
                &["PH-18-050"],
                (
                    Evidence::Analytic,
                    "one Kepler period T = 2 pi sqrt(d^3/(G(m1+m2))) with small softening",
                ),
                rel_p[0].hypot(rel_p[1]),
                sep_check,
                2e-3,
            ),
            Check::relative(
                "image-second-moment / particle-second-moment (pixels^2)",
                &["PH-18-050"],
                (
                    Evidence::Convergence,
                    "luminance-weighted pixel second moment read back from the image vs direct weighted particle positions",
                ),
                measured_second,
                direct_second,
                0.08,
            ),
        ],
        warnings: vec![
            "銀河は Plummer 軟化付きの質点二体＋試験粒子（制限三体、円軌道）。N 体の自己重力とガスは含まない。"
                .to_string(),
            "速度・質量比は非対称 1:3 の実験室設定。".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// large-scale structure
// ---------------------------------------------------------------------------

fn lss_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let h0 = p.si_value(H0)?;
    let om = p.get_f64(OMEGA_M)?;
    let sigma8 = p.get_f64(SIGMA8)?;
    let ns = p.get_f64(N_S)?;
    let amp = p.si_value(ZEL_AMP)?;
    let scale = p.get_f64(ZEL_SCALE)?;
    let side = p.si_value(ZEL_BOX)?;
    let h = hubble_h(h0);
    let r8_mpc = 8.0 / h; // 8 h^-1 Mpc in Mpc

    let sigma_sq = |amplitude: f64, n: usize| -> f64 {
        let ln_k_min = (1.0e-4_f64).ln();
        let ln_k_max = (1.0e3_f64).ln();
        simpson(ln_k_min, ln_k_max, n, &|ln_k| {
            let k = ln_k.exp();
            let pk = cosmology::power_spectrum(k, amplitude, ns, om, h).unwrap_or(0.0);
            let x = k * r8_mpc;
            let w = cosmology::tophat_window(x);
            k.powi(3) * pk * w * w / (2.0 * PI * PI)
        })
    };
    let shape_integral = sigma_sq(1.0, 4000);
    let amplitude = sigma8 * sigma8 / shape_integral;
    let s8_check = sigma_sq(amplitude, 8000).sqrt();

    let mut pk_curve = Vec::with_capacity(120);
    for i in 0..=119 {
        let k = 1.0e-3 * (1.0e4_f64).powf(i as f64 / 119.0);
        let pk = cg(cosmology::power_spectrum(k, amplitude, ns, om, h))?;
        pk_curve.push((k, pk));
    }

    // Growth factor curve and EdS check.
    let mut growth = Vec::with_capacity(100);
    for i in 0..=99 {
        let a = 0.05 + 0.95 * i as f64 / 99.0;
        let d = cg(cosmology::growth_factor(a, om))?;
        growth.push((a, d));
    }
    let mut eds_err = 0.0_f64;
    for a in [0.2_f64, 0.5, 1.0] {
        let d = cg(cosmology::growth_factor(a, 1.0))?;
        eds_err = eds_err.max((d - a).abs() / a);
    }

    // Zeldovich map: paint 128x128 Lagrangian grid into 128x128 Camera image.
    let w = 128_usize;
    let kgrid = 128_usize;
    let k_wave = TAU / side;
    let disp_amp = amp * scale;
    let mut counts = vec![0.0_f64; w * w];
    let mut direct_second = 0.0_f64;
    let mut direct_mass = 0.0_f64;
    for jq in 0..kgrid {
        for iq in 0..kgrid {
            let qx = (iq as f64 + 0.5) / kgrid as f64 * side - 0.5 * side;
            let qy = (jq as f64 + 0.5) / kgrid as f64 * side - 0.5 * side;
            let (x, _jac) = cg(cosmology::zeldovich([qx, qy], disp_amp, k_wave))?;
            // periodic wrap into [-side/2, side/2)
            let wx = (x[0] + 0.5 * side).rem_euclid(side) - 0.5 * side;
            let wy = (x[1] + 0.5 * side).rem_euclid(side) - 0.5 * side;
            let ix = (((wx / side + 0.5) * w as f64).floor() as isize).clamp(0, w as isize - 1);
            let iy = (((wy / side + 0.5) * w as f64).floor() as isize).clamp(0, w as isize - 1);
            counts[iy as usize * w + ix as usize] += 1.0;
            let px = (wx / side + 0.5) * w as f64 - 0.5;
            let py = (wy / side + 0.5) * w as f64 - 0.5;
            direct_second += (px - 63.5).powi(2) + (py - 63.5).powi(2);
            direct_mass += 1.0;
        }
    }
    direct_second /= direct_mass;
    let max_count = counts.iter().cloned().fold(0.0_f64, f64::max).max(1.0);
    let chroma = blackbody_chroma(5500.0);
    let xyz: Vec<[f64; 3]> = counts
        .iter()
        .map(|c| {
            let lum = c / max_count;
            [chroma[0] * lum, chroma[1] * lum, chroma[2] * lum]
        })
        .collect();
    let image = LabImage::from_xyz(
        "zeldovich_structure",
        "Zeldovich 近似の密度場（銀河の光 5500 K、128×128、周期箱）",
        w,
        w,
        &xyz,
        1.0,
    )?;
    let mut lum_sum = 0.0;
    let mut lum_second = 0.0;
    for j in 0..w {
        for i in 0..w {
            let l = pixel_luma(image.pixels[j * w + i]);
            lum_sum += l;
            lum_second += l * ((i as f64 - 63.5).powi(2) + (j as f64 - 63.5).powi(2));
        }
    }
    let measured_second = lum_second / lum_sum;

    // Jacobian check by finite differences of the displacement.
    let q0 = [0.13 * side, -0.07 * side];
    let (_, jac_model) = cg(cosmology::zeldovich(q0, disp_amp, k_wave))?;
    let hh = 1e-4 * side / TAU;
    let (xp_x, _) = cg(cosmology::zeldovich([q0[0] + hh, q0[1]], disp_amp, k_wave))?;
    let (xm_x, _) = cg(cosmology::zeldovich([q0[0] - hh, q0[1]], disp_amp, k_wave))?;
    let (xp_y, _) = cg(cosmology::zeldovich([q0[0], q0[1] + hh], disp_amp, k_wave))?;
    let (xm_y, _) = cg(cosmology::zeldovich([q0[0], q0[1] - hh], disp_amp, k_wave))?;
    let fxx = (xp_x[0] - xm_x[0]) / (2.0 * hh);
    let fyx = (xp_x[1] - xm_x[1]) / (2.0 * hh);
    let fxy = (xp_y[0] - xm_y[0]) / (2.0 * hh);
    let fyy = (xp_y[1] - xm_y[1]) / (2.0 * hh);
    let jac_fd = fxx * fyy - fxy * fyx;
    // Linear limit at a tiny amplitude: delta = 1/detF - 1 ~ -div Psi.
    let eps_amp = disp_amp * 1e-4;
    let (_, jac_small) = cg(cosmology::zeldovich(q0, eps_amp, k_wave))?;
    let delta_small = 1.0 / jac_small - 1.0;
    let (sp_x, _) = cg(cosmology::zeldovich([q0[0] + hh, q0[1]], eps_amp, k_wave))?;
    let (sm_x, _) = cg(cosmology::zeldovich([q0[0] - hh, q0[1]], eps_amp, k_wave))?;
    let (sp_y, _) = cg(cosmology::zeldovich([q0[0], q0[1] + hh], eps_amp, k_wave))?;
    let (sm_y, _) = cg(cosmology::zeldovich([q0[0], q0[1] - hh], eps_amp, k_wave))?;
    let div_small = (sp_x[0] - sm_x[0]) / (2.0 * hh) - 1.0 + (sp_y[1] - sm_y[1]) / (2.0 * hh) - 1.0;
    let linear_small = -div_small;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "matter_power_spectrum",
                "wavenumber k (Mpc^-1)",
                "P(k) (Mpc^3)",
                pk_curve,
            ),
            Series::new("growth_factor", "scale factor a", "D(a)", growth),
        ],
        checks: vec![
            Check::absolute(
                "Einstein-de Sitter max |D(a)/a - 1| (1)",
                &["PH-18-051"],
                (
                    Evidence::Analytic,
                    "for Omega_m = 1 the linear growth factor is D(a) = a",
                ),
                eds_err,
                0.0,
                1e-6,
            ),
            Check::relative(
                "sigma8 from the power spectrum integral / sigma8 parameter (1)",
                &["PH-18-051"],
                (
                    Evidence::Convergence,
                    "8000-point wider Simpson integral compared with the 4000-point normalisation integral",
                ),
                s8_check,
                sigma8,
                2e-3,
            ),
            Check::relative(
                "Zeldovich determinant / finite-difference determinant (1)",
                &["PH-18-051"],
                (
                    Evidence::Convergence,
                    "central finite-difference Jacobian of x(q) = q + Psi(q) compared with the model determinant",
                ),
                jac_model,
                jac_fd,
                1e-6,
            ),
            Check::relative(
                "Zeldovich linear limit delta_small / (-div Psi) (1)",
                &["PH-18-051"],
                (
                    Evidence::Analytic,
                    "for tiny displacement delta = 1/detF - 1 equals -div Psi to first order",
                ),
                delta_small,
                linear_small,
                2e-3,
            ),
            Check::relative(
                "image-second-moment / particle-second-moment (pixels^2)",
                &["PH-18-051"],
                (
                    Evidence::Convergence,
                    "luminance-weighted pixel second moment read back from the image vs direct mapped particle positions",
                ),
                measured_second,
                direct_second,
                0.08,
            ),
        ],
        warnings: vec![
            "線形成長と Zeldovich 近似（1 次）のみ。N 体の非線形計算とバイアスは含まない。"
                .to_string(),
            "テスト用の 2 モード周期変位場。".to_string(),
        ],
        ..LabOutput::default()
    })
}
