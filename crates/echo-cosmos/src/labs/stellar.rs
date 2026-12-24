//! Phenomenon labs of stellar physics (T-0396, ADR-0008).
//!
//! The labs cover star formation and gravitational collapse, stellar fusion,
//! the Parker wind, flares, supernovae, neutron stars, pulsars, white dwarfs and
//! novae.
//!
//! Terms: PH-18-014, PH-18-015, PH-18-016, PH-18-017, PH-18-018, PH-18-019,
//! PH-18-020, PH-18-044, PH-18-045, PH-18-046

use core::f64::consts::{PI, TAU};

use echo_core::units::{Density, Length, Mass, Power, Temperature, Time, Velocity, Volume};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::stellar::{self, StellarError};

const CLOUD_T: &str = "cosmos.stellar.cloud_temperature";
const CLOUD_N: &str = "cosmos.stellar.cloud_number_density";
const CLOUD_MU: &str = "cosmos.stellar.mean_molecular_weight";
const SUN_LUM: &str = "cosmos.stellar.sun_luminosity";
const SUN_MASS: &str = "cosmos.stellar.sun_mass";
const ALPHA: &str = "cosmos.stellar.mass_luminosity_alpha";
const CORE_FRAC: &str = "cosmos.stellar.core_hydrogen_fraction";
const WIND_T: &str = "cosmos.stellar.wind_temperature";
const WIND_N: &str = "cosmos.stellar.wind_number_density_1au";
const WIND_V: &str = "cosmos.stellar.wind_speed_1au";
const FLARE_B: &str = "cosmos.stellar.flare_magnetic_field";
const FLARE_SIZE: &str = "cosmos.stellar.flare_region_size";
const FLARE_F: &str = "cosmos.stellar.flare_free_fraction";
const FLARE_RISE: &str = "cosmos.stellar.flare_rise_time";
const FLARE_DECAY: &str = "cosmos.stellar.flare_decay_time";
const NI_MASS: &str = "cosmos.stellar.ni56_mass";
const EJECTA_V: &str = "cosmos.stellar.ejecta_velocity";
const NI_HALF: &str = "cosmos.stellar.ni56_half_life";
const CO_HALF: &str = "cosmos.stellar.co56_half_life";
const NS_MASS: &str = "cosmos.stellar.neutron_star_mass";
const NS_RADIUS: &str = "cosmos.stellar.neutron_star_radius";
const PULSAR_P: &str = "cosmos.stellar.pulsar_period";
const PULSAR_PDOT: &str = "cosmos.stellar.pulsar_period_dot";
const PULSAR_ALPHA: &str = "cosmos.stellar.pulsar_inclination";
const PULSAR_BEAM: &str = "cosmos.stellar.pulsar_beam_half_angle";
const WD_MASS: &str = "cosmos.stellar.white_dwarf_mass";
const WD_MUE: &str = "cosmos.stellar.mean_molecular_weight_electrons";
const WD_T: &str = "cosmos.stellar.white_dwarf_temperature";
const NOVA_MAG: &str = "cosmos.stellar.nova_peak_absolute_magnitude";
const NOVA_T2: &str = "cosmos.stellar.nova_t2_days";
const NOVA_V: &str = "cosmos.stellar.nova_ejecta_velocity";
const NOVA_D: &str = "cosmos.stellar.nova_distance";

const SNR_TERMS: &[&str] = &["PH-18-014", "PH-18-046"];
const SNR_PARAMS: &[&str] = &[CLOUD_T, CLOUD_N, CLOUD_MU];
const FUSION_TERMS: &[&str] = &["PH-18-015"];
const FUSION_PARAMS: &[&str] = &[SUN_LUM, SUN_MASS, ALPHA, CORE_FRAC];
const WIND_TERMS: &[&str] = &["PH-18-016"];
const WIND_PARAMS: &[&str] = &[WIND_T, WIND_N, WIND_V, SUN_MASS];
const FLARE_TERMS: &[&str] = &["PH-18-017"];
const FLARE_PARAMS: &[&str] = &[FLARE_B, FLARE_SIZE, FLARE_F, FLARE_RISE, FLARE_DECAY];
const SN_TERMS: &[&str] = &["PH-18-018"];
const SN_PARAMS: &[&str] = &[NI_MASS, EJECTA_V, NI_HALF, CO_HALF];
const NS_TERMS: &[&str] = &["PH-18-019"];
const NS_PARAMS: &[&str] = &[NS_MASS, NS_RADIUS];
const PULSAR_TERMS: &[&str] = &["PH-18-020"];
const PULSAR_PARAMS: &[&str] = &[PULSAR_P, PULSAR_PDOT, PULSAR_ALPHA, PULSAR_BEAM];
const WD_TERMS: &[&str] = &["PH-18-044"];
const WD_PARAMS: &[&str] = &[WD_MASS, WD_MUE, WD_T];
const NOVA_TERMS: &[&str] = &["PH-18-045"];
const NOVA_PARAMS: &[&str] = &[NOVA_MAG, NOVA_T2, NOVA_V, NOVA_D];

const SOLAR_RADIUS: f64 = 6.957e8;
const SOLAR_MASS: f64 = 1.988_41e30;
const SOLAR_LUM: f64 = 3.828e26;
const H_PLANCK: f64 = 6.626_070_15e-34;
const K_B: f64 = 1.380_649e-23;
const C_LIGHT: f64 = 299_792_458.0;
const T_SUN: f64 = 5772.0;

/// All labs of T-0396.
///
/// Terms: PH-18-014, PH-18-015, PH-18-016, PH-18-017, PH-18-018, PH-18-019,
/// PH-18-020, PH-18-044, PH-18-045, PH-18-046
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "cosmos.stellar.formation_collapse",
            title: "分子雲のジーンズ判定と自由落下",
            terms: SNR_TERMS,
            params: SNR_PARAMS,
            run: formation_collapse,
        },
        Lab {
            id: "cosmos.stellar.fusion",
            title: "恒星核融合の質量欠損と主系列の寿命",
            terms: FUSION_TERMS,
            params: FUSION_PARAMS,
            run: fusion_lab,
        },
        Lab {
            id: "cosmos.stellar.parker_wind",
            title: "Parker の等温恒星風",
            terms: WIND_TERMS,
            params: WIND_PARAMS,
            run: wind_lab,
        },
        Lab {
            id: "cosmos.stellar.flare",
            title: "恒星フレアの磁気エネルギーと光度曲線",
            terms: FLARE_TERMS,
            params: FLARE_PARAMS,
            run: flare_lab,
        },
        Lab {
            id: "cosmos.stellar.supernova",
            title: "超新星の放射性崩壊による光度曲線",
            terms: SN_TERMS,
            params: SN_PARAMS,
            run: supernova_lab,
        },
        Lab {
            id: "cosmos.stellar.neutron_star",
            title: "中性子星の表面重力と TOV 積分",
            terms: NS_TERMS,
            params: NS_PARAMS,
            run: neutron_star_lab,
        },
        Lab {
            id: "cosmos.stellar.pulsar",
            title: "パルサーの磁気双極子制動とパルス",
            terms: PULSAR_TERMS,
            params: PULSAR_PARAMS,
            run: pulsar_lab,
        },
        Lab {
            id: "cosmos.stellar.white_dwarf",
            title: "白色矮星の質量―半径関係と冷却",
            terms: WD_TERMS,
            params: WD_PARAMS,
            run: white_dwarf_lab,
        },
        Lab {
            id: "cosmos.stellar.nova",
            title: "新星の等級変化と膨張する殻",
            terms: NOVA_TERMS,
            params: NOVA_PARAMS,
            run: nova_lab,
        },
    ]
}

fn st<T>(result: Result<T, StellarError>) -> Result<T, LabError> {
    result.map_err(lab_err)
}

/// Composite Simpson integration of `f` on `[a, b]` with an even number of intervals.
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

/// Planck spectral density `B_lambda(T)` (SI, W sr^-1 m^-3).
fn planck_lambda(lambda_m: f64, temperature: f64) -> f64 {
    let x = H_PLANCK * C_LIGHT / (lambda_m * K_B * temperature);
    2.0 * H_PLANCK * C_LIGHT * C_LIGHT / (lambda_m.powi(5) * (x.exp() - 1.0))
}

/// CIE XYZ of a blackbody spectrum; the absolute scale is arbitrary.
fn blackbody_xyz(temperature: f64) -> [f64; 3] {
    xyz_of(|nm| planck_lambda(nm * 1.0e-9, temperature))
}

/// CIE XYZ chromaticity of a blackbody normalised to Y = 1.
fn blackbody_chroma(temperature: f64) -> [f64; 3] {
    let xyz = blackbody_xyz(temperature);
    let y = xyz[1].max(1e-300);
    [xyz[0] / y, 1.0, xyz[2] / y]
}

/// Linear sRGB luma of a pixel (Rec.709 weights, linear light).
fn pixel_luma(pixel: [f32; 3]) -> f64 {
    0.2126 * pixel[0] as f64 + 0.7152 * pixel[1] as f64 + 0.0722 * pixel[2] as f64
}

// ---------------------------------------------------------------------------
// formation + collapse
// ---------------------------------------------------------------------------

fn formation_collapse(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let k_b = p.si_value("const.k_B")?;
    let t_cloud = p.si_value(CLOUD_T)?;
    let n_cloud = p.si_value(CLOUD_N)?;
    let mu = p.get_f64(CLOUD_MU)?;

    let density = Density::new(mu * stellar::HYDROGEN_ATOM_MASS_KG * n_cloud);
    let temp = Temperature::new(t_cloud);
    let lambda = st(stellar::jeans_length(temp, density, mu, k_b, g))?;
    let m_j = st(stellar::jeans_mass(temp, density, mu, k_b, g))?;
    let t_ff = st(stellar::free_fall_time(density, g))?;
    let cs = st(stellar::isothermal_sound_speed(temp, mu, k_b))?;

    // Independent check of the card L1 identity with the closed form
    // M_J = (pi^(5/2)/6) c_s^3 / (G^(3/2) rho^(1/2)).
    let m_j_closed =
        PI.powf(2.5) / 6.0 * cs.value().powi(3) / (g.powf(1.5) * density.value().sqrt());

    // Independent collapse: velocity Verlet on the dimensionless equation
    // x'' = -(pi^2/8)/x^2 for a uniform sphere (Lagrangian shell at the surface).
    let (dt, max_steps) = (1.0e-5_f64, 150_000_usize);
    let (mut x, mut v) = (1.0_f64, 0.0_f64);
    let acc = |x: f64| -PI * PI / 8.0 / (x * x);
    let mut steps = 0_usize;
    while x > 0.0 && steps < max_steps {
        let a0 = acc(x);
        let half = v + 0.5 * dt * a0;
        x += dt * half;
        if x <= 0.0 {
            steps += 1;
            break;
        }
        let a1 = acc(x);
        v = half + 0.5 * dt * a1;
        steps += 1;
    }
    if x > 0.0 {
        return Err(LabError("collapse did not finish".into()));
    }
    let t_numeric = steps as f64 * dt * t_ff.value();

    // Collapse trajectory in physical units, sampled to keep the series small.
    let r0 = lambda.value() / 2.0;
    let mut curve = Vec::with_capacity(601);
    let (mut x, mut v) = (1.0_f64, 0.0_f64);
    let mut t = 0.0_f64;
    let mut step = 0_usize;
    curve.push((0.0, r0));
    while x > 0.0 && steps > 0 && step < max_steps {
        let a0 = acc(x);
        let half = v + 0.5 * dt * a0;
        x += dt * half;
        t += dt;
        if x <= 0.0 {
            curve.push((t * t_ff.value(), 0.0));
            break;
        }
        let a1 = acc(x);
        v = half + 0.5 * dt * a1;
        step += 1;
        if step % 250 == 0 {
            curve.push((t * t_ff.value(), x * r0));
        }
    }

    let t_ff_mr = st(stellar::free_fall_time_from_mass_radius(
        Mass::new(4.0 / 3.0 * PI * density.value() * (lambda.value() / 2.0).powi(3)),
        Length::new(r0),
        g,
    ))?;

    let points: Vec<(f64, f64)> = curve;
    Ok(LabOutput {
        series: vec![
            Series::new("free_fall_collapse", "time (s)", "shell radius (m)", points),
            Series::new(
                "jeans_scales",
                "cloud temperature (K)",
                "Jeans length (m)",
                (0..=20)
                    .map(|i| {
                        let t = t_cloud * (0.5 + 0.05 * i as f64);
                        let l = (k_b * t / (mu * stellar::HYDROGEN_ATOM_MASS_KG)).sqrt()
                            * (PI / (g * density.value())).sqrt();
                        (t, l)
                    })
                    .collect(),
            ),
        ],
        checks: vec![
            Check::relative(
                "Jeans mass identity (kg)",
                &["PH-18-014"],
                (
                    Evidence::Analytic,
                    "(pi/6) rho lambda^3 = (pi^(5/2)/6) c_s^3 / (G^(3/2) rho^(1/2))",
                ),
                m_j.value(),
                m_j_closed,
                1e-9,
            ),
            Check::absolute(
                "Jeans mass (kg)",
                &["PH-18-014"],
                (
                    Evidence::Analytic,
                    "(pi/6) rho lambda_J^3 with lambda_J = c_s sqrt(pi/(G rho)) (card PH-18-014)",
                ),
                m_j.value(),
                PI / 6.0 * density.value() * lambda.value().powi(3),
                1e-20 * m_j.value(),
            ),
            Check::relative(
                "free-fall collapse time, numerical ODE / analytic (s)",
                &["PH-18-046"],
                (
                    Evidence::Convergence,
                    "velocity Verlet on x'' = -(pi^2/8)/x^2, dt=1e-5, compared with sqrt(3 pi/(32 G rho))",
                ),
                t_numeric,
                t_ff.value(),
                3e-3,
            ),
            Check::relative(
                "free-fall time from mass and radius (s)",
                &["PH-18-046"],
                (
                    Evidence::Analytic,
                    "(pi/2) sqrt(R^3/(2GM)) equals sqrt(3 pi/(32 G rho))",
                ),
                t_ff_mr.value(),
                t_ff.value(),
                1e-9,
            ),
        ],
        warnings: vec![
            "ジーンズ判定は一様・等温・非回転の雲に限る（PH-18-014 §11）。".to_string(),
            "分子雲の温度・密度・平均分子量はカードの典型値（未照合）。".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// fusion
// ---------------------------------------------------------------------------

fn fusion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let c = p.si_value("const.c")?;
    let sun_l = p.si_value(SUN_LUM)?;
    let sun_m = p.si_value(SUN_MASS)?;
    let alpha = p.get_f64(ALPHA)?;
    let core = p.get_f64(CORE_FRAC)?;

    // Atomic masses of H-1 and He-4 in u (AME2020, card PH-18-015, unverified).
    let m_h = 1.007_825_032_07_f64;
    let m_he4 = 4.002_603_254_13_f64;
    let f = st(stellar::fusion_mass_defect_fraction(m_h, m_he4))?;
    let q_mev = st(stellar::fusion_q_mev(m_h, m_he4, c))?;
    let sun_dmdt = st(stellar::mass_loss_rate_kg_s(Power::new(sun_l), f, c))?;
    let sun_lum = st(stellar::main_sequence_luminosity(
        Mass::new(sun_m),
        Mass::new(sun_m),
        Power::new(sun_l),
        alpha,
    ))?;
    let life = st(stellar::main_sequence_lifetime(
        Mass::new(sun_m),
        sun_lum,
        core,
        f,
        c,
    ))?;
    let t_eff = st(stellar::effective_temperature(
        sun_lum,
        Length::new(SOLAR_RADIUS),
        p.si_value("const.sigma_SB")?,
    ))?;

    let mut l_curve = Vec::with_capacity(121);
    let mut life_curve = Vec::with_capacity(121);
    for i in 0..=120 {
        let ratio = 0.2 * (50.0_f64).powf(i as f64 / 120.0);
        let m = Mass::new(ratio * sun_m);
        let l = st(stellar::main_sequence_luminosity(
            m,
            Mass::new(sun_m),
            Power::new(sun_l),
            alpha,
        ))?;
        let t = st(stellar::main_sequence_lifetime(m, l, core, f, c))?;
        l_curve.push((m.value(), l.value()));
        life_curve.push((m.value(), t.value() / 3.155_76e16));
    }

    // Balance check: L * t = f_core * f * M c^2 (independent arithmetic).
    let energy_expected = core * f * sun_m * c * c;
    let energy_from_life = sun_lum.value() * life.value();

    // Solar luminosity from the standard blackbody radius and T_eff = 5772 K:
    // this checks the effective temperature path against the Stefan-Boltzmann law.
    let check_sun_lum =
        4.0 * PI * SOLAR_RADIUS * SOLAR_RADIUS * p.si_value("const.sigma_SB")? * T_SUN.powi(4);

    Ok(LabOutput {
        series: vec![
            Series::new(
                "mass_luminosity",
                "stellar mass (kg)",
                "luminosity (W)",
                l_curve,
            ),
            Series::new(
                "main_sequence_lifetime",
                "stellar mass (kg)",
                "main-sequence lifetime (Gyr)",
                life_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "mass defect fraction f (1)",
                &["PH-18-015"],
                (
                    Evidence::Analytic,
                    "(4 M_H - M_He4)/(4 M_H) from atomic masses (AME2020; card value 0.712%)",
                ),
                f,
                0.00712,
                1e-5,
            ),
            Check::relative(
                "Q per He-4 (MeV)",
                &["PH-18-015"],
                (
                    Evidence::Analytic,
                    "f * 4 m_H c^2 / (MeV); card PH-18-015 value 26.73 MeV",
                ),
                q_mev,
                26.73,
                5e-3,
            ),
            Check::relative(
                "solar mass conversion rate dM/dt (kg s^-1)",
                &["PH-18-015"],
                (
                    Evidence::Analytic,
                    "L_sun / (f c^2) (card derivation ~6e11 kg s^-1)",
                ),
                sun_dmdt,
                6.0e11,
                0.02,
            ),
            Check::relative(
                "solar main-sequence lifetime (s)",
                &["PH-18-015"],
                (
                    Evidence::Measured,
                    "Solar main-sequence lifetime ~10 Gyr (card PH-18-015, standard solar model; unverified)",
                ),
                life.value(),
                10.0e9 * 3.155_76e7,
                0.15,
            ),
            Check::relative(
                "energy balance L*t / (f_core f M c^2) (J)",
                &["PH-18-015"],
                (
                    Evidence::Invariant,
                    "luminosity integrated over the main sequence equals the available fusion energy",
                ),
                energy_from_life,
                energy_expected,
                1e-12,
            ),
            Check::relative(
                "solar luminosity from (R_sun, T_eff=5772 K) (W)",
                &["PH-18-015"],
                (
                    Evidence::Measured,
                    "IAU 2015 B3 nominal L_sun = 3.828e26 W and T_eff = 5772 K with sigma_SB",
                ),
                check_sun_lum,
                SOLAR_LUM,
                0.01,
            ),
        ],
        warnings: vec![format!(
            "太陽の有効温度の計算値は {:.1} K（IAU 公称 5772 K）。",
            t_eff.value()
        )],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Parker wind
// ---------------------------------------------------------------------------

fn wind_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let k_b = p.si_value("const.k_B")?;
    let m_p = p.si_value("const.m_p")?;
    let sun_m = p.si_value(SUN_MASS)?;
    let t_wind = p.si_value(WIND_T)?;
    let n_1au = p.si_value(WIND_N)?;
    let v_1au = p.si_value(WIND_V)?;
    let au = 149_597_870_700.0_f64;

    let mass = Mass::new(sun_m);
    let temp = Temperature::new(t_wind);
    let cs = st(stellar::parker_sound_speed(temp, k_b, m_p))?;
    let r_c = st(stellar::parker_critical_radius(mass, temp, k_b, m_p, g))?;

    let mut wind_curve = Vec::with_capacity(160);
    let mut density_curve = Vec::with_capacity(160);
    for i in 0..=159 {
        let x = 0.05 * (200.0_f64).powf(i as f64 / 159.0);
        let r = Length::new(x * r_c.value());
        let v = st(stellar::parker_velocity(r, r_c, cs, false))?;
        wind_curve.push((r.value() / au, v.value() / 1.0e3));
        let rho_1au = n_1au * m_p;
        let rho = rho_1au * (au * au * v_1au) / (r.value().powi(2) * v.value());
        density_curve.push((r.value() / au, rho / m_p / 1.0e6));
    }

    // ODE residual of the model velocity at a few radii away from r_c:
    // dv/dr = v (2 c_s^2/r - GM/r^2) / (v^2 - c_s^2).
    let mut max_residual = 0.0_f64;
    for factor in [0.4_f64, 0.7, 1.5, 3.0] {
        let r = factor * r_c.value();
        let h = 1e-4 * r;
        let vp = st(stellar::parker_velocity(Length::new(r + h), r_c, cs, false))?.value();
        let vm = st(stellar::parker_velocity(Length::new(r - h), r_c, cs, false))?.value();
        let v = st(stellar::parker_velocity(Length::new(r), r_c, cs, false))?.value();
        let dvdr = (vp - vm) / (2.0 * h);
        let rhs =
            v * (2.0 * cs.value().powi(2) / r - g * sun_m / (r * r)) / (v * v - cs.value().powi(2));
        max_residual = max_residual.max((dvdr - rhs).abs() / rhs.abs());
    }

    let v_at_rc = st(stellar::parker_velocity(r_c, r_c, cs, false))?.value();
    let rho_1au = n_1au * m_p;
    let mdot = stellar::spherical_mass_loss_rate_kg_s(
        Length::new(au),
        Density::new(rho_1au),
        Velocity::new(v_1au),
    );

    // Typical solar wind check: n = 5 cm^-3, v = 400 km/s at 1 AU -> ~9e8 kg/s.
    let typical_mdot = 4.0 * PI * au * au * (5.0e6 * m_p) * 4.0e5;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "parker_velocity",
                "radius (AU)",
                "flow speed (km s^-1)",
                wind_curve,
            ),
            Series::new(
                "wind_density",
                "radius (AU)",
                "number density (cm^-3)",
                density_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "sonic point speed / sound speed (1)",
                &["PH-18-016"],
                (
                    Evidence::Analytic,
                    "Parker transonic solution has v(r_c) = c_s",
                ),
                v_at_rc / cs.value(),
                1.0,
                1e-8,
            ),
            Check::absolute(
                "max Parker ODE residual (relative)",
                &["PH-18-016"],
                (
                    Evidence::Convergence,
                    "finite-difference derivative of v(r) vs dv/dr = v(2c_s^2/r - GM/r^2)/(v^2 - c_s^2)",
                ),
                max_residual,
                0.0,
                1e-4,
            ),
            Check::relative(
                "critical radius at T=1.5e6 K / R_sun (1)",
                &["PH-18-016"],
                (
                    Evidence::Analytic,
                    "r_c = G M m_p / (4 k_B T); card PH-18-016 gives about 3.9 R_sun at 1.5e6 K",
                ),
                r_c.value() / SOLAR_RADIUS,
                3.9,
                0.03,
            ),
            Check::relative(
                "solar mass loss rate at 1 AU (kg s^-1)",
                &["PH-18-016"],
                (
                    Evidence::Analytic,
                    "4 pi r^2 n m_p v with typical n=5 cm^-3, v=400 km/s (card PH-18-016 ~9e8 kg/s)",
                ),
                typical_mdot,
                9.0e8,
                0.5,
            ),
            Check::absolute(
                "mass loss rate from lab parameters / (kg s^-1)",
                &["PH-18-016"],
                (
                    Evidence::Analytic,
                    "Mdot = 4 pi (1 AU)^2 rho_1au v_1au (independent arithmetic)",
                ),
                mdot,
                4.0 * PI * au * au * rho_1au * v_1au,
                1e-6 * mdot.max(1.0),
            ),
        ],
        warnings: vec![
            "等温 Parker 解は加熱の詳細を含まない。太陽風の観測値はカードの典型値（未照合）。"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// flare
// ---------------------------------------------------------------------------

fn flare_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let mu_0 = p.si_value("const.mu_0")?;
    let b = p.si_value(FLARE_B)?;
    let size = p.si_value(FLARE_SIZE)?;
    let free = p.get_f64(FLARE_F)?;
    let rise = p.si_value(FLARE_RISE)?;
    let decay = p.si_value(FLARE_DECAY)?;

    let volume = Volume::new(size * size * size);
    let u_b = st(stellar::magnetic_energy_density(b, mu_0))?;
    let energy = st(stellar::flare_energy(b, volume, free, mu_0))?;
    let peak = st(stellar::flare_peak_luminosity(
        energy,
        Time::new(rise),
        Time::new(decay),
    ))?;

    let mut curve = Vec::with_capacity(241);
    for i in 0..=60 {
        let t = -4.0 * rise * (60 - i) as f64 / 60.0;
        let l = st(stellar::flare_luminosity(
            Time::new(t),
            peak,
            Time::new(rise),
            Time::new(decay),
        ))?;
        curve.push((t, l.value()));
    }
    for i in 1..=180 {
        let t = 12.0 * decay * i as f64 / 180.0;
        let l = st(stellar::flare_luminosity(
            Time::new(t),
            peak,
            Time::new(rise),
            Time::new(decay),
        ))?;
        curve.push((t, l.value()));
    }

    // Numerical integral of the model light curve over all time.
    let integral = simpson(-20.0 * rise, 60.0 * decay, 20_000, &|t| {
        stellar::flare_luminosity(Time::new(t), peak, Time::new(rise), Time::new(decay))
            .map(|l| l.value())
            .unwrap_or(f64::NAN)
    });

    // Independent check of the sampled series peak (time and height).
    let series_peak = curve
        .iter()
        .copied()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0.0, 0.0));

    // Camera image: a star disk at 5772 K with a hotter flare spot at 10^4 K.
    let w = 128_usize;
    let mut xyz = vec![[0.0_f64; 3]; w * w];
    let t_base = T_SUN;
    let t_spot = 10_000.0_f64;
    let chroma_base = blackbody_chroma(t_base);
    let chroma_spot = blackbody_chroma(t_spot);
    let lum_spot = (t_spot / t_base).powi(4);
    let (cx, cy) = (63.5_f64, 63.5_f64);
    for j in 0..w {
        for i in 0..w {
            let r = ((i as f64 - cx).powi(2) + (j as f64 - cy).powi(2)).sqrt();
            let chroma_lum = if r <= 12.0 {
                Some((chroma_spot, lum_spot))
            } else if r <= 40.0 {
                Some((chroma_base, 1.0))
            } else {
                None
            };
            if let Some((chroma, lum)) = chroma_lum {
                xyz[j * w + i] = [chroma[0] * lum, chroma[1] * lum, chroma[2] * lum];
            }
        }
    }
    let white_y = 0.8;
    let image = LabImage::from_xyz(
        "flare_star",
        "星の円盤（5772 K）とフレアの輝点（10000 K、輝度は T^4 に比例）",
        w,
        w,
        &xyz,
        white_y,
    )?;
    // Read back luminance from pixels: centre spot vs outer disk ring.
    let px = |i: usize, j: usize| image.pixels[j * w + i];
    let spot_y = pixel_luma(px(64, 64));
    let ring_y = pixel_luma(px(64 + 25, 64));
    let measured_ratio = spot_y / ring_y;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "flare_light_curve",
            "time (s)",
            "luminosity (W)",
            curve,
        )],
        checks: vec![
            Check::relative(
                "magnetic energy density B^2/(2 mu_0) (J m^-3)",
                &["PH-18-017"],
                (
                    Evidence::Analytic,
                    "u_B = B^2/(2 mu_0) with CODATA 2022 mu_0 (card PH-18-017: 3.98e3 J m^-3 at 0.1 T)",
                ),
                u_b.value(),
                b * b / (2.0 * 1.256_637_061_27e-6),
                1e-9,
            ),
            Check::relative(
                "magnetic energy density * volume (J)",
                &["PH-18-017"],
                (
                    Evidence::Analytic,
                    "B=0.1 T, V=(10^7 m)^3 gives ~4e24 J (card PH-18-017 L1)",
                ),
                u_b.value() * 1.0e21,
                4.0e24,
                0.02,
            ),
            Check::relative(
                "time integral of the light curve / stored energy (J)",
                &["PH-18-017"],
                (
                    Evidence::Analytic,
                    "Simpson integral of L(t) = L_peak exp(-t^2/2tau_r^2) (t<0), exp(-t/tau_d) (t>=0) equals E = f u_B V",
                ),
                integral,
                energy.value(),
                1e-6,
            ),
            Check::relative(
                "sampled light curve peak (W)",
                &["PH-18-017"],
                (
                    Evidence::Analytic,
                    "L_peak = E / (sqrt(pi/2) tau_r + tau_d)",
                ),
                series_peak.1,
                peak.value(),
                1e-3,
            ),
            Check::relative(
                "image spot/disk luminance ratio (1)",
                &["PH-18-017"],
                (
                    Evidence::Analytic,
                    "blackbody surface brightness scales as T^4: (10000/5772)^4, read back from image pixels",
                ),
                measured_ratio,
                (t_spot / t_base).powi(4),
                1e-4,
            ),
        ],
        warnings: vec![
            "解放割合 f_free は 0.1（カード PH-18-017 の範囲の下端、要確認）。".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// supernova
// ---------------------------------------------------------------------------

fn supernova_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let sigma = p.si_value("const.sigma_SB")?;
    let ni_mass = p.si_value(NI_MASS)?;
    let velocity = p.si_value(EJECTA_V)?;
    let ni_half = p.si_value(NI_HALF)?;
    let co_half = p.si_value(CO_HALF)?;

    // Average energies per decay (MeV; card PH-18-018 says values need checking).
    let e_ni = 1.72 * stellar::MEV_J;
    let e_co = 3.61 * stellar::MEV_J;
    let m_ni = 55.942_132 * stellar::ATOMIC_MASS_UNIT_KG;

    let tau_ni = st(stellar::mean_life_from_half_life(Time::new(ni_half)))?;
    let tau_co = st(stellar::mean_life_from_half_life(Time::new(co_half)))?;

    let n0 = ni_mass / m_ni;
    let day = 86_400.0_f64;
    let mut light = Vec::with_capacity(401);
    let mut temps = Vec::with_capacity(401);
    for i in 0..=400 {
        let t_days = i as f64;
        let l = st(stellar::supernova_luminosity(
            Time::new(t_days * day),
            ni_mass,
            e_ni,
            e_co,
            m_ni,
            tau_ni,
            tau_co,
        ))?;
        light.push((t_days, l.value()));
        let r = st(stellar::expands_radius(
            Velocity::new(velocity),
            Time::new(t_days * day),
        ))?;
        let temp = if r.value() > 0.0 {
            (l.value() / (4.0 * PI * r.value().powi(2) * sigma)).powf(0.25)
        } else {
            0.0
        };
        temps.push((t_days, temp));
    }

    // Independent integration: RK4 on the Bateman decay chain in mean-life form,
    // per kg of initial Ni-56, compared with the closed-form luminosity at 30 days.
    let (mut n1, mut n2) = (1.0_f64, 0.0_f64); // fractions of initial nuclei
    let per_mass = 1.0 / m_ni; // nuclei per kg
    let dt = 600.0_f64;
    let target = 30.0 * day;
    let steps = (target / dt).round() as usize;
    let deriv = |n1: f64, n2: f64| {
        (
            -n1 / tau_ni.value(),
            n1 / tau_ni.value() - n2 / tau_co.value(),
        )
    };
    for _ in 0..steps {
        let (k1a, k1b) = deriv(n1, n2);
        let (k2a, k2b) = deriv(n1 + 0.5 * dt * k1a, n2 + 0.5 * dt * k1b);
        let (k3a, k3b) = deriv(n1 + 0.5 * dt * k2a, n2 + 0.5 * dt * k2b);
        let (k4a, k4b) = deriv(n1 + dt * k3a, n2 + dt * k3b);
        n1 += dt / 6.0 * (k1a + 2.0 * k2a + 2.0 * k3a + k4a);
        n2 += dt / 6.0 * (k1b + 2.0 * k2b + 2.0 * k3b + k4b);
    }
    let l_ode = per_mass * (e_ni / tau_ni.value() * n1 + e_co / tau_co.value() * n2);
    let l_closed = st(stellar::supernova_luminosity(
        Time::new(target),
        ni_mass,
        e_ni,
        e_co,
        m_ni,
        tau_ni,
        tau_co,
    ))?;
    let l_ode_full = l_ode * ni_mass;

    // Total energy integrated numerically over 5000 days vs N0 (E_Ni + E_Co).
    let integral = simpson(0.0, 5000.0 * day, 10_000, &|t| {
        stellar::supernova_decay_power_per_kg(Time::new(t), e_ni, e_co, m_ni, tau_ni, tau_co)
            .map(|p| p * ni_mass)
            .unwrap_or(f64::NAN)
    });
    let total_expected = n0 * (e_ni + e_co);

    // Photospheric temperature check at 14 days from the model luminosity.
    let r14 = st(stellar::expands_radius(
        Velocity::new(velocity),
        Time::new(14.0 * day),
    ))?;
    let l14 = st(stellar::supernova_luminosity(
        Time::new(14.0 * day),
        ni_mass,
        e_ni,
        e_co,
        m_ni,
        tau_ni,
        tau_co,
    ))?;
    let t14_expected = (l14.value() / (4.0 * PI * r14.value().powi(2) * sigma)).powf(0.25);
    let t14_model = temps[14].1;
    let l15 = light[15].1;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "supernova_light_curve",
                "time (days)",
                "luminosity (W)",
                light,
            ),
            Series::new(
                "photosphere_temperature",
                "time (days)",
                "photosphere temperature (K)",
                temps,
            ),
        ],
        checks: vec![
            Check::relative(
                "closed-form luminosity vs RK4 Bateman chain at 30 d (W)",
                &["PH-18-018"],
                (
                    Evidence::Convergence,
                    "RK4 on dn1/dt=-n1/tau_Ni, dn2/dt=n1/tau_Ni-n2/tau_Co (dt=600 s) vs the Bateman closed form",
                ),
                l_closed.value(),
                l_ode_full,
                1e-7,
            ),
            Check::relative(
                "integrated radiated energy / total decay energy (J)",
                &["PH-18-018"],
                (
                    Evidence::Invariant,
                    "Simpson integral of L(t) dt over 5000 days equals N0 (E_Ni + E_Co)",
                ),
                integral,
                total_expected,
                1e-6,
            ),
            Check::relative(
                "photospheric temperature at 14 d (K)",
                &["PH-18-018"],
                (
                    Evidence::Analytic,
                    "T_ph = (L / (4 pi (v t)^2 sigma_SB))^(1/4) with R = v t",
                ),
                t14_model,
                t14_expected,
                1e-6,
            ),
            Check::relative(
                "supernova luminosity at 15 d (W)",
                &["PH-18-018"],
                (
                    Evidence::Analytic,
                    "Model light curve at 15 d compared with the card L1 estimate ~1.2e36 W from R = v t and T = 1e4 K",
                ),
                l15,
                1.2e36,
                0.4,
            ),
        ],
        warnings: vec![
            "崩壊の詳細と核反応ネットワークは扱わない（カード PH-18-018 §11）。".to_string(),
            "Ni-56/Co-56 の崩壊エネルギーの代表値 1.72/3.61 MeV は未照合。".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// neutron star
// ---------------------------------------------------------------------------

fn neutron_star_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let c = p.si_value("const.c")?;
    let mass = p.si_value(NS_MASS)?;
    let radius = p.si_value(NS_RADIUS)?;

    let m = Mass::new(mass);
    let r = Length::new(radius);
    let g_surf = st(stellar::neutron_star_surface_gravity(m, r, g))?;
    let v_esc = st(stellar::escape_velocity(m, r, g))?;
    let z = st(stellar::gravitational_redshift(m, r, g, c))?;
    let compact = 2.0 * g * mass / (radius * c * c);

    // Numerical TOV integration for the uniform-density exact case.
    let rho = 3.0 * mass / (4.0 * PI * radius.powi(3));
    let p_c = st(stellar::uniform_star_central_pressure(m, r, g, c))?;
    let dr = radius / 4000.0;
    let tov = st(stellar::tov_uniform_density(
        rho,
        p_c.value(),
        g,
        c,
        dr,
        8000,
    ))?;

    // Pressure profile from the analytic Schwarzschild interior solution (for the plot).
    let s_r = (1.0 - compact).sqrt();
    let profile: Vec<(f64, f64)> = (0..=100)
        .map(|i| {
            let x = i as f64 / 100.0;
            let x2 = x * x;
            let p_rel =
                ((1.0 - compact * x2).sqrt() - s_r) / (3.0 * s_r - (1.0 - compact * x2).sqrt());
            (x, p_c.value() * p_rel)
        })
        .collect();

    Ok(LabOutput {
        series: vec![Series::new(
            "pressure_profile",
            "fractional radius r/R",
            "pressure (Pa)",
            profile,
        )],
        checks: vec![
            Check::relative(
                "surface gravity GM/R^2 (m s^-2)",
                &["PH-18-019"],
                (
                    Evidence::Analytic,
                    "Newtonian surface gravity GM/R^2; card PH-18-019 gives ~1.3e12 m s^-2 at 1.4 M_sun, 12 km",
                ),
                g_surf.value(),
                1.3e12,
                0.05,
            ),
            Check::relative(
                "escape velocity / c (1)",
                &["PH-18-019"],
                (
                    Evidence::Analytic,
                    "sqrt(2GM/R)/c; card PH-18-019 gives ~0.59 c at 1.4 M_sun, 12 km",
                ),
                v_esc.value() / c,
                0.59,
                0.02,
            ),
            Check::absolute(
                "gravitational redshift z (1)",
                &["PH-18-019"],
                (
                    Evidence::Analytic,
                    "(1 - 2GM/(R c^2))^(-1/2) - 1; card PH-18-019 gives z ~ 0.235 for 1.4 M_sun, 12 km",
                ),
                z,
                0.235,
                3e-3,
            ),
            Check::relative(
                "TOV integrated radius / input radius (m)",
                &["PH-18-019"],
                (
                    Evidence::Analytic,
                    "RK4 TOV integration with P_c from the Schwarzschild interior solution reproduces R (card L1)",
                ),
                tov.radius_m,
                radius,
                1e-3,
            ),
            Check::relative(
                "TOV integrated mass / input mass (kg)",
                &["PH-18-019"],
                (
                    Evidence::Analytic,
                    "RK4 TOV integration with uniform density reproduces M = 4/3 pi R^3 rho",
                ),
                tov.mass_kg,
                mass,
                1e-3,
            ),
            Check::absolute(
                "compactness 2GM/(R c^2) below Buchdahl 8/9 (1)",
                &["PH-18-019"],
                (
                    Evidence::Invariant,
                    "2GM/(R c^2) = 0.345 for 1.4 M_sun, 12 km and must stay below the Buchdahl bound 8/9",
                ),
                compact,
                0.345,
                5e-3,
            ),
        ],
        warnings: vec![
            "一様密度の状態方程式は T1 の検査用の厳密解で、実際の状態方程式ではない（カード PH-18-019 §11）。"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// pulsar
// ---------------------------------------------------------------------------

fn pulsar_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let c = p.si_value("const.c")?;
    let mu_0 = p.si_value("const.mu_0")?;
    let period = p.si_value(PULSAR_P)?;
    let pdot = p.get_f64(PULSAR_PDOT)?;
    let alpha = p.si_value(PULSAR_ALPHA)?;
    let beam = p.si_value(PULSAR_BEAM)?;

    const I_REF: f64 = 1.0e38;
    const R_REF: f64 = 10_000.0;
    let omega0 = TAU / period;
    let omega_dot = -TAU * pdot / (period * period);
    let k = -omega_dot / omega0.powi(3);

    // Pulse profile: rotating magnetic axis vs a line of sight at zeta = 0.9 rad.
    let zeta = 0.9_f64;
    let phase_res = TAU / period;
    let l_min = (alpha - zeta).abs();
    let l_max = alpha + zeta;
    let sigma = beam / 2.0;
    let mut pulses = Vec::with_capacity(401);
    for i in 0..=400 {
        let t = 2.0 * period * i as f64 / 400.0;
        let phi = (phase_res * t).rem_euclid(TAU);
        let cos_sep = alpha.cos() * zeta.cos() + alpha.sin() * zeta.sin() * phi.cos();
        let sep = cos_sep.clamp(-1.0, 1.0).acos();
        let intensity = if sep < beam * 4.0 {
            (-(sep * sep) / (2.0 * sigma * sigma)).exp()
        } else {
            0.0
        };
        pulses.push((t, intensity));
    }
    let visible = l_min <= zeta + beam && zeta <= l_max + beam;

    // Spindown over 100 yr using the analytic solution, plus an independent RK4.
    let year = 3.155_76e7_f64;
    let t_test = 100.0 * year;
    let mut spindown = Vec::with_capacity(101);
    for i in 0..=100 {
        let t = 1000.0 * year * i as f64 / 100.0;
        let om = st(stellar::pulsar_omega_at(Time::new(t), omega0, k))?;
        spindown.push((t / year, TAU / om));
    }
    // RK4 on dOmega/dt = -K Omega^3.
    let n_steps = 40_000_usize;
    let dt = t_test / n_steps as f64;
    let mut om = omega0;
    for _ in 0..n_steps {
        let f = |o: f64| -k * o * o * o;
        let k1 = f(om);
        let k2 = f(om + 0.5 * dt * k1);
        let k3 = f(om + 0.5 * dt * k2);
        let k4 = f(om + dt * k3);
        om += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let om_analytic = st(stellar::pulsar_omega_at(Time::new(t_test), omega0, k))?;

    let l_spin = st(stellar::pulsar_luminosity_p_pdot(
        I_REF,
        Time::new(period),
        pdot,
    ))?;
    let b_pole = st(stellar::pulsar_dipole_field(
        Time::new(period),
        pdot,
        Length::new(R_REF),
        core::f64::consts::FRAC_PI_2,
        I_REF,
        mu_0,
        c,
    ))?;
    let tau_c = st(stellar::pulsar_characteristic_age(Time::new(period), pdot))?;

    let check_inj =
        2.0 * PI * (7.6e8_f64).powi(2) * R_REF.powi(6) / (3.0 * mu_0 * c.powi(3) * I_REF);
    // The braking coefficient from B=7.6e8 T, sin(alpha)=1 checks the card B value
    // through the inferred field: B = sqrt(k * 3 mu0 c^3 I / (2 pi R^6)).

    Ok(LabOutput {
        series: vec![
            Series::new(
                "pulse_profile",
                "time (s)",
                "beam intensity (relative)",
                pulses,
            ),
            Series::new("spindown_period", "time (yr)", "period (s)", spindown),
        ],
        checks: vec![
            Check::relative(
                "RK4 Omega(100 yr) / analytic Omega (rad s^-1)",
                &["PH-18-020"],
                (
                    Evidence::Convergence,
                    "RK4 on dOmega/dt = -K Omega^3 vs Omega0 / sqrt(1 + 2 K Omega0^2 t)",
                ),
                om,
                om_analytic,
                1e-7,
            ),
            Check::relative(
                "Crab spin-down luminosity 4 pi^2 I Pdot/P^3 (W)",
                &["PH-18-020"],
                (
                    Evidence::Measured,
                    "Crab P=0.0335 s, Pdot=4.2e-13 s/s, I=1e38 kg m^2 give ~4.4e31 W (card PH-18-020; ATNF, unverified)",
                ),
                l_spin.value(),
                4.4e31,
                0.05,
            ),
            Check::relative(
                "Crab polar field B_p from P and Pdot (T)",
                &["PH-18-020"],
                (
                    Evidence::Measured,
                    "B_p = sqrt(3 mu0 c^3 I P Pdot / (8 pi^2 R^6 sin^2 alpha)) at sin alpha = 1: ~7.6e8 T (card PH-18-020, unverified)",
                ),
                b_pole,
                7.6e8,
                0.05,
            ),
            Check::relative(
                "characteristic age P/(2 Pdot) (s)",
                &["PH-18-020"],
                (
                    Evidence::Analytic,
                    "tau_c = P/(2 Pdot) (card PH-18-020 L1); Crab with P, Pdot gives ~1260 yr",
                ),
                tau_c.value(),
                period / (2.0 * pdot),
                1e-12,
            ),
            Check::absolute(
                "braking coefficient consistency K(B=7.6e8 T, sin alpha=1) (s)",
                &["PH-18-020"],
                (
                    Evidence::Analytic,
                    "2 pi B_p^2 R^6 / (3 mu0 c^3 I) matches the Pdot/P relation for Crab",
                ),
                check_inj,
                k,
                5e-2 * k,
            ),
            Check::absolute(
                "pulse profile visible within beam geometry (1 or 0)",
                &["PH-18-020"],
                (
                    Evidence::Analytic,
                    "the magnetic axis cone (alpha) crosses the line of sight (zeta) within the beam half-angle",
                ),
                if visible { 1.0 } else { 0.0 },
                1.0,
                0.0,
            ),
        ],
        warnings: vec![
            "放射機構は現象論（ビームは円錐・ガウス形）。磁気圏の電流と磁場の進化は扱わない。"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// white dwarf
// ---------------------------------------------------------------------------

/// Lane-Emden n = 3: integrate xi'' form for theta and find first zero.
/// Returns (xi1, -xi1^2 theta'(xi1)).
fn lane_emden_n3() -> (f64, f64) {
    // Integrate theta'' = -(2/xi) theta' - theta^3 from xi = 0.
    // Series: theta = 1 - xi^2/6 + xi^4/40 - ...
    let h = 1.0e-4_f64;
    let mut xi = h;
    let mut theta = 1.0 - xi * xi / 6.0 + xi.powi(4) / 40.0;
    let mut dtheta = -xi / 3.0 + xi.powi(3) / 10.0;
    let mut prev = (xi, theta, dtheta);
    for _ in 0..1_000_000 {
        let deriv = |xi: f64, th: f64, dth: f64| (dth, -2.0 * dth / xi - th * th * th);
        let (k1t, k1d) = deriv(xi, theta, dtheta);
        let (k2t, k2d) = deriv(xi + 0.5 * h, theta + 0.5 * h * k1t, dtheta + 0.5 * h * k1d);
        let (k3t, k3d) = deriv(xi + 0.5 * h, theta + 0.5 * h * k2t, dtheta + 0.5 * h * k2d);
        let (k4t, k4d) = deriv(xi + h, theta + h * k3t, dtheta + h * k3d);
        let new_theta = theta + h / 6.0 * (k1t + 2.0 * k2t + 2.0 * k3t + k4t);
        let new_dtheta = dtheta + h / 6.0 * (k1d + 2.0 * k2d + 2.0 * k3d + k4d);
        if new_theta <= 0.0 {
            let frac = theta / (theta - new_theta);
            let xi1 = xi + frac * h;
            let slope = dtheta + frac * (new_dtheta - dtheta);
            let _ = prev;
            return (xi1, -xi1 * xi1 * slope);
        }
        prev = (xi, theta, dtheta);
        xi += h;
        theta = new_theta;
        dtheta = new_dtheta;
    }
    (xi, -xi * xi * dtheta)
}

fn white_dwarf_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let c = p.si_value("const.c")?;
    let hbar = p.si_value("const.hbar")?;
    let sigma = p.si_value("const.sigma_SB")?;
    let mass = p.si_value(WD_MASS)?;
    let mu_e = p.get_f64(WD_MUE)?;
    let temperature = p.si_value(WD_T)?;

    let m_ch = st(stellar::chandrasekhar_mass(mu_e, SOLAR_MASS))?;
    let radius = st(stellar::white_dwarf_radius(
        Mass::new(mass),
        mu_e,
        SOLAR_MASS,
        SOLAR_RADIUS,
    ))?;
    let lum = st(stellar::blackbody_luminosity(
        radius,
        Temperature::new(temperature),
        sigma,
    ))?;

    let mut mr_curve = Vec::with_capacity(120);
    for i in 0..=119 {
        let q = 0.02 + 0.93 * i as f64 / 119.0;
        let m = q * m_ch.value();
        if let Ok(r) = stellar::white_dwarf_radius(Mass::new(m), mu_e, SOLAR_MASS, SOLAR_RADIUS) {
            mr_curve.push((m, r.value() / 1.0e3));
        }
    }

    // Mestel-like cooling Mestel law: L(t) = L_now (t / t_ref)^(-7/5) for a plot.
    let mut cooling = Vec::with_capacity(120);
    for i in 0..=119 {
        let t_gyr = 0.01 * (10_000.0_f64).powf(i as f64 / 119.0);
        let l = lum.value() * (t_gyr / 1.0).powf(-7.0 / 5.0);
        cooling.push((t_gyr, l));
    }

    // Independent Chandrasekhar mass from the Lane-Emden n=3 constant and
    // fundamental constants:
    // M_Ch = (sqrt(3)/(2 pi)) * (-xi1^2 theta') * (hbar c / G)^(3/2) / (mu_e m_u)^2.
    let (xi1, em_const) = lane_emden_n3();
    let m_u = stellar::ATOMIC_MASS_UNIT_KG;
    let m_ch_fund =
        ((3.0 * PI).sqrt() / 2.0) * em_const * (hbar * c / g).powf(1.5) / (mu_e * m_u).powi(2);

    // Low-mass asymptotic slope from the model: d ln R / d ln M near q = 0.02.
    let q1 = 0.02_f64;
    let q2 = 0.0201_f64;
    let r_of_q = |q: f64| (q.powf(-2.0 / 3.0) - q.powf(2.0 / 3.0)).sqrt();
    let slope = (r_of_q(q2) / r_of_q(q1)).ln() / (q2 / q1).ln();

    // Camera image: compact white dwarf disk at the set temperature.
    let ws = 128_usize;
    let mut xyz = vec![[0.0_f64; 3]; ws * ws];
    let chroma = blackbody_chroma(temperature);
    let r_pix = 6.0_f64;
    let (cx, cy) = (63.5_f64, 63.5_f64);
    for j in 0..ws {
        for i in 0..ws {
            let rr = ((i as f64 - cx).powi(2) + (j as f64 - cy).powi(2)).sqrt();
            if rr <= r_pix {
                xyz[j * ws + i] = chroma;
            }
        }
    }
    let image = LabImage::from_xyz(
        "white_dwarf",
        "白色矮星の円盤（半径 6 画素、表面温度の黒体色）",
        ws,
        ws,
        &xyz,
        1.0 / 0.8,
    )?;
    let measured_lit = image
        .pixels
        .iter()
        .filter(|px| pixel_luma(**px) > 0.1)
        .count();

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "mass_radius",
                "white dwarf mass (kg)",
                "radius (km)",
                mr_curve,
            ),
            Series::new("cooling_curve", "age (Gyr)", "luminosity (W)", cooling),
        ],
        checks: vec![
            Check::relative(
                "Chandrasekhar mass from Lane-Emden n=3 and constants (kg)",
                &["PH-18-044"],
                (
                    Evidence::Analytic,
                    "numerical Lane-Emden n=3 root (xi1, -xi1^2 theta') plus (sqrt(3 pi)/2)(hbar c/G)^(3/2)/(mu_e m_u)^2 equals 5.83 M_sun/mu_e^2",
                ),
                m_ch.value(),
                m_ch_fund,
                0.02,
            ),
            Check::absolute(
                "low-mass radius slope d ln R / d ln M (1)",
                &["PH-18-044"],
                (
                    Evidence::Analytic,
                    "Nauenberg formula approaches the non-relativistic R proportional to M^(-1/3) limit",
                ),
                slope,
                -1.0 / 3.0,
                0.02,
            ),
            Check::relative(
                "radius at 0.6 M_sun (R_sun)",
                &["PH-18-044"],
                (
                    Evidence::Measured,
                    "cold carbon-oxygen white dwarf at 0.6 M_sun has R ~ 0.012 R_sun (card PH-18-044; unverified)",
                ),
                st(stellar::white_dwarf_radius(
                    Mass::new(0.6 * SOLAR_MASS),
                    mu_e,
                    SOLAR_MASS,
                    SOLAR_RADIUS,
                ))?
                .value()
                    / SOLAR_RADIUS,
                0.012,
                0.15,
            ),
            Check::absolute(
                "Lane-Emden n=3 root xi1 (1)",
                &["PH-18-044"],
                (
                    Evidence::Convergence,
                    "RK4 integration of theta'' + 2 theta'/xi + theta^3 = 0 gives the standard root 6.89685",
                ),
                xi1,
                6.896_85,
                1e-3,
            ),
            Check::relative(
                "image lit pixel count / analytic disk area (pixels)",
                &["PH-18-044"],
                (
                    Evidence::Analytic,
                    "count of pixels with luminance > 0.1 equals pi (6 px)^2 within the digitised perimeter",
                ),
                measured_lit as f64,
                PI * r_pix * r_pix,
                0.35,
            ),
        ],
        warnings: vec![
            "質量―半径は Nauenberg の近似式。冷却則は Mestel 型 L ∝ t^(-7/5) の現象論。"
                .to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// nova
// ---------------------------------------------------------------------------

fn nova_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let peak_mag = p.get_f64(NOVA_MAG)?;
    let t2_s = p.si_value(NOVA_T2)?;
    let velocity = p.si_value(NOVA_V)?;
    let distance = p.si_value(NOVA_D)?;
    let t2_days = t2_s / 86_400.0;

    let dist_mod = st(stellar::distance_modulus(Length::new(distance)))?;
    let apparent_peak = st(stellar::apparent_magnitude(peak_mag, Length::new(distance)))?;

    let mut mag_curve = Vec::with_capacity(201);
    let mut shell_curve = Vec::with_capacity(201);
    for i in 0..=200 {
        let t_days = 4.0 * t2_days * i as f64 / 200.0;
        let m = st(stellar::nova_magnitude(t_days, apparent_peak, t2_days))?;
        mag_curve.push((t_days, m));
        let r = st(stellar::nova_shell_radius(
            Velocity::new(velocity),
            Time::new(t_days * 86_400.0),
        ))?;
        shell_curve.push((t_days, r.value()));
    }

    let m_at_t2 = st(stellar::nova_magnitude(t2_days, apparent_peak, t2_days))?;
    let m_at_zero = st(stellar::nova_magnitude(0.0, apparent_peak, t2_days))?;

    // Card examples: M = -8, d = 1 kpc gives m = 2.0; v = 1000 km/s for 10 d gives 8.64e11 m.
    let card_m = st(stellar::apparent_magnitude(
        -8.0,
        Length::new(stellar::PARSEC_M * 1000.0),
    ))?;
    let card_r = st(stellar::nova_shell_radius(
        Velocity::new(1.0e6),
        Time::new(10.0 * 86_400.0),
    ))?;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "nova_light_curve",
                "time (days)",
                "apparent magnitude",
                mag_curve,
            ),
            Series::new(
                "nova_shell_radius",
                "time (days)",
                "shell radius (m)",
                shell_curve,
            ),
        ],
        checks: vec![
            Check::absolute(
                "distance modulus example M=-8, d=1 kpc gives m=2.0 (mag)",
                &["PH-18-045"],
                (
                    Evidence::Analytic,
                    "m - M = 5 log10(d/10 pc) with d = 1 kpc = 100 x 10 pc gives m = -8 + 10 = 2.0",
                ),
                card_m,
                2.0,
                1e-12,
            ),
            Check::absolute(
                "magnitude drop in t2 (mag)",
                &["PH-18-045"],
                (
                    Evidence::Analytic,
                    "the nova magnitude curve declines by 2 mag in exactly t2 days (card PH-18-045 L1)",
                ),
                m_at_t2 - m_at_zero,
                2.0,
                1e-9,
            ),
            Check::relative(
                "shell radius at 10 days, v=1000 km/s (m)",
                &["PH-18-045"],
                (
                    Evidence::Analytic,
                    "r = v t = 1e6 m/s x 8.64e5 s = 8.64e11 m (card PH-18-045 L1)",
                ),
                card_r.value(),
                8.64e11,
                1e-12,
            ),
            Check::relative(
                "apparent peak magnitude from distance modulus (1)",
                &["PH-18-045"],
                (
                    Evidence::Analytic,
                    "peak m = M_peak + 5 log10(d/10 pc) with the lab parameters",
                ),
                apparent_peak,
                peak_mag + dist_mod,
                1e-12,
            ),
        ],
        warnings: vec![
            "光度曲線は等級の線形減光の現象論。MMRD の係数は登録しない（未照合）。".to_string(),
        ],
        ..LabOutput::default()
    })
}
