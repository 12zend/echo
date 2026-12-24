//! Phenomenon labs of compact objects (T-0397, ADR-0008).
//!
//! Terms: PH-18-007, PH-18-022, PH-18-023, PH-18-048

use core::f64::consts::{PI, TAU};

use echo_core::units::{Frequency, Length, Mass};
use echo_lab::color::xyz_of;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::compact::{self, CompactError};

const GW_M1: &str = "cosmos.compact.gw_mass1";
const GW_M2: &str = "cosmos.compact.gw_mass2";
const GW_F0: &str = "cosmos.compact.gw_initial_frequency";
const GW_D: &str = "cosmos.compact.gw_distance";
const DISK_MDOT: &str = "cosmos.compact.disk_accretion_rate";
const DISK_M: &str = "cosmos.compact.disk_black_hole_mass";
const DISK_INC: &str = "cosmos.compact.disk_inclination";
const DISK_INNER: &str = "cosmos.compact.disk_inner_scale";
const JET_GAMMA: &str = "cosmos.compact.jet_lorentz_factor";
const JET_THETA: &str = "cosmos.compact.jet_viewing_angle";
const JET_ALPHA: &str = "cosmos.compact.jet_spectral_index";
const HAWKING_M: &str = "cosmos.compact.hawking_mass";

const GW_TERMS: &[&str] = &["PH-18-007"];
const GW_PARAMS: &[&str] = &[GW_M1, GW_M2, GW_F0, GW_D];
const DISK_TERMS: &[&str] = &["PH-18-022"];
const DISK_PARAMS: &[&str] = &[DISK_MDOT, DISK_M, DISK_INC, DISK_INNER];
const JET_TERMS: &[&str] = &["PH-18-023"];
const JET_PARAMS: &[&str] = &[JET_GAMMA, JET_THETA, JET_ALPHA];
const HAWKING_TERMS: &[&str] = &["PH-18-048"];
const HAWKING_PARAMS: &[&str] = &[HAWKING_M];

const H_PLANCK: f64 = 6.626_070_15e-34;
const K_B: f64 = 1.380_649e-23;
const C_LIGHT: f64 = 299_792_458.0;
const SOLAR_MASS: f64 = 1.988_41e30;
const MPC: f64 = 3.085_677_581_491_367e22;

/// All labs of T-0397.
///
/// Terms: PH-18-007, PH-18-022, PH-18-023, PH-18-048
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "cosmos.compact.gravitational_wave",
            title: "連星の重力波チャープ",
            terms: GW_TERMS,
            params: GW_PARAMS,
            run: gravitational_wave_lab,
        },
        Lab {
            id: "cosmos.compact.accretion_disk",
            title: "薄い降着円盤の温度分布とドップラー非対称",
            terms: DISK_TERMS,
            params: DISK_PARAMS,
            run: accretion_disk_lab,
        },
        Lab {
            id: "cosmos.compact.relativistic_jet",
            title: "相対論的ジェットのドップラー増光",
            terms: JET_TERMS,
            params: JET_PARAMS,
            run: relativistic_jet_lab,
        },
        Lab {
            id: "cosmos.compact.hawking",
            title: "ブラックホールのホーキング放射",
            terms: HAWKING_TERMS,
            params: HAWKING_PARAMS,
            run: hawking_lab,
        },
    ]
}

fn cp<T>(result: Result<T, CompactError>) -> Result<T, LabError> {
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

/// CIE XYZ chromaticity of a blackbody normalised to Y = 1, interpolated from a
/// log-temperature lookup table.
struct ChromaTable {
    log_t_min: f64,
    log_t_max: f64,
    entries: Vec<[f64; 3]>,
}

impl ChromaTable {
    fn new(t_min: f64, t_max: f64, n: usize) -> Self {
        let log_t_min = t_min.ln();
        let log_t_max = t_max.ln();
        let mut entries = Vec::with_capacity(n);
        for i in 0..n {
            let lt = log_t_min + (log_t_max - log_t_min) * i as f64 / (n - 1) as f64;
            let t = lt.exp();
            let xyz = xyz_of(|nm| planck_lambda(nm * 1.0e-9, t));
            let y = xyz[1].max(1e-300);
            entries.push([xyz[0] / y, 1.0, xyz[2] / y]);
        }
        Self {
            log_t_min,
            log_t_max,
            entries,
        }
    }

    fn at(&self, temperature: f64) -> [f64; 3] {
        let t = temperature.max(1.0);
        let u = ((t.ln() - self.log_t_min) / (self.log_t_max - self.log_t_min)).clamp(0.0, 1.0)
            * (self.entries.len() - 1) as f64;
        let i = (u.floor() as usize).min(self.entries.len() - 2);
        let f = u - i as f64;
        core::array::from_fn(|c| self.entries[i][c] * (1.0 - f) + self.entries[i + 1][c] * f)
    }
}

fn pixel_luma(pixel: [f32; 3]) -> f64 {
    0.2126 * pixel[0] as f64 + 0.7152 * pixel[1] as f64 + 0.0722 * pixel[2] as f64
}

// ---------------------------------------------------------------------------
// gravitational waves
// ---------------------------------------------------------------------------

fn gravitational_wave_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let c = p.si_value("const.c")?;
    let m1 = p.si_value(GW_M1)?;
    let m2 = p.si_value(GW_M2)?;
    let f0 = p.si_value(GW_F0)?;
    let distance = p.si_value(GW_D)?;

    let mc = cp(compact::chirp_mass(Mass::new(m1), Mass::new(m2)))?;
    let dfdt = cp(compact::gw_frequency_derivative(
        Frequency::new(f0),
        mc,
        g,
        c,
    ))?;
    let tc = cp(compact::gw_time_to_merger(Frequency::new(f0), mc, g, c))?;

    // Independent Newtonian energy balance: P_Peters = -dE_orbit/dt.
    let big_m = m1 + m2;
    let omega = PI * f0;
    let omega_dot = PI * dfdt;
    let a = (g * big_m / (omega * omega)).cbrt();
    let flux = 32.0 / 5.0 * g.powi(4) / c.powi(5) * (m1 * m2).powi(2) * big_m / a.powi(5);
    let d_e_orbit = (1.0 / 3.0)
        * g
        * m1
        * m2
        * (g * big_m).powf(-1.0 / 3.0)
        * omega.powf(-1.0 / 3.0)
        * omega_dot;

    // Independent numerical integration of df/dt = C f^(11/3) from f0 to 2 f0.
    let f_target = 2.0 * f0;
    let t_analytic = (tc.value()
        - cp(compact::gw_time_to_merger(
            Frequency::new(f_target),
            mc,
            g,
            c,
        ))?
        .value())
    .abs();
    let c_coef = dfdt / f0.powf(11.0 / 3.0);
    let n_steps = 4000_usize;
    let dt = t_analytic / n_steps as f64;
    let mut f = f0;
    for _ in 0..n_steps {
        let rhs = |f: f64| c_coef * f.powf(11.0 / 3.0);
        let k1 = rhs(f);
        let k2 = rhs(f + 0.5 * dt * k1);
        let k3 = rhs(f + 0.5 * dt * k2);
        let k4 = rhs(f + dt * k3);
        f += dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    let t_numeric = n_steps as f64 * dt;

    // Waveform over the last half of the chirp time (amplitude and phase from the
    // analytic 0PN chirp).
    let mut waveform = Vec::with_capacity(600);
    for i in 0..=600 {
        let t = 0.5 * tc.value() * i as f64 / 600.0;
        let frac = (1.0 - t / tc.value()).max(1e-6);
        let f_t = f0 * frac.powf(-3.0 / 8.0);
        let phase = cp(compact::gw_phase_difference(
            Frequency::new(f_t),
            Frequency::new(f0),
            mc,
            g,
            c,
        ))?;
        let amp = cp(compact::gw_strain_amplitude(
            Frequency::new(f_t),
            mc,
            Length::new(distance),
            g,
            c,
        ))?;
        waveform.push((t, amp * phase.cos()));
    }

    let mut freq_curve = Vec::with_capacity(200);
    for i in 0..=200 {
        let f_t = f0 * (1.0 + 3.0 * i as f64 / 200.0);
        let tc_f = cp(compact::gw_time_to_merger(Frequency::new(f_t), mc, g, c))?;
        freq_curve.push((tc_f.value(), f_t));
    }

    // Card check value: 36 + 36 M_sun, f = 100 Hz, d = 410 Mpc -> h0 ~ 1.9e-21.
    let mc36 = cp(compact::chirp_mass(
        Mass::new(36.0 * SOLAR_MASS),
        Mass::new(36.0 * SOLAR_MASS),
    ))?;
    let h_card = cp(compact::gw_strain_amplitude(
        Frequency::new(100.0),
        mc36,
        Length::new(410.0 * MPC),
        g,
        c,
    ))?;

    // Phase derivative central difference: dPhi/df = 2 pi f / (df/dt).
    let df = 1e-5 * f0;
    let phi_plus = cp(compact::gw_phase_difference(
        Frequency::new(f0 + df),
        Frequency::new(f0),
        mc,
        g,
        c,
    ))?;
    let phi_minus = cp(compact::gw_phase_difference(
        Frequency::new(f0),
        Frequency::new(f0 - df),
        mc,
        g,
        c,
    ))?;
    let dphi_df = (phi_plus + phi_minus) / (2.0 * df);
    let expected_dphi_df = TAU * f0 / dfdt;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "chirp_waveform",
                "time from start (s)",
                "strain h(t)",
                waveform,
            ),
            Series::new(
                "chirp_frequency",
                "time to merger (s)",
                "frequency (Hz)",
                freq_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "Newtonian orbit energy loss / quadrupole flux (W)",
                &["PH-18-007"],
                (
                    Evidence::Analytic,
                    "-dE_orbit/dt = (32/5) G^4/c^5 (m1 m2)^2 (m1+m2) / a^5 with f_gw = Omega/pi",
                ),
                d_e_orbit,
                flux,
                1e-9,
            ),
            Check::relative(
                "df/dt ODE integrated time from f0 to 2 f0 / analytic (s)",
                &["PH-18-007"],
                (
                    Evidence::Convergence,
                    "RK4 integration of df/dt = C f^(11/3) compared with t_c(f0) - t_c(2 f0)",
                ),
                t_numeric,
                t_analytic,
                1e-6,
            ),
            Check::relative(
                "dPhi/df / (2 pi f / (df/dt)) (1)",
                &["PH-18-007"],
                (
                    Evidence::Convergence,
                    "centred finite difference of the model phase exceeds the chain rule from df/dt",
                ),
                dphi_df,
                expected_dphi_df,
                1e-5,
            ),
            Check::relative(
                "GW150914 strain amplitude at 100 Hz, 410 Mpc (1)",
                &["PH-18-007"],
                (
                    Evidence::Measured,
                    "36+36 M_sun, 100 Hz, 410 Mpc gives h0 ~ 1.9e-21 (Abbott et al. 2016, PRL 116, 061102; unverified)",
                ),
                h_card,
                1.9e-21,
                0.15,
            ),
        ],
        warnings: vec![
            "0PN（最低次の post-Newtonian、円軌道）のチャープ。合体直前の波形は含まない。"
                .to_string(),
            "GW150914 の質量と距離はカードの検算用の値（未照合）。".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// accretion disk
// ---------------------------------------------------------------------------

fn accretion_disk_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let c = p.si_value("const.c")?;
    let sigma = p.si_value("const.sigma_SB")?;
    let mdot = p.si_value(DISK_MDOT)?;
    let mass = p.si_value(DISK_M)?;
    let inc = p.si_value(DISK_INC)?;
    let inner_scale = p.get_f64(DISK_INNER)?;

    let m = Mass::new(mass);
    let rg = g * mass / (c * c);
    let r_isco = cp(compact::isco_radius(m, g, c))?;
    let r_in = Length::new(inner_scale * r_isco.value());

    // Temperature profile.
    let mut temp_curve = Vec::with_capacity(200);
    for i in 0..=199 {
        let r = r_in.value() * (1.0e5_f64).powf(i as f64 / 199.0);
        let t = cp(compact::disk_temperature(
            Length::new(r),
            r_in,
            mdot,
            m,
            g,
            sigma,
        ))?;
        temp_curve.push((r / rg, t.value()));
    }

    // Multi-temperature spectrum (no Doppler), L_lambda in arbitrary W m^-1.
    let mut spec = Vec::with_capacity(160);
    let n_r = 200_usize;
    for j in 0..=159 {
        let lambda_nm = 20.0 * (300.0_f64).powf(j as f64 / 159.0);
        let lambda = lambda_nm * 1.0e-9;
        let mut acc = 0.0;
        // Integrate in ln r from r_in to 200 r_in.
        let y_max = 200.0_f64.ln();
        let dy = y_max / n_r as f64;
        for i in 0..n_r {
            let y = (i as f64 + 0.5) * dy;
            let r = r_in.value() * y.exp();
            let t = cp(compact::disk_temperature(
                Length::new(r),
                r_in,
                mdot,
                m,
                g,
                sigma,
            ))?
            .value();
            let b_lambda = planck_lambda(lambda, t);
            // 2 faces * 2 pi r dr * pi B_lambda(r), dr = r dy.
            acc += 2.0 * 2.0 * PI * r * r * PI * b_lambda;
        }
        spec.push((lambda_nm, acc * dy));
    }

    // Energy balance check for an inner radius far outside the horizon.
    let r_check_in = 20.0 * rg;
    let r_check_out = 1.0e6 * r_check_in;
    let integral = {
        let y_max = (r_check_out / r_check_in).ln();
        simpson(0.0, y_max, 4000, &|y| {
            let r = r_check_in * y.exp();
            let f = compact::disk_flux(Length::new(r), Length::new(r_check_in), mdot, m, g)
                .unwrap_or(0.0);
            2.0 * 2.0 * PI * r * r * f
        })
    };
    let l_expected = g * mass * mdot / (2.0 * r_check_in);

    // Far-field temperature slope: T ∝ r^-3/4.
    let t_a = cp(compact::disk_temperature(
        Length::new(1.0e3 * r_in.value()),
        r_in,
        mdot,
        m,
        g,
        sigma,
    ))?
    .value();
    let t_b = cp(compact::disk_temperature(
        Length::new(1.0e4 * r_in.value()),
        r_in,
        mdot,
        m,
        g,
        sigma,
    ))?
    .value();
    let slope = (t_b / t_a).ln() / 10.0_f64.ln();

    // Camera image with orthographic projection, gravitational redshift and
    // Doppler shift, observed at inclination `inc`.
    let w = 128_usize;
    let r_vis = 10.0 * r_in.value();
    // Half-extent of the screen in units of r (x axis).
    let extent = 1.05 * r_vis;
    let cos_i = inc.cos().max(0.05);
    let sin_i = inc.sin();
    let lut = ChromaTable::new(200.0, 2.0e7, 160);
    let mut chroma_field = vec![[0.0_f64; 3]; w * w];
    let mut flux_field = vec![0.0_f64; w * w];
    let mut max_flux = 0.0_f64;
    for j in 0..w {
        for i in 0..w {
            let x = ((i as f64 + 0.5) - 64.0) / 64.0 * extent;
            let y_screen = ((j as f64 + 0.5) - 64.0) / 64.0 * extent;
            let y_world = y_screen / cos_i;
            let r = (x * x + y_world * y_world).sqrt();
            if r < r_in.value() || r > r_vis {
                continue;
            }
            let beta = cp(compact::disk_orbital_beta(Length::new(r), m, g, c))?;
            // Rotation in the disk plane: v = (-y, x, 0) Omega; LOS n = (0, sin i, cos i).
            let cos_theta = (x / r) * sin_i;
            let shift = cp(compact::disk_shift_factor(
                Length::new(r),
                m,
                g,
                c,
                beta,
                cos_theta,
            ))?;
            let t = cp(compact::disk_temperature(
                Length::new(r),
                r_in,
                mdot,
                m,
                g,
                sigma,
            ))?
            .value();
            let t_obs = (shift * t).clamp(200.0, 2.0e7);
            let flux = shift.powi(4) * sigma * t.powi(4);
            chroma_field[j * w + i] = lut.at(t_obs);
            flux_field[j * w + i] = flux;
            max_flux = max_flux.max(flux);
        }
    }
    let mut xyz = vec![[0.0_f64; 3]; w * w];
    for k in 0..w * w {
        if max_flux > 0.0 && flux_field[k] > 0.0 {
            let lum = flux_field[k] / max_flux;
            let ch = chroma_field[k];
            xyz[k] = [ch[0] * lum, ch[1] * lum, ch[2] * lum];
        }
    }
    let image = LabImage::from_xyz(
        "accretion_disk",
        "薄い円盤の合成像（温度と g^4 のドップラー・重力因子、観測角度 60 度、相対輝度）",
        w,
        w,
        &xyz,
        1.0,
    )?;

    // Read back the left/right brightness ratio and compare with the continuous
    // polar integral of the same disk physics.
    let mut left = 0.0_f64;
    let mut right = 0.0_f64;
    for j in 0..w {
        for i in 0..w {
            let l = pixel_luma(image.pixels[j * w + i]);
            if i < 64 {
                left += l;
            } else {
                right += l;
            }
        }
    }
    let measured_ratio = right / left;

    let nr = 120_usize;
    let nphi = 180_usize;
    let mut int_pos = 0.0_f64;
    let mut int_neg = 0.0_f64;
    for ir in 0..nr {
        let r0 = r_in.value() * (r_vis / r_in.value()).powf(ir as f64 / nr as f64);
        let r1 = r_in.value() * (r_vis / r_in.value()).powf((ir + 1) as f64 / nr as f64);
        let r = 0.5 * (r0 + r1);
        let dr = r1 - r0;
        let beta = cp(compact::disk_orbital_beta(Length::new(r), m, g, c))?;
        let t = cp(compact::disk_temperature(
            Length::new(r),
            r_in,
            mdot,
            m,
            g,
            sigma,
        ))?
        .value();
        for ip in 0..nphi {
            let phi = TAU * (ip as f64 + 0.5) / nphi as f64;
            let x_over_r = phi.cos();
            let cos_theta = x_over_r * sin_i;
            let shift = cp(compact::disk_shift_factor(
                Length::new(r),
                m,
                g,
                c,
                beta,
                cos_theta,
            ))?;
            let weight = r * dr * (TAU / nphi as f64) * shift.powi(4) * sigma * t.powi(4);
            if x_over_r > 0.0 {
                int_pos += weight;
            } else {
                int_neg += weight;
            }
        }
    }
    let expected_ratio = int_pos / int_neg;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "disk_temperature",
                "radius (GM/c^2)",
                "effective temperature (K)",
                temp_curve,
            ),
            Series::new(
                "multicolor_spectrum",
                "wavelength (nm)",
                "L_lambda (arbitrary)",
                spec,
            ),
        ],
        checks: vec![
            Check::relative(
                "integrated disk luminosity / Newtonian GM Mdot/(2 r_in) (W)",
                &["PH-18-022"],
                (
                    Evidence::Analytic,
                    "Simpson integral of 2 x 2 pi r F(r) dr at r_in = 20 GM/c^2, r_out = 10^6 r_in vs G M Mdot/(2 r_in)",
                ),
                integral,
                l_expected,
                5e-5,
            ),
            Check::absolute(
                "far-field temperature slope d ln T / d ln r (1)",
                &["PH-18-022"],
                (
                    Evidence::Analytic,
                    "for r >> r_in, F ~ r^-3 and T = (F/sigma)^(1/4) ~ r^-3/4",
                ),
                slope,
                -0.75,
                5e-3,
            ),
            Check::relative(
                "ISCO radius / (6 G M / c^2) (1)",
                &["PH-18-022"],
                (Evidence::Analytic, "Schwarzschild ISCO r_in = 6 G M / c^2"),
                r_isco.value() / (6.0 * g * mass / (c * c)),
                1.0,
                1e-12,
            ),
            Check::relative(
                "image right/left brightness ratio vs continuous polar integral (1)",
                &["PH-18-022"],
                (
                    Evidence::Convergence,
                    "pixel sum over the image compared with a 120 x 180 polar quadrature of g^4 sigma T^4",
                ),
                measured_ratio,
                expected_ratio,
                0.08,
            ),
            Check::relative(
                "ISCO efficiency eta = 1 - sqrt(8/9) (1)",
                &["PH-18-022"],
                (
                    Evidence::Analytic,
                    "Newtonian limit energy release at r_in gives eta; Schwarzschild value 0.0572 (card PH-18-022)",
                ),
                compact::isco_efficiency(),
                0.0572,
                0.01,
            ),
        ],
        warnings: vec![
            "薄い円盤（H << r）、定常、ゼロトルクの Shakura-Sunyaev 型。T2 の相対論的フラックスと色補正は含まない。".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// relativistic jet
// ---------------------------------------------------------------------------

fn relativistic_jet_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let gamma = p.get_f64(JET_GAMMA)?;
    let theta = p.si_value(JET_THETA)?;
    let alpha = p.get_f64(JET_ALPHA)?;
    let beta = cp(compact::beta_from_lorentz(gamma))?;
    let delta = cp(compact::doppler_factor(gamma, theta))?;
    let time_factor = cp(compact::observed_time_factor(gamma, theta))?;

    let mut speed_curve = Vec::with_capacity(181);
    for i in 0..=180 {
        let th = (0.5 + 179.0 * i as f64 / 180.0).to_radians();
        let v = cp(compact::apparent_speed(gamma, th))?;
        speed_curve.push((th.to_degrees(), v));
    }

    let mut beamed_spectrum = Vec::with_capacity(120);
    for i in 0..=119 {
        let nu_ratio = 0.1 * (100.0_f64).powf(i as f64 / 119.0);
        let s = compact::beaming_factor(delta, 3.0, alpha) * nu_ratio.powf(-alpha);
        beamed_spectrum.push((nu_ratio, s));
    }

    // Lorentz boost of a photon: E' = Gamma (1 - beta cos theta) E, so E/E' = delta.
    let mut max_boost_err = 0.0_f64;
    for gamma_test in [1.5_f64, 10.0] {
        let b = cp(compact::beta_from_lorentz(gamma_test))?;
        let gam = 1.0 / (1.0 - b * b).sqrt();
        for theta_test in [0.2_f64, 1.0, 2.2] {
            let p_z = theta_test.cos();
            let e_prime = gam * (1.0 - b * p_z);
            let delta_boost = 1.0 / e_prime;
            let delta_model = cp(compact::doppler_factor(gamma_test, theta_test))?;
            max_boost_err = max_boost_err.max((delta_model - delta_boost).abs() / delta_boost);
        }
    }

    // Time compression from two emitted pulses at the moving blob.
    let dt_src = 1.0_f64;
    let z1 = 0.0_f64;
    let z2 = beta * C_LIGHT * dt_src * theta.cos();
    let t_arr_1 = 0.0_f64;
    let t_arr_2 = dt_src - (z2 - z1) / C_LIGHT;
    let geometric = t_arr_2 - t_arr_1;

    // Maximum of beta_app on the sampled curve vs Gamma beta.
    let sampled_max = speed_curve
        .iter()
        .map(|p| p.1)
        .fold(f64::NEG_INFINITY, f64::max);
    let theta_max = beta.acos();
    let beta_app_max = cp(compact::apparent_speed(gamma, theta_max))?;

    Ok(LabOutput {
        series: vec![
            Series::new(
                "apparent_speed",
                "viewing angle (deg)",
                "beta_app",
                speed_curve,
            ),
            Series::new(
                "beamed_spectrum",
                "frequency ratio nu_obs/nu_src",
                "S_obs / S_rest",
                beamed_spectrum,
            ),
        ],
        checks: vec![
            Check::relative(
                "apparent speed at cos(theta)=beta / (Gamma beta) (1)",
                &["PH-18-023"],
                (
                    Evidence::Analytic,
                    "beta_app = beta sin(theta)/(1 - beta cos(theta)) has its maximum Gamma beta at cos(theta)=beta",
                ),
                beta_app_max / (gamma * beta),
                1.0,
                1e-12,
            ),
            Check::relative(
                "sampled maximum of beta_app(theta) / Gamma beta (1)",
                &["PH-18-023"],
                (
                    Evidence::Convergence,
                    "maximum over the 1-degree sampled curve compared with Gamma beta",
                ),
                sampled_max / (gamma * beta),
                1.0,
                2e-3,
            ),
            Check::absolute(
                "max Lorentz-boost Doppler residual (1)",
                &["PH-18-023"],
                (
                    Evidence::Analytic,
                    "relative difference between 1/(Gamma(1 - beta cos theta)) and the boosted photon energy ratio",
                ),
                max_boost_err,
                0.0,
                1e-11,
            ),
            Check::relative(
                "pulse arrival time compression / (1 - beta cos theta) (1)",
                &["PH-18-023"],
                (
                    Evidence::Analytic,
                    "two pulses emitted dt_src apart at a blob moving at beta c arrive dt_src(1 - beta cos theta) apart",
                ),
                geometric / dt_src,
                time_factor,
                1e-12,
            ),
        ],
        warnings: vec![
            "速度場は一様な一つのビーム。放射輸送と内部構造は含まない（T2 以上）。".to_string(),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Hawking radiation
// ---------------------------------------------------------------------------

fn hawking_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value("const.G")?;
    let c = p.si_value("const.c")?;
    let hbar = p.si_value("const.hbar")?;
    let k_b = p.si_value("const.k_B")?;
    let sigma = p.si_value("const.sigma_SB")?;
    let mass = p.si_value(HAWKING_M)?;

    let m = Mass::new(mass);
    let temp = cp(compact::hawking_temperature(m, g, c, hbar, k_b))?;
    let power = cp(compact::hawking_power(m, g, c, hbar))?;
    let t_ev = cp(compact::evaporation_time(m, g, c, hbar))?;

    let mut temp_curve = Vec::with_capacity(120);
    let mut time_curve = Vec::with_capacity(120);
    for i in 0..=119 {
        let mi = mass * 10.0_f64.powf(-1.0 + 2.0 * i as f64 / 119.0);
        let t = cp(compact::hawking_temperature(Mass::new(mi), g, c, hbar, k_b))?;
        let te = cp(compact::evaporation_time(Mass::new(mi), g, c, hbar))?;
        temp_curve.push((mi, t.value()));
        time_curve.push((mi, te.value()));
    }

    // 1 M_sun Hawking temperature computed independently from literal CODATA values.
    let t_sun = hbar * c.powi(3) / (8.0 * PI * g * SOLAR_MASS * k_b);
    // Blackbody power from horizon area 4 pi r_s^2 and T_H.
    let r_s = 2.0 * g * mass / (c * c);
    let power_blackbody = sigma * 4.0 * PI * r_s * r_s * temp.value().powi(4);

    // Independent numerical integral of dM/dt = -K/M^2: t_ev = integral_0^M M^2/K dM.
    let k_loss = power.value() * mass * mass / (c * c);
    let integral_t = simpson(0.0, mass, 20_000, &|mm| mm * mm / k_loss);

    // Scaling slopes.
    let slope_t = {
        let m1 = 0.9 * mass;
        let m2 = 1.1 * mass;
        let t1 = cp(compact::hawking_temperature(Mass::new(m1), g, c, hbar, k_b))?.value();
        let t2 = cp(compact::hawking_temperature(Mass::new(m2), g, c, hbar, k_b))?.value();
        (t2 / t1).ln() / (m2 / m1).ln()
    };
    let slope_t_ev = {
        let m1 = 0.9 * mass;
        let m2 = 1.1 * mass;
        let t1 = cp(compact::evaporation_time(Mass::new(m1), g, c, hbar))?.value();
        let t2 = cp(compact::evaporation_time(Mass::new(m2), g, c, hbar))?.value();
        (t2 / t1).ln() / (m2 / m1).ln()
    };

    Ok(LabOutput {
        series: vec![
            Series::new(
                "hawking_temperature_vs_mass",
                "black hole mass (kg)",
                "Hawking temperature (K)",
                temp_curve,
            ),
            Series::new(
                "evaporation_time_vs_mass",
                "black hole mass (kg)",
                "evaporation time (s)",
                time_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "1 M_sun Hawking temperature (K)",
                &["PH-18-048"],
                (
                    Evidence::Analytic,
                    "hbar c^3 / (8 pi G M_sun k_B) = 6.17e-8 K",
                ),
                t_sun,
                6.17e-8,
                5e-3,
            ),
            Check::relative(
                "Hawking power / (sigma 4 pi r_s^2 T_H^4) (1)",
                &["PH-18-048"],
                (
                    Evidence::Invariant,
                    "P = hbar c^6/(15360 pi G^2 M^2) equals sigma * 4 pi (2GM/c^2)^2 * T_H^4",
                ),
                power.value(),
                power_blackbody,
                1e-9,
            ),
            Check::relative(
                "evaporation time from Simpson integral of M^2/K dM (s)",
                &["PH-18-048"],
                (
                    Evidence::Convergence,
                    "numerical integral of M^2/K over 0..M equals 5120 pi G^2 M^3/(hbar c^4)",
                ),
                integral_t,
                t_ev.value(),
                1e-8,
            ),
            Check::absolute(
                "temperature log-log slope d ln T / d ln M (1)",
                &["PH-18-048"],
                (Evidence::Analytic, "T_H proportional to M^-1"),
                slope_t,
                -1.0,
                1e-6,
            ),
            Check::absolute(
                "evaporation time log-log slope d ln t_ev / d ln M (1)",
                &["PH-18-048"],
                (Evidence::Analytic, "t_ev proportional to M^3"),
                slope_t_ev,
                3.0,
                1e-6,
            ),
        ],
        warnings: vec![
            "灰色体因子と粒子種別の放射率は含まない（T1、光子のみの黒体近似）。".to_string(),
        ],
        ..LabOutput::default()
    })
}
