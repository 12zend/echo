//! Phenomenon labs of T-0333: radioactive decay, radiation and its detection.
//!
//! Each lab calls the models in `crate::radiation` and verifies them against
//! independent closed forms, conservation laws, numerical methods or the card's
//! measured reference values. Invisible radiation is shown as a diagnostic
//! false-colour image (with quantity, unit and range in the caption); visible
//! scintillation and air fluorescence are shown as camera images whose colour
//! comes from a spectrum through `echo_lab::color::xyz_of`.
//!
//! Terms: PH-02-023, PH-02-024, PH-02-025, PH-02-026, PH-02-030, PH-02-040,
//! PH-02-041, PH-02-047, PH-02-048, PH-02-049, PH-02-050, PH-02-051, PH-02-052,
//! PH-02-053

use echo_core::rng::Rng;
use echo_core::units::{Energy, Length, Time};
use echo_lab::color;
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series};
use echo_params::ParamSet;

use crate::radiation::{
    ELEMENTARY_CHARGE, HBAR, MEV_IN_J, PROTON_MASS, SPEED_OF_LIGHT, air_shower, alpha, beta,
    bremsstrahlung, compton, decay, electron_capture, gamma, internal_conversion, neutrino,
    photoelectric, stopping,
};

// ---------------------------------------------------------------------------
// Small plotting and colour helpers
// ---------------------------------------------------------------------------

fn ev_to_j(ev: f64) -> f64 {
    ev * ELEMENTARY_CHARGE
}

fn mev_to_j(mev: f64) -> f64 {
    mev * MEV_IN_J
}

fn j_to_mev(j: f64) -> f64 {
    j / MEV_IN_J
}

fn kev_to_j(kev: f64) -> f64 {
    kev * 1.0e3 * ELEMENTARY_CHARGE
}

fn gauss(nm: f64, center: f64, sigma: f64) -> f64 {
    let d = (nm - center) / sigma;
    (-0.5 * d * d).exp()
}

fn normalized_xyz(xyz: [f64; 3]) -> [f64; 3] {
    let m = xyz.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if m > 0.0 {
        [xyz[0] / m, xyz[1] / m, xyz[2] / m]
    } else {
        xyz
    }
}

fn plot_pixel(field: &mut [f64], width: usize, height: usize, x: f64, y: f64, value: f64) {
    let xi = x.round().clamp(0.0, (width - 1) as f64) as usize;
    let yi = y.round().clamp(0.0, (height - 1) as f64) as usize;
    let idx = (height - 1 - yi) * width + xi;
    if value > field[idx] {
        field[idx] = value;
    }
}

fn draw_curve(
    field: &mut [f64],
    width: usize,
    height: usize,
    points: &[(f64, f64)],
    x_range: (f64, f64),
    y_range: (f64, f64),
    value: f64,
) {
    let map = |x: f64, y: f64| -> (f64, f64) {
        let xn = (x - x_range.0) / (x_range.1 - x_range.0);
        let yn = (y - y_range.0) / (y_range.1 - y_range.0);
        (
            xn.clamp(0.0, 1.0) * (width - 1) as f64,
            yn.clamp(0.0, 1.0) * (height - 1) as f64,
        )
    };
    for pair in points.windows(2) {
        let (x0, y0) = map(pair[0].0, pair[0].1);
        let (x1, y1) = map(pair[1].0, pair[1].1);
        let steps = ((x1 - x0).abs().max((y1 - y0).abs()) * 2.0).ceil() as usize;
        let n = steps.max(1);
        for i in 0..=n {
            let t = i as f64 / n as f64;
            plot_pixel(
                field,
                width,
                height,
                x0 + (x1 - x0) * t,
                y0 + (y1 - y0) * t,
                value,
            );
        }
    }
}

fn draw_vertical_marker(
    field: &mut [f64],
    width: usize,
    height: usize,
    x_fraction: f64,
    value: f64,
) {
    if !(0.0..=1.0).contains(&x_fraction) {
        return;
    }
    let xi = (x_fraction * (width - 1) as f64).round() as usize;
    for y in 0..height {
        let idx = y * width + xi;
        if value > field[idx] {
            field[idx] = value;
        }
    }
}

fn plot_diagnostic(
    name: &str,
    caption: &str,
    points: &[(f64, f64)],
    x_range: (f64, f64),
    y_range: (f64, f64),
    width: usize,
    height: usize,
) -> Result<LabImage, LabError> {
    if points.len() < 2
        || x_range.1.is_nan()
        || y_range.1.is_nan()
        || x_range.1 <= x_range.0
        || y_range.1 <= y_range.0
    {
        return Err(LabError(format!("bad plot data for `{name}`")));
    }
    let mut field = vec![0.0; width * height];
    draw_curve(&mut field, width, height, points, x_range, y_range, 1.0);
    LabImage::false_color(name, caption, width, height, &field, (0.0, 1.0))
}

fn scan_max(points: &[(f64, f64)]) -> f64 {
    points
        .iter()
        .fold(0.0_f64, |acc, (_, y)| acc.max(*y))
        .max(1e-30)
}

// ---------------------------------------------------------------------------
// 1. Radioactive decay and half-life (PH-02-023, PH-02-047)
// ---------------------------------------------------------------------------

fn decay_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-023", "PH-02-047"];
    let half_life = Time::new(p.si_value("micro.radiation.decay.half_life")?);
    let t_obs = Time::new(p.si_value("micro.radiation.decay.observation_time")?);
    let lambda = decay::decay_constant(half_life);
    let n0: u32 = 20_000;
    let times = decay::sample_decay_times(n0, lambda, 0xDE_CA_01_02);
    let survivors = f64::from(decay::survivors_at(&times, t_obs));

    // Independent expected value: the closed exponential law written directly
    // in the lab from the definition λ = ln 2 / T½.
    let expected_frac = (-std::f64::consts::LN_2 * t_obs.value() / half_life.value()).exp();
    let expected_survivors = f64::from(n0) * expected_frac;
    let sigma_survivors = (f64::from(n0) * expected_frac * (1.0 - expected_frac)).sqrt();
    let mean_t = decay::mean_time(&times).value();
    let expected_mean = half_life.value() / std::f64::consts::LN_2;

    // Numerical integration of dN/dt = -λN inside the lab (RK4).
    let rk4_at_obs = rk4_decay(f64::from(n0), lambda, t_obs.value(), 2000) / f64::from(n0);
    let rk4_at_half = rk4_decay(f64::from(n0), lambda, half_life.value(), 1000) / f64::from(n0);
    let model_at_obs = decay::remaining_analytic(f64::from(n0), lambda, t_obs) / f64::from(n0);

    let points: Vec<(f64, f64)> = (0..=200)
        .map(|i| {
            let t = 2.0 * t_obs.value() * f64::from(i) / 200.0;
            (t / decay::SECONDS_PER_YEAR, (-lambda * t).exp())
        })
        .collect();

    let image = decay_scintillation_image(half_life, t_obs)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "remaining_fraction",
            "time (yr)",
            "remaining fraction",
            points,
        )],
        checks: vec![
            Check::absolute(
                "remaining nuclei at observation time (Monte Carlo)",
                TERMS,
                (
                    Evidence::Analytic,
                    "N0 exp(-λt) closed form vs exponential decay-time Monte Carlo (3σ binomial)",
                ),
                survivors,
                expected_survivors,
                3.0 * sigma_survivors,
            ),
            Check::relative(
                "mean sampled lifetime / (T½ / ln 2)",
                TERMS,
                (
                    Evidence::Analytic,
                    "exponential distribution mean T½/ln2 vs Monte Carlo sample mean (3σ)",
                ),
                mean_t,
                expected_mean,
                3.0 / f64::from(n0).sqrt(),
            ),
            Check::relative(
                "analytic N(t)/N0 vs RK4 integration of dN/dt = -λN",
                TERMS,
                (
                    Evidence::Convergence,
                    "closed-form exp(-λt) compared with RK4 (2000 steps) of the ODE",
                ),
                model_at_obs,
                rk4_at_obs,
                1.0e-9,
            ),
            Check::absolute(
                "N(T½)/N0 from RK4 / half-life definition",
                TERMS,
                (
                    Evidence::Invariant,
                    "definition of half-life N(T½) = N0/2; RK4 (1000 steps) of dN/dt = -λN",
                ),
                rk4_at_half,
                0.5,
                1.0e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn rk4_decay(n0: f64, lambda: f64, t: f64, steps: usize) -> f64 {
    let h = t / steps as f64;
    let mut y = n0;
    for _ in 0..steps {
        let k1 = -lambda * y;
        let k2 = -lambda * (y + 0.5 * h * k1);
        let k3 = -lambda * (y + 0.5 * h * k2);
        let k4 = -lambda * (y + h * k3);
        y += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }
    y
}

fn decay_scintillation_image(half_life: Time, t_obs: Time) -> Result<LabImage, LabError> {
    let width = 384usize;
    let height = 192usize;
    let panels = 4usize;
    let panel_w = width / panels;
    let lambda = decay::decay_constant(half_life);
    let color_xyz = normalized_xyz(color::xyz_of(|nm| gauss(nm, 450.0, 45.0)));
    let mut xyz = vec![[0.0_f64; 3]; width * height];
    for panel in 0..panels {
        let t = t_obs.value() * panel as f64 / (panels - 1) as f64;
        let brightness = (-lambda * t).exp();
        let rng = Rng::new(0xDECA_0000 + panel as u64, 77);
        let n_dots = 70usize;
        for i in 0..n_dots {
            let cx = panel as f64 * panel_w as f64
                + 2.0
                + rng.uniform_f64(i as u32, 0, 0) * ((panel_w - 4) as f64);
            let cy = 2.0 + rng.uniform_f64(i as u32, 0, 1) * ((height - 4) as f64);
            let amp = 0.9 * brightness * (0.4 + 0.6 * rng.uniform_f64(i as u32, 0, 2));
            let rad = 1.1_f64;
            let x0 = (cx - 3.0 * rad).floor() as isize;
            let x1 = (cx + 3.0 * rad).ceil() as isize;
            let y0 = (cy - 3.0 * rad).floor() as isize;
            let y1 = (cy + 3.0 * rad).ceil() as isize;
            for py in y0.max(0)..=y1.min((height - 1) as isize) {
                for px in x0.max(0)..=x1.min((width - 1) as isize) {
                    let dx = px as f64 + 0.5 - cx;
                    let dy = py as f64 + 0.5 - cy;
                    let r2 = dx * dx + dy * dy;
                    let wgt = (-r2 / (2.0 * rad * rad)).exp() * amp;
                    for (c, acc) in xyz[py as usize * width + px as usize]
                        .iter_mut()
                        .enumerate()
                    {
                        *acc += color_xyz[c] * wgt;
                    }
                }
            }
        }
    }
    LabImage::from_xyz(
        "scintillation_time_panels",
        format!(
            "シンチレーション板の発光（4 面: t = 0..{:.3e} s、450 nm 蛍光の相対輝度、1.0 = 表示白）",
            t_obs.value()
        ),
        width,
        height,
        &xyz,
        1.0,
    )
}

// ---------------------------------------------------------------------------
// 2. Alpha decay kinematics (PH-02-024)
// ---------------------------------------------------------------------------

fn alpha_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-024"];
    let q = Energy::new(p.si_value("micro.radiation.alpha.q_value")?);
    let a_d = 222.0;
    let nonrel = alpha::alpha_energy_nonrel(q, a_d);
    let exact = alpha::alpha_energy_relativistic(q, a_d);
    let daughter = alpha::daughter_energy_relativistic(q, a_d);

    // Independent exact two-body energy in the lab from the masses.
    let u = crate::radiation::ATOMIC_MASS_UNIT.value();
    let c = SPEED_OF_LIGHT.value();
    let m_d = a_d * u;
    let m_a = 4.0 * u;
    let m_p = m_d + m_a + q.value() / (c * c);
    let expected_exact_j = (m_p * m_p + m_a * m_a - m_d * m_d) * c * c / (2.0 * m_p) - m_a * c * c;

    let ea = j_to_mev(exact.value());
    let points: Vec<(f64, f64)> = (0..=160)
        .map(|i| {
            let e = ea - 0.02 + 0.04 * f64::from(i) / 160.0;
            let y = gauss(e, ea, 0.003);
            (e, y)
        })
        .collect();
    let image = plot_diagnostic(
        "alpha_line_spectrum",
        &format!(
            "α 線スペクトル（エネルギー MeV、{:.3}–{:.3} MeV、相対強度; 3 keV ガウス）",
            ea - 0.02,
            ea + 0.02
        ),
        &points,
        (ea - 0.02, ea + 0.02),
        (0.0, 1.0),
        160,
        96,
    )?;

    let mut warnings = Vec::new();
    if (q.value() - 7.804202384214e-13).abs() > 1e-24 {
        warnings.push(
            "Q を 226Ra の既定値から変えた反事実計算です。4.784 MeV の測定線との比較は既定核種にのみ当てはまります。"
                .to_string(),
        );
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "alpha_line_spectrum",
            "energy (MeV)",
            "relative intensity",
            points,
        )],
        checks: vec![
            Check::relative(
                "non-relativistic vs exact two-body E_alpha",
                TERMS,
                (
                    Evidence::Analytic,
                    "E_alpha = Q A_D/(A_D+4) vs exact (M_P²+M_α²-M_D²)c²/(2M_P)",
                ),
                nonrel.value(),
                expected_exact_j,
                1.0e-3,
            ),
            Check::relative(
                "E_alpha + E_daughter = Q (energy conservation)",
                TERMS,
                (
                    Evidence::Invariant,
                    "two-body energy conservation with momentum-conserving exact formulas",
                ),
                exact.value() + daughter.value(),
                q.value(),
                1.0e-9,
            ),
            Check::absolute(
                "226Ra alpha line (MeV)",
                TERMS,
                (
                    Evidence::Measured,
                    "226Ra main alpha line 4.784 MeV (card value, not checked against a table)",
                ),
                ea,
                4.784,
                1.0e-3,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 3. Beta decay spectrum (PH-02-025)
// ---------------------------------------------------------------------------

fn beta_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-025"];
    let q = Energy::new(p.si_value("micro.radiation.beta.q_value")?);
    let index = p.si_value("micro.radiation.beta.refractive_index")?;
    let z_daughter = 7.0;
    let norm = beta::beta_spectrum_norm(q, z_daughter, 8000);
    let q_mev = j_to_mev(q.value());
    let threshold = beta::cherenkov_threshold_kinetic_energy(index).map_err(echo_lab::lab_err)?;
    let threshold_mev = j_to_mev(threshold.value());

    let n_pts = 240usize;
    let points: Vec<(f64, f64)> = (0..=n_pts)
        .map(|i| {
            let e_mev = q_mev * f64::from(i as u32) / n_pts as f64;
            let e = Energy::new(mev_to_j(e_mev));
            let y = beta::beta_spectrum_density(q, e, z_daughter) / norm * MEV_IN_J;
            (e_mev, y)
        })
        .collect();
    let ymax = scan_max(&points) * 1.05;

    let mut field = vec![0.0; 160 * 96];
    draw_curve(&mut field, 160, 96, &points, (0.0, q_mev), (0.0, ymax), 1.0);
    if threshold_mev > 0.0 && threshold_mev < q_mev {
        draw_vertical_marker(&mut field, 160, 96, threshold_mev / q_mev, 0.65);
    }
    let image = LabImage::false_color(
        "beta_spectrum",
        format!(
            "β 線スペクトル dN/dE（運動エネルギー MeV、0–{:.3} MeV、MeV^-1; 縦線 = 水中チェレンコフ閾値 {:.3} MeV）",
            q_mev, threshold_mev
        ),
        160,
        96,
        &field,
        (0.0, 1.0),
    )?;

    // Independent quadrature of the normalised spectrum on a different grid.
    let lab_integral = simpson_lab(
        |e| beta::beta_spectrum_density(q, Energy::new(e), z_daughter) / norm,
        0.0,
        q.value(),
        4000,
    );
    let endpoint_density = beta::beta_spectrum_density(q, q, z_daughter);

    // Independent threshold route: T = m_e c² (n / sqrt(n² - 1) - 1).
    let mc2_mev = j_to_mev(beta::electron_rest_energy());
    let expected_threshold_mev = mc2_mev * (index / (index * index - 1.0).sqrt() - 1.0);

    let mut warnings = Vec::new();
    if (q.value() - 2.499395548e-14).abs() > 1e-28 {
        warnings.push(
            "Q を 14C の既定値から変えた反事実計算です。0.156 MeV の端点との比較は既定核種にのみ当てはまります。"
                .to_string(),
        );
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "beta_spectrum",
            "electron kinetic energy (MeV)",
            "dN/dE (MeV^-1)",
            points,
        )],
        checks: vec![
            Check::absolute(
                "beta spectrum density at endpoint",
                TERMS,
                (
                    Evidence::Invariant,
                    "dN/dE proportional to (Q - E)^2 vanishes at the endpoint E = Q",
                ),
                endpoint_density,
                0.0,
                1.0e-12,
            ),
            Check::absolute(
                "14C beta endpoint (MeV)",
                TERMS,
                (
                    Evidence::Measured,
                    "14C beta-minus endpoint 0.156 MeV (card value, not checked)",
                ),
                q_mev,
                0.156,
                1.0e-3,
            ),
            Check::relative(
                "normalised beta spectrum integral",
                TERMS,
                (
                    Evidence::Invariant,
                    "probability normalisation; Simpson with a different grid than the norm",
                ),
                lab_integral,
                1.0,
                1.0e-9,
            ),
            Check::relative(
                "water Cherenkov threshold (MeV)",
                TERMS,
                (
                    Evidence::Analytic,
                    "beta = 1/n -> gamma = n/sqrt(n²-1) -> T = (gamma-1) m_e c²",
                ),
                threshold_mev,
                expected_threshold_mev,
                1.0e-6,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

fn simpson_lab(mut f: impl FnMut(f64) -> f64, a: f64, b: f64, steps: usize) -> f64 {
    let n = if steps < 2 { 2 } else { steps + (steps % 2) };
    let h = (b - a) / n as f64;
    let mut sum = f(a) + f(b);
    for i in 1..n {
        let w = if i % 2 == 1 { 4.0 } else { 2.0 };
        sum += w * f(a + i as f64 * h);
    }
    sum * h / 3.0
}

// ---------------------------------------------------------------------------
// 4. Gamma transition (PH-02-026)
// ---------------------------------------------------------------------------

fn gamma_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-026"];
    let a = p.si_value("micro.radiation.gamma.nucleus_mass_number")?;
    let deltas = gamma::co60_level_differences();
    let lines: Vec<Energy> = deltas
        .iter()
        .map(|d| gamma::gamma_energy_with_recoil(*d, a))
        .collect();
    let l0 = lines[0];
    let l1 = lines[1];

    let points: Vec<(f64, f64)> = (0..=300)
        .map(|i| {
            let e = 1.10 + 0.30 * f64::from(i) / 300.0;
            let y = gauss(e, j_to_mev(l0.value()), 0.002) + gauss(e, j_to_mev(l1.value()), 0.002);
            (e, y)
        })
        .collect();
    let image = plot_diagnostic(
        "gamma_line_spectrum",
        "γ 線スペクトル（エネルギー MeV、1.10–1.40 MeV、相対強度; 2 keV ガウス）",
        &points,
        (1.10, 1.40),
        (0.0, 1.05),
        160,
        96,
    )?;

    let recoil_sum = l0.value() + gamma::recoil_energy_from_momentum(l0, a).value();
    let wavelength_pm = gamma::wavelength_of_energy(l0).value() * 1.0e12;
    let expected_wavelength_pm =
        std::f64::consts::TAU * HBAR * SPEED_OF_LIGHT.value() / l0.value() * 1.0e12;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "gamma_line_spectrum",
            "photon energy (MeV)",
            "relative intensity",
            points,
        )],
        checks: vec![
            Check::relative(
                "E_gamma + recoil momentum term = level difference",
                TERMS,
                (
                    Evidence::Invariant,
                    "E_gamma + E_gamma²/(2Mc²) = ΔE to O((ΔE/Mc²)²)",
                ),
                recoil_sum,
                deltas[0].value(),
                1.0e-8,
            ),
            Check::relative(
                "wavelength of 1.173 MeV line (pm)",
                TERMS,
                (
                    Evidence::Analytic,
                    "lambda = h c / E vs lambda = 2π ħ c / E",
                ),
                wavelength_pm,
                expected_wavelength_pm,
                1.0e-12,
            ),
            Check::absolute(
                "60Co gamma line 1 (MeV)",
                TERMS,
                (
                    Evidence::Measured,
                    "60Co main gamma line 1.173 MeV (card value, not checked)",
                ),
                j_to_mev(l0.value()),
                1.173,
                1.0e-3,
            ),
            Check::absolute(
                "60Co gamma line 2 (MeV)",
                TERMS,
                (
                    Evidence::Measured,
                    "60Co main gamma line 1.332 MeV (card value, not checked)",
                ),
                j_to_mev(l1.value()),
                1.332,
                1.0e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 5. Neutrino oscillation (PH-02-030)
// ---------------------------------------------------------------------------

fn neutrino_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-030"];
    let energy = Energy::new(p.si_value("micro.radiation.neutrino.energy")?);
    let baseline = Length::new(p.si_value("micro.radiation.neutrino.baseline")?);
    let mix = neutrino::default_mixing();

    let sum_overflow: f64 = [
        neutrino::Flavor::Electron,
        neutrino::Flavor::Muon,
        neutrino::Flavor::Tau,
    ]
    .iter()
    .map(|f| neutrino::probability(&mix, neutrino::Flavor::Muon, *f, energy, baseline, false))
    .sum();
    let l0_survival = neutrino::probability(
        &mix,
        neutrino::Flavor::Electron,
        neutrino::Flavor::Electron,
        energy,
        Length::new(0.0),
        false,
    );

    // Two-flavour limit: theta_13 = 0, dm2_21 = 0, maximal theta_23.
    let mix2 = neutrino::Mixing {
        sin2_theta12: 0.5,
        sin2_theta23: 0.5,
        sin2_theta13: 0.0,
        delta_cp: 0.0,
        dm2_21_ev2: 0.0,
        dm2_31_ev2: 2.5e-3,
    };
    let e_ref = Energy::new(1.0e9 * ELEMENTARY_CHARGE);
    let l_ref = Length::new(2.95e5);
    let p_limit = neutrino::probability(
        &mix2,
        neutrino::Flavor::Muon,
        neutrino::Flavor::Tau,
        e_ref,
        l_ref,
        false,
    );
    let dm2_j2 = 2.5e-3 * ELEMENTARY_CHARGE * ELEMENTARY_CHARGE;
    let delta = dm2_j2 * l_ref.value() / (4.0 * HBAR * SPEED_OF_LIGHT.value() * e_ref.value());
    let expected_limit = delta.sin().powi(2);

    // Numerical time evolution (RK4) of i dψ/dL = H ψ in the lab.
    let p_analytic = neutrino::probability(
        &mix,
        neutrino::Flavor::Electron,
        neutrino::Flavor::Electron,
        energy,
        baseline,
        false,
    );
    let p_rk4 = neutrino_evolution_p(&mix, neutrino::Flavor::Electron, energy, baseline, 800);

    let l_max_km = (baseline.value() * 2.0 / 1000.0).max(1.0);
    let mut series = Vec::new();
    for (name, final_flavor) in [
        ("muon_to_electron", neutrino::Flavor::Electron),
        ("muon_survival", neutrino::Flavor::Muon),
    ] {
        let pts: Vec<(f64, f64)> = (0..=160)
            .map(|i| {
                let l = Length::new(l_max_km * 1000.0 * f64::from(i) / 160.0);
                (
                    l.value() / 1000.0,
                    neutrino::probability(
                        &mix,
                        neutrino::Flavor::Muon,
                        final_flavor,
                        energy,
                        l,
                        false,
                    ),
                )
            })
            .collect();
        series.push(Series::new(name, "baseline (km)", "probability", pts));
    }

    let width = 256usize;
    let height = 192usize;
    let mut field = vec![0.0; width * height];
    for py in 0..height {
        let l_km = 1300.0 * py as f64 / (height - 1) as f64;
        for px in 0..width {
            let e_gev = 0.2 + (5.0 - 0.2) * px as f64 / (width - 1) as f64;
            let prob = neutrino::probability(
                &mix,
                neutrino::Flavor::Muon,
                neutrino::Flavor::Electron,
                Energy::new(e_gev * 1.0e9 * ELEMENTARY_CHARGE),
                Length::new(l_km * 1000.0),
                false,
            );
            field[py * width + px] = prob;
        }
    }
    let e_frac = (j_to_mev(energy.value()) / 1000.0 - 0.2) / (5.0 - 0.2);
    let l_frac = (baseline.value() / 1000.0) / 1300.0;
    if (0.0..=1.0).contains(&e_frac) && (0.0..=1.0).contains(&l_frac) {
        let cx = (e_frac * (width - 1) as f64).round() as usize;
        let cy = (l_frac * (height - 1) as f64).round() as usize;
        for d in 0..3usize {
            if cx + d < width {
                field[cy * width + cx + d] = 1.0;
            }
            if cx >= d {
                field[cy * width + cx - d] = 1.0;
            }
            if cy + d < height {
                field[(cy + d) * width + cx] = 1.0;
            }
            if cy >= d {
                field[(cy - d) * width + cx] = 1.0;
            }
        }
    }
    let image = LabImage::false_color(
        "oscillation_map",
        "νμ→νe の振動確率（E: 0.2–5 GeV、L: 0–1300 km、無次元 0–1; 十字 = 現在の E, L）",
        width,
        height,
        &field,
        (0.0, 1.0),
    )?;

    Ok(LabOutput {
        images: vec![image],
        series,
        checks: vec![
            Check::absolute(
                "3-flavour unitarity sum over final flavours",
                TERMS,
                (Evidence::Invariant, "PMNS unitarity: Σβ P(νμ→νβ) = 1"),
                sum_overflow,
                1.0,
                1.0e-12,
            ),
            Check::absolute(
                "electron survival at L = 0",
                TERMS,
                (Evidence::Invariant, "P(νe→νe) = 1 at zero baseline"),
                l0_survival,
                1.0,
                1.0e-12,
            ),
            Check::relative(
                "2-flavour limit P(νμ→ντ)",
                TERMS,
                (
                    Evidence::Analytic,
                    "theta13=0, dm2_21=0: sin²(2θ23) sin²(Δm²31 L / 4E) = sin²(Δ) with Δ = 0.934 rad",
                ),
                p_limit,
                expected_limit,
                1.0e-6,
            ),
            Check::relative(
                "3-flavour analytic vs RK4 evolution",
                TERMS,
                (
                    Evidence::Convergence,
                    "PMNS amplitude vs RK4 (800 steps) integration of i dψ/dL = H ψ",
                ),
                p_analytic,
                p_rk4,
                1.0e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

fn neutrino_evolution_p(
    mix: &neutrino::Mixing,
    initial: neutrino::Flavor,
    energy: Energy,
    baseline: Length,
    steps: usize,
) -> f64 {
    let u = neutrino::pmns(mix);
    let dm = [0.0, mix.dm2_21_ev2, mix.dm2_31_ev2];
    let k = ELEMENTARY_CHARGE * ELEMENTARY_CHARGE
        / (2.0 * HBAR * SPEED_OF_LIGHT.value() * energy.value());
    let mut h = [[neutrino::Complex::new(0.0, 0.0); 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let mut acc = neutrino::Complex::new(0.0, 0.0);
            for (m, dmi) in dm.iter().enumerate() {
                let coeff = u[i][m].times(u[j][m].conj()).scale(dmi * k);
                acc = acc.plus(coeff);
            }
            h[i][j] = acc;
        }
    }
    let h_len = baseline.value() / steps as f64;
    let mut psi = [neutrino::Complex::new(0.0, 0.0); 3];
    psi[initial.index()] = neutrino::Complex::new(1.0, 0.0);
    let apply = |v: &[neutrino::Complex; 3]| -> [neutrino::Complex; 3] {
        let mut out = [neutrino::Complex::new(0.0, 0.0); 3];
        for i in 0..3 {
            let mut acc = neutrino::Complex::new(0.0, 0.0);
            for j in 0..3 {
                acc = acc.plus(h[i][j].times(v[j]));
            }
            out[i] = neutrino::Complex::new(acc.im, -acc.re); // -i H v
        }
        out
    };
    for _ in 0..steps {
        let k1 = apply(&psi);
        let mut tmp = psi;
        for i in 0..3 {
            tmp[i] = tmp[i].plus(k1[i].scale(0.5 * h_len));
        }
        let k2 = apply(&tmp);
        for i in 0..3 {
            tmp[i] = psi[i].plus(k2[i].scale(0.5 * h_len));
        }
        let k3 = apply(&tmp);
        for i in 0..3 {
            tmp[i] = psi[i].plus(k3[i].scale(h_len));
        }
        let k4 = apply(&tmp);
        for i in 0..3 {
            psi[i] = psi[i].plus(
                k1[i]
                    .plus(k2[i].scale(2.0))
                    .plus(k3[i].scale(2.0))
                    .plus(k4[i])
                    .scale(h_len / 6.0),
            );
        }
    }
    psi[initial.index()].norm_sq()
}

// ---------------------------------------------------------------------------
// 6. Electron capture (PH-02-040)
// ---------------------------------------------------------------------------

fn electron_capture_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-040"];
    let half_life = Time::new(p.si_value("micro.radiation.ec.half_life")?);
    let t_obs = Time::new(p.si_value("micro.radiation.ec.observation_time")?);
    let n = 50_000u32;
    let survivors = f64::from(electron_capture::sample_survivors(
        n, half_life, t_obs, 0xEC_00_01,
    ));
    let expected_frac = (-std::f64::consts::LN_2 * t_obs.value() / half_life.value()).exp();
    let expected_surv = f64::from(n) * expected_frac;
    let sigma_surv = (f64::from(n) * expected_frac * (1.0 - expected_frac)).sqrt();

    let excited = f64::from(electron_capture::sample_excited_branch(
        n,
        electron_capture::BE7_BRANCH_EXCITED,
        0xEC_00_02,
    ));
    let expected_excited = f64::from(n) * electron_capture::BE7_BRANCH_EXCITED;
    let sigma_excited = (f64::from(n)
        * electron_capture::BE7_BRANCH_EXCITED
        * (1.0 - electron_capture::BE7_BRANCH_EXCITED))
        .sqrt();

    let branch_sum = electron_capture::BE7_BRANCH_GROUND + electron_capture::BE7_BRANCH_EXCITED;
    let be7_half_default =
        Time::new(electron_capture::BE7_HALF_LIFE_DAYS * electron_capture::SECONDS_PER_DAY);
    let residual_30d = electron_capture::remaining_fraction(
        be7_half_default,
        Time::new(30.0 * electron_capture::SECONDS_PER_DAY),
    );

    let t_max = 2.0 * t_obs.value();
    let points: Vec<(f64, f64)> = (0..=200)
        .map(|i| {
            let t = t_max * f64::from(i) / 200.0;
            (
                t / 86400.0,
                (-std::f64::consts::LN_2 * t / half_life.value()).exp(),
            )
        })
        .collect();

    // Monte Carlo decay-time histogram for the diagnostic image.
    let lambda = std::f64::consts::LN_2 / half_life.value();
    let mc_times = decay::sample_decay_times(5000, lambda, 0xEC_00_03);
    let bins = 96usize;
    let mut counts = vec![0.0_f64; bins];
    for t in &mc_times {
        if t.value() >= 0.0 && t.value() < t_max {
            let b = (t.value() / t_max * bins as f64) as usize;
            if b < bins {
                counts[b] += 1.0;
            }
        }
    }
    let hist: Vec<(f64, f64)> = counts
        .iter()
        .enumerate()
        .map(|(i, c)| (((i as f64 + 0.5) / bins as f64) * t_max / 86400.0, *c))
        .collect();
    let ymax = scan_max(&hist) * 1.05;
    let image = plot_diagnostic(
        "ec_decay_histogram",
        &format!(
            "7Be 電子捕獲の崩壊時刻ヒストグラム（時間 d、0–{:.1} d、計数; 5000 核のモンテカルロ）",
            t_max / 86400.0
        ),
        &hist,
        (0.0, t_max / 86400.0),
        (0.0, ymax),
        160,
        96,
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "ec_remaining_fraction",
            "time (d)",
            "remaining fraction",
            points,
        )],
        checks: vec![
            Check::absolute(
                "7Be excited branch sum to 1",
                TERMS,
                (
                    Evidence::Invariant,
                    "0.896 + 0.104 = 1.0 (branching conservation)",
                ),
                branch_sum,
                1.0,
                1.0e-9,
            ),
            Check::absolute(
                "remaining nuclei at observation time (Monte Carlo)",
                TERMS,
                (
                    Evidence::Analytic,
                    "exp(-ln2 t/T½) vs 50,000 Bernoulli trials (3σ binomial)",
                ),
                survivors,
                expected_surv,
                3.0 * sigma_surv,
            ),
            Check::absolute(
                "excited branch count (Monte Carlo)",
                TERMS,
                (
                    Evidence::Analytic,
                    "10.4 % excited branch vs 50,000 Bernoulli trials (3σ binomial)",
                ),
                excited,
                expected_excited,
                3.0 * sigma_excited,
            ),
            Check::absolute(
                "7Be residual fraction after 30 days",
                TERMS,
                (
                    Evidence::Measured,
                    "7Be residual fraction after 30 d = 0.677 (card example, not checked)",
                ),
                residual_30d,
                0.677,
                1.0e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 7. Internal conversion (PH-02-041)
// ---------------------------------------------------------------------------

fn internal_conversion_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-041"];
    let alpha_scale = p.si_value("micro.radiation.ic.alpha_scale")?;
    let alpha = internal_conversion::conversion_coefficient(alpha_scale);
    let gamma_intensity = internal_conversion::CS137_GAMMA_INTENSITY;
    let gamma_energy = Energy::new(kev_to_j(internal_conversion::CS137_GAMMA_KEV));
    let binding = Energy::new(kev_to_j(internal_conversion::BA_K_BINDING_KEV));
    let electron_energy = internal_conversion::conversion_electron_energy(gamma_energy, binding)
        .map_err(echo_lab::lab_err)?;
    let conv_per_decay =
        internal_conversion::conversion_electrons_per_decay(gamma_intensity, alpha);
    let total_transitions = internal_conversion::transitions_per_decay(gamma_intensity, alpha);
    let gamma_rate = gamma_intensity;
    let gamma_energy_kev = j_to_mev(gamma_energy.value()) * 1000.0;
    let electron_energy_kev = j_to_mev(electron_energy.value()) * 1000.0;

    let n = 100_000u32;
    let sampled = f64::from(internal_conversion::sample_conversion_electrons(
        n,
        gamma_intensity,
        alpha,
        0x1C_00_01,
    ));
    let expected_sampled = f64::from(n) * gamma_intensity * alpha;
    let p_conv = gamma_intensity * alpha;
    let sigma_sampled = (f64::from(n) * p_conv * (1.0 - p_conv)).sqrt();

    let points: Vec<(f64, f64)> = (0..=260)
        .map(|i| {
            let e = 600.0 + 75.0 * f64::from(i) / 260.0;
            let y = gamma_intensity * gauss(e, gamma_energy_kev, 0.6)
                + conv_per_decay * gauss(e, electron_energy_kev, 0.6);
            (e, y)
        })
        .collect();
    let ymax = scan_max(&points) * 1.05;
    let image = plot_diagnostic(
        "conversion_spectrum",
        &format!(
            "137Cs の γ 線と内部転換電子のスペクトル（エネルギー keV、600–675 keV、崩壊あたりの強度; 縦線 = α = {:.3}）",
            alpha
        ),
        &points,
        (600.0, 675.0),
        (0.0, ymax),
        160,
        96,
    )?;

    let reference_electrons = internal_conversion::conversion_electrons_per_decay(
        internal_conversion::CS137_GAMMA_INTENSITY,
        internal_conversion::CS137_ALPHA_TOTAL,
    );

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "conversion_spectrum",
            "energy (keV)",
            "intensity per decay",
            points,
        )],
        checks: vec![
            Check::relative(
                "total transition rate / gamma rate",
                TERMS,
                (
                    Evidence::Invariant,
                    "Gamma_total = Gamma_gamma (1 + alpha); rate conservation",
                ),
                total_transitions / gamma_rate,
                1.0 + alpha,
                1.0e-9,
            ),
            Check::absolute(
                "conversion electrons per decay (Monte Carlo)",
                TERMS,
                (
                    Evidence::Invariant,
                    "branching E[e-/decay] = I_gamma alpha; 100,000 sampled decays (3σ)",
                ),
                sampled,
                expected_sampled,
                3.0 * sigma_sampled,
            ),
            Check::relative(
                "conversion electron energy conservation",
                TERMS,
                (
                    Evidence::Invariant,
                    "E_e + B_K = E_gamma = 661.66 keV (card value, not checked)",
                ),
                electron_energy_kev + internal_conversion::BA_K_BINDING_KEV,
                internal_conversion::CS137_GAMMA_KEV,
                1.0e-12,
            ),
            Check::absolute(
                "137Cs conversion electrons per decay (card worked example)",
                TERMS,
                (
                    Evidence::Measured,
                    "0.851 x 0.110 = 0.09361 (card example; rounded to 0.094; not checked)",
                ),
                reference_electrons,
                0.09361,
                1.0e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 8. Photoelectric effect (PH-02-048)
// ---------------------------------------------------------------------------

fn photoelectric_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-048"];
    let wavelength = Length::new(p.si_value("micro.radiation.photoelectric.wavelength")?);
    let work = photoelectric::caesium_work_function();
    let bandgap = photoelectric::silicon_band_gap();

    let threshold_nm = photoelectric::threshold_wavelength(work).value() * 1.0e9;
    let cutoff_nm = photoelectric::semiconductor_cutoff(bandgap).value() * 1.0e9;

    let points: Vec<(f64, f64)> = (0..=260)
        .map(|i| {
            let nm = 250.0 + 950.0 * f64::from(i) / 260.0;
            let ke =
                photoelectric::photoelectron_energy_from_wavelength(Length::new(nm * 1.0e-9), work);
            (nm, ke.value() / ELEMENTARY_CHARGE)
        })
        .collect();
    let lambdas_marker = wavelength.value() * 1.0e9;
    let mut field = vec![0.0; 160 * 96];
    draw_curve(
        &mut field,
        160,
        96,
        &points,
        (250.0, 1200.0),
        (0.0, 3.5),
        1.0,
    );
    let marker = (lambdas_marker - 250.0) / (1200.0 - 250.0);
    draw_vertical_marker(&mut field, 160, 96, marker, 0.65);
    let image = LabImage::false_color(
        "photoelectron_response",
        format!(
            "Cs 光電面の光電子最大運動エネルギー（eV、波長 250–1200 nm、縦線 = 入射 {:.1} nm）",
            lambdas_marker
        ),
        160,
        96,
        &field,
        (0.0, 1.0),
    )?;

    let ke_400 = photoelectric::photoelectron_energy_from_wavelength(Length::new(400.0e-9), work);
    let photon_hbar = std::f64::consts::TAU * HBAR * SPEED_OF_LIGHT.value() / 400.0e-9;
    let ke_400_expected = (photon_hbar - work.value()).max(0.0);
    let ke_800 = photoelectric::photoelectron_energy_from_wavelength(Length::new(800.0e-9), work);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "photoelectron_response",
            "wavelength (nm)",
            "max photoelectron kinetic energy (eV)",
            points,
        )],
        checks: vec![
            Check::absolute(
                "Cs threshold wavelength (nm)",
                TERMS,
                (
                    Evidence::Measured,
                    "Cs external photoelectric threshold ~590 nm (card value, not checked)",
                ),
                threshold_nm,
                590.0,
                2.0,
            ),
            Check::absolute(
                "Si internal photoelectric cutoff (nm)",
                TERMS,
                (
                    Evidence::Measured,
                    "Si band gap 1.12 eV -> cutoff 1107 nm (card value, not checked)",
                ),
                cutoff_nm,
                1107.0,
                1.0,
            ),
            Check::relative(
                "photoelectron energy at 400 nm via h c/λ vs 2πħ c/λ",
                TERMS,
                (
                    Evidence::Analytic,
                    "E_k = h c/λ - W vs 2πħ c/λ - W (independent constant path)",
                ),
                ke_400.value(),
                ke_400_expected,
                1.0e-9,
            ),
            Check::absolute(
                "photoelectron energy clamps to zero at 800 nm",
                TERMS,
                (
                    Evidence::Invariant,
                    "below threshold hν < W: E_k = 0, no negative kinetic energy",
                ),
                ke_800.value(),
                0.0,
                1.0e-15,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 9. Compton scattering (PH-02-049)
// ---------------------------------------------------------------------------

fn compton_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-049"];
    let photon = Energy::new(p.si_value("micro.radiation.compton.photon_energy")?);
    let theta = p.si_value("micro.radiation.compton.scattering_angle")?;

    let delta_angle_pts: Vec<(f64, f64)> = (0..=180)
        .map(|i| {
            let th = std::f64::consts::PI * f64::from(i) / 180.0;
            let e_prime = compton::scattered_energy(photon, th);
            (th, e_prime.value() / MEV_IN_J)
        })
        .collect();
    let field_series: Vec<(f64, f64)> = (0..=180)
        .map(|i| {
            let th = std::f64::consts::PI * f64::from(i) / 180.0;
            (
                th.to_degrees(),
                compton::klein_nishina_differential(photon, th) / 1.0e-28,
            )
        })
        .collect();
    let ymax = scan_max(&delta_angle_pts) * 1.05;
    let mut field = vec![0.0; 160 * 96];
    draw_curve(
        &mut field,
        160,
        96,
        &delta_angle_pts,
        (0.0, std::f64::consts::PI),
        (0.0, ymax),
        1.0,
    );
    let marker = theta / std::f64::consts::PI;
    draw_vertical_marker(&mut field, 160, 96, marker, 0.65);
    let image = LabImage::false_color(
        "compton_energy_angle",
        format!(
            "散乱光子エネルギー E'（MeV、角度 0–180°、入射 {:.1} keV、縦線 = 散乱角 {:.0}°）",
            j_to_mev(photon.value()) * 1000.0,
            theta.to_degrees()
        ),
        160,
        96,
        &field,
        (0.0, 1.0),
    )?;

    let e_ref = Energy::new(kev_to_j(661.66));
    let edge_kev = (e_ref.value() - compton::scattered_energy(e_ref, std::f64::consts::PI).value())
        / kev_to_j(1.0);
    let ratio_thomson =
        compton::klein_nishina_total(Energy::new(ev_to_j(1.0)), 2000) / compton::thomson_total();
    let e_prime = compton::scattered_energy(photon, theta);
    let e_prime_wavelength = compton::scattered_energy_from_wavelength(photon, theta);

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "klein_nishina_differential",
            "scattering angle (deg)",
            "dσ/dΩ (barn sr^-1)",
            field_series,
        )],
        checks: vec![
            Check::absolute(
                "Cs-137 662 keV Compton edge (keV)",
                TERMS,
                (
                    Evidence::Measured,
                    "Compton edge for 662 keV gamma ~477.3 keV (card value, not checked)",
                ),
                edge_kev,
                477.3,
                0.4773,
            ),
            Check::relative(
                "Klein-Nishina integral / Thomson total cross section at 1 eV",
                TERMS,
                (
                    Evidence::Analytic,
                    "low-energy Klein-Nishina approaches (8π/3) r_e²",
                ),
                ratio_thomson,
                1.0,
                1.0e-4,
            ),
            Check::relative(
                "E' from energy-angle formula vs wavelength-shift formula",
                TERMS,
                (
                    Evidence::Analytic,
                    "E/(1+x(1-cosθ)) vs hc/(hc/E + λ_C(1-cosθ))",
                ),
                e_prime.value(),
                e_prime_wavelength.value(),
                1.0e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 10. Bremsstrahlung (PH-02-050)
// ---------------------------------------------------------------------------

fn bremsstrahlung_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-050"];
    let electron = Energy::new(p.si_value("micro.radiation.brems.electron_energy")?);
    let thickness = p.si_value("micro.radiation.brems.mass_thickness")?;
    let x0 = bremsstrahlung::radiation_length_tsai(82.0, 207.2);
    let x0_g_cm2 = x0 / bremsstrahlung::G_CM2_TO_KG_M2;
    let out = bremsstrahlung::energy_after_thickness(electron, thickness, x0);

    let x_max_default = 3.0 * thickness;
    let thickness_points: Vec<(f64, f64)> = (0..=200)
        .map(|i| {
            let x = x_max_default * f64::from(i) / 200.0;
            (
                x / bremsstrahlung::G_CM2_TO_KG_M2,
                j_to_mev(bremsstrahlung::energy_after_thickness(electron, x, x0).value()),
            )
        })
        .collect();

    let e0_mev = j_to_mev(electron.value());
    let kmin = 0.01 * e0_mev;
    let norm = bremsstrahlung::kramers_number_spectrum(electron, Energy::new(mev_to_j(kmin)));
    let spectrum_points: Vec<(f64, f64)> = (0..=240)
        .map(|i| {
            let k_mev = kmin + (e0_mev - kmin) * f64::from(i) / 240.0;
            let n = bremsstrahlung::kramers_number_spectrum(electron, Energy::new(mev_to_j(k_mev)));
            (k_mev, n / norm)
        })
        .collect();
    let image = plot_diagnostic(
        "bremsstrahlung_spectrum",
        &format!(
            "Kramers 制動放射の光子数スペクトル（光子エネルギー MeV、{:.3}–{:.1} MeV、相対値; 入射電子 {:.1} MeV）",
            kmin, e0_mev, e0_mev
        ),
        &spectrum_points,
        (kmin, e0_mev),
        (0.0, 1.05),
        160,
        96,
    )?;

    // RK4 integration of dE/dx = -E/X0 in the lab.
    let steps = 2000usize;
    let h = thickness / steps as f64;
    let mut e_rk4 = electron.value();
    for _ in 0..steps {
        let f = |e: f64| -e / x0;
        let k1 = f(e_rk4);
        let k2 = f(e_rk4 + 0.5 * h * k1);
        let k3 = f(e_rk4 + 0.5 * h * k2);
        let k4 = f(e_rk4 + h * k3);
        e_rk4 += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "electron_energy_loss",
                "mass thickness (g cm^-2)",
                "electron energy (MeV)",
                thickness_points,
            ),
            Series::new(
                "kramers_photon_spectrum",
                "photon energy (MeV)",
                "relative photon number spectrum",
                spectrum_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "lead radiation length from Tsai formula (g cm^-2)",
                TERMS,
                (
                    Evidence::Measured,
                    "Tsai 1974 formula 6.31 g cm^-2 vs PDG 6.37 g cm^-2 (card, not checked)",
                ),
                x0_g_cm2,
                6.37,
                0.02,
            ),
            Check::relative(
                "exponential energy loss vs RK4 integration",
                TERMS,
                (
                    Evidence::Convergence,
                    "E = E0 exp(-x/X0) vs RK4 (2000 steps) of dE/dx = -E/X0",
                ),
                out.value() / electron.value(),
                e_rk4 / electron.value(),
                1.0e-4,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 11. Stopping power and Bragg peak (PH-02-051, PH-02-052)
// ---------------------------------------------------------------------------

fn stopping_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-051", "PH-02-052"];
    let energy = Energy::new(p.si_value("micro.radiation.stopping.proton_energy")?);
    let water = stopping::Medium::water();

    let s100 = stopping::si_to_mev_cm2_g(stopping::bethe_bloch(
        Energy::new(mev_to_j(100.0)),
        PROTON_MASS,
        1.0,
        &water,
    ));
    let s150 = stopping::si_to_mev_cm2_g(stopping::bethe_bloch(
        Energy::new(mev_to_j(150.0)),
        PROTON_MASS,
        1.0,
        &water,
    ));
    let range100 =
        stopping::csda_range_mass(Energy::new(mev_to_j(100.0)), PROTON_MASS, 1.0, &water, 4096)
            / 10.0;

    let t_max = stopping::max_transfer_energy(energy, PROTON_MASS);
    let violation = (t_max.value() - energy.value()).max(0.0);

    let profile400 = stopping::bragg_profile(energy, PROTON_MASS, 1.0, &water, 400);
    let profile800 = stopping::bragg_profile(energy, PROTON_MASS, 1.0, &water, 800);
    let deposited = stopping::deposited_energy(&profile400) / energy.value();
    let peak_change_cm = (profile800.peak_depth_m - profile400.peak_depth_m).abs() * 100.0;

    let energy_mev = j_to_mev(energy.value());
    let s_points: Vec<(f64, f64)> = (0..=240)
        .map(|i| {
            let e_mev = 1.0 + (energy_mev - 1.0) * f64::from(i) / 240.0;
            let s = stopping::bethe_bloch(Energy::new(mev_to_j(e_mev)), PROTON_MASS, 1.0, &water);
            (e_mev, stopping::si_to_mev_cm2_g(s))
        })
        .collect();
    let depth_points: Vec<(f64, f64)> = profile400
        .dose_si
        .iter()
        .enumerate()
        .map(|(i, dose)| {
            let depth_cm = profile400.depth_mass_kg_m2[i] / water.density.value() * 100.0;
            (depth_cm, stopping::si_to_mev_cm2_g(*dose))
        })
        .collect();
    let depth_ymax = scan_max(&depth_points) * 1.05;
    let profile_image = plot_diagnostic(
        "bragg_profile",
        &format!(
            "陽子の深さ方向のエネルギー付与（深さ cm、0–{:.2} cm、MeV cm^2 g^-1; 入射 {:.1} MeV）",
            depth_points.last().map(|p| p.0).unwrap_or(0.0),
            energy_mev
        ),
        &depth_points,
        (0.0, depth_points.last().map(|p| p.0).unwrap_or(1.0)),
        (0.0, depth_ymax),
        160,
        96,
    )?;

    // Camera image of plastic-scintillator light along the track.
    let color_xyz = normalized_xyz(color::xyz_of(|nm| gauss(nm, 420.0, 40.0)));
    let width = 576usize;
    let height = 144usize;
    let max_dose = scan_max(&depth_points);
    let mut xyz = vec![[0.0_f64; 3]; width * height];
    for px in 0..width {
        let frac = px as f64 / (width - 1) as f64;
        let max_depth = depth_points.last().map(|p| p.0).unwrap_or(1.0);
        let target = frac * max_depth;
        let mut idx = 0usize;
        while idx + 1 < depth_points.len() && depth_points[idx + 1].0 < target {
            idx += 1;
        }
        let intensity = (depth_points[idx].1 / max_dose).clamp(0.0, 1.0);
        for py in 0..height {
            let idx_px = py * width + px;
            for c in 0..3 {
                xyz[idx_px][c] = color_xyz[c] * intensity;
            }
        }
    }
    let glow_image = LabImage::from_xyz(
        "scintillator_glow",
        "プラスチックシンチレータの発光（深さ方向、相対輝度 0–1、発光スペクトル 420 nm）",
        width,
        height,
        &xyz,
        1.0,
    )?;

    Ok(LabOutput {
        images: vec![profile_image, glow_image],
        series: vec![
            Series::new(
                "stopping_power",
                "proton kinetic energy (MeV)",
                "mass stopping power (MeV cm^2 g^-1)",
                s_points,
            ),
            Series::new(
                "bragg_profile",
                "depth in water (cm)",
                "dose per mass thickness (MeV cm^2 g^-1)",
                depth_points,
            ),
        ],
        checks: vec![
            Check::relative(
                "water proton stopping power at 100 MeV (MeV cm^2 g^-1)",
                TERMS,
                (
                    Evidence::Measured,
                    "NIST PSTAR water proton S(100 MeV) = 7.29 MeV cm^2 g^-1 (card, not checked)",
                ),
                s100,
                7.29,
                0.01,
            ),
            Check::relative(
                "water proton stopping power at 150 MeV (MeV cm^2 g^-1)",
                TERMS,
                (
                    Evidence::Measured,
                    "NIST PSTAR water proton S(150 MeV) = 5.45 MeV cm^2 g^-1 (card, not checked)",
                ),
                s150,
                5.45,
                0.01,
            ),
            Check::absolute(
                "violation of T_max <= projectile kinetic energy",
                TERMS,
                (
                    Evidence::Invariant,
                    "max(0, T_max - T) must be zero (non-relativistic bound)",
                ),
                violation,
                0.0,
                0.0,
            ),
            Check::relative(
                "water proton CSDA range at 100 MeV (g cm^-2)",
                TERMS,
                (
                    Evidence::Measured,
                    "NIST PSTAR CSDA range at 100 MeV = 7.718 g cm^-2 (card, not checked)",
                ),
                range100,
                7.718,
                0.01,
            ),
            Check::relative(
                "deposited energy / incident energy",
                TERMS,
                (
                    Evidence::Invariant,
                    "sum of dose x mass thickness over the Bragg profile equals E0",
                ),
                deposited,
                1.0,
                1.0e-6,
            ),
            Check::absolute(
                "Bragg peak position change on grid refinement (cm)",
                TERMS,
                (
                    Evidence::Convergence,
                    "peak depth from 400 vs 800 energy bins; change <= 0.01 cm",
                ),
                peak_change_cm,
                0.0,
                0.01,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// 12. Air shower (PH-02-053)
// ---------------------------------------------------------------------------

fn air_shower_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    const TERMS: &[&str] = &["PH-02-053"];
    let primary = Energy::new(p.si_value("micro.radiation.shower.primary_energy")?);
    let zenith = p.si_value("micro.radiation.shower.zenith_angle")?;
    let ec = air_shower::air_critical_energy();
    let x0 = air_shower::AIR_RADIATION_LENGTH_KG_M2;
    let lambda = air_shower::AIR_ABSORPTION_LENGTH_KG_M2;
    let ground_slant = air_shower::slant_depth(air_shower::SEA_LEVEL_VERTICAL_DEPTH_KG_M2, zenith);

    // Independent check: explicit particle-list Heitler cascade at E = 1024 Ec.
    let e_test = Energy::new(ec.value() * 1024.0);
    let split_len = air_shower::splitting_length(x0);
    let mut energies = vec![e_test.value()];
    let mut depth = 0.0_f64;
    let mut max_count = energies.len();
    let mut max_depth = 0.0_f64;
    loop {
        let mut next = Vec::new();
        for e in &energies {
            let half = 0.5 * *e;
            if half >= ec.value() {
                next.push(half);
                next.push(half);
            }
        }
        if next.is_empty() {
            break;
        }
        depth += split_len;
        if next.len() >= max_count {
            max_count = next.len();
            max_depth = depth;
        }
        energies = next;
        if energies.len() > 4096 {
            break;
        }
    }
    let model_xmax_test = air_shower::heitler_xmax(e_test, ec, x0);
    let model_nmax_test = air_shower::heitler_nmax(e_test, ec);

    let xmax_current = air_shower::heitler_xmax(primary, ec, x0);
    let nmax_current = air_shower::heitler_nmax(primary, ec);

    let depth_g_cm2 = (ground_slant / 10.0).max(2.0 * xmax_current / 10.0);
    let profile: Vec<(f64, f64)> = (0..=240)
        .map(|i| {
            let x = depth_g_cm2 * f64::from(i) / 240.0 * 10.0;
            (
                x / 10.0,
                air_shower::gaisser_hillas(primary, ec, x0, lambda, x),
            )
        })
        .collect();

    let slant60 = air_shower::slant_depth(
        air_shower::SEA_LEVEL_VERTICAL_DEPTH_KG_M2,
        60.0_f64.to_radians(),
    ) / 10.0;
    let expected_slant60 =
        (air_shower::SEA_LEVEL_VERTICAL_DEPTH_KG_M2 / 10.0) / 60.0_f64.to_radians().cos();

    let image = air_shower_camera_image(primary, zenith)?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new(
            "shower_profile",
            "slant depth (g cm^-2)",
            "particle count N",
            profile,
        )],
        checks: vec![
            Check::relative(
                "X_max at E = 1024 Ec vs explicit particle-list cascade",
                TERMS,
                (
                    Evidence::Convergence,
                    "closed-form Heitler X_max vs explicit particle list splitting every X0 ln2",
                ),
                model_xmax_test,
                max_depth,
                1.0e-12,
            ),
            Check::relative(
                "N_max at E = 1024 Ec vs explicit particle-list cascade",
                TERMS,
                (
                    Evidence::Convergence,
                    "closed-form N_max = E/Ec vs explicit particle count",
                ),
                model_nmax_test,
                max_count as f64,
                1.0e-12,
            ),
            Check::relative(
                "slant depth at 60 deg (g cm^-2)",
                TERMS,
                (
                    Evidence::Analytic,
                    "X_slant = X_vertical / cos θ; at 60 deg the depth doubles",
                ),
                slant60,
                expected_slant60,
                1.0e-12,
            ),
        ],
        warnings: if nmax_current <= 0.0 {
            vec!["一次粒子のエネルギーが臨界エネルギー以下です。".to_string()]
        } else {
            Vec::new()
        },
        ..LabOutput::default()
    })
}

fn air_shower_camera_image(primary: Energy, zenith: f64) -> Result<LabImage, LabError> {
    let width = 128usize;
    let height = 128usize;
    let ec = air_shower::air_critical_energy();
    let x0 = air_shower::AIR_RADIATION_LENGTH_KG_M2;
    let lambda = air_shower::AIR_ABSORPTION_LENGTH_KG_M2;
    let nmax = air_shower::heitler_nmax(primary, ec).max(1.0);
    let ground_slant = air_shower::slant_depth(air_shower::SEA_LEVEL_VERTICAL_DEPTH_KG_M2, zenith);
    let xmax = air_shower::heitler_xmax(primary, ec, x0);
    let max_depth = ground_slant.max(2.5 * xmax).max(1.0);
    let color_xyz = normalized_xyz(color::xyz_of(|nm| {
        gauss(nm, 337.0, 2.0) + 0.7 * gauss(nm, 391.0, 2.0) + 0.08
    }));
    let mut xyz = vec![[0.0_f64; 3]; width * height];
    let y_top = 8.0_f64;
    let y_bot = (height - 8) as f64;
    for row in 0..height {
        let frac = (row as f64 - y_top) / (y_bot - y_top);
        if !(0.0..=1.0).contains(&frac) {
            continue;
        }
        let depth = frac * max_depth;
        let n = air_shower::gaisser_hillas(primary, ec, x0, lambda, depth);
        let intensity = (n / nmax).clamp(0.0, 1.0);
        if intensity <= 0.0 {
            continue;
        }
        let cx =
            (width as f64 * 0.35) + frac * (width as f64 * 0.30) * zenith.tan().clamp(-0.9, 0.9);
        let x0i = (cx - 2.0).floor() as isize;
        let x1i = (cx + 2.0).ceil() as isize;
        for px in x0i.max(0)..=x1i.min((width - 1) as isize) {
            let dx = px as f64 - cx;
            let wgt = (-0.5 * dx * dx / (1.2 * 1.2)).exp() * intensity;
            let idx = row * width + px as usize;
            for c in 0..3 {
                xyz[idx][c] += color_xyz[c] * wgt;
            }
        }
    }
    LabImage::from_xyz(
        "air_shower_fluorescence",
        format!(
            "大気蛍光の縦方向の発達（夜天、337/391 nm の窒素発光、天頂角 {:.2} rad、相対輝度 0–1）",
            zenith
        ),
        width,
        height,
        &xyz,
        1.0,
    )
}

// ---------------------------------------------------------------------------
// Labs registry
// ---------------------------------------------------------------------------

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "micro.radiation.decay",
            title: "放射性崩壊と半減期",
            terms: &["PH-02-023", "PH-02-047"],
            params: &[
                "micro.radiation.decay.half_life",
                "micro.radiation.decay.observation_time",
            ],
            run: decay_lab,
        },
        Lab {
            id: "micro.radiation.alpha",
            title: "アルファ崩壊の二体運動学",
            terms: &["PH-02-024"],
            params: &["micro.radiation.alpha.q_value"],
            run: alpha_lab,
        },
        Lab {
            id: "micro.radiation.beta",
            title: "ベータ崩壊スペクトルとチェレンコフ閾値",
            terms: &["PH-02-025"],
            params: &[
                "micro.radiation.beta.q_value",
                "micro.radiation.beta.refractive_index",
            ],
            run: beta_lab,
        },
        Lab {
            id: "micro.radiation.gamma",
            title: "ガンマ遷移と反跳",
            terms: &["PH-02-026"],
            params: &["micro.radiation.gamma.nucleus_mass_number"],
            run: gamma_lab,
        },
        Lab {
            id: "micro.radiation.neutrino",
            title: "ニュートリノ振動",
            terms: &["PH-02-030"],
            params: &[
                "micro.radiation.neutrino.energy",
                "micro.radiation.neutrino.baseline",
            ],
            run: neutrino_lab,
        },
        Lab {
            id: "micro.radiation.electron_capture",
            title: "電子捕獲（7Be）",
            terms: &["PH-02-040"],
            params: &[
                "micro.radiation.ec.half_life",
                "micro.radiation.ec.observation_time",
            ],
            run: electron_capture_lab,
        },
        Lab {
            id: "micro.radiation.internal_conversion",
            title: "内部転換（137Cs）",
            terms: &["PH-02-041"],
            params: &["micro.radiation.ic.alpha_scale"],
            run: internal_conversion_lab,
        },
        Lab {
            id: "micro.radiation.photoelectric",
            title: "光電効果の閾値",
            terms: &["PH-02-048"],
            params: &["micro.radiation.photoelectric.wavelength"],
            run: photoelectric_lab,
        },
        Lab {
            id: "micro.radiation.compton",
            title: "コンプトン散乱",
            terms: &["PH-02-049"],
            params: &[
                "micro.radiation.compton.photon_energy",
                "micro.radiation.compton.scattering_angle",
            ],
            run: compton_lab,
        },
        Lab {
            id: "micro.radiation.bremsstrahlung",
            title: "制動放射と放射長",
            terms: &["PH-02-050"],
            params: &[
                "micro.radiation.brems.electron_energy",
                "micro.radiation.brems.mass_thickness",
            ],
            run: bremsstrahlung_lab,
        },
        Lab {
            id: "micro.radiation.stopping",
            title: "阻止能とブラッグピーク",
            terms: &["PH-02-051", "PH-02-052"],
            params: &["micro.radiation.stopping.proton_energy"],
            run: stopping_lab,
        },
        Lab {
            id: "micro.radiation.shower",
            title: "宇宙線空気シャワー",
            terms: &["PH-02-053"],
            params: &[
                "micro.radiation.shower.primary_energy",
                "micro.radiation.shower.zenith_angle",
            ],
            run: air_shower_lab,
        },
    ]
}
