//! Phenomenon labs of T-0417: model layers, approximations, scope and reproducibility.
//!
//! Terms: PH-31-001, PH-31-002, PH-31-003, PH-31-004, PH-31-005, PH-31-006,
//! PH-31-007, PH-31-008, PH-31-009, PH-31-010, PH-31-011, PH-31-012, PH-31-013,
//! PH-31-014, PH-31-015, PH-31-016, PH-31-017, PH-31-018

use std::f64::consts::LN_2;

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Length, Temperature, Time};
use echo_lab::{Check, Evidence, Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::convergence::estimate_order;
use crate::model_distinctions::{
    Classification, Declaration, FidelityGoal, ModelLayer, RadiationConstants, Scope,
    curie_weiss_exact, curie_weiss_mean_field, fit_power_law, integrate_linear_verlet,
    integrate_pendulum, linear_interpolate, linear_verlet_energy_relative_amplitude,
    linear_verlet_exact_displacement, logistic_map, max_midpoint_interpolation_error,
    pendulum_period_exact, pendulum_period_small_angle, period_from_zero_crossing,
    phenomenological_flux, planck_exitance_numeric, planck_spectral_radiance, quantize_render,
    rayleigh_jeans_spectral_radiance, stefan_boltzmann_constant, stefan_boltzmann_exitance,
    weber_fechner_response, wien_spectral_radiance,
};

/// All labs of T-0417.
///
/// Terms: PH-31-001, PH-31-002, PH-31-003, PH-31-004, PH-31-005, PH-31-006,
/// PH-31-007, PH-31-008, PH-31-009, PH-31-010, PH-31-011, PH-31-012, PH-31-013,
/// PH-31-014, PH-31-015, PH-31-016, PH-31-017, PH-31-018
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "validate.pendulum_layers",
            title: "振り子を法則・数学・数値・描画・知覚の各層で表す",
            terms: &[
                "PH-31-001",
                "PH-31-002",
                "PH-31-003",
                "PH-31-004",
                "PH-31-005",
                "PH-31-006",
            ],
            params: &[
                "validate.model_distinctions.pendulum_length",
                "validate.model_distinctions.pendulum_gravity",
                "validate.model_distinctions.pendulum_amplitude",
                "validate.model_distinctions.step_fraction",
                "validate.model_distinctions.render_levels",
                "validate.model_distinctions.perception_reference",
            ],
            run: pendulum_layers,
        },
        Lab {
            id: "validate.radiation_approximations",
            title: "黒体放射の第一原理と近似・現象論モデル",
            terms: &["PH-31-007", "PH-31-013", "PH-31-014"],
            params: &[
                "validate.model_distinctions.planck_temperature",
                "validate.model_distinctions.spectral_wavelength",
                "validate.model_distinctions.stefan_fit_exponent",
            ],
            run: radiation_approximations,
        },
        Lab {
            id: "validate.stochastic_mean_field",
            title: "平均場近似・決定論的カオス・確率論的過程・再現性",
            terms: &["PH-31-011", "PH-31-012", "PH-31-015", "PH-31-017"],
            params: &[
                "validate.model_distinctions.ising_beta_j",
                "validate.model_distinctions.ising_field",
                "validate.model_distinctions.random_walk_steps",
                "validate.model_distinctions.random_seed",
            ],
            run: stochastic_mean_field,
        },
        Lab {
            id: "validate.perceptual_physical_agreement",
            title: "完全再現・知覚的一致・物理的一致の区別",
            terms: &["PH-31-008", "PH-31-009", "PH-31-010"],
            params: &[
                "validate.model_distinctions.pendulum_length",
                "validate.model_distinctions.pendulum_gravity",
                "validate.model_distinctions.pendulum_amplitude",
                "validate.model_distinctions.step_fraction",
                "validate.model_distinctions.perception_reference",
            ],
            run: perceptual_physical_agreement,
        },
        Lab {
            id: "validate.scope_interpolation",
            title: "内挿と外挿・適用範囲の境界",
            terms: &["PH-31-016", "PH-31-018"],
            params: &[
                "validate.model_distinctions.small_angle_limit",
                "validate.model_distinctions.extrapolation_span",
                "validate.model_distinctions.interp_grid_points",
            ],
            run: scope_interpolation,
        },
    ]
}

/// Terms: PH-31-001, PH-31-002, PH-31-003, PH-31-004, PH-31-005, PH-31-006
fn pendulum_layers(p: &ParamSet) -> Result<LabOutput, LabError> {
    let length = Length::new(p.si_value("validate.model_distinctions.pendulum_length")?);
    let gravity = Acceleration::new(p.si_value("validate.model_distinctions.pendulum_gravity")?);
    let amplitude = p.si_value("validate.model_distinctions.pendulum_amplitude")?;
    let step_fraction = p.si_value("validate.model_distinctions.step_fraction")?;
    let levels_f = p.si_value("validate.model_distinctions.render_levels")?;
    let reference = p.si_value("validate.model_distinctions.perception_reference")?;
    let levels = levels_f.round().max(2.0) as usize;

    let t_small = pendulum_period_small_angle(length, gravity).map_err(lab_err)?;
    let dt = Time::new(t_small.value() * step_fraction);
    let steps = ((1.25 / step_fraction).ceil() as usize).max(8);
    let path = integrate_pendulum(length, gravity, amplitude, dt, steps).map_err(lab_err)?;
    let period_ode = period_from_zero_crossing(&path)
        .ok_or_else(|| LabError("no zero crossing in the pendulum path".into()))?;
    let period_exact = pendulum_period_exact(length, gravity, amplitude)
        .map_err(lab_err)?
        .value();

    // Small-angle limit at amplitude 1e-3 rad.
    let tiny = 1e-3;
    let period_tiny = pendulum_period_exact(length, gravity, tiny)
        .map_err(lab_err)?
        .value();
    let limit_ratio = period_tiny / t_small.value();

    // Leading nonlinear correction: (T_exact / T_small - 1) / a^2 -> 1/16.
    let a_test = 0.05;
    let period_test = pendulum_period_exact(length, gravity, a_test)
        .map_err(lab_err)?
        .value();
    let correction_coefficient = (period_test / t_small.value() - 1.0) / (a_test * a_test);

    // Convergence of the numerical period: O(dt^2).
    let mut hs = Vec::new();
    let mut errs = Vec::new();
    for fraction in [0.02f64, 0.01, 0.005] {
        let d = Time::new(t_small.value() * fraction);
        let n = ((1.25 / fraction).ceil() as usize).max(8);
        let path = integrate_pendulum(length, gravity, amplitude, d, n).map_err(lab_err)?;
        if let Some(period) = period_from_zero_crossing(&path) {
            hs.push(fraction);
            errs.push(((period - period_exact) / period_exact).abs());
        }
    }
    let order = estimate_order(&hs, &errs);

    // Rendering: quantize a uniform ramp of values in [0, 1].
    let samples = levels * 64;
    let mut sum_sq = 0.0f64;
    let mut max_err = 0.0f64;
    let mut ramp_points = Vec::with_capacity(65);
    let mut max_quantized = 0.0f64;
    for i in 0..samples {
        let value = (i as f64 + 0.5) / samples as f64;
        let q = quantize_render(value, levels).map_err(lab_err)?;
        let e = q - value;
        sum_sq += e * e;
        max_err = max_err.max(e.abs());
        if i % (samples / 64).max(1) == 0 {
            ramp_points.push((value, q));
        }
        if q > max_quantized {
            max_quantized = q;
        }
    }
    let rms_error = (sum_sq / samples as f64).sqrt();
    let step = 1.0 / (levels - 1) as f64;
    let expected_rms = step / 12f64.sqrt();
    let _ = (max_err, max_quantized);

    // Perception: Weber-Fechner response; a doubling is ln 2 independent of the reference.
    let r2 = weber_fechner_response(2.0 * reference, reference).map_err(lab_err)?;
    let r4 = weber_fechner_response(4.0 * reference, reference).map_err(lab_err)?;
    let doubling = r4 - r2;

    // Observable curves.
    let stride = (path.angles.len() / 160).max(1);
    let angle_series: Vec<(f64, f64)> = path
        .times
        .iter()
        .zip(&path.angles)
        .step_by(stride)
        .map(|(t, &a)| (t.value(), a))
        .collect();
    let mut period_curve = Vec::new();
    for i in 0..=20 {
        let a = 0.05 + 0.075 * i as f64;
        let exact = pendulum_period_exact(length, gravity, a)
            .map_err(lab_err)?
            .value();
        period_curve.push((a, exact - t_small.value()));
    }
    let mut perception_curve = Vec::new();
    for i in 0..=20 {
        let intensity = reference * (0.2 + 0.4 * i as f64);
        let response = weber_fechner_response(intensity, reference).map_err(lab_err)?;
        perception_curve.push((intensity, response));
    }

    Ok(LabOutput {
        series: vec![
            Series::new("pendulum_angle", "time (s)", "angle (rad)", angle_series),
            Series::new(
                "period_excess",
                "amplitude (rad)",
                "T_exact - T_small (s)",
                period_curve,
            ),
            Series::new("render_ramp", "linear value", "quantized value", ramp_points),
            Series::new(
                "perception_response",
                "intensity (1)",
                "ln(I / I_ref)",
                perception_curve,
            ),
        ],
        checks: vec![
            Check::relative(
                "pendulum period from ODE integration (s)",
                &["PH-31-001"],
                (
                    Evidence::Analytic,
                    "exact period 2 pi sqrt(l/g) / AGM(1, cos(a/2)) from theta'' = -(g/l) sin theta",
                ),
                period_ode,
                period_exact,
                5e-4,
            ),
            Check::relative(
                "T_exact(a=1e-3) / (2 pi sqrt(l/g))",
                &["PH-31-002"],
                (
                    Evidence::Analytic,
                    "small-angle law limit T -> 2 pi sqrt(l/g) as a -> 0",
                ),
                limit_ratio,
                1.0,
                1e-6,
            ),
            Check::relative(
                "(T_exact/T_small - 1) / a^2 at a = 0.05",
                &["PH-31-003"],
                (
                    Evidence::Analytic,
                    "T/T0 = 1 + a^2/16 + 11 a^4/3072 + ... (pendulum series)",
                ),
                correction_coefficient,
                1.0 / 16.0,
                1e-3,
            ),
            Check::absolute(
                "period convergence order with step h ~ T0 f",
                &["PH-31-004"],
                (
                    Evidence::Convergence,
                    "velocity Verlet frequency error is O(h^2) for fixed amplitude",
                ),
                order.order,
                2.0,
                0.15,
            ),
            Check::relative(
                "quantization RMS error / (Delta / sqrt(12))",
                &["PH-31-005"],
                (
                    Evidence::Analytic,
                    "round-to-nearest quantization of a uniform ramp: RMS = Delta/sqrt(12)",
                ),
                rms_error / expected_rms,
                1.0,
                0.01,
            ),
            Check::relative(
                "Weber-Fechner increment R(4 I_ref) - R(2 I_ref)",
                &["PH-31-006"],
                (
                    Evidence::Analytic,
                    "R = ln(I/I_ref): equal ratios give equal increments, R(4)-R(2) = ln 2",
                ),
                doubling,
                LN_2,
                1e-12,
            ),
        ],
        warnings: vec![
            "complete reproduction (PH-31-008) is not claimed: the render and perception layers are model stages, not the phenomenon".into(),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-31-007, PH-31-013, PH-31-014
fn radiation_approximations(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temperature =
        Temperature::new(p.si_value("validate.model_distinctions.planck_temperature")?);
    let wavelength = Length::new(p.si_value("validate.model_distinctions.spectral_wavelength")?);
    let exponent = p.si_value("validate.model_distinctions.stefan_fit_exponent")?;
    let constants = RadiationConstants::new(
        p.si_value("const.h")?,
        p.si_value("const.c")?,
        p.si_value("const.k_B")?,
    )
    .map_err(lab_err)?;

    let planck = planck_spectral_radiance(wavelength, temperature, &constants).map_err(lab_err)?;
    let wien = wien_spectral_radiance(wavelength, temperature, &constants).map_err(lab_err)?;
    let rj =
        rayleigh_jeans_spectral_radiance(wavelength, temperature, &constants).map_err(lab_err)?;
    let wien_relative_error = (planck - wien) / planck;
    let rj_relative_error = (rj - planck) / planck;
    let x = constants.plank_h * constants.speed_of_light
        / (wavelength.value() * constants.boltzmann * temperature.value());
    let wien_expected = (-x).exp();
    let rj_expected = x.exp_m1() / x - 1.0;

    let t_val = temperature.value();
    let sigma_analytic = 2.0 * core::f64::consts::PI.powi(5) * constants.boltzmann.powi(4)
        / (15.0 * constants.plank_h.powi(3) * constants.speed_of_light.powi(2));
    let exitance_analytic = sigma_analytic * t_val.powi(4);
    let exitance_numeric = planck_exitance_numeric(temperature, &constants).map_err(lab_err)?;

    // Phenomenological power-law fit to the first-principles flux.
    let mut temps = Vec::new();
    let mut flux = Vec::new();
    for i in 0..=8 {
        let tt = t_val * 0.5 * 4.0f64.powf(i as f64 / 8.0);
        temps.push(tt);
        flux.push(planck_exitance_numeric(Temperature::new(tt), &constants).map_err(lab_err)?);
    }
    let (fit_exponent, _fit_amp) = fit_power_law(&temps, &flux).map_err(lab_err)?;
    let reference_flux = exitance_analytic;
    let mut max_model_residual = 0.0f64;
    for (&tt, &ff) in temps.iter().zip(&flux) {
        let model = phenomenological_flux(tt, t_val, reference_flux, exponent).map_err(lab_err)?;
        max_model_residual = max_model_residual.max(((model - ff) / ff).abs());
    }

    // Curves.
    let mut spectrum = Vec::new();
    for i in 0..=60 {
        let nm = 200.0 + 60.0 * i as f64;
        let lambda = Length::new(nm * 1e-9);
        let b = planck_spectral_radiance(lambda, temperature, &constants).map_err(lab_err)?;
        spectrum.push((nm, b * 1e-9));
    }
    let mut curves = Vec::new();
    for i in 0..=24 {
        let nm = 250.0 + 60.0 * i as f64;
        let lambda = Length::new(nm * 1e-9);
        let b = planck_spectral_radiance(lambda, temperature, &constants).map_err(lab_err)?;
        let w = wien_spectral_radiance(lambda, temperature, &constants).map_err(lab_err)?;
        curves.push((nm, ((b - w) / b).abs()));
    }
    let mut fit_curve = Vec::new();
    for i in 0..=30 {
        let tt = t_val * (0.5 + 1.5 * i as f64 / 30.0);
        let exact = planck_exitance_numeric(Temperature::new(tt), &constants).map_err(lab_err)?;
        let model = phenomenological_flux(tt, t_val, reference_flux, exponent).map_err(lab_err)?;
        fit_curve.push((tt / t_val, model / exact));
    }
    let probe_curve = vec![
        (wavelength.value() * 1e9, wien_relative_error),
        (wavelength.value() * 1e9, rj_relative_error),
    ];

    Ok(LabOutput {
        series: vec![
            Series::new("planck_spectrum", "wavelength (nm)", "B_lambda (W sr^-1 m^-2 nm^-1)", spectrum),
            Series::new("wien_error_curve", "wavelength (nm)", "|Planck - Wien| / Planck", curves),
            Series::new("probe_errors", "wavelength (nm)", "relative error", probe_curve),
            Series::new("phenomenological_fit", "T / T_ref", "F_model / F_Planck", fit_curve),
        ],
        checks: vec![
            Check::relative(
                "Wien approximation relative error at probe wavelength",
                &["PH-31-007"],
                (
                    Evidence::Analytic,
                    "Planck - Wien over Planck = exp(-x), x = hc/(lambda k T)",
                ),
                wien_relative_error,
                wien_expected,
                1e-9,
            ),
            Check::relative(
                "Rayleigh-Jeans relative error at probe wavelength",
                &["PH-31-007"],
                (
                    Evidence::Analytic,
                    "(RJ - Planck)/Planck = (exp(x) - 1)/x - 1",
                ),
                rj_relative_error,
                rj_expected,
                1e-9,
            ),
            Check::relative(
                "Planck exitance by numerical x-integral / sigma T^4",
                &["PH-31-013"],
                (
                    Evidence::Analytic,
                    "F = 2 pi k^4 T^4/(h^3 c^2) * integral_0^inf x^3/(e^x-1) dx = sigma T^4, sigma = 2 pi^5 k^4/(15 h^3 c^2)",
                ),
                exitance_numeric / exitance_analytic,
                1.0,
                1e-7,
            ),
            Check::relative(
                "fitted temperature exponent of first-principles flux",
                &["PH-31-014"],
                (
                    Evidence::Analytic,
                    "Stefan-Boltzmann law: log F / log T slope is exactly 4",
                ),
                fit_exponent,
                4.0,
                1e-3,
            ),
            Check::absolute(
                "max relative residual of phenomenological law with default exponent",
                &["PH-31-014"],
                (
                    Evidence::Invariant,
                    "F = F_ref (T/T_ref)^4 agrees with Planck flux over the fit range",
                ),
                max_model_residual,
                0.0,
                1e-6,
            ),
        ],
        warnings: vec![
            "phenomenological model fitted on T in [0.5 T_ref, 2 T_ref]; outside this range it is extrapolated".into(),
            "first-principles model uses h and k_B from params/core/constants.toml (SI 2019 exact values)".into(),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-31-011, PH-31-012, PH-31-015, PH-31-017
fn stochastic_mean_field(p: &ParamSet) -> Result<LabOutput, LabError> {
    let beta_j = p.si_value("validate.model_distinctions.ising_beta_j")?;
    let beta_h = p.si_value("validate.model_distinctions.ising_field")?;
    let steps_f = p.si_value("validate.model_distinctions.random_walk_steps")?;
    let seed_f = p.si_value("validate.model_distinctions.random_seed")?;
    let steps = steps_f.round().max(1.0) as usize;
    let seed = seed_f.round().max(0.0) as u64;

    let m_mf = curie_weiss_mean_field(beta_j, beta_h).map_err(lab_err)?;
    let fixed_point_residual = ((beta_j * m_mf + beta_h).tanh() - m_mf).abs();

    let mut ising_exact_curve = Vec::new();
    let mut ising_mf_curve = Vec::new();
    let mut size_ns = Vec::new();
    let mut size_errors = Vec::new();
    for &n in &[4usize, 8, 16, 32, 64, 128, 256] {
        let m_exact = curie_weiss_exact(n, beta_j, beta_h).map_err(lab_err)?;
        ising_exact_curve.push((n as f64, m_exact));
        ising_mf_curve.push((n as f64, m_mf));
        if n >= 64 {
            size_ns.push(n as f64);
            size_errors.push((m_exact - m_mf).abs());
        }
    }
    // Paramagnetic exact check (beta J = 0): m = tanh(beta h) for every N.
    let paramagnetic = curie_weiss_exact(16, 0.0, beta_h).map_err(lab_err)?;
    let hs_small: Vec<f64> = size_ns.iter().map(|&n| 1.0 / n).collect();
    let size_order = estimate_order(&hs_small, &size_errors);

    // Deterministic chaos: logistic map r = 4, Lyapunov exponent average of ln|f'(x)|.
    let traj = logistic_map(0.2, 4.0, 2000).map_err(lab_err)?;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for &x in &traj[100..1999] {
        let d = (4.0 * (1.0 - 2.0 * x)).abs();
        if d > 0.0 {
            sum += d.ln();
            count += 1;
        }
    }
    let lyapunov = sum / count as f64;

    // Stochastic random walk: seeded, counter-based.
    let walk_a = Rng::new(seed, 0);
    let walk_b = Rng::new(seed.wrapping_add(1), 0);
    let path_a =
        crate::model_distinctions::random_walk_path(walk_a, steps, 1.0).map_err(lab_err)?;
    let path_b =
        crate::model_distinctions::random_walk_path(walk_b, steps, 1.0).map_err(lab_err)?;
    let series_a: Vec<(f64, f64)> = path_a
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as f64, x))
        .collect();
    let series_b: Vec<(f64, f64)> = path_b
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as f64, x))
        .collect();

    // Variance of the final displacement over independent seeds equals `steps`.
    let mut sum = 0.0f64;
    let mut sum_sq = 0.0f64;
    const M: usize = 2048;
    for i in 0..M {
        let rng = Rng::new(seed.wrapping_add(7919 * (i as u64 + 1)), 0);
        let last = crate::model_distinctions::random_walk_final(rng, steps).map_err(lab_err)?;
        sum += last;
        sum_sq += last * last;
    }
    let mean = sum / M as f64;
    let variance = sum_sq / M as f64 - mean * mean;
    let expected_variance = steps as f64;

    // Reproducibility: same seed twice, and the same sample read directly in reverse order.
    let again =
        crate::model_distinctions::random_walk_final(Rng::new(seed, 0), steps).map_err(lab_err)?;
    let first =
        crate::model_distinctions::random_walk_final(Rng::new(seed, 0), steps).map_err(lab_err)?;
    let difference = (again - first).abs();
    // Direct sample revisited after other indices: same value, since RNG is counter-based.
    let rng = Rng::new(seed, 0);
    let direct_forward = rng.uniform_f64(0, 17, 2);
    let _ = rng.uniform_f64(0, 0, 0);
    let _ = rng.uniform_f64(0, 1, 1);
    let direct_reordered = Rng::new(seed, 0).uniform_f64(0, 17, 2);
    let order_difference = (direct_forward - direct_reordered).abs();

    Ok(LabOutput {
        series: vec![
            Series::new("ising_exact", "N (spins)", "<m_exact>", ising_exact_curve),
            Series::new(
                "ising_mean_field",
                "N (spins)",
                "m_mean_field",
                ising_mf_curve,
            ),
            Series::new("random_walk_a", "step", "displacement", series_a),
            Series::new("random_walk_b", "step", "displacement", series_b),
        ],
        checks: vec![
            Check::absolute(
                "Curie-Weiss exact magnetisation error vs mean field converges as 1/N",
                &["PH-31-015"],
                (
                    Evidence::Convergence,
                    "exact finite-N sum vs mean-field m = tanh(Beta J m + Beta h): error ~ O(1/N)",
                ),
                size_order.order,
                1.0,
                0.15,
            ),
            Check::relative(
                "Curie-Weiss exact magnetisation at Beta J = 0, N = 16",
                &["PH-31-015"],
                (
                    Evidence::Analytic,
                    "independent spins in field: <m> = tanh(Beta h) independent of N",
                ),
                paramagnetic,
                beta_h.tanh(),
                1e-12,
            ),
            Check::absolute(
                "mean-field fixed point residual |tanh(Beta J m + Beta h) - m|",
                &["PH-31-015"],
                (Evidence::Invariant, "mean-field self-consistency equation"),
                fixed_point_residual,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "logistic map r=4 Lyapunov exponent",
                &["PH-31-011"],
                (
                    Evidence::Analytic,
                    "r = 4 logistic map is conjugate to the tent map with exponent ln 2",
                ),
                lyapunov,
                LN_2,
                0.05,
            ),
            Check::relative(
                "stochastic random walk variance of final displacement after N steps",
                &["PH-31-012"],
                (
                    Evidence::Analytic,
                    "sum of N independent +-1 steps has variance N (counter-based RNG stream)",
                ),
                variance,
                expected_variance,
                0.08,
            ),
            Check::absolute(
                "same-seed rerun displacement difference",
                &["PH-31-017"],
                (
                    Evidence::Invariant,
                    "counter-based RNG: same seed and stream give bitwise identical samples",
                ),
                difference,
                0.0,
                0.0,
            ),
            Check::absolute(
                "sample evaluated after other indices difference",
                &["PH-31-017"],
                (
                    Evidence::Invariant,
                    "sample value depends only on (seed, stream, pixel, sample, dimension), not order",
                ),
                order_difference,
                0.0,
                0.0,
            ),
        ],
        warnings: vec![
            "mean-field approximation drops spin fluctuations; the finite-N error scales with N"
                .into(),
            "chaotic systems are deterministic yet unpredictable from rounded initial conditions"
                .into(),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-31-008, PH-31-009, PH-31-010
fn perceptual_physical_agreement(p: &ParamSet) -> Result<LabOutput, LabError> {
    let length = Length::new(p.si_value("validate.model_distinctions.pendulum_length")?);
    let gravity = Acceleration::new(p.si_value("validate.model_distinctions.pendulum_gravity")?);
    let amplitude = p.si_value("validate.model_distinctions.pendulum_amplitude")?;
    let step_fraction = p.si_value("validate.model_distinctions.step_fraction")?;
    let reference = p.si_value("validate.model_distinctions.perception_reference")?;

    // Declaration: Complete reproduction requires a non-empty object scope.
    let declaration = Declaration::new(
        FidelityGoal::Complete,
        vec![
            "planar pendulum",
            "rigid rod",
            "uniform gravity",
            "no air drag",
        ],
    )
    .map_err(lab_err)?;
    let empty_scope_rejected = Declaration::new(FidelityGoal::Complete, Vec::new()).is_err();
    let _ = (empty_scope_rejected, declaration.scope_len());

    let t_small = pendulum_period_small_angle(length, gravity).map_err(lab_err)?;
    let dt = Time::new(t_small.value() * step_fraction);
    let steps = ((1.25 / step_fraction).ceil() as usize).max(8);
    let path = integrate_pendulum(length, gravity, amplitude, dt, steps).map_err(lab_err)?;
    let period_ode = period_from_zero_crossing(&path)
        .ok_or_else(|| LabError("no zero crossing in the pendulum path".into()))?;
    let period_exact = pendulum_period_exact(length, gravity, amplitude)
        .map_err(lab_err)?
        .value();
    let nonlinear_error = ((period_ode - period_exact) / period_exact).abs();

    let omega = (gravity.value() / length.value()).sqrt();
    let linear = integrate_linear_verlet(length, gravity, amplitude, dt, 400).map_err(lab_err)?;
    let e0 = 0.5 * omega * omega * amplitude * amplitude;
    let sample_step = 200usize.min(linear.angles.len() - 1);
    let x_n = linear.angles[sample_step];
    let v_n = linear.omegas[sample_step];
    let energy_n = 0.5 * v_n * v_n + 0.5 * omega * omega * x_n * x_n;
    let energy_ratio_n = energy_n / e0;
    let expected_energy_ratio = {
        let theta = omega * dt.value();
        let big_theta = (1.0 - 0.5 * theta * theta).acos();
        let amplitude_term = 1.0 - (big_theta.sin() / theta).powi(2);
        let phase = (sample_step as f64 * big_theta).sin();
        1.0 - amplitude_term * phase * phase
    };

    // Perceptual agreement: a 10% intensity change is ln(1.1)/ln(1.02) JND units.
    let jnd = 1.02f64.ln();
    let physical_increment = weber_fechner_response(1.1 * reference, reference).map_err(lab_err)?;
    let perceptual_increment_jnd = physical_increment / jnd;

    let linear_series: Vec<(f64, f64)> = linear
        .times
        .iter()
        .zip(&linear.angles)
        .step_by(4)
        .map(|(t, &x)| (t.value(), x))
        .collect();
    let nonlinear_series: Vec<(f64, f64)> = path
        .times
        .iter()
        .zip(&path.angles)
        .step_by((path.angles.len() / 160).max(1))
        .map(|(t, &a)| (t.value(), a))
        .collect();
    let mut perception_curve = Vec::new();
    for i in 0..=20 {
        let intensity = reference * (0.5 + 0.1 * i as f64);
        let response = weber_fechner_response(intensity, reference).map_err(lab_err)? / jnd;
        perception_curve.push((intensity, response));
    }
    let _ = linear_verlet_exact_displacement;

    Ok(LabOutput {
        series: vec![
            Series::new("linear_verlet_angle", "time (s)", "angle (rad)", linear_series),
            Series::new("nonlinear_angle", "time (s)", "angle (rad)", nonlinear_series),
            Series::new("perception_jnd", "intensity (1)", "ln(I/I_ref) / ln(1.02) (JND)", perception_curve),
        ],
        checks: vec![
            Check::absolute(
                "full nonlinear period relative error vs exact elliptic period",
                &["PH-31-008"],
                (
                    Evidence::Analytic,
                    "complete model includes sin(theta); residual is only O(dt^2) numerical error",
                ),
                nonlinear_error,
                0.0,
                5e-4,
            ),
            Check::relative(
                "perceptual increment for 10% intensity change in JND units",
                &["PH-31-009"],
                (
                    Evidence::Analytic,
                    "Weber-Fechner: ln(1.1) / ln(1.02) just-noticeable differences",
                ),
                perceptual_increment_jnd,
                1.1f64.ln() / jnd,
                1e-9,
            ),
            Check::relative(
                "linear Verlet energy ratio E_200 / E_0",
                &["PH-31-010"],
                (
                    Evidence::Analytic,
                    "E_n/E0 = 1 - [1 - (sin Theta/Theta)^2] sin^2(n Theta), Theta = arccos(1 - (omega h)^2/2)",
                ),
                energy_ratio_n,
                expected_energy_ratio,
                1e-12,
            ),
        ],
        warnings: vec![
            "complete reproduction is an ideal concept; the declaration only names the scoped degrees of freedom".into(),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-31-016, PH-31-018
fn scope_interpolation(p: &ParamSet) -> Result<LabOutput, LabError> {
    let limit = p.si_value("validate.model_distinctions.small_angle_limit")?;
    let span = p.si_value("validate.model_distinctions.extrapolation_span")?;
    let grid_f = p.si_value("validate.model_distinctions.interp_grid_points")?;
    let grid = grid_f.round().max(2.0) as usize;
    let length = Length::new(1.0);
    let gravity = Acceleration::new(9.80665);
    let t_small = pendulum_period_small_angle(length, gravity)
        .map_err(lab_err)?
        .value();

    let exact_fn = |a: f64| pendulum_period_exact(length, gravity, a).map(|t| t.value());
    let exact = |a: f64| exact_fn(a).map_err(lab_err);

    // Scope: small-angle law is valid for amplitude <= limit.
    let scope = Scope::new("amplitude (rad)", 0.0, limit).map_err(lab_err)?;
    let interior = scope.classify(limit).map_err(lab_err)?;
    let outside = scope.classify(limit * (1.0 + span)).map_err(lab_err)?;
    let _ = (interior, outside);

    // Linear interpolation error at midpoints converges as O(h^2).
    let mut hs = Vec::new();
    let mut errs = Vec::new();
    for intervals in [8usize, 16, 32] {
        let e =
            max_midpoint_interpolation_error(exact_fn, 0.0, limit, intervals).map_err(lab_err)?;
        hs.push(1.0 / intervals as f64);
        errs.push(e.max(1e-300));
    }
    let interpolation_order = estimate_order(&hs, &errs);

    // Boundary error of the linear model: (T_exact/T_small - 1)/a^2 = 1/16 + O(a^2).
    let boundary_ratio = (exact(limit)? / t_small - 1.0) / (limit * limit);

    // Observable: relative interpolation error across the scope including extrapolation.
    let xs: Vec<f64> = (0..=grid).map(|i| limit * i as f64 / grid as f64).collect();
    let mut ys = Vec::with_capacity(xs.len());
    for &x in &xs {
        ys.push(exact(x)?);
    }
    let mut interp_curve = Vec::new();
    let mut extrapolated_count = 0usize;
    let max_a = limit * (1.0 + span);
    for i in 0..=60 {
        let a = max_a * i as f64 / 60.0;
        let (value, class) = linear_interpolate(&xs, &ys, a).map_err(lab_err)?;
        if class == Classification::Extrapolated {
            extrapolated_count += 1;
        }
        let exact_v = exact(a)?;
        interp_curve.push((a, ((value - exact_v) / exact_v).abs()));
    }

    let mut warnings = vec![format!(
        "validity scope: small-angle linear model applies for amplitude <= {:.3} rad; values beyond are extrapolated",
        limit
    )];
    if extrapolated_count > 0 {
        warnings.push(format!(
            "{} of 61 sampled amplitudes lie outside the validity scope and are extrapolated",
            extrapolated_count
        ));
    }

    // Show near-boundary relative error of the linear model for context.
    let linear_boundary_error = (exact(limit)? / t_small - 1.0).abs();

    Ok(LabOutput {
        series: vec![Series::new(
            "interpolation_error",
            "amplitude (rad)",
            "relative interpolation error",
            interp_curve,
        )],
        checks: vec![
            Check::absolute(
                "linear interpolation convergence order on a uniform grid",
                &["PH-31-016"],
                (
                    Evidence::Convergence,
                    "linear interpolation error at smooth midpoints scales as h^2",
                ),
                interpolation_order.order,
                2.0,
                0.15,
            ),
            Check::relative(
                "boundary nonlinear correction coefficient (T_exact/T_small - 1)/a^2",
                &["PH-31-018"],
                (
                    Evidence::Analytic,
                    "pendulum expansion 1 + a^2/16 + O(a^4); coefficient approaches 1/16 at the scope edge",
                ),
                boundary_ratio,
                1.0 / 16.0,
                0.012,
            ),
        ],
        warnings: {
            warnings.push(format!(
                "linear model relative error at the scope edge is {:.4}%",
                100.0 * linear_boundary_error
            ));
            warnings
        },
        ..LabOutput::default()
    })
}

/// Type-level reminders that the layer and origin records exist in the model module.
#[allow(dead_code)]
const _: () = {
    let _ = ModelLayer::ALL;
    let _ = Temperature::new(300.0);
    let _ = stefan_boltzmann_constant;
    let _ = stefan_boltzmann_exitance;
    let _ = linear_verlet_energy_relative_amplitude;
};
