//! Phenomenon labs of T-0330: foundations_a.
//!
//! Terms: PH-01-004, PH-01-005, PH-01-008, PH-01-009, PH-01-010, PH-01-016,
//! PH-01-017, PH-01-018, PH-01-022, PH-01-023, PH-01-024, PH-01-025, PH-01-026,
//! PH-01-027, PH-01-028, PH-01-029

use core::f64::consts::{PI, TAU};

use echo_core::units::{Acceleration, Density, Length, Pressure, Temperature, Time, Velocity};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::foundations_a::{constitutive, diffusion, gas, heat, particles, scale, wave};

const P_WAVE_SPEED: &str = "validate.foundations_a.wave_speed";
const P_DIFFUSIVITY: &str = "validate.foundations_a.thermal_diffusivity";
const P_GAUSSIAN_WIDTH: &str = "validate.foundations_a.gaussian_width";
const P_GRAVITY: &str = "validate.foundations_a.gravity";
const P_LAUNCH_SPEED: &str = "validate.foundations_a.launch_speed";
const P_GAS_TEMPERATURE: &str = "validate.foundations_a.gas_temperature";
const P_GAS_PRESSURE: &str = "validate.foundations_a.gas_pressure";
const P_GAS_MOLAR_MASS: &str = "validate.foundations_a.gas_molar_mass";
const P_HEAT_AMPLITUDE: &str = "validate.foundations_a.heat_amplitude";
const P_STEEL_E: &str = "validate.foundations_a.steel_youngs_modulus";
const P_STEEL_RHO: &str = "validate.foundations_a.steel_density";
const P_LENGTH: &str = "validate.foundations_a.representative_length";

/// Boltzmann constant k_B in J K^-1 (exact, SI 2019; BIPM SI Brochure 9th ed.).
const K_B: f64 = 1.380_649e-23;

const CAUSAL_TERMS: &[&str] = &["PH-01-004", "PH-01-005"];
const CAUSAL_PARAMS: &[&str] = &[P_WAVE_SPEED];
const WAVE_TERMS: &[&str] = &["PH-01-010"];
const WAVE_PARAMS: &[&str] = &[P_WAVE_SPEED];
const FIELD_TERMS: &[&str] = &["PH-01-008"];
const FIELD_PARAMS: &[&str] = &[P_DIFFUSIVITY, P_GAUSSIAN_WIDTH];
const PARTICLE_TERMS: &[&str] = &["PH-01-009"];
const PARTICLE_PARAMS: &[&str] = &[P_GRAVITY, P_LAUNCH_SPEED];
const GAS_TERMS: &[&str] = &["PH-01-016", "PH-01-017", "PH-01-018"];
const GAS_PARAMS: &[&str] = &[P_GAS_TEMPERATURE, P_GAS_PRESSURE, P_GAS_MOLAR_MASS];
const SYMMETRY_TERMS: &[&str] = &["PH-01-022", "PH-01-023"];
const SYMMETRY_PARAMS: &[&str] = &[P_DIFFUSIVITY];
const HEAT_TERMS: &[&str] = &["PH-01-024", "PH-01-025", "PH-01-026", "PH-01-027"];
const HEAT_PARAMS: &[&str] = &[P_DIFFUSIVITY, P_HEAT_AMPLITUDE];
const CONSTITUTIVE_TERMS: &[&str] = &["PH-01-028"];
const CONSTITUTIVE_PARAMS: &[&str] = &[P_STEEL_E, P_STEEL_RHO];
const SCALE_TERMS: &[&str] = &["PH-01-029"];
const SCALE_PARAMS: &[&str] = &[P_GAS_TEMPERATURE, P_GAS_PRESSURE, P_LENGTH];

/// All labs of T-0330.
///
/// Terms: PH-01-004, PH-01-005, PH-01-008, PH-01-009, PH-01-010, PH-01-016,
/// PH-01-017, PH-01-018, PH-01-022, PH-01-023, PH-01-024, PH-01-025, PH-01-026,
/// PH-01-027, PH-01-028, PH-01-029
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "validate.causal_wave",
            title: "有限の伝播速度と因果律",
            terms: CAUSAL_TERMS,
            params: CAUSAL_PARAMS,
            run: causal_wave,
        },
        Lab {
            id: "validate.standing_wave",
            title: "固定端の一次元波動方程式の固有振動",
            terms: WAVE_TERMS,
            params: WAVE_PARAMS,
            run: standing_wave,
        },
        Lab {
            id: "validate.field_diffusion",
            title: "一次元拡散場のガウス解",
            terms: FIELD_TERMS,
            params: FIELD_PARAMS,
            run: field_diffusion,
        },
        Lab {
            id: "validate.ballistic_particle",
            title: "二つの独立な粒子の放物運動",
            terms: PARTICLE_TERMS,
            params: PARTICLE_PARAMS,
            run: ballistic_particle,
        },
        Lab {
            id: "validate.ideal_gas",
            title: "理想気体の温度・圧力・密度",
            terms: GAS_TERMS,
            params: GAS_PARAMS,
            run: ideal_gas_lab,
        },
        Lab {
            id: "validate.symmetry_diffusion",
            title: "等方拡散の対称性と質量保存",
            terms: SYMMETRY_TERMS,
            params: SYMMETRY_PARAMS,
            run: symmetry_diffusion,
        },
        Lab {
            id: "validate.heat_slab",
            title: "一次元熱伝導の平衡・非平衡・初期条件・境界条件",
            terms: HEAT_TERMS,
            params: HEAT_PARAMS,
            run: heat_slab_lab,
        },
        Lab {
            id: "validate.constitutive_elastic",
            title: "弾性構成則が決める一次元弾性波の速度",
            terms: CONSTITUTIVE_TERMS,
            params: CONSTITUTIVE_PARAMS,
            run: constitutive_elastic,
        },
        Lab {
            id: "validate.knudsen_scale",
            title: "平均自由行程とクヌーセン数によるスケール判定",
            terms: SCALE_TERMS,
            params: SCALE_PARAMS,
            run: knudsen_scale,
        },
    ]
}

/// Terms: PH-01-004, PH-01-005
fn causal_wave(p: &ParamSet) -> Result<LabOutput, LabError> {
    let c = p.si_value(P_WAVE_SPEED)?;
    let run = wave::propagate_pulse(
        Velocity::new(c),
        Length::new(10.0),
        401,
        Length::new(0.5),
        Time::new(0.004),
    )
    .map_err(lab_err)?;
    let dx = run.dx.value();
    let dt = run.dt.value();
    let first = run
        .snapshots
        .first()
        .ok_or_else(|| LabError("no initial snapshot".into()))?;
    let last = run
        .snapshots
        .last()
        .ok_or_else(|| LabError("no final snapshot".into()))?;
    let threshold = 1e-12;
    let rightmost = |u: &[f64]| -> Option<usize> { u.iter().rposition(|v| v.abs() > threshold) };
    let r0 = rightmost(first).ok_or_else(|| LabError("pulse is empty".into()))?;
    let rf = rightmost(last).ok_or_else(|| LabError("pulse vanished".into()))?;
    let actual_time = run.steps as f64 * dt;
    let front_speed = (rf as f64 - r0 as f64) * dx / actual_time;

    let x0 = 5.0;
    let radius = 0.5;
    let mut outside = 0.0_f64;
    for (i, v) in last.iter().enumerate() {
        let x = i as f64 * dx;
        if (x - x0).abs() > radius + c * actual_time + 1e-12 {
            outside = outside.max(v.abs());
        }
    }

    // Probe to the left of the initial support; its light-cone arrival time is
    // (x0 - radius - probe) / c.
    let probe_x = 3.5;
    let probe_idx = (probe_x / dx).round() as usize;
    let t_cone = (x0 - radius - probe_x) / c;
    let mut before_arrival = 0.0_f64;
    for (n, snapshot) in run.snapshots.iter().enumerate() {
        let t = n as f64 * dt;
        if t <= t_cone + 1e-15 {
            before_arrival = before_arrival.max(snapshot[probe_idx].abs());
        }
    }
    let probe_series: Vec<(f64, f64)> = run
        .snapshots
        .iter()
        .enumerate()
        .map(|(n, snapshot)| (n as f64 * dt, snapshot[probe_idx]))
        .collect();
    let final_series: Vec<(f64, f64)> = last
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as f64 * dx, v))
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new("final_profile", "x (m)", "displacement (m)", final_series),
            Series::new(
                "probe_history",
                "time (s)",
                "displacement at x = 3.5 m (m)",
                probe_series,
            ),
        ],
        checks: vec![
            Check::absolute(
                "probe amplitude before light-cone arrival (m)",
                &["PH-01-004"],
                (
                    Evidence::Analytic,
                    "d'Alembert: support stays inside |x - x0| <= r0 + c t",
                ),
                before_arrival,
                0.0,
                1e-12,
            ),
            Check::relative(
                "leading-edge speed (m s^-1)",
                &["PH-01-005"],
                (
                    Evidence::Analytic,
                    "compact pulse front advances by c dt per step when c dt = dx",
                ),
                front_speed,
                c,
                1e-9,
            ),
            Check::absolute(
                "max amplitude outside the light cone (m)",
                &["PH-01-005"],
                (
                    Evidence::Invariant,
                    "finite propagation speed: the field is zero outside r0 + c t",
                ),
                outside,
                0.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-01-010
fn standing_wave(p: &ParamSet) -> Result<LabOutput, LabError> {
    let c = p.si_value(P_WAVE_SPEED)?;
    let mode = 2;
    let length = 2.0;
    let run = wave::standing_wave(
        Velocity::new(c),
        Length::new(length),
        mode,
        401,
        Time::new(0.01),
    )
    .map_err(lab_err)?;
    let dx = run.dx.value();
    let dt = run.dt.value();
    let t = run.steps as f64 * dt;
    let last = run
        .snapshots
        .last()
        .ok_or_else(|| LabError("no final snapshot".into()))?
        .1
        .clone();
    let k = PI * mode as f64 / length;
    let mut max_error = 0.0_f64;
    for (i, &u) in last.iter().enumerate() {
        let x = i as f64 * dx;
        let exact = (k * x).sin() * (c * k * t).cos();
        max_error = max_error.max((u - exact).abs());
    }
    let profile: Vec<(f64, f64)> = last
        .iter()
        .enumerate()
        .map(|(i, &u)| (i as f64 * dx, u))
        .collect();
    Ok(LabOutput {
        series: vec![Series::new(
            "final_profile",
            "x (m)",
            "displacement (m)",
            profile,
        )],
        checks: vec![Check::absolute(
            "max |u - sin(k x) cos(c k t)| (m)",
            &["PH-01-010"],
            (
                Evidence::Analytic,
                "standing wave solution of u_tt = c^2 u_xx with zero end displacement",
            ),
            max_error,
            0.0,
            1e-9,
        )],
        ..LabOutput::default()
    })
}

/// Terms: PH-01-008
fn field_diffusion(p: &ParamSet) -> Result<LabOutput, LabError> {
    let d = p.si_value(P_DIFFUSIVITY)?;
    let sigma0 = p.si_value(P_GAUSSIAN_WIDTH)?;
    let length = 1.0;
    let run = diffusion::diffuse_gaussian(
        d,
        Length::new(length),
        401,
        Time::new(100.0),
        Length::new(sigma0),
    )
    .map_err(lab_err)?;
    let dx = run.dx.value();
    let t = run.final_time.value();
    let sigma_t = (sigma0 * sigma0 + 2.0 * d * t).sqrt();
    let analytic_peak = sigma0 / sigma_t;
    let numeric_peak = run.final_profile[run.final_profile.len() / 2];
    let profile: Vec<(f64, f64)> = run
        .final_profile
        .iter()
        .enumerate()
        .map(|(i, &u)| (i as f64 * dx, u))
        .collect();
    Ok(LabOutput {
        series: vec![Series::new(
            "final_profile",
            "x (m)",
            "scalar field u (dimensionless)",
            profile,
        )],
        checks: vec![Check::relative(
            "peak amplitude of the diffused Gaussian",
            &["PH-01-008"],
            (
                Evidence::Analytic,
                "u(0,t) = sigma0 / sigma(t), where sigma(t)^2 = sigma0^2 + 2 D t",
            ),
            numeric_peak,
            analytic_peak,
            0.005,
        )],
        ..LabOutput::default()
    })
}

/// Terms: PH-01-009
fn ballistic_particle(p: &ParamSet) -> Result<LabOutput, LabError> {
    let g = p.si_value(P_GRAVITY)?;
    let v = p.si_value(P_LAUNCH_SPEED)?;
    let run = particles::ballistic_two_particles(
        Acceleration::new(g),
        Velocity::new(v),
        Time::new(1.0),
        400,
    )
    .map_err(lab_err)?;
    let mut max_error = 0.0_f64;
    for (idx, trajectory) in run.positions.iter().enumerate() {
        let (vx, vy) = run.initial_velocities[idx];
        for (i, &(x, y)) in trajectory.iter().enumerate() {
            let t = run.times[i].value();
            let x_exact = vx.value() * t;
            let y_exact = vy.value() * t - 0.5 * g * t * t;
            max_error = max_error
                .max((x.value() - x_exact).abs())
                .max((y.value() - y_exact).abs());
        }
    }
    let total_mass: f64 = run.masses.iter().map(|m| m.value()).sum();
    let height0: Vec<(f64, f64)> = run
        .times
        .iter()
        .enumerate()
        .map(|(i, t)| (t.value(), run.positions[0][i].1.value()))
        .collect();
    let horizontal1: Vec<(f64, f64)> = run
        .times
        .iter()
        .enumerate()
        .map(|(i, t)| (t.value(), run.positions[1][i].0.value()))
        .collect();
    Ok(LabOutput {
        series: vec![
            Series::new("particle_0_height", "time (s)", "y (m)", height0),
            Series::new("particle_1_x", "time (s)", "x (m)", horizontal1),
        ],
        checks: vec![
            Check::absolute(
                "max trajectory error vs parabola (m)",
                &["PH-01-009"],
                (
                    Evidence::Analytic,
                    "constant acceleration: x = vx t, y = vy t - g t^2 / 2",
                ),
                max_error,
                0.0,
                1e-10,
            ),
            Check::absolute(
                "total particle mass (kg)",
                &["PH-01-009"],
                (
                    Evidence::Invariant,
                    "particles are independent: the sum of masses does not change",
                ),
                total_mass,
                1.0 + 2.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-01-016, PH-01-017, PH-01-018
fn ideal_gas_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let t = p.si_value(P_GAS_TEMPERATURE)?;
    let pressure = p.si_value(P_GAS_PRESSURE)?;
    let molar = p.si_value(P_GAS_MOLAR_MASS)?;
    let n = 512usize;
    let snapshots = 16usize;
    let run = gas::ideal_gas(
        Temperature::new(t),
        Pressure::new(pressure),
        molar,
        n,
        snapshots,
        0x5eed_0330,
    )
    .map_err(lab_err)?;
    let expected_ke = 1.5 * K_B * t;
    let expected_pressure = n as f64 * K_B * t / run.volume.value();
    let histogram = run.speed_histogram.clone();
    let running = run.pressure_running_mean.clone();
    Ok(LabOutput {
        series: vec![
            Series::new("speed_histogram", "speed (m s^-1)", "count", histogram),
            Series::new(
                "pressure_running_mean",
                "snapshot index",
                "mean kinetic pressure (Pa)",
                running,
            ),
        ],
        checks: vec![
            Check::relative(
                "mean translational kinetic energy per particle (J)",
                &["PH-01-016"],
                (
                    Evidence::Analytic,
                    "equipartition: <E_kin> = (3/2) k_B T for a 3-D Maxwell-Boltzmann gas",
                ),
                run.mean_kinetic_energy.value(),
                expected_ke,
                0.05,
            ),
            Check::relative(
                "kinetic pressure (Pa)",
                &["PH-01-017"],
                (
                    Evidence::Analytic,
                    "kinetic theory: p = (1/(3 V)) sum m v^2 = N k_B T / V",
                ),
                run.measured_pressure.value(),
                expected_pressure,
                0.05,
            ),
            Check::relative(
                "mass density (kg m^-3)",
                &["PH-01-018"],
                (
                    Evidence::Measured,
                    "ISO 2533:1975 standard-atmosphere sea-level density 1.225 kg m^-3 (card value, 未照合)",
                ),
                run.measured_density.value(),
                1.225,
                0.001,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-01-022, PH-01-023
fn symmetry_diffusion(p: &ParamSet) -> Result<LabOutput, LabError> {
    let d = p.si_value(P_DIFFUSIVITY)?;
    let run = diffusion::diffuse_symmetric_2d(d, Length::new(1.0), 41, Time::new(200.0))
        .map_err(lab_err)?;
    let w = run.width;
    let field = &run.final_field;
    let mut asymmetry = 0.0_f64;
    for j in 0..w {
        for i in 0..w {
            asymmetry = asymmetry.max((field[j * w + i] - field[i * w + j]).abs());
        }
    }
    let initial_sum: f64 = run.initial.iter().sum();
    let final_sum: f64 = field.iter().sum();
    let mass_change = (final_sum - initial_sum).abs() / initial_sum.abs();
    let max_value = field.iter().copied().fold(0.0_f64, f64::max);
    if max_value <= 0.0 || !max_value.is_finite() {
        return Err(LabError("field vanished".into()));
    }
    let caption = format!("scalar field u (dimensionless), 0 to {max_value:.3}");
    let image = LabImage::false_color("field", caption, w, w, field, (0.0, max_value))?;
    Ok(LabOutput {
        images: vec![image],
        checks: vec![
            Check::absolute(
                "max |u(x,y) - u(y,x)|",
                &["PH-01-022"],
                (
                    Evidence::Invariant,
                    "isotropic stencil and x<->y symmetric initial data preserve the symmetry",
                ),
                asymmetry,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "relative change of total field sum",
                &["PH-01-023"],
                (
                    Evidence::Invariant,
                    "periodic flux-form stencil conserves the sum sum u over the grid",
                ),
                mass_change,
                0.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-01-024, PH-01-025, PH-01-026, PH-01-027
fn heat_slab_lab(p: &ParamSet) -> Result<LabOutput, LabError> {
    let d = p.si_value(P_DIFFUSIVITY)?;
    let amplitude = p.si_value(P_HEAT_AMPLITUDE)?;
    let length = 1.0;
    let grid_points = 81usize;
    let duration = 30000.0;
    let base = 288.15_f64;
    let k = PI / length;
    let dx = length / (grid_points - 1) as f64;
    let fixed = heat::heat_slab(
        d,
        Length::new(length),
        grid_points,
        Time::new(duration),
        Temperature::new(base),
        amplitude,
        heat::Boundary::FixedBoth(Temperature::new(base)),
    )
    .map_err(lab_err)?;
    let mid = &fixed.profiles[2];
    let final_profile = &fixed.profiles[4];
    let t_mid = mid.time.value();
    let decay_mid = (-k * k * d * t_mid).exp();

    let equilibrium_residual = final_profile
        .temperature
        .iter()
        .map(|t| (t.value() - base).abs())
        .fold(0.0_f64, f64::max)
        / amplitude.abs();

    let center = grid_points / 2;
    let numeric_center = mid.temperature[center].value() - base;
    let analytic_center = amplitude * decay_mid;

    let node_quarter = (grid_points - 1) / 4;
    let numeric_flux = -d
        * (mid.temperature[node_quarter + 1].value() - mid.temperature[node_quarter - 1].value())
        / (2.0 * dx);
    let analytic_flux = -d * amplitude * k * (k * node_quarter as f64 * dx).cos() * decay_mid;

    let insulated = heat::heat_slab(
        d,
        Length::new(length),
        grid_points,
        Time::new(duration),
        Temperature::new(base),
        amplitude,
        heat::Boundary::Insulated,
    )
    .map_err(lab_err)?;
    let mid_n = &insulated.profiles[2];
    let final_n = &insulated.profiles[4];
    let t_mid_n = mid_n.time.value();
    let decay_mid_n = (-k * k * d * t_mid_n).exp();
    let x_quarter = node_quarter as f64 * dx;
    let numeric_neumann = mid_n.temperature[node_quarter].value() - base;
    let analytic_neumann = amplitude * (k * x_quarter).cos() * decay_mid_n;
    let mean_neumann: f64 =
        final_n.temperature.iter().map(|t| t.value()).sum::<f64>() / grid_points as f64;
    let mean_error = (mean_neumann - base).abs() / amplitude.abs();

    let fixed_profile: Vec<(f64, f64)> = final_profile
        .temperature
        .iter()
        .enumerate()
        .map(|(i, t)| (i as f64 * dx, t.value()))
        .collect();
    let center_transient: Vec<(f64, f64)> = fixed
        .profiles
        .iter()
        .map(|pr| {
            (
                pr.time.value(),
                (pr.temperature[center].value() - base) / amplitude,
            )
        })
        .collect();
    let insulated_profile: Vec<(f64, f64)> = final_n
        .temperature
        .iter()
        .enumerate()
        .map(|(i, t)| (i as f64 * dx, t.value()))
        .collect();

    Ok(LabOutput {
        series: vec![
            Series::new(
                "fixed_end_final_profile",
                "x (m)",
                "temperature (K)",
                fixed_profile,
            ),
            Series::new(
                "fixed_end_center_transient",
                "time (s)",
                "normalized centre temperature (dimensionless)",
                center_transient,
            ),
            Series::new(
                "insulated_final_profile",
                "x (m)",
                "temperature (K)",
                insulated_profile,
            ),
        ],
        checks: vec![
            Check::absolute(
                "final equilibrium residual / A",
                &["PH-01-024"],
                (
                    Evidence::Analytic,
                    "fixed equal ends: all modes decay as exp(-pi^2 alpha t / L^2)",
                ),
                equilibrium_residual,
                0.0,
                0.003,
            ),
            Check::relative(
                "Fourier heat flux at x = L/4 (K m s^-1)",
                &["PH-01-025"],
                (
                    Evidence::Analytic,
                    "J = -alpha dT/dx of the decaying sine mode A sin(pi x/L) exp(-pi^2 alpha t/L^2)",
                ),
                numeric_flux,
                analytic_flux,
                0.005,
            ),
            Check::relative(
                "centre temperature rise at t = T_total/2 (K)",
                &["PH-01-026"],
                (
                    Evidence::Analytic,
                    "solution seeded by T(x,0) = T0 + A sin(pi x/L)",
                ),
                numeric_center,
                analytic_center,
                0.005,
            ),
            Check::relative(
                "insulated-slab temperature at x = L/4 at t = T_total/2 (K)",
                &["PH-01-027"],
                (
                    Evidence::Analytic,
                    "insulated ends: cosine mode A cos(pi x/L) exp(-pi^2 alpha t/L^2)",
                ),
                numeric_neumann,
                analytic_neumann,
                0.005,
            ),
            Check::absolute(
                "relative mean-temperature drift with insulated ends",
                &["PH-01-027"],
                (
                    Evidence::Invariant,
                    "zero-flux boundaries conserve the spatial mean; the cosine mode has zero mean",
                ),
                mean_error,
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Terms: PH-01-028
fn constitutive_elastic(p: &ParamSet) -> Result<LabOutput, LabError> {
    let e = p.si_value(P_STEEL_E)?;
    let rho = p.si_value(P_STEEL_RHO)?;
    let mode = 10usize;
    let grid_points = 400usize;
    let length = 1.0;
    let run = constitutive::elastic_ring_wave(
        Pressure::new(e),
        Density::new(rho),
        Length::new(length),
        grid_points,
        mode,
        Time::new(5.0e-6),
    )
    .map_err(lab_err)?;
    let dx = run.dx.value();
    let t = run.final_time.value();
    let k = TAU * mode as f64 / length;
    let mut s = 0.0_f64;
    let mut c = 0.0_f64;
    for (i, sigma) in run.final_stress.iter().enumerate() {
        let x = (i as f64 + 0.5) * dx;
        s += sigma.value() * (k * x).sin();
        c += sigma.value() * (k * x).cos();
    }
    let n = run.final_stress.len() as f64;
    s *= 2.0 / n;
    c *= 2.0 / n;
    let phi = (-c).atan2(s);
    let measured_speed = phi / (k * t);
    let expected_speed = (e / rho).sqrt();
    let profile: Vec<(f64, f64)> = run
        .final_stress
        .iter()
        .enumerate()
        .map(|(i, sigma)| ((i as f64 + 0.5) * dx, sigma.value()))
        .collect();
    Ok(LabOutput {
        series: vec![Series::new("final_stress", "x (m)", "stress (Pa)", profile)],
        checks: vec![Check::relative(
            "measured elastic wave phase speed (m s^-1)",
            &["PH-01-028"],
            (
                Evidence::Analytic,
                "1-D elastic constitutive law sigma = E epsilon with inertia rho gives c = sqrt(E/rho)",
            ),
            measured_speed,
            expected_speed,
            0.002,
        )],
        ..LabOutput::default()
    })
}

/// Terms: PH-01-029
fn knudsen_scale(p: &ParamSet) -> Result<LabOutput, LabError> {
    let t = p.si_value(P_GAS_TEMPERATURE)?;
    let pressure = p.si_value(P_GAS_PRESSURE)?;
    let length = p.si_value(P_LENGTH)?;
    let state = scale::knudsen_state(
        Temperature::new(t),
        Pressure::new(pressure),
        Length::new(length),
    )
    .map_err(lab_err)?;
    let lambda_ref = 68.0e-9;
    let t_ref = 288.15;
    let p_ref = 101_325.0;
    let expected_kn = lambda_ref * (t / t_ref) * (p_ref / pressure) / length;
    let mut sweep = Vec::with_capacity(25);
    for i in 0..25 {
        let frac = i as f64 / 24.0;
        let pi = pressure * 10.0_f64.powf(-1.0 + 2.0 * frac);
        let s = scale::knudsen_state(Temperature::new(t), Pressure::new(pi), Length::new(length))
            .map_err(lab_err)?;
        sweep.push((pi, s.knudsen));
    }
    let mut warnings = Vec::new();
    if state.knudsen > 0.1 {
        warnings.push(format!(
            "連続体近似の範囲外: Kn = {:.3e} > 0.1 (平均自由行程と代表長さを比べ直すこと)",
            state.knudsen
        ));
    }
    Ok(LabOutput {
        series: vec![Series::new(
            "kn_vs_pressure",
            "pressure (Pa)",
            "Knudsen number (dimensionless)",
            sweep,
        )],
        checks: vec![Check::relative(
            "Knudsen number at the chosen representative length",
            &["PH-01-029"],
            (
                Evidence::Measured,
                "air mean free path ~68 nm at standard conditions scaled as T/p (textbook value, 未照合)",
            ),
            state.knudsen,
            expected_kn,
            0.1,
        )],
        warnings,
        ..LabOutput::default()
    })
}
