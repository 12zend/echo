//! Phenomenon labs of T-0331 (foundations_b).
//!
//! Terms: PH-01-030, PH-01-031, PH-01-032, PH-01-034, PH-01-035, PH-01-036,
//! PH-01-037, PH-01-038, PH-01-041, PH-01-042, PH-01-043, PH-01-044, PH-01-045,
//! PH-01-046

use std::f64::consts::{PI, TAU};

use echo_core::rng::Rng;
use echo_core::units::{Acceleration, Length, Mass, Momentum, Time, Velocity};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::foundations_b::{fields, linear, mechanics, response, statistical};

const K_B: &str = "const.k_B";

fn action_variational(p: &ParamSet) -> Result<LabOutput, LabError> {
    let amp = Length::new(p.si_value("validate.foundations_b.action_amplitude")?);
    let stiffness = p.si_value("validate.foundations_b.action_stiffness")?;
    let mass = Mass::new(1.0);
    let omega = (stiffness / mass.value()).sqrt();
    let period = TAU / omega;
    let dt = Time::new(period / 8000.0);
    let steps = 8000usize;
    let path =
        mechanics::variational_integrator(mass, stiffness, dt, steps, amp, Velocity::new(0.0));
    let energy = 0.5 * stiffness * amp.value() * amp.value();

    // Action over the first eighth of a period (S = -E/(2 omega)).
    let short_steps = steps / 8;
    let short = mechanics::variational_integrator(
        mass,
        stiffness,
        dt,
        short_steps,
        amp,
        Velocity::new(0.0),
    );
    let action = mechanics::continuum_action(mass, stiffness, &short);
    let action_expected = -energy / (2.0 * omega);

    // Discrete Euler-Lagrange stationarity at interior points.
    let p_scale = mass.value() * omega * amp.value();
    let mut max_residual = 0.0f64;
    for k in 1..steps {
        let r = mechanics::discrete_euler_lagrange_residual(
            mass,
            stiffness,
            dt,
            path.positions[k - 1],
            path.positions[k],
            path.positions[k + 1],
        );
        max_residual = max_residual.max(r.abs());
    }
    let residual_norm = max_residual / p_scale;

    // Phase-space area around one period.
    let area = mechanics::phase_space_area(&path).value();
    let area_expected = 2.0 * PI * energy / omega;

    let series = Series::new(
        "position",
        "time (s)",
        "position (m)",
        path.times
            .iter()
            .zip(&path.positions)
            .step_by(80)
            .map(|(t, q)| (t.value(), q.value()))
            .collect(),
    );

    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::relative(
                "continuum action over T/8 (J s)",
                &["PH-01-030"],
                (
                    Evidence::Analytic,
                    "-E/(2 omega) for q=A cos(omega t) on 0..T/8",
                ),
                action,
                action_expected,
                1e-6,
            ),
            Check::absolute(
                "max discrete Euler-Lagrange residual / (m omega A)",
                &["PH-01-031"],
                (
                    Evidence::Invariant,
                    "discrete action is stationary along the variational map",
                ),
                residual_norm,
                0.0,
                1e-9,
            ),
            Check::relative(
                "phase-space area (J s)",
                &["PH-01-032"],
                (
                    Evidence::Analytic,
                    "J = 2 pi E / omega for the harmonic oscillator ellipse",
                ),
                area,
                area_expected,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn noether(p: &ParamSet) -> Result<LabOutput, LabError> {
    let d = Length::new(p.si_value("validate.foundations_b.noether_separation")?);
    let stiffness = p.si_value("validate.foundations_b.central_stiffness")?;
    let m1 = Mass::new(2.0);
    let m2 = Mass::new(1.0);
    let total_mass = m1.value() + m2.value();
    let reduced = m1.value() * m2.value() / total_mass;
    let omega_rel = (stiffness / reduced).sqrt();
    let v_rel = omega_rel * d.value();
    let v_cm = [0.1, 0.05];
    let r1 = [d.value() * m2.value() / total_mass, 0.0];
    let r2 = [-d.value() * m1.value() / total_mass, 0.0];
    let v1 = [v_cm[0], v_cm[1] + m2.value() / total_mass * v_rel];
    let v2 = [v_cm[0], v_cm[1] - m1.value() / total_mass * v_rel];
    let initial = mechanics::TwoBodyState {
        positions: [
            [Length::new(r1[0]), Length::new(r1[1])],
            [Length::new(r2[0]), Length::new(r2[1])],
        ],
        velocities: [
            [Velocity::new(v1[0]), Velocity::new(v1[1])],
            [Velocity::new(v2[0]), Velocity::new(v2[1])],
        ],
    };
    let period = TAU / omega_rel;
    let dt = Time::new(period / 4000.0);
    let steps = 4000usize;
    let path = mechanics::integrate_central_pair(m1, m2, stiffness, dt, steps, &initial);
    let last_positions = *path
        .positions
        .last()
        .ok_or_else(|| LabError("empty two-body path".into()))?;
    let last_velocities = *path
        .velocities
        .last()
        .ok_or_else(|| LabError("empty two-body path".into()))?;
    let final_state = mechanics::TwoBodyState {
        positions: last_positions,
        velocities: last_velocities,
    };

    let momentum = mechanics::total_momentum(m1, m2, &final_state);
    let momentum_norm = (momentum[0].value().powi(2) + momentum[1].value().powi(2)).sqrt();
    let expected_momentum_norm = total_mass * (v_cm[0] * v_cm[0] + v_cm[1] * v_cm[1]).sqrt();
    let angular = mechanics::angular_momentum_z(m1, m2, &final_state).value();
    let expected_angular = reduced * d.value() * v_rel;
    let energy = mechanics::total_energy(m1, m2, stiffness, &final_state).value();
    let expected_energy = 0.5 * total_mass * (v_cm[0] * v_cm[0] + v_cm[1] * v_cm[1])
        + 0.5 * reduced * v_rel * v_rel
        + 0.5 * stiffness * d.value() * d.value();

    let series = Series::new(
        "body1_x",
        "time (s)",
        "position (m)",
        path.times
            .iter()
            .zip(&path.positions)
            .step_by(40)
            .map(|(t, pos)| (t.value(), pos[0][0].value()))
            .collect(),
    );

    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::relative(
                "total momentum (kg m/s)",
                &["PH-01-034"],
                (
                    Evidence::Invariant,
                    "translation symmetry: P = (m1+m2) v_cm is conserved",
                ),
                momentum_norm,
                expected_momentum_norm,
                1e-12,
            ),
            Check::relative(
                "angular momentum L_z (kg m^2/s)",
                &["PH-01-034"],
                (
                    Evidence::Invariant,
                    "rotation symmetry: L_z = mu d v_rel is conserved",
                ),
                angular,
                expected_angular,
                1e-10,
            ),
            Check::relative(
                "total energy (J)",
                &["PH-01-034"],
                (
                    Evidence::Invariant,
                    "time translation symmetry: energy is conserved",
                ),
                energy,
                expected_energy,
                1e-8,
            ),
        ],
        ..LabOutput::default()
    })
}

fn time_reversal(p: &ParamSet) -> Result<LabOutput, LabError> {
    let amp = Length::new(p.si_value("validate.foundations_b.reversal_amplitude")?);
    let period = Time::new(p.si_value("validate.foundations_b.reversal_period")?);
    let mass = Mass::new(1.0);
    let omega = TAU / period.value();
    let stiffness = mass.value() * omega * omega;
    let dt = Time::new(period.value() / 200.0);
    let steps = 2000usize;
    let forward =
        mechanics::variational_integrator(mass, stiffness, dt, steps, amp, Velocity::new(0.0));
    let round = mechanics::round_trip_error(mass, stiffness, dt, steps, amp, Velocity::new(0.0));
    let euler =
        mechanics::euler_round_trip_error(mass, stiffness, dt, steps, amp, Velocity::new(0.0));
    let mut warnings = Vec::new();
    if euler.position.value().abs() <= 1e-6 {
        warnings.push(format!(
            "explicit Euler round-trip error was unexpectedly small: {:.3e} m",
            euler.position.value()
        ));
    }

    let series_verlet = Series::new(
        "verlet_position",
        "time (s)",
        "position (m)",
        forward
            .times
            .iter()
            .zip(&forward.positions)
            .step_by(40)
            .map(|(t, q)| (t.value(), q.value()))
            .collect(),
    );
    let euler_path =
        mechanics::euler_oscillator_path(mass, stiffness, dt, steps, amp, Velocity::new(0.0));
    let series_euler = Series::new(
        "euler_position",
        "time (s)",
        "position (m)",
        euler_path
            .times
            .iter()
            .zip(&euler_path.positions)
            .step_by(40)
            .map(|(t, q)| (t.value(), q.value()))
            .collect(),
    );

    Ok(LabOutput {
        series: vec![series_verlet, series_euler],
        checks: vec![
            Check::absolute(
                "time-reversed round-trip position error (m)",
                &["PH-01-036"],
                (
                    Evidence::Invariant,
                    "velocity Verlet is symmetric under velocity reversal",
                ),
                round.position.value().abs(),
                0.0,
                1e-10,
            ),
            Check::absolute(
                "time-reversed round-trip velocity error (m/s)",
                &["PH-01-036"],
                (
                    Evidence::Invariant,
                    "velocity Verlet is symmetric under velocity reversal",
                ),
                round.velocity.value().abs(),
                0.0,
                1e-10,
            ),
        ],
        warnings,
        ..LabOutput::default()
    })
}

fn inertial_frame(p: &ParamSet) -> Result<LabOutput, LabError> {
    let omega = p.si_value("validate.foundations_b.frame_rotation_rate")?;
    let speed = p.si_value("validate.foundations_b.frame_speed")?;
    let r0 = [Length::new(0.6), Length::new(0.8)];
    let v0 = [Velocity::new(speed), Velocity::new(0.0)];
    let t_end = Time::new(10_000.0);
    let dt = Time::new(10.0);
    let steps = 1000usize;

    let initial_inertial = mechanics::FrameState2 {
        position: r0,
        velocity: v0,
    };
    let inertial_num = mechanics::integrate_inertial_free(initial_inertial, dt, steps);
    let inertial_exact = mechanics::inertial_free(r0, v0, t_end);
    let scale = (r0[0].value().powi(2) + r0[1].value().powi(2)).sqrt();
    let inertial_err = ((inertial_num.position[0].value() - inertial_exact[0].value()).powi(2)
        + (inertial_num.position[1].value() - inertial_exact[1].value()).powi(2))
    .sqrt()
        / scale;

    let initial_rotating = mechanics::rotating_frame_initial(r0, v0, omega);
    let path = mechanics::integrate_rotating_free_path(initial_rotating, omega, dt, steps, 10);
    let rotating_num = path
        .last()
        .map(|(_, state)| *state)
        .ok_or_else(|| LabError("empty rotating path".into()))?;
    let series_points: Vec<(f64, f64)> = path
        .iter()
        .map(|(t, state)| (t.value(), state.position[0].value()))
        .collect();
    let rotating_exact = mechanics::analytic_rotating_free(r0, v0, omega, t_end);
    let rotating_err = ((rotating_num.position[0].value() - rotating_exact.position[0].value())
        .powi(2)
        + (rotating_num.position[1].value() - rotating_exact.position[1].value()).powi(2))
    .sqrt()
        / scale;

    Ok(LabOutput {
        series: vec![Series::new(
            "rotating_x",
            "time (s)",
            "position (m)",
            series_points,
        )],
        checks: vec![
            Check::absolute(
                "inertial straight-line relative error",
                &["PH-01-037"],
                (Evidence::Analytic, "free inertial motion r(t) = r0 + v0 t"),
                inertial_err,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "rotating-frame relative position error",
                &["PH-01-037"],
                (
                    Evidence::Analytic,
                    "rotating coordinates of inertial straight motion: R(-Omega t)(r0 + v0 t)",
                ),
                rotating_err,
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn similarity(p: &ParamSet) -> Result<LabOutput, LabError> {
    let length = Length::new(p.si_value("validate.foundations_b.pendulum_length")?);
    let gravity = Acceleration::new(p.si_value("validate.foundations_b.gravity")?);
    let amplitude = 0.01;
    let analytic = mechanics::pendulum_period_analytic(length, gravity);
    let dt = Time::new(analytic.value() / 4000.0);
    let (_, period_num, samples) =
        mechanics::pendulum_period_numeric(length, gravity, amplitude, dt, 1200)
            .map_err(lab_err)?;

    let scale = 4.0;
    let scaled_length = Length::new(length.value() * scale);
    let analytic_scaled = mechanics::pendulum_period_analytic(scaled_length, gravity);
    let dt_scaled = Time::new(analytic_scaled.value() / 4000.0);
    let (_, period_scaled, _) =
        mechanics::pendulum_period_numeric(scaled_length, gravity, amplitude, dt_scaled, 1200)
            .map_err(lab_err)?;
    let pi_base = mechanics::dimensionless_period(period_num, length, gravity);
    let pi_scaled = mechanics::dimensionless_period(period_scaled, scaled_length, gravity);

    let series = Series::new(
        "angle",
        "time (s)",
        "angle (rad)",
        samples
            .iter()
            .step_by(8)
            .map(|(t, theta)| (t.value(), *theta))
            .collect(),
    );

    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::relative(
                "pendulum period (s)",
                &["PH-01-041"],
                (Evidence::Analytic, "small-angle period T = 2 pi sqrt(L/g)"),
                period_num.value(),
                analytic.value(),
                1e-6,
            ),
            Check::relative(
                "dimensionless period T sqrt(g/L) under L->4L",
                &["PH-01-041"],
                (
                    Evidence::Analytic,
                    "Buckingham Pi-group invariance under geometric scaling",
                ),
                pi_scaled,
                pi_base,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn gauge_invariance(p: &ParamSet) -> Result<LabOutput, LabError> {
    let e0 = p.si_value("validate.foundations_b.uniform_e_field")?;
    let b0 = p.si_value("validate.foundations_b.uniform_b_field")?;
    let base = fields::UniformEm { e0, b0 };
    let x = 0.4;
    let y = 0.3;
    let t = 0.37;
    let eps = 0.05;
    let f_base = fields::uniform_fields(&base, x, y, t, eps);
    let f_gauge = fields::gauge_transformed_fields(&base, x, y, t, eps);

    let e_scale = e0.abs().max(1e-30);
    let b_scale = b0.abs().max(1e-30);
    let mut rel_change = 0.0f64;
    for i in 0..3 {
        rel_change = rel_change.max((f_gauge.e[i] - f_base.e[i]).abs() / e_scale);
        rel_change = rel_change.max((f_gauge.b[i] - f_base.b[i]).abs() / b_scale);
    }

    let xs: Vec<f64> = (0..31).map(|i| -1.0 + i as f64 / 15.0).collect();
    let mut base_ex = Vec::with_capacity(xs.len());
    let mut gauge_ex = Vec::with_capacity(xs.len());
    let mut base_bz = Vec::with_capacity(xs.len());
    let mut gauge_bz = Vec::with_capacity(xs.len());
    for &xx in &xs {
        let fb = fields::uniform_fields(&base, xx, y, t, eps);
        let fg = fields::gauge_transformed_fields(&base, xx, y, t, eps);
        base_ex.push((xx, fb.e[0]));
        gauge_ex.push((xx, fg.e[0]));
        base_bz.push((xx, fb.b[2]));
        gauge_bz.push((xx, fg.b[2]));
    }

    let mut phi_grid = Vec::with_capacity(32 * 32);
    for row in 0..32 {
        let yy = -1.0 + 2.0 * row as f64 / 31.0;
        for col in 0..32 {
            let xx = -1.0 + 2.0 * col as f64 / 31.0;
            phi_grid.push(base.phi(xx, yy, t));
        }
    }
    let potential_image = LabImage::false_color(
        "potential",
        format!(
            "scalar potential phi (V), false colour, x and y in [-1, 1] m, range [{:.3e}, {:.3e}] V",
            -e0.abs(),
            e0.abs()
        ),
        32,
        32,
        &phi_grid,
        (-e0.abs(), e0.abs()),
    )?;

    Ok(LabOutput {
        images: vec![potential_image],
        series: vec![
            Series::new("E_x_base", "x (m)", "E_x (V/m)", base_ex),
            Series::new("E_x_gauge", "x (m)", "E_x (V/m)", gauge_ex),
            Series::new("B_z_base", "x (m)", "B_z (T)", base_bz),
            Series::new("B_z_gauge", "x (m)", "B_z (T)", gauge_bz),
        ],
        checks: vec![
            Check::relative(
                "uniform E_x from potentials (V/m)",
                &["PH-01-035"],
                (
                    Evidence::Analytic,
                    "E = -grad phi - dA/dt for phi = -E0 x, A = (-B0 y/2, B0 x/2, 0)",
                ),
                f_base.e[0],
                e0,
                1e-12,
            ),
            Check::relative(
                "uniform B_z from potentials (T)",
                &["PH-01-035"],
                (Evidence::Analytic, "B = curl A for the symmetric gauge"),
                f_base.b[2],
                b0,
                1e-12,
            ),
            Check::absolute(
                "gauge change in max relative E, B difference",
                &["PH-01-035"],
                (
                    Evidence::Invariant,
                    "A' = A + grad chi and phi' = phi - d chi/dt leave E and B unchanged",
                ),
                rel_change,
                0.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn light_cone(p: &ParamSet) -> Result<LabOutput, LabError> {
    let c_val = p.si_value("const.c")?;
    let c = Velocity::new(c_val);
    let dx = Length::new(0.05);
    let steps = 30usize;
    let sensor_cells = 20usize;
    let cone = fields::wave_cone(c, dx, steps, sensor_cells).map_err(lab_err)?;

    let mut outside_max = 0.0f64;
    for (n, row) in cone.fields.iter().enumerate() {
        let t = cone.times[n];
        let boundary = c_val * t;
        for (&x, &u) in cone.xs.iter().zip(row) {
            if x.abs() > boundary + 0.5 * dx.value() {
                outside_max = outside_max.max(u.abs());
            }
        }
    }
    let arrival_index = cone
        .sensor_values
        .iter()
        .enumerate()
        .skip(1)
        .find(|(_, v)| v.abs() > 0.0)
        .map(|(i, _)| i)
        .ok_or_else(|| LabError("no wave arrival at the sensor".into()))?;
    let arrival = cone.times[arrival_index];
    let expected_delay = 1.0 / 299_792_458.0;

    let sensor_series = Series::new(
        "sensor",
        "time (s)",
        "field (V/m)",
        cone.times
            .iter()
            .zip(&cone.sensor_values)
            .map(|(&t, &u)| (t, u))
            .collect(),
    );

    let width = cone.xs.len();
    let height = cone.fields.len();
    let field_max = cone
        .fields
        .iter()
        .flatten()
        .map(|u| u.abs())
        .fold(0.0f64, f64::max)
        .max(1e-12);
    let mut cone_pixels = Vec::with_capacity(width * height);
    for row in &cone.fields {
        cone_pixels.extend_from_slice(row);
    }
    let x_min = cone.xs.first().copied().unwrap_or(0.0);
    let x_max = cone.xs.last().copied().unwrap_or(0.0);
    let t_max = cone.times.last().copied().unwrap_or(0.0);
    let cone_image = LabImage::false_color(
        "spacetime",
        format!(
            "wave field u (V/m), false colour, x in [{x_min:.3}, {x_max:.3}] m, time downward in [0, {t_max:.3e}] s, range [{:.3e}, {:.3e}] V/m",
            -field_max, field_max
        ),
        width,
        height,
        &cone_pixels,
        (-field_max, field_max),
    )?;

    Ok(LabOutput {
        images: vec![cone_image],
        series: vec![sensor_series],
        checks: vec![
            Check::absolute(
                "max field outside the light cone (V/m)",
                &["PH-01-038"],
                (
                    Evidence::Invariant,
                    "u is exactly zero at |x| > c t + dx/2 for the CFL=1 leapfrog scheme",
                ),
                outside_max,
                0.0,
                0.0,
            ),
            Check::relative(
                "first arrival time at 1 m (s)",
                &["PH-01-038"],
                (
                    Evidence::Analytic,
                    "1 m / 299 792 458 m/s = 3.335640952 ns (SI 2019 definition)",
                ),
                arrival,
                expected_delay,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

fn superposition(p: &ParamSet) -> Result<LabOutput, LabError> {
    let diffusivity = p.si_value("validate.foundations_b.diffusivity")?;
    let n = 64usize;
    let dx = 0.02;
    let dt = 10.0;
    let cubic = 0.01;
    let rng = Rng::new(20_261_224, 7);
    let mut u = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    for i in 0..n {
        let ru = rng.uniform_f64(i as u32, 0, 0);
        let rv = rng.uniform_f64(i as u32, 0, 1);
        u.push(0.2 * (2.0 * ru - 1.0));
        v.push(0.2 * (2.0 * rv - 1.0));
    }
    let alpha = 0.75 + 0.5 * rng.uniform_f64(0, 1, 0);
    let beta = -0.6 + 0.4 * rng.uniform_f64(0, 1, 1);
    let w: Vec<f64> = u
        .iter()
        .zip(&v)
        .map(|(a, b)| alpha * a + beta * b)
        .collect();

    let lu = linear::diffusion_step(&u, diffusivity, dt, dx).map_err(lab_err)?;
    let lv = linear::diffusion_step(&v, diffusivity, dt, dx).map_err(lab_err)?;
    let lw = linear::diffusion_step(&w, diffusivity, dt, dx).map_err(lab_err)?;
    let linear_residual = (0..n)
        .map(|i| (lw[i] - (alpha * lu[i] + beta * lv[i])).abs())
        .fold(0.0f64, f64::max);

    let nu = linear::nonlinear_step(&u, diffusivity, dt, dx, cubic).map_err(lab_err)?;
    let nv = linear::nonlinear_step(&v, diffusivity, dt, dx, cubic).map_err(lab_err)?;
    let nw = linear::nonlinear_step(&w, diffusivity, dt, dx, cubic).map_err(lab_err)?;
    let nonlinear_residual = (0..n)
        .map(|i| (nw[i] - (alpha * nu[i] + beta * nv[i])).abs())
        .fold(0.0f64, f64::max);
    let nonlinear_expected = (0..n)
        .map(|i| {
            let cubic_diff =
                (alpha * u[i] + beta * v[i]).powi(3) - alpha * u[i].powi(3) - beta * v[i].powi(3);
            (dt * cubic * cubic_diff).abs()
        })
        .fold(0.0f64, f64::max);

    let series = Series::new(
        "linear_field",
        "x (m)",
        "field",
        lu.iter()
            .enumerate()
            .map(|(i, val)| (i as f64 * dx, *val))
            .collect(),
    );

    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::absolute(
                "linear superposition residual",
                &["PH-01-042"],
                (
                    Evidence::Invariant,
                    "periodic finite-difference heat operator satisfies L(alpha u + beta v) = alpha L(u) + beta L(v)",
                ),
                linear_residual,
                0.0,
                1e-12,
            ),
            Check::relative(
                "nonlinear superposition residual",
                &["PH-01-042"],
                (
                    Evidence::Analytic,
                    "cubic term residual dt*cubic*((alpha u + beta v)^3 - alpha u^3 - beta v^3)",
                ),
                nonlinear_residual,
                nonlinear_expected,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn relaxation_response(p: &ParamSet) -> Result<LabOutput, LabError> {
    let tau = Time::new(p.si_value("validate.foundations_b.relaxation_time")?);
    let gamma = p.si_value("validate.foundations_b.damping_rate")?;
    let x0 = 1.0;
    let x_eq = 0.0;
    let t_end = Time::new(3.0 * tau.value());
    let steps = 200usize;
    let (times, values) =
        response::integrate_relaxation(tau, x0, x_eq, t_end, steps).map_err(lab_err)?;
    let fitted_tau = response::fit_relaxation_time(&times, &values, x_eq).map_err(lab_err)?;
    let end_analytic = x_eq + (x0 - x_eq) * (-t_end.value() / tau.value()).exp();

    let mass = Mass::new(1.0);
    let omega0 = TAU;
    let impulse = Momentum::new(1.0);
    let dt_imp = Time::new(0.001);
    let imp_steps = 2000usize;
    let (imp_times, imp_x) =
        response::damped_impulse_response(mass, gamma, omega0, impulse, dt_imp, imp_steps)
            .map_err(lab_err)?;
    let probe_index = 700usize;
    let t_probe = imp_times[probe_index].value();
    let omega_d = (omega0 * omega0 - gamma * gamma).sqrt();
    let expected_response = impulse.value() * (-gamma * t_probe).exp() * (omega_d * t_probe).sin()
        / (mass.value() * omega_d);

    let peak = |impulse_value: f64| -> Result<f64, LabError> {
        let (_, xs) = response::damped_impulse_response(
            mass,
            gamma,
            omega0,
            Momentum::new(impulse_value),
            dt_imp,
            imp_steps,
        )
        .map_err(lab_err)?;
        Ok(xs.iter().map(|q| q.value().abs()).fold(0.0f64, f64::max))
    };
    let peak1 = peak(1.0)?;
    let peak2 = peak(2.0)?;
    let peak_ratio = peak2 / peak1;

    let relax_series = Series::new(
        "relaxation",
        "time (s)",
        "deviation",
        times
            .iter()
            .zip(&values)
            .step_by(4)
            .map(|(t, v)| (t.value(), *v))
            .collect(),
    );
    let impulse_series = Series::new(
        "impulse_response",
        "time (s)",
        "displacement (m)",
        imp_times
            .iter()
            .zip(&imp_x)
            .step_by(20)
            .map(|(t, x)| (t.value(), x.value()))
            .collect(),
    );

    Ok(LabOutput {
        series: vec![relax_series, impulse_series],
        checks: vec![
            Check::relative(
                "fitted relaxation time (s)",
                &["PH-01-044"],
                (
                    Evidence::Analytic,
                    "exponential decay x(t) = x_eq + (x0 - x_eq) exp(-t/tau)",
                ),
                fitted_tau.value(),
                tau.value(),
                1e-6,
            ),
            Check::relative(
                "relaxation value at 3 tau",
                &["PH-01-044"],
                (Evidence::Analytic, "x(3 tau) = x_eq + (x0 - x_eq) exp(-3)"),
                values[steps],
                end_analytic,
                1e-6,
            ),
            Check::relative(
                "impulse response at t = 0.7 s (m)",
                &["PH-01-045"],
                (
                    Evidence::Analytic,
                    "chi(t) = exp(-gamma t) sin(omega_d t)/(m omega_d), omega_d = sqrt(omega0^2 - gamma^2)",
                ),
                imp_x[probe_index].value(),
                expected_response,
                1e-8,
            ),
            Check::relative(
                "response peak ratio for doubled impulse",
                &["PH-01-045"],
                (
                    Evidence::Analytic,
                    "linear equation is homogeneous: peak(2I)/peak(I) = 2",
                ),
                peak_ratio,
                2.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

fn fluctuation_dissipation(p: &ParamSet) -> Result<LabOutput, LabError> {
    let temperature = p.si_value("validate.foundations_b.bath_temperature")?;
    let friction = p.si_value("validate.foundations_b.friction_coefficient")?;
    let k_b = p.si_value(K_B)?;
    let mass = Mass::new(1.0);
    let stiffness = 1.0;
    let dt = Time::new(0.01);
    let var_x = k_b * temperature / stiffness;
    let var_v = k_b * temperature / mass.value();
    let diffusion_expected = k_b * temperature / friction;

    let rng = Rng::new(20_261_224, 0);
    let time_steps = 800_000usize;
    let burn_in = time_steps / 10;
    let stride = time_steps / 200;
    let traj = statistical::langevin_harmonic(
        mass,
        stiffness,
        friction,
        temperature,
        k_b,
        dt,
        time_steps,
        burn_in,
        stride,
        &rng,
    )
    .map_err(lab_err)?;

    let ensemble_steps = 2000usize;
    let (ens_x2, _) = statistical::langevin_harmonic_ensemble(
        mass,
        stiffness,
        friction,
        temperature,
        k_b,
        dt,
        ensemble_steps,
        2048,
        20_261_225,
    )
    .map_err(lab_err)?;

    let msd_dt = Time::new(0.05);
    let msd_steps = 2000usize;
    let msd_time = msd_steps as f64 * msd_dt.value();
    let msd = statistical::free_langevin_msd(
        mass,
        friction,
        temperature,
        k_b,
        msd_dt,
        msd_steps,
        512,
        20_261_226,
    )
    .map_err(lab_err)?;
    let diffusion_measured = msd / (2.0 * msd_time);

    let series = Series::new(
        "position_sample",
        "time (s)",
        "position (m)",
        traj.sample_times
            .iter()
            .zip(&traj.sample_x)
            .map(|(t, x)| (t.value(), x.value()))
            .collect(),
    );

    Ok(LabOutput {
        series: vec![series],
        checks: vec![
            Check::relative(
                "time average <x^2> (m^2)",
                &["PH-01-043"],
                (
                    Evidence::Analytic,
                    "canonical equipartition <x^2> = k_B T / k for a harmonic Langevin particle",
                ),
                traj.mean_x2,
                var_x,
                0.08,
            ),
            Check::relative(
                "ensemble average <x^2> (m^2)",
                &["PH-01-043"],
                (
                    Evidence::Analytic,
                    "canonical equipartition <x^2> = k_B T / k from 2048 independent RNG streams",
                ),
                ens_x2,
                var_x,
                0.10,
            ),
            Check::relative(
                "time average <v^2> (m^2/s^2)",
                &["PH-01-046"],
                (Evidence::Analytic, "equipartition <v^2> = k_B T / m"),
                traj.mean_v2,
                var_v,
                0.08,
            ),
            Check::relative(
                "diffusion coefficient from MSD/(2t) (m^2/s)",
                &["PH-01-046"],
                (
                    Evidence::Analytic,
                    "fluctuation-dissipation / Einstein relation D = k_B T / gamma",
                ),
                diffusion_measured,
                diffusion_expected,
                0.10,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "validate.foundations_b.action_variational",
            title: "作用・最小作用・相空間（調和振動子の変分積分）",
            terms: &["PH-01-030", "PH-01-031", "PH-01-032"],
            params: &[
                "validate.foundations_b.action_amplitude",
                "validate.foundations_b.action_stiffness",
            ],
            run: action_variational,
        },
        Lab {
            id: "validate.foundations_b.noether",
            title: "ネーターの定理（2体中心力の保存量）",
            terms: &["PH-01-034"],
            params: &[
                "validate.foundations_b.noether_separation",
                "validate.foundations_b.central_stiffness",
            ],
            run: noether,
        },
        Lab {
            id: "validate.foundations_b.time_reversal",
            title: "時間反転対称性（往復検査）",
            terms: &["PH-01-036"],
            params: &[
                "validate.foundations_b.reversal_amplitude",
                "validate.foundations_b.reversal_period",
            ],
            run: time_reversal,
        },
        Lab {
            id: "validate.foundations_b.inertial_frame",
            title: "慣性系と回転系（見かけの力）",
            terms: &["PH-01-037"],
            params: &[
                "validate.foundations_b.frame_rotation_rate",
                "validate.foundations_b.frame_speed",
            ],
            run: inertial_frame,
        },
        Lab {
            id: "validate.foundations_b.similarity",
            title: "相似則（単振子の無次元周期）",
            terms: &["PH-01-041"],
            params: &[
                "validate.foundations_b.pendulum_length",
                "validate.foundations_b.gravity",
            ],
            run: similarity,
        },
        Lab {
            id: "validate.foundations_b.gauge_invariance",
            title: "ゲージ不変性（ポテンシャルと電磁場）",
            terms: &["PH-01-035"],
            params: &[
                "validate.foundations_b.uniform_e_field",
                "validate.foundations_b.uniform_b_field",
            ],
            run: gauge_invariance,
        },
        Lab {
            id: "validate.foundations_b.light_cone",
            title: "光円錐（1次元波動の因果伝播）",
            terms: &["PH-01-038"],
            params: &["const.c"],
            run: light_cone,
        },
        Lab {
            id: "validate.foundations_b.superposition",
            title: "線形性と重ね合わせ・非線形の検出",
            terms: &["PH-01-042"],
            params: &["validate.foundations_b.diffusivity"],
            run: superposition,
        },
        Lab {
            id: "validate.foundations_b.relaxation_response",
            title: "緩和時間と線形応答（減衰振動子）",
            terms: &["PH-01-044", "PH-01-045"],
            params: &[
                "validate.foundations_b.relaxation_time",
                "validate.foundations_b.damping_rate",
            ],
            run: relaxation_response,
        },
        Lab {
            id: "validate.foundations_b.fluctuation_dissipation",
            title: "エルゴード性と揺動散逸（Langevin 熱浴）",
            terms: &["PH-01-043", "PH-01-046"],
            params: &[
                "validate.foundations_b.bath_temperature",
                "validate.foundations_b.friction_coefficient",
                "const.k_B",
            ],
            run: fluctuation_dissipation,
        },
    ]
}
