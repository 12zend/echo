//! Phenomenon labs of T-0336: translational, relative, orbital and constrained
//! motion, work and energy, impulse, tension and the catenary.
//!
//! Terms: PH-03-001, PH-03-003, PH-03-004, PH-03-007, PH-03-011, PH-03-012,
//! PH-03-013, PH-03-014, PH-03-034, PH-03-035, PH-03-040, PH-03-041, PH-03-042,
//! PH-03-043

use core::f64::consts::{FRAC_PI_3, PI, TAU};

use echo_core::units::{
    Acceleration, Dimensionless, Energy, Force, Length, Mass, Momentum, Time, Velocity,
};
use echo_lab::{Check, Evidence, Lab, LabError, LabImage, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::kinematics::catenary::{CatenaryCurve, ChainConfig, catenary_parameter, relax_chain};
use crate::kinematics::constraints::{
    InclineState, PointMass2, center_of_mass, force_from_impulse, incline_project_step,
    pair_spring_step, total_momentum,
};
use crate::kinematics::energy::{DampedSpring, SpringMass, spring_force, work_trapezoid};
use crate::kinematics::impulse::{collide_1d, force_impulse_trapezoid};
use crate::kinematics::orbit::{
    OrbitState, leapfrog_step, orbital_period, specific_angular_momentum, specific_energy,
};
use crate::kinematics::relative::{
    galilean_transform, lorentz_boost, rest_energy, rotating_apparent_acceleration,
};
use crate::kinematics::tension::atwood_step;
use crate::kinematics::translation::{force_to_acceleration, momentum, velocity_verlet_step};
use crate::kinematics::{
    AngularVelocity, DampingCoefficient, GravitationalParameter, LineDensity, Stiffness,
};

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "mech.kinematics.translation",
            title: "並進・等速・加速度運動と慣性",
            terms: &["PH-03-001", "PH-03-003", "PH-03-004", "PH-03-011"],
            params: &[
                "mech.kinematics.translation.mass",
                "mech.kinematics.translation.force",
                "mech.kinematics.translation.damping",
            ],
            run: translation,
        },
        Lab {
            id: "mech.kinematics.relative",
            title: "相対運動（ガリレイ・回転系・ローレンツ）",
            terms: &["PH-03-013"],
            params: &[
                "mech.kinematics.relative.frame_speed",
                "mech.kinematics.relative.rotation_rate",
                "const.c",
            ],
            run: relative,
        },
        Lab {
            id: "mech.kinematics.orbit",
            title: "ケプラー軌道運動",
            terms: &["PH-03-007"],
            params: &[
                "astro.sun.gm",
                "astro.earth.semi_major_axis",
                "astro.earth.eccentricity",
            ],
            run: orbit,
        },
        Lab {
            id: "mech.kinematics.constraints",
            title: "重心運動と拘束運動",
            terms: &["PH-03-012", "PH-03-014"],
            params: &[
                "mech.kinematics.constraints.mass_a",
                "mech.kinematics.constraints.mass_b",
                "mech.kinematics.constraints.incline_angle",
                "env.planet.surface_gravity",
            ],
            run: constraints,
        },
        Lab {
            id: "mech.kinematics.energy",
            title: "仕事と力学的エネルギー変換",
            terms: &["PH-03-034", "PH-03-035"],
            params: &[
                "mech.kinematics.energy.mass",
                "mech.kinematics.energy.stiffness",
                "mech.kinematics.energy.damping",
                "env.planet.surface_gravity",
            ],
            run: energy,
        },
        Lab {
            id: "mech.kinematics.impulse",
            title: "力積と撃力（一次元衝突）",
            terms: &["PH-03-040", "PH-03-041"],
            params: &[
                "mech.kinematics.impulse.restitution",
                "mech.kinematics.impulse.mass_a",
                "mech.kinematics.impulse.mass_b",
            ],
            run: impulse,
        },
        Lab {
            id: "mech.kinematics.tension",
            title: "張力（アトウッド機）と懸垂線",
            terms: &["PH-03-042", "PH-03-043"],
            params: &[
                "env.planet.surface_gravity",
                "mech.kinematics.tension.line_density",
                "mech.kinematics.tension.horizontal_tension",
            ],
            run: tension,
        },
    ]
}

fn padded_range<I: Iterator<Item = f64>>(values: I) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for v in values {
        if v.is_finite() {
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    if !(lo.is_finite() && hi.is_finite()) {
        return (0.0, 1.0);
    }
    let span = hi - lo;
    if span < 1e-12 {
        let pad = 0.05 * hi.abs().max(1.0);
        (lo - pad, hi + pad)
    } else {
        let pad = 0.05 * span;
        (lo - pad, hi + pad)
    }
}

fn curve_image(
    name: &str,
    caption: String,
    width: usize,
    height: usize,
    x_range: (f64, f64),
    y_range: (f64, f64),
    curves: &[&[(f64, f64)]],
) -> Result<LabImage, LabError> {
    if width < 2 || height < 2 || width > 256 || height > 256 {
        return Err(LabError("bad diagnostic image size".into()));
    }
    if !(x_range.0.is_finite()
        && x_range.1.is_finite()
        && x_range.1 > x_range.0
        && y_range.0.is_finite()
        && y_range.1.is_finite()
        && y_range.1 > y_range.0)
    {
        return Err(LabError("bad diagnostic plot range".into()));
    }
    let mut field = vec![0.0_f64; width * height];
    let map = |x: f64, y: f64| -> (f64, f64) {
        let u = (x - x_range.0) / (x_range.1 - x_range.0);
        let v = (y - y_range.0) / (y_range.1 - y_range.0);
        (u * (width - 1) as f64, (1.0 - v) * (height - 1) as f64)
    };
    let mut mark = |px: f64, py: f64| {
        let ix = px.round().clamp(0.0, (width - 1) as f64) as usize;
        let iy = py.round().clamp(0.0, (height - 1) as f64) as usize;
        field[iy * width + ix] = 1.0;
    };
    for curve in curves {
        if curve.is_empty() {
            continue;
        }
        if curve.len() == 1 {
            let (px, py) = map(curve[0].0, curve[0].1);
            mark(px, py);
            continue;
        }
        for pair in curve.windows(2) {
            let (px0, py0) = map(pair[0].0, pair[0].1);
            let (px1, py1) = map(pair[1].0, pair[1].1);
            let steps = (px1 - px0).abs().max((py1 - py0).abs()).ceil().max(1.0) as usize;
            for k in 0..=steps {
                let s = k as f64 / steps as f64;
                mark(px0 + (px1 - px0) * s, py0 + (py1 - py0) * s);
            }
        }
    }
    LabImage::false_color(name, caption, width, height, &field, (0.0, 1.0))
}

// ---------------------------------------------------------------------------
// Translation, uniform motion, acceleration, inertia
// ---------------------------------------------------------------------------

fn translation(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms = ["PH-03-001", "PH-03-003", "PH-03-004", "PH-03-011"];
    let mass = Mass::new(p.si_value("mech.kinematics.translation.mass")?);
    let force = Force::new(p.si_value("mech.kinematics.translation.force")?);
    let damping = p.si_value("mech.kinematics.translation.damping")?;
    let accel = force_to_acceleration(force, mass).map_err(lab_err)?;

    // Uniform acceleration phase.
    let x0 = Length::new(0.0);
    let v0 = Velocity::new(1.0);
    let total_time = Time::new(2.0);
    let steps = 2000usize;
    let dt = Time::new(total_time.value() / steps as f64);
    let mut x = x0;
    let mut v = v0;
    let mut t = Time::new(0.0);
    let mut position_series = vec![(0.0, x.value())];
    let mut velocity_series = vec![(0.0, v.value())];
    for i in 1..=steps {
        let step = velocity_verlet_step(x, v, t, dt, |_, _, _| accel);
        x = step.0;
        v = step.1;
        t = Time::new(t.value() + dt.value());
        if i % 20 == 0 {
            position_series.push((t.value(), x.value()));
            velocity_series.push((t.value(), v.value()));
        }
    }
    let expected_x = x0.value()
        + v0.value() * total_time.value()
        + 0.5 * accel.value() * total_time.value() * total_time.value();
    let expected_v = v0.value() + accel.value() * total_time.value();
    let impulse = force.value() * total_time.value();
    let final_momentum = momentum(mass, v).value();
    let initial_momentum = momentum(mass, v0).value();

    // Zero-force (inertial / uniform) phase.
    let v_uniform = Velocity::new(1.5);
    let uniform_time = Time::new(1.5);
    let uniform_steps = 1500usize;
    let uniform_dt = Time::new(uniform_time.value() / uniform_steps as f64);
    let mut xu = x0;
    let mut vu = v_uniform;
    let mut tu = Time::new(0.0);
    let mut max_momentum_drift = 0.0_f64;
    for _ in 0..uniform_steps {
        let step = velocity_verlet_step(xu, vu, tu, uniform_dt, |_, _, _| Acceleration::new(0.0));
        xu = step.0;
        vu = step.1;
        tu = Time::new(tu.value() + uniform_dt.value());
        max_momentum_drift = max_momentum_drift
            .max((momentum(mass, vu).value() - momentum(mass, v_uniform).value()).abs());
    }
    let expected_uniform_x = x0.value() + v_uniform.value() * uniform_time.value();
    let uniform_x_error = (xu.value() - expected_uniform_x).abs();

    // Viscous decay under linear drag.
    let gamma = damping / mass.value();
    let v_damped0 = Velocity::new(2.0);
    let damped_time = Time::new(1.0);
    let damped_steps = 10_000usize;
    let damped_dt = Time::new(damped_time.value() / damped_steps as f64);
    let mut xd = x0;
    let mut vd = v_damped0;
    let mut td = Time::new(0.0);
    let mut damped_series = vec![(0.0, vd.value())];
    for i in 1..=damped_steps {
        let step = velocity_verlet_step(xd, vd, td, damped_dt, |_, vel, _| {
            Acceleration::new(-gamma * vel.value())
        });
        xd = step.0;
        vd = step.1;
        td = Time::new(td.value() + damped_dt.value());
        if i % 100 == 0 {
            damped_series.push((td.value(), vd.value()));
        }
    }
    let expected_damped_v = v_damped0.value() * (-gamma * damped_time.value()).exp();

    // Convergence order for a time-dependent acceleration a(t) = A cos(ω t).
    let simulate_driven = |n: usize| -> f64 {
        let amplitude = 1.0_f64;
        let omega = 2.0_f64;
        let duration = 1.0_f64;
        let h = duration / n as f64;
        let mut xs = 0.0_f64;
        let mut vs = 0.5_f64;
        let mut ts = 0.0_f64;
        for _ in 0..n {
            let (xn, vn) = velocity_verlet_step(
                Length::new(xs),
                Velocity::new(vs),
                Time::new(ts),
                Time::new(h),
                |_, _, time| Acceleration::new(amplitude * (omega * time.value()).cos()),
            );
            xs = xn.value();
            vs = vn.value();
            ts += h;
        }
        let exact = xs_exact_driven(0.5, amplitude, omega, duration);
        let _ = vs;
        (xs - exact).abs()
    };
    let error_500 = simulate_driven(500);
    let error_1000 = simulate_driven(1000);
    let observed_order = if error_500 > 0.0 && error_1000 > 0.0 {
        (error_500 / error_1000).log2()
    } else {
        0.0
    };

    let (x_lo, x_hi) = padded_range(position_series.iter().map(|s| s.1));
    let image = curve_image(
        "translation_trajectory",
        format!(
            "位置 x の時間変化（診断図）: 横軸 t (s, 0..{:.2}), 縦軸 x (m, {:.3}..{:.3}), 線の強度 0..1",
            total_time.value(),
            x_lo,
            x_hi
        ),
        128,
        64,
        (0.0, total_time.value()),
        (x_lo, x_hi),
        &[&position_series],
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new("position_time", "time (s)", "position (m)", position_series),
            Series::new(
                "velocity_time",
                "time (s)",
                "velocity (m s^-1)",
                velocity_series,
            ),
            Series::new(
                "damped_velocity",
                "time (s)",
                "velocity (m s^-1)",
                damped_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "constant-acceleration position at t = 2 s (m)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "x = x0 + v0 t + 1/2 (F/m) t^2; velocity Verlet is exact for constant acceleration",
                ),
                x.value(),
                expected_x,
                1e-12,
            ),
            Check::relative(
                "constant-acceleration velocity at t = 2 s (m s^-1)",
                &[terms[0], terms[1]],
                (
                    Evidence::Analytic,
                    "v = v0 + (F/m) t; velocity Verlet is exact for constant acceleration",
                ),
                v.value(),
                expected_v,
                1e-12,
            ),
            Check::relative(
                "impulse-momentum change F t (kg m s^-1)",
                &[terms[0], terms[3]],
                (
                    Evidence::Analytic,
                    "p(t) - p(0) = integral F dt = F t for constant force",
                ),
                final_momentum - initial_momentum,
                impulse,
                1e-12,
            ),
            Check::absolute(
                "inertial momentum drift (kg m s^-1)",
                &[terms[3]],
                (
                    Evidence::Invariant,
                    "momentum is constant when the net force is zero",
                ),
                max_momentum_drift,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "uniform-motion position error x - (x0 + v t) (m)",
                &[terms[2]],
                (
                    Evidence::Analytic,
                    "x(t) = x0 + v t for zero net force; absolute error",
                ),
                uniform_x_error,
                0.0,
                1e-12,
            ),
            Check::relative(
                "viscous-decay velocity at t = 1 s (m s^-1)",
                &[terms[1]],
                (
                    Evidence::Analytic,
                    "v(t) = v0 exp(-(c/m) t) for a = -(c/m) v",
                ),
                vd.value(),
                expected_damped_v,
                1e-6,
            ),
            Check::absolute(
                "time-dependent acceleration: velocity-Verlet convergence order",
                &[terms[0], terms[1]],
                (
                    Evidence::Convergence,
                    "observed order log2(e(h)/e(h/2)) for a(t) = A cos(omega t) against the analytic integral",
                ),
                observed_order,
                2.0,
                0.25,
            ),
        ],
        ..LabOutput::default()
    })
}

fn xs_exact_driven(v0: f64, amplitude: f64, omega: f64, t: f64) -> f64 {
    v0 * t + amplitude / (omega * omega) * (1.0 - (omega * t).cos())
}

// ---------------------------------------------------------------------------
// Relative motion
// ---------------------------------------------------------------------------

fn relative(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = ["PH-03-013"];
    let frame_speed = p.si_value("mech.kinematics.relative.frame_speed")?;
    let rotation_rate = p.si_value("mech.kinematics.relative.rotation_rate")?;
    let c = p.si_value("const.c")?;

    // Galilean invariance: integrate the same constant acceleration in the lab and
    // in a frame moving at frame_speed; the two solutions must differ by -V t.
    let a_x = AccelerateScene::new(1.5);
    let x0 = 0.0;
    let v0 = 2.0;
    let duration = 1.0;
    let steps = 1000usize;
    let dt = duration / steps as f64;
    let mut xl = x0;
    let mut vl = v0;
    let mut xf = x0;
    let mut vf = v0 - frame_speed;
    let mut t = 0.0;
    let mut frame_positions = vec![(0.0, xf)];
    let mut max_invariance_error = 0.0_f64;
    for i in 1..=steps {
        let lab_step = velocity_verlet_step(
            Length::new(xl),
            Velocity::new(vl),
            Time::new(t),
            Time::new(dt),
            |_, _, _| a_x.accel(),
        );
        let frame_step = velocity_verlet_step(
            Length::new(xf),
            Velocity::new(vf),
            Time::new(t),
            Time::new(dt),
            |_, _, _| a_x.accel(),
        );
        xl = lab_step.0.value();
        vl = lab_step.1.value();
        xf = frame_step.0.value();
        vf = frame_step.1.value();
        t += dt;
        let err = (xf - (xl - frame_speed * t)).abs();
        max_invariance_error = max_invariance_error.max(err);
        if i % 50 == 0 {
            frame_positions.push((t, xf));
        }
    }
    let inertial = Length::new(0.3);
    let v_inertial = Velocity::new(1.2);
    let a_inertial = Acceleration::new(0.7);
    let frame_origin = [Length::new(0.0), Length::new(0.0), Length::new(0.0)];
    let frame_velocity = [
        Velocity::new(frame_speed),
        Velocity::new(0.0),
        Velocity::new(0.0),
    ];
    let (_, _, transformed_accel) = galilean_transform(
        [inertial, Length::new(0.0), Length::new(0.0)],
        [v_inertial, Velocity::new(0.0), Velocity::new(0.0)],
        [a_inertial, Acceleration::new(0.0), Acceleration::new(0.0)],
        frame_origin,
        frame_velocity,
        Time::new(t),
    );
    let acceleration_invariance = (transformed_accel[0].value() - a_inertial.value()).abs();

    // Rotating frame apparent acceleration.
    let omega_z = rotation_rate;
    let omega = [
        AngularVelocity::new(0.0),
        AngularVelocity::new(0.0),
        AngularVelocity::new(omega_z),
    ];
    let radius = 1.5_f64;
    let a_rest = rotating_apparent_acceleration(
        [Length::new(radius), Length::new(0.0), Length::new(0.0)],
        [Velocity::new(0.0), Velocity::new(0.0), Velocity::new(0.0)],
        omega,
    );
    let centrifugal_expected = omega_z * omega_z * radius;
    let centrifugal_err =
        (a_rest[0].value() - centrifugal_expected).abs() / centrifugal_expected.abs().max(1.0);

    let v_tangent = 1.2_f64;
    let a_coriolis = rotating_apparent_acceleration(
        [Length::new(0.0), Length::new(0.0), Length::new(0.0)],
        [
            Velocity::new(v_tangent),
            Velocity::new(0.0),
            Velocity::new(0.0),
        ],
        omega,
    );
    let coriolis_expected = 2.0 * omega_z * v_tangent;
    let coriolis_err =
        (a_coriolis[1].value().abs() - coriolis_expected).abs() / coriolis_expected.abs().max(1.0);

    let v_rot = [
        Velocity::new(0.0),
        Velocity::new(-omega_z * radius),
        Velocity::new(0.0),
    ];
    let a_inertial_rest = rotating_apparent_acceleration(
        [Length::new(radius), Length::new(0.0), Length::new(0.0)],
        v_rot,
        omega,
    );
    let inertial_expected = -omega_z * omega_z * radius;
    let inertial_rest_err =
        (a_inertial_rest[0].value() - inertial_expected).abs() / inertial_expected.abs().max(1.0);

    let mut rotating_series = Vec::new();
    for i in 0..=10 {
        let r = 0.2 + 0.18 * i as f64;
        rotating_series.push((r, omega_z * omega_z * r));
    }

    // Lorentz boost and the mass-shell invariant.
    let mass_scene = 1.0_f64;
    let beta = 0.5_f64;
    let v_particle = beta * c;
    let gamma0 = 1.0 / (1.0 - beta * beta).sqrt();
    let e0 = gamma0 * mass_scene * c * c;
    let p0 = gamma0 * mass_scene * v_particle;
    let boost = 0.25 * c;
    let (e1, p1) = lorentz_boost(
        Energy::new(e0),
        Momentum::new(p0),
        Velocity::new(boost),
        Velocity::new(c),
    )
    .map_err(lab_err)?;
    let rest = rest_energy(e1, p1, Velocity::new(c)).map_err(lab_err)?;
    let expected_rest = mass_scene * c * c;
    let (e_return, _) =
        lorentz_boost(e1, p1, Velocity::new(-boost), Velocity::new(c)).map_err(lab_err)?;
    let roundtrip_error = (e_return.value() - e0).abs() / e0;
    let mut lorentz_series = Vec::new();
    for k in -2..=2 {
        let eta = 0.25 * k as f64;
        let (ek, _) = lorentz_boost(
            Energy::new(e0),
            Momentum::new(p0),
            Velocity::new(eta * c),
            Velocity::new(c),
        )
        .map_err(lab_err)?;
        lorentz_series.push((eta, ek.value()));
    }

    // Diagnostic picture of the rotating-frame apparent acceleration magnitude.
    let grid = 64usize;
    let mut field = vec![0.0_f64; grid * grid];
    for iy in 0..grid {
        for ix in 0..grid {
            let x = -2.0 + 4.0 * ix as f64 / (grid - 1) as f64;
            let y = 2.0 - 4.0 * iy as f64 / (grid - 1) as f64;
            let a = rotating_apparent_acceleration(
                [Length::new(x), Length::new(y), Length::new(0.0)],
                [Velocity::new(0.0), Velocity::new(0.0), Velocity::new(0.0)],
                omega,
            );
            field[iy * grid + ix] = (a[0].value().powi(2) + a[1].value().powi(2)).sqrt();
        }
    }
    let rotating_image = LabImage::false_color(
        "rotating_apparent_acceleration",
        rotating_caption(omega_z),
        grid,
        grid,
        &field,
        (0.0, 30.0),
    )?;

    let (t_lo, t_hi) = (0.0, duration);
    let (x_lo, x_hi) = padded_range(frame_positions.iter().map(|s| s.1));
    let frame_image = curve_image(
        "galilean_frame_position",
        format!(
            "移動座標系から見た位置 x' (m) の時間変化（診断図）: 横軸 t (s, {:.2}..{:.2}), 縦軸 x' (m, {:.3}..{:.3}), 線の強度 0..1",
            t_lo, t_hi, x_lo, x_hi
        ),
        128,
        64,
        (t_lo, t_hi),
        (x_lo, x_hi),
        &[&frame_positions],
    )?;

    Ok(LabOutput {
        images: vec![rotating_image, frame_image],
        series: vec![
            Series::new(
                "galilean_frame_position",
                "time (s)",
                "frame position (m)",
                frame_positions,
            ),
            Series::new(
                "rotating_apparent_acceleration",
                "radius (m)",
                "apparent acceleration (m s^-2)",
                rotating_series,
            ),
            Series::new("lorentz_energy", "boost / c", "energy (J)", lorentz_series),
        ],
        checks: vec![
            Check::absolute(
                "Galilean invariance: max |x' - (x - V t)| (m)",
                &[term[0]],
                (
                    Evidence::Invariant,
                    "both frames integrate the same acceleration; their positions differ by -V t",
                ),
                max_invariance_error,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "Galilean acceleration difference (m s^-2)",
                &[term[0]],
                (
                    Evidence::Invariant,
                    "a' = a under a constant-velocity frame transformation",
                ),
                acceleration_invariance,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "rotating frame centrifugal acceleration relative error",
                &[term[0]],
                (
                    Evidence::Analytic,
                    "a_app = -Omega x (Omega x r) = +Omega^2 r for a body at rest in the rotating frame",
                ),
                centrifugal_err,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "rotating frame Coriolis acceleration relative error",
                &[term[0]],
                (
                    Evidence::Analytic,
                    "-2 Omega x v has magnitude 2 Omega v for perpendicular r = 0, v",
                ),
                coriolis_err,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "rotating frame inertial-rest acceleration relative error",
                &[term[0]],
                (
                    Evidence::Analytic,
                    "for v_rot = -Omega x r the Coriolis and centrifugal terms give -Omega^2 r",
                ),
                inertial_rest_err,
                0.0,
                1e-12,
            ),
            Check::relative(
                "Lorentz rest-energy invariant sqrt(E'^2 - (p' c)^2) (J)",
                &[term[0]],
                (
                    Evidence::Invariant,
                    "E^2 - (p c)^2 = (m c^2)^2 is Lorentz invariant",
                ),
                rest.value(),
                expected_rest,
                1e-12,
            ),
            Check::absolute(
                "Lorentz inverse-boost round-trip energy relative error",
                &[term[0]],
                (
                    Evidence::Invariant,
                    "boosting by +V then -V must restore the original energy",
                ),
                roundtrip_error,
                0.0,
                1e-12,
            ),
        ],
        ..LabOutput::default()
    })
}

struct AccelerateScene {
    a: f64,
}

impl AccelerateScene {
    fn new(a: f64) -> Self {
        Self { a }
    }

    fn accel(&self) -> Acceleration {
        Acceleration::new(self.a)
    }
}

fn rotating_caption(omega_z: f64) -> String {
    format!(
        "回転系のみかけの加速度の大きさ |a_app| (m s^-2): xy 平面 x, y = -2..2 m、omega = {:.2} rad s^-1、色は 0..30 m s^-2 を線形に写像",
        omega_z
    )
}

// ---------------------------------------------------------------------------
// Orbit
// ---------------------------------------------------------------------------

fn orbit(p: &ParamSet) -> Result<LabOutput, LabError> {
    let term = ["PH-03-007"];
    let gm = GravitationalParameter::new(p.si_value("astro.sun.gm")?);
    let a = Length::new(p.si_value("astro.earth.semi_major_axis")?);
    let e = p.si_value("astro.earth.eccentricity")?;
    if !(0.0..0.95).contains(&e) {
        return Err(LabError(format!("eccentricity {e} out of range")));
    }
    let av = a.value();
    let gmv = gm.value();
    let rp = av * (1.0 - e);
    let vp = (gmv * (1.0 + e) / (av * (1.0 - e))).sqrt();
    let period = orbital_period(a, gm).map_err(lab_err)?;
    let period_expected = TAU * (av * av * av / gmv).sqrt();
    let initial = OrbitState {
        position: [Length::new(rp), Length::new(0.0)],
        velocity: [Velocity::new(0.0), Velocity::new(vp)],
    };
    let l0 = specific_angular_momentum(initial).value();
    let energy0 = specific_energy(initial, gm).map_err(lab_err)?.value();

    let steps_per_period = 4000usize;
    let dt = Time::new(period.value() / steps_per_period as f64);
    let total_steps = steps_per_period + steps_per_period / 4;
    let mut state = initial;
    let mut path = vec![(state.position[0].value(), state.position[1].value())];
    let mut max_l_drift = 0.0_f64;
    let mut max_e_drift = 0.0_f64;
    let mut half_state = None;
    let mut measured_period = None;
    let mut previous_y = state.position[1].value();
    let mut previous_t = 0.0_f64;
    for i in 1..=total_steps {
        state = leapfrog_step(state, gm, dt).map_err(lab_err)?;
        let t = i as f64 * dt.value();
        let l = specific_angular_momentum(state).value();
        max_l_drift = max_l_drift.max((l - l0).abs() / l0.abs());
        let en = specific_energy(state, gm).map_err(lab_err)?.value();
        max_e_drift = max_e_drift.max((en - energy0).abs() / energy0.abs());
        let y = state.position[1].value();
        if i > steps_per_period / 4 && measured_period.is_none() && previous_y <= 0.0 && y > 0.0 {
            let frac = (-previous_y) / (y - previous_y);
            measured_period = Some(previous_t + frac * dt.value());
        }
        previous_y = y;
        previous_t = t;
        if i == steps_per_period / 2 {
            half_state = Some(state);
        }
        if i % 40 == 0 {
            path.push((state.position[0].value(), state.position[1].value()));
        }
    }

    let half = half_state.ok_or_else(|| LabError("no half-period state".into()))?;
    let expected_half_x = -av * (1.0 + e);
    let half_position_error = ((half.position[0].value() - expected_half_x).powi(2)
        + half.position[1].value().powi(2))
    .sqrt()
        / av;
    let expected_half_vy = -(gmv * (1.0 - e) / (av * (1.0 + e))).sqrt();
    let half_velocity_error = ((half.velocity[0].value()).powi(2)
        + (half.velocity[1].value() - expected_half_vy).powi(2))
    .sqrt()
        / expected_half_vy.abs();
    let measured_period = measured_period.ok_or_else(|| LabError("no period crossing".into()))?;
    let period_error = (measured_period - period_expected).abs() / period_expected;

    let half_error_for = |n: usize| -> f64 {
        let h = period.value() / (2.0 * n as f64);
        let mut s = initial;
        let h_time = Time::new(h);
        for _ in 0..n {
            s = match leapfrog_step(s, gm, h_time) {
                Ok(v) => v,
                Err(_) => return f64::NAN,
            };
        }
        ((s.position[0].value() - expected_half_x).powi(2) + s.position[1].value().powi(2)).sqrt()
            / av
    };
    let err_1000 = half_error_for(1000);
    let err_2000 = half_error_for(2000);
    let observed_order = if err_1000 > 0.0 && err_2000 > 0.0 {
        (err_1000 / err_2000).log2()
    } else {
        0.0
    };

    let (x_lo, x_hi) = padded_range(path.iter().map(|p| p.0));
    let (y_lo, y_hi) = padded_range(path.iter().map(|p| p.1));
    let image = curve_image(
        "orbit_path",
        format!(
            "ケプラー軌道の跡（診断図）: x (m) {:.3e}..{:.3e}, y (m) {:.3e}..{:.3e}, 線の強度 0..1",
            x_lo, x_hi, y_lo, y_hi
        ),
        128,
        128,
        (x_lo, x_hi),
        (y_lo, y_hi),
        &[&path],
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![Series::new("orbit_path", "x (m)", "y (m)", path)],
        checks: vec![
            Check::absolute(
                "leapfrog position error at half period / a",
                &[term[0]],
                (
                    Evidence::Analytic,
                    "at t = T/2 the eccentric anomaly is E = pi, so x = -a (1 + e), y = 0",
                ),
                half_position_error,
                0.0,
                1e-4,
            ),
            Check::absolute(
                "leapfrog velocity error at half period / v_apoapsis",
                &[term[0]],
                (
                    Evidence::Analytic,
                    "at apoapsis v = (0, -sqrt(GM (1 - e) / (a (1 + e))))",
                ),
                half_velocity_error,
                0.0,
                1e-4,
            ),
            Check::absolute(
                "measured orbital period relative error",
                &[term[0]],
                (
                    Evidence::Analytic,
                    "T = 2 pi sqrt(a^3 / GM); measured from the upward y crossing",
                ),
                period_error,
                0.0,
                1e-4,
            ),
            Check::absolute(
                "max relative specific angular momentum drift",
                &[term[0]],
                (
                    Evidence::Invariant,
                    "a central force gives zero torque; kick-drift-kick leapfrog conserves r x v",
                ),
                max_l_drift,
                0.0,
                1e-10,
            ),
            Check::absolute(
                "max relative specific energy drift",
                &[term[0]],
                (
                    Evidence::Invariant,
                    "specific energy 1/2 v^2 - GM/r is conserved by the exact orbit",
                ),
                max_e_drift,
                0.0,
                1e-4,
            ),
            Check::absolute(
                "leapfrog position-error convergence order",
                &[term[0]],
                (
                    Evidence::Convergence,
                    "observed order log2(e(N)/e(2N)) of the leapfrog position error at half period",
                ),
                observed_order,
                2.0,
                0.35,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Centre of mass and constrained motion
// ---------------------------------------------------------------------------

fn constraints(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms = ["PH-03-012", "PH-03-014"];
    let mass_a = Mass::new(p.si_value("mech.kinematics.constraints.mass_a")?);
    let mass_b = Mass::new(p.si_value("mech.kinematics.constraints.mass_b")?);
    let incline_angle =
        Dimensionless::new(p.si_value("mech.kinematics.constraints.incline_angle")?);
    let gravity = Acceleration::new(p.si_value("env.planet.surface_gravity")?);

    let a0 = PointMass2 {
        mass: mass_a,
        position: [Length::new(-0.5), Length::new(1.0)],
        velocity: [Velocity::new(1.0), Velocity::new(3.0)],
    };
    let b0 = PointMass2 {
        mass: mass_b,
        position: [Length::new(0.5), Length::new(1.0)],
        velocity: [Velocity::new(3.0), Velocity::new(-1.0)],
    };
    let total_mass = mass_a.value() + mass_b.value();
    let r0_x = (mass_a.value() * a0.position[0].value() + mass_b.value() * b0.position[0].value())
        / total_mass;
    let r0_y = (mass_a.value() * a0.position[1].value() + mass_b.value() * b0.position[1].value())
        / total_mass;
    let v0_x = (mass_a.value() * a0.velocity[0].value() + mass_b.value() * b0.velocity[0].value())
        / total_mass;
    let v0_y = (mass_a.value() * a0.velocity[1].value() + mass_b.value() * b0.velocity[1].value())
        / total_mass;
    let gravity_vec = [Acceleration::new(0.0), Acceleration::new(-gravity.value())];
    let stiffness = Stiffness::new(10.0);
    let rest_length = Length::new(1.0);
    let duration = Time::new(1.5);
    let steps = 1500usize;
    let dt = Time::new(duration.value() / steps as f64);
    let mut a = a0;
    let mut b = b0;
    let mut com_path = vec![(r0_x, r0_y)];
    let p0 = total_momentum(&[a0, b0]).map_err(lab_err)?;
    let mut t = Time::new(0.0);
    for i in 1..=steps {
        let (an, bn) =
            pair_spring_step(a, b, stiffness, rest_length, gravity_vec, dt).map_err(lab_err)?;
        a = an;
        b = bn;
        t = Time::new(t.value() + dt.value());
        if i % 25 == 0 {
            let (r, _) = center_of_mass(&[a, b]).map_err(lab_err)?;
            com_path.push((r[0].value(), r[1].value()));
        }
    }
    let (com, com_v) = center_of_mass(&[a, b]).map_err(lab_err)?;
    let p1 = total_momentum(&[a, b]).map_err(lab_err)?;
    let t_final = duration.value();
    let expected_com_x = r0_x + v0_x * t_final;
    let expected_com_y = r0_y + v0_y * t_final - 0.5 * gravity.value() * t_final * t_final;
    let expected_com_vx = v0_x;
    let expected_com_vy = v0_y - gravity.value() * t_final;
    let com_pos_error = ((com[0].value() - expected_com_x).powi(2)
        + (com[1].value() - expected_com_y).powi(2))
    .sqrt();
    let com_vel_error = ((com_v[0].value() - expected_com_vx).powi(2)
        + (com_v[1].value() - expected_com_vy).powi(2))
    .sqrt();
    let impulse_y = p1[1].value() - p0[1].value();
    let expected_impulse_y = -total_mass * gravity.value() * t_final;
    let impulse_x = p1[0].value() - p0[0].value();

    // Constrained incline by projection.
    let mut state = InclineState {
        mass: mass_a,
        position: [Length::new(0.0), Length::new(0.0)],
        velocity: [Velocity::new(0.0), Velocity::new(0.0)],
    };
    let normal = [incline_angle.value().sin(), incline_angle.value().cos()];
    let tangent = [incline_angle.value().cos(), -incline_angle.value().sin()];
    let incline_steps = 1000usize;
    let incline_dt = Time::new(1e-3);
    let mut max_violation = 0.0_f64;
    let mut total_constraint_work = 0.0_f64;
    let mut max_force_rel_error = 0.0_f64;
    let mut incline_series = vec![(0.0, 0.0)];
    let mut ti = 0.0_f64;
    for i in 1..=incline_steps {
        let out =
            incline_project_step(state, gravity, incline_angle, incline_dt).map_err(lab_err)?;
        state = out.state;
        ti += incline_dt.value();
        let violation =
            (state.position[0].value() * normal[0] + state.position[1].value() * normal[1]).abs();
        max_violation = max_violation.max(violation);
        total_constraint_work += out.constraint_work.value();
        let force = force_from_impulse(out.constraint_impulse, incline_dt).map_err(lab_err)?;
        let fmag = (force[0].value().powi(2) + force[1].value().powi(2)).sqrt();
        let expected_force = mass_a.value() * gravity.value() * incline_angle.value().cos();
        max_force_rel_error =
            max_force_rel_error.max((fmag - expected_force).abs() / expected_force);
        if i % 20 == 0 {
            let speed =
                state.velocity[0].value() * tangent[0] + state.velocity[1].value() * tangent[1];
            incline_series.push((ti, speed));
        }
    }
    let speed_end = state.velocity[0].value() * tangent[0] + state.velocity[1].value() * tangent[1];
    let measured_accel = speed_end / (incline_steps as f64 * incline_dt.value());
    let expected_accel = gravity.value() * incline_angle.value().sin();

    let (cx_lo, cx_hi) = padded_range(com_path.iter().map(|p| p.0));
    let (cy_lo, cy_hi) = padded_range(com_path.iter().map(|p| p.1));
    let com_image = curve_image(
        "center_of_mass_path",
        format!(
            "二体の重心の軌跡（診断図）: x (m) {:.3}..{:.3}, y (m) {:.3}..{:.3}, 線の強度 0..1",
            cx_lo, cx_hi, cy_lo, cy_hi
        ),
        128,
        128,
        (cx_lo, cx_hi),
        (cy_lo, cy_hi),
        &[&com_path],
    )?;

    Ok(LabOutput {
        images: vec![com_image],
        series: vec![
            Series::new("center_of_mass_path", "x (m)", "y (m)", com_path),
            Series::new(
                "incline_speed_time",
                "time (s)",
                "speed along incline (m s^-1)",
                incline_series,
            ),
        ],
        checks: vec![
            Check::absolute(
                "centre-of-mass position error at t = 1.5 s (m)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "M R'' = M g with internal spring forces cancelling; R(t) = R0 + V0 t + 1/2 g t^2",
                ),
                com_pos_error,
                0.0,
                1e-9,
            ),
            Check::absolute(
                "centre-of-mass velocity error at t = 1.5 s (m s^-1)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "V(t) = V0 + g t; internal forces cannot change the total momentum",
                ),
                com_vel_error,
                0.0,
                1e-9,
            ),
            Check::relative(
                "external impulse = total momentum change F_ext t (kg m s^-1)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "total momentum change equals the external impulse M g t",
                ),
                impulse_y,
                expected_impulse_y,
                1e-9,
            ),
            Check::absolute(
                "horizontal momentum transfer by internal spring (kg m s^-1)",
                &[terms[0]],
                (
                    Evidence::Invariant,
                    "internal equal-and-opposite forces leave total x-momentum unchanged",
                ),
                impulse_x,
                0.0,
                1e-9,
            ),
            Check::relative(
                "incline acceleration g sin(theta) (m s^-2)",
                &[terms[1]],
                (
                    Evidence::Analytic,
                    "a = g sin(theta) along a frictionless incline; measured from projected velocities",
                ),
                measured_accel,
                expected_accel,
                1e-10,
            ),
            Check::absolute(
                "maximum incline constraint violation |r . n| (m)",
                &[terms[1]],
                (
                    Evidence::Invariant,
                    "g(q) = 0: projected positions stay on the incline line",
                ),
                max_violation,
                0.0,
                1e-12,
            ),
            Check::absolute(
                "net work by the normal constraint force (J)",
                &[terms[1]],
                (
                    Evidence::Invariant,
                    "an ideal normal constraint force is perpendicular to the displacement and does no work",
                ),
                total_constraint_work.abs(),
                0.0,
                1e-10,
            ),
            Check::absolute(
                "normal constraint force magnitude relative error",
                &[terms[1]],
                (
                    Evidence::Analytic,
                    "a frictionless incline supports the particle with N = m g cos(theta)",
                ),
                max_force_rel_error,
                0.0,
                1e-9,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Work and mechanical energy
// ---------------------------------------------------------------------------

fn energy(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms = ["PH-03-034", "PH-03-035"];
    let mass = Mass::new(p.si_value("mech.kinematics.energy.mass")?);
    let stiffness = Stiffness::new(p.si_value("mech.kinematics.energy.stiffness")?);
    let damping = DampingCoefficient::new(p.si_value("mech.kinematics.energy.damping")?);
    let gravity = Acceleration::new(p.si_value("env.planet.surface_gravity")?);
    let m = mass.value();
    let k = stiffness.value();
    let c = damping.value();
    let g = gravity.value();

    // Work: constant force along a line, spring and gravity.
    let force_const = Force::new(5.0);
    let distance = Length::new(2.0);
    let angle = Dimensionless::new(FRAC_PI_3);
    let work_const = work_trapezoid(
        |_| Force::new(force_const.value() * angle.value().cos()),
        Length::new(0.0),
        distance,
        100,
    )
    .map_err(lab_err)?
    .value();
    let expected_const = force_const.value() * distance.value() * angle.value().cos();

    let amplitude = Length::new(0.2);
    let work_spring = work_trapezoid(
        |x| spring_force(stiffness, x),
        Length::new(0.0),
        amplitude,
        1000,
    )
    .map_err(lab_err)?
    .value();
    let expected_spring = 0.5 * k * amplitude.value() * amplitude.value();

    let height = Length::new(0.5);
    let weight = Force::new(m * g);
    let work_gravity = work_trapezoid(|_| weight, Length::new(0.0), height, 10)
        .map_err(lab_err)?
        .value();
    let expected_gravity = m * g * height.value();

    // Trapezoid convergence for a nonlinear force F = k x (1 + (x/A)^2).
    let a_val = amplitude.value();
    let nonlinear = |x: Length| {
        let xv = x.value();
        Force::new(k * xv * (1.0 + (xv / a_val).powi(2)))
    };
    let expected_nonlinear = 0.75 * k * a_val * a_val;
    let err_100 = (work_trapezoid(nonlinear, Length::new(0.0), amplitude, 100)
        .map_err(lab_err)?
        .value()
        - expected_nonlinear)
        .abs();
    let err_200 = (work_trapezoid(nonlinear, Length::new(0.0), amplitude, 200)
        .map_err(lab_err)?
        .value()
        - expected_nonlinear)
        .abs();
    let work_order = if err_100 > 0.0 && err_200 > 0.0 {
        (err_100 / err_200).log2()
    } else {
        0.0
    };

    // Undamped spring-mass energy conservation.
    let spring = SpringMass { mass, stiffness };
    let steps_per_period = 800usize;
    let periods = 10usize;
    let total_steps = steps_per_period * periods;
    let dt_spring = Time::new(TAU / (k / m).sqrt() / steps_per_period as f64);
    let mut x = amplitude;
    let mut v = Velocity::new(0.0);
    let energy0 = 0.5 * k * amplitude.value() * amplitude.value();
    let mut max_energy_drift = 0.0_f64;
    let mut max_speed = 0.0_f64;
    let mut spring_energy_series = vec![(0.0, energy0)];
    let mut t = 0.0_f64;
    let mut prev_x = amplitude.value();
    let mut prev_t = 0.0_f64;
    let mut negative_zero_crossing = None;
    let mut positive_zero_crossing = None;
    for i in 1..=total_steps {
        let (xn, vn) = spring.verlet_step(x, v, dt_spring);
        x = xn;
        v = vn;
        t += dt_spring.value();
        let xv = x.value();
        if negative_zero_crossing.is_none() && prev_x > 0.0 && xv <= 0.0 {
            let frac = prev_x / (prev_x - xv);
            negative_zero_crossing = Some(prev_t + frac * dt_spring.value());
        } else if negative_zero_crossing.is_some()
            && positive_zero_crossing.is_none()
            && prev_x <= 0.0
            && xv > 0.0
        {
            let frac = (-prev_x) / (xv - prev_x);
            positive_zero_crossing = Some(prev_t + frac * dt_spring.value());
        }
        prev_x = xv;
        prev_t = t;
        let ee = 0.5 * m * v.value() * v.value() + 0.5 * k * x.value() * x.value();
        max_energy_drift = max_energy_drift.max((ee - energy0).abs() / energy0);
        max_speed = max_speed.max(v.value().abs());
        if i % 40 == 0 {
            spring_energy_series.push((t, ee));
        }
    }
    let expected_max_speed = amplitude.value() * (k / m).sqrt();
    let measured_period = match (negative_zero_crossing, positive_zero_crossing) {
        (Some(t_neg), Some(t_pos)) => 2.0 * (t_pos - t_neg),
        _ => return Err(LabError("no oscillator period crossing".into())),
    };
    let expected_period = TAU * (m / k).sqrt();

    // Damped spring-mass: E(t) + Q(t) = E(0).
    let damped = DampedSpring {
        mass,
        stiffness,
        damping,
    };
    let damped_periods = 5usize;
    let damped_steps = steps_per_period * damped_periods;
    let dt_damped = Time::new(TAU / (k / m).sqrt() / steps_per_period as f64);
    let mut xd = amplitude;
    let mut vd = Velocity::new(0.0);
    let mut q = 0.0_f64;
    let mut max_budget_drift = 0.0_f64;
    let mut damped_series = vec![(0.0, 1.0)];
    let mut td = 0.0_f64;
    for i in 1..=damped_steps {
        let (xn, vn) = damped.step(xd, vd, dt_damped);
        let p0 = c * vd.value() * vd.value();
        let p1 = c * vn.value() * vn.value();
        q += 0.5 * (p0 + p1) * dt_damped.value();
        xd = xn;
        vd = vn;
        td += dt_damped.value();
        let e_now = 0.5 * m * vd.value() * vd.value() + 0.5 * k * xd.value() * xd.value();
        let budget = (e_now + q - energy0).abs() / energy0;
        max_budget_drift = max_budget_drift.max(budget);
        if i % 40 == 0 {
            damped_series.push((td, (e_now + q) / energy0));
        }
    }

    let mut gravity_series = Vec::new();
    for i in 0..=10 {
        let h = 0.1 * i as f64;
        gravity_series.push((h, m * g * h));
    }

    let (t_lo, t_hi) = (0.0, t);
    let (e_lo, e_hi) = padded_range(spring_energy_series.iter().map(|s| s.1));
    let energy_image = curve_image(
        "spring_energy_time",
        format!(
            "ばね振り子の力学的エネルギー（診断図）: 横軸 t (s, 0..{:.3}), 縦軸 E (J, {:.4}..{:.4}), 線の強度 0..1",
            t_hi, e_lo, e_hi
        ),
        128,
        64,
        (t_lo, t_hi),
        (e_lo, e_hi),
        &[&spring_energy_series],
    )?;

    Ok(LabOutput {
        images: vec![energy_image],
        series: vec![
            Series::new(
                "spring_energy_time",
                "time (s)",
                "mechanical energy (J)",
                spring_energy_series,
            ),
            Series::new(
                "damped_energy_budget",
                "time (s)",
                "E + Q / E0 (1)",
                damped_series,
            ),
            Series::new(
                "gravity_work_curve",
                "height (m)",
                "work against weight (J)",
                gravity_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "constant force work F d cos(theta) (J)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "line integral of a constant force component F cos(theta) over distance d; trapezoid is exact",
                ),
                work_const,
                expected_const,
                1e-12,
            ),
            Check::relative(
                "work by the restoring spring force -1/2 k x^2 (J)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "integral of the linear restoring force -k x from 0 to x is -1/2 k x^2; trapezoid is exact",
                ),
                work_spring,
                -expected_spring,
                1e-12,
            ),
            Check::relative(
                "gravitational work m g h (J)",
                &[terms[0], terms[1]],
                (
                    Evidence::Analytic,
                    "lifting work against constant weight m g through height h",
                ),
                work_gravity,
                expected_gravity,
                1e-12,
            ),
            Check::absolute(
                "trapezoid work convergence order",
                &[terms[0]],
                (
                    Evidence::Convergence,
                    "observed order log2(e(N)/e(2N)) for the integral of k x (1 + (x/A)^2), analytic value 3/4 k A^2",
                ),
                work_order,
                2.0,
                0.25,
            ),
            Check::absolute(
                "max relative spring-mass energy drift",
                &[terms[1]],
                (
                    Evidence::Invariant,
                    "E = 1/2 m v^2 + 1/2 k x^2 is conserved by the exact oscillator; velocity Verlet keeps it bounded",
                ),
                max_energy_drift,
                0.0,
                1e-4,
            ),
            Check::relative(
                "spring-mass maximum speed A sqrt(k/m) (m s^-1)",
                &[terms[1]],
                (
                    Evidence::Analytic,
                    "the amplitude A converts fully to kinetic energy at the centre: 1/2 m v_max^2 = 1/2 k A^2",
                ),
                max_speed,
                expected_max_speed,
                1e-3,
            ),
            Check::absolute(
                "damped spring energy budget |E + Q - E0| / E0",
                &[terms[1]],
                (
                    Evidence::Invariant,
                    "dissipated heat Q = integral c v^2 dt plus remaining mechanical energy equals the initial energy",
                ),
                max_budget_drift,
                0.0,
                1e-3,
            ),
            Check::relative(
                "spring-mass period 2 pi sqrt(m/k) (s)",
                &[terms[1]],
                (
                    Evidence::Analytic,
                    "the distance between the first downward and upward zero crossings is half the period 2 pi sqrt(m/k)",
                ),
                measured_period,
                expected_period,
                1e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Impulse and impact
// ---------------------------------------------------------------------------

fn impulse(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms = ["PH-03-040", "PH-03-041"];
    let mass_a = Mass::new(p.si_value("mech.kinematics.impulse.mass_a")?);
    let mass_b = Mass::new(p.si_value("mech.kinematics.impulse.mass_b")?);
    let restitution = p.si_value("mech.kinematics.impulse.restitution")?;
    let u_a = Velocity::new(3.0);
    let u_b = Velocity::new(-1.0);
    let collision = collide_1d(mass_a, mass_b, u_a, u_b, restitution).map_err(lab_err)?;
    let ma = mass_a.value();
    let mb = mass_b.value();
    let ua = u_a.value();
    let ub = u_b.value();
    let va = collision.velocity_a.value();
    let vb = collision.velocity_b.value();
    let p_before = ma * ua + mb * ub;
    let p_after = ma * va + mb * vb;
    let momentum_scale = ma * ua.abs() + mb * ub.abs();
    let momentum_err = (p_after - p_before).abs() / momentum_scale;

    let impulse_expected = ma * mb * (1.0 + restitution) * (ua - ub) / (ma + mb);
    let impulse_value = collision.impulse.value().abs();
    let reduced = ma * mb / (ma + mb);
    let loss_expected = 0.5 * reduced * (1.0 - restitution * restitution) * (ua - ub) * (ua - ub);
    let loss_value = collision.energy_before.value() - collision.energy_after.value();

    let elastic = collide_1d(mass_a, mass_b, u_a, u_b, 1.0).map_err(lab_err)?;
    let elastic_relative_change = (elastic.energy_after.value() - elastic.energy_before.value())
        .abs()
        / elastic.energy_before.value();

    let pulse_force = |t: Time| {
        let x = PI * t.value() / 0.05;
        Force::new(10.0 * x.sin() * x.sin())
    };
    let pulse_impulse = force_impulse_trapezoid(pulse_force, Time::new(0.0), Time::new(0.05), 2000)
        .map_err(lab_err)?
        .value();
    let pulse_expected = 10.0 * 0.05 / 2.0;

    let velocity_series_a = vec![(0.0, ua), (1.0, va)];
    let velocity_series_b = vec![(0.0, ub), (1.0, vb)];

    // Worldlines x(t) for the diagnostic picture (collision at the origin at t = 0.25 s).
    let x_a0 = -0.5;
    let x_b0 = 0.5;
    let t_hit = 0.25;
    let duration = 0.5;
    let world_a = vec![
        (0.0, x_a0),
        (t_hit, x_a0 + ua * t_hit),
        (duration, x_a0 + ua * t_hit + va * (duration - t_hit)),
    ];
    let world_b = vec![
        (0.0, x_b0),
        (t_hit, x_b0 + ub * t_hit),
        (duration, x_b0 + ub * t_hit + vb * (duration - t_hit)),
    ];
    let mut all_x = Vec::new();
    for c in [&world_a, &world_b] {
        for p in c {
            all_x.push(p.1);
        }
    }
    let (x_lo, x_hi) = padded_range(all_x.into_iter());
    let image = curve_image(
        "collision_worldlines",
        format!(
            "衝突する二球の世界線 x(t)（診断図）: 横軸 t (s, 0..{:.2}), 縦軸 x (m, {:.3}..{:.3}), 線の強度 0..1",
            duration, x_lo, x_hi
        ),
        128,
        64,
        (0.0, duration),
        (x_lo, x_hi),
        &[&world_a, &world_b],
    )?;

    Ok(LabOutput {
        images: vec![image],
        series: vec![
            Series::new(
                "velocity_mass_a",
                "collision stage (0 before, 1 after)",
                "velocity (m s^-1)",
                velocity_series_a,
            ),
            Series::new(
                "velocity_mass_b",
                "collision stage (0 before, 1 after)",
                "velocity (m s^-1)",
                velocity_series_b,
            ),
        ],
        checks: vec![
            Check::absolute(
                "relative total momentum change",
                &[terms[0], terms[1]],
                (
                    Evidence::Invariant,
                    "two-body impact conserves total linear momentum: m_a u_a + m_b u_b = m_a v_a + m_b v_b",
                ),
                momentum_err,
                0.0,
                1e-12,
            ),
            Check::relative(
                "impulse magnitude J (N s)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "from momentum conservation and v_rel' = -e v_rel: J = m_a m_b (1 + e)(u_a - u_b)/(m_a + m_b)",
                ),
                impulse_value,
                impulse_expected,
                1e-12,
            ),
            Check::relative(
                "kinetic energy loss in restitution e (J)",
                &[terms[1]],
                (
                    Evidence::Analytic,
                    "Delta K = 1/2 mu (1 - e^2) (u_a - u_b)^2 with reduced mass mu = m_a m_b/(m_a + m_b)",
                ),
                loss_value,
                loss_expected,
                1e-12,
            ),
            Check::absolute(
                "elastic limit e = 1 relative energy change",
                &[terms[1]],
                (
                    Evidence::Invariant,
                    "a perfectly elastic central impact conserves kinetic energy",
                ),
                elastic_relative_change,
                0.0,
                1e-12,
            ),
            Check::relative(
                "force-pulse impulse integral F0 T / 2 (N s)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "integral from 0 to T of F0 sin^2(pi t/T) dt = F0 T / 2; trapezoid with 2000 panels",
                ),
                pulse_impulse,
                pulse_expected,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

// ---------------------------------------------------------------------------
// Tension and catenary
// ---------------------------------------------------------------------------

fn tension(p: &ParamSet) -> Result<LabOutput, LabError> {
    let terms = ["PH-03-042", "PH-03-043"];
    let gravity = Acceleration::new(p.si_value("env.planet.surface_gravity")?);
    let line_density = LineDensity::new(p.si_value("mech.kinematics.tension.line_density")?);
    let horizontal_tension = Force::new(p.si_value("mech.kinematics.tension.horizontal_tension")?);
    let g = gravity.value();
    let lambda = line_density.value();

    // Atwood machine: analytic solution against the projected numerical integrator.
    let mass_a = Mass::new(2.0);
    let mass_b = Mass::new(1.0);
    let length = Length::new(3.0);
    let mut atwood = crate::kinematics::tension::AtwoodState {
        mass_a,
        mass_b,
        length,
        position_a: Length::new(1.5),
        position_b: Length::new(1.5),
        velocity_a: Velocity::new(0.0),
        velocity_b: Velocity::new(0.0),
    };
    let dt_atwood = Time::new(1e-3);
    let atwood_steps = 1000usize;
    let mut atwood_series = vec![(0.0, 0.0)];
    let mut atwood_tension = Force::new(0.0);
    let mut max_length_violation = 0.0_f64;
    let mut ta = 0.0_f64;
    for i in 1..=atwood_steps {
        let out = atwood_step(atwood, gravity, dt_atwood).map_err(lab_err)?;
        atwood = out.state;
        atwood_tension = out.tension;
        ta += dt_atwood.value();
        let violation =
            (atwood.position_a.value() + atwood.position_b.value() - length.value()).abs();
        max_length_violation = max_length_violation.max(violation);
        if i % 20 == 0 {
            atwood_series.push((ta, atwood.velocity_a.value()));
        }
    }
    let ma = mass_a.value();
    let mb = mass_b.value();
    let measured_accel = atwood.velocity_a.value() / ta;
    let expected_accel = (ma - mb) * g / (ma + mb);
    let expected_tension = 2.0 * ma * mb * g / (ma + mb);

    // Catenary with equal-height supports at x = -2 m and x = +2 m.
    let half_span = 2.0_f64;
    let parameter =
        catenary_parameter(horizontal_tension, line_density, gravity).map_err(lab_err)?;
    let supports_equal = [
        [Length::new(-half_span), Length::new(0.0)],
        [Length::new(half_span), Length::new(0.0)],
    ];
    let curve = CatenaryCurve::through_supports(parameter, supports_equal[0], supports_equal[1])
        .map_err(lab_err)?;

    // Numerical arc length by summing chords of the analytic curve on a fine grid.
    let arc_panels = 4000usize;
    let mut arc_numeric = 0.0_f64;
    let mut prev = (
        supports_equal[0][0].value(),
        curve.height(supports_equal[0][0]).value(),
    );
    for i in 1..=arc_panels {
        let x = -half_span + 2.0 * half_span * i as f64 / arc_panels as f64;
        let y = curve.height(Length::new(x)).value();
        arc_numeric += ((x - prev.0).powi(2) + (y - prev.1).powi(2)).sqrt();
        prev = (x, y);
    }
    let arc_expected = curve
        .arc_length(supports_equal[0][0], supports_equal[1][0])
        .value();

    // Numerical relaxation of a discrete chain with the same supports and length.
    let chain_config = ChainConfig {
        end_a: supports_equal[0],
        end_b: supports_equal[1],
        segments: 64,
        total_length: Length::new(arc_numeric),
        line_density,
        gravity,
        damping: 0.05,
        dt: Time::new(0.002),
        steps: 1200,
        projection_passes: 200,
    };
    let chain = relax_chain(&chain_config).map_err(lab_err)?;
    let mut max_shape_error = 0.0_f64;
    for p in &chain {
        let x = p[0];
        let y = p[1];
        let analytic_y = curve.height(x);
        max_shape_error = max_shape_error.max((y.value() - analytic_y.value()).abs());
    }
    let shape_error_normalized = max_shape_error / (2.0 * half_span);

    // Unequal-height support check: same parameter a, second support raised by 0.5 m.
    let supports_uneven = [
        [Length::new(-half_span), Length::new(0.0)],
        [Length::new(half_span), Length::new(0.5)],
    ];
    let curve_uneven =
        CatenaryCurve::through_supports(parameter, supports_uneven[0], supports_uneven[1])
            .map_err(lab_err)?;
    let mut arc_uneven = 0.0_f64;
    let mut prev_u = (
        supports_uneven[0][0].value(),
        curve_uneven.height(supports_uneven[0][0]).value(),
    );
    for i in 1..=arc_panels {
        let x = -half_span + 2.0 * half_span * i as f64 / arc_panels as f64;
        let y = curve_uneven.height(Length::new(x)).value();
        arc_uneven += ((x - prev_u.0).powi(2) + (y - prev_u.1).powi(2)).sqrt();
        prev_u = (x, y);
    }
    let chain_uneven_config = ChainConfig {
        end_a: supports_uneven[0],
        end_b: supports_uneven[1],
        segments: 64,
        total_length: Length::new(arc_uneven),
        line_density,
        gravity,
        damping: 0.05,
        dt: Time::new(0.002),
        steps: 1200,
        projection_passes: 200,
    };
    let chain_uneven = relax_chain(&chain_uneven_config).map_err(lab_err)?;
    let mut max_shape_error_uneven = 0.0_f64;
    for p in &chain_uneven {
        let analytic_y = curve_uneven.height(p[0]);
        max_shape_error_uneven =
            max_shape_error_uneven.max((p[1].value() - analytic_y.value()).abs());
    }
    let shape_error_uneven_normalized = max_shape_error_uneven / (2.0 * half_span);

    // Vertical force balance at a support: T sin(theta) = half the total weight.
    let support_tension = curve.tension_at(supports_equal[1][0], line_density, gravity);
    let slope_ratio = (half_span / parameter.value()).tanh();
    let vertical_component = support_tension.value() * slope_ratio;
    let half_weight = 0.5 * lambda * g * arc_numeric;
    let weight_balance_error = (vertical_component - half_weight).abs() / half_weight;

    let mut tension_series = Vec::new();
    for i in 0..=20 {
        let x = -half_span + 2.0 * half_span * i as f64 / 20.0;
        let t_val = curve
            .tension_at(Length::new(x), line_density, gravity)
            .value();
        tension_series.push((x, t_val));
    }
    let profile: Vec<(f64, f64)> = chain.iter().map(|p| (p[0].value(), p[1].value())).collect();
    let (x_lo, x_hi) = padded_range(profile.iter().map(|p| p.0));
    let (y_lo, y_hi) = padded_range(profile.iter().map(|p| p.1));
    let profile_image = curve_image(
        "catenary_profile",
        format!(
            "懸垂線の形（診断図）: 横軸 x (m) {:.3}..{:.3}, 縦軸 y (m) {:.3}..{:.3}, 線の強度 0..1",
            x_lo, x_hi, y_lo, y_hi
        ),
        128,
        64,
        (x_lo, x_hi),
        (y_lo, y_hi),
        &[&profile],
    )?;

    Ok(LabOutput {
        images: vec![profile_image],
        series: vec![
            Series::new(
                "atwood_velocity",
                "time (s)",
                "velocity of mass 1 (m s^-1)",
                atwood_series,
            ),
            Series::new("catenary_profile", "x (m)", "y (m)", profile),
            Series::new(
                "catenary_tension_profile",
                "x (m)",
                "tension (N)",
                tension_series,
            ),
        ],
        checks: vec![
            Check::relative(
                "Atwood acceleration (m s^-2)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "a = (m1 - m2) g / (m1 + m2) from Newton's equations with x1 + x2 = L; measured from the projected integrator",
                ),
                measured_accel,
                expected_accel,
                1e-10,
            ),
            Check::relative(
                "Atwood string tension (N)",
                &[terms[0]],
                (
                    Evidence::Analytic,
                    "T = 2 m1 m2 g / (m1 + m2) from the constraint impulse per step",
                ),
                atwood_tension.value(),
                expected_tension,
                1e-10,
            ),
            Check::absolute(
                "Atwood string length violation |x1 + x2 - L| (m)",
                &[terms[0]],
                (
                    Evidence::Invariant,
                    "the projected string constraint x1 + x2 = L holds after each step",
                ),
                max_length_violation,
                0.0,
                1e-12,
            ),
            Check::relative(
                "catenary arc length s = a sinh(x/a) (m)",
                &[terms[1]],
                (
                    Evidence::Analytic,
                    "s = a sinh(x / a) between the supports; compared with a 4000-panel chord integral",
                ),
                arc_numeric,
                arc_expected,
                1e-6,
            ),
            Check::absolute(
                "catenary shape error of the relaxed chain / span",
                &[terms[1]],
                (
                    Evidence::Convergence,
                    "max |y_chain - y_analytic| / span for a 64-segment numerically relaxed inextensible chain",
                ),
                shape_error_normalized,
                0.0,
                5e-3,
            ),
            Check::absolute(
                "unequal-support catenary shape error / span",
                &[terms[1]],
                (
                    Evidence::Convergence,
                    "same discrete chain check with the second support raised 0.5 m",
                ),
                shape_error_uneven_normalized,
                0.0,
                5e-3,
            ),
            Check::absolute(
                "support vertical tension equals half the rope weight",
                &[terms[0], terms[1]],
                (
                    Evidence::Invariant,
                    "vertical equilibrium of the whole rope: T sin(theta) at a support = lambda g L / 2 with L from the chord integral",
                ),
                weight_balance_error,
                0.0,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}
