//! Labs of T-0418: falling, throwing, spinning tops, pendulums, oscillators and bounces, run on
//! the models of `contact_motion` and `oscillation`.

use core::f64::consts::PI;

use echo_core::units::Quantity as Q;
use echo_lab::quick::{
    analytic, converged, curve, integrate, invariant, log_slope, measured, path_curve, rk4, solve,
};
use echo_lab::{Lab, LabError, LabOutput, Series, lab_err};
use echo_params::ParamSet;

use crate::contact_motion::bounce::{ImpactBody, ImpactState, simulate_bounce_sequence};
use crate::contact_motion::jump::simulate_projectile;
use crate::oscillation::{ForcedOscillator, LinearOscillator, Pendulum};

const G: f64 = 9.806_65;

fn throwing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const F: &[&str] = &["PH-03-005"];
    const P: &[&str] = &["PH-03-006"];
    let speed = p.si_value("mech.existing_s03_a.throw_speed")?;
    let angle = p.si_value("mech.existing_s03_a.throw_angle")?;
    let drag = p.si_value("mech.existing_s03_a.drag_per_length")?;
    let free = simulate_projectile(Q::new(speed), Q::new(angle), Q::new(G)).map_err(lab_err)?;
    let test = simulate_projectile(Q::new(20.0), Q::new(0.6), Q::new(G)).map_err(lab_err)?;
    // Same throw through air.
    let air = |speed: f64, angle: f64, drag: f64| {
        let mut path = vec![(0.0, 0.0)];
        let mut y = [0.0, 0.0, speed * angle.cos(), speed * angle.sin()];
        let f = |_: f64, y: &[f64; 4]| {
            let v = f64::hypot(y[2], y[3]);
            [y[2], y[3], -drag * v * y[2], -G - drag * v * y[3]]
        };
        for _ in 0..200_000 {
            y = rk4(0.0, y, 1e-3, &f);
            path.push((y[0], y[1]));
            if y[1] <= 0.0 {
                break;
            }
        }
        path
    };
    let real = air(speed, angle, drag);
    let limit = (G / 0.006_f64).sqrt();
    let fall = solve([0.0, 0.0], 1e-3, 5000, |_, y| {
        [y[1], G - 0.006 * y[1] * y[1]]
    });
    let dive_end = solve([0.0, 0.0], 1e-2, 4000, |_, y| {
        [y[1], G - 0.006 * y[1] * y[1]]
    })[4000]
        .1[1];
    let dive = solve([0.0, 0.0], 1e-2, 5000, move |_, y| {
        [y[1], G - drag * y[1] * y[1]]
    });
    Ok(LabOutput {
        series: vec![
            Series::new(
                "throw_without_air",
                "distance (m)",
                "height (m)",
                free.points
                    .iter()
                    .map(|q| (q.x.value(), q.z.value()))
                    .collect(),
            ),
            Series::new(
                "throw_in_air",
                "distance (m)",
                "height (m)",
                real.iter().step_by(real.len() / 200 + 1).copied().collect(),
            ),
            path_curve("falling_speed", "time (s)", "speed (m/s)", &dive[..2000], 1),
        ],
        checks: vec![
            analytic(
                "distance of a throw without air (m)",
                P,
                "v^2 sin(2 a) / g",
                test.range.value(),
                400.0 * 1.2_f64.sin() / G,
                1e-6,
            ),
            invariant(
                "highest point times 8 over g and the flight time squared (1)",
                P,
                "h = g T^2 / 8 for every throw",
                8.0 * test.apex.value() / (G * test.flight_time.value().powi(2)),
                1.0,
                1e-6,
            ),
            converged(
                "speed after five seconds of fall in air over the closed form (1)",
                F,
                "v = v_t tanh(g t / v_t)",
                fall[5000].1[1] / (limit * (G * 5.0 / limit).tanh()),
                1.0,
                1e-9,
            ),
            measured(
                "final speed of a falling baseball (m/s)",
                F,
                "about 40-43 m/s in wind tunnels (unverified)",
                dive_end,
                41.0,
                2.5,
            ),
            converged(
                "distance in thin air over the distance without air (1)",
                P,
                "the drag model joins the free throw",
                air(20.0, 0.6, 1e-9).last().map_or(f64::NAN, |q| q.0) / test.range.value(),
                1.0,
                2e-3,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Heavy symmetric top on its tip: axis `u` and angular momentum `l`, both in the room frame.
/// Mass 0.1 kg, tip to centre 3 cm, moments of inertia 5e-5 (spin) and 1.2e-4 kg m^2 (sideways).
fn top(spin: f64, seconds: f64, steps: usize) -> Vec<(f64, [f64; 6])> {
    let (load, axial, side) = (0.1 * G * 0.03, 5.0e-5, 1.2e-4);
    let tilt = 0.4_f64;
    let u = [tilt.sin(), 0.0, tilt.cos()];
    let l = u.map(|v| v * axial * spin);
    solve(
        [u[0], u[1], u[2], l[0], l[1], l[2]],
        seconds / steps as f64,
        steps,
        move |_, y| {
            // Only the sideways part of the momentum turns the axis.
            let cross = |a: [f64; 3], b: [f64; 3]| {
                [
                    a[1] * b[2] - a[2] * b[1],
                    a[2] * b[0] - a[0] * b[2],
                    a[0] * b[1] - a[1] * b[0],
                ]
            };
            let u = [y[0], y[1], y[2]];
            let du = cross([y[3] / side, y[4] / side, y[5] / side], u);
            [du[0], du[1], du[2], -load * u[1], load * u[0], 0.0]
        },
    )
}

fn spinning(p: &ParamSet) -> Result<LabOutput, LabError> {
    const R: &[&str] = &["PH-03-002"];
    const P: &[&str] = &["PH-03-008"];
    const N: &[&str] = &["PH-03-009"];
    const Y: &[&str] = &["PH-03-010"];
    let spin = p.si_value("mech.existing_s03_a.top_spin")?;
    let path = top(spin, 1.0, 20_000);
    let fast = top(1500.0, 1.0, 40_000);
    let load = 0.1 * G * 0.03;
    // Mean turning of the axis over one second.
    let turned = |s: &[(f64, [f64; 6])]| {
        s.windows(2)
            .map(|w| {
                let a = |y: &[f64; 6]| y[1].atan2(y[0]);
                let d = a(&w[1].1) - a(&w[0].1);
                d - 2.0 * PI * (d / (2.0 * PI)).round()
            })
            .sum::<f64>()
    };
    // Nods per second: rises of the height of the axis through its mean.
    let nods = {
        let mean = fast.iter().map(|s| s.1[2]).sum::<f64>() / fast.len() as f64;
        fast.windows(2)
            .filter(|w| w[0].1[2] < mean && w[1].1[2] >= mean)
            .count() as f64
    };
    let energy = |y: &[f64; 6]| {
        let along = y[3] * y[0] + y[4] * y[1] + y[5] * y[2];
        let all = y[3] * y[3] + y[4] * y[4] + y[5] * y[5];
        along * along / (2.0 * 5.0e-5) + (all - along * along) / (2.0 * 1.2e-4) + load * y[2]
    };
    let lowest = |spin: f64| {
        top(spin, 1.0, 20_000)
            .iter()
            .map(|s| s.1[2])
            .fold(1.0, f64::min)
    };
    Ok(LabOutput {
        series: vec![
            Series::new(
                "path_of_the_axis",
                "axis, sideways (1)",
                "axis, forwards (1)",
                path.iter().step_by(40).map(|s| (s.1[0], s.1[1])).collect(),
            ),
            path_curve(
                "nodding",
                "time (s)",
                "height of the axis (1)",
                &path[..8000],
                2,
            ),
        ],
        checks: vec![
            converged(
                "turning of the axis of a fast top (rad/s)",
                P,
                "m g l / (I spin)",
                turned(&fast),
                load / (5.0e-5 * 1500.0),
                0.01,
            ),
            converged(
                "nods per second of a fast top (1/s)",
                N,
                "I_axial spin / (2 pi I_side)",
                nods,
                5.0e-5 * 1500.0 / (2.0 * PI * 1.2e-4),
                1.1,
            ),
            invariant(
                "energy after one second over the start (1)",
                R,
                "kinetic energy of the turning plus height",
                energy(&path[20_000].1) / energy(&path[0].1),
                1.0,
                1e-6,
            ),
            invariant(
                "vertical angular momentum after one second over the start (1)",
                R,
                "gravity has no torque about the vertical",
                path[20_000].1[5] / path[0].1[5],
                1.0,
                1e-12,
            ),
            invariant(
                "a fast top stands and a slow one falls over (1)",
                Y,
                "upright tops need spin above 2 sqrt(m g l I_side) / I_axial = 75 rad/s",
                f64::from(u8::from(lowest(400.0) > 0.85 && lowest(20.0) < 0.3)),
                1.0,
                0.0,
            ),
        ],
        ..LabOutput::default()
    })
}

fn swinging(p: &ParamSet) -> Result<LabOutput, LabError> {
    const P: &[&str] = &["PH-03-015"];
    const H: &[&str] = &["PH-03-016"];
    let swing = p.si_value("mech.existing_s03_a.swing")?;
    let pendulum = Pendulum::new(Q::new(1.0), Q::new(G)).map_err(lab_err)?;
    let small = pendulum.small_amplitude_period().value();
    let exact = |a: f64| {
        pendulum
            .exact_period(Q::new(a))
            .map_or(f64::NAN, |t| t.value())
    };
    // Release from the amplitude and wait for the first pass through the lowest point.
    let watch = |a: f64| {
        let h = 2e-5;
        let (mut th, mut om) = (a, 0.0);
        for i in 0..1_000_000 {
            let (t, o) = pendulum.verlet_step(Q::new(th), Q::new(om), Q::new(h));
            if t.value() <= 0.0 {
                return 4.0 * h * (f64::from(i) + th / (th - t.value()));
            }
            (th, om) = (t.value(), o.value());
        }
        f64::NAN
    };
    let spring =
        LinearOscillator::new(Q::new(1.0), Q::new(4.0 * PI * PI), Q::new(0.0)).map_err(lab_err)?;
    let mut state = (Q::new(0.1), Q::new(0.0));
    let start = spring.energy(state.0, state.1).value();
    for _ in 0..10_000 {
        state = spring
            .step(state.0, state.1, Q::new(1e-3))
            .map_err(lab_err)?;
    }
    let mut trail = Vec::new();
    let (mut th, mut om) = (Q::new(swing), Q::new(0.0));
    for i in 0..5000 {
        if i % 20 == 0 {
            trail.push((f64::from(i) * 1e-3, th.value()));
        }
        (th, om) = pendulum.verlet_step(th, om, Q::new(1e-3));
    }
    Ok(LabOutput {
        series: vec![
            Series::new("pendulum", "time (s)", "angle (rad)", trail),
            curve(
                "period",
                "amplitude (rad)",
                "period (s)",
                (0.05, swing, 40),
                exact,
            ),
        ],
        checks: vec![
            converged(
                "period at an amplitude of 2 rad, watched (s)",
                P,
                "complete elliptic integral",
                watch(2.0),
                exact(2.0),
                1e-4,
            ),
            measured(
                "period of a 1 m pendulum (s)",
                P,
                "2.006 s at standard gravity (the seconds pendulum is 0.994 m)",
                small,
                2.006,
                1e-3,
            ),
            converged(
                "longer period at 0.4 rad (1)",
                P,
                "1 + a^2 / 16 + 11 a^4 / 3072",
                exact(0.4) / small,
                1.0 + 0.01 + 11.0 * 0.4_f64.powi(4) / 3072.0,
                1e-5,
            ),
            converged(
                "place of a 1 Hz spring after ten swings (m)",
                H,
                "back at the start",
                state.0.value(),
                0.1,
                1e-5,
            ),
            invariant(
                "energy of the spring after ten swings over the start (1)",
                H,
                "no damping",
                spring.energy(state.0, state.1).value() / start,
                1.0,
                1e-6,
            ),
        ],
        ..LabOutput::default()
    })
}

fn driven(p: &ParamSet) -> Result<LabOutput, LabError> {
    const D: &[&str] = &["PH-03-017"];
    const F: &[&str] = &["PH-03-018"];
    const R: &[&str] = &["PH-03-019"];
    let zeta = p.si_value("mech.existing_s03_a.damping")?;
    let drive = p.si_value("mech.existing_s03_a.drive")?;
    // Mass 1 kg, spring 1 N/m: all frequencies in units of the natural one.
    let make = |zeta: f64| -> Result<ForcedOscillator, LabError> {
        let o =
            LinearOscillator::new(Q::new(1.0), Q::new(1.0), Q::new(2.0 * zeta)).map_err(lab_err)?;
        ForcedOscillator::new(o, Q::new(1.0)).map_err(lab_err)
    };
    let run = |f: &ForcedOscillator, w: f64, end: f64| -> Result<Vec<(f64, f64)>, LabError> {
        let h = 0.01;
        let mut s = (Q::new(0.0), Q::new(0.0));
        let mut out = vec![(0.0, 0.0)];
        for i in 0..(end / h) as usize {
            let t = i as f64 * h;
            s = f
                .step(s.0, s.1, Q::new(t), Q::new(h), Q::new(w))
                .map_err(lab_err)?;
            out.push((t + h, s.0.value()));
        }
        Ok(out)
    };
    let here = make(zeta)?;
    let test = make(0.05)?;
    let settled = run(&test, 0.8, 300.0)?;
    let big = settled[25_000..]
        .iter()
        .map(|s| s.1.abs())
        .fold(0.0, f64::max);
    let size = |f: &ForcedOscillator, w: f64| {
        f.steady_state(Q::new(w))
            .map_or(f64::NAN, |s| s.amplitude.value())
    };
    let peak = (5000..15_000)
        .map(|i| f64::from(i) * 1e-4)
        .fold((0.0, 0.0), |b, w| {
            if size(&test, w) > b.1 {
                (w, size(&test, w))
            } else {
                b
            }
        });
    // Free decay: successive peaks shrink by the same factor.
    let mut s = (Q::new(1.0), Q::new(0.0));
    let mut tops = Vec::new();
    let mut decay = Vec::new();
    for i in 0..4000 {
        let n = test
            .oscillator
            .step(s.0, s.1, Q::new(0.01))
            .map_err(lab_err)?;
        if s.1.value() > 0.0 && n.1.value() <= 0.0 {
            tops.push(n.0.value());
        }
        let own =
            here.oscillator
                .analytic_state(Q::new(1.0), Q::new(0.0), Q::new(0.01 * f64::from(i)));
        if i % 20 == 0 {
            decay.push((0.01 * f64::from(i), own.map_err(lab_err)?.0.value()));
        }
        s = n;
    }
    Ok(LabOutput {
        series: vec![
            Series::new("free_decay", "time (1)", "position (1)", decay),
            Series::new(
                "forced",
                "time (1)",
                "position (1)",
                run(&here, drive, 80.0)?.into_iter().step_by(40).collect(),
            ),
            curve(
                "resonance",
                "drive over natural frequency (1)",
                "amplitude (1)",
                (0.1, 2.0, 100),
                |w| size(&here, w),
            ),
        ],
        checks: vec![
            converged(
                "one peak over the next at a damping of 0.05 (log)",
                D,
                "2 pi z / sqrt(1 - z^2)",
                (tops[0] / tops[3]).ln() / 3.0,
                2.0 * PI * 0.05 / (1.0 - 0.0025_f64).sqrt(),
                1e-3,
            ),
            converged(
                "amplitude after settling at 0.8 of the natural frequency (1)",
                F,
                "1 / sqrt((1 - r^2)^2 + (2 z r)^2)",
                big,
                1.0 / f64::hypot(1.0 - 0.64, 0.08),
                3e-3,
            ),
            analytic(
                "frequency of the largest amplitude (1)",
                R,
                "sqrt(1 - 2 z^2)",
                peak.0,
                (1.0 - 0.005_f64).sqrt(),
                1e-3,
            ),
            analytic(
                "largest amplitude over the static one (1)",
                R,
                "1 / (2 z sqrt(1 - z^2))",
                peak.1,
                1.0 / (0.1 * (1.0 - 0.0025_f64).sqrt()),
                1e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

fn bouncing(p: &ParamSet) -> Result<LabOutput, LabError> {
    const C: &[&str] = &["PH-03-020"];
    const B: &[&str] = &["PH-03-021"];
    const I: &[&str] = &["PH-03-022"];
    let e = p.si_value("mech.existing_s03_a.restitution")?;
    // Ball dropped so that it meets the floor at 5 m/s.
    let drop = |e: f64, side: f64| {
        let body = ImpactBody {
            mass: Q::new(0.6),
            radius: Q::new(0.12),
            inertia_factor: 0.4,
            restitution: e,
            friction: 0.5,
        };
        let state = ImpactState {
            tangential_velocity: Q::new(side),
            normal_velocity: Q::new(-5.0),
            angular_velocity: Q::new(0.0),
        };
        simulate_bounce_sequence(state, &body, Q::new(G), 6).map_err(lab_err)
    };
    let seen = drop(e, 1.0)?;
    let test = drop(0.75, 1.0)?;
    let up = |i: usize| test.impacts[i].post.normal_velocity.value();
    // Two carts on a line: momentum and the parting speed fix the outcome.
    let carts = |m1: f64, m2: f64, v1: f64, e: f64| {
        let centre = m1 * v1 / (m1 + m2);
        let a = centre - e * m2 * v1 / (m1 + m2);
        let b = centre + e * m1 * v1 / (m1 + m2);
        (a, b)
    };
    // The same crash with a stiff damped spring between the carts, step by step.
    let crash = |m1: f64, m2: f64, v1: f64, damping: f64| {
        let mut y = [0.0, v1, 1e-9, 0.0];
        for _ in 0..400_000 {
            let f = |_: f64, y: &[f64; 4]| {
                let push = (1e5 * (y[0] - y[2]) + damping * (y[1] - y[3])).max(0.0);
                [y[1], -push / m1, y[3], push / m2]
            };
            y = rk4(0.0, y, 1e-6, &f);
            if y[0] < y[2] && y[3] > y[1] {
                break;
            }
        }
        (y[1], y[3])
    };
    let elastic = crash(1.0, 3.0, 2.0, 0.0);
    let lossy = crash(1.0, 3.0, 2.0, 120.0);
    let kept = (lossy.1 - lossy.0) / 2.0;
    let model = carts(1.0, 3.0, 2.0, kept);
    let lost = |e: f64| 0.5 * 0.75 * 4.0 * (1.0 - e * e);
    Ok(LabOutput {
        series: vec![
            Series::new(
                "bouncing_ball",
                "distance (m)",
                "height (m)",
                seen.points
                    .iter()
                    .map(|q| (q.x.value(), q.z.value()))
                    .collect(),
            ),
            curve(
                "energy_lost_by_two_carts",
                "restitution (1)",
                "energy lost (J)",
                (0.0, e, 30),
                lost,
            ),
        ],
        checks: vec![
            invariant(
                "momentum of two carts after the crash (kg m/s)",
                C,
                "the push of one is the push of the other",
                elastic.0 + 3.0 * elastic.1,
                2.0,
                1e-6,
            ),
            converged(
                "light cart after an elastic crash with one three times heavier (m/s)",
                C,
                "(m1 - m2) / (m1 + m2) v = -1",
                elastic.0,
                -1.0,
                1e-3,
            ),
            analytic(
                "speed upwards after three bounces (m/s)",
                B,
                "5 e^3",
                up(2),
                5.0 * 0.75_f64.powi(3),
                1e-9,
            ),
            analytic(
                "energy lost over the squared restitution law (1)",
                B,
                "ln of the speed falls by ln e each bounce",
                log_slope(&[(1.0_f64.exp(), up(1)), (2.0_f64.exp(), up(2))]),
                0.75_f64.ln(),
                1e-9,
            ),
            converged(
                "light cart after a lossy crash (m/s)",
                I,
                "momentum and restitution against the spring with damping",
                lossy.0,
                model.0,
                1e-3,
            ),
            converged(
                "energy lost in the crash (J)",
                I,
                "reduced mass times v^2 (1 - e^2) / 2",
                2.0 - 0.5 * lossy.0 * lossy.0 - 1.5 * lossy.1 * lossy.1,
                lost(kept),
                1e-3,
            ),
            converged(
                "energy lost over the range of restitution (J)",
                I,
                "integral of (1 - e^2) from 0 to 1 is 2/3",
                integrate(0.0, 1.0, 1000, lost),
                1.0,
                1e-5,
            ),
        ],
        ..LabOutput::default()
    })
}

/// Labs of this module.
pub fn labs() -> Vec<Lab> {
    vec![
        Lab {
            id: "mech.falling_and_throwing",
            title: "落下運動と投射運動",
            terms: &["PH-03-005", "PH-03-006"],
            params: &[
                "mech.existing_s03_a.throw_speed",
                "mech.existing_s03_a.throw_angle",
                "mech.existing_s03_a.drag_per_length",
            ],
            run: throwing,
        },
        Lab {
            id: "mech.spinning_top",
            title: "回転運動、歳差、章動、ジャイロ効果（こま）",
            terms: &["PH-03-002", "PH-03-008", "PH-03-009", "PH-03-010"],
            params: &["mech.existing_s03_a.top_spin"],
            run: spinning,
        },
        Lab {
            id: "mech.pendulum",
            title: "振り子運動と調和振動",
            terms: &["PH-03-015", "PH-03-016"],
            params: &["mech.existing_s03_a.swing"],
            run: swinging,
        },
        Lab {
            id: "mech.driven_oscillator",
            title: "減衰振動、強制振動、共振",
            terms: &["PH-03-017", "PH-03-018", "PH-03-019"],
            params: &["mech.existing_s03_a.damping", "mech.existing_s03_a.drive"],
            run: driven,
        },
        Lab {
            id: "mech.bounces",
            title: "衝突、反発、非弾性衝突",
            terms: &["PH-03-020", "PH-03-021", "PH-03-022"],
            params: &["mech.existing_s03_a.restitution"],
            run: bouncing,
        },
    ]
}
